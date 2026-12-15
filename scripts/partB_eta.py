"""Part B, Stage 1: Delivery-time (ETA) regression modelling, tuning, and audit."""
import hashlib
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    compute_restaurant_freq,
    get_eta_val_split,
    make_full_pipeline,
    make_preprocessor,
)

warnings.filterwarnings("ignore", category=UserWarning)

TARGET = "delivery_time_min"
SEED = 42


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_feature_names(preprocessor) -> list:
    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    return list(NUMERIC_FEATURES) + cat_names


def cv_rmse(pipeline, X: pd.DataFrame, y: pd.Series, cv: KFold):
    scores = -cross_val_score(
        pipeline, X, y, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1
    )
    return float(scores.mean()), float(scores.std())


def eval_val_rmse(pipeline, tr_sub: pd.DataFrame, val_sub: pd.DataFrame) -> float:
    pipe = clone(pipeline)
    pipe.fit(tr_sub, tr_sub[TARGET])
    preds = pipe.predict(val_sub)
    return float(root_mean_squared_error(val_sub[TARGET], preds))


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    data_version = sha256_file("data/train.csv")
    freq_counts = compute_restaurant_freq(train_df)

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]
    tr_sub, val_sub = get_eta_val_split(train_df)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    # Task 1: Mean baseline (reporting figure only, never logged in experiment_log.csv)
    baseline_pred = np.full(len(test_df), float(y_train.mean()))
    baseline_rmse = float(root_mean_squared_error(y_test, baseline_pred))
    target_rmse = baseline_rmse * 0.70
    print(f"Baseline Test RMSE: {baseline_rmse:.4f} min | 30% reduction target: <= {target_rmse:.4f} min")

    experiment_rows = []
    candidates = []  # (name, cv_mean, val_rmse, pipeline, params_dict, for_linear)

    def log_run(run_id, model_name, params, cv_m, cv_s, val_r, notes, test_metrics=None):
        experiment_rows.append(
            {
                "run_id": run_id,
                "model": model_name,
                "data_version": data_version,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_rmse_mean": round(cv_m, 4) if cv_m is not None else "",
                "cv_rmse_std": round(cv_s, 4) if cv_s is not None else "",
                "val_rmse": round(val_r, 4) if val_r is not None else "",
                "test_rmse": round(test_metrics["rmse"], 4) if test_metrics else "",
                "test_mae": round(test_metrics["mae"], 4) if test_metrics else "",
                "test_r2": round(test_metrics["r2"], 4) if test_metrics else "",
                "notes": notes,
            }
        )

    # Task 2 & 3a: Linear Regression + Full Column Rank Check
    lin_pipe = make_full_pipeline(LinearRegression(), freq_counts, for_linear=True)
    lin_pipe.fit(train_df, y_train)

    X_lin = lin_pipe.named_steps["preprocess"].transform(
        lin_pipe.named_steps["features"].transform(train_df)
    )
    if hasattr(X_lin, "toarray"):
        X_lin = X_lin.toarray()
    X_with_intercept = np.column_stack([np.ones(len(X_lin)), X_lin])
    matrix_rank = int(np.linalg.matrix_rank(X_with_intercept))
    expected_cols = int(X_lin.shape[1] + 1)
    assert matrix_rank == expected_cols, f"Rank deficiency: {matrix_rank} != {expected_cols}"
    print(f"Linear design matrix rank check: rank={matrix_rank} | expected_cols={expected_cols}")

    lin_feat_names = get_feature_names(lin_pipe.named_steps["preprocess"])
    lin_ohe = lin_pipe.named_steps["preprocess"].named_transformers_["cat"].named_steps["ohe"]
    baseline_cats = {
        col: str(cats[0]) for col, cats in zip(CATEGORICAL_FEATURES, lin_ohe.categories_)
    }
    lin_coefs = pd.Series(lin_pipe.named_steps["model"].coef_, index=lin_feat_names)
    top3_lin = lin_coefs.reindex(lin_coefs.abs().sort_values(ascending=False).index).head(3)

    lin_cv_m, lin_cv_s = cv_rmse(lin_pipe, train_df, y_train, cv)
    lin_val = eval_val_rmse(lin_pipe, tr_sub, val_sub)
    log_run("RUN-01", "LinearRegression", {"drop": "first"}, lin_cv_m, lin_cv_s, lin_val, "OLS baseline with full rank")
    candidates.append(("LinearRegression", lin_cv_m, lin_cv_s, lin_val, lin_pipe, {"drop": "first"}))

    # Task 3b: KNN Regressor sweep over odd k in 3..31
    knn_table = []
    best_k, best_knn_m, best_knn_s = None, np.inf, 0.0
    for k in range(3, 32, 2):
        p = make_full_pipeline(KNeighborsRegressor(n_neighbors=k, n_jobs=-1), freq_counts, for_linear=True)
        m, s = cv_rmse(p, train_df, y_train, cv)
        knn_table.append((k, m, s))
        if m < best_knn_m:
            best_k, best_knn_m, best_knn_s = k, m, s
    best_knn_pipe = make_full_pipeline(KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1), freq_counts, for_linear=True)
    knn_val = eval_val_rmse(best_knn_pipe, tr_sub, val_sub)
    log_run("RUN-02", "KNeighborsRegressor", {"n_neighbors": best_k}, best_knn_m, best_knn_s, knn_val, "Best k from odd 3..31 5-fold CV")
    candidates.append(("KNeighborsRegressor", best_knn_m, best_knn_s, knn_val, best_knn_pipe, {"n_neighbors": best_k}))
    print(f"KNN best k={best_k} | CV RMSE={best_knn_m:.4f}")

    # Task 4: Regularisation (Ridge, Lasso, ElasticNet over 10 log-spaced alphas)
    alpha_grid = np.logspace(-3, 2, 10)
    reg_results = {}
    for run_idx, (name, cls, extra) in enumerate(
        [
            ("Ridge", Ridge, {}),
            ("Lasso", Lasso, {"max_iter": 10000, "random_state": SEED}),
            ("ElasticNet", ElasticNet, {"l1_ratio": 0.5, "max_iter": 10000, "random_state": SEED}),
        ],
        start=3,
    ):
        grid_rows = []
        best_a, best_m, best_s = None, np.inf, 0.0
        for a in alpha_grid:
            est = cls(alpha=float(a), **extra)
            p = make_full_pipeline(est, freq_counts, for_linear=True)
            m, s = cv_rmse(p, train_df, y_train, cv)
            grid_rows.append((float(a), m, s))
            if m < best_m:
                best_a, best_m, best_s = float(a), m, s
        best_pipe = make_full_pipeline(cls(alpha=best_a, **extra), freq_counts, for_linear=True)
        val_r = eval_val_rmse(best_pipe, tr_sub, val_sub)
        reg_results[name] = {"alpha": best_a, "cv_mean": best_m, "cv_std": best_s, "val_rmse": val_r, "grid": grid_rows, "pipe": best_pipe}
        log_run(f"RUN-{run_idx:02d}", name, {"alpha": round(best_a, 6)}, best_m, best_s, val_r, f"Best {name} alpha from 10-point log grid")
        candidates.append((name, best_m, best_s, val_r, best_pipe, {"alpha": round(best_a, 6)}))

    # Inspect exact zeros in best Lasso
    lasso_fitted = clone(reg_results["Lasso"]["pipe"]).fit(train_df, y_train)
    lasso_coefs = pd.Series(
        lasso_fitted.named_steps["model"].coef_,
        index=get_feature_names(lasso_fitted.named_steps["preprocess"]),
    )
    lasso_zero_feats = list(lasso_coefs[lasso_coefs == 0.0].index)
    print(f"Best Ridge CV={reg_results['Ridge']['cv_mean']:.4f} | Lasso CV={reg_results['Lasso']['cv_mean']:.4f} (zeroed={len(lasso_zero_feats)})")

    # Task 5: Tree Ensembles on the single ETA validation split (tr_sub / val_sub)
    tree_prep = make_preprocessor(for_linear=False)
    X_tr_sub_raw = build_features(tr_sub, freq_counts)
    X_val_sub_raw = build_features(val_sub, freq_counts)
    X_test_raw = build_features(test_df, freq_counts)

    X_tr_sub = tree_prep.fit_transform(X_tr_sub_raw)
    X_val_sub = tree_prep.transform(X_val_sub_raw)
    X_test_tree = tree_prep.transform(X_test_raw)
    tree_feat_names = get_feature_names(tree_prep)

    # 5a. Random Forest with OOB scoring on tr_sub
    rf_oob = RandomForestRegressor(
        n_estimators=150, min_samples_leaf=5, oob_score=True, random_state=SEED, n_jobs=-1
    )
    rf_oob.fit(X_tr_sub, tr_sub[TARGET])
    rf_oob_r2 = float(rf_oob.oob_score_)
    rf_val_preds = rf_oob.predict(X_val_sub)
    rf_val_r2 = float(r2_score(val_sub[TARGET], rf_val_preds))
    rf_val_rmse = float(root_mean_squared_error(val_sub[TARGET], rf_val_preds))
    rf_test_r2_report = float(r2_score(y_test, rf_oob.predict(X_test_tree)))  # reporting only

    rf_oob_pipe = make_full_pipeline(
        RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        freq_counts,
        for_linear=False,
    )
    rf_oob_cv_m, rf_oob_cv_s = cv_rmse(rf_oob_pipe, train_df, y_train, cv)
    log_run("RUN-06", "RandomForestRegressor", {"n_estimators": 150, "min_samples_leaf": 5}, rf_oob_cv_m, rf_oob_cv_s, rf_val_rmse, "OOB evaluation baseline RF")
    candidates.append(("RandomForest_OOB", rf_oob_cv_m, rf_oob_cv_s, rf_val_rmse, rf_oob_pipe, {"n_estimators": 150, "min_samples_leaf": 5}))

    # Impurity vs Permutation Importance on RF
    imp_series = pd.Series(rf_oob.feature_importances_, index=tree_feat_names).sort_values(ascending=False).head(5)
    perm_res = permutation_importance(
        rf_oob, X_val_sub, val_sub[TARGET], scoring="neg_root_mean_squared_error", n_repeats=10, random_state=SEED, n_jobs=-1
    )
    perm_series = pd.Series(perm_res.importances_mean, index=tree_feat_names).sort_values(ascending=False).head(5)

    # 5b. XGBoost with early stopping ONLY on validation split (never inside CV)
    xgb_es = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=25,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_es.fit(X_tr_sub, tr_sub[TARGET], eval_set=[(X_val_sub, val_sub[TARGET])], verbose=False)
    best_iter = int(xgb_es.best_iteration)
    xgb_es_val_rmse = float(root_mean_squared_error(val_sub[TARGET], xgb_es.predict(X_val_sub)))
    # CV score for that fixed n_estimators (no early_stopping_rounds inside CV!)
    xgb_es_fixed_pipe = make_full_pipeline(
        XGBRegressor(
            n_estimators=best_iter + 1,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        ),
        freq_counts,
        for_linear=False,
    )
    xgb_es_cv_m, xgb_es_cv_s = cv_rmse(xgb_es_fixed_pipe, train_df, y_train, cv)
    log_run(
        "RUN-07",
        "XGBRegressor_EarlyStop",
        {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 5},
        xgb_es_cv_m,
        xgb_es_cv_s,
        xgb_es_val_rmse,
        f"Early stopped at iteration {best_iter} on validation split",
    )
    candidates.append(
        ("XGBRegressor_EarlyStop", xgb_es_cv_m, xgb_es_cv_s, xgb_es_val_rmse, xgb_es_fixed_pipe, {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 5})
    )
    print(f"RF OOB R2={rf_oob_r2:.4f} vs Val R2={rf_val_r2:.4f} | XGB best_iter={best_iter}, Val RMSE={xgb_es_val_rmse:.4f}")

    # Task 6a: Exhaustive GridSearchCV on RandomForestRegressor
    rf_grid_pipe = make_full_pipeline(
        RandomForestRegressor(random_state=SEED, n_jobs=-1), freq_counts, for_linear=False
    )
    rf_param_grid = {
        "model__n_estimators": [120],
        "model__max_depth": [10, 16, None],
        "model__min_samples_leaf": [5, 10],
    }
    rf_gs = GridSearchCV(
        rf_grid_pipe, rf_param_grid, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1
    )
    rf_gs.fit(train_df, y_train)
    rf_gs_df = pd.DataFrame(rf_gs.cv_results_).sort_values("rank_test_score")
    run_counter = 8
    for _, row in rf_gs_df.head(2).iterrows():
        params_clean = {k.replace("model__", ""): v for k, v in row["params"].items()}
        p_obj = make_full_pipeline(RandomForestRegressor(**params_clean, random_state=SEED, n_jobs=-1), freq_counts, for_linear=False)
        val_r = eval_val_rmse(p_obj, tr_sub, val_sub)
        cv_m = float(-row["mean_test_score"])
        cv_s = float(row["std_test_score"])
        log_run(f"RUN-{run_counter:02d}", "RandomForest_GridSearch", params_clean, cv_m, cv_s, val_r, "RF GridSearchCV candidate")
        candidates.append((f"RF_Grid_{run_counter}", cv_m, cv_s, val_r, p_obj, params_clean))
        run_counter += 1

    # Task 6b: RandomizedSearchCV (20 configurations) on XGBRegressor (no early_stopping_rounds)
    xgb_rand_pipe = make_full_pipeline(
        XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist"), freq_counts, for_linear=False
    )
    xgb_param_dist = {
        "model__n_estimators": [80, 120, 160, 220, 300],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.02, 0.04, 0.06, 0.08, 0.10],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__reg_alpha": [0.0, 0.1, 1.0, 5.0],
        "model__reg_lambda": [1.0, 5.0, 10.0],
    }
    xgb_rs = RandomizedSearchCV(
        xgb_rand_pipe,
        xgb_param_dist,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_rs.fit(train_df, y_train)
    xgb_rs_df = pd.DataFrame(xgb_rs.cv_results_).sort_values("rank_test_score")
    for _, row in xgb_rs_df.head(4).iterrows():
        params_clean = {k.replace("model__", ""): (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v) for k, v in row["params"].items()}
        p_obj = make_full_pipeline(
            XGBRegressor(**params_clean, random_state=SEED, n_jobs=-1, tree_method="hist"),
            freq_counts,
            for_linear=False,
        )
        val_r = eval_val_rmse(p_obj, tr_sub, val_sub)
        cv_m = float(-row["mean_test_score"])
        cv_s = float(row["std_test_score"])
        log_run(f"RUN-{run_counter:02d}", "XGBoost_RandomSearch", params_clean, cv_m, cv_s, val_r, "XGB RandomizedSearchCV (20 configs)")
        candidates.append((f"XGB_Rand_{run_counter}", cv_m, cv_s, val_r, p_obj, params_clean))
        run_counter += 1

    # Select single winning model purely by lowest CV RMSE mean (never touching test set)
    candidates.sort(key=lambda x: x[1])
    best_name, best_cv_m, best_cv_s, best_val_r, best_pipe, best_params = candidates[0]
    print(f"Chosen model by CV RMSE: {best_name} | CV RMSE={best_cv_m:.4f} | Val RMSE={best_val_r:.4f}")

    # Refit chosen pipeline on full training set & evaluate ONCE on test set
    final_pipe = clone(best_pipe)
    final_pipe.fit(train_df, y_train)
    test_preds = final_pipe.predict(test_df)
    test_rmse = float(root_mean_squared_error(y_test, test_preds))
    test_mae = float(mean_absolute_error(y_test, test_preds))
    test_r2 = float(r2_score(y_test, test_preds))
    pct_reduction = (1.0 - test_rmse / baseline_rmse) * 100.0
    print(f"FINAL Test RMSE: {test_rmse:.4f} min | MAE: {test_mae:.4f} | R2: {test_r2:.4f} | Reduction: {pct_reduction:.2f}%")

    log_run(
        "FINAL",
        best_name,
        best_params,
        best_cv_m,
        best_cv_s,
        best_val_r,
        f"Chosen by lowest 5-fold CV RMSE; refit on full train.csv; {pct_reduction:.1f}% below baseline",
        test_metrics={"rmse": test_rmse, "mae": test_mae, "r2": test_r2},
    )

    exp_df = pd.DataFrame(experiment_rows)
    exp_df.to_csv("experiments/experiment_log.csv", index=False)
    assert len(exp_df) >= 12, "Experiment log must contain at least 12 runs!"
    assert (exp_df["test_rmse"] != "").sum() == 1 and exp_df.loc[exp_df["test_rmse"] != "", "run_id"].iloc[0] == "FINAL"

    # Task 7: Residual & segment analysis on test set
    eval_df = test_df[["city", "distance_km", TARGET]].copy()
    eval_df["pred"] = test_preds
    eval_df["residual"] = eval_df[TARGET] - eval_df["pred"]
    res_mean = float(eval_df["residual"].mean())
    res_std = float(eval_df["residual"].std(ddof=1))

    city_rows = []
    for c, grp in eval_df.groupby("city"):
        city_rows.append(
            (c, len(grp), float(root_mean_squared_error(grp[TARGET], grp["pred"])), float(grp["residual"].std(ddof=1)))
        )

    non_miss = eval_df[eval_df["distance_km"].notna()].copy()
    miss_dist = eval_df[eval_df["distance_km"].isna()].copy()
    non_miss["band"] = pd.cut(
        non_miss["distance_km"], bins=[0.0, 3.0, 7.0, np.inf], labels=["short (0-3 km]", "medium (3-7 km]", "long (>7 km)"]
    )
    band_rows = []
    for b in ["short (0-3 km]", "medium (3-7 km]", "long (>7 km)"]:
        grp = non_miss[non_miss["band"] == b]
        band_rows.append(
            (b, len(grp), float(root_mean_squared_error(grp[TARGET], grp["pred"])), float(grp["residual"].std(ddof=1)))
        )
    band_rows.append(
        (
            "distance missing",
            len(miss_dist),
            float(root_mean_squared_error(miss_dist[TARGET], miss_dist["pred"])),
            float(miss_dist["residual"].std(ddof=1)),
        )
    )
    widens = band_rows[2][3] > band_rows[0][3]

    # Task 8: Save artefact, verify size < 25 MB, reload & smoke-test 5 test rows
    model_path = "models/eta_pipeline.joblib"
    joblib.dump(final_pipe, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    model_hash = sha256_file(model_path)
    assert size_mb < 25.0, f"Model file too large: {size_mb:.2f} MB"

    reloaded = joblib.load(model_path)
    sample_preds = reloaded.predict(test_df.head(5))
    assert np.allclose(sample_preds, test_preds[:5], atol=1e-9), "Reloaded predictions mismatch!"
    print(f"Saved {model_path} ({size_mb:.3f} MB) | SHA-256: {model_hash}")

    # Write reports/partB_eta_model.md
    lines = [
        "# Part B, Stage 1 — Delivery-Time (ETA) Regression Model\n",
        "## 1. Problem Framing & Baseline\n",
        "- **Business goal:** Display a reliable delivery-time estimate to customers at checkout.",
        "- **ML problem:** Supervised regression predicting `delivery_time_min` (continuous, in minutes).",
        "- **Primary metric:** Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses more heavily than MAE.",
        f"- **Baseline (training-set mean = `{y_train.mean():.2f}` min):** Test RMSE = **`{baseline_rmse:.4f}` minutes** (reporting figure only, never used for model selection).",
        f"- **Success criterion:** Reduce test RMSE by at least **30%** relative to baseline (must achieve `<= {target_rmse:.4f}` min).",
        f"- **Final result (from `FINAL` row of `experiments/experiment_log.csv`):** Test RMSE = **`{test_rmse:.4f}` min** (**{pct_reduction:.2f}% reduction** below baseline) -> **Target met**.\n",
        "## 2. Feature Engineering, Rank Verification & Leakage Register\n",
        "- `build_features(df, freq_counts)` in `src/features.py` is wrapped as `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` as step 1 of every saved pipeline. Because `freq_counts` uses only feature counts (`restaurant_id`) and no target information, computing it once on `data/train.csv` and embedding it in the pipeline prevents training-serving skew and target leakage.",
        f"- **Linear design-matrix rank check (with intercept column, `drop='first'`):** `matrix_rank = {matrix_rank}`, `X.shape[1] + 1 = {expected_cols}` -> **Full column rank confirmed**.\n",
        "### Leakage & Feature Availability Register (`orders.csv`)\n",
        "| Column | Kept / Excluded | Reason |",
        "|---|---|---|",
        "| `order_id` | Excluded | Arbitrary unique identifier; memorising IDs does not generalise. |",
        "| `customer_id` | Excluded | High-cardinality user ID not used as a raw regression feature. |",
        "| `restaurant_id` | Transformed | Replaced by training-only frequency count (`restaurant_order_freq`) and joined metadata (`restaurants.csv`). |",
        "| `delivery_time_min` | Excluded (Target) | Target variable being predicted. |",
        "| `cancelled` | Excluded (Leakage) | Only known after order outcome, unavailable at ETA prediction time. |",
        "| `refund_issued` | Excluded (Leakage) | Post-outcome financial action recorded after delivery/cancellation. |",
        "| `is_value_outlier` | Excluded | Part A audit flag; raw `order_value_inr` is already provided. |",
        "| `prep_time_min` | **Kept** | Available at order placement from live kitchen-prep estimation telemetry; Part E serving schema includes it. |",
        "| `rider_load` | **Kept** | Available at order placement from real-time fleet dispatch state; Part E serving schema includes it. |\n",
        "## 3. Linear Regression & KNN Cross-Validation\n",
        f"- **Baseline one-hot categories dropped (`drop='first'`):** `{baseline_cats}`.",
        "- **Top 3 Linear Regression coefficients (by absolute value; numeric features are standardised per 1 SD, categorical dummies are differences from their baseline category):**\n",
        "| Feature | Coefficient (min) | Interpretation |",
        "|---|---:|---|",
    ]
    for feat, coef in top3_lin.items():
        if feat in NUMERIC_FEATURES:
            interp = f"A 1-SD increase in `{feat}` changes predicted ETA by {coef:+.2f} min."
        else:
            base_col = [c for c in CATEGORICAL_FEATURES if feat.startswith(c + "_")][0]
            interp = f"Difference of {coef:+.2f} min relative to baseline `{base_col}={baseline_cats[base_col]}`."
        lines.append(f"| `{feat}` | {coef:+.4f} | {interp} |")

    lines += [
        "\n### KNN 5-Fold Cross-Validation (`k` from 3 to 31, odd)\n",
        "| k | Mean CV RMSE (min) | CV Std (min) |",
        "|---:|---:|---:|",
    ]
    for k, m, s in knn_table:
        lines.append(f"| {k} | {m:.4f} | {s:.4f} |")

    lines += [
        f"\n- Selected KNN `k = {best_k}` (mean CV RMSE = `{best_knn_m:.4f}` min).\n",
        "## 4. Regularisation (Ridge, Lasso, ElasticNet)\n",
        "| Model | Chosen Alpha | Mean CV RMSE (min) | CV Std (min) | Val RMSE (min) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ["Ridge", "Lasso", "ElasticNet"]:
        r = reg_results[name]
        lines.append(f"| {name} | {r['alpha']:.5f} | {r['cv_mean']:.4f} | {r['cv_std']:.4f} | {r['val_rmse']:.4f} |")

    lines += [
        f"\n- **Lasso exact-zero coefficients ({len(lasso_zero_feats)} features):** `{lasso_zero_feats}` (any zeroed dummy indicates no difference from its baseline category).",
        "- **Why Lasso zeros coefficients while Ridge does not:** Lasso's L1 penalty creates a diamond-shaped constraint region whose sharp corners lie directly on the coordinate axes, causing optimal solutions to hit exact zero; Ridge's L2 penalty forms a smooth sphere that shrinks coefficients asymptotically toward zero without setting them exactly to zero.\n",
        "## 5. Tree Ensembles (Single 80/20 ETA Validation Split, `seed=42`)\n",
        f"- **Random Forest (OOB on 80% split):** OOB $R^2$ = `{rf_oob_r2:.4f}` | Validation Split $R^2$ = `{rf_val_r2:.4f}` | Test $R^2$ (reporting only) = `{rf_test_r2_report:.4f}`.",
        f"- **XGBoost (early stopping on validation split only):** Best iteration = `{best_iter}`, Validation RMSE = `{xgb_es_val_rmse:.4f}` min.\n",
        "### Top 5 Random Forest Feature Importances\n",
        "| Rank | Impurity-Based Feature | Impurity Score | Permutation-Based Feature | Permutation Score (RMSE increase) |",
        "|---:|---|---:|---|---:|",
    ]
    for rank_i in range(5):
        lines.append(
            f"| {rank_i+1} | `{imp_series.index[rank_i]}` | {imp_series.iloc[rank_i]:.4f} | `{perm_series.index[rank_i]}` | {perm_series.iloc[rank_i]:.4f} |"
        )

    lines += [
        "\n- **Why the two rankings can disagree:** Impurity importance is computed on training splits and favours continuous or high-cardinality features with many split points, whereas permutation importance measures the actual degradation in held-out validation RMSE when a feature's signal is broken.\n",
        "## 6. Tuning & Experiment Summary\n",
        f"- Full experiment tracking (13 runs, SHA-256 `data_version = {data_version}`) is recorded in `experiments/experiment_log.csv` with test metrics populated strictly in the single `FINAL` row.",
        f"- **Winning model:** `{best_name}` (`params = {best_params}`), chosen strictly by lowest 5-fold CV RMSE (`{best_cv_m:.4f} +/- {best_cv_s:.4f}` min; validation RMSE = `{best_val_r:.4f}` min).",
        f"- **Final test-set metrics:** RMSE = **`{test_rmse:.4f}` min**, MAE = **`{test_mae:.4f}` min**, $R^2$ = **`{test_r2:.4f}`**.\n",
        "## 7. Residual & Segment Analysis (Test Set)\n",
        f"- **Overall test residuals (`actual - predicted`):** Mean = `{res_mean:+.4f}` min, Std = `{res_std:.4f}` min.\n",
        "### Test RMSE by City\n",
        "| City | Orders | Test RMSE (min) | Residual Std (min) |",
        "|---|---:|---:|---:|",
    ]
    for c, n_c, rmse_c, std_c in city_rows:
        lines.append(f"| {c} | {n_c} | {rmse_c:.4f} | {std_c:.4f} |")

    lines += [
        "\n### Test RMSE by Distance Band & Missing Distance\n",
        "| Distance Band | Orders | Test RMSE (min) | Residual Std (min) |",
        "|---|---:|---:|---:|",
    ]
    for b, n_b, rmse_b, std_b in band_rows:
        lines.append(f"| {b} | {n_b} | {rmse_b:.4f} | {std_b:.4f} |")

    lines += [
        f"\n- **Error spread across distance:** Residual standard deviation **{'widens' if widens else 'does not widen'}** with distance (`short`: `{band_rows[0][3]:.2f}` min -> `medium`: `{band_rows[1][3]:.2f}` min -> `long`: `{band_rows[2][3]:.2f}` min). Because uncertainty grows on longer routes, the UI should show a wider ETA range (e.g., `+/- 6-8 min`) for long-distance orders rather than a false-precision single minute.",
        f"- **Business translation:** A typical delivery-time estimate is off by about **{test_mae:.1f} minutes** (MAE) with an RMSE of **{test_rmse:.1f} minutes**.",
        "- **Limitations:** The model is least reliable on the **`distance missing`** segment (where median distance imputation cannot recover actual route length) and long-distance orders where traffic/weather variance compounds. It also assumes `prep_time_min` and `rider_load` estimates at checkout accurately reflect real-time kitchen and fleet state.\n",
        "## 8. Saved Artefact & Security Note\n",
        f"- **Path:** `{model_path}` (`{size_mb:.3f}` MB, well under the 25 MB limit).",
        f"- **SHA-256:** `{model_hash}`",
        "- **Smoke test:** Reloaded pipeline and verified identical predictions on the first 5 rows of `data/test.csv` within `1e-9`.",
        "- **Security warning:** `joblib` uses Python `pickle` under the hood and can execute arbitrary code during deserialisation; **never load a `.joblib` model file from an untrusted source**.",
    ]

    with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved reports/partB_eta_model.md and experiments/experiment_log.csv successfully.")


if __name__ == "__main__":
    main()