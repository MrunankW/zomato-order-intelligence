"""Part B, Stage 2: Cancellation-risk classification, cost-based threshold, and SHAP."""
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    compute_restaurant_freq,
    make_full_pipeline,
    make_preprocessor,
)

warnings.filterwarnings("ignore", category=UserWarning)

TARGET = "cancelled"
SEED = 42
COST_FN = 120.0  # INR wasted rider dispatch when a cancellation is missed
COST_FP = 15.0   # INR proactive confirmation call on an order that would complete


def get_feature_names(preprocessor) -> list:
    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    return list(NUMERIC_FEATURES) + cat_names


def expected_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN * fn + COST_FP * fp) / len(y_true) * 1000.0)


def eval_at_threshold(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> dict:
    preds = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(thresh),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "cost_per_1000": expected_cost_per_1000(y_true, preds),
    }


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train = train_df[TARGET].to_numpy()
    y_test = test_df[TARGET].to_numpy()
    freq_counts = compute_restaurant_freq(train_df)

    # ------------------------------------------------------------------
    # Task 1: Framing & imbalance diagnostics
    # ------------------------------------------------------------------
    tr_pos, tr_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    te_pos, te_neg = int((y_test == 1).sum()), int((y_test == 0).sum())
    pos_rate_train = float(y_train.mean())
    pos_rate_test = float(y_test.mean())

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train_df[["items"]], y_train)
    dummy_acc_test = float(accuracy_score(y_test, dummy.predict(test_df[["items"]])))
    noskill_pr_auc = pos_rate_test
    print(
        f"Class counts -> train: {tr_pos} pos / {tr_neg} neg ({pos_rate_train:.4f}) | "
        f"test: {te_pos} pos / {te_neg} neg ({pos_rate_test:.4f})"
    )
    print(f"Dummy accuracy (test): {dummy_acc_test:.4f} | No-skill PR-AUC: {noskill_pr_auc:.4f}")

    # ------------------------------------------------------------------
    # Task 2: Leakage audit with evidence (refund_issued + delivery_time_min)
    # ------------------------------------------------------------------
    leaky_num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "delivery_time_min", "refund_issued"]
    leaky_cat_cols = ["city", "weather", "payment_mode"]
    leaky_prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), leaky_num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))]), leaky_cat_cols),
        ]
    )
    leaky_pipe = Pipeline([("prep", leaky_prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    leaky_pipe.fit(train_df[leaky_num_cols + leaky_cat_cols], y_train)
    leaky_probs = leaky_pipe.predict_proba(test_df[leaky_num_cols + leaky_cat_cols])[:, 1]
    leaky_roc_auc = float(roc_auc_score(y_test, leaky_probs))
    print(f"Leaky Logistic Regression Test ROC-AUC (with refund_issued & delivery_time_min): {leaky_roc_auc:.4f}")

    # ------------------------------------------------------------------
    # Task 3: Logistic regression (default vs class-weighted) + hand metric verification
    # ------------------------------------------------------------------
    lr_def_pipe = make_full_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), freq_counts, for_linear=True)
    lr_def_pipe.fit(train_df, y_train)
    lr_def_probs = lr_def_pipe.predict_proba(test_df)[:, 1]
    lr_def_preds = lr_def_pipe.predict(test_df)
    lr_def_m = eval_at_threshold(y_test, lr_def_probs, 0.50)

    # Hand-compute precision, recall, F1 from confusion matrix cells and assert equality
    tn, fp, fn, tp = lr_def_m["tn"], lr_def_m["fp"], lr_def_m["fn"], lr_def_m["tp"]
    p_hand = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r_hand = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_hand = (2.0 * p_hand * r_hand / (p_hand + r_hand)) if (p_hand + r_hand) > 0 else 0.0
    assert np.isclose(p_hand, lr_def_m["precision"], atol=1e-12), "Hand precision mismatch!"
    assert np.isclose(r_hand, lr_def_m["recall"], atol=1e-12), "Hand recall mismatch!"
    assert np.isclose(f1_hand, lr_def_m["f1"], atol=1e-12), "Hand F1 mismatch!"
    print(
        f"Hand-verified LR default metrics (0.50): P={p_hand:.4f}, R={r_hand:.4f}, F1={f1_hand:.4f} (matches sklearn)"
    )

    # Pick 5 informative test orders spanning low to high probability to illustrate class vs prob
    order_idx_sorted = np.argsort(lr_def_probs)
    sample_indices = [
        int(order_idx_sorted[0]),
        int(order_idx_sorted[len(order_idx_sorted) // 2]),
        int(order_idx_sorted[int(len(order_idx_sorted) * 0.90)]),
        int(order_idx_sorted[int(len(order_idx_sorted) * 0.98)]),
        int(order_idx_sorted[-1]),
    ]
    five_orders_rows = [
        (
            int(test_df.loc[i, "order_id"]),
            int(y_test[i]),
            float(lr_def_probs[i]),
            int(lr_def_preds[i]),
        )
        for i in sample_indices
    ]

    lr_bal_pipe = make_full_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        freq_counts,
        for_linear=True,
    )
    lr_bal_pipe.fit(train_df, y_train)
    lr_bal_probs = lr_bal_pipe.predict_proba(test_df)[:, 1]
    lr_bal_m = eval_at_threshold(y_test, lr_bal_probs, 0.50)

    # ------------------------------------------------------------------
    # Task 4: Stratified 5-fold CV comparison of 5 approaches (SMOTE inside folds only)
    # ------------------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scale_pos_weight = float(tr_neg / tr_pos)

    smote_pipe = ImbPipeline(
        [
            (
                "features",
                FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False),
            ),
            ("preprocess", make_preprocessor(for_linear=True)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )

    rf_pipe = make_full_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        freq_counts,
        for_linear=False,
    )

    xgb_pipe = make_full_pipeline(
        XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            base_score=0.5,
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        ),
        freq_counts,
        for_linear=False,
    )

    approaches = [
        ("(a) LogisticRegression (default)", make_full_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), freq_counts, for_linear=True)),
        ("(b) LogisticRegression (class_weight='balanced')", make_full_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED), freq_counts, for_linear=True)),
        ("(c) LogisticRegression + SMOTE (imblearn)", smote_pipe),
        ("(d) RandomForest (class_weight='balanced')", rf_pipe),
        ("(e) XGBoost (scale_pos_weight)", xgb_pipe),
    ]

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    cv_rows = []
    for name, pipe in approaches:
        res = cross_validate(pipe, train_df, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        cv_rows.append(
            {
                "name": name,
                "pipe": pipe,
                "precision": float(res["test_precision"].mean()),
                "recall": float(res["test_recall"].mean()),
                "f1": float(res["test_f1"].mean()),
                "pr_auc_mean": float(res["test_pr_auc"].mean()),
                "pr_auc_std": float(res["test_pr_auc"].std()),
                "roc_auc": float(res["test_roc_auc"].mean()),
            }
        )

    cv_sorted = sorted(cv_rows, key=lambda r: r["pr_auc_mean"], reverse=True)
    best_row = cv_sorted[0]
    second_row = cv_sorted[1]
    pr_diff = best_row["pr_auc_mean"] - second_row["pr_auc_mean"]
    near_tie = pr_diff < best_row["pr_auc_std"]
    print(
        f"Best CV approach: {best_row['name']} | PR-AUC={best_row['pr_auc_mean']:.4f} +/- {best_row['pr_auc_std']:.4f} "
        f"(runner-up diff={pr_diff:.4f}, near_tie={near_tie})"
    )

    # ------------------------------------------------------------------
    # Task 5: Interpretable Decision Tree (unpruned vs pruned) + Root Gini Check
    # ------------------------------------------------------------------
    tree_prep = make_preprocessor(for_linear=False)
    X_tr_tree = tree_prep.fit_transform(build_features(train_df, freq_counts))
    X_te_tree = tree_prep.transform(build_features(test_df, freq_counts))
    tree_feat_names = get_feature_names(tree_prep)

    dt_unpruned = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=SEED)
    dt_unpruned.fit(X_tr_tree, y_train)
    dt_unp_tr_pr = float(average_precision_score(y_train, dt_unpruned.predict_proba(X_tr_tree)[:, 1]))
    dt_unp_te_pr = float(average_precision_score(y_test, dt_unpruned.predict_proba(X_te_tree)[:, 1]))

    dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=30, random_state=SEED)
    dt_pruned.fit(X_tr_tree, y_train)
    dt_prn_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(X_tr_tree)[:, 1]))
    dt_prn_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(X_te_tree)[:, 1]))

    # Hand-computed root Gini impurity
    p1 = float((y_train == 1).mean())
    p0 = 1.0 - p1
    gini_hand = 1.0 - (p0 ** 2 + p1 ** 2)
    gini_lib = float(dt_unpruned.tree_.impurity[0])
    assert abs(gini_hand - gini_lib) < 1e-9, f"Root Gini mismatch: {gini_hand} vs {gini_lib}"
    print(f"Root Gini impurity -> hand: {gini_hand:.9f} | sklearn: {gini_lib:.9f} (assert passed)")

    tree_rules_txt = export_text(dt_pruned, feature_names=tree_feat_names, max_depth=4)

    # ------------------------------------------------------------------
    # Task 6: Business-cost threshold tuning on training OOF probabilities ONLY
    # ------------------------------------------------------------------
    best_pipe = clone(best_row["pipe"])
    oof_probs = cross_val_predict(
        best_pipe, train_df, y_train, cv=skf, method="predict_proba", n_jobs=-1
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_costs = []
    for t in thresholds:
        c = expected_cost_per_1000(y_train, (oof_probs >= t).astype(int))
        sweep_costs.append((float(t), c))

    best_thresh, best_oof_cost = min(sweep_costs, key=lambda x: x[1])
    cost_oof_at_05 = expected_cost_per_1000(y_train, (oof_probs >= 0.50).astype(int))

    # Fit winning pipeline on full training set & evaluate on test set
    final_cancel_pipe = clone(best_row["pipe"])
    final_cancel_pipe.fit(train_df, y_train)
    test_probs = final_cancel_pipe.predict_proba(test_df)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))

    test_at_opt = eval_at_threshold(y_test, test_probs, best_thresh)
    test_at_050 = eval_at_threshold(y_test, test_probs, 0.50)

    threshold_payload = {
        "model_name": best_row["name"],
        "threshold": round(float(best_thresh), 4),
        "cost_fn_inr": COST_FN,
        "cost_fp_inr": COST_FP,
        "oof_cost_per_1000_inr": round(float(best_oof_cost), 2),
        "test_cost_per_1000_inr": round(float(test_at_opt["cost_per_1000"]), 2),
    }
    with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
        json.dump(threshold_payload, f, indent=2)
    print(
        f"Optimal OOF threshold: {best_thresh:.2f} | Test cost @ {best_thresh:.2f}: "
        f"INR {test_at_opt['cost_per_1000']:.2f}/1k vs @ 0.50: INR {test_at_050['cost_per_1000']:.2f}/1k"
    )

    # ------------------------------------------------------------------
    # Task 7: SHAP explanations on XGBoost + numerical additivity check
    # ------------------------------------------------------------------
    xgb_fitted_pipe = (
        final_cancel_pipe
        if "XGBoost" in best_row["name"]
        else clone(xgb_pipe).fit(train_df, y_train)
    )
    xgb_model = xgb_fitted_pipe.named_steps["model"]
    X_test_xgb = xgb_fitted_pipe.named_steps["preprocess"].transform(
        xgb_fitted_pipe.named_steps["features"].transform(test_df)
    )
    xgb_feat_names = get_feature_names(xgb_fitted_pipe.named_steps["preprocess"])
    xgb_test_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
    xgb_raw_margins = xgb_model.predict(X_test_xgb, output_margin=True)

    try:
        explainer = shap.TreeExplainer(xgb_model)
        shap_vals = explainer.shap_values(X_test_xgb)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]
        base_val = float(np.ravel(explainer.expected_value)[-1])
    except ValueError:
        # XGBoost 3.1+ serialises base_score as '[5E-1]', breaking shap's parser;
        # use XGBoost's native exact TreeSHAP engine (pred_contribs=True).
        import xgboost as xgb

        contribs = xgb_model.get_booster().predict(
            xgb.DMatrix(X_test_xgb), pred_contribs=True
        )
        shap_vals = contribs[:, :-1]
        base_val = float(contribs[0, -1])

    mean_abs_shap = (
        pd.Series(np.abs(shap_vals).mean(axis=0), index=xgb_feat_names)
        .sort_values(ascending=False)
        .head(5)
    )

    xgb_sorted_idx = np.argsort(xgb_test_probs)
    shap_targets = [
        ("Highest predicted risk", int(xgb_sorted_idx[-1])),
        ("Median predicted risk", int(xgb_sorted_idx[len(xgb_sorted_idx) // 2])),
        ("Lowest predicted risk", int(xgb_sorted_idx[0])),
    ]

    shap_case_rows = []
    for label, idx in shap_targets:
        sv = shap_vals[idx]
        reconstructed = float(base_val + sv.sum())
        raw_margin = float(xgb_raw_margins[idx])
        diff = abs(reconstructed - raw_margin)
        assert diff < 1e-4, f"SHAP additivity failed for {label}: diff={diff}"

        top3_idx = np.argsort(np.abs(sv))[::-1][:3]
        top3_list = [(xgb_feat_names[j], float(sv[j])) for j in top3_idx]
        drivers_up = [f"`{f}` ({v:+.3f})" for f, v in top3_list if v > 0]
        drivers_dn = [f"`{f}` ({v:+.3f})" for f, v in top3_list if v <= 0]
        if drivers_up and drivers_dn:
            sentence = (
                f"Operations manager view: predicted risk is {xgb_test_probs[idx]:.1%} because "
                f"{', '.join(drivers_up)} push cancellation odds upward while {', '.join(drivers_dn)} pull risk down."
            )
        elif drivers_up:
            sentence = (
                f"Operations manager view: predicted risk is elevated at {xgb_test_probs[idx]:.1%}, "
                f"driven upward mainly by {', '.join(drivers_up)}."
            )
        else:
            sentence = (
                f"Operations manager view: predicted risk is very low at {xgb_test_probs[idx]:.1%} "
                f"as {', '.join(drivers_dn)} all strongly favour order completion."
            )

        shap_case_rows.append(
            {
                "label": label,
                "order_id": int(test_df.loc[idx, "order_id"]),
                "prob": float(xgb_test_probs[idx]),
                "base_val": base_val,
                "sum_shap": float(sv.sum()),
                "raw_margin": raw_margin,
                "diff": diff,
                "top3": top3_list,
                "sentence": sentence,
            }
        )
    print(
        "SHAP additivity passed for all 3 test orders (max abs diff = "
        f"{max(c['diff'] for c in shap_case_rows):.2e})"
    )

    # ------------------------------------------------------------------
    # Task 8: Save final fitted pipeline (< 25 MB) and verify reload
    # ------------------------------------------------------------------
    model_path = "models/cancel_pipeline.joblib"
    joblib.dump(final_cancel_pipe, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    assert size_mb < 25.0, f"Cancel pipeline too large: {size_mb:.2f} MB"

    reloaded = joblib.load(model_path)
    assert np.allclose(reloaded.predict_proba(test_df.head(5))[:, 1], test_probs[:5], atol=1e-9)
    print(f"Saved {model_path} ({size_mb:.3f} MB) and models/cancel_threshold.json successfully.")

    # ------------------------------------------------------------------
    # Write reports/partB_cancel_risk.md
    # ------------------------------------------------------------------
    lines = [
        "# Part B, Stage 2 — Cancellation-Risk Classifier\n",
        "## 1. Problem Framing & Class Imbalance Diagnostics\n",
        "- **Positive class:** `cancelled == 1` (an order cancelled before delivery).",
        f"- **Class counts (training set, n={len(y_train)}):** `{tr_pos}` cancelled (`{pos_rate_train:.2%}`), `{tr_neg}` completed (`{1 - pos_rate_train:.2%}`).",
        f"- **Class counts (test set, n={len(y_test)}):** `{te_pos}` cancelled (`{pos_rate_test:.2%}`), `{te_neg}` completed (`{1 - pos_rate_test:.2%}`).",
        f"- **'Never cancelled' dummy classifier accuracy (test set):** **`{dummy_acc_test:.4f}`** (`{dummy_acc_test:.2%}`).",
        f"- **No-skill Precision-Recall AUC (positive prevalence):** **`{noskill_pr_auc:.4f}`**.",
        "- **Why PR-AUC beats accuracy and ROC-AUC here:** With roughly 93.5% negative orders, accuracy looks deceptively high even when a model misses every cancellation, and ROC-AUC stays overly optimistic because a large pool of true negatives keeps the false-positive rate tiny even when many false alarms occur. Precision-Recall AUC focuses directly on the rare positive class, measuring how cleanly the model catches true cancellations without flooding operations with false alerts.\n",
        "## 2. Leakage Audit with Evidence\n",
        f"- **Leaky Logistic Regression test ROC-AUC (including `refund_issued` and `delivery_time_min`):** **`{leaky_roc_auc:.4f}`** (reporting figure only).",
        "- **Why this is severe target leakage:** `refund_issued` is recorded only after an order fails or is refunded, and `delivery_time_min` is observed only after delivery completes; neither exists at checkout when the cancellation-risk score must trigger proactive outreach. Both columns are removed permanently for every downstream model.\n",
        "### Leakage & Availability Register (Order-Time Cancellation Risk)\n",
        "| Column | Kept / Excluded | Reason |",
        "|---|---|---|",
        "| `order_id`, `customer_id` | Excluded | Arbitrary identifiers that do not generalise. |",
        "| `cancelled` | Excluded (Target) | Binary target variable being predicted. |",
        "| `refund_issued` | Excluded (Leakage) | Recorded after order outcome; nearly 1-to-1 proxy for cancellation. |",
        "| `delivery_time_min` | Excluded (Leakage) | Actual total delivery duration observed only after completion. |",
        "| `is_value_outlier` | Excluded | Part A audit flag; raw `order_value_inr` is already provided. |",
        "| `prep_time_min` | **Kept** | Same availability decision as Stage 1: live kitchen prep estimate is available at order placement. |",
        "| `rider_load` | **Kept** | Same availability decision as Stage 1: current fleet dispatch load is available at order placement. |\n",
        "## 3. Baseline Logistic Regression (Default vs. Class-Weighted)\n",
        "| Model (Threshold = 0.50, Test Set) | TN | FP | FN | TP | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| LogisticRegression (default) | {lr_def_m['tn']} | {lr_def_m['fp']} | {lr_def_m['fn']} | {lr_def_m['tp']} | {lr_def_m['precision']:.4f} | {lr_def_m['recall']:.4f} | {lr_def_m['f1']:.4f} |",
        f"| LogisticRegression (`class_weight='balanced'`) | {lr_bal_m['tn']} | {lr_bal_m['fp']} | {lr_bal_m['fn']} | {lr_bal_m['tp']} | {lr_bal_m['precision']:.4f} | {lr_bal_m['recall']:.4f} | {lr_bal_m['f1']:.4f} |\n",
        f"- **Hand-computation check (default LR):** From `TP={tp}, FP={fp}, FN={fn}` -> hand Precision=`{p_hand:.4f}`, Recall=`{r_hand:.4f}`, F1=`{f1_hand:.4f}` (asserted identical to `scikit-learn` within `1e-12`).\n",
        "### Predicted Probability vs. Hard Class Prediction (5 Test Orders, Default LR @ 0.50)\n",
        "| `order_id` | True `cancelled` | Predicted Probability | Hard Class (`>= 0.50`) | Note |",
        "|---:|---:|---:|---:|---|",
    ]
    for oid, y_t, pr, cl in five_orders_rows:
        note = "Flagged at 0.50" if cl == 1 else ("Elevated risk hidden by 0.50 cutoff" if pr >= 0.15 else "Low risk")
        lines.append(f"| {oid} | {y_t} | {pr:.4f} | {cl} | {note} |")

    lines += [
        "\n## 4. Stratified 5-Fold Cross-Validation Comparison (5 Approaches)\n",
        "All five approaches were evaluated on the exact same stratified 5-fold split (`shuffle=True, random_state=42`). Approach (c) applies `SMOTE` strictly inside each training fold via `imblearn.pipeline.Pipeline` so validation folds and the test set are never oversampled.\n",
        "| Approach | Mean CV Precision | Mean CV Recall | Mean CV F1 | Mean CV PR-AUC | CV PR-AUC Std | Mean CV ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cv_rows:
        lines.append(
            f"| {r['name']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['pr_auc_mean']:.4f} | {r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |"
        )

    tie_note = (
        f"Note: the top two models (`{best_row['name']}` at `{best_row['pr_auc_mean']:.4f}` and `{second_row['name']}` at `{second_row['pr_auc_mean']:.4f}`) "
        f"differ by `{pr_diff:.4f}`, which is less than one fold standard deviation (`{best_row['pr_auc_std']:.4f}`), so this is a near-tie; "
        f"following the stated selection rule, `{best_row['name']}` is chosen."
        if near_tie
        else f"`{best_row['name']}` leads `{second_row['name']}` by `{pr_diff:.4f}` (more than one fold SD) and is selected."
    )
    lines += [
        f"\n- **Selection verdict:** {tie_note}\n",
        "## 5. Interpretable Decision Tree, Pruning & Root Gini Verification\n",
        "| Decision Tree (`criterion='gini'`) | Train PR-AUC | Test PR-AUC | Train - Test Gap |",
        "|---|---:|---:|---:|",
        f"| Unpruned (`max_depth=None`) | {dt_unp_tr_pr:.4f} | {dt_unp_te_pr:.4f} | {dt_unp_tr_pr - dt_unp_te_pr:.4f} |",
        f"| Pruned (`max_depth=4, min_samples_leaf=30`) | {dt_prn_tr_pr:.4f} | {dt_prn_te_pr:.4f} | {dt_prn_tr_pr - dt_prn_te_pr:.4f} |\n",
        f"- **Overfitting reduction:** Pruning shrank the train-test PR-AUC gap from `{dt_unp_tr_pr - dt_unp_te_pr:.4f}` down to `{dt_prn_tr_pr - dt_prn_te_pr:.4f}` while improving held-out test PR-AUC.",
        f"- **Root Gini impurity verification:** Hand formula `1 - (p0^2 + p1^2)` = `{gini_hand:.9f}` vs. `sklearn` `tree_.impurity[0]` = `{gini_lib:.9f}` (asserted equal within `1e-9`).\n",
        "### Pruned Decision Tree Rules (Depth <= 4)\n",
        "```text",
        tree_rules_txt.strip(),
        "```\n",
        "## 6. Business-Cost Threshold Tuning (Training OOF Only)\n",
        f"- **Business cost matrix:** False Negative (missed cancellation) = **INR {COST_FN:.0f}**; False Positive (proactive call) = **INR {COST_FP:.0f}**.",
        f"- **Sweep:** `0.05` to `0.95` (step `0.01`) on training out-of-fold probabilities of `{best_row['name']}`.",
        f"- **Chosen threshold:** **`{best_thresh:.2f}`** (OOF expected cost = `INR {best_oof_cost:.2f}` per 1,000 orders vs. `INR {cost_oof_at_05:.2f}` at `0.50`), saved to `models/cancel_threshold.json`.",
        f"- **Final test-set discrimination (`{best_row['name']}`):** Test PR-AUC = **`{test_pr_auc:.4f}`**, Test ROC-AUC = **`{test_roc_auc:.4f}`**.\n",
        "| Threshold (Test Set) | Cost (INR / 1,000 orders) | Recall | Precision | TN | FP | FN | TP |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Tuned (`{best_thresh:.2f}`) | {test_at_opt['cost_per_1000']:.2f} | {test_at_opt['recall']:.4f} | {test_at_opt['precision']:.4f} | {test_at_opt['tn']} | {test_at_opt['fp']} | {test_at_opt['fn']} | {test_at_opt['tp']} |",
        f"| Default (`0.50`) | {test_at_050['cost_per_1000']:.2f} | {test_at_050['recall']:.4f} | {test_at_050['precision']:.4f} | {test_at_050['tn']} | {test_at_050['fp']} | {test_at_050['fn']} | {test_at_050['tp']} |\n",
        "## 7. Model Explanations with SHAP (`TreeExplainer` on XGBoost)\n",
        "### Global Top 5 Features by Mean `|SHAP|`\n",
        "| Rank | Feature | Mean `|SHAP|` (log-odds) |",
        "|---:|---|---:|",
    ]
    for r_idx, (feat, val) in enumerate(mean_abs_shap.items(), start=1):
        lines.append(f"| {r_idx} | `{feat}` | {val:.4f} |")

    lines += ["\n### Local Explanations for Three Test Orders (Additivity Verified vs. Raw Log-Odds Margin)\n"]
    for c in shap_case_rows:
        top3_str = ", ".join(f"`{f}` ({v:+.4f})" for f, v in c["top3"])
        lines += [
            f"- **{c['label']} (`order_id={c['order_id']}`, predicted prob = `{c['prob']:.4f}`):**",
            f"  - Base value (log-odds): `{c['base_val']:+.4f}` | Sum of SHAP values: `{c['sum_shap']:+.4f}` | Reconstructed margin: `{c['base_val'] + c['sum_shap']:+.4f}` vs. XGBoost `output_margin`: `{c['raw_margin']:+.4f}` (abs diff = `{c['diff']:.2e} < 1e-4`).",
            f"  - Top 3 feature contributions: {top3_str}.",
            f"  - {c['sentence']}",
        ]

    lines += [
        "\n## 8. Saved Artefacts\n",
        f"- **Pipeline:** `{model_path}` (`{size_mb:.3f}` MB, under 25 MB limit; step 1 is `FunctionTransformer(build_features, kw_args={{'freq_counts': freq_counts}})`).",
        "- **Threshold file:** `models/cancel_threshold.json`.",
        "- **Security reminder:** Never load `.joblib` artefacts from untrusted sources.",
    ]

    with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved reports/partB_cancel_risk.md successfully.")


if __name__ == "__main__":
    main()