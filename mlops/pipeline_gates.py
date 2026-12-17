"""Part E (Task 3): Automated data-quality, model, and output release gates."""
import argparse
import json
import sys
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error


def _to_dense(mat) -> np.ndarray:
    return mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)


def run_data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipe,
    cancel_pipe,
    min_minority_share: float = 0.05,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []

    # 1. Check exact expected feature counts & zero missing values after pipeline imputation
    for name, pipe in [("eta", eta_pipe), ("cancel_risk", cancel_pipe)]:
        feats_df = pipe.named_steps["features"].transform(train_df)
        prep = pipe.named_steps["preprocess"]
        expected_cols = list(prep.feature_names_in_)
        actual_cols = [c for c in expected_cols if c in feats_df.columns]
        if len(actual_cols) != len(expected_cols):
            reasons.append(
                f"{name} feature count mismatch: expected {len(expected_cols)}, found {len(actual_cols)}"
            )
            continue

        transformed = _to_dense(prep.transform(feats_df))
        nan_count = int(np.isnan(transformed).sum())
        if nan_count > 0:
            reasons.append(f"{name} pipeline still has {nan_count} NaN values after imputation")

        # 2. Check no constant feature among expected features
        for col in expected_cols:
            if feats_df[col].nunique(dropna=True) <= 1:
                reasons.append(f"Constant feature detected in {name} inputs: '{col}' has <= 1 unique value")

    # 3. Binary cancelled target
    if "cancelled" not in train_df.columns or train_df["cancelled"].isna().any():
        reasons.append("Target column 'cancelled' is missing or contains NaNs")
    else:
        unique_vals = set(train_df["cancelled"].unique().tolist())
        if unique_vals != {0, 1}:
            reasons.append(f"Target 'cancelled' is not strictly binary {{0, 1}}: found {sorted(unique_vals)}")
        else:
            pos_share = float(train_df["cancelled"].mean())
            minority_share = min(pos_share, 1.0 - pos_share)
            if minority_share < min_minority_share:
                reasons.append(
                    f"Minority-class share {minority_share:.4f} is below threshold {min_minority_share:.4f}"
                )

    passed = len(reasons) == 0
    if passed:
        pos_share = float(train_df["cancelled"].mean())
        reasons.append(
            f"0 NaNs post-imputation; exact feature counts verified; binary target; "
            f"no constant features; minority share={min(pos_share, 1 - pos_share):.4f} >= {min_minority_share:.2f}"
        )
    return passed, reasons


def run_model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipe,
    cancel_pipe,
) -> Tuple[bool, List[str], np.ndarray, np.ndarray]:
    reasons: List[str] = []

    # ETA RMSE at least 30% below training-mean baseline
    y_eta_test = test_df["delivery_time_min"].to_numpy(dtype=float)
    baseline_pred = np.full(len(y_eta_test), float(train_df["delivery_time_min"].mean()))
    baseline_rmse = float(root_mean_squared_error(y_eta_test, baseline_pred))

    eta_preds = np.asarray(eta_pipe.predict(test_df), dtype=float)
    eta_rmse = float(root_mean_squared_error(y_eta_test, eta_preds))
    reduction_pct = (1.0 - eta_rmse / baseline_rmse) * 100.0
    if eta_rmse > 0.70 * baseline_rmse:
        reasons.append(
            f"ETA test RMSE ({eta_rmse:.4f}) is only {reduction_pct:.2f}% below baseline ({baseline_rmse:.4f}); need >= 30%"
        )

    # Cancel-risk PR-AUC at least 2x positive rate & no NaNs
    y_cancel_test = test_df["cancelled"].to_numpy(dtype=int)
    pos_rate = float(y_cancel_test.mean())
    cancel_probs = np.asarray(cancel_pipe.predict_proba(test_df)[:, 1], dtype=float)

    if np.isnan(cancel_probs).any():
        reasons.append("Cancel-risk predicted probabilities contain NaN values")
        pr_auc = 0.0
    else:
        pr_auc = float(average_precision_score(y_cancel_test, cancel_probs))
        if pr_auc < 2.0 * pos_rate:
            reasons.append(
                f"Cancel-risk PR-AUC ({pr_auc:.4f}) is below 2x positive rate ({2.0 * pos_rate:.4f})"
            )

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"ETA RMSE={eta_rmse:.4f} ({reduction_pct:.1f}% below baseline {baseline_rmse:.4f}); "
            f"Cancel PR-AUC={pr_auc:.4f} (>= 2x pos_rate {2.0 * pos_rate:.4f}); 0 NaN probabilities"
        )
    return passed, reasons, eta_preds, cancel_probs


def run_output_gate(
    eta_preds: np.ndarray,
    cancel_probs: np.ndarray,
    threshold: float,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []

    labels = (cancel_probs >= threshold).astype(int)
    unique_labels = set(np.unique(labels).tolist())
    if not unique_labels.issubset({0, 1}):
        reasons.append(f"Cancel-risk labels contain values outside {{0, 1}}: {sorted(unique_labels)}")

    if not bool(np.all(eta_preds > 0)):
        n_bad = int(np.sum(eta_preds <= 0))
        reasons.append(f"Found {n_bad} non-positive ETA predictions (min={float(np.min(eta_preds)):.4f})")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All cancel-risk labels in {{0, 1}} (flagged={int(labels.sum())}/{len(labels)}); "
            f"all ETA predictions positive (min={float(np.min(eta_preds)):.2f} min)"
        )
    return passed, reasons


def run_all_gates(
    train_path: str = "data/train.csv",
    test_path: str = "data/test.csv",
    min_minority_share: float = 0.05,
    inject_constant: str = "",
) -> Dict:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if inject_constant:
        if inject_constant not in train_df.columns:
            raise ValueError(f"Column '{inject_constant}' not found in {train_path}")
        train_df = train_df.copy()
        train_df[inject_constant] = train_df[inject_constant].dropna().iloc[0]

    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])

    dq_pass, dq_reasons = run_data_quality_gate(
        train_df, eta_pipe, cancel_pipe, min_minority_share=min_minority_share
    )
    m_pass, m_reasons, eta_preds, cancel_probs = run_model_gate(
        train_df, test_df, eta_pipe, cancel_pipe
    )
    o_pass, o_reasons = run_output_gate(eta_preds, cancel_probs, threshold)

    return {
        "overall_passed": bool(dq_pass and m_pass and o_pass),
        "gates": {
            "data_quality": {"passed": dq_pass, "reasons": dq_reasons},
            "model_quality": {"passed": m_pass, "reasons": m_reasons},
            "output_validity": {"passed": o_pass, "reasons": o_reasons},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part E release gates.")
    parser.add_argument("--train-path", default="data/train.csv")
    parser.add_argument("--test-path", default="data/test.csv")
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    parser.add_argument(
        "--inject-constant",
        default="",
        help="Optional column name to force constant in memory to test gate failure.",
    )
    args = parser.parse_args()

    result = run_all_gates(
        train_path=args.train_path,
        test_path=args.test_path,
        min_minority_share=args.min_minority_share,
        inject_constant=args.inject_constant,
    )

    for gate_name, info in result["gates"].items():
        status = "PASS" if info["passed"] else "FAIL"
        print(f"[{status}] {gate_name}:")
        for r in info["reasons"]:
            print(f"   - {r}")

    if result["overall_passed"]:
        print("\nRELEASE GATES RESULT: ALL PASSED (exit code 0)")
        sys.exit(0)
    else:
        print("\nRELEASE GATES RESULT: BLOCKED (exit code 1)")
        sys.exit(1)


if __name__ == "__main__":
    main()