"""Part E (Task 5): Two-sample KS and PSI drift detection on unshifted and shifted test data."""
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_DRIFT_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_status(psi_val: float) -> str:
    if psi_val < 0.1:
        return "no drift"
    if psi_val <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> Tuple[float, int]:
    """Quantile-binned PSI with duplicate edges dropped and 1e-4 added to empty bins."""
    raw_edges = np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(raw_edges)
    actual_bins = len(edges) - 1

    if actual_bins <= 1:
        return 0.0, 1

    bin_edges = edges.copy()
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)

    exp_share = ref_counts / len(ref)
    act_share = cur_counts / len(cur)

    exp_share = np.where(exp_share == 0.0, EPS, exp_share)
    act_share = np.where(act_share == 0.0, EPS, act_share)

    psi = float(np.sum((act_share - exp_share) * np.log(act_share / exp_share)))
    return psi, actual_bins


def compute_weather_psi(ref_series: pd.Series, cur_series: pd.Series) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Categorical PSI across clear, rain, heavy_rain, and missing."""
    ref_cat = ref_series.fillna("missing").astype(str)
    cur_cat = cur_series.fillna("missing").astype(str)

    exp_map = {c: float((ref_cat == c).mean()) for c in WEATHER_CATEGORIES}
    act_map = {c: float((cur_cat == c).mean()) for c in WEATHER_CATEGORIES}

    psi = 0.0
    for c in WEATHER_CATEGORIES:
        e = exp_map[c] if exp_map[c] > 0.0 else EPS
        a = act_map[c] if act_map[c] > 0.0 else EPS
        psi += (a - e) * np.log(a / e)
    return float(psi), exp_map, act_map


def make_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, Dict]:
    """Shift distance_km by +4 and relabel non-heavy_rain rows (including missing) to reach 25% heavy_rain."""
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    n_rows = len(shifted)
    target_heavy = int(round(0.25 * n_rows))
    is_heavy = shifted["weather"].fillna("missing") == "heavy_rain"
    current_heavy = int(is_heavy.sum())
    to_relabel = max(0, target_heavy - current_heavy)

    eligible_idx = shifted.index[~is_heavy].to_numpy()
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(eligible_idx, size=to_relabel, replace=False)
    shifted.loc[chosen_idx, "weather"] = "heavy_rain"

    final_heavy = int((shifted["weather"].fillna("missing") == "heavy_rain").sum())
    assert final_heavy == target_heavy, f"Expected {target_heavy} heavy_rain rows, got {final_heavy}"
    meta = {
        "n_rows": n_rows,
        "initial_heavy_rain": current_heavy,
        "relabelled_count": to_relabel,
        "final_heavy_rain": final_heavy,
        "final_heavy_share": final_heavy / n_rows,
    }
    return shifted, meta


def _get_model_feature_set() -> set:
    feats = set()
    for path in ("models/eta_pipeline.joblib", "models/cancel_pipeline.joblib"):
        pipe = joblib.load(path)
        prep = pipe.named_steps.get("preprocess")
        if prep is not None and hasattr(prep, "feature_names_in_"):
            feats.update(str(c) for c in prep.feature_names_in_)
    return feats


def compare_distributions(ref_df: pd.DataFrame, cur_df: pd.DataFrame, model_features: set) -> List[Dict]:
    rows: List[Dict] = []
    for col in NUMERIC_DRIFT_FEATURES:
        ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
        cur_vals = cur_df[col].dropna().to_numpy(dtype=float)

        ks_res = ks_2samp(ref_vals, cur_vals)
        psi_val, bins_used = compute_numeric_psi(ref_vals, cur_vals, n_bins=10)
        note = "model feature" if col in model_features else "not a model feature"
        rows.append(
            {
                "feature": col,
                "role": note,
                "bins": bins_used,
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "psi": psi_val,
                "status": psi_status(psi_val),
            }
        )

    w_psi, _, _ = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append(
        {
            "feature": "weather",
            "role": "model feature (categorical)",
            "bins": len(WEATHER_CATEGORIES),
            "ks_stat": None,
            "ks_pvalue": None,
            "psi": w_psi,
            "status": psi_status(w_psi),
        }
    )
    return rows


def run_drift_analysis(
    train_path: str = "data/train.csv",
    test_path: str = "data/test.csv",
) -> Dict:
    ref_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    shifted_df, shift_meta = make_shifted_test(test_df, seed=42)
    model_features = _get_model_feature_set()

    unshifted_rows = compare_distributions(ref_df, test_df, model_features)
    shifted_rows = compare_distributions(ref_df, shifted_df, model_features)

    # Acceptance assertions
    assert all(r["psi"] <= 0.2 for r in unshifted_rows), "Unexpected significant drift on unshifted test set!"
    dist_shifted = next(r for r in shifted_rows if r["feature"] == "distance_km")
    assert dist_shifted["psi"] > 0.2, f"Expected significant drift for shifted distance_km, got {dist_shifted['psi']}"

    return {
        "ref_missing_weather": int(ref_df["weather"].isna().sum()),
        "test_missing_weather": int(test_df["weather"].isna().sum()),
        "shift_meta": shift_meta,
        "unshifted": unshifted_rows,
        "shifted": shifted_rows,
    }


def _print_table(title: str, rows: List[Dict]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Feature':<18} {'Role':<27} {'Bins':>4} {'KS Stat':>9} {'KS p-val':>10} {'PSI':>8}  Status")
    for r in rows:
        ks_s = f"{r['ks_stat']:.4f}" if r["ks_stat"] is not None else "N/A"
        ks_p = f"{r['ks_pvalue']:.4f}" if r["ks_pvalue"] is not None else "N/A"
        print(
            f"{r['feature']:<18} {r['role']:<27} {r['bins']:>4d} {ks_s:>9} {ks_p:>10} {r['psi']:>8.4f}  {r['status']}"
        )


def main() -> None:
    res = run_drift_analysis()
    sm = res["shift_meta"]
    print(
        f"Missing weather -> train: {res['ref_missing_weather']} | test: {res['test_missing_weather']}"
    )
    print(
        f"Shifted test heavy_rain -> {sm['initial_heavy_rain']} + {sm['relabelled_count']} relabelled = "
        f"{sm['final_heavy_rain']}/{sm['n_rows']} ({sm['final_heavy_share']:.2%})"
    )
    _print_table("(a) Reference (train.csv) vs. Unshifted test.csv", res["unshifted"])
    _print_table("(b) Reference (train.csv) vs. Shifted test copy (+4 km, 25% heavy_rain)", res["shifted"])


if __name__ == "__main__":
    main()