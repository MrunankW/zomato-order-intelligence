"""Part A cleaning, validation, outlier flagging, and imputation utilities."""
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd

MISSING_TRACK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def _count_missing(df: pd.DataFrame) -> int:
    """Count total missing cells across the 4 tracked columns."""
    return int(df[MISSING_TRACK_COLS].isna().sum().sum())


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders keeping literal 'NA' as text until cleaning step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def clean_orders(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict]]:
    """Apply cleaning steps 1-4 in exact order and return cleaned df + step log."""
    log = [
        {"step": "Raw data loaded", "rows": len(df), "missing_cells": _count_missing(df)}
    ]
    out = df.copy()

    # Step 1: Remove exact duplicate rows, keeping the first occurrence
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    log.append(
        {"step": "1. Remove exact duplicates", "rows": len(out), "missing_cells": _count_missing(out)}
    )

    # Step 2: Standardise strings and convert literal 'NA' in weather to true NaN
    out["city"] = (
        out["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    )
    out["weather"] = out["weather"].replace({"NA": np.nan})
    log.append(
        {"step": "2. Standardise strings & weather NA", "rows": len(out), "missing_cells": _count_missing(out)}
    )

    # Step 3: Correct types (order_value_inr -> float, order_ts -> datetime via explicit formats)
    out["order_value_inr"] = (
        out["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts_str = out["order_ts"].astype(str).str.strip()
    is_iso = ts_str.str.contains("-", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    parsed_ts.loc[is_iso] = pd.to_datetime(ts_str.loc[is_iso], format="%Y-%m-%d %H:%M")
    parsed_ts.loc[~is_iso] = pd.to_datetime(ts_str.loc[~is_iso], format="%d/%m/%Y %H:%M")
    out["order_ts"] = parsed_ts

    num_cols = [
        "items", "distance_km", "prep_time_min", "rider_load",
        "delivery_time_min", "cancelled", "refund_issued"
    ]
    for col in num_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    log.append(
        {"step": "3. Correct types & parse timestamps", "rows": len(out), "missing_cells": _count_missing(out)}
    )

    # Step 4: Remove impossible values (items == 0 or negative distance_km; keep NaN distance_km)
    valid_mask = (out["items"] >= 1) & (out["distance_km"].isna() | (out["distance_km"] > 0))
    out = out.loc[valid_mask].reset_index(drop=True)
    log.append(
        {"step": "4. Remove impossible values", "rows": len(out), "missing_cells": _count_missing(out)}
    )

    return out, log


def assert_clean(df: pd.DataFrame) -> None:
    """Assert all post-cleaning data invariants and fail loudly if violated."""
    assert df.duplicated().sum() == 0, "Duplicate rows remain after cleaning!"
    assert set(df["city"].unique()) == VALID_CITIES, f"Unexpected cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "Found orders with items < 1!"
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance_km!"
    assert df["order_ts"].notna().all(), "Found unparsed order_ts values!"
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), "Timestamp before 2026-01-01!"
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), "Timestamp after 2026-04-30!"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric!"


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Compute IQR fences on train['order_value_inr'] only and flag both splits."""
    q1 = float(train["order_value_inr"].quantile(0.25))
    q3 = float(train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr

    tr, te = train.copy(), test.copy()
    tr["is_value_outlier"] = ((tr["order_value_inr"] < low_fence) | (tr["order_value_inr"] > high_fence)).astype(int)
    te["is_value_outlier"] = ((te["order_value_inr"] < low_fence) | (te["order_value_inr"] > high_fence)).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "low_fence": low_fence,
        "high_fence": high_fence,
        "train_flagged": int(tr["is_value_outlier"].sum()),
        "test_flagged": int(te["is_value_outlier"].sum()),
    }
    return tr, te, stats


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Learn medians (numeric) and mode (weather) on train only and apply to both."""
    tr, te = train.copy(), test.copy()
    numeric_cols = ["distance_km", "prep_time_min", "rider_load"]
    learned = {}

    for col in numeric_cols:
        med = float(tr[col].median())
        learned[col] = med
        tr[col] = tr[col].fillna(med)
        te[col] = te[col].fillna(med)

    weather_mode = str(tr["weather"].mode().iloc[0])
    learned["weather"] = weather_mode
    tr["weather"] = tr["weather"].fillna(weather_mode)
    te["weather"] = te["weather"].fillna(weather_mode)

    assert tr.isna().sum().sum() == 0, "Missing values remain in train_imputed!"
    assert te.isna().sum().sum() == 0, "Missing values remain in test_imputed!"
    return tr, te, learned