"""Shared feature engineering and preprocessing utilities for Parts B and E."""
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

_RESTAURANTS_CACHE = None

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_freq",
    "distance_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _load_restaurants(path: str = "data/restaurants.csv") -> pd.DataFrame:
    """Load and cache restaurants.csv so training and serving share one lookup."""
    global _RESTAURANTS_CACHE
    if _RESTAURANTS_CACHE is None:
        _RESTAURANTS_CACHE = pd.read_csv(path)
    return _RESTAURANTS_CACHE


def compute_restaurant_freq(train_df: pd.DataFrame) -> Dict[int, int]:
    """Compute restaurant_id order counts strictly from the training set."""
    return train_df["restaurant_id"].value_counts().to_dict()


def get_eta_val_split(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single reusable 80/20 validation split of train.csv for Part B Stage 1."""
    tr_sub, val_sub = train_test_split(train_df, test_size=0.20, random_state=42)
    return tr_sub.reset_index(drop=True), val_sub.reset_index(drop=True)


def build_features(df: pd.DataFrame, freq_counts: Dict[int, int]) -> pd.DataFrame:
    """Engineer leak-free order features using training-only restaurant frequency counts."""
    out = df.copy()

    # (a) Join restaurant metadata (drop overlapping cols first if already joined)
    rest = _load_restaurants()
    overlap = [c for c in ["cuisine", "rating", "avg_prep_min", "price_tier"] if c in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    out = out.merge(rest, on="restaurant_id", how="left")

    # (b) Extract hour and peak-hour flag (19 to 21 inclusive) from order_ts
    ts = pd.to_datetime(out["order_ts"])
    out["hour"] = ts.dt.hour.astype(float)
    out["is_peak_hour"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(float)

    # (c) Cyclical hour encoding
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)

    # (d) Frequency-encode restaurant_id using training-only counts (unseen -> 0)
    out["restaurant_order_freq"] = (
        out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    # (e) Interaction feature (distance_km * rain indicator) and binned distance feature
    weather_str = out["weather"].astype("object")
    is_rain = weather_str.isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = np.where(
        out["distance_km"].isna() | out["weather"].isna(),
        np.nan,
        out["distance_km"].astype(float) * is_rain,
    )

    bands = pd.cut(
        out["distance_km"].astype(float),
        bins=[0.0, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
        right=True,
    )
    out["distance_band"] = bands.astype("object").where(bands.notna(), np.nan)

    # Normalise missing markers for sklearn SimpleImputer compatibility
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("object").where(out[col].notna(), np.nan)
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    return out[ALL_MODEL_FEATURES]


def make_preprocessor(for_linear: bool = False) -> ColumnTransformer:
    """Build ColumnTransformer with imputation, scaling, and one-hot encoding."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ohe = (
        OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        if for_linear
        else OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_full_pipeline(
    estimator, freq_counts: Dict[int, int], for_linear: bool = False
) -> Pipeline:
    """Assemble full leak-free pipeline starting with FunctionTransformer(build_features)."""
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(for_linear=for_linear)),
            ("model", estimator),
        ]
    )