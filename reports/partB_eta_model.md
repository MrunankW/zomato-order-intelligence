# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline

- **Business goal:** Display a reliable delivery-time estimate to customers at checkout.
- **ML problem:** Supervised regression predicting `delivery_time_min` (continuous, in minutes).
- **Primary metric:** Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses more heavily than MAE.
- **Baseline (training-set mean = `53.92` min):** Test RMSE = **`14.7496` minutes** (reporting figure only, never used for model selection).
- **Success criterion:** Reduce test RMSE by at least **30%** relative to baseline (must achieve `<= 10.3247` min).
- **Final result (from `FINAL` row of `experiments/experiment_log.csv`):** Test RMSE = **`4.9170` min** (**66.66% reduction** below baseline) -> **Target met**.

## 2. Feature Engineering, Rank Verification & Leakage Register

- `build_features(df, freq_counts)` in `src/features.py` is wrapped as `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` as step 1 of every saved pipeline. Because `freq_counts` uses only feature counts (`restaurant_id`) and no target information, computing it once on `data/train.csv` and embedding it in the pipeline prevents training-serving skew and target leakage.
- **Linear design-matrix rank check (with intercept column, `drop='first'`):** `matrix_rank = 32`, `X.shape[1] + 1 = 32` -> **Full column rank confirmed**.

### Leakage & Feature Availability Register (`orders.csv`)

| Column | Kept / Excluded | Reason |
|---|---|---|
| `order_id` | Excluded | Arbitrary unique identifier; memorising IDs does not generalise. |
| `customer_id` | Excluded | High-cardinality user ID not used as a raw regression feature. |
| `restaurant_id` | Transformed | Replaced by training-only frequency count (`restaurant_order_freq`) and joined metadata (`restaurants.csv`). |
| `delivery_time_min` | Excluded (Target) | Target variable being predicted. |
| `cancelled` | Excluded (Leakage) | Only known after order outcome, unavailable at ETA prediction time. |
| `refund_issued` | Excluded (Leakage) | Post-outcome financial action recorded after delivery/cancellation. |
| `is_value_outlier` | Excluded | Part A audit flag; raw `order_value_inr` is already provided. |
| `prep_time_min` | **Kept** | Available at order placement from live kitchen-prep estimation telemetry; Part E serving schema includes it. |
| `rider_load` | **Kept** | Available at order placement from real-time fleet dispatch state; Part E serving schema includes it. |

## 3. Linear Regression & KNN Cross-Validation

- **Baseline one-hot categories dropped (`drop='first'`):** `{'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'distance_band': 'long'}`.
- **Top 3 Linear Regression coefficients (by absolute value; numeric features are standardised per 1 SD, categorical dummies are differences from their baseline category):**

| Feature | Coefficient (min) | Interpretation |
|---|---:|---|
| `weather_heavy_rain` | +14.0817 | Difference of +14.08 min relative to baseline `weather=clear`. |
| `distance_km` | +10.9922 | A 1-SD increase in `distance_km` changes predicted ETA by +10.99 min. |
| `weather_rain` | +6.0134 | Difference of +6.01 min relative to baseline `weather=clear`. |

### KNN 5-Fold Cross-Validation (`k` from 3 to 31, odd)

| k | Mean CV RMSE (min) | CV Std (min) |
|---:|---:|---:|
| 3 | 7.7817 | 0.1604 |
| 5 | 7.3606 | 0.2055 |
| 7 | 7.2028 | 0.2531 |
| 9 | 7.1281 | 0.2404 |
| 11 | 7.0964 | 0.2262 |
| 13 | 7.1074 | 0.2331 |
| 15 | 7.0967 | 0.2321 |
| 17 | 7.1089 | 0.2436 |
| 19 | 7.1085 | 0.2429 |
| 21 | 7.1156 | 0.2395 |
| 23 | 7.1284 | 0.2412 |
| 25 | 7.1408 | 0.2364 |
| 27 | 7.1566 | 0.2379 |
| 29 | 7.1643 | 0.2405 |
| 31 | 7.1868 | 0.2327 |

- Selected KNN `k = 11` (mean CV RMSE = `7.0964` min).

## 4. Regularisation (Ridge, Lasso, ElasticNet)

| Model | Chosen Alpha | Mean CV RMSE (min) | CV Std (min) | Val RMSE (min) |
|---|---:|---:|---:|---:|
| Ridge | 0.59948 | 4.7934 | 0.1469 | 4.7869 |
| Lasso | 0.01292 | 4.7917 | 0.1484 | 4.7770 |
| ElasticNet | 0.00100 | 4.7932 | 0.1475 | 4.7853 |

- **Lasso exact-zero coefficients (11 features):** `['items', 'price_tier', 'hour_sin', 'hour_cos', 'city_Mumbai', 'city_Pune', 'payment_mode_cod', 'payment_mode_wallet', 'cuisine_Pizza', 'cuisine_South Indian', 'distance_band_medium']` (any zeroed dummy indicates no difference from its baseline category).
- **Why Lasso zeros coefficients while Ridge does not:** Lasso's L1 penalty creates a diamond-shaped constraint region whose sharp corners lie directly on the coordinate axes, causing optimal solutions to hit exact zero; Ridge's L2 penalty forms a smooth sphere that shrinks coefficients asymptotically toward zero without setting them exactly to zero.

## 5. Tree Ensembles (Single 80/20 ETA Validation Split, `seed=42`)

- **Random Forest (OOB on 80% split):** OOB $R^2$ = `0.8677` | Validation Split $R^2$ = `0.8647` | Test $R^2$ (reporting only) = `0.8649`.
- **XGBoost (early stopping on validation split only):** Best iteration = `150`, Validation RMSE = `4.9237` min.

### Top 5 Random Forest Feature Importances

| Rank | Impurity-Based Feature | Impurity Score | Permutation-Based Feature | Permutation Score (RMSE increase) |
|---:|---|---:|---|---:|
| 1 | `distance_km` | 0.6561 | `distance_km` | 10.2220 |
| 2 | `prep_time_min` | 0.1492 | `prep_time_min` | 3.2584 |
| 3 | `distance_x_rain` | 0.0590 | `distance_x_rain` | 1.5669 |
| 4 | `rider_load` | 0.0271 | `rider_load` | 0.7370 |
| 5 | `is_peak_hour` | 0.0229 | `is_peak_hour` | 0.7228 |

- **Why the two rankings can disagree:** Impurity importance is computed on training splits and favours continuous or high-cardinality features with many split points, whereas permutation importance measures the actual degradation in held-out validation RMSE when a feature's signal is broken.

## 6. Tuning & Experiment Summary

- Full experiment tracking (13 runs, SHA-256 `data_version = 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`) is recorded in `experiments/experiment_log.csv` with test metrics populated strictly in the single `FINAL` row.
- **Winning model:** `Lasso` (`params = {'alpha': 0.012915}`), chosen strictly by lowest 5-fold CV RMSE (`4.7917 +/- 0.1484` min; validation RMSE = `4.7770` min).
- **Final test-set metrics:** RMSE = **`4.9170` min**, MAE = **`3.5303` min**, $R^2$ = **`0.8889`**.

## 7. Residual & Segment Analysis (Test Set)

- **Overall test residuals (`actual - predicted`):** Mean = `-0.0465` min, Std = `4.9178` min.

### Test RMSE by City

| City | Orders | Test RMSE (min) | Residual Std (min) |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.6189 | 4.6231 |
| Delhi | 450 | 4.7368 | 4.7413 |
| Hyderabad | 426 | 4.9272 | 4.9329 |
| Mumbai | 525 | 4.8209 | 4.8255 |
| Pune | 473 | 5.4673 | 5.4599 |

### Test RMSE by Distance Band & Missing Distance

| Distance Band | Orders | Test RMSE (min) | Residual Std (min) |
|---|---:|---:|---:|
| short (0-3 km] | 950 | 3.5891 | 3.5909 |
| medium (3-7 km] | 1021 | 4.1981 | 4.1917 |
| long (>7 km) | 330 | 5.5863 | 5.5865 |
| distance missing | 91 | 13.7879 | 13.8340 |

- **Error spread across distance:** Residual standard deviation **widens** with distance (`short`: `3.59` min -> `medium`: `4.19` min -> `long`: `5.59` min). Because uncertainty grows on longer routes, the UI should show a wider ETA range (e.g., `+/- 6-8 min`) for long-distance orders rather than a false-precision single minute.
- **Business translation:** A typical delivery-time estimate is off by about **3.5 minutes** (MAE) with an RMSE of **4.9 minutes**.
- **Limitations:** The model is least reliable on the **`distance missing`** segment (where median distance imputation cannot recover actual route length) and long-distance orders where traffic/weather variance compounds. It also assumes `prep_time_min` and `rider_load` estimates at checkout accurately reflect real-time kitchen and fleet state.

## 8. Saved Artefact & Security Note

- **Path:** `models/eta_pipeline.joblib` (`0.003` MB, well under the 25 MB limit).
- **SHA-256:** `6be8fbe772e23b7c8df52c257f3b3d935cfb3e78441338d8dee364fab7ded215`
- **Smoke test:** Reloaded pipeline and verified identical predictions on the first 5 rows of `data/test.csv` within `1e-9`.
- **Security warning:** `joblib` uses Python `pickle` under the hood and can execute arbitrary code during deserialisation; **never load a `.joblib` model file from an untrusted source**.
