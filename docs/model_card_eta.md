# Model Card — Delivery ETA Predictor (`eta-lasso-v1.0`)

## 1. Model Overview & Intended Use
- **Model type:** Scikit-learn Pipeline (`build_features` -> `ColumnTransformer` -> `Lasso`) saved at `models/eta_pipeline.joblib`.
- **Intended use:** Predict expected food delivery time in minutes (`delivery_time_min`) at checkout and order-tracking screens via `POST /predict/eta`.
- **Out-of-scope uses:** Not intended for rider payroll penalties, automated disciplinary action, or non-food courier logistics.

## 2. Training Data
- **Source:** Cleaned Zomato synthetic order dataset (`data/train.csv`, `n = 9,568`, chronological 80/20 split with `data/test.csv`, `n = 2,392`).
- **Leakage prevention:** Post-delivery variables (`cancelled`, `refund_issued`) are excluded; restaurant frequency encoding and imputation statistics are fitted strictly on training data and persisted inside the pipeline.

## 3. Evaluation Metrics (Held-Out Test Set)
- **Overall Test RMSE:** `4.9170` min | **MAE:** `3.5303` min | **R2:** `0.8889`.

### Performance by City
| City | Orders | Test RMSE (min) | Test MAE (min) |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.619 | 3.467 |
| Delhi | 450 | 4.737 | 3.366 |
| Hyderabad | 426 | 4.927 | 3.414 |
| Mumbai | 525 | 4.821 | 3.552 |
| Pune | 473 | 5.467 | 3.836 |

### Performance by Weather
| Weather | Orders | Test RMSE (min) | Test MAE (min) |
|---|---:|---:|---:|
| `clear` | 1670 | 4.911 | 3.483 |
| `rain` | 492 | 4.952 | 3.592 |
| `heavy_rain` | 184 | 4.603 | 3.611 |
| `missing` | 46 | 5.880 | 4.255 |

## 4. Limitations & Ethical Considerations
- **Linear structure:** `Lasso` captures additive effects cleanly but cannot model sudden non-linear traffic jams, road closures, or festival surges without explicit interaction features.
- **Distribution shift:** As shown in `mlops/drift.py`, sustained increases in delivery radius or monsoon `heavy_rain` frequency shift errors rapidly and require retraining.
- **Human impact:** Chronically under-predicting ETA pressures riders to speed; ETA promises should always include a safe operational buffer and never penalise riders for severe weather delays.
