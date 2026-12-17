# Model Card — Cancellation-Risk Classifier (`cancel-logreg-v1.0`)

## 1. Model Overview & Intended Use
- **Model type:** Scikit-learn Pipeline (`build_features` -> `ColumnTransformer` -> `(a) LogisticRegression (default)`) saved at `models/cancel_pipeline.joblib` with cost-tuned threshold `0.10` (`models/cancel_threshold.json`).
- **Intended use:** Estimate order cancellation probability at placement time via `POST /predict/cancel-risk` to trigger supportive interventions (automated confirmation pings or human support check-ins).
- **Out-of-scope uses:** Never to automatically block customer accounts, deny cash-on-delivery silently without recourse, or penalise customers based on city.

## 2. Training Data
- **Source:** Chronological split of cleaned orders (`data/train.csv`, `n = 9,568`; `data/test.csv`, `n = 2,392`, positive cancellation rate = `6.56%`).
- **Leakage prevention:** Post-outcome variables (`refund_issued`, `delivery_time_min`) were proven leaky (`ROC-AUC = 0.9980`) and permanently excluded.

## 3. Evaluation Metrics (Held-Out Test Set)
- **Overall Test PR-AUC:** `0.3360` | **ROC-AUC:** `0.8061` | **Recall @ 0.10:** `0.5987` | **Precision @ 0.10:** `0.2166`.
- **Business impact:** Reduces expected operating cost from `INR 7,261.71` (at `0.50`) down to **`INR 5,292.64` per 1,000 orders**.

### Performance by City (at Threshold `0.10`)
| City | Orders | True Cancellations | Selection Rate | TPR (Recall) | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6897 | 0.1411 | 0.2632 |
| Mumbai | 525 | 29 | 0.2190 | 0.6552 | 0.1935 | 0.1652 |
| Pune | 473 | 41 | 0.1649 | 0.5366 | 0.1296 | 0.2821 |

### Performance by Weather (at Threshold `0.10`)
| Weather | Orders | True Cancellations | PR-AUC | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| `clear` | 1670 | 102 | 0.3017 | 0.5784 | 0.2169 |
| `rain` | 492 | 25 | 0.2845 | 0.4400 | 0.1864 |
| `heavy_rain` | 184 | 28 | 0.4966 | 0.8214 | 0.2347 |
| `missing` | 46 | 2 | 0.5370 | 0.5000 | 0.2000 |

## 4. Limitations & Ethical Considerations
- **High false-positive volume by design:** Because a missed cancellation (`INR 120`) costs 8x an intervention (`INR 15`), the `0.10` cutoff intentionally flags ~18% of orders to catch ~60% of cancellations. Interventions must therefore stay lightweight and polite, never punitive.
- **Small per-city sample sizes:** With only 24–38 positive test cases per city, fairness gaps must be re-checked continuously on larger production windows.
- **Human-in-the-loop boundary:** Only orders in the top risk band (`p >= 0.25`) escalate to human support calls; lower tiers remain non-intrusive.
