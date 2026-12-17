# Part E — Serving, MLOps, Monitoring & Responsible AI

## 1. Serving, Packaging, Release Gates & Monitoring Overview

- **FastAPI service (`app/main.py`):** Exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`. Both joblib pipelines start with `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, guaranteeing zero training-serving skew.
- **Verification evidence:** Full command outputs for `tests/api_checks.py` (`exit 0`, max offline parity diff `0.00e+00 < 1e-9`), `mlops/pipeline_gates.py` (passing `exit 0` and failing constant-feature `exit 1`), Docker packaging note, 200-request latency distribution (`P50 / P95 / P99`), and 20 sanitized JSONL log lines are recorded in **`docs/verification_log.md`**.

---

## 2. Drift Detection (`mlops/drift.py`, Task 5)

Reference distribution: `data/train.csv` (`9,568` rows, `193` missing `weather`). Unshifted comparison: `data/test.csv` (`2,392` rows, `46` missing `weather`). Shifted comparison: test copy with `distance_km + 4` and `414` non-`heavy_rain` rows (including missing rows, `seed=42`) relabelled to `heavy_rain`, bringing `heavy_rain` from `184` to `598/2392` (`25.00%`). Duplicate quantile edges are dropped (so binary `promo_used` collapses to `1` bin with `PSI = 0.0000`), and `1e-4` smoothing is applied to empty bins.

### (a) Reference (`data/train.csv`) vs. Unshifted `data/test.csv`

| Feature | Model Feature Status | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |
|---|---|---:|---:|---:|---:|---|
| `items` | ETA & Cancel-Risk model feature | 6 | 0.0080 | 0.9996 | 0.0007 | **no drift** |
| `order_value_inr` | ETA & Cancel-Risk model feature | 10 | 0.0133 | 0.8861 | 0.0017 | **no drift** |
| `distance_km` | ETA & Cancel-Risk model feature | 10 | 0.0142 | 0.8471 | 0.0031 | **no drift** |
| `prep_time_min` | ETA & Cancel-Risk model feature | 10 | 0.0144 | 0.8324 | 0.0030 | **no drift** |
| `rider_load` | ETA & Cancel-Risk model feature | 5 | 0.0048 | 1.0000 | 0.0009 | **no drift** |
| `promo_used` | ETA & Cancel-Risk model feature | 1 | 0.0080 | 0.9996 | 0.0000 | **no drift** |
| `weather` | ETA & Cancel-Risk (categorical) | 4 | N/A | N/A | 0.0007 | **no drift** |

### (b) Reference (`data/train.csv`) vs. Shifted Test Copy (`+4 km`, `25% heavy_rain`)

| Feature | Model Feature Status | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |
|---|---|---:|---:|---:|---:|---|
| `items` | ETA & Cancel-Risk model feature | 6 | 0.0080 | 0.9996 | 0.0007 | **no drift** |
| `order_value_inr` | ETA & Cancel-Risk model feature | 10 | 0.0133 | 0.8861 | 0.0017 | **no drift** |
| `distance_km` | ETA & Cancel-Risk model feature | 10 | 0.6178 | 0.0000 | 4.8945 | **significant drift** |
| `prep_time_min` | ETA & Cancel-Risk model feature | 10 | 0.0144 | 0.8324 | 0.0030 | **no drift** |
| `rider_load` | ETA & Cancel-Risk model feature | 5 | 0.0048 | 1.0000 | 0.0009 | **no drift** |
| `promo_used` | ETA & Cancel-Risk model feature | 1 | 0.0080 | 0.9996 | 0.0000 | **no drift** |
| `weather` | ETA & Cancel-Risk (categorical) | 4 | N/A | N/A | 0.2326 | **significant drift** |

### Retraining Rule

If any active model input exceeds **`PSI > 0.20`** (significant drift) for two consecutive daily windows—or if two or more inputs remain in the **`0.10 <= PSI <= 0.20`** monitor band alongside a 10% degradation in live ETA RMSE or cancel-risk PR-AUC—the team triggers an automated retraining pipeline on the latest 60-day sliding window. No retrained artefact is promoted to production until it clears all three gates in `mlops/pipeline_gates.py` and beats the incumbent challenger on a held-out recent week.

---

## 3. Responsible AI — Fairness Audit by City (Task 6i)

Evaluated on `data/test.csv` (`n = 2,392`) using the deployed cancel-risk pipeline (`(a) LogisticRegression (default)`) at the cost-optimal threshold **`0.10`**.

| City | Test Orders | True Cancellations | Selection Rate | True-Positive Rate (TPR) | False-Positive Rate (FPR) | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6897 | 0.1411 | 0.2632 |
| Mumbai | 525 | 29 | 0.2190 | 0.6552 | 0.1935 | 0.1652 |
| Pune | 473 | 41 | 0.1649 | 0.5366 | 0.1296 | 0.2821 |

### Aggregate Fairness Metrics Across the 5 Cities

| Metric | Value | Interpretation / Threshold |
|---|---:|---|
| Demographic Parity Difference (`max SR - min SR`) | `0.0679` | Spread in positive flag rates across cities |
| Equal-Opportunity Difference (`max TPR - min TPR`) | `0.1531` | Spread in recall of true cancellations across cities |
| Selection Ratio (`min SR / max SR`) | **`0.6899`** | **`FLAGGED (< 0.80)`** (four-fifths rule `< 0.80`) |

- **Honest interpretation:** Each city contains only **24 to 38 true cancellations** in the test set, so a shift of just 3–4 orders moves a city's TPR by ~10 percentage points—meaning part of the observed equal-opportunity spread reflects small-sample variance rather than systematic bias. Even so, monitoring the selection ratio against the `0.80` rule catches whether any single city receives disproportionately more or fewer proactive interventions.
- **Proposed mitigation & trade-off:** Apply **city-specific calibrated thresholds** (post-processing equal-opportunity / demographic-parity adjustment on out-of-fold validation predictions) or drop `city` if regional base rates should not drive outreach. **Trade-off:** Enforcing tighter parity across cities slightly increases overall expected INR cost per 1,000 orders and reduces global precision in lower-risk cities where more benign orders get confirmation pings.

---

## 4. Responsible AI — Privacy Inventory & Logging Decision (Task 6ii)

- **Pseudonymisation:** Replacing direct identifiers with a reversible token or keyed hash so records can still be linked to an individual only by someone holding the separate secret mapping key.
- **Anonymisation:** Permanently stripping, aggregating, or perturbing personal attributes so that an individual can no longer be singled out or re-identified by any reasonable means.

### Complete Column & Key Classification Across All Generated Data Files

| Data File | Column / Key | Privacy Class | Rationale |
|---|---|---|---|
| `data/orders.csv` | `order_id` | **Direct identifier** | Uniquely identifies a single customer transaction and links across tables. |
| `data/orders.csv` | `customer_id` | **Direct identifier** | Uniquely identifies a customer account across orders and profiles. |
| `data/orders.csv` | `restaurant_id` | **Quasi-identifier** | Identifies the merchant; combined with time and city it narrows down a specific customer order. |
| `data/orders.csv` | `order_ts` | **Quasi-identifier** | Exact timestamp can re-identify an individual when joined with city or merchant logs. |
| `data/orders.csv` | `city` | **Quasi-identifier** | Geographic attribute that narrows down individuals when combined with other fields. |
| `data/orders.csv` | `items` | **Quasi-identifier** | Basket item count can act as a weak re-identification signal alongside timestamp. |
| `data/orders.csv` | `order_value_inr` | **Quasi-identifier** | Exact rupee spend is highly distinctive when combined with merchant and time. |
| `data/orders.csv` | `distance_km` | **Quasi-identifier** | Delivery distance approximates customer home/office radius from a known restaurant. |
| `data/orders.csv` | `prep_time_min` | **Non-identifying** | Operational kitchen preparation duration. |
| `data/orders.csv` | `rider_load` | **Non-identifying** | Aggregate delivery-fleet load metric. |
| `data/orders.csv` | `weather` | **Quasi-identifier** | Location-time proxy that helps narrow down when and where an order occurred. |
| `data/orders.csv` | `payment_mode` | **Quasi-identifier** | Behavioural payment trait that can aid singling out when paired with basket size. |
| `data/orders.csv` | `promo_used` | **Non-identifying** | Binary flag for whether a discount code was applied. |
| `data/orders.csv` | `delivery_time_min` | **Non-identifying** | Operational delivery duration target. |
| `data/orders.csv` | `cancelled` | **Non-identifying** | Binary operational order outcome target. |
| `data/orders.csv` | `refund_issued` | **Non-identifying** | Post-order operational refund indicator. |
| `data/restaurants.csv` | `restaurant_id` | **Quasi-identifier** | Identifies the merchant; combined with time and city it narrows down a specific customer order. |
| `data/restaurants.csv` | `cuisine` | **Non-identifying** | Restaurant cuisine category attribute. |
| `data/restaurants.csv` | `rating` | **Non-identifying** | Integer 1-5 restaurant satisfaction score. |
| `data/restaurants.csv` | `avg_prep_min` | **Non-identifying** | Merchant-level average kitchen preparation time. |
| `data/restaurants.csv` | `price_tier` | **Non-identifying** | Merchant-level pricing tier. |
| `data/customers.csv` | `customer_id` | **Direct identifier** | Uniquely identifies a customer account across orders and profiles. |
| `data/customers.csv` | `city` | **Quasi-identifier** | Geographic attribute that narrows down individuals when combined with other fields. |
| `data/customers.csv` | `monthly_orders` | **Quasi-identifier** | Distinctive user-level ordering frequency profile. |
| `data/customers.csv` | `avg_order_value_inr` | **Quasi-identifier** | Distinctive customer spending profile. |
| `data/customers.csv` | `promo_share` | **Quasi-identifier** | Distinctive customer promotional usage ratio. |
| `data/customers.csv` | `late_night_share` | **Quasi-identifier** | Behavioural schedule signature that can narrow down a user. |
| `data/interactions.csv` | `user_id` | **Direct identifier** | Uniquely identifies a user across restaurant rating history. |
| `data/interactions.csv` | `restaurant_id` | **Quasi-identifier** | Identifies the merchant; combined with time and city it narrows down a specific customer order. |
| `data/interactions.csv` | `rating` | **Non-identifying** | Integer 1-5 restaurant satisfaction score. |
| `data/tickets.csv` | `ticket_id` | **Direct identifier** | Uniquely identifies an individual customer support case. |
| `data/tickets.csv` | `text` | **Quasi-identifier** | Free-text support complaint may contain incidental order details or personal phrasing. |
| `data/tickets.csv` | `category` | **Non-identifying** | High-level support ticket routing label. |
| `data/anomaly_truth.csv` | `order_id` | **Direct identifier** | Uniquely identifies a single customer transaction and links across tables. |
| `data/help_center.json` | `doc_id` | **Non-identifying** | Public help-centre policy identifier (e.g., ZPOL-RF-01). |
| `data/help_center.json` | `text` | **Non-identifying** | Public company policy document text with no personal data. |
| `data/golden_set.json` | `question` | **Non-identifying** | Synthetic benchmark evaluation question with no personal data. |
| `data/golden_set.json` | `expected_doc_id` | **Non-identifying** | Ground-truth help-centre policy ID for evaluation. |

### Prediction Log Identifier Decision

**Decision: Do NOT store user, customer, or order identifiers in `logs/predictions.jsonl` at all** (not even pseudonymised). Operational monitoring only needs `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` to compute P99 latency, error counts, and rolling flag rates; omitting identifiers entirely eliminates breach exposure, simplifies GDPR/DPDP right-to-erasure compliance, and removes key-management overhead for pseudonym lookup tables. If a specific dispute requires tracing an order, engineers can correlate via the separate access-controlled order database rather than telemetry logs.

---

## 5. Responsible AI — Human Oversight Policy (Task 6iv)

Thresholds are anchored directly to the Part B Stage 2 cost sweep (`cost_FN = INR 120`, `cost_FP = INR 15`, optimal cutoff = `0.10`), splitting flagged orders into an automated confirmation band (`0.10 <= p < 0.25`) and a high-risk human escalation band (`p >= 0.25`).

| Cancel-Risk Band | Probability Threshold | Automated / Human Action | Expected Orders / 1,000 | Observed Cancel Rate | Cost Implication (per 1,000 Orders) |
|---|---|---|---:|---:|---|
| **Low risk** | `p < 0.10` | No action (standard automated fulfilment) | 818.6 | 3.22% | INR 0 intervention spend; ~26.3 unflagged cancellations/1k (~INR 3,161 unavoidable FN exposure). |
| **Medium risk** | `0.10 <= p < 0.25` | Automated proactive confirmation message in app/WhatsApp | 134.2 | 15.58% | ~INR 2,013/1k direct outreach cost (INR 15/order), intercepting ~20.9 true cancellations/1k (potential INR 2,508 saved). |
| **High risk** | `p >= 0.25` | Human support specialist outbound call & kitchen check-in | 47.2 | 38.94% | ~INR 1,890/1k direct outreach cost (INR 40/order), intercepting ~18.4 true cancellations/1k (potential INR 2,207 saved). |

---

## 6. Linked Governance Documentation (Task 6iii)

- **ETA Model Card:** `docs/model_card_eta.md`
- **Cancellation-Risk Model Card:** `docs/model_card_cancel_risk.md`
- **Architecture Decision Records & Risk Register:** `docs/decisions.md`
- **Verification & Monitoring Log:** `docs/verification_log.md`
