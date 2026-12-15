# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Problem Framing & Class Imbalance Diagnostics

- **Positive class:** `cancelled == 1` (an order cancelled before delivery).
- **Class counts (training set, n=9568):** `626` cancelled (`6.54%`), `8942` completed (`93.46%`).
- **Class counts (test set, n=2392):** `157` cancelled (`6.56%`), `2235` completed (`93.44%`).
- **'Never cancelled' dummy classifier accuracy (test set):** **`0.9344`** (`93.44%`).
- **No-skill Precision-Recall AUC (positive prevalence):** **`0.0656`**.
- **Why PR-AUC beats accuracy and ROC-AUC here:** With roughly 93.5% negative orders, accuracy looks deceptively high even when a model misses every cancellation, and ROC-AUC stays overly optimistic because a large pool of true negatives keeps the false-positive rate tiny even when many false alarms occur. Precision-Recall AUC focuses directly on the rare positive class, measuring how cleanly the model catches true cancellations without flooding operations with false alerts.

## 2. Leakage Audit with Evidence

- **Leaky Logistic Regression test ROC-AUC (including `refund_issued` and `delivery_time_min`):** **`0.9980`** (reporting figure only).
- **Why this is severe target leakage:** `refund_issued` is recorded only after an order fails or is refunded, and `delivery_time_min` is observed only after delivery completes; neither exists at checkout when the cancellation-risk score must trigger proactive outreach. Both columns are removed permanently for every downstream model.

### Leakage & Availability Register (Order-Time Cancellation Risk)

| Column | Kept / Excluded | Reason |
|---|---|---|
| `order_id`, `customer_id` | Excluded | Arbitrary identifiers that do not generalise. |
| `cancelled` | Excluded (Target) | Binary target variable being predicted. |
| `refund_issued` | Excluded (Leakage) | Recorded after order outcome; nearly 1-to-1 proxy for cancellation. |
| `delivery_time_min` | Excluded (Leakage) | Actual total delivery duration observed only after completion. |
| `is_value_outlier` | Excluded | Part A audit flag; raw `order_value_inr` is already provided. |
| `prep_time_min` | **Kept** | Same availability decision as Stage 1: live kitchen prep estimate is available at order placement. |
| `rider_load` | **Kept** | Same availability decision as Stage 1: current fleet dispatch load is available at order placement. |

## 3. Baseline Logistic Regression (Default vs. Class-Weighted)

| Model (Threshold = 0.50, Test Set) | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression (default) | 2229 | 6 | 144 | 13 | 0.6842 | 0.0828 | 0.1477 |
| LogisticRegression (`class_weight='balanced'`) | 1654 | 581 | 41 | 116 | 0.1664 | 0.7389 | 0.2717 |

- **Hand-computation check (default LR):** From `TP=13, FP=6, FN=144` -> hand Precision=`0.6842`, Recall=`0.0828`, F1=`0.1477` (asserted identical to `scikit-learn` within `1e-12`).

### Predicted Probability vs. Hard Class Prediction (5 Test Orders, Default LR @ 0.50)

| `order_id` | True `cancelled` | Predicted Probability | Hard Class (`>= 0.50`) | Note |
|---:|---:|---:|---:|---|
| 107441 | 0 | 0.0000 | 0 | Low risk |
| 100373 | 0 | 0.0361 | 0 | Low risk |
| 100418 | 1 | 0.1522 | 0 | Elevated risk hidden by 0.50 cutoff |
| 100036 | 1 | 0.3705 | 0 | Elevated risk hidden by 0.50 cutoff |
| 108498 | 1 | 0.8155 | 1 | Flagged at 0.50 |

## 4. Stratified 5-Fold Cross-Validation Comparison (5 Approaches)

All five approaches were evaluated on the exact same stratified 5-fold split (`shuffle=True, random_state=42`). Approach (c) applies `SMOTE` strictly inside each training fold via `imblearn.pipeline.Pipeline` so validation folds and the test set are never oversampled.

| Approach | Mean CV Precision | Mean CV Recall | Mean CV F1 | Mean CV PR-AUC | CV PR-AUC Std | Mean CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| (a) LogisticRegression (default) | 0.5052 | 0.0495 | 0.0896 | 0.2625 | 0.0344 | 0.7797 |
| (b) LogisticRegression (class_weight='balanced') | 0.1525 | 0.6822 | 0.2492 | 0.2496 | 0.0293 | 0.7772 |
| (c) LogisticRegression + SMOTE (imblearn) | 0.1556 | 0.6918 | 0.2540 | 0.2503 | 0.0291 | 0.7754 |
| (d) RandomForest (class_weight='balanced') | 0.2728 | 0.3356 | 0.3004 | 0.2434 | 0.0285 | 0.7728 |
| (e) XGBoost (scale_pos_weight) | 0.1798 | 0.5991 | 0.2765 | 0.2541 | 0.0222 | 0.7707 |

- **Selection verdict:** Note: the top two models (`(a) LogisticRegression (default)` at `0.2625` and `(e) XGBoost (scale_pos_weight)` at `0.2541`) differ by `0.0085`, which is less than one fold standard deviation (`0.0344`), so this is a near-tie; following the stated selection rule, `(a) LogisticRegression (default)` is chosen.

## 5. Interpretable Decision Tree, Pruning & Root Gini Verification

| Decision Tree (`criterion='gini'`) | Train PR-AUC | Test PR-AUC | Train - Test Gap |
|---|---:|---:|---:|
| Unpruned (`max_depth=None`) | 1.0000 | 0.0789 | 0.9211 |
| Pruned (`max_depth=4, min_samples_leaf=30`) | 0.2136 | 0.2102 | 0.0034 |

- **Overfitting reduction:** Pruning shrank the train-test PR-AUC gap from `0.9211` down to `0.0034` while improving held-out test PR-AUC.
- **Root Gini impurity verification:** Hand formula `1 - (p0^2 + p1^2)` = `0.122291610` vs. `sklearn` `tree_.impurity[0]` = `0.122291610` (asserted equal within `1e-9`).

### Pruned Decision Tree Rules (Depth <= 4)

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.27
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Business-Cost Threshold Tuning (Training OOF Only)

- **Business cost matrix:** False Negative (missed cancellation) = **INR 120**; False Positive (proactive call) = **INR 15**.
- **Sweep:** `0.05` to `0.95` (step `0.01`) on training out-of-fold probabilities of `(a) LogisticRegression (default)`.
- **Chosen threshold:** **`0.10`** (OOF expected cost = `INR 5667.33` per 1,000 orders vs. `INR 7515.68` at `0.50`), saved to `models/cancel_threshold.json`.
- **Final test-set discrimination (`(a) LogisticRegression (default)`):** Test PR-AUC = **`0.3360`**, Test ROC-AUC = **`0.8061`**.

| Threshold (Test Set) | Cost (INR / 1,000 orders) | Recall | Precision | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned (`0.10`) | 5292.64 | 0.5987 | 0.2166 | 1895 | 340 | 63 | 94 |
| Default (`0.50`) | 7261.71 | 0.0828 | 0.6842 | 2229 | 6 | 144 | 13 |

## 7. Model Explanations with SHAP (`TreeExplainer` on XGBoost)

### Global Top 5 Features by Mean `|SHAP|`

| Rank | Feature | Mean `|SHAP|` (log-odds) |
|---:|---|---:|
| 1 | `rider_load` | 0.4737 |
| 2 | `distance_km` | 0.4244 |
| 3 | `order_value_inr` | 0.4212 |
| 4 | `payment_mode_cod` | 0.3872 |
| 5 | `promo_used` | 0.2279 |

### Local Explanations for Three Test Orders (Additivity Verified vs. Raw Log-Odds Margin)

- **Highest predicted risk (`order_id=101619`, predicted prob = `0.9415`):**
  - Base value (log-odds): `+0.0926` | Sum of SHAP values: `+2.6858` | Reconstructed margin: `+2.7784` vs. XGBoost `output_margin`: `+2.7784` (abs diff = `7.15e-07 < 1e-4`).
  - Top 3 feature contributions: `rider_load` (+1.8855), `payment_mode_cod` (+1.0116), `distance_km` (-0.3158).
  - Operations manager view: predicted risk is 94.1% because `rider_load` (+1.886), `payment_mode_cod` (+1.012) push cancellation odds upward while `distance_km` (-0.316) pull risk down.
- **Median predicted risk (`order_id=106259`, predicted prob = `0.2638`):**
  - Base value (log-odds): `+0.0926` | Sum of SHAP values: `-1.1187` | Reconstructed margin: `-1.0261` vs. XGBoost `output_margin`: `-1.0261` (abs diff = `4.77e-07 < 1e-4`).
  - Top 3 feature contributions: `order_value_inr` (-0.5117), `distance_km` (-0.4674), `avg_prep_min` (+0.3463).
  - Operations manager view: predicted risk is 26.4% because `avg_prep_min` (+0.346) push cancellation odds upward while `order_value_inr` (-0.512), `distance_km` (-0.467) pull risk down.
- **Lowest predicted risk (`order_id=103706`, predicted prob = `0.0189`):**
  - Base value (log-odds): `+0.0926` | Sum of SHAP values: `-4.0435` | Reconstructed margin: `-3.9509` vs. XGBoost `output_margin`: `-3.9509` (abs diff = `7.15e-07 < 1e-4`).
  - Top 3 feature contributions: `rider_load` (-1.1473), `avg_prep_min` (-0.6114), `promo_used` (-0.5739).
  - Operations manager view: predicted risk is very low at 1.9% as `rider_load` (-1.147), `avg_prep_min` (-0.611), `promo_used` (-0.574) all strongly favour order completion.

## 8. Saved Artefacts

- **Pipeline:** `models/cancel_pipeline.joblib` (`0.003` MB, under 25 MB limit; step 1 is `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`).
- **Threshold file:** `models/cancel_threshold.json`.
- **Security reminder:** Never load `.joblib` artefacts from untrusted sources.
