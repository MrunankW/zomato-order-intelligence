# Part C — Customer Segmentation, Anomaly Detection & Restaurant Recommendation

## 1. Customer Segmentation (`K-Means`, `K = 2` to `7`)

The four behavioural columns of `data/customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were standardised with `StandardScaler` prior to running `KMeans(n_init=10, random_state=42)`.

| K | Within-Cluster Sum of Squares (WCSS) | Dunn Index (min inter / max intra) |
|---:|---:|---:|
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

- **Chosen `K = 3` Justification:** WCSS drops sharply from `K=2` (`3587.0`) to `K=3` (`900.6`, a `74.9%` reduction), after which additional clusters flatten out into an elbow (`K=4` drops only `9.9%`). Concurrently, the Dunn index peaks at **`K=3` (`0.3342`)** and drops for `K >= 4`, confirming that three clusters maximise inter-cluster separation relative to intra-cluster diameter.

## 2. Segment Profiles & PCA Dimensionality Reduction

### Segment Profiles (Original Unscaled Means)

| Segment | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Concrete Business Action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | **High-Value Late-Night Diners** | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Prioritise late-night rider supply and offer curated premium supper bundles without heavy discounting. |
| 1 | **Occasional Value Diners** | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Run targeted weekday combo nudges and low-minimum-order reactivation offers to lift monthly order frequency. |
| 2 | **Frequent Promo-Driven Regulars** | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Migrate from ad-hoc promo codes into a Gold membership tier to preserve frequency while protecting unit margins. |

### PCA Explained Variance (`StandardScaler` 4 Features)

| Component | Explained Variance Ratio | Cumulative Variance Ratio |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of explained-variance ratios:** `1.000000` (asserted equal to `1.0` within `1e-6`).
- **Components needed for >= 95% variance:** **`3` components** (`97.24%` cumulative variance).

### Cluster Centroids in 2D PCA Space

| Segment | Business Name | PC1 | PC2 |
|---:|---|---:|---:|
| 0 | High-Value Late-Night Diners | +1.4340 | +2.2305 |
| 1 | Occasional Value Diners | -1.5106 | +0.0398 |
| 2 | Frequent Promo-Driven Regulars | +1.2697 | -1.2700 |

- **Limitation of PCA on these data:** PCA is strictly a linear projection, so it cannot capture non-linear relationships or curved cluster boundaries among customer habits. Furthermore, each principal component blends all four behavioural metrics into an abstract linear axis, sacrificing direct operational interpretability compared with raw features like `avg_order_value_inr` and `promo_share`.

## 3. Anomaly Detection on Cleaned Orders (`n = 11,960`)

Evaluated on the combined cleaned orders (`data/train.csv` + `data/test.csv`, missing numeric values imputed with column medians) against `data/anomaly_truth.csv` (`120` injected anomalous orders present after Part A cleaning).

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| (a) Z-score (`|z| > 3` on `order_value_inr`) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR Rule (`1.5 * IQR` on `order_value_inr`) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation Forest (`contamination=0.01`, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation Forest Contamination Sensitivity & Deployment Verdict

| Isolation Forest Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| `0.005` | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| `0.01` | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| `0.02` | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment Recommendation & Z-Score Limits (102 words):**

Based on the benchmark table, I would deploy the z-score rule on `order_value_inr` (F1 = 1.0000) as the primary abnormal-basket screen, paired with Isolation Forest (`contamination=0.01`, F1 = 0.9750) when multivariate anomalies across distance or prep time matter. Z-score rules normally fail under strong skew and masking—where extreme outliers inflate the mean and standard deviation so moderate anomalies slip past `|z| > 3`. Both conditions are present here: Part A measured severe right-skewness (`10.58`) in `order_value_inr`, inflating the 3-sigma cutoff to INR 9,183. Z-score still scores F1 = 1.0000 only because injected baskets start at INR 14,000, leaving a wide empty gap.

## 5. Item-Based Collaborative Filtering (`interactions.csv`)

- **Rating panel size & sparsity:** `19,694` ratings across `2,996` users and `80` restaurants -> **Sparsity = `0.9178` (`91.78%`)**.
- **Neighbour prediction rule:** Mean-centre each user's training ratings, compute item-item cosine similarity (unrated = `0`), keep at most the top `10` restaurants rated by user `u` with strictly positive similarity to target `i` (ties broken by smaller `restaurant_id`), and predict `user_mean + sum(sim * centred_rating) / sum(|sim|)` (falling back to `user_mean` if no positive neighbour exists, or `global_mean` for unseen users).

### Held-Out Test RMSE (80/20 Random Split, `seed = 42`)

| Predictor | Test RMSE |
|---|---:|
| (i) Global-Mean Predictor (`mean = 2.9384`) | 1.1751 |
| (ii) Item-Based Collaborative Filtering (`max 10 positive neighbours`) | 1.0055 |

- **Comparison & sparsity insight:** The **item-based predictor** achieves a lower RMSE (`1.0055` vs. `1.1751`, reducing error by `14.4%`). Even at **`91.78%` sparsity**, having only 80 restaurants means each restaurant averages nearly 200 training ratings, giving dense item-to-item co-rating overlap so cuisine taste clusters transfer reliably across items.

### Top-5 Restaurant Recommendations (Refit on 100% of `interactions.csv`, Excluding Already-Rated Restaurants)

#### User `1` (Rated `7` restaurants; User Mean = `2.1429`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating |
|---:|---:|---|---:|
| 1 | 71 | Chinese | 2.469076 |
| 2 | 58 | Chinese | 2.343936 |
| 3 | 56 | Biryani | 2.288605 |
| 4 | 46 | Biryani | 2.282392 |
| 5 | 6 | Chinese | 2.278685 |

#### User `2` (Rated `6` restaurants; User Mean = `3.0000`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating |
|---:|---:|---|---:|
| 1 | 42 | Biryani | 4.781524 |
| 2 | 68 | Biryani | 4.723649 |
| 3 | 10 | Chinese | 4.698831 |
| 4 | 8 | Chinese | 4.680101 |
| 5 | 59 | Biryani | 4.644614 |

#### User `3` (Rated `3` restaurants; User Mean = `2.6667`)

| Rank | `restaurant_id` | Cuisine | Predicted Rating |
|---:|---:|---|---:|
| 1 | 1 | Desserts | 4.000000 |
| 2 | 11 | Pizza | 4.000000 |
| 3 | 12 | Pizza | 4.000000 |
| 4 | 13 | Pizza | 4.000000 |
| 5 | 14 | Desserts | 4.000000 |

