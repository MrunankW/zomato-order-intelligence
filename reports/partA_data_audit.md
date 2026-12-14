# Part A — Data Foundation and Statistical Audit

All exploratory statistics, outlier fences, imputation parameters, and hypothesis tests below were computed strictly on the training split (`80%`, `seed=42`) so `data/test.csv` and `data/test_imputed.csv` remain completely untouched.

## 1. Cleaning, Outlier Flagging & Imputation Log

| Step | Rows | Missing Cells (`distance_km`, `prep_time_min`, `rider_load`, `weather`) |
|---|---:|---:|
| Raw data loaded | 12400 | 1245 |
| 1. Remove exact duplicates | 12000 | 1200 |
| 2. Standardise strings & weather NA | 12000 | 1440 |
| 3. Correct types & parse timestamps | 12000 | 1440 |
| 4. Remove impossible values | 11960 | 1437 |
| 5a. Outlier flag (train-only IQR fences, rows kept) | 9568 train / 2392 test | 1437 |
| 5b. Train-only median/mode imputation | 9568 train / 2392 test | 0 |

- **Outlier fences (`order_value_inr`, train-only):** Q1 = `404.00`, Q3 = `1066.00`, IQR = `662.00`, Lower Fence = `-589.00`, Upper Fence = `2059.00`.
- **Outlier rows flagged (kept intact for Part C):** `124` rows in `data/train.csv` and `30` rows in `data/test.csv`.
- **Imputation values learned from training set only:** `{'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'weather': 'clear'}` (asserted `0` missing cells remaining in both imputed files).

## 2. Merged Training Tables & NumPy Verification

- Left-joined `data/train_imputed.csv` with `restaurants.csv` (`_merge_restaurant`) and `customers.csv` (`_merge_customer`): `0` unmatched (`left_only`) rows.
- **Pandas vs. NumPy max absolute difference (per-city `> 60 min` %):** `0.00e+00` (within `1e-6`).
- **Pandas vs. NumPy max absolute difference (`5 x 3` city x weather mean ETA matrix):** `1.07e-13` (within `1e-6`).

### Per-City Percentage of Orders Above 60 Minutes (Training Set)

| city | pct_over_60_min |
| --- | --- |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### Mean Delivery Time, Order Count & Cancellation Rate by City and Weather (Training Set)

| city | weather | mean_eta | order_count | cancel_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

## 3. Exploratory Analysis & Data Quality Audit (Training Set)

### Skewness Before and After Natural Log Transform

| Feature | Raw Skewness | Log (`ln`) Skewness |
|---|---:|---:|
| `delivery_time_min` | 0.7173 | -0.0892 |
| `order_value_inr` | 10.5778 | 0.6672 |

### Top 3 Features Most Correlated with `delivery_time_min`

| Feature | Pearson Correlation (`r`) |
|---|---:|
| `distance_km` | 0.7820 |
| `prep_time_min` | 0.3703 |
| `rider_load` | 0.1915 |

### Data Quality Assessment Across Four Dimensions

| Dimension | Concrete Defect Found | Affected Rows (Deduplicated Raw) | Cleaning Step That Fixed It |
|---|---|---:|---|
| **Accuracy** | Impossible `items == 0` (25 rows) and negative `distance_km == -1.0` (15 rows) | 40 | Cleaning Step 4 (removed impossible rows) |
| **Completeness** | Missing numeric cells (`distance_km`, `prep_time_min`, `rider_load`) plus 240 literal `'NA'` strings in `weather` | 1440 cells | Cleaning Step 2 (`'NA'` -> `NaN`) & Task 4b (train-only imputation) |
| **Consistency** | Mixed `order_ts` formats (2400 day-first), messy `city` casing/spaces/`Bangalore` (1438 rows), text `INR` currency (1200 rows) | 2400 / 1438 / 1200 | Cleaning Steps 2 and 3 (string normalisation & explicit type parsing) |
| **Timeliness** | Orders outside `2026-01-01 00:00` to `2026-04-30 23:59` or in the future | None found, 0 rows | Verified in Cleaning Step 3 & Task 3 assertions |

## 4. Hypothesis Tests (Imputed Training Set, `alpha = 0.05`)

### Test 1: Delivery Time in Clear vs. Rain Weather
- **Normality pre-check (Shapiro-Wilk on n=500 random samples):** Clear `W = 0.9619` (`p = 4.3140e-10`), Rain `W = 0.9763` (`p = 3.0709e-07`). Because at least one sample rejects normality (`p < 0.05`), the non-parametric **Mann-Whitney U test** is selected over the two-sample t-test.
- **H0:** The distribution of `delivery_time_min` is identical for `clear` and `rain` weather orders.
- **H1:** The distribution of `delivery_time_min` differs between `clear` and `rain` weather orders.
- **Test Statistic & p-value:** `Mann-Whitney U test` statistic = `5216525.0000`, `p = 3.2699e-65`, `alpha = 0.05`.
- **Business Decision:** Reject H0 (`p < 0.05`)—rain significantly increases customer delivery times, so the platform must display dynamic weather-adjusted ETAs during rain.

### Test 2: Delivery Time Across the Five Cities
- **Method selection:** Selected **Kruskal-Wallis H test** because the Shapiro-Wilk normality check in Test 1 showed non-normal delivery-time distributions.
- **H0:** Delivery time distributions are equal across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.
- **H1:** At least one city has a different delivery time distribution than the others.
- **Test Statistic & p-value:** `Kruskal-Wallis H test` statistic = `2.9936`, `p = 5.5890e-01`, `alpha = 0.05`.
- **Business Decision:** Fail to reject H0 (`p >= 0.05`)—baseline delivery speeds do not differ significantly across cities, meaning city-wide SLA adjustments are unnecessary unless local weather or distance varies.

### Test 3: Independence of `payment_mode` and `cancelled`
- **H0:** Order cancellation (`cancelled`) is statistically independent of `payment_mode`.
- **H1:** Order cancellation (`cancelled`) is associated with `payment_mode`.
- **Test Statistic & p-value:** Chi-square `chi2 = 182.2249`, `p = 2.9172e-39`, `alpha = 0.05`.
- **Business Decision:** Reject H0 (`p < 0.05`)—cancellation rates vary significantly across payment modes (notably higher for Cash on Delivery), warranting proactive confirmation checks on high-risk COD orders.
- **Causality Caveat:** A significant chi-square association does not prove that payment mode causes cancellation because unmeasured confounders—such as lower customer purchase commitment or higher basket sizes—may simultaneously influence both choosing COD and cancelling.

**Observed Frequencies (`payment_mode` x `cancelled`):**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected Frequencies (`payment_mode` x `cancelled`):**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

### Test 4: 95% Confidence Interval & Error Definitions
- **95% Confidence Interval for Mean `delivery_time_min`:** `53.92 +/- 1.96 * (14.56 / sqrt(9568))` = **`[53.62, 54.21]` minutes**.
- **Confidence Interval Interpretation:** If we repeatedly drew independent samples of 9,568 orders and constructed intervals using this formula, 95% of those intervals would capture the true population mean delivery time.
- **Type I and Type II Errors in Test 1:** A **Type I error (false positive)** would mean concluding that rain changes delivery times when rain actually has no effect, whereas a **Type II error (false negative)** would mean failing to detect a real rain delay when rain genuinely slows down deliveries.
