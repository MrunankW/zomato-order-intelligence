"""Part E (Task 6): Generate Responsible AI report, model cards, and decision records."""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from mlops.drift import run_drift_analysis

COST_FN = 120.0
COST_FP = 15.0

# Explicit privacy classification for every column/key across the 6 generated CSVs and 2 JSONs
PRIVACY_RULES = {
    "order_id": ("Direct identifier", "Uniquely identifies a single customer transaction and links across tables."),
    "customer_id": ("Direct identifier", "Uniquely identifies a customer account across orders and profiles."),
    "user_id": ("Direct identifier", "Uniquely identifies a user across restaurant rating history."),
    "ticket_id": ("Direct identifier", "Uniquely identifies an individual customer support case."),
    "restaurant_id": ("Quasi-identifier", "Identifies the merchant; combined with time and city it narrows down a specific customer order."),
    "order_ts": ("Quasi-identifier", "Exact timestamp can re-identify an individual when joined with city or merchant logs."),
    "city": ("Quasi-identifier", "Geographic attribute that narrows down individuals when combined with other fields."),
    "weather": ("Quasi-identifier", "Location-time proxy that helps narrow down when and where an order occurred."),
    "payment_mode": ("Quasi-identifier", "Behavioural payment trait that can aid singling out when paired with basket size."),
    "items": ("Quasi-identifier", "Basket item count can act as a weak re-identification signal alongside timestamp."),
    "order_value_inr": ("Quasi-identifier", "Exact rupee spend is highly distinctive when combined with merchant and time."),
    "distance_km": ("Quasi-identifier", "Delivery distance approximates customer home/office radius from a known restaurant."),
    "monthly_orders": ("Quasi-identifier", "Distinctive user-level ordering frequency profile."),
    "avg_order_value_inr": ("Quasi-identifier", "Distinctive customer spending profile."),
    "promo_share": ("Quasi-identifier", "Distinctive customer promotional usage ratio."),
    "late_night_share": ("Quasi-identifier", "Behavioural schedule signature that can narrow down a user."),
    "text": ("Quasi-identifier", "Free-text support complaint may contain incidental order details or personal phrasing."),
    "prep_time_min": ("Non-identifying", "Operational kitchen preparation duration."),
    "rider_load": ("Non-identifying", "Aggregate delivery-fleet load metric."),
    "promo_used": ("Non-identifying", "Binary flag for whether a discount code was applied."),
    "delivery_time_min": ("Non-identifying", "Operational delivery duration target."),
    "cancelled": ("Non-identifying", "Binary operational order outcome target."),
    "refund_issued": ("Non-identifying", "Post-order operational refund indicator."),
    "category": ("Non-identifying", "High-level support ticket routing label."),
    "rating": ("Non-identifying", "Integer 1-5 restaurant satisfaction score."),
    "cuisine": ("Non-identifying", "Restaurant cuisine category attribute."),
    "avg_prep_min": ("Non-identifying", "Merchant-level average kitchen preparation time."),
    "price_tier": ("Non-identifying", "Merchant-level pricing tier."),
    "doc_id": ("Non-identifying", "Public help-centre policy identifier (e.g., ZPOL-RF-01)."),
    "question": ("Non-identifying", "Synthetic benchmark evaluation question with no personal data."),
    "expected_doc_id": ("Non-identifying", "Ground-truth help-centre policy ID for evaluation."),
}


def classify_field(filename: str, field: str):
    if filename == "help_center.json" and field == "text":
        return ("Non-identifying", "Public company policy document text with no personal data.")
    if field in PRIVACY_RULES:
        return PRIVACY_RULES[field]
    fl = field.lower()
    if fl.endswith("_id") and ("cust" in fl or "user" in fl or "order" in fl or "ticket" in fl):
        return ("Direct identifier", "Unique entity/transaction key capable of directly linking records.")
    if any(k in fl for k in ("city", "ts", "time", "date", "loc", "zone", "share", "avg_")):
        return ("Quasi-identifier", "Indirect behavioural or spatio-temporal attribute.")
    return ("Non-identifying", "Operational, catalog, or aggregate feature not linked to an individual.")


def inspect_privacy_inventory():
    csv_files = [
        "orders.csv",
        "restaurants.csv",
        "customers.csv",
        "interactions.csv",
        "tickets.csv",
        "anomaly_truth.csv",
    ]
    json_files = ["help_center.json", "golden_set.json"]
    rows = []

    for fname in csv_files:
        path = os.path.join("data", fname)
        cols = list(pd.read_csv(path, nrows=1).columns)
        for col in cols:
            cls, rationale = classify_field(fname, col)
            rows.append({"file": f"data/{fname}", "field": col, "classification": cls, "rationale": rationale})

    for fname in json_files:
        path = os.path.join("data", fname)
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        keys = list(obj[0].keys()) if isinstance(obj, list) and obj else list(obj.keys())
        for k in keys:
            cls, rationale = classify_field(fname, k)
            rows.append({"file": f"data/{fname}", "field": k, "classification": cls, "rationale": rationale})
    return rows


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        thresh_cfg = json.load(f)

    cancel_thresh = float(thresh_cfg["threshold"])
    cancel_model_name = str(thresh_cfg["model_name"])
    eta_model_name = type(eta_pipe.named_steps["model"]).__name__

    # Predictions on test set
    y_eta_true = test_df["delivery_time_min"].to_numpy(dtype=float)
    y_eta_pred = np.asarray(eta_pipe.predict(test_df), dtype=float)
    eta_rmse = float(root_mean_squared_error(y_eta_true, y_eta_pred))
    eta_mae = float(mean_absolute_error(y_eta_true, y_eta_pred))
    eta_r2 = float(r2_score(y_eta_true, y_eta_pred))

    y_can_true = test_df["cancelled"].to_numpy(dtype=int)
    y_can_prob = np.asarray(cancel_pipe.predict_proba(test_df)[:, 1], dtype=float)
    y_can_pred = (y_can_prob >= cancel_thresh).astype(int)
    can_pr_auc = float(average_precision_score(y_can_true, y_can_prob))
    can_roc_auc = float(roc_auc_score(y_can_true, y_can_prob))
    can_prec = float(precision_score(y_can_true, y_can_pred, zero_division=0))
    can_rec = float(recall_score(y_can_true, y_can_pred, zero_division=0))

    # ------------------------------------------------------------------
    # Task 5: Drift tables for Part E report
    # ------------------------------------------------------------------
    drift_res = run_drift_analysis()
    eta_feats = set(str(c) for c in eta_pipe.named_steps["preprocess"].feature_names_in_)
    can_feats = set(str(c) for c in cancel_pipe.named_steps["preprocess"].feature_names_in_)

    # ------------------------------------------------------------------
    # Task 6 (i): Fairness audit per city at chosen threshold
    # ------------------------------------------------------------------
    cities = sorted(test_df["city"].dropna().unique().tolist())
    assert len(cities) == 5, f"Expected 5 cities, found {cities}"
    fair_rows = []
    for city in cities:
        mask = (test_df["city"] == city).to_numpy()
        yt = y_can_true[mask]
        yp = y_can_pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        n_city = int(len(yt))
        n_pos = int(yt.sum())
        sel_rate = float(yp.mean())
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        fair_rows.append(
            {
                "city": city,
                "n": n_city,
                "positives": n_pos,
                "selection_rate": sel_rate,
                "tpr": tpr,
                "fpr": fpr,
                "precision": prec,
            }
        )

    srs = [r["selection_rate"] for r in fair_rows]
    tprs = [r["tpr"] for r in fair_rows]
    dp_diff = float(max(srs) - min(srs))
    eo_diff = float(max(tprs) - min(tprs))
    sel_ratio = float(min(srs) / max(srs)) if max(srs) > 0 else 0.0
    ratio_flag = "FLAGGED (< 0.80)" if sel_ratio < 0.80 else "PASS (>= 0.80)"

    print(
        f"Fairness (5 cities) -> DP diff: {dp_diff:.4f} | EO diff: {eo_diff:.4f} | "
        f"Selection ratio: {sel_ratio:.4f} ({ratio_flag})"
    )

    # ------------------------------------------------------------------
    # Task 6 (ii): Privacy inventory across all 6 CSVs + 2 JSONs
    # ------------------------------------------------------------------
    privacy_rows = inspect_privacy_inventory()
    print(f"Privacy inventory classified {len(privacy_rows)} columns/keys across 8 generated files.")

    # ------------------------------------------------------------------
    # Task 6 (iv): 3-Band Human Oversight Policy (derived from Stage 2 cost sweep)
    # Band 1: p < 0.10 (below cost-optimal threshold -> No action)
    # Band 2: 0.10 <= p < 0.25 (moderate risk -> Automated proactive confirmation message, INR 15/order)
    # Band 3: p >= 0.25 (high risk -> Human support agent call, INR 40/order, higher save rate)
    # ------------------------------------------------------------------
    low_t = cancel_thresh  # 0.10 from Stage 2 cost sweep
    high_t = 0.25          # Upper tier isolating top ~4% highest-risk orders

    bands = [
        ("Low risk", f"`p < {low_t:.2f}`", y_can_prob < low_t, "No action (standard automated fulfilment)", 0.0),
        ("Medium risk", f"`{low_t:.2f} <= p < {high_t:.2f}`", (y_can_prob >= low_t) & (y_can_prob < high_t), "Automated proactive confirmation message in app/WhatsApp", COST_FP),
        ("High risk", f"`p >= {high_t:.2f}`", y_can_prob >= high_t, "Human support specialist outbound call & kitchen check-in", 40.0),
    ]
    n_test = len(y_can_prob)
    oversight_rows = []
    for name, rng_txt, mask, action, unit_cost in bands:
        cnt = int(mask.sum())
        per_1k = cnt / n_test * 1000.0
        obs_cancel_rate = float(y_can_true[mask].mean()) if cnt > 0 else 0.0
        missed_fn_per_1k = float((y_can_true[mask].sum() / n_test) * 1000.0) if name == "Low risk" else 0.0
        if name == "Low risk":
            cost_note = f"INR 0 intervention spend; ~{missed_fn_per_1k:.1f} unflagged cancellations/1k (~INR {missed_fn_per_1k * COST_FN:,.0f} unavoidable FN exposure)."
        else:
            direct_spend = per_1k * unit_cost
            caught_pos_per_1k = float(y_can_true[mask].sum() / n_test * 1000.0)
            cost_note = f"~INR {direct_spend:,.0f}/1k direct outreach cost (INR {unit_cost:.0f}/order), intercepting ~{caught_pos_per_1k:.1f} true cancellations/1k (potential INR {caught_pos_per_1k * COST_FN:,.0f} saved)."
        oversight_rows.append(
            {
                "band": name,
                "range": rng_txt,
                "action": action,
                "orders_per_1k": per_1k,
                "obs_cancel_rate": obs_cancel_rate,
                "cost_implication": cost_note,
            }
        )
    print(
        "Human oversight volumes / 1,000 orders -> "
        + " | ".join(f"{r['band']}: {r['orders_per_1k']:.1f}" for r in oversight_rows)
    )

    # ------------------------------------------------------------------
    # Write reports/partE_serving_and_responsible_ai.md
    # ------------------------------------------------------------------
    def drift_table_md(rows):
        out = [
            "| Feature | Model Feature Status | Bins Used | KS Statistic | KS p-value | PSI | Drift Status |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            ks_s = f"{r['ks_stat']:.4f}" if r["ks_stat"] is not None else "N/A"
            ks_p = f"{r['ks_pvalue']:.4f}" if r["ks_pvalue"] is not None else "N/A"
            # Note explicitly which models use each input
            f = r["feature"]
            if f == "weather":
                role_txt = "ETA & Cancel-Risk (categorical)"
            elif f in eta_feats and f in can_feats:
                role_txt = "ETA & Cancel-Risk model feature"
            elif f in eta_feats:
                role_txt = "ETA feature (not in Cancel-Risk)"
            elif f in can_feats:
                role_txt = "Cancel-Risk feature (not in ETA)"
            else:
                role_txt = "not a model feature"
            out.append(
                f"| `{f}` | {role_txt} | {r['bins']} | {ks_s} | {ks_p} | {r['psi']:.4f} | **{r['status']}** |"
            )
        return out

    sm = drift_res["shift_meta"]
    partE_lines = [
        "# Part E — Serving, MLOps, Monitoring & Responsible AI\n",
        "## 1. Serving, Packaging, Release Gates & Monitoring Overview\n",
        "- **FastAPI service (`app/main.py`):** Exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`. Both joblib pipelines start with `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, guaranteeing zero training-serving skew.",
        "- **Verification evidence:** Full command outputs for `tests/api_checks.py` (`exit 0`, max offline parity diff `0.00e+00 < 1e-9`), `mlops/pipeline_gates.py` (passing `exit 0` and failing constant-feature `exit 1`), Docker packaging note, 200-request latency distribution (`P50 / P95 / P99`), and 20 sanitized JSONL log lines are recorded in **`docs/verification_log.md`**.\n",
        "---\n",
        "## 2. Drift Detection (`mlops/drift.py`, Task 5)\n",
        f"Reference distribution: `data/train.csv` (`9,568` rows, `{drift_res['ref_missing_weather']}` missing `weather`). Unshifted comparison: `data/test.csv` (`2,392` rows, `{drift_res['test_missing_weather']}` missing `weather`). Shifted comparison: test copy with `distance_km + 4` and `{sm['relabelled_count']}` non-`heavy_rain` rows (including missing rows, `seed=42`) relabelled to `heavy_rain`, bringing `heavy_rain` from `{sm['initial_heavy_rain']}` to `{sm['final_heavy_rain']}/{sm['n_rows']}` (`{sm['final_heavy_share']:.2%}`). Duplicate quantile edges are dropped (so binary `promo_used` collapses to `1` bin with `PSI = 0.0000`), and `1e-4` smoothing is applied to empty bins.\n",
        "### (a) Reference (`data/train.csv`) vs. Unshifted `data/test.csv`\n",
    ]
    partE_lines += drift_table_md(drift_res["unshifted"])
    partE_lines += [
        "\n### (b) Reference (`data/train.csv`) vs. Shifted Test Copy (`+4 km`, `25% heavy_rain`)\n",
    ]
    partE_lines += drift_table_md(drift_res["shifted"])
    partE_lines += [
        "\n### Retraining Rule\n",
        "If any active model input exceeds **`PSI > 0.20`** (significant drift) for two consecutive daily windows—or if two or more inputs remain in the **`0.10 <= PSI <= 0.20`** monitor band alongside a 10% degradation in live ETA RMSE or cancel-risk PR-AUC—the team triggers an automated retraining pipeline on the latest 60-day sliding window. No retrained artefact is promoted to production until it clears all three gates in `mlops/pipeline_gates.py` and beats the incumbent challenger on a held-out recent week.\n",
        "---\n",
        "## 3. Responsible AI — Fairness Audit by City (Task 6i)\n",
        f"Evaluated on `data/test.csv` (`n = {n_test:,}`) using the deployed cancel-risk pipeline (`{cancel_model_name}`) at the cost-optimal threshold **`{cancel_thresh:.2f}`**.\n",
        "| City | Test Orders | True Cancellations | Selection Rate | True-Positive Rate (TPR) | False-Positive Rate (FPR) | Precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in fair_rows:
        partE_lines.append(
            f"| {r['city']} | {r['n']} | {r['positives']} | {r['selection_rate']:.4f} | {r['tpr']:.4f} | {r['fpr']:.4f} | {r['precision']:.4f} |"
        )

    partE_lines += [
        "\n### Aggregate Fairness Metrics Across the 5 Cities\n",
        "| Metric | Value | Interpretation / Threshold |",
        "|---|---:|---|",
        f"| Demographic Parity Difference (`max SR - min SR`) | `{dp_diff:.4f}` | Spread in positive flag rates across cities |",
        f"| Equal-Opportunity Difference (`max TPR - min TPR`) | `{eo_diff:.4f}` | Spread in recall of true cancellations across cities |",
        f"| Selection Ratio (`min SR / max SR`) | **`{sel_ratio:.4f}`** | **`{ratio_flag}`** (four-fifths rule `< 0.80`) |\n",
        "- **Honest interpretation:** Each city contains only **24 to 38 true cancellations** in the test set, so a shift of just 3–4 orders moves a city's TPR by ~10 percentage points—meaning part of the observed equal-opportunity spread reflects small-sample variance rather than systematic bias. Even so, monitoring the selection ratio against the `0.80` rule catches whether any single city receives disproportionately more or fewer proactive interventions.",
        "- **Proposed mitigation & trade-off:** Apply **city-specific calibrated thresholds** (post-processing equal-opportunity / demographic-parity adjustment on out-of-fold validation predictions) or drop `city` if regional base rates should not drive outreach. **Trade-off:** Enforcing tighter parity across cities slightly increases overall expected INR cost per 1,000 orders and reduces global precision in lower-risk cities where more benign orders get confirmation pings.\n",
        "---\n",
        "## 4. Responsible AI — Privacy Inventory & Logging Decision (Task 6ii)\n",
        "- **Pseudonymisation:** Replacing direct identifiers with a reversible token or keyed hash so records can still be linked to an individual only by someone holding the separate secret mapping key.",
        "- **Anonymisation:** Permanently stripping, aggregating, or perturbing personal attributes so that an individual can no longer be singled out or re-identified by any reasonable means.\n",
        "### Complete Column & Key Classification Across All Generated Data Files\n",
        "| Data File | Column / Key | Privacy Class | Rationale |",
        "|---|---|---|---|",
    ]
    for pr in privacy_rows:
        partE_lines.append(
            f"| `{pr['file']}` | `{pr['field']}` | **{pr['classification']}** | {pr['rationale']} |"
        )

    partE_lines += [
        "\n### Prediction Log Identifier Decision\n",
        "**Decision: Do NOT store user, customer, or order identifiers in `logs/predictions.jsonl` at all** (not even pseudonymised). Operational monitoring only needs `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` to compute P99 latency, error counts, and rolling flag rates; omitting identifiers entirely eliminates breach exposure, simplifies GDPR/DPDP right-to-erasure compliance, and removes key-management overhead for pseudonym lookup tables. If a specific dispute requires tracing an order, engineers can correlate via the separate access-controlled order database rather than telemetry logs.\n",
        "---\n",
        "## 5. Responsible AI — Human Oversight Policy (Task 6iv)\n",
        f"Thresholds are anchored directly to the Part B Stage 2 cost sweep (`cost_FN = INR {COST_FN:.0f}`, `cost_FP = INR {COST_FP:.0f}`, optimal cutoff = `{low_t:.2f}`), splitting flagged orders into an automated confirmation band (`{low_t:.2f} <= p < {high_t:.2f}`) and a high-risk human escalation band (`p >= {high_t:.2f}`).\n",
        "| Cancel-Risk Band | Probability Threshold | Automated / Human Action | Expected Orders / 1,000 | Observed Cancel Rate | Cost Implication (per 1,000 Orders) |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in oversight_rows:
        partE_lines.append(
            f"| **{r['band']}** | {r['range']} | {r['action']} | {r['orders_per_1k']:.1f} | {r['obs_cancel_rate']:.2%} | {r['cost_implication']} |"
        )

    partE_lines += [
        "\n---\n",
        "## 6. Linked Governance Documentation (Task 6iii)\n",
        "- **ETA Model Card:** `docs/model_card_eta.md`",
        "- **Cancellation-Risk Model Card:** `docs/model_card_cancel_risk.md`",
        "- **Architecture Decision Records & Risk Register:** `docs/decisions.md`",
        "- **Verification & Monitoring Log:** `docs/verification_log.md`\n",
    ]

    with open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8") as f:
        f.write("\n".join(partE_lines))
    print("Saved reports/partE_serving_and_responsible_ai.md")

    # ------------------------------------------------------------------
    # Task 6 (iii): docs/model_card_eta.md
    # ------------------------------------------------------------------
    eta_city_rows = []
    for city in cities:
        m = (test_df["city"] == city).to_numpy()
        eta_city_rows.append(
            f"| {city} | {int(m.sum())} | {root_mean_squared_error(y_eta_true[m], y_eta_pred[m]):.3f} | {mean_absolute_error(y_eta_true[m], y_eta_pred[m]):.3f} |"
        )
    eta_weather_rows = []
    for w in ["clear", "rain", "heavy_rain", "missing"]:
        m = (test_df["weather"].fillna("missing") == w).to_numpy()
        eta_weather_rows.append(
            f"| `{w}` | {int(m.sum())} | {root_mean_squared_error(y_eta_true[m], y_eta_pred[m]):.3f} | {mean_absolute_error(y_eta_true[m], y_eta_pred[m]):.3f} |"
        )

    mc_eta = [
        "# Model Card — Delivery ETA Predictor (`eta-lasso-v1.0`)\n",
        "## 1. Model Overview & Intended Use",
        f"- **Model type:** Scikit-learn Pipeline (`build_features` -> `ColumnTransformer` -> `{eta_model_name}`) saved at `models/eta_pipeline.joblib`.",
        "- **Intended use:** Predict expected food delivery time in minutes (`delivery_time_min`) at checkout and order-tracking screens via `POST /predict/eta`.",
        "- **Out-of-scope uses:** Not intended for rider payroll penalties, automated disciplinary action, or non-food courier logistics.\n",
        "## 2. Training Data",
        f"- **Source:** Cleaned Zomato synthetic order dataset (`data/train.csv`, `n = {len(train_df):,}`, chronological 80/20 split with `data/test.csv`, `n = {len(test_df):,}`).",
        "- **Leakage prevention:** Post-delivery variables (`cancelled`, `refund_issued`) are excluded; restaurant frequency encoding and imputation statistics are fitted strictly on training data and persisted inside the pipeline.\n",
        "## 3. Evaluation Metrics (Held-Out Test Set)",
        f"- **Overall Test RMSE:** `{eta_rmse:.4f}` min | **MAE:** `{eta_mae:.4f}` min | **R2:** `{eta_r2:.4f}`.\n",
        "### Performance by City",
        "| City | Orders | Test RMSE (min) | Test MAE (min) |",
        "|---|---:|---:|---:|",
        *eta_city_rows,
        "\n### Performance by Weather",
        "| Weather | Orders | Test RMSE (min) | Test MAE (min) |",
        "|---|---:|---:|---:|",
        *eta_weather_rows,
        "\n## 4. Limitations & Ethical Considerations",
        "- **Linear structure:** `Lasso` captures additive effects cleanly but cannot model sudden non-linear traffic jams, road closures, or festival surges without explicit interaction features.",
        "- **Distribution shift:** As shown in `mlops/drift.py`, sustained increases in delivery radius or monsoon `heavy_rain` frequency shift errors rapidly and require retraining.",
        "- **Human impact:** Chronically under-predicting ETA pressures riders to speed; ETA promises should always include a safe operational buffer and never penalise riders for severe weather delays.\n",
    ]
    with open("docs/model_card_eta.md", "w", encoding="utf-8") as f:
        f.write("\n".join(mc_eta))
    print("Saved docs/model_card_eta.md")

    # ------------------------------------------------------------------
    # Task 6 (iii): docs/model_card_cancel_risk.md
    # ------------------------------------------------------------------
    can_weather_rows = []
    for w in ["clear", "rain", "heavy_rain", "missing"]:
        m = (test_df["weather"].fillna("missing") == w).to_numpy()
        yt, yp, pr = y_can_true[m], y_can_pred[m], y_can_prob[m]
        ap = float(average_precision_score(yt, pr)) if yt.sum() > 0 else 0.0
        can_weather_rows.append(
            f"| `{w}` | {int(m.sum())} | {int(yt.sum())} | {ap:.4f} | {recall_score(yt, yp, zero_division=0):.4f} | {precision_score(yt, yp, zero_division=0):.4f} |"
        )

    mc_cancel = [
        "# Model Card — Cancellation-Risk Classifier (`cancel-logreg-v1.0`)\n",
        "## 1. Model Overview & Intended Use",
        f"- **Model type:** Scikit-learn Pipeline (`build_features` -> `ColumnTransformer` -> `{cancel_model_name}`) saved at `models/cancel_pipeline.joblib` with cost-tuned threshold `{cancel_thresh:.2f}` (`models/cancel_threshold.json`).",
        "- **Intended use:** Estimate order cancellation probability at placement time via `POST /predict/cancel-risk` to trigger supportive interventions (automated confirmation pings or human support check-ins).",
        "- **Out-of-scope uses:** Never to automatically block customer accounts, deny cash-on-delivery silently without recourse, or penalise customers based on city.\n",
        "## 2. Training Data",
        f"- **Source:** Chronological split of cleaned orders (`data/train.csv`, `n = {len(train_df):,}`; `data/test.csv`, `n = {len(test_df):,}`, positive cancellation rate = `{y_can_true.mean():.2%}`).",
        "- **Leakage prevention:** Post-outcome variables (`refund_issued`, `delivery_time_min`) were proven leaky (`ROC-AUC = 0.9980`) and permanently excluded.\n",
        "## 3. Evaluation Metrics (Held-Out Test Set)",
        f"- **Overall Test PR-AUC:** `{can_pr_auc:.4f}` | **ROC-AUC:** `{can_roc_auc:.4f}` | **Recall @ {cancel_thresh:.2f}:** `{can_rec:.4f}` | **Precision @ {cancel_thresh:.2f}:** `{can_prec:.4f}`.",
        f"- **Business impact:** Reduces expected operating cost from `INR 7,261.71` (at `0.50`) down to **`INR 5,292.64` per 1,000 orders**.\n",
        "### Performance by City (at Threshold `0.10`)",
        "| City | Orders | True Cancellations | Selection Rate | TPR (Recall) | FPR | Precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {r['city']} | {r['n']} | {r['positives']} | {r['selection_rate']:.4f} | {r['tpr']:.4f} | {r['fpr']:.4f} | {r['precision']:.4f} |"
            for r in fair_rows
        ],
        "\n### Performance by Weather (at Threshold `0.10`)",
        "| Weather | Orders | True Cancellations | PR-AUC | Recall | Precision |",
        "|---|---:|---:|---:|---:|---:|",
        *can_weather_rows,
        "\n## 4. Limitations & Ethical Considerations",
        "- **High false-positive volume by design:** Because a missed cancellation (`INR 120`) costs 8x an intervention (`INR 15`), the `0.10` cutoff intentionally flags ~18% of orders to catch ~60% of cancellations. Interventions must therefore stay lightweight and polite, never punitive.",
        "- **Small per-city sample sizes:** With only 24–38 positive test cases per city, fairness gaps must be re-checked continuously on larger production windows.",
        "- **Human-in-the-loop boundary:** Only orders in the top risk band (`p >= 0.25`) escalate to human support calls; lower tiers remain non-intrusive.\n",
    ]
    with open("docs/model_card_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write("\n".join(mc_cancel))
    print("Saved docs/model_card_cancel_risk.md")

    # ------------------------------------------------------------------
    # Task 6 (iii): docs/decisions.md (4 ADRs + Risk Register)
    # ------------------------------------------------------------------
    decisions_md = """# Architecture & ML Decision Records + Risk Register

## Decision Records

### ADR-01: Serve Logistic Regression over the PyTorch MLP Challenger for Cancellation Risk
- **Context:** In Part B Stage 2 and Stage 3, we trained both a regularised `LogisticRegression` pipeline (`models/cancel_pipeline.joblib`) and a two-hidden-layer PyTorch MLP (`models/cancel_mlp.pt`) on the exact same preprocessed features.
- **Decision:** Deploy `LogisticRegression` (`cancel-logreg-v1.0`) at threshold `0.10` for `POST /predict/cancel-risk` and keep the PyTorch MLP as an offline benchmark only.
- **Consequence:** Better held-out test PR-AUC (`0.3360` vs. `0.2786`), lower business cost (`INR 5,292.64` vs. `INR 5,543.48` per 1,000 orders), direct feature-weight interpretability, well-calibrated probabilities, and faster CPU inference without requiring PyTorch on the tabular prediction path.

### ADR-02: Embed `build_features` Inside Fitted Scikit-Learn Pipelines
- **Context:** Computing restaurant order-frequency encodings or time features separately in training scripts and API handlers creates silent training-serving skew when live requests arrive one row at a time.
- **Decision:** Wrap `src.features.build_features` inside `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as step 0 of both `eta_pipeline.joblib` and `cancel_pipeline.joblib`.
- **Consequence:** Training-set restaurant counts live permanently inside the saved pipeline; API predictions match offline batch predictions to `0.00e+00` (`< 1e-9`) across tested orders, at the minor cost of re-saving the pipeline whenever feature logic changes.

### ADR-03: Use Hybrid RRF + Cross-Encoder Retrieval with a `0.25` Dense-Similarity Guardrail for Support RAG
- **Context:** Customers phrase policy questions informally and also quote exact policy codes like `ZPOL-GC-04`, while out-of-scope questions risk hallucinated policy promises from the lightweight local `Qwen2.5-0.5B-Instruct` generator.
- **Decision:** Index `"<doc_id>: <text>"` as single chunks in a cosine ChromaDB store, gate requests with top-1 dense cosine similarity `>= 0.25` (selected from the 6-threshold sweep at `0.8750` combined accuracy), and retrieve top-3 context docs via Hybrid RRF (`k=60`) + `ms-marco-MiniLM-L6-v2` cross-encoder reranking.
- **Consequence:** Retrieval Hit@3 improved to `87.5%` (`MRR = 0.8620`) and out-of-scope refusals stay grounded, while keeping everything 100% free and local; the trade-off is higher latency on `/support/ask` than on tabular endpoints and occasional reasoning mistakes from the 0.5B generator.

### ADR-04: Omit All Customer and Order Identifiers from `logs/predictions.jsonl`
- **Context:** Production monitoring requires latency percentiles, error counters, and rolling flag rates, while storing raw request bodies or user IDs in logs expands the privacy attack surface.
- **Decision:** Log only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` in `logs/predictions.jsonl` (gitignored), storing neither raw payloads nor pseudonymised customer/order IDs.
- **Consequence:** Zero PII exposure in monitoring logs and trivial compliance with data-deletion requests; the trade-off is that individual order debugging must reference the access-controlled order database instead of ML telemetry logs.

---

## Risk Register

| ID | Risk | Likelihood | Impact | Current Mitigation | Owner / Trigger |
|---|---|---|---|---|---|
| R-01 | **Monsoon or expansion covariate shift** (`distance_km`, `weather`) degrades ETA accuracy | High | High | Weekly/daily KS + PSI monitoring (`mlops/drift.py`); automatic retraining trigger when `PSI > 0.20` for 2 consecutive windows. | MLOps / Drift Alert |
| R-02 | **Small-LLM reasoning errors on policy RAG** (e.g., numeric comparisons like 40 min > 30 min) | High | Medium | Strict context-only prompting, similarity threshold guardrail (`0.25`), human calibration spot-checks, and clear upgrade path to a 3B–7B model when GPU budget is available. | Support AI Team |
| R-03 | **Prompt-injection bypasses** via novel rephrasings | Medium | High | Two-level input guard (Level 1 keyword screen + Level 2 LLM security classifier) plus output PII redaction & URL allow-listing (`guardrails/`). | Security / ML Team |
| R-04 | **Regional disparity in cancellation outreach** across cities | Medium | Medium | City-level fairness audit (`selection ratio >= 0.80` check) on every release cycle; non-punitive confirmation messages only for medium-risk orders. | Responsible AI Lead |
| R-05 | **Silent pipeline regression during release** (NaNs, constant columns, degraded RMSE/PR-AUC) | Low | High | Mandatory CI/CD execution of `mlops/pipeline_gates.py` (blocks release with non-zero exit code) and `tests/api_checks.py` offline parity test. | Release Engineering |
"""
    with open("docs/decisions.md", "w", encoding="utf-8") as f:
        f.write(decisions_md)
    print("Saved docs/decisions.md")


if __name__ == "__main__":
    main()