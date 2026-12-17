# Zomato Order Intelligence Platform

An end-to-end production-style Machine Learning and GenAI system for food-delivery operations, built entirely with free local open-source models and deterministic, leak-free pipelines across five modules:

1. **Part A — Data Foundation:** Audits, cleans, and chronologically splits 12,400 raw orders into 11,960 clean orders (`9,568` train / `2,392` test) with zero data leakage.
2. **Part B — Supervised & Neural Predictive Models:** Delivery ETA regression (`Lasso`), cancellation-risk classification (`LogisticRegression` tuned to threshold `0.10` with SHAP explanations), and a PyTorch MLP challenger (`CancelMLP`, `4,353` parameters).
3. **Part C — Customer Intelligence:** K-Means segmentation (`K=3`, `Dunn=0.3342`) + PCA, 3-method abnormal-basket detection (`Z-score`, `IQR`, `IsolationForest`), and item-based collaborative filtering (`RMSE=1.0055` vs. `1.1751` baseline).
4. **Part D — Support Assistant & Guardrails:** Zero-shot vs. few-shot ticket triage (`42%` -> `90%` accuracy), ChromaDB cosine RAG index + 4-way retrieval comparison (`Hybrid RRF + Cross-Encoder` Hit@3 `0.8750`, MRR `0.8620`), similarity threshold guardrail (`0.25`), two-level prompt-injection & PII/URL output guards, and 5-dimension judge evaluation calibrated against human grades.
5. **Part E — Serving, MLOps & Responsible AI:** FastAPI service (`app/main.py`) with zero training-serving skew (`0.00e+00` offline parity), automated release gates (`mlops/pipeline_gates.py`), structured JSONL logging & latency monitoring (`P50/P95/P99`), KS/PSI drift detection (`mlops/drift.py`), city-level fairness audit, privacy inventory, model cards, and ADRs.

---

## Repository Layout

- `app/`: `llm.py`, `main.py`, `rag.py`, `rag_config.json`, `retriever.py`, `triage.py`
- `guardrails/`: `input_guard.py`, `output_guard.py`
- `mlops/`: `drift.py`, `monitoring.py`, `pipeline_gates.py`
- `src/`: `cleaning.py`, `features.py`
- `scripts/`: `partA_clean_and_audit.py`, `partB_cancel.py`, `partB_eta.py`, `partB_neural.py`, `partC_customer_intelligence.py`, `partD_build_index.py`, `partD_build_report.py`, `partD_guardrails_and_eval.py`, `partD_triage_and_rag.py`, `partE_build_readme.py`, `partE_build_reports.py`, `partE_verify.py`
- `tests/`: `api_checks.py`
- `prompts/`: `judge_rubric.txt`, `rag_answer.txt`, `triage_few_shot.txt`, `triage_zero_shot.txt`
- `models/`: `cancel_mlp.pt`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `eta_pipeline.joblib`
- `docs/`: `decisions.md`, `model_card_cancel_risk.md`, `model_card_eta.md`, `verification_log.md`
- `reports/`: `partA_data_audit.md`, `partB_cancel_risk.md`, `partB_eta_model.md`, `partB_neural_challenger.md`, `partC_customer_intelligence.md`, `partD_support_assistant.md`, `partE_serving_and_responsible_ai.md`
- Root files: `Dockerfile`, `.dockerignore`, `.gitignore`, `requirements.txt`, `README.md`

---

## Free-Path & Local-Resource Choices

| Component | Choice Made | Notes |
|---|---|---|
| Local LLM (triage, RAG, Level-2 guard, judge) | `Qwen/Qwen2.5-0.5B-Instruct` | Runs locally on CPU with deterministic greedy decoding (`do_sample=False`). |
| Sentence Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim unit-normalised embeddings stored in local cosine ChromaDB (`chroma_db/`, gitignored). |
| Cross-Encoder Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` | Re-orders Hybrid RRF (`k=60`) top-10 candidates locally on CPU. |
| Tabular Serving Models | `Lasso` (ETA) & `LogisticRegression` (Cancel-Risk) | Both pipelines start with `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`; PyTorch MLP kept as offline benchmark (see `docs/decisions.md`). |
| Containerisation (Docker) | `Dockerfile` + `.dockerignore` provided; Docker unavailable locally | Docker Engine is not installed on the local Windows workstation; CPU-only PyTorch index is pinned in `requirements.txt` and `Dockerfile` for slim Linux builds (documented in `docs/verification_log.md`). |

---

## Exact Reproduction Steps (Run in Order from Repository Root)

### 0. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On Linux/macOS replace `$env:PYTHONPATH=".";` with `PYTHONPATH=.` before each Python command.)*

### 1. Run Pipeline Scripts in Order

| Step | Command (from repo root) | Expected One-Line Key Result |
|---:|---|---|
| 1 | `python data/generate_data.py` | Generates all synthetic datasets in `data/` (`12,400` raw orders, restaurants, customers, interactions, tickets, help centre, golden set, anomaly truth). |
| 2 | `$env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py` | Cleans `12,400` -> `11,960` orders, writes chronological `train.csv` (`9,568`) / `test.csv` (`2,392`), and saves `reports/partA_data_audit.md`. |
| 3 | `$env:PYTHONPATH="."; python scripts/partB_eta.py` | Trains & selects `Lasso` ETA pipeline (`models/eta_pipeline.joblib`) and writes `reports/partB_eta_model.md`. |
| 4 | `$env:PYTHONPATH="."; python scripts/partB_cancel.py` | `Optimal OOF threshold: 0.10 | Test cost @ 0.10: INR 5292.64/1k vs @ 0.50: INR 7261.71/1k` (SHAP additivity passed, `max diff = 7.15e-07`). |
| 5 | `$env:PYTHONPATH="."; python scripts/partB_neural.py` | `Input features: 31 | Parameter count -> 4353 | MLP Test PR-AUC: 0.2786 vs Stage 2: 0.3360` (`models/cancel_mlp.pt` reload diff `0.00e+00`). |
| 6 | `$env:PYTHONPATH="."; python scripts/partC_customer_intelligence.py` | `K=3 (WCSS=900.64, Dunn=0.3342) | Z-score F1=1.0000, IF(0.01) F1=0.9750 | Item-CF RMSE=1.0055 vs Global=1.1751`. |
| 7 | `$env:PYTHONPATH="."; python scripts/partD_build_index.py` | Rebuilds cosine ChromaDB (`18` docs, `1 doc = 1 chunk`) -> `rerank Hit@3: 0.8750 (14/16) | MRR: 0.8620`. |
| 8 | `$env:PYTHONPATH="."; python scripts/partD_triage_and_rag.py` | `zero-shot Accuracy=0.4200 -> few-shot Accuracy=0.9000 (0% invalid) | Chosen threshold: 0.25 (combined rate = 0.8750)`. |
| 9 | `$env:PYTHONPATH="."; python scripts/partD_guardrails_and_eval.py` | Evaluates 20 injection prompts, 7 harmful-content messages, 8 output-guard samples, and 5-dimension judge on 16 golden answers. |
| 10 | `$env:PYTHONPATH="."; python scripts/partD_build_report.py` | `Saved reports/partD_support_assistant.md | Human vs Judge (n=8) -> MAD: 0.8750 | Within 1 point: 6/8 (75.00%)`. |
| 11 | `$env:PYTHONPATH="."; python tests/api_checks.py` | `Offline parity PASSED (5 rows) -> max ETA diff: 0.00e+00 | max cancel prob diff: 0.00e+00 | ALL API CHECKS PASSED (exit status 0)`. |
| 12 | `$env:PYTHONPATH="."; python mlops/pipeline_gates.py` | `RELEASE GATES RESULT: ALL PASSED (exit code 0)` (passing `--inject-constant items` exits with code `1`). |
| 13 | `$env:PYTHONPATH="."; python scripts/partE_verify.py` | `200 requests complete | P50=80.600 ms | P95=92.028 ms | P99=131.802 ms | Saved docs/verification_log.md`. |
| 14 | `$env:PYTHONPATH="."; python mlops/drift.py` | Unshifted test: all `no drift` (`max PSI <= 0.0031`); Shifted test (`+4 km`, `25% heavy_rain`): `distance_km` `PSI=4.8945`, `weather` `PSI=0.2326` (`significant drift`). |
| 15 | `$env:PYTHONPATH="."; python scripts/partE_build_reports.py` | `Fairness (5 cities) -> DP diff: 0.0679 | EO diff: 0.1531 | Selection ratio: 0.6899` + saves Part E report, model cards, and ADRs. |

---

## How to Run the FastAPI Service (New Engineer Guide)

1. Ensure the virtual environment is active and the ChromaDB index has been built (`python scripts/partD_build_index.py`).
2. Start the API server from the repository root:

```powershell
$env:PYTHONPATH="."; uvicorn app.main:app --host 0.0.0.0 --port 8000
```

3. Test the live endpoints:

```powershell
# Health & model metadata
curl http://localhost:8000/health
curl http://localhost:8000/info

# Interactive OpenAPI / Swagger UI in browser:
# http://localhost:8000/docs
```

4. Available endpoints:
- `GET /` — Welcome message
- `GET /health` — Returns `{"status": "ok"}`
- `GET /info` — Active model names, versions, feature lists, and live monitoring snapshot
- `POST /predict/eta` — Validated order JSON -> `eta_minutes`, `model_version`
- `POST /predict/cancel-risk` — Validated order JSON -> `cancel_probability`, `flag`, `threshold`, `model_version`
- `POST /support/ask` — Customer policy question -> `answer`, `refused`, `sources`, `guardrail_decisions`

5. Optional Docker run (on any Docker-enabled host):

```bash
docker build -t zomato-order-intelligence:latest .
docker run -p 8000:8000 zomato-order-intelligence:latest
```

---

## Key Reports & Governance Documents

- `reports/partA_data_audit.md` — Data quality, leakage analysis, and chronological split verification
- `reports/partB_eta_model.md` — ETA regression comparison and final `Lasso` model report
- `reports/partB_cancel_risk.md` — Cancellation-risk CV comparison, cost threshold sweep, and SHAP report
- `reports/partB_neural_challenger.md` — PyTorch MLP challenger architecture, training log, and serving verdict
- `reports/partC_customer_intelligence.md` — K-Means + PCA segmentation, anomaly detection, and item-based CF
- `reports/partD_support_assistant.md` — Ticket triage, RAG retrieval benchmark, guardrails, and judge calibration
- `reports/partE_serving_and_responsible_ai.md` — Drift detection, fairness audit, privacy inventory, and human oversight
- `docs/verification_log.md` — API parity test, release gate pass/fail runs, latency percentiles, and 20 log lines
- `docs/model_card_eta.md` & `docs/model_card_cancel_risk.md` — Production model cards
- `docs/decisions.md` — Architecture Decision Records (ADRs) and risk register

---

## Dataset Data Dictionary

### `data/orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| `order_id` | Unique order identifier |
| `customer_id` | Foreign key joining to `customers.csv` |
| `restaurant_id` | Foreign key joining to `restaurants.csv` |
| `order_ts` | Order timestamp stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Delivery city with inconsistent case, stray spaces, and the spelling `"Bangalore"` |
| `items` | Number of items in the order |
| `order_value_inr` | Basket value in Indian Rupees (some rows stored as text such as `INR 1,240`) |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Number of active orders already assigned to the rider |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or literal text `NA`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary indicator (`0`/`1`) of whether a promo code was applied |
| `delivery_time_min` | Actual delivery duration in minutes (target of Part B, Stage 1) |
| `cancelled` | Binary order cancellation outcome (`0`/`1`, target of Part B, Stage 2) |
| `refund_issued` | Binary post-outcome refund flag (`0`/`1`, recorded after order outcome) |

### Other Dataset Files

- `data/restaurants.csv`: Restaurant metadata (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` from 1 to 3).
- `data/customers.csv`: Customer profiles (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) containing three latent behavioural segments used in Part C.
- `data/interactions.csv`: Separate user-restaurant rating panel (`user_id`, `restaurant_id`, `rating` from 1 to 5; `user_id` is distinct from `customer_id`).
- `data/tickets.csv`: Customer support tickets (`ticket_id`, `text`, `category` across six support categories).
- `data/help_center.json` & `data/golden_set.json`: 18 policy documents (`doc_id`, `text`) and 16 evaluation questions with `expected_doc_id`.
- `data/anomaly_truth.csv`: Ground-truth `order_id` list of 120 injected abnormal baskets (25–39 items, INR 14,000–40,000) used only for scoring anomaly detectors in Part C.
