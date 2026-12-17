# Architecture & ML Decision Records + Risk Register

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
