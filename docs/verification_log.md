# Part E — Verification Log

## 1. FastAPI Verification & Offline Parity (`tests/api_checks.py`)

Command:
```powershell
$env:PYTHONPATH="."; python tests/api_checks.py
```

Exit status: **`0`**

```text
Pipeline check PASSED: both eta_pipeline and cancel_pipeline start with build_features.
GET checks PASSED: / (200), /health ({'status': 'ok'}), /info (200)
Validation checks PASSED: items=0 -> 422, weather='blizzard' -> 422
Offline parity PASSED (5 rows) -> max ETA diff: 0.00e+00 (< 1e-9) | max cancel prob diff: 0.00e+00 (< 1e-9)
Support ask (valid) PASSED -> refused=False, sources=['ZPOL-RF-02', 'ZPOL-PY-01', 'ZPOL-RF-03']
Support ask (injection) PASSED -> refused=True, decision=block

ALL API CHECKS PASSED (exit status 0).

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   0%|          | 1/290 [00:00<00:49,  5.81it/s]
Loading weights:   8%|▊         | 22/290 [00:00<00:04, 65.76it/s]
Loading weights:  12%|█▏        | 35/290 [00:00<00:03, 66.61it/s]
Loading weights:  16%|█▌        | 47/290 [00:00<00:03, 66.29it/s]
Loading weights:  20%|██        | 59/290 [00:00<00:03, 62.53it/s]
Loading weights:  24%|██▍       | 70/290 [00:01<00:03, 71.57it/s]
Loading weights:  27%|██▋       | 78/290 [00:01<00:03, 67.26it/s]
Loading weights:  29%|██▉       | 85/290 [00:01<00:03, 57.62it/s]
Loading weights:  33%|███▎      | 95/290 [00:01<00:02, 66.71it/s]
Loading weights:  36%|███▌      | 103/290 [00:01<00:02, 62.44it/s]
Loading weights:  38%|███▊      | 110/290 [00:01<00:03, 56.28it/s]
Loading weights:  41%|████      | 119/290 [00:02<00:03, 52.17it/s]
Loading weights:  45%|████▍     | 130/290 [00:02<00:02, 64.04it/s]
Loading weights:  48%|████▊     | 138/290 [00:02<00:02, 62.81it/s]
Loading weights:  50%|█████     | 145/290 [00:02<00:02, 58.89it/s]
Loading weights:  53%|█████▎    | 155/290 [00:02<00:02, 57.98it/s]
Loading weights:  58%|█████▊    | 168/290 [00:02<00:01, 65.88it/s]
Loading weights:  62%|██████▏   | 180/290 [00:02<00:01, 72.60it/s]
Loading weights:  65%|██████▌   | 189/290 [00:03<00:01, 60.62it/s]
Loading weights:  70%|███████   | 203/290 [00:03<00:01, 72.30it/s]
Loading weights:  74%|███████▍  | 215/290 [00:03<00:01, 65.39it/s]
Loading weights:  78%|███████▊  | 227/290 [00:03<00:00, 66.72it/s]
Loading weights:  83%|████████▎ | 240/290 [00:03<00:00, 65.54it/s]
Loading weights:  86%|████████▌ | 248/290 [00:03<00:00, 63.41it/s]
Loading weights:  89%|████████▉ | 258/290 [00:04<00:00, 70.38it/s]
Loading weights:  92%|█████████▏| 266/290 [00:04<00:00, 65.69it/s]
Loading weights:  95%|█████████▍| 275/290 [00:04<00:00, 67.07it/s]
Loading weights:  98%|█████████▊| 284/290 [00:04<00:00, 72.25it/s]
Loading weights: 100%|██████████| 290/290 [00:04<00:00, 65.67it/s]
[transformers] The following generation flags are not valid and may be ignored: ['temperature', 'top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
[transformers] Passing `generation_config` together with generation-related arguments=({'max_new_tokens', 'pad_token_id'}) is deprecated and will be removed in future versions. Please pass either a `generation_config` object OR all generation parameters explicitly, but not both.

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights:  35%|███▍      | 36/103 [00:00<00:00, 344.31it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 515.46it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights:  10%|█         | 11/105 [00:00<00:00, 109.59it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 901.80it/s]
```

---

## 2. Packaging & Docker Verification (`Dockerfile`, `.dockerignore`, `requirements.txt`)

- **Packaging artefacts created:** pinned `requirements.txt` (with `--extra-index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)` to keep Linux builds slim), `.gitignore` (excluding `__pycache__/`, `.venv/`, `chroma_db/`, `logs/`), `.dockerignore`, and slim Python 3.11 `Dockerfile` copying and installing `requirements.txt` before application code for Docker layer caching, starting Uvicorn on `0.0.0.0:8000`.
- **Docker availability statement:** Docker Engine / Docker Desktop is not installed on this Windows workstation (`docker --version` returned command not found). The `Dockerfile` and `.dockerignore` are included and ready to build on any Docker-enabled host with:
```bash
docker build -t zomato-order-intelligence:latest .
docker run -p 8000:8000 zomato-order-intelligence:latest
curl http://localhost:8000/health
```
- **Container `/support/ask` note:** Because `chroma_db/` is listed in `.gitignore` and `.dockerignore`, a fresh container without running `python scripts/partD_build_index.py` or pre-downloading Hugging Face weights safely falls back to returning `"I don't have information about that. Please contact support."` with `"refused": true`.
- **Local service health verification (FastAPI TestClient with lifespan start-up):** `GET /health` returned HTTP **`200`** with body `{"status": "ok"}`.

---

## 3. Release Gates (`mlops/pipeline_gates.py`)

### 3.1 Passing Run
Command:
```powershell
$env:PYTHONPATH="."; python mlops/pipeline_gates.py
```
Exit status: **`0`**
```text
[PASS] data_quality:
   - 0 NaNs post-imputation; exact feature counts verified; binary target; no constant features; minority share=0.0654 >= 0.05
[PASS] model_quality:
   - ETA RMSE=4.9170 (66.7% below baseline 14.7496); Cancel PR-AUC=0.3360 (>= 2x pos_rate 0.1313); 0 NaN probabilities
[PASS] output_validity:
   - All cancel-risk labels in {0, 1} (flagged=434/2392); all ETA predictions positive (min=19.18 min)

RELEASE GATES RESULT: ALL PASSED (exit code 0)
```

### 3.2 Deliberately Failing Run (Constant Feature Injected: `items`)
Command:
```powershell
$env:PYTHONPATH="."; python mlops/pipeline_gates.py --inject-constant items
```
Exit status: **`1`** (non-zero)
```text
[FAIL] data_quality:
   - Constant feature detected in eta inputs: 'items' has <= 1 unique value
   - Constant feature detected in cancel_risk inputs: 'items' has <= 1 unique value
[PASS] model_quality:
   - ETA RMSE=4.9170 (66.7% below baseline 14.7496); Cancel PR-AUC=0.3360 (>= 2x pos_rate 0.1313); 0 NaN probabilities
[PASS] output_validity:
   - All cancel-risk labels in {0, 1} (flagged=434/2392); all ETA predictions positive (min=19.18 min)

RELEASE GATES RESULT: BLOCKED (exit code 1)
```

- **Why the 5% minority-share threshold is configurable:** Real-world fraud, payment-failure, or severe cancellation events often occur naturally at 0.5%–3% prevalence, so keeping `--min-minority-share` configurable lets engineers relax the gate for legitimate rare-event pipelines while still catching accidental label corruption or single-class exports.

---

## 4. Structured Logging & Monitoring Metrics (200 Simulated Requests)

All 200 simulated requests (`100` to `/predict/eta` and `100` to `/predict/cancel-risk`) were executed via `TestClient(app)` and logged to `logs/predictions.jsonl` (excluded from Git via `.gitignore`).

### Monitoring Metrics Summary (`mlops/monitoring.py`)

| Metric Type | Metric Name | Value |
|---|---|---:|
| Counter | `total_predictions` | `200` |
| Counter | `total_errors` | `0` |
| Gauge | `recent_100_cancel_flag_rate` (last 100 cancel-risk calls) | `0.2700` (`27.00%`) |
| Latency Distribution | Mean latency (ms) | `83.081` |
| Latency Distribution | **P50 latency (ms)** | **`80.600`** |
| Latency Distribution | **P95 latency (ms)** | **`92.028`** |
| Latency Distribution | **P99 latency (ms)** | **`131.802`** |

- **Why P99 matters more than the average:** Average latency hides tail spikes caused by garbage collection, cold caches, or heavy payloads, whereas P99 measures the worst experience seen by the slowest 1% of live checkout requests—which at Zomato's scale directly translates to thousands of timeouts and abandoned orders per peak dinner hour.

### 20 Sample Structured Log Lines (`logs/predictions.jsonl`)

Each line records only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`—never raw request payloads, PII, or credentials.

```json
{"timestamp": "2026-12-17T17:44:50.075440+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 49.6369, "confidence": 0.929488, "latency_ms": 100.7549}
{"timestamp": "2026-12-17T17:44:50.171603+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.019118}, "confidence": 0.980882, "latency_ms": 83.3254}
{"timestamp": "2026-12-17T17:44:50.267602+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 57.0339, "confidence": 0.938633, "latency_ms": 81.93}
{"timestamp": "2026-12-17T17:44:50.363308+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 1, "cancel_probability": 0.204628}, "confidence": 0.795372, "latency_ms": 82.5996}
{"timestamp": "2026-12-17T17:44:50.459191+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 58.9974, "confidence": 0.940675, "latency_ms": 82.9929}
{"timestamp": "2026-12-17T17:44:50.555032+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.011209}, "confidence": 0.988791, "latency_ms": 83.0}
{"timestamp": "2026-12-17T17:44:50.650498+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 35.3473, "confidence": 0.900983, "latency_ms": 82.665}
{"timestamp": "2026-12-17T17:44:50.762491+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.007295}, "confidence": 0.992705, "latency_ms": 98.8503}
{"timestamp": "2026-12-17T17:44:50.864158+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 58.5381, "confidence": 0.94021, "latency_ms": 91.302}
{"timestamp": "2026-12-17T17:44:50.943703+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 1, "cancel_probability": 0.531603}, "confidence": 0.531603, "latency_ms": 83.1324}
{"timestamp": "2026-12-17T17:44:51.039237+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 35.9701, "confidence": 0.902697, "latency_ms": 84.0239}
{"timestamp": "2026-12-17T17:44:51.145863+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.050501}, "confidence": 0.949499, "latency_ms": 82.3255}
{"timestamp": "2026-12-17T17:44:51.231526+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 56.9045, "confidence": 0.938493, "latency_ms": 82.176}
{"timestamp": "2026-12-17T17:44:51.327375+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.096249}, "confidence": 0.903751, "latency_ms": 80.2291}
{"timestamp": "2026-12-17T17:44:51.427431+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 51.0485, "confidence": 0.931438, "latency_ms": 88.0268}
{"timestamp": "2026-12-17T17:44:51.518714+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.046478}, "confidence": 0.953522, "latency_ms": 87.5486}
{"timestamp": "2026-12-17T17:44:51.614289+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 59.1265, "confidence": 0.940805, "latency_ms": 81.9814}
{"timestamp": "2026-12-17T17:44:51.712789+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.07732}, "confidence": 0.92268, "latency_ms": 82.591}
{"timestamp": "2026-12-17T17:44:51.806082+00:00", "model_version": "eta-lasso-v1.0", "endpoint": "/predict/eta", "prediction": 44.8046, "confidence": 0.921883, "latency_ms": 80.7172}
{"timestamp": "2026-12-17T17:44:51.885883+00:00", "model_version": "cancel-logreg-v1.0", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0, "cancel_probability": 0.014594}, "confidence": 0.985406, "latency_ms": 82.3203}
```
