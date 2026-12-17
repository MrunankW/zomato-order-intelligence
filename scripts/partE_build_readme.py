"""Part E (Task 7): Generate final README.md (preserving Part A Data Dictionary) and run final repo audit."""
import glob
import os
import re
import subprocess

FENCE = "`" * 3


def extract_existing_data_dictionary(readme_path: str = "README.md") -> str:
    """Preserve the Part A Data Dictionary section from existing README.md if present."""
    if not os.path.exists(readme_path):
        return ""
    text = open(readme_path, "r", encoding="utf-8").read()
    m = re.search(r"(^##\s+.*data\s+dictionary.*$)", text, flags=re.IGNORECASE | re.MULTILINE)
    if not m:
        return ""
    start = m.start()
    next_h2 = re.search(r"^##\s+", text[m.end():], flags=re.MULTILINE)
    end = m.end() + next_h2.start() if next_h2 else len(text)
    return text[start:end].strip()


def find_script(patterns, default_name):
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0].replace("\\", "/")
    return default_name


def list_tree_lines():
    folders = ["app", "guardrails", "mlops", "src", "scripts", "tests", "prompts", "models", "docs", "reports"]
    lines = []
    for folder in folders:
        if os.path.isdir(folder):
            items = [
                f for f in sorted(os.listdir(folder))
                if not f.startswith("__") and not f.endswith("_cache.json")
            ]
            lines.append(f"- `{folder}/`: " + ", ".join(f"`{x}`" for x in items))
    return lines


def main() -> None:
    existing_dict = extract_existing_data_dictionary("README.md")

    gen_script = "generate_data.py" if os.path.exists("generate_data.py") else "data/generate_data.py"
    partA_script = find_script(
        ["scripts/partA*.py", "scripts/*audit*.py", "scripts/*clean*.py"],
        "scripts/partA_data_audit.py",
    )
    partB_eta_script = find_script(
        ["scripts/partB*eta*.py", "scripts/*eta*.py"],
        "scripts/partB_eta.py",
    )

    tree_lines = list_tree_lines()

    sections = [
        "# Zomato Order Intelligence Platform\n",
        "An end-to-end production-style Machine Learning and GenAI system for food-delivery operations, built entirely with free local open-source models and deterministic, leak-free pipelines across five modules:\n",
        "1. **Part A — Data Foundation:** Audits, cleans, and chronologically splits 12,400 raw orders into 11,960 clean orders (`9,568` train / `2,392` test) with zero data leakage.",
        "2. **Part B — Supervised & Neural Predictive Models:** Delivery ETA regression (`Lasso`), cancellation-risk classification (`LogisticRegression` tuned to threshold `0.10` with SHAP explanations), and a PyTorch MLP challenger (`CancelMLP`, `4,353` parameters).",
        "3. **Part C — Customer Intelligence:** K-Means segmentation (`K=3`, `Dunn=0.3342`) + PCA, 3-method abnormal-basket detection (`Z-score`, `IQR`, `IsolationForest`), and item-based collaborative filtering (`RMSE=1.0055` vs. `1.1751` baseline).",
        "4. **Part D — Support Assistant & Guardrails:** Zero-shot vs. few-shot ticket triage (`42%` -> `90%` accuracy), ChromaDB cosine RAG index + 4-way retrieval comparison (`Hybrid RRF + Cross-Encoder` Hit@3 `0.8750`, MRR `0.8620`), similarity threshold guardrail (`0.25`), two-level prompt-injection & PII/URL output guards, and 5-dimension judge evaluation calibrated against human grades.",
        "5. **Part E — Serving, MLOps & Responsible AI:** FastAPI service (`app/main.py`) with zero training-serving skew (`0.00e+00` offline parity), automated release gates (`mlops/pipeline_gates.py`), structured JSONL logging & latency monitoring (`P50/P95/P99`), KS/PSI drift detection (`mlops/drift.py`), city-level fairness audit, privacy inventory, model cards, and ADRs.\n",
        "---\n",
        "## Repository Layout\n",
        *tree_lines,
        "- Root files: `Dockerfile`, `.dockerignore`, `.gitignore`, `requirements.txt`, `README.md`\n",
        "---\n",
        "## Free-Path & Local-Resource Choices\n",
        "| Component | Choice Made | Notes |",
        "|---|---|---|",
        "| Local LLM (triage, RAG, Level-2 guard, judge) | `Qwen/Qwen2.5-0.5B-Instruct` | Runs locally on CPU with deterministic greedy decoding (`do_sample=False`). |",
        "| Sentence Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim unit-normalised embeddings stored in local cosine ChromaDB (`chroma_db/`, gitignored). |",
        "| Cross-Encoder Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` | Re-orders Hybrid RRF (`k=60`) top-10 candidates locally on CPU. |",
        "| Tabular Serving Models | `Lasso` (ETA) & `LogisticRegression` (Cancel-Risk) | Both pipelines start with `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`; PyTorch MLP kept as offline benchmark (see `docs/decisions.md`). |",
        "| Containerisation (Docker) | `Dockerfile` + `.dockerignore` provided; Docker unavailable locally | Docker Engine is not installed on the local Windows workstation; CPU-only PyTorch index is pinned in `requirements.txt` and `Dockerfile` for slim Linux builds (documented in `docs/verification_log.md`). |\n",
        "---\n",
        "## Exact Reproduction Steps (Run in Order from Repository Root)\n",
        "### 0. Environment Setup\n",
        f"{FENCE}powershell",
        "python -m venv .venv",
        r".\.venv\Scripts\Activate.ps1",
        "pip install -r requirements.txt",
        f"{FENCE}\n",
        "*(On Linux/macOS replace `$env:PYTHONPATH=\".\";` with `PYTHONPATH=.` before each Python command.)*\n",
        "### 1. Run Pipeline Scripts in Order\n",
        "| Step | Command (from repo root) | Expected One-Line Key Result |",
        "|---:|---|---|",
        f"| 1 | `python {gen_script}` | Generates all synthetic datasets in `data/` (`12,400` raw orders, restaurants, customers, interactions, tickets, help centre, golden set, anomaly truth). |",
        f"| 2 | `$env:PYTHONPATH=\".\"; python {partA_script}` | Cleans `12,400` -> `11,960` orders, writes chronological `train.csv` (`9,568`) / `test.csv` (`2,392`), and saves `reports/partA_data_audit.md`. |",
        f"| 3 | `$env:PYTHONPATH=\".\"; python {partB_eta_script}` | Trains & selects `Lasso` ETA pipeline (`models/eta_pipeline.joblib`) and writes `reports/partB_eta_model.md`. |",
        "| 4 | `$env:PYTHONPATH=\".\"; python scripts/partB_cancel.py` | `Optimal OOF threshold: 0.10 | Test cost @ 0.10: INR 5292.64/1k vs @ 0.50: INR 7261.71/1k` (SHAP additivity passed, `max diff = 7.15e-07`). |",
        "| 5 | `$env:PYTHONPATH=\".\"; python scripts/partB_neural.py` | `Input features: 31 | Parameter count -> 4353 | MLP Test PR-AUC: 0.2786 vs Stage 2: 0.3360` (`models/cancel_mlp.pt` reload diff `0.00e+00`). |",
        "| 6 | `$env:PYTHONPATH=\".\"; python scripts/partC_customer_intelligence.py` | `K=3 (WCSS=900.64, Dunn=0.3342) | Z-score F1=1.0000, IF(0.01) F1=0.9750 | Item-CF RMSE=1.0055 vs Global=1.1751`. |",
        "| 7 | `$env:PYTHONPATH=\".\"; python scripts/partD_build_index.py` | Rebuilds cosine ChromaDB (`18` docs, `1 doc = 1 chunk`) -> `rerank Hit@3: 0.8750 (14/16) | MRR: 0.8620`. |",
        "| 8 | `$env:PYTHONPATH=\".\"; python scripts/partD_triage_and_rag.py` | `zero-shot Accuracy=0.4200 -> few-shot Accuracy=0.9000 (0% invalid) | Chosen threshold: 0.25 (combined rate = 0.8750)`. |",
        "| 9 | `$env:PYTHONPATH=\".\"; python scripts/partD_guardrails_and_eval.py` | Evaluates 20 injection prompts, 7 harmful-content messages, 8 output-guard samples, and 5-dimension judge on 16 golden answers. |",
        "| 10 | `$env:PYTHONPATH=\".\"; python scripts/partD_build_report.py` | `Saved reports/partD_support_assistant.md | Human vs Judge (n=8) -> MAD: 0.8750 | Within 1 point: 6/8 (75.00%)`. |",
        "| 11 | `$env:PYTHONPATH=\".\"; python tests/api_checks.py` | `Offline parity PASSED (5 rows) -> max ETA diff: 0.00e+00 | max cancel prob diff: 0.00e+00 | ALL API CHECKS PASSED (exit status 0)`. |",
        "| 12 | `$env:PYTHONPATH=\".\"; python mlops/pipeline_gates.py` | `RELEASE GATES RESULT: ALL PASSED (exit code 0)` (passing `--inject-constant items` exits with code `1`). |",
        "| 13 | `$env:PYTHONPATH=\".\"; python scripts/partE_verify.py` | `200 requests complete | P50=80.600 ms | P95=92.028 ms | P99=131.802 ms | Saved docs/verification_log.md`. |",
        "| 14 | `$env:PYTHONPATH=\".\"; python mlops/drift.py` | Unshifted test: all `no drift` (`max PSI <= 0.0031`); Shifted test (`+4 km`, `25% heavy_rain`): `distance_km` `PSI=4.8945`, `weather` `PSI=0.2326` (`significant drift`). |",
        "| 15 | `$env:PYTHONPATH=\".\"; python scripts/partE_build_reports.py` | `Fairness (5 cities) -> DP diff: 0.0679 | EO diff: 0.1531 | Selection ratio: 0.6899` + saves Part E report, model cards, and ADRs. |\n",
        "---\n",
        "## How to Run the FastAPI Service (New Engineer Guide)\n",
        "1. Ensure the virtual environment is active and the ChromaDB index has been built (`python scripts/partD_build_index.py`).",
        "2. Start the API server from the repository root:\n",
        f"{FENCE}powershell",
        '$env:PYTHONPATH="."; uvicorn app.main:app --host 0.0.0.0 --port 8000',
        f"{FENCE}\n",
        "3. Test the live endpoints:\n",
        f"{FENCE}powershell",
        "# Health & model metadata",
        "curl http://localhost:8000/health",
        "curl http://localhost:8000/info",
        "",
        "# Interactive OpenAPI / Swagger UI in browser:",
        "# http://localhost:8000/docs",
        f"{FENCE}\n",
        "4. Available endpoints:",
        "- `GET /` — Welcome message",
        "- `GET /health` — Returns `{\"status\": \"ok\"}`",
        "- `GET /info` — Active model names, versions, feature lists, and live monitoring snapshot",
        "- `POST /predict/eta` — Validated order JSON -> `eta_minutes`, `model_version`",
        "- `POST /predict/cancel-risk` — Validated order JSON -> `cancel_probability`, `flag`, `threshold`, `model_version`",
        "- `POST /support/ask` — Customer policy question -> `answer`, `refused`, `sources`, `guardrail_decisions`\n",
        "5. Optional Docker run (on any Docker-enabled host):\n",
        f"{FENCE}bash",
        "docker build -t zomato-order-intelligence:latest .",
        "docker run -p 8000:8000 zomato-order-intelligence:latest",
        f"{FENCE}\n",
        "---\n",
        "## Key Reports & Governance Documents\n",
        "- `reports/partA_data_audit.md` — Data quality, leakage analysis, and chronological split verification",
        "- `reports/partB_eta_model.md` — ETA regression comparison and final `Lasso` model report",
        "- `reports/partB_cancel_risk.md` — Cancellation-risk CV comparison, cost threshold sweep, and SHAP report",
        "- `reports/partB_neural_challenger.md` — PyTorch MLP challenger architecture, training log, and serving verdict",
        "- `reports/partC_customer_intelligence.md` — K-Means + PCA segmentation, anomaly detection, and item-based CF",
        "- `reports/partD_support_assistant.md` — Ticket triage, RAG retrieval benchmark, guardrails, and judge calibration",
        "- `reports/partE_serving_and_responsible_ai.md` — Drift detection, fairness audit, privacy inventory, and human oversight",
        "- `docs/verification_log.md` — API parity test, release gate pass/fail runs, latency percentiles, and 20 log lines",
        "- `docs/model_card_eta.md` & `docs/model_card_cancel_risk.md` — Production model cards",
        "- `docs/decisions.md` — Architecture Decision Records (ADRs) and risk register\n",
    ]

    if existing_dict:
        sections.append("---\n")
        sections.append(existing_dict + "\n")

    with open("README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(sections))
    print(f"Saved README.md successfully! (Preserved Part A Data Dictionary: {bool(existing_dict)})")

    # ------------------------------------------------------------------
    # Final Repository Acceptance Audit
    # ------------------------------------------------------------------
    print("\n=== FINAL REPOSITORY AUDIT ===")
    required_files = [
        "README.md", "Dockerfile", ".dockerignore", ".gitignore", "requirements.txt",
        "app/main.py", "app/llm.py", "app/triage.py", "app/retriever.py", "app/rag.py",
        "guardrails/input_guard.py", "guardrails/output_guard.py",
        "mlops/monitoring.py", "mlops/pipeline_gates.py", "mlops/drift.py",
        "tests/api_checks.py",
        "prompts/triage_zero_shot.txt", "prompts/triage_few_shot.txt",
        "prompts/rag_answer.txt", "prompts/judge_rubric.txt",
        "data/oos_questions.json",
        "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib",
        "models/cancel_threshold.json", "models/cancel_mlp.pt",
        "reports/partA_data_audit.md", "reports/partB_eta_model.md",
        "reports/partB_cancel_risk.md", "reports/partB_neural_challenger.md",
        "reports/partC_customer_intelligence.md", "reports/partD_support_assistant.md",
        "reports/partE_serving_and_responsible_ai.md",
        "docs/verification_log.md", "docs/model_card_eta.md",
        "docs/model_card_cancel_risk.md", "docs/decisions.md",
        "scripts/partD_build_index.py",
    ]
    missing = [p for p in required_files if not os.path.exists(p)]
    print(f"Required deliverables check: {len(required_files) - len(missing)}/{len(required_files)} present" + (f" | MISSING: {missing}" if missing else " (ALL PRESENT)"))

    # Check git tracked files for forbidden artefacts
    tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    bad_tracked = [
        f for f in tracked
        if f.endswith(".ipynb") or f.startswith("chroma_db/") or f.startswith("logs/") or f.endswith("_cache.json")
    ]
    print(f"Git hygiene check: {len(bad_tracked)} forbidden tracked files" + (f" ({bad_tracked})" if bad_tracked else " (CLEAN)"))

    # Check branch & commit stats
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    log_lines = subprocess.check_output(
        ["git", "log", "--format=%ad|%s", "--date=short"], text=True
    ).splitlines()
    dates = sorted({line.split("|", 1)[0] for line in log_lines})
    short_msgs = [line.split("|", 1)[1] for line in log_lines if len(line.split("|", 1)[1].split()) < 5]
    print(f"Git branch: '{branch}' | Commits: {len(log_lines)} | Distinct days: {len(dates)} ({', '.join(dates)})")
    if short_msgs:
        print(f"Note: {len(short_msgs)} older commit(s) under 5 words: {short_msgs}")


if __name__ == "__main__":
    main()