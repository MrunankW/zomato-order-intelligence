"""Part E (Tasks 1-4): Run API checks, release gates, 200-request latency test, and write docs/verification_log.md."""
import json
import os
import subprocess
import sys
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import DEFAULT_LOG_PATH, monitor
from tests.api_checks import REQUIRED_INPUT_COLS, row_to_payload

FENCE = "`" * 3


def run_cmd(args):
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    proc = subprocess.run(
        args,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def main() -> None:
    os.makedirs("docs", exist_ok=True)

    # 1. Capture tests/api_checks.py run
    print("Running tests/api_checks.py...")
    api_rc, api_out = run_cmd([sys.executable, "tests/api_checks.py"])
    assert api_rc == 0, f"api_checks.py failed (rc={api_rc}):\n{api_out}"
    print("  -> api_checks.py PASSED (exit 0)")

    # 2. Capture passing and deliberately failing mlops/pipeline_gates.py runs
    print("Running mlops/pipeline_gates.py (passing & failing runs)...")
    gate_pass_rc, gate_pass_out = run_cmd([sys.executable, "mlops/pipeline_gates.py"])
    assert gate_pass_rc == 0, f"Passing gate unexpectedly failed:\n{gate_pass_out}"

    gate_fail_rc, gate_fail_out = run_cmd(
        [sys.executable, "mlops/pipeline_gates.py", "--inject-constant", "items"]
    )
    assert gate_fail_rc != 0, "Failing gate unexpectedly exited with 0!"
    print(f"  -> gates PASS rc={gate_pass_rc}, FAIL rc={gate_fail_rc}")

    # 3. Run 200 simulated requests through TestClient(app) & collect metrics + 20 JSONL lines
    print("Running 200 simulated prediction requests through TestClient...")
    if os.path.exists(DEFAULT_LOG_PATH):
        os.remove(DEFAULT_LOG_PATH)
    monitor.reset()

    test_df = pd.read_csv("data/test.csv").dropna(subset=REQUIRED_INPUT_COLS).reset_index(drop=True)
    sample_100 = test_df.head(100)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200 and health_resp.json() == {"status": "ok"}

        for _, row in sample_100.iterrows():
            payload = row_to_payload(row)
            r1 = client.post("/predict/eta", json=payload)
            assert r1.status_code == 200
            r2 = client.post("/predict/cancel-risk", json=payload)
            assert r2.status_code == 200

    snap = monitor.snapshot()
    lat = snap["latency_distribution_ms"]
    assert snap["counters"]["total_predictions"] == 200

    with open(DEFAULT_LOG_PATH, "r", encoding="utf-8") as f:
        all_lines = [line.strip() for line in f if line.strip()]
    assert len(all_lines) == 200
    sample_20 = all_lines[:20]
    sample_20_block = "\n".join(sample_20)

    # Verify zero PII or raw request body fields in logged lines
    forbidden_keys = {"order_ts", "city", "payment_mode", "restaurant_id", "customer_id", "email", "phone"}
    for line in sample_20:
        parsed = json.loads(line)
        assert forbidden_keys.isdisjoint(parsed.keys()), f"Forbidden key found in log line: {parsed.keys()}"

    print(
        f"  -> 200 requests complete | P50={lat['p50_ms']:.3f} ms | "
        f"P95={lat['p95_ms']:.3f} ms | P99={lat['p99_ms']:.3f} ms | "
        f"Last-100 cancel flag gauge={snap['gauge']['recent_100_cancel_flag_rate']:.2%}"
    )

    # 4. Write docs/verification_log.md
    sections = [
        "# Part E — Verification Log\n",
        "## 1. FastAPI Verification & Offline Parity (`tests/api_checks.py`)\n",
        "Command:",
        f"{FENCE}powershell",
        '$env:PYTHONPATH="."; python tests/api_checks.py',
        f"{FENCE}\n",
        f"Exit status: **`{api_rc}`**\n",
        f"{FENCE}text",
        api_out,
        f"{FENCE}\n",
        "---\n",
        "## 2. Packaging & Docker Verification (`Dockerfile`, `.dockerignore`, `requirements.txt`)\n",
        "- **Packaging artefacts created:** pinned `requirements.txt` (with `--extra-index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)` to keep Linux builds slim), `.gitignore` (excluding `__pycache__/`, `.venv/`, `chroma_db/`, `logs/`), `.dockerignore`, and slim Python 3.11 `Dockerfile` copying and installing `requirements.txt` before application code for Docker layer caching, starting Uvicorn on `0.0.0.0:8000`.",
        "- **Docker availability statement:** Docker Engine / Docker Desktop is not installed on this Windows workstation (`docker --version` returned command not found). The `Dockerfile` and `.dockerignore` are included and ready to build on any Docker-enabled host with:",
        f"{FENCE}bash",
        "docker build -t zomato-order-intelligence:latest .",
        "docker run -p 8000:8000 zomato-order-intelligence:latest",
        "curl http://localhost:8000/health",
        f"{FENCE}",
        "- **Container `/support/ask` note:** Because `chroma_db/` is listed in `.gitignore` and `.dockerignore`, a fresh container without running `python scripts/partD_build_index.py` or pre-downloading Hugging Face weights safely falls back to returning `\"I don't have information about that. Please contact support.\"` with `\"refused\": true`.",
        f"- **Local service health verification (FastAPI TestClient with lifespan start-up):** `GET /health` returned HTTP **`{health_resp.status_code}`** with body `{json.dumps(health_resp.json())}`.\n",
        "---\n",
        "## 3. Release Gates (`mlops/pipeline_gates.py`)\n",
        "### 3.1 Passing Run",
        "Command:",
        f"{FENCE}powershell",
        '$env:PYTHONPATH="."; python mlops/pipeline_gates.py',
        f"{FENCE}",
        f"Exit status: **`{gate_pass_rc}`**",
        f"{FENCE}text",
        gate_pass_out,
        f"{FENCE}\n",
        "### 3.2 Deliberately Failing Run (Constant Feature Injected: `items`)",
        "Command:",
        f"{FENCE}powershell",
        '$env:PYTHONPATH="."; python mlops/pipeline_gates.py --inject-constant items',
        f"{FENCE}",
        f"Exit status: **`{gate_fail_rc}`** (non-zero)",
        f"{FENCE}text",
        gate_fail_out,
        f"{FENCE}\n",
        "- **Why the 5% minority-share threshold is configurable:** Real-world fraud, payment-failure, or severe cancellation events often occur naturally at 0.5%–3% prevalence, so keeping `--min-minority-share` configurable lets engineers relax the gate for legitimate rare-event pipelines while still catching accidental label corruption or single-class exports.\n",
        "---\n",
        "## 4. Structured Logging & Monitoring Metrics (200 Simulated Requests)\n",
        "All 200 simulated requests (`100` to `/predict/eta` and `100` to `/predict/cancel-risk`) were executed via `TestClient(app)` and logged to `logs/predictions.jsonl` (excluded from Git via `.gitignore`).\n",
        "### Monitoring Metrics Summary (`mlops/monitoring.py`)\n",
        "| Metric Type | Metric Name | Value |",
        "|---|---|---:|",
        f"| Counter | `total_predictions` | `{snap['counters']['total_predictions']}` |",
        f"| Counter | `total_errors` | `{snap['counters']['total_errors']}` |",
        f"| Gauge | `recent_100_cancel_flag_rate` (last 100 cancel-risk calls) | `{snap['gauge']['recent_100_cancel_flag_rate']:.4f}` (`{snap['gauge']['recent_100_cancel_flag_rate']:.2%}`) |",
        f"| Latency Distribution | Mean latency (ms) | `{lat['mean_ms']:.3f}` |",
        f"| Latency Distribution | **P50 latency (ms)** | **`{lat['p50_ms']:.3f}`** |",
        f"| Latency Distribution | **P95 latency (ms)** | **`{lat['p95_ms']:.3f}`** |",
        f"| Latency Distribution | **P99 latency (ms)** | **`{lat['p99_ms']:.3f}`** |\n",
        "- **Why P99 matters more than the average:** Average latency hides tail spikes caused by garbage collection, cold caches, or heavy payloads, whereas P99 measures the worst experience seen by the slowest 1% of live checkout requests—which at Zomato's scale directly translates to thousands of timeouts and abandoned orders per peak dinner hour.\n",
        "### 20 Sample Structured Log Lines (`logs/predictions.jsonl`)\n",
        "Each line records only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`—never raw request payloads, PII, or credentials.\n",
        f"{FENCE}json",
        sample_20_block,
        f"{FENCE}\n",
    ]

    with open("docs/verification_log.md", "w", encoding="utf-8") as f:
        f.write("\n".join(sections))
    print("\nSaved docs/verification_log.md successfully!")


if __name__ == "__main__":
    main()