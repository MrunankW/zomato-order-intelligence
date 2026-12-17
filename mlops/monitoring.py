"""Part E (Task 4): Structured JSONL prediction logging and in-memory monitoring metrics."""
from collections import deque
from datetime import datetime, timezone
import json
import os
from threading import Lock
from typing import Any, Deque, Dict, List, Optional
import numpy as np

DEFAULT_LOG_PATH = os.path.join("logs", "predictions.jsonl")


class PredictionMonitor:
    """Maintains counters, rolling cancel-flag gauge, latency distribution, and JSONL logs."""

    def __init__(self, log_path: str = DEFAULT_LOG_PATH, gauge_window: int = 100):
        self.log_path = log_path
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self.recent_cancel_flags: Deque[int] = deque(maxlen=gauge_window)
        self.latencies_ms: List[float] = []
        self._lock = Lock()

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def record_prediction(
        self,
        endpoint: str,
        model_version: str,
        prediction: Any,
        confidence: float,
        latency_ms: float,
        cancel_flag: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Update counters/gauge/latency and append one sanitized JSON line to logs/predictions.jsonl."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
        }

        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self.recent_cancel_flags.append(int(cancel_flag))

            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        return entry

    def cancel_flag_rate_gauge(self) -> float:
        """Share of the last 100 cancel-risk predictions that were flagged."""
        with self._lock:
            if not self.recent_cancel_flags:
                return 0.0
            return float(sum(self.recent_cancel_flags) / len(self.recent_cancel_flags))

    def latency_summary(self) -> Dict[str, float]:
        with self._lock:
            if not self.latencies_ms:
                return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
            arr = np.asarray(self.latencies_ms, dtype=np.float64)
            return {
                "count": int(len(arr)),
                "mean_ms": float(np.mean(arr)),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
            }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "counters": {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
            },
            "gauge": {
                "recent_100_cancel_flag_rate": round(self.cancel_flag_rate_gauge(), 4),
                "window_size": len(self.recent_cancel_flags),
            },
            "latency_distribution_ms": self.latency_summary(),
        }

    def reset(self) -> None:
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self.recent_cancel_flags.clear()
            self.latencies_ms.clear()


monitor = PredictionMonitor()