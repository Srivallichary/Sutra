"""Phase 4: Streaming Layer - real Valkey-backed baselines with a Python streaming substitute for Flink."""
import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
from redis import Redis
from redis.exceptions import ConnectionError
from xgboost import XGBClassifier


class ValkeyStreamBaseline:
    """Behavioral baseline storage in Valkey for streaming transactions."""

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self.client = Redis(host=host, port=port, db=db, decode_responses=True)
        self.memory_store: dict[str, dict[str, Any]] = {}
        self.backend = "valkey"
        try:
            self.client.ping()
        except ConnectionError:
            self.backend = "memory"

    def get_baseline(self, account_id: int) -> dict[str, Any]:
        key = f"baseline:{account_id}"
        if self.backend == "valkey":
            raw = self.client.get(key)
            if raw:
                return json.loads(raw)
        else:
            raw = self.memory_store.get(key)
            if raw:
                return raw
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": float("inf"), "max": float("-inf")}

    def update_baseline(self, account_id: int, score: float) -> dict[str, Any]:
        baseline = self.get_baseline(account_id)
        count = baseline["count"] + 1
        delta = score - baseline["mean"]
        mean = baseline["mean"] + delta / count
        delta2 = score - mean
        variance = baseline["std"] ** 2 + delta * delta2
        std = math.sqrt(max(variance / count, 0.0))
        min_score = min(baseline.get("min", float("inf")), score)
        max_score = max(baseline.get("max", float("-inf")), score)

        updated = {
            "count": count,
            "mean": mean,
            "std": std,
            "min": min_score,
            "max": max_score,
        }
        key = f"baseline:{account_id}"
        if self.backend == "valkey":
            self.client.set(key, json.dumps(updated), ex=86400)
        else:
            self.memory_store[key] = updated
        return updated

    def is_anomalous(self, account_id: int, score: float, threshold_sigma: float = 2.5) -> bool:
        baseline = self.get_baseline(account_id)
        if baseline["count"] < 5:
            return False
        z_score = abs((score - baseline["mean"]) / (baseline["std"] + 1e-6))
        return z_score > threshold_sigma

    def clear(self):
        if self.backend == "valkey":
            for key in self.client.scan_iter("baseline:*"):
                self.client.delete(key)
        else:
            self.memory_store.clear()


def score_stream_transactions_with_valkey(
    model: XGBClassifier,
    X: pd.DataFrame,
    valkey_client: Redis | None = None,
    batch_size: int = 140,
    replay_speed: float = 1.0,
) -> list[dict[str, Any]]:
    """Score transactions as a simulated stream and maintain rolling baselines.

    If valkey_client is provided (e.g. from stream_job.py pointing at the Docker
    service name 'valkey'), it is used directly.  Otherwise falls back to
    localhost:6379 for local runs.
    """
    if valkey_client is not None:
        # Caller already has a connected client — use it directly
        baseline_store = ValkeyStreamBaseline.__new__(ValkeyStreamBaseline)
        baseline_store.memory_store = {}
        baseline_store.client = valkey_client
        try:
            valkey_client.ping()
            baseline_store.backend = "valkey"
        except Exception:
            baseline_store.backend = "memory"
    else:
        # Local run: try localhost, fall back to memory automatically
        baseline_store = ValkeyStreamBaseline(host="localhost", port=6379, db=0)

    results = []
    n_anomalies = 0

    for idx in range(min(batch_size, len(X))):
        features = X.iloc[idx : idx + 1]
        prob = float(model.predict_proba(features)[0, 1])
        account_id = idx % 100
        baseline = baseline_store.update_baseline(account_id, prob)
        is_anomaly = baseline_store.is_anomalous(account_id, prob, threshold_sigma=2.5)
        if is_anomaly:
            n_anomalies += 1

        results.append(
            {
                "idx": idx,
                "account_id": account_id,
                "risk_score": round(prob, 4),
                "baseline_mean": round(baseline["mean"], 4),
                "baseline_std": round(baseline["std"], 4),
                "baseline_count": baseline["count"],
                "anomaly_detected": is_anomaly,
            }
        )
        time.sleep(0.001 / replay_speed)

    stats = {
        "transactions_scored": len(results),
        "anomalies_detected": n_anomalies,
        "anomaly_rate": round(n_anomalies / len(results), 3) if results else 0,
        "backend": baseline_store.backend,
    }
    results.append({"_stats": stats})
    return results


def load_stream_results_artifact(results: list[dict], path: str = "artifacts/phase4_stream_results.json"):
    Path("artifacts").mkdir(exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    import pickle

    with open("artifacts/sutra_pipeline_xgb_only.pkl", "rb") as f:
        pipeline = pickle.load(f)

    X = pipeline["X"]
    model = pipeline["model"]

    print("Simulated streaming loop (Python substitute for Flink)")
    results = score_stream_transactions_with_valkey(model, X, batch_size=140)
    print(f"Streamed {len([r for r in results if '_stats' not in r])} transactions")
    print(f"Backend: {results[-1]['_stats']['backend']}")
    print(f"Anomalies detected: {results[-1]['_stats']['anomalies_detected']}")

    load_stream_results_artifact(results)
    print("✓ Stream results saved to artifacts/phase4_stream_results.json")
