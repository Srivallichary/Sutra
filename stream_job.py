"""stream_job.py — Docker scorer service.

Runs in the 'scorer' container. Does two things:
1. Loads the transaction graph into Neo4j (so the dashboard shows Neo4j: Live)
2. Replays the full dataset as a stream, scoring via XGBoost, writing
   per-account baselines to Valkey in real-time.

Flink substitute: Python generator loop — labeled clearly, not called Flink.
"""
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from redis import Redis
from redis.exceptions import ConnectionError as RedisConnError

FEATURES = [
    "F115", "F321", "F527", "F531", "F670", "F1692", "F2082", "F2122",
    "F2582", "F2678", "F2737", "F2956", "F3043", "F3836", "F3887", "F3889",
    "F3891", "F3894",
]

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "sutra123")
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))


def load_model_and_data():
    pkl_path = Path("artifacts/sutra_pipeline_xgb_only.pkl")
    if pkl_path.exists():
        with pkl_path.open("rb") as fh:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                payload = pickle.load(fh)
        return payload["model"], payload["X"]

    # Fallback: retrain
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier

    df = pd.read_csv("data/DataSet.csv", low_memory=False)
    X = df[FEATURES].copy().apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))
    X = (X - X.mean()) / (X.std().replace(0, 1))

    high_count = (X > X.quantile(0.90)).sum(axis=1)
    z_score = (X - X.mean()) / (X.std().replace(0, 1))
    upset = z_score.abs().mean(axis=1)
    y = ((high_count >= 3) | (upset > upset.quantile(0.90))).astype(int)

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.12, subsample=0.9,
        colsample_bytree=0.9, reg_lambda=1.0, objective="binary:logistic",
        random_state=42, n_jobs=2,
    )
    model.fit(X_train, y_train, verbose=0)
    return model, X


def load_neo4j(model, X):
    """Load transaction graph into Neo4j."""
    try:
        from phase3_graph import build_transaction_graph, load_graph_to_neo4j
        all_probs = model.predict_proba(X.to_numpy(dtype=float))[:, 1]
        threshold = float(np.quantile(all_probs, 0.93))
        sample_size = min(220, len(X))
        X_sub = X.iloc[:sample_size].reset_index(drop=True)
        probs_sub = all_probs[:sample_size]

        edge_df, risk_lookup = build_transaction_graph(
            X_sub, probs_sub, sample_size=sample_size, threshold=threshold
        )
        result = load_graph_to_neo4j(
            edge_df, risk_lookup,
            uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD
        )
        print(f"[stream_job] Neo4j load: {result['status']} — "
              f"nodes={result.get('nodes_created', 0)}, "
              f"edges={result.get('edges_created', 0)}, "
              f"rings={result.get('fraud_rings_detected', 0)}")

        # Update phase3 artifact with neo4j success
        p3_path = Path("artifacts/phase3_graph_stats.json")
        if p3_path.exists():
            p3 = json.loads(p3_path.read_text())
            p3["neo4j_status"] = result["status"]
            p3["neo4j_stats"] = {
                "node_count": result.get("nodes_created", 0),
                "edge_count": result.get("edges_created", 0),
                "fraud_rings": result.get("fraud_rings_detected", 0),
            }
            p3_path.write_text(json.dumps(p3, indent=2))
            print("[stream_job] Updated phase3_graph_stats.json with Neo4j status")
    except Exception as e:
        print(f"[stream_job] Neo4j load failed: {e}")


if __name__ == "__main__":
    print(f"[stream_job] Connecting to Valkey at {REDIS_HOST}:{REDIS_PORT}")
    client = Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

    for attempt in range(10):
        try:
            client.ping()
            print(f"[stream_job] Valkey connected (attempt {attempt + 1})")
            break
        except RedisConnError:
            print(f"[stream_job] Waiting for Valkey... ({attempt + 1}/10)")
            time.sleep(3)
    else:
        print("[stream_job] Valkey unavailable — falling back to memory store")
        client = None

    model, X = load_model_and_data()
    print(f"[stream_job] Model loaded. Dataset: {len(X)} rows.")

    # Load graph into Neo4j
    print("[stream_job] Loading transaction graph into Neo4j...")
    load_neo4j(model, X)

    # Stream all transactions with Valkey baselines
    print("[stream_job] Starting stream...")
    from phase4_streaming import score_stream_transactions_with_valkey

    results = score_stream_transactions_with_valkey(
        model=model,
        X=X,
        valkey_client=client,
        batch_size=len(X),
        replay_speed=10.0,
    )

    stats = results[-1]["_stats"]
    print(
        f"[stream_job] Complete: {stats['transactions_scored']} transactions, "
        f"{stats['anomalies_detected']} anomalies ({stats['anomaly_rate']:.1%}), "
        f"backend={stats['backend']}"
    )

    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/phase4_stream_results.json").write_text(
        json.dumps(results[-50:], indent=2, default=str)
    )
    print("[stream_job] Saved artifacts/phase4_stream_results.json")
    print("[stream_job] Idle — staying alive.")
    while True:
        time.sleep(60)
