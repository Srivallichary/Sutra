import json
from pathlib import Path

import pandas as pd

from sutra_engine import load_or_train_pipeline, prepare_features, score_stream_transactions


def build_scenarios() -> list[dict]:
    pipeline = load_or_train_pipeline()
    df = pipeline["df"]
    X, _ = prepare_features(df)
    model = pipeline["model"]
    scenarios = []
    scenarios.append({"name": "layering", "rows": [{"account_id": 0, "amount": 1000, "feature_vector": X.iloc[0].to_dict()}, {"account_id": 0, "amount": 1100, "feature_vector": X.iloc[1].to_dict()}, {"account_id": 0, "amount": 1200, "feature_vector": X.iloc[2].to_dict()}]})
    scenarios.append({"name": "smurfing", "rows": [{"account_id": 1, "amount": 50, "feature_vector": X.iloc[3].to_dict()} for _ in range(5)]})
    scenarios.append({"name": "circular", "rows": [{"account_id": 2, "amount": 2500, "feature_vector": X.iloc[4].to_dict()}, {"account_id": 3, "amount": 2500, "feature_vector": X.iloc[5].to_dict()}, {"account_id": 2, "amount": 2500, "feature_vector": X.iloc[6].to_dict()}]})
    scenarios.append({"name": "mule_chain", "rows": [{"account_id": 4, "amount": 4000, "feature_vector": X.iloc[7].to_dict()}, {"account_id": 5, "amount": 4000, "feature_vector": X.iloc[8].to_dict()}, {"account_id": 6, "amount": 4000, "feature_vector": X.iloc[9].to_dict()}]})
    scenarios.append({"name": "account_takeover", "rows": [{"account_id": 7, "amount": 9000, "feature_vector": X.iloc[10].to_dict()}]})
    return scenarios


if __name__ == "__main__":
    scenarios = build_scenarios()
    pipeline = load_or_train_pipeline()
    X, _ = prepare_features(pipeline["df"])
    model = pipeline["model"]
    results = []
    for scenario in scenarios:
        scored = []
        for row in scenario["rows"]:
            features = pd.DataFrame([row["feature_vector"]])
            prob = float(model.predict_proba(features)[0, 1])
            scored.append(prob)
        results.append({"name": scenario["name"], "detected": int(sum(p >= pipeline["threshold"] for p in scored)), "total": len(scored), "average_risk": round(sum(scored) / len(scored), 3)})
    print(json.dumps(results, indent=2))
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/fraud_scenarios.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
