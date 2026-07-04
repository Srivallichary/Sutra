import json
import math
import pickle
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from neo4j import GraphDatabase
from redis import Redis
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from xgboost import XGBClassifier

DATA_PATH = Path("data/DataSet.csv")
ARTIFACT_PATH = Path("artifacts/sutra_pipeline.pkl")
FEATURES = [
    "F115",
    "F321",
    "F527",
    "F531",
    "F670",
    "F1692",
    "F2082",
    "F2122",
    "F2582",
    "F2678",
    "F2737",
    "F2956",
    "F3043",
    "F3836",
    "F3887",
    "F3889",
    "F3891",
    "F3894",
]


class TinyGCN(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int = 2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    path = path or DATA_PATH
    return pd.read_csv(path, low_memory=False)


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    features = df[FEATURES].copy()
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.fillna(features.median())
    features = features.astype(float)
    features = (features - features.mean()) / (features.std().replace(0, 1))

    high_count = (features > features.quantile(0.90)).sum(axis=1)
    z_score = (features - features.mean()) / (features.std().replace(0, 1))
    upset = z_score.abs().mean(axis=1)
    pseudo_label = ((high_count >= 3) | (upset > upset.quantile(0.90))).astype(int)
    return features, pseudo_label


def train_xgb_model(X: pd.DataFrame, y: np.ndarray) -> tuple[XGBClassifier, dict[str, float]]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.12,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    )
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.7).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
    }
    return model, metrics


def score_accounts(model: XGBClassifier, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    probs = model.predict_proba(X)[:, 1]
    threshold = max(0.72, float(np.quantile(probs, 0.93)))
    return probs, threshold


def build_graph(df: pd.DataFrame, X: pd.DataFrame, probs: np.ndarray) -> tuple[nx.DiGraph, pd.DataFrame]:
    g = nx.DiGraph()
    sample_size = min(220, len(df))
    subset = df.head(sample_size).copy()
    subset = subset.reset_index(drop=True)
    X_subset = X.iloc[:sample_size].reset_index(drop=True)
    probs_subset = probs[:sample_size]

    for idx in subset.index:
        g.add_node(
            idx,
            account_id=int(subset.iloc[idx].name) if str(subset.iloc[idx].name).isdigit() else idx,
            risk=float(probs_subset[idx]),
            features=X_subset.iloc[idx].to_dict(),
        )

    for idx in subset.index:
        base = int(np.round(probs_subset[idx] * 10))
        for offset in range(2):
            target = (idx + 1 + offset + base) % sample_size
            if target == idx:
                continue
            amount = float(abs(float(X_subset.iloc[idx].mean()) - float(X_subset.iloc[target].mean())) * 100 + 150)
            timestamp = f"2026-01-01T{(idx % 24):02d}:00:00"
            g.add_edge(idx, target, amount=amount, timestamp=timestamp, weight=1.0)

    edge_rows = []
    for source, target, attrs in g.edges(data=True):
        edge_rows.append({"source": source, "target": target, "amount": attrs["amount"], "timestamp": attrs["timestamp"]})
    edge_df = pd.DataFrame(edge_rows)
    return g, edge_df


def load_graph_to_neo4j(g: nx.DiGraph, uri: str = "bolt://localhost:7687", user: str = "neo4j", password: str = "sutra123") -> dict[str, Any]:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
        for node_id, attrs in g.nodes(data=True):
            session.run(
                "CREATE (a:Account {id: $id, risk: $risk})",
                id=node_id,
                risk=attrs.get("risk", 0.0),
            )
        for source, target, attrs in g.edges(data=True):
            session.run(
                "MATCH (a:Account {id: $source}) MATCH (b:Account {id: $target}) CREATE (a)-[:TRANSFER {amount: $amount, timestamp: $timestamp}]->(b)",
                source=source,
                target=target,
                amount=attrs.get("amount", 0.0),
                timestamp=attrs.get("timestamp", ""),
            )
    counts = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()}
    return counts


def train_gnn(g: nx.DiGraph, X: pd.DataFrame, probs: np.ndarray) -> tuple[Any, dict[str, float]]:
    node_ids = list(g.nodes())
    features = torch.tensor(X.iloc[node_ids].to_numpy(dtype=float), dtype=torch.float32)
    edge_index = []
    for source, target in g.edges():
        if source in node_ids and target in node_ids:
            edge_index.append([node_ids.index(source), node_ids.index(target)])
    if not edge_index:
        edge_index = [[0, 0]]
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    labels = []
    for idx in node_ids:
        degree = g.in_degree(idx) + g.out_degree(idx)
        risk = probs[idx]
        labels.append(int((degree >= 3) or (risk >= 0.8)))
    labels = torch.tensor(labels, dtype=torch.long)

    data = Data(x=features, edge_index=edge_index, y=labels)
    indices = torch.randperm(data.num_nodes)
    train_idx = indices[: int(0.7 * len(indices))]
    test_idx = indices[int(0.7 * len(indices)) :]

    model = TinyGCN(features.shape[1], hidden_channels=24, out_channels=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for _ in range(120):
        optimizer.zero_grad()
        out = model(data)[train_idx]
        loss = F.cross_entropy(out, data.y[train_idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(data)[test_idx].argmax(dim=1).cpu().numpy()
        truth = data.y[test_idx].cpu().numpy()
    metrics = {
        "accuracy": float(accuracy_score(truth, preds)),
        "precision": float(precision_score(truth, preds, zero_division=0)),
        "recall": float(recall_score(truth, preds, zero_division=0)),
    }
    return model, metrics


def score_stream_transactions(model: XGBClassifier, X: pd.DataFrame, redis_client: Redis | None = None) -> list[dict[str, Any]]:
    client = redis_client or Redis(host="localhost", port=6379, db=0, decode_responses=True)
    results = []
    for idx in range(min(140, len(X))):
        features = X.iloc[idx: idx + 1]
        prob = float(model.predict_proba(features)[0, 1])
        key = f"baseline:{idx}"
        raw = client.get(key)
        baseline = json.loads(raw) if raw else {"count": 0, "mean": 0.0, "std": 0.0}
        count = baseline["count"] + 1
        mean = baseline["mean"] + (prob - baseline["mean"]) / count
        variance = baseline["std"] * baseline["std"] + (prob - mean) * (prob - baseline["mean"])
        std = math.sqrt(max(variance / count, 0.0))
        payload = {"count": count, "mean": mean, "std": std, "risk": prob}
        client.set(key, json.dumps(payload))
        results.append({"account": idx, "risk": round(prob, 3), "baseline_mean": round(mean, 3), "baseline_std": round(std, 3)})
    return results


def run_adversarial_test(model: XGBClassifier, X: pd.DataFrame, y: np.ndarray, threshold: float = 0.7) -> dict[str, Any]:
    from art.attacks.evasion import FastGradientMethod
    from art.estimators.classification import XGBoostClassifier as ARTXGBoostClassifier

    art_model = ARTXGBoostClassifier(model=model, nb_classes=2, clip_values=(0.0, 1.0))
    attack = FastGradientMethod(estimator=art_model, eps=0.07)
    flagged_indices = np.where((model.predict_proba(X)[:, 1] >= threshold) & (y == 1))[0][:20]
    if len(flagged_indices) == 0:
        return {"evaded": 0, "total": 0, "message": "No flagged positives in the selected sample"}
    samples = X.iloc[flagged_indices].to_numpy(dtype=float)
    x_adv = attack.generate(x=samples)
    adv_probs = model.predict_proba(x_adv)[:, 1]
    evaded = int(np.sum(adv_probs < threshold))
    return {"evaded": evaded, "total": len(flagged_indices), "threshold": threshold, "sample_probabilities": adv_probs.tolist()}


def build_drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict[str, Any]:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df[FEATURES], current_data=current_df[FEATURES])
    data = report.as_dict()
    drifted = [
        metric["metric"]
        for metric in data.get("metrics", [])
        if metric.get("metric") in FEATURES
    ]
    return {"drifted_columns": len(drifted), "summary": data.get("metrics", [])[:3]}


def save_pipeline(payload: dict[str, Any], path: Path | None = None) -> None:
    path = path or ARTIFACT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def load_or_train_pipeline() -> dict[str, Any]:
    if ARTIFACT_PATH.exists():
        with ARTIFACT_PATH.open("rb") as handle:
            return pickle.load(handle)

    df = load_dataset()
    X, y = prepare_features(df)
    model, xgb_metrics = train_xgb_model(X, y)
    probs, threshold = score_accounts(model, X)
    g, edge_df = build_graph(df, X, probs)
    gnn_model, gnn_metrics = train_gnn(g, X, probs)
    payload = {
        "df": df,
        "X": X,
        "y": y,
        "model": model,
        "xgb_metrics": xgb_metrics,
        "probs": probs,
        "threshold": threshold,
        "graph": g,
        "edge_df": edge_df,
        "gnn_model": gnn_model,
        "gnn_metrics": gnn_metrics,
        "features": FEATURES,
    }
    save_pipeline(payload)
    return payload
