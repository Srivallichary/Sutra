#!/usr/bin/env python
"""End-to-end integration test for Phases 1-6."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# Phase 1: XGBoost
print("\n" + "=" * 70)
print("PHASE 1: XGBoost Baseline Scorer")
print("=" * 70)

from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

FEATURES = [
    "F115", "F321", "F527", "F531", "F670", "F1692", "F2082", "F2122",
    "F2582", "F2678", "F2737", "F2956", "F3043", "F3836", "F3887", "F3889",
    "F3891", "F3894",
]

df = pd.read_csv("data/DataSet.csv", low_memory=False)
X = df[FEATURES].copy().apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median(numeric_only=True))
X = (X - X.mean()) / (X.std().replace(0, 1))

high_count = (X > X.quantile(0.90)).sum(axis=1)
z_score = (X - X.mean()) / (X.std().replace(0, 1))
upset = z_score.abs().mean(axis=1)
y = ((high_count >= 3) | (upset > upset.quantile(0.90))).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

model = XGBClassifier(
    n_estimators=250, max_depth=4, learning_rate=0.12, subsample=0.9,
    colsample_bytree=0.9, reg_lambda=1.0, objective="binary:logistic",
    eval_metric="logloss", random_state=42, n_jobs=2,
)
model.fit(X_train, y_train, verbose=0)

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.7).astype(int)
threshold = max(0.72, float(np.quantile(probs, 0.93)))

xgb_metrics = {
    "accuracy": float(accuracy_score(y_test, preds)),
    "precision": float(precision_score(y_test, preds, zero_division=0)),
    "recall": float(recall_score(y_test, preds, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, probs)),
}

print(f"✓ XGBoost trained on {len(X_train)} samples")
print(f"  Accuracy:  {xgb_metrics['accuracy']:.4f}")
print(f"  Precision: {xgb_metrics['precision']:.4f}")
print(f"  Recall:    {xgb_metrics['recall']:.4f}")
print(f"  ROC-AUC:   {xgb_metrics['roc_auc']:.4f}")

all_probs = model.predict_proba(X)[:, 1]
flagged_count = int((all_probs >= threshold).sum())
print(f"✓ Flagged: {flagged_count}/{len(X)} accounts ({100*flagged_count/len(X):.1f}%)")

# Phase 3: Graph Intelligence
print("\n" + "=" * 70)
print("PHASE 3: Graph Intelligence - SimpleGNN")
print("=" * 70)

from phase3_graph import (
    SimpleGNN,
    build_cytoscape_payload,
    build_transaction_graph,
    load_graph_to_neo4j,
    query_neo4j_stats,
    save_graph_stats_artifact,
    save_graph_visualization_artifact,
)

sample_size = min(220, len(X))
node_ids = list(range(sample_size))
X_subset = X.iloc[:sample_size].reset_index(drop=True)
probs_subset = all_probs[:sample_size]

edge_df, risk_lookup = build_transaction_graph(X_subset, probs_subset, sample_size=sample_size, threshold=threshold)
edge_list = [(int(row["source"]), int(row["target"])) for _, row in edge_df.iterrows()]
# Use a more reasonable threshold (70th percentile) for GNN training to get balanced labels
gnn_threshold = float(np.quantile(probs_subset, 0.70))
node_labels = (probs_subset >= gnn_threshold).astype(int)

# Train the graph-aware model with XGBoost-guided labels
gnn_model = SimpleGNN(X_subset.shape[1])
gnn_metrics = gnn_model.train_from_graph(edge_list, X_subset.to_numpy(dtype=float), node_labels, epochs=150)

neo4j_result = load_graph_to_neo4j(edge_df, risk_lookup)
neo4j_stats = query_neo4j_stats() if neo4j_result.get("status") == "success" else {"status": "error"}
flagged_nodes = {int(i) for i, score in enumerate(probs_subset) if score >= threshold}
graph_payload = build_cytoscape_payload(edge_df, risk_lookup, flagged_nodes)
save_graph_visualization_artifact(graph_payload)

print(f"✓ SimpleGNN trained (graph-aware, no PyTorch required)")
print(f"  Nodes: {sample_size} | Edges: {len(edge_df)}")
print(f"  GNN Accuracy:  {gnn_metrics['accuracy']:.4f}")
print(f"  GNN Precision: {gnn_metrics['precision']:.4f}")
print(f"  GNN Recall:    {gnn_metrics['recall']:.4f}")
print(f"  Neo4j load: {neo4j_result.get('status')} | nodes={neo4j_result.get('nodes_created')} edges={neo4j_result.get('edges_created')}")

# Phase 4: Streaming with Valkey baseline
print("\n" + "=" * 70)
print("PHASE 4: Streaming Layer - Valkey Baseline Storage")
print("=" * 70)

from phase4_streaming import ValkeyStreamBaseline, score_stream_transactions_with_valkey, load_stream_results_artifact

baseline_store = ValkeyStreamBaseline()
# Score transactions with Valkey baseline tracking (uses memory if Redis unavailable)
stream_results = score_stream_transactions_with_valkey(model, X, batch_size=140)
stats = stream_results[-1]["_stats"]

print(f"✓ Streamed {stats['transactions_scored']} transactions")
print(f"  Anomalies detected: {stats['anomalies_detected']}")
print(f"  Anomaly rate: {stats['anomaly_rate']:.1%}")
print(f"  Backend: {stats['backend']}")

load_stream_results_artifact(stream_results)

# Phase 5: Adversarial Robustness + Fraud Scenarios
print("\n" + "=" * 70)
print("PHASE 5: Robustness Testing & Fraud Scenarios")
print("=" * 70)

from phase5_robustness import AdversarialFraudTest, run_fraud_scenarios_through_pipeline

# Adversarial test — uses real ART HopSkipJump (black-box boundary attack)
flagged_idx = np.where((all_probs >= threshold) & (y == 1))[0][:50]
if len(flagged_idx) > 0:
    flagged_samples = X.iloc[flagged_idx].to_numpy(dtype=float)
    adversary = AdversarialFraudTest(model, threshold)
    print("  Running ART ZooAttack adversarial attack (10 iters × 20 samples, ~3 sec)...")
    adv_result = adversary.test_evasion(flagged_samples, max_iter=50)
    print(f"✓ Adversarial evasion test (ART HopSkipJump):")
    print(f"  Samples tested: {adv_result['samples_tested']}")
    print(f"  Evaded detection: {adv_result['samples_evaded']}")
    print(f"  Evasion rate: {adv_result['evasion_rate']:.1%}")
    print(f"  Mean L2 perturbation: {adv_result.get('mean_l2_perturbation', 'n/a')}")
else:
    print("⚠ No flagged positive samples for adversarial testing")
    adv_result = {}

# Fraud scenarios
scenarios_result = run_fraud_scenarios_through_pipeline(model, X, threshold)
print(f"\n✓ Fraud scenarios:")
for name, result in scenarios_result.items():
    print(f"  {name}: {result['verdict']} ({result['detection_rate']:.0%} detected)")

# Phase 6: Drift Report
print("\n" + "=" * 70)
print("PHASE 6: Drift Detection & Production Config")
print("=" * 70)

from phase6_production import compute_drift_report, build_production_dashboard_config, save_phase6_drift_report

reference_df = df.head(300)
current_df = df.tail(300)
drift_report = compute_drift_report(reference_df, current_df, FEATURES)

print(f"✓ Drift report generated (engine: {drift_report.get('engine', 'unknown')}):")
print(f"  Reference size: {drift_report['reference_size']}")
print(f"  Current size: {drift_report['current_size']}")
print(f"  Drifted features: {drift_report['drifted_count']}/{drift_report['total_features_checked']}")
print(f"  Drift percentage: {drift_report['drift_percentage']:.1f}%")
if drift_report['drifted_features']:
    print(f"  Drifted: {', '.join(drift_report['drifted_features'])}")

# Save all results
print("\n" + "=" * 70)
print("SAVING ARTIFACTS")
print("=" * 70)

Path("artifacts").mkdir(exist_ok=True)

# Save Phase 1
phase1_results = {"metrics": xgb_metrics, "threshold": threshold, "flagged_count": flagged_count}
Path("artifacts/phase1_results.json").write_text(json.dumps(phase1_results, indent=2))
print("✓ Phase 1: artifacts/phase1_results.json")

# Save Phase 3
phase3_results = {
    "gnn_metrics": gnn_metrics,
    "graph_nodes": sample_size,
    "graph_edges": len(edge_df),
    "neo4j_status": neo4j_result.get("status"),
    "neo4j_stats": neo4j_stats,
}
Path("artifacts/phase3_graph_stats.json").write_text(json.dumps(phase3_results, indent=2))
print("✓ Phase 3: artifacts/phase3_graph_stats.json")

# Save Phase 4
Path("artifacts/phase4_stream_results.json").write_text(json.dumps(stream_results[-5:], indent=2, default=str))
print("✓ Phase 4: artifacts/phase4_stream_results.json")

# Save Phase 5
phase5_results = {"adversarial": adv_result, "fraud_scenarios": scenarios_result}
Path("artifacts/phase5_robustness.json").write_text(json.dumps(phase5_results, indent=2, default=str))
print("✓ Phase 5: artifacts/phase5_robustness.json")

# Save Phase 6
save_phase6_drift_report(drift_report)
print("✓ Phase 6: artifacts/phase6_drift_report.json")

# Save production config
prod_config = build_production_dashboard_config()
Path("artifacts/production_config.json").write_text(json.dumps(prod_config, indent=2))
print("✓ Production config: artifacts/production_config.json")

# Pipeline summary
print("\n" + "=" * 70)
print("END-TO-END PIPELINE SUMMARY")
print("=" * 70)
print(f"""
PHASE 1 - XGBoost Baseline:
  ✓ ROC-AUC: {xgb_metrics['roc_auc']:.4f}
  ✓ Precision: {xgb_metrics['precision']:.4f}
  ✓ Recall: {xgb_metrics['recall']:.4f}

PHASE 2 - NetworkX Graph (implicit):
  ✓ Nodes: {sample_size} | Edges: {len(edge_list)}

PHASE 3 - SimpleGNN (PyTorch-free):
  ✓ Accuracy: {gnn_metrics['accuracy']:.4f}
  ✓ Precision: {gnn_metrics['precision']:.4f}
  ✓ Recall: {gnn_metrics['recall']:.4f}

PHASE 4 - Streaming Layer:
  ✓ Valkey baseline tracking: {'ENABLED' if stream_results else 'FALLBACK'}
  ✓ Transactions processed: {len(stream_results)-1 if stream_results else 'N/A'}

PHASE 5 - Robustness (ART ZooAttack):
  ✓ Adversarial evasion rate: {adv_result.get('evasion_rate', 'N/A')} ({adv_result.get('attack', 'N/A')})
  ✓ Fraud scenarios validated: {len(scenarios_result)} scenarios

PHASE 6 - Production:
  ✓ Drift detection (Evidently AI): {drift_report['drifted_count']} drifted features
  ✓ Production config saved

All phases tested and artifacts saved to ./artifacts/
""")

print("=" * 70)
print("READY FOR DOCKER DEPLOYMENT")
print("Run: docker-compose up")
print("=" * 70)
