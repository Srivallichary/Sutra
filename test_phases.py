#!/usr/bin/env python
"""Test all phases and generate baseline metrics."""
import json
from pathlib import Path
from sutra_engine import load_or_train_pipeline

# Phase 1-2: Load baseline
print("=" * 60)
print("PHASE 1-2: XGBoost + GNN Baseline")
print("=" * 60)

pipeline = load_or_train_pipeline()

print("\n[PHASE 1] XGBoost Metrics:")
xgb_m = pipeline["xgb_metrics"]
print(f"  Accuracy:  {xgb_m['accuracy']:.4f}")
print(f"  Precision: {xgb_m['precision']:.4f}")
print(f"  Recall:    {xgb_m['recall']:.4f}")
print(f"  ROC-AUC:   {xgb_m['roc_auc']:.4f}")

print("\n[PHASE 2] Graph Structure:")
g = pipeline["graph"]
print(f"  Nodes: {g.number_of_nodes()}")
print(f"  Edges: {g.number_of_edges()}")

print("\n[PHASE 2] GNN Metrics:")
gnn_m = pipeline["gnn_metrics"]
print(f"  Accuracy:  {gnn_m['accuracy']:.4f}")
print(f"  Precision: {gnn_m['precision']:.4f}")
print(f"  Recall:    {gnn_m['recall']:.4f}")

# Save summary
summary = {
    "phase_1_xgb_metrics": xgb_m,
    "phase_2_graph_stats": {
        "nodes": g.number_of_nodes(),
        "edges": g.number_of_edges()
    },
    "phase_2_gnn_metrics": gnn_m
}

Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/baseline_metrics.json").write_text(json.dumps(summary, indent=2))
print("\n✓ Baseline metrics saved to artifacts/baseline_metrics.json")
