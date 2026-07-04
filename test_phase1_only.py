#!/usr/bin/env python
"""Test Phase 1: XGBoost model without GNN/PyTorch."""
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load data
DATA_PATH = Path("data/DataSet.csv")
ARTIFACT_PATH = Path("artifacts/sutra_pipeline_xgb_only.pkl")

FEATURES = [
    "F115", "F321", "F527", "F531", "F670", "F1692", "F2082", "F2122",
    "F2582", "F2678", "F2737", "F2956", "F3043", "F3836", "F3887", "F3889",
    "F3891", "F3894",
]

print("=" * 60)
print("PHASE 1: XGBoost Fraud Detection Model")
print("=" * 60)

# Load and prepare
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"\n✓ Loaded {len(df)} transactions")

X = df[FEATURES].copy().apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median(numeric_only=True))
X = (X - X.mean()) / (X.std().replace(0, 1))

high_count = (X > X.quantile(0.90)).sum(axis=1)
z_score = (X - X.mean()) / (X.std().replace(0, 1))
upset = z_score.abs().mean(axis=1)
y = ((high_count >= 3) | (upset > upset.quantile(0.90))).astype(int)

print(f"✓ Prepared {len(X)} feature vectors")
print(f"✓ Pseudo-labeled: {y.sum()} suspicious, {len(y) - y.sum()} clean")

# Train
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = XGBClassifier(
    n_estimators=250, max_depth=4, learning_rate=0.12, subsample=0.9,
    colsample_bytree=0.9, reg_lambda=1.0, objective="binary:logistic",
    eval_metric="logloss", random_state=42, n_jobs=2,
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

print("\n[XGBoost Metrics]")
print(f"  Accuracy:  {metrics['accuracy']:.4f}")
print(f"  Precision: {metrics['precision']:.4f}")
print(f"  Recall:    {metrics['recall']:.4f}")
print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

threshold = max(0.72, float(np.quantile(probs, 0.93)))
print(f"\n[Risk Threshold] {threshold:.4f}")

all_probs = model.predict_proba(X)[:, 1]
flagged_count = int((all_probs >= threshold).sum())
print(f"[Flagged Accounts] {flagged_count}/{len(X)} ({100*flagged_count/len(X):.1f}%)")

# Save
Path("artifacts").mkdir(exist_ok=True)
import pickle
with open(ARTIFACT_PATH, "wb") as f:
    pickle.dump({"model": model, "metrics": metrics, "X": X, "y": y, "df": df}, f)

summary = {"phase": "1_xgboost", "metrics": metrics, "threshold": threshold, "flagged": flagged_count}
Path("artifacts/phase1_results.json").write_text(json.dumps(summary, indent=2))
print(f"\n✓ Saved to {ARTIFACT_PATH} and artifacts/phase1_results.json")
