"""Phase 6: Production Polish - REAL Evidently AI drift report + production config.

Evidently 0.7.x changed its API significantly from 0.4.x.
The new API uses:
  - evidently.Report
  - evidently.Dataset + evidently.DataDefinition
  - evidently.presets.DataDriftPreset

We build a proper drift report, parse the metric result dict to extract
per-column drift status, and surface a dashboard-ready summary.
"""
import json
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str],
) -> dict[str, Any]:
    """Run a real Evidently DataDriftPreset report.

    Evidently 0.7 uses a Dataset wrapper around pandas DataFrames.
    DataDefinition tells it which columns are numerical.

    Returns a dict with per-column drift p-values and a summary that
    can be surfaced directly in the Streamlit dashboard.
    """
    # Only keep features that exist in both frames
    valid_features = [
        f for f in features
        if f in reference_df.columns and f in current_df.columns
    ]

    # Convert to numeric and drop empty columns
    ref_clean = reference_df[valid_features].apply(pd.to_numeric, errors="coerce")
    cur_clean = current_df[valid_features].apply(pd.to_numeric, errors="coerce")

    # Drop columns that are entirely NaN
    ref_clean = ref_clean.dropna(axis=1, how="all")
    cur_clean = cur_clean.dropna(axis=1, how="all")
    usable = [c for c in ref_clean.columns if c in cur_clean.columns]

    ref_clean = ref_clean[usable].fillna(ref_clean[usable].median())
    cur_clean = cur_clean[usable].fillna(cur_clean[usable].median())

    # Wrap in Evidently Datasets
    data_def = DataDefinition(numerical_columns=usable)
    ref_ds = Dataset.from_pandas(ref_clean, data_definition=data_def)
    cur_ds = Dataset.from_pandas(cur_clean, data_definition=data_def)

    # Run the real drift report
    report = Report([DataDriftPreset()])
    result = report.run(reference_data=ref_ds, current_data=cur_ds)
    raw = result.dict()

    # -----------------------------------------------------------------------
    # Parse the Evidently 0.7 metrics structure:
    # metrics[0] = DriftedColumnsCount  → {"count": N, "share": 0.xx}
    # metrics[1..N] = ValueDrift per column → float p-value (lower = more drifted)
    # -----------------------------------------------------------------------
    drifted_features: list[str] = []
    drift_scores: dict[str, dict] = {}
    drifted_count = 0
    total_checked = 0

    for m in raw.get("metrics", []):
        name = m.get("metric_name", "")
        value = m.get("value")

        if "DriftedColumnsCount" in name:
            # Top-level summary
            if isinstance(value, dict):
                drifted_count = int(value.get("count", 0))
            continue

        if "ValueDrift" in name and "(column=" in name:
            # Extract column name from metric_name like "ValueDrift(column=F115,...)"
            try:
                col = name.split("column=")[1].split(",")[0].rstrip(")")
            except IndexError:
                continue

            total_checked += 1
            # Evidently stores the p-value directly as the metric value
            p_val = float(value) if value is not None else 1.0
            is_drifted = p_val < 0.05
            drift_scores[col] = {
                "p_value": round(p_val, 6),
                "is_drifted": is_drifted,
            }
            if is_drifted:
                drifted_features.append(col)

    # Fallback: use DriftedColumnsCount if we couldn't parse individual columns
    if total_checked == 0:
        total_checked = len(usable)

    drift_pct = round(100 * len(drifted_features) / total_checked, 1) if total_checked else 0.0

    return {
        "engine": "Evidently AI 0.7",
        "reference_size": len(reference_df),
        "current_size": len(current_df),
        "total_features_checked": total_checked,
        "drifted_features": drifted_features,
        "drifted_count": len(drifted_features),
        "drift_percentage": drift_pct,
        "detailed_scores": drift_scores,
        # Raw evidently summary for the dashboard
        "evidently_summary": raw.get("metrics", [])[:5],
    }


def build_production_dashboard_config() -> dict:
    return {
        "title": "Sutra Fraud Intelligence - Production",
        "phases": {
            "phase_1": {
                "name": "XGBoost Baseline Scorer",
                "enabled": True,
                "metrics_file": "artifacts/phase1_results.json",
            },
            "phase_3": {
                "name": "Graph Intelligence",
                "enabled": True,
                "neo4j_uri": "bolt://neo4j:7687",
                "visualization": "cytoscape",
            },
            "phase_4": {
                "name": "Streaming Layer",
                "enabled": True,
                "valkey_host": "valkey",
                "valkey_port": 6379,
            },
            "phase_5": {
                "name": "Robustness Testing",
                "enabled": True,
                "metrics_file": "artifacts/phase5_robustness.json",
            },
            "phase_6": {
                "name": "Drift Monitoring (Evidently AI)",
                "enabled": True,
                "metrics_file": "artifacts/phase6_drift_report.json",
            },
        },
        "update_interval_seconds": 30,
    }


def save_phase6_drift_report(
    report: dict,
    path: Path = Path("artifacts/phase6_drift_report.json"),
) -> None:
    Path("artifacts").mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str))


def save_production_config(
    config: dict,
    path: Path = Path("artifacts/production_config.json"),
) -> None:
    Path("artifacts").mkdir(exist_ok=True)
    path.write_text(json.dumps(config, indent=2, default=str))
