import json
from pathlib import Path

from sutra_engine import build_drift_report, load_dataset, load_or_train_pipeline, prepare_features


if __name__ == "__main__":
    pipeline = load_or_train_pipeline()
    reference_df = pipeline["df"].head(300)
    current_df = pipeline["df"].tail(300)
    summary = build_drift_report(reference_df, current_df)
    print(json.dumps(summary, indent=2))
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
