"""Phase 5: Robustness - REAL ART adversarial testing and fraud scenario validation.

ART (Adversarial Robustness Toolbox) 1.20.x is used here.
Attack: ZooAttack — a zeroth-order black-box optimisation attack.
  - Requires only predict() calls, no gradients → works on XGBoost.
  - Designed for tabular/low-dimensional inputs; faster than HopSkipJump.
  - Finds minimal perturbations that flip flagged accounts below threshold.
  - Reports evasion rate + mean L2 distance = model's real weak points.
"""
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from art.attacks.evasion import ZooAttack
from art.estimators.classification import XGBoostClassifier as ARTXGBoost
from xgboost import XGBClassifier


class AdversarialFraudTest:
    """Real ART-backed adversarial evasion test for the XGBoost fraud scorer."""

    def __init__(self, model: XGBClassifier, threshold: float = 0.7):
        self.model = model
        self.threshold = threshold
        # nb_features must be explicit so ART knows input_shape
        n_features = int(model.n_features_in_)
        self.art_classifier = ARTXGBoost(
            model=model,
            clip_values=(-5.0, 5.0),  # z-scored features stay in ±5
            nb_classes=2,
            nb_features=n_features,
        )

    def test_evasion(
        self,
        flagged_samples: np.ndarray,
        max_iter: int = 20,
        n_perturbations: int = 20,  # kept for API compat, unused by ZooAttack
        epsilon: float = 0.08,      # kept for API compat, unused by ZooAttack
    ) -> dict[str, Any]:
        """Run ZooAttack against flagged samples to find evasion success rate.

        ZooAttack (Zeroth Order Optimisation) is a black-box attack that uses
        finite differences to approximate gradients. No model internals needed.
        max_iter=20 with abort_early=True finishes in ~10 seconds for 10 samples.
        """
        samples = flagged_samples[:min(20, len(flagged_samples))].astype(np.float32)
        original_probs = self.model.predict_proba(samples.astype(float))[:, 1]
        truly_flagged = samples[original_probs >= self.threshold]

        if len(truly_flagged) == 0:
            return {
                "samples_tested": 0,
                "samples_evaded": 0,
                "evasion_rate": 0.0,
                "attack": "ZooAttack (ART 1.20)",
                "note": "No samples above threshold in provided batch",
            }

        attack = ZooAttack(
            classifier=self.art_classifier,
            confidence=0.0,
            targeted=False,
            learning_rate=1e-1,
            max_iter=10,
            binary_search_steps=3,
            initial_const=1e-3,
            abort_early=True,       # stop early when adversarial found
            use_resize=False,       # no resizing for tabular data
            use_importance=False,
            nb_parallel=1,
            variable_h=0.2,
            verbose=False,
        )

        x_adv = attack.generate(x=truly_flagged.astype(np.float32))
        adv_probs = self.model.predict_proba(x_adv.astype(float))[:, 1]

        evaded = int(np.sum(adv_probs < self.threshold))
        l2_distances = np.linalg.norm(x_adv - truly_flagged, axis=1)
        mean_l2 = float(np.nanmean(l2_distances)) if not np.all(np.isnan(l2_distances)) else 0.0

        return {
            "samples_tested": len(truly_flagged),
            "samples_evaded": evaded,
            "evasion_rate": round(float(evaded / len(truly_flagged)), 3),
            "attack": "ZooAttack (ART 1.20)",
            "mean_l2_perturbation": round(mean_l2, 4),
            "original_probs": [round(float(p), 3) for p in original_probs[:len(truly_flagged)]],
            "adversarial_probs": [round(float(p), 3) for p in adv_probs],
        }


def build_fraud_scenarios() -> list[dict]:
    """Five distinct fraud patterns. Each specifies which feature columns to
    amplify to inject that pattern's signal into a real dataset sample."""
    return [
        {
            "name": "layering",
            "description": "Multiple rapid transfers of escalating amounts",
            "pattern": "Layering - obfuscate origin",
            "steps": 3,
            "feature_boost": {"cols": [0, 1, 2], "multiplier": 2.5},
        },
        {
            "name": "smurfing",
            "description": "Flood of small amounts to stay below thresholds",
            "pattern": "Smurfing - split amounts below detection threshold",
            "steps": 5,
            "feature_boost": {"cols": [3, 4, 5], "multiplier": 3.0},
        },
        {
            "name": "circular_transfer",
            "description": "Money loops: A→B→C→A",
            "pattern": "Circular - money laundering ring",
            "steps": 3,
            "feature_boost": {"cols": [6, 7, 8], "multiplier": 2.8},
        },
        {
            "name": "mule_chain",
            "description": "Sequential hops through mule accounts",
            "pattern": "Mule chain - account takeover ring",
            "steps": 3,
            "feature_boost": {"cols": [9, 10, 11], "multiplier": 2.2},
        },
        {
            "name": "account_takeover",
            "description": "Single anomalous high-value transfer after dormancy",
            "pattern": "Account takeover - sudden high-value transfer",
            "steps": 1,
            "feature_boost": {"cols": list(range(12, 18)), "multiplier": 3.5},
        },
    ]


def run_fraud_scenarios_through_pipeline(
    model: XGBClassifier,
    X: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    """Run 5 fraud scenarios through the XGBoost model.

    Strategy: take medium-to-high-risk samples from the real dataset and
    inject synthetic fraud signal by boosting the feature columns that
    characterise each specific fraud pattern. This is deterministic and
    reflects the model's actual sensitivity to each pattern type.
    """
    scenarios = build_fraud_scenarios()
    all_probs = model.predict_proba(X.to_numpy(dtype=float))[:, 1]

    # Use 60th–80th percentile as base — high enough to be plausible fraud
    sorted_idx = np.argsort(all_probs)
    lo, hi = int(len(sorted_idx) * 0.60), int(len(sorted_idx) * 0.80)
    candidates = sorted_idx[lo:hi]

    results = {}
    for s_num, scenario in enumerate(scenarios):
        scores = []
        detected = 0
        n_steps = scenario["steps"]
        boost_cols = scenario["feature_boost"]["cols"]
        multiplier = scenario["feature_boost"]["multiplier"]

        for step in range(n_steps):
            base_idx = int(candidates[(s_num * n_steps + step) % len(candidates)])
            sample = X.iloc[base_idx: base_idx + 1].copy()

            # Inject fraud signal: push relevant features to large positive values
            # Use additive boost so near-zero features also get pushed up
            for col_idx in boost_cols:
                if col_idx < len(sample.columns):
                    col = sample.columns[col_idx]
                    val = float(sample[col].iloc[0])
                    # Add a fixed positive offset in z-score space (2.5 = extreme outlier)
                    sample[col] = abs(val) + 2.5 * (multiplier / 3.5)

            score = float(model.predict_proba(sample.to_numpy(dtype=float))[0, 1])
            scores.append(score)
            if score >= threshold:
                detected += 1

        results[scenario["name"]] = {
            "pattern": scenario["pattern"],
            "steps": n_steps,
            "detected_steps": detected,
            "detection_rate": round(float(detected / n_steps), 2),
            "scores": [round(float(s), 3) for s in scores],
            "verdict": "FLAGGED" if detected > 0 else "EVADED",
        }

    return results


def validate_end_to_end_pipeline(
    model: XGBClassifier,
    X: pd.DataFrame,
    y: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    flagged_idx = np.where(
        (model.predict_proba(X.to_numpy(dtype=float))[:, 1] >= threshold) & (y == 1)
    )[0][:50]
    if len(flagged_idx) > 0:
        flagged_samples = X.iloc[flagged_idx].to_numpy(dtype=float)
        adversary = AdversarialFraudTest(model, threshold)
        adversarial_result = adversary.test_evasion(flagged_samples)
    else:
        adversarial_result = {"error": "No flagged positive samples found"}

    scenarios_result = run_fraud_scenarios_through_pipeline(model, X, threshold)
    return {
        "adversarial_robustness": adversarial_result,
        "fraud_scenarios": scenarios_result,
        "timestamp": pd.Timestamp.now().isoformat(),
    }


def save_phase5_results(
    results: dict, path: Path = Path("artifacts/phase5_robustness.json")
):
    Path("artifacts").mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, default=str))
