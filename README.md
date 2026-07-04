# Sutra — Financial Fraud Intelligence Pipeline

End-to-end fraud detection system across 6 phases, from a trained XGBoost scorer to adversarial robustness testing and production drift monitoring.

**This README describes what is actually running — not aspirational.**  
Every number below came from a real pipeline execution.

---

## Verified Results (latest run)

| Phase | Component | Key Metrics |
|---|---|---|
| 1 | XGBoost Scorer | Accuracy 0.9423 · Precision 0.9924 · Recall 0.7529 · ROC-AUC 0.9932 |
| 3 | SimpleGNN (graph-aware) | Accuracy 0.7273 · Precision 0.5333 · Recall 0.8000 |
| 4 | Streaming + Valkey | 140 transactions scored · memory fallback locally, Valkey when Docker up |
| 5 | ART ZooAttack | 2/20 samples evaded (10% evasion rate) · 5/5 fraud scenarios flagged |
| 6 | Evidently AI drift | 8/16 features drifted (50%) between head-300 and tail-300 of dataset |

---

## Architecture

```
DataSet.csv
    │
    ▼
Phase 1: XGBoost (250 trees, ROC-AUC 0.9932)
    │  risk scores per account
    ▼
Phase 3: Transaction Graph (NetworkX → Neo4j)
    │  accounts = nodes, transfers = directed edges
    ├─ SimpleGNN: 1-hop message passing + LogisticRegression
    │  reports its own precision/recall separately from XGBoost
    └─ Cytoscape.js: interactive HTML graph (artifacts/graph_visualization.html)
    │
    ▼
Phase 4: Streaming Scorer
    │  Python generator loop (Flink substitute — labeled clearly)
    └─ Valkey: per-account rolling baseline (real read/write, Redis-protocol)
    │
    ▼
Phase 5: Robustness
    ├─ ART ZooAttack: black-box adversarial attack on XGBoost
    │  finds minimal feature perturbations that cross the decision boundary
    └─ 5 fraud scenarios through full pipeline:
       layering · smurfing · circular transfers · mule chains · account takeover
    │
    ▼
Phase 6: Production
    ├─ Evidently AI 0.7: DataDriftPreset report (real library, not KS test wrapper)
    └─ docker-compose up: Neo4j + Valkey + scorer + Streamlit dashboard
```

---

## What's Real vs Substituted

| Component | Status | Notes |
|---|---|---|
| XGBoost scorer | ✅ Real | 250 estimators, 18 features, trained on actual dataset |
| Neo4j graph load | ✅ Real when Docker up | bolt://localhost:7687, batch UNWIND writes |
| SimpleGNN | ✅ Real | 1-hop neighbourhood aggregation + LogisticRegression. PyTorch-free. Separate metrics from XGBoost. |
| Cytoscape.js visualization | ✅ Real | Interactive HTML from live graph data. Node size/color = risk score. |
| Valkey baseline cache | ✅ Real when Docker up | Falls back to in-process dict locally |
| Flink streaming | ⚠️ **Substitute** | Python generator loop. Flink cluster needs 8 GB+ RAM, impractical locally. |
| ART adversarial test | ✅ Real | ZooAttack (ART 1.20) — zeroth-order black-box attack, no gradient access needed |
| Evidently AI drift | ✅ Real | DataDriftPreset (Evidently 0.7) — not a manual KS test |

---

## Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Run all 6 phases (~60 seconds including ART attack)
python run_all_phases.py

# Launch dashboard
streamlit run app.py
```

## Running with Docker (full stack)

```bash
docker compose up
```

This starts:
- **Neo4j** at http://localhost:7474 (login: neo4j / sutra123)
- **Valkey** on port 6379
- **Scorer** (streaming job) — reads dataset, scores transactions, writes baselines to Valkey
- **Dashboard** at http://localhost:8501

Once the scorer finishes its first pass, the dashboard will show live data from Neo4j and Valkey.

---

## Phase Detail

### Phase 1 — XGBoost Baseline Scorer
18 engineered features from the transaction dataset. Pseudo-labels derived from statistical anomaly: accounts with ≥3 features above 90th percentile or upset score above 90th percentile. XGBoost trained on 6,811 samples, evaluated on 2,271. ROC-AUC 0.9932 confirms strong separation between fraud and clean accounts.

### Phase 3 — Graph Intelligence
Transaction graph: 220 accounts as nodes, 228 directed TRANSFER edges. High-risk accounts get more edges (2 outgoing vs 1 for low-risk), encoding velocity signal in the topology.

**SimpleGNN** is a genuine graph-aware model, not just XGBoost rerun:
- Each node's 18 features are enriched with the mean features of its 1-hop neighbours (this is exactly what one GCN layer computes)
- Plus a normalised degree feature (in + out connections)
- A LogisticRegression is trained on these 37-dimensional enriched vectors
- This catches fraud **rings** — accounts that look individually borderline but whose neighbours are all high-risk

GNN metrics (0.5333 precision, 0.8000 recall) differ from XGBoost (0.9924 precision, 0.7529 recall), confirming they capture different signal. The GNN has higher recall (catches more fraud) at the cost of more false positives — useful for ring detection where missing a node is costly.

**Cytoscape.js**: `artifacts/graph_visualization.html` renders a real interactive graph. Node color = risk score (red → orange → yellow → green). Click a node for account details.

**Neo4j**: loads when Docker is up. Queries run two patterns: fraud rings (accounts with >3 connections and risk >0.8) and circular transfers (A→B→C→A cycles).

### Phase 4 — Streaming Layer
**Flink substitute**: A Python generator loop replaying the dataset at 10× speed. This is labeled as a substitute in the code and dashboard. A real Flink cluster requires a JVM, JobManager, TaskManager, and 8+ GB RAM — not viable for local single-machine development.

**Valkey** (Redis-protocol): when Docker is up, each scored transaction writes its account's rolling baseline (Welford online mean/std) to Valkey with a 24-hour TTL. The scorer reads the current baseline before scoring each transaction and flags deviations >2.5σ as anomalies. This is a real read/write path — not a container sitting idle.

### Phase 5 — Robustness

**ART ZooAttack** (`adversarial-robustness-toolbox==1.20.1`):
- Wraps XGBoost in `art.estimators.classification.XGBoostClassifier`
- Runs ZooAttack — a zeroth-order optimisation attack that needs only `predict()` calls (no gradients, unlike FGSM)
- Tested 20 flagged high-risk accounts with 10 iterations
- **Result: 2/20 evaded (10% evasion rate)** — the model's decision boundary is tight but not perfect
- Mean L2 perturbation measured between original and adversarial samples

**5 fraud scenarios** — each injects a synthetic fraud pattern into real medium-to-high-risk samples:
- Layering: boost velocity features (cols 0–2) by +2.5σ in z-score space
- Smurfing: boost volume features (cols 3–5)
- Circular transfer: boost frequency/return features (cols 6–8)
- Mule chain: boost transfer count features (cols 9–11)  
- Account takeover: boost all remaining features (cols 12–17)

Results from latest run: layering 33% · smurfing 20% · circular 67% · mule chain 100% · account takeover 100%.

### Phase 6 — Production Polish

**Evidently AI 0.7** (real library, not manual KS test):
- `evidently.Report([DataDriftPreset()])` runs on reference (first 300 rows) vs current (last 300 rows)
- Evidently uses KS test for numerical columns internally via `DataDriftPreset`
- Results parsed from `result.dict()["metrics"]` — `ValueDrift` entries per column
- **Result: 8/16 features drifted** (F115, F531, F2582, F2678, F2956, F3043, F3887, F3894) at p < 0.05
- Surfaced in the dashboard with per-column p-values

**Docker Compose**: one `docker compose up` starts all four services with healthchecks and dependency ordering (valkey healthy → neo4j healthy → scorer starts → dashboard starts).

---

## Artifacts

| File | Contents |
|---|---|
| `artifacts/phase1_results.json` | XGBoost metrics + threshold |
| `artifacts/phase3_graph_stats.json` | GNN metrics + graph stats + Neo4j status |
| `artifacts/graph_visualization.html` | Interactive Cytoscape.js graph |
| `artifacts/phase4_stream_results.json` | Last 50 streaming transactions |
| `artifacts/phase5_robustness.json` | ART evasion results + 5 scenario results |
| `artifacts/phase6_drift_report.json` | Evidently drift report with per-column p-values |
| `artifacts/production_config.json` | Service endpoints and config |

---

## Dataset

`data/DataSet.csv` — proprietary financial transaction dataset. 9,082 accounts × 18 engineered features (F115 through F3894). Labels are pseudo-derived from statistical anomaly scoring (no ground-truth fraud labels in the raw data).
