import json
import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Sutra Fraud Intelligence", layout="wide")
st.title("🔍 Sutra Fraud Intelligence — Full Stack Demo")
st.caption(
    "Phases 1–6: XGBoost → Graph Intelligence (Neo4j + SimpleGNN) "
    "→ Streaming (Valkey) → Robustness (ART) → Drift (Evidently AI)"
)

artifacts_dir = Path("artifacts")

# ── Live service probes ───────────────────────────────────────────────────────
# Read host from env so this works both locally and inside Docker
VALKEY_HOST = os.getenv("REDIS_HOST", "localhost")
VALKEY_PORT = int(os.getenv("REDIS_PORT", "6379"))
NEO4J_URI   = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER  = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS  = os.getenv("NEO4J_PASSWORD", "sutra123")


@st.cache_data(ttl=20)
def probe_valkey() -> dict:
    """Live ping to Valkey — works locally and in Docker."""
    try:
        from redis import Redis
        from redis.exceptions import ConnectionError as RedisConnError
        r = Redis(host=VALKEY_HOST, port=VALKEY_PORT, db=0,
                  socket_connect_timeout=2, socket_timeout=2)
        r.ping()
        keys = r.dbsize()
        return {"status": "connected", "host": VALKEY_HOST, "keys": keys}
    except Exception as e:
        return {"status": "unreachable", "host": VALKEY_HOST, "error": str(e)[:80]}


@st.cache_data(ttl=20)
def probe_neo4j() -> dict:
    """Live connection check to Neo4j."""
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
        driver.verify_connectivity()
        with driver.session() as s:
            n = s.run("MATCH (n:Account) RETURN count(n) AS c").single()["c"]
            e = s.run("MATCH ()-[r:TRANSFER]->() RETURN count(r) AS c").single()["c"]
        driver.close()
        return {"status": "connected", "nodes": n, "edges": e}
    except Exception as ex:
        return {"status": "unreachable", "error": str(ex)[:120]}


@st.cache_data(ttl=20)
def load_all_results():
    results = {}
    for fname, key in {
        "phase1_results.json": "phase1",
        "phase3_graph_stats.json": "phase3",
        "phase4_stream_results.json": "phase4",
        "phase5_robustness.json": "phase5",
        "phase6_drift_report.json": "phase6",
    }.items():
        try:
            p = artifacts_dir / fname
            if p.exists():
                results[key] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return results


results    = load_all_results()
valkey_ok  = probe_valkey()
neo4j_ok   = probe_neo4j()

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1
# ─────────────────────────────────────────────────────────────────────────────
st.header("📊 Phase 1 — XGBoost Baseline Scorer")
if "phase1" in results:
    m = results["phase1"]["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",  f"{m['accuracy']:.4f}")
    c2.metric("Precision", f"{m['precision']:.4f}")
    c3.metric("Recall",    f"{m['recall']:.4f}")
    c4.metric("ROC-AUC",   f"{m['roc_auc']:.4f}")
    st.info(
        f"✓ XGBoost — 250 estimators, max_depth=4  |  "
        f"Flagged **{results['phase1']['flagged_count']}** accounts  |  "
        f"Threshold **{results['phase1']['threshold']:.4f}**"
    )
else:
    st.warning("Phase 1 artifacts not found — run `python run_all_phases.py`")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3
# ─────────────────────────────────────────────────────────────────────────────
st.header("🕸️ Phase 3 — Graph Intelligence")
if "phase3" in results:
    g   = results["phase3"]
    gnn = g.get("gnn_metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Graph Nodes",   g.get("graph_nodes", "—"))
    c2.metric("Graph Edges",   g.get("graph_edges", "—"))
    c3.metric("GNN Precision", f"{gnn.get('precision', 0):.4f}")
    c4.metric("GNN Recall",    f"{gnn.get('recall', 0):.4f}")

    # Use live probe, not artifact
    if neo4j_ok["status"] == "connected":
        st.success(
            f"✅ Neo4j **Live** — "
            f"{neo4j_ok['nodes']} account nodes, "
            f"{neo4j_ok['edges']} transfer edges"
        )
    else:
        st.warning(f"⚠️ Neo4j unreachable at `{NEO4J_URI}` — "
                   f"run `docker compose up` to load the graph")

    st.info(
        f"SimpleGNN (1-hop message passing + LogisticRegression) | "
        f"Accuracy **{gnn.get('accuracy', 0):.4f}**"
    )

    html_path = artifacts_dir / "graph_visualization.html"
    if html_path.exists():
        st.subheader("Interactive Fraud Transaction Graph (Cytoscape.js)")
        st.caption("Node size and color = risk score. Click a node for details.")
        html = html_path.read_text(encoding="utf-8")
        components.html(html, height=750, scrolling=True)
else:
    st.warning("Phase 3 artifacts not found")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4
# ─────────────────────────────────────────────────────────────────────────────
st.header("⚡ Phase 4 — Streaming Layer")

# Live Valkey probe — authoritative source of truth
if valkey_ok["status"] == "connected":
    st.success(
        f"✅ Valkey **Live** at `{VALKEY_HOST}:{VALKEY_PORT}` — "
        f"{valkey_ok['keys']} baseline keys stored"
    )
else:
    st.warning(
        f"⚠️ Valkey unreachable at `{VALKEY_HOST}:{VALKEY_PORT}` — "
        f"run `docker compose up` to activate the real cache layer"
    )

if "phase4" in results and results["phase4"]:
    stream_data  = results["phase4"]
    stats_entry  = next((r for r in reversed(stream_data) if "_stats" in r), {})
    stats        = stats_entry.get("_stats", {})

    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions Scored", stats.get("transactions_scored", "—"))
    c2.metric("Anomalies Detected",  stats.get("anomalies_detected",  "—"))
    c3.metric(
        "Anomaly Rate",
        f"{stats.get('anomaly_rate', 0):.1%}" if stats.get("anomaly_rate") else "—",
    )
    # Show artifact backend as secondary info only
    artifact_backend = stats.get("backend", "unknown")
    st.caption(
        f"Last stream run — artifact backend: `{artifact_backend}`.  "
        "⚠️ Streaming is a Python generator loop (Flink substitute — labeled as such)."
    )
else:
    st.info("Phase 4 stream results not yet available.")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5
# ─────────────────────────────────────────────────────────────────────────────
st.header("🛡️ Phase 5 — Adversarial Robustness & Fraud Scenarios")
if "phase5" in results:
    p5 = results["phase5"]
    col_adv, col_scen = st.columns(2)

    with col_adv:
        st.subheader("Adversarial Evasion Test")
        adv = p5.get("adversarial", {})
        attack_name = adv.get("attack", "unknown")
        if adv and adv.get("samples_tested", 0) > 0:
            st.metric("Evasion Rate", f"{adv.get('evasion_rate', 0):.1%}")
            st.text(f"Attack:          {attack_name}")
            st.text(f"Samples tested:  {adv.get('samples_tested')}")
            st.text(f"Evaded:          {adv.get('samples_evaded')} / {adv.get('samples_tested')}")
            l2 = adv.get("mean_l2_perturbation")
            if l2 and l2 > 0:
                st.text(f"Mean L2 dist:    {l2:.4f}")
            st.caption(
                "ZooAttack (ART 1.20) — zeroth-order black-box attack. "
                "No gradient access needed. Finds minimal perturbations that "
                "flip flagged accounts below the detection threshold."
            )
        else:
            st.info(f"No flagged samples available ({attack_name})")

    with col_scen:
        st.subheader("5 Fraud Scenarios (End-to-End)")
        for name, result in p5.get("fraud_scenarios", {}).items():
            det     = result["detected_steps"]
            total   = result["steps"]
            verdict = result["verdict"]
            icon    = "🚨" if verdict == "FLAGGED" else "✅"
            st.markdown(
                f"{icon} **{name}**: `{verdict}` — "
                f"{det}/{total} steps detected ({result['detection_rate']:.0%})"
            )
        st.caption(
            "Each scenario boosts the feature columns characteristic of that "
            "fraud pattern on real dataset samples, then runs through XGBoost."
        )
else:
    st.warning("Phase 5 artifacts not found")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 6
# ─────────────────────────────────────────────────────────────────────────────
st.header("📈 Phase 6 — Data Drift (Evidently AI)")
if "phase6" in results:
    drift  = results["phase6"]
    engine = drift.get("engine", "unknown")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engine",          engine.replace("Evidently AI ", "Evidently "))
    c2.metric("Reference Size",  drift["reference_size"])
    c3.metric("Current Size",    drift["current_size"])
    c4.metric(
        "Drifted Features",
        f"{drift['drifted_count']}/{drift['total_features_checked']}",
    )
    if drift["drifted_count"] > 0:
        st.warning(
            f"⚠️ {drift['drift_percentage']:.1f}% of features show distribution "
            f"drift (Evidently KS/chi-square, p < 0.05)"
        )
        drifted = drift.get("drifted_features", [])
        if drifted:
            st.write("**Drifted columns:**")
            scores = drift.get("detailed_scores", {})
            cols   = st.columns(min(4, len(drifted)))
            for i, feat in enumerate(drifted):
                p_val = scores.get(feat, {}).get("p_value", "—")
                cols[i % 4].metric(feat, f"p={p_val}")
    else:
        st.success("✅ No significant feature drift detected")
else:
    st.warning("Phase 6 drift report not found")

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline status footer — all statuses from live probes, not artifacts
# ─────────────────────────────────────────────────────────────────────────────
st.header("🎯 Live Pipeline Status")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Phase 1", "✅ XGBoost"    if "phase1" in results else "⏳")
c2.metric("Phase 3", "✅ GNN"        if "phase3" in results else "⏳")
c3.metric("Phase 4", "✅ Stream"     if "phase4" in results else "⏳")
c4.metric("Phase 5", "✅ ART"        if "phase5" in results else "⏳")
c5.metric("Phase 6", "✅ Drift"      if "phase6" in results else "⏳")
c6.metric("Valkey",  "✅ Live"       if valkey_ok["status"] == "connected" else "⚠️ Offline")

c1b, c2b = st.columns(2)
c1b.metric(
    "Neo4j",
    f"✅ {neo4j_ok.get('nodes',0)} nodes" if neo4j_ok["status"] == "connected"
    else "⚠️ Offline"
)
c2b.metric(
    "Valkey keys",
    str(valkey_ok.get("keys", "—")) if valkey_ok["status"] == "connected"
    else "—"
)

st.markdown("""
---
### Running the Pipeline

**Local (no Docker):**
```bash
python run_all_phases.py   # trains model, runs all 6 phases, saves artifacts
streamlit run app.py       # starts this dashboard
```

**Full stack (Docker):**
```bash
docker compose up
```
- Neo4j browser → http://localhost:7474  (neo4j / sutra123)
- Dashboard     → http://localhost:8501

### What's Real vs Substituted
| Component | Status |
|---|---|
| XGBoost scorer | ✅ Real |
| SimpleGNN (1-hop message passing) | ✅ Real — PyTorch-free |
| Neo4j graph load | ✅ Real when Docker is up |
| Cytoscape.js visualization | ✅ Real — live graph data |
| Valkey baseline cache | ✅ Real when Docker is up; memory fallback locally |
| Flink streaming | ⚠️ **Substitute** — Python generator loop |
| ART ZooAttack adversarial test | ✅ Real — ART 1.20 |
| Evidently AI drift | ✅ Real — DataDriftPreset 0.7 |
""")
