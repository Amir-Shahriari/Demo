> **Superseded.** This describes the old Streamlit demo (`legacy/demo_streamlit_app.py`).
> The current ICDM 2026 demo is the FastAPI app in `demo_app/` — see `demo_app/README.md`.
> Kept here for history; not part of the live demo path.

# QWarm-RL Demo — ICDM 2026

Interactive Streamlit demo for the paper:
**"Quantum-Inspired Warm-Start GNN-RL for Dynamic Graph Pathfinding"**

---

## Quick start

```bash
# 1. Train reach-mode agents (one-time). A fresh warm+cold pair is trained
#    PER SCENARIO — the paper's per-cell methodology. On an RTX 5080:
#    25x25 ~5 min/pair, 50x50 ~45 min/pair.
uv run python demo/train_demo_agents.py --scales 25 --scenarios all --device auto
uv run python demo/train_demo_agents.py --scales 50 --scenarios all --device auto
# (or train single scenarios: --scenarios 0 3)

# 2. Launch the demo app
uv run streamlit run demo/demo_app.py
```

The manifest is rewritten after every trained pair, so the app picks up new
scenarios as they finish; scenarios without their own agents are labelled
"[no agents yet]" and fall back to the default pair with a warning. The
trainer also records each pair's post-training reach/cost-ratio eval in the
manifest, shown in the sidebar so the presenter knows the expected outcome
before running a cell.

Fleet mode uses pre-trained agents from `runs/agents_v1/` — no training needed.

---

## Two modes

### REACH MODE (25×25 and 50×50)

Loads a pre-trained warm agent and a pre-trained cold agent, runs both on the
**same perturbed graph** from the same source→destination query, and animates
both attempts step by step (Plotly play/pause + step slider, client-side).
The active graph edges and the Dijkstra optimal route (blue dashed) are drawn
in the same view. Results persist across widget interactions (session state);
a caption flags when the displayed run differs from the current sidebar
selection.

Reported metrics (per agent, under each animation):
- Reached goal (✅/❌ in the panel title)
- Route cost
- Cost vs Dijkstra optimal (the honest comparison)
- Steps taken
- Mean per-decision inference latency (choose_action only) plus the
  once-per-graph encoder pass time

**Evaluation fidelity:** The graph is reconstructed at the exact perturbation
state the agent trained against (n_iterations calls to `update_graph`), not an
arbitrary fresh perturbation. The default query is the agent's own training
query.

**Honest scope note (always shown):**
- Warm starts reliably but routes are typically several × Dijkstra optimal cost.
- Across 5 seed-42 cells (fresh agent per scenario): warm 5/5 (100%) vs cold 3/5 (60%) reach.
- The default scenario is illustrative of the typical warm advantage, not the most extreme cell.
- All 5 seed-42 scenarios are selectable; non-training scenarios are labeled off-training-distribution.
- At 50×50 (2 500 nodes), QAOA contributes 0 paths (>1 000-node limit).
  The warm signal is classical A* + quantum-inspired-stochastic only.

### FLEET MODE (100×100)

Loads a committed warm agent from `runs/agents_v1/`, builds a 100×100 graph,
and runs `n_queries` simultaneous queries comparing:
- **GNN batched inference** — one `encode()` amortised across all queries
- **A* sequential** — independent search per query

Reported metrics: throughput ratio, per-query latency (ms), total wall time.

**Batch-size sweep** (separate button, ≈1 min): re-runs the benchmark at
99/299/599/999 queries and plots per-query latency (log scale) for both
methods — the amortisation curve from the paper, with the throughput ratio
annotated at each point.

---

## Training configs (locked)

| Parameter | 25×25 | 50×50 |
|---|---|---|
| extra_edges | 2 | 3 |
| deactivate_prob | 0.15 | 0.22 |
| node_deactivate_prob | 0.05 (default) | 0.05 |
| hidden_dim | 64 | 128 |
| n_iterations | 5 | 10 |
| episodes_per_iteration | 100 | 200 |
| batch_size | 64 | 64 |
| expert_ratio | 0.40 | 0.30 |

25×25 config: `run_multi_seed_warm_vs_cold.py` TRAIN_CFG.
50×50 config: `runs/sweep_50x50/aggregate_50x50.json` (confirmed against REPORT.md).

---

## Checkpoint format

Demo-trained checkpoints (`demo_agents/*.pt`) use the same format as
`runs/agents_v1/*.pt`:
```
encoder_raw_state_dict, q_head_state_dict,
hidden_dim, node_in_dim, seed, scenario_id,
grid{…}, train{…}, kind, build_version="demo_v1"
```
`scripts/_inspect_ckpt.py` loads demo agents unchanged.

---

## GPU note

Both the trainer and the app use `device="auto"` (picks CUDA if present).
Pass `--device cpu` to the trainer for a CPU fallback (slow).
The app always reports the active device in the sidebar.

---

## Files

```
demo/
  train_demo_agents.py  — CLI trainer (25x25 / 50x50 warm + cold pairs)
  demo_app.py           — Streamlit app (reach mode + fleet mode)
  test_demo_app.py      — AppTest smoke tests (uv run --with pytest python -m pytest demo/test_demo_app.py)
  DEMO_README.md        — this file

demo_agents/            — written by trainer (not committed)
  warm_25x25.pt
  cold_25x25.pt
  warm_50x50.pt         — after running --scales 50
  cold_50x50.pt
  manifest.json         — grid_seed, source, destination, configs

runs/agents_v1/         — committed 100x100 agents (fleet mode; read-only)
```
