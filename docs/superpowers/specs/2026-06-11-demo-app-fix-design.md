# ICDM 2026 Demo App — Fix & UI Upgrade Design

Date: 2026-06-11
Scope: `demo/demo_app.py` (Streamlit app) only. No changes to `src/qwarm/` or checkpoints.

## Problem

The backend works (verified: both 25x25/50x50 reach rollouts and the fleet benchmark
run clean on CUDA via `streamlit.testing.v1.AppTest` with zero exceptions). The app
layer, however, has UX bugs and gaps vs. what the paper (§3 The Interactive
Demonstration) promises:

1. Results vanish on any widget interaction (`if not run_btn: return` pattern).
2. No step-by-step animation — paper promises "animates both attempts step by step".
3. Graph edges are not drawn; paths float over disconnected dots.
4. "Inference latency" times the whole Python rollout loop, not per-decision
   inference (paper: "mean per-decision inference latency").
5. Fleet mode shows a single bar chart; paper promises watching per-query cost fall
   as batch size grows.
6. Deprecated `use_container_width` (removal deadline 2025-12-31 passed).
7. Dijkstra optimal path not shown, though the cost ratio is the honesty centrepiece.

## Design

Single-file rewrite of `demo/demo_app.py`. No new dependencies.

### Shared

- **Session-state persistence**: results stored in `st.session_state` keyed by
  `(scale, scenario_idx)` for reach mode and `(ckpt, n_queries, n_repeats)` for fleet
  mode. Render always happens from session state; the Run button only computes.
- **Device**: unchanged (`resolve_device("auto")`, cached).
- **Checkpoint loader**: unchanged logic, kept `@st.cache_resource`.
- All `use_container_width=True` → `width="stretch"`.

### Reach mode

- **Rollout** returns per-decision latency: time only the `choose_action` calls,
  report mean ms/decision; also keep total wall time. Plus encoder pass time.
- **Dijkstra** returns (cost, path) so the optimal route can be overlaid.
- **Figure** (`make_reach_fig`): static traces = light-grey active edges (deduped,
  single trace with `None` separators), node dots, dashed blue Dijkstra path,
  source star / destination square; animated trace = agent path revealed frame by
  frame via Plotly `frames` + play/pause buttons (client-side, smooth). Frame count
  capped at ~60 (stride over long paths); final frame always shows the full path.
- **Layout**: two columns (warm | cold), each with reach badge (✅ REACHED / ❌ FAILED
  in title), animated figure, and a metric row under it: cost, cost-vs-Dijkstra
  ratio, steps, ms/decision. Below: a comparison table and the Dijkstra optimal cost.
- **Honesty panel**: kept always-visible (collapsed expander with full scope note +
  one-line summary `st.info` above results).

### Fleet mode

- **Single benchmark** (unchanged call into `run_fleet_benchmark`), metrics persisted.
- **Scaling sweep** (new, optional button): run the benchmark at
  n_queries ∈ {99, 299, 599, 999} × 1 repeat, plot per-query latency (log y) for
  GNN-batched vs A*-sequential vs batch size, plus throughput-ratio annotation per
  point. Results cached in session state (sweep takes ~1 min, dominated by A*).
- Expectation note kept: ~12× at 99 queries, ~140× at 999.

### Testing

`streamlit.testing.v1.AppTest` smoke tests in `demo/test_demo_app.py`:
- app boots with no exceptions
- reach mode Run → results present, no exceptions; survive a widget interaction
- fleet mode Run (99 queries × 1 repeat) → metrics present, no exceptions

### Out of scope

- Random source-destination instances / perturbation-level sliders: agents are
  trained per (grid_seed, scenario); arbitrary instances would be off-distribution
  and contradict the evaluation-fidelity note in DEMO_README. The 5 sampled
  scenarios (training one labelled) remain the selectable set.
- Retraining or modifying checkpoints, `src/qwarm/` changes.
