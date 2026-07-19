# Graph Report - Demo - Copy  (2026-07-19)

## Corpus Check
- 111 files · ~152,950 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1161 nodes · 2960 edges · 33 communities detected
- Extraction: 46% EXTRACTED · 54% INFERRED · 0% AMBIGUOUS · INFERRED: 1588 edges (avg confidence: 0.68)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]
- [[_COMMUNITY_Community 9|Community 9]]
- [[_COMMUNITY_Community 10|Community 10]]
- [[_COMMUNITY_Community 11|Community 11]]
- [[_COMMUNITY_Community 12|Community 12]]
- [[_COMMUNITY_Community 13|Community 13]]
- [[_COMMUNITY_Community 14|Community 14]]
- [[_COMMUNITY_Community 15|Community 15]]
- [[_COMMUNITY_Community 16|Community 16]]
- [[_COMMUNITY_Community 17|Community 17]]
- [[_COMMUNITY_Community 18|Community 18]]
- [[_COMMUNITY_Community 19|Community 19]]
- [[_COMMUNITY_Community 20|Community 20]]
- [[_COMMUNITY_Community 21|Community 21]]
- [[_COMMUNITY_Community 22|Community 22]]
- [[_COMMUNITY_Community 23|Community 23]]
- [[_COMMUNITY_Community 24|Community 24]]
- [[_COMMUNITY_Community 25|Community 25]]
- [[_COMMUNITY_Community 26|Community 26]]
- [[_COMMUNITY_Community 27|Community 27]]
- [[_COMMUNITY_Community 38|Community 38]]
- [[_COMMUNITY_Community 39|Community 39]]
- [[_COMMUNITY_Community 40|Community 40]]
- [[_COMMUNITY_Community 41|Community 41]]
- [[_COMMUNITY_Community 42|Community 42]]

## God Nodes (most connected - your core abstractions)
1. `GNNDQN` - 266 edges
2. `ExpertReplayBuffer` - 150 edges
3. `ClassicalAStar` - 118 edges
4. `QuantumInspiredStochasticOracle` - 98 edges
5. `ExpertLibrary` - 75 edges
6. `DynamicGraph` - 74 edges
7. `FaithfulSimulatedQAOA` - 67 edges
8. `Transition` - 59 edges
9. `load()` - 45 edges
10. `PathfindingEnv` - 43 edges

## Surprising Connections (you probably didn't know these)
- `FastAPI backend for the ICDM 2026 GNN-DQN warm-start pathfinding demo.  Endpoi` --uses--> `GNNDQN`  [INFERRED]
  demo_app\server.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py
- `Load a GNNDQN agent from a checkpoint file.      Handles both demo_v1 format (` --uses--> `GNNDQN`  [INFERRED]
  demo_app\server.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py
- `Reconstruct the post-training graph deterministically from config + seed.` --uses--> `GNNDQN`  [INFERRED]
  demo_app\server.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py
- `Dijkstra on DynamicGraph using the same cost formula as rollout.      Step cos` --uses--> `GNNDQN`  [INFERRED]
  demo_app\server.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py
- `Greedy rollout with epsilon=0.0.      Returns dict with:       path, reached,` --uses--> `GNNDQN`  [INFERRED]
  demo_app\server.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.03
Nodes (181): Build an ExpertLibrary for a given seed.  Trains a brief warm agent on the gra, Compute MC Q-targets for each hop in the path using PathfindingEnv., ClassicalAStar, Classical A* oracle — verbatim logic from legacy baseline., Greedy rollout. Times the encoder pass and each choose_action call     separatel, Optimal cost AND path under the same composite edge cost as the rollout., All active edges as one polyline trace with None separators., Animated rollout figure: static graph context + step-by-step path reveal.      T (+173 more)

### Community 1 - "Community 1"
Cohesion: 0.04
Nodes (94): Adaptive-lambda rollout, returning per-step diagnostics., Fixed lambda=0.5 rollout., Base GNN greedy rollout (no library)., _rollout_v1(), _rollout_v2(), _rollout_v3(), _apply_config(), main() (+86 more)

### Community 2 - "Community 2"
Cohesion: 0.06
Nodes (59): _mc_returns(), _mc_returns(), _mc_returns(), Convert an oracle path into MC-return transitions and store in expert_pool., _compute_transitions(), _train_fleet_agent(), calculate_cost(), ClassicalAStar (+51 more)

### Community 3 - "Community 3"
Cohesion: 0.04
Nodes (64): dijkstra_path(), discounted(), main(), path_returns(), Reward-design diagnosis: discounted return of reaching the goal vs. an immediate, Dijkstra under the env cost formula; returns node path ([] if unreachable)., (total env cost, per-step reward sequence incl. +100 on the final step)., _build_graph() (+56 more)

### Community 4 - "Community 4"
Cohesion: 0.04
Nodes (60): Measure per-query throughput: A* sequential vs GNN batched.      Args:, run_fleet_benchmark(), Run encoder on the graph snapshot and cache the result., Build [N, max_deg] adjacency index and active-mask tensors.          Cached by, Vectorised greedy rollout: B queries advance in parallel on the GPU., _dijkstra(), _greedy_rollout(), _load_ckpt() (+52 more)

### Community 5 - "Community 5"
Cohesion: 0.04
Nodes (66): mcnemar(), READ-ONLY analysis script: reconstructs demo-source ablation verdict from runs/d, Run one training cell in an isolated subprocess with a hard timeout.  Motivation, Execute module_name.fn_name(**kwargs) in a spawn subprocess.      Returns (statu, run_isolated(), load(), ExpertLibrary — persistent, queryable store of expert (state, action, q_target), _arm_summary() (+58 more)

### Community 6 - "Community 6"
Cohesion: 0.05
Nodes (54): medium_graph(), 5x5 grid, seeded deterministically., tiny_graph(), _build_nx_graph(), compute_demo_diversity(), discover_all_paths(), seed_buffer_from_oracles(), seed_buffer_from_path_library() (+46 more)

### Community 7 - "Community 7"
Cohesion: 0.05
Nodes (36): ClassicalDijkstra, Classical Dijkstra oracle — verbatim logic from legacy baseline., calculate_cost(), Shared edge-cost function — verbatim from legacy baseline., _cache_path(), get_expert_paths(), Disk cache for expert paths keyed on (seed, source, dest).  Eliminates the 400, Return cached (cost, path) pairs for (seed, source, dest); generate if missing. (+28 more)

### Community 8 - "Community 8"
Cohesion: 0.09
Nodes (28): FaithfulSimulatedQAOA, Faithful classical simulation of the QAOA variational quantum circuit.  Implem, Faithful classical simulation of QAOA for shortest-path routing.      Follows, Return (cost, path, wall_time_s) via QAOA on the active subgraph., g4(), g9(), g9_disconnected(), Tests for FaithfulSimulatedQAOA — faithful QAOA simulation oracle.  Gates Q1-Q (+20 more)

### Community 9 - "Community 9"
Cohesion: 0.09
Nodes (30): evaluate_agent(), evaluate_tabular_agent(), Honest path evaluator — checks path[-1] == destination; non-reaching paths cost, Greedy rollout for a GNNDQN agent.      When library is provided and the agent, Greedy rollout for a QLearningAgent — same honest goal-check., main(), Suite A — Convergence benchmark: trains all four agents and logs per-iteration m, QLearningAgent (+22 more)

### Community 10 - "Community 10"
Cohesion: 0.07
Nodes (37): BaseModel, _build_wire_format(), _dijkstra(), _dijkstra_blocked(), _friendly_error_handler(), get_cells(), get_sandbox_grid(), get_sandbox_scenarios() (+29 more)

### Community 11 - "Community 11"
Cohesion: 0.09
Nodes (34): analyze(), bootstrap_median_ci(), _fin(), holm(), _inf_aware_diffs(), _load(), main(), Re-analysis of all paired warm-vs-cold statistics across scales.  READ-ONLY on e (+26 more)

### Community 12 - "Community 12"
Cohesion: 0.1
Nodes (27): _dijkstra_next_hop(), main(), _rollout_with_qvals(), Drop expert transitions older than staleness_window iterations.          Retur, Return a mixed batch of expert + online transitions.          The ratio is bes, Open a JSONL trace file; one line per gradient step is appended., _is_reachable(), Reproducible (source, goal) scenario sampler for multi-seed sweeps.  Generates (+19 more)

### Community 13 - "Community 13"
Cohesion: 0.1
Nodes (28): _agent_panel(), compute_reach(), _coords(), _device(), dijkstra(), _edge_segments(), fleet_mode(), _fmt_ratio() (+20 more)

### Community 14 - "Community 14"
Cohesion: 0.09
Nodes (16): _agent_and_lib(), _agg(), _astar(), _fleet(), _latest_fleet_json(), QWarm-RL — Thesis Defence Dashboard (4 tabs)., _build_graph(), _load_agent_and_lib() (+8 more)

### Community 15 - "Community 15"
Cohesion: 0.15
Nodes (21): composite_route_cost(), _dijkstra_cost(), evaluate_with_reasonableness(), Six acceptance-gate metrics., Unconstrained Dijkstra using the same edge-cost formula as evaluate_agent., Evaluate agent and flag whether cost is within k_threshold of Dijkstra optimal., ReachabilityVerdict, _FixedPathAgent (+13 more)

### Community 16 - "Community 16"
Cohesion: 0.16
Nodes (18): check_ablation_subset_reach(), check_count(), check_ratio(), check_solvable_reach(), check_time(), load_json(), main(), mean_warm_ratio() (+10 more)

### Community 17 - "Community 17"
Cohesion: 0.16
Nodes (16): episodes_to_threshold(), load_arm_records(), main(), median_iqr_with_never(), Sample-efficiency statistics from per-episode training traces (measured data onl, Across-cell median/IQR treating never as +inf (quantiles reported only     when, First 1-based episode whose full-window rolling goal-reach rate exceeds     thre, Across-cell median/IQR treating never as +inf (quantiles reported only     when (+8 more)

### Community 18 - "Community 18"
Cohesion: 0.18
Nodes (7): maybe_compile(), torch.compile wrapper with platform fallback (triton unavailable on Windows)., Apply torch.compile when supported; return module unchanged otherwise.      Fa, GraphSAGEEncoder, QHead, Goal-conditioned GNN-DQN agent with GraphSAGE encoder.  The agent uses a two-h, h_cur:     [hidden_dim]         h_actions: [K, hidden_dim]         h_goal:

### Community 19 - "Community 19"
Cohesion: 0.18
Nodes (4): Edges where either endpoint is inactive should be excluded., Two different-sized grids normalized per-grid have compatible coordinate ranges., test_inactive_edges_excluded(), test_transfer_normalization_comparable()

### Community 20 - "Community 20"
Cohesion: 0.38
Nodes (9): _build_oracles(), _dijkstra(), _eval_dual_budget(), _json_float(), main(), _make_env_class(), _parse_grid_seed(), run_condition() (+1 more)

### Community 21 - "Community 21"
Cohesion: 0.53
Nodes (5): _boot(), Smoke tests for the ICDM demo app (streamlit.testing.v1.AppTest).  Run:     uv r, test_app_boots_clean(), test_fleet_mode_benchmark(), test_reach_mode_run_and_results_persist()

### Community 22 - "Community 22"
Cohesion: 0.4
Nodes (5): convergence_ratio(), episodes_to_reach_95pct_optimal(), Convergence-time metric: iterations to reach 95 % of optimal goal-reach rate., Return the first iteration (1-indexed) where metric >= threshold_fraction     o, Compute convergence ratio warm / cold.      A ratio <= 0.5 means warm reached

### Community 23 - "Community 23"
Cohesion: 0.33
Nodes (4): block_network(), Confirms the demo runs a full episode per scale with all outbound network blocke, Raise on any attempt to connect a real socket to a non-loopback address.      No, test_full_episode_warm_and_cold_both_scales_offline()

### Community 24 - "Community 24"
Cohesion: 0.6
Nodes (3): _check_checkpoints(), _check_deps(), main()

### Community 25 - "Community 25"
Cohesion: 0.4
Nodes (1): Headless smoke test: boots the demo app in-process and exercises every endpoint

### Community 26 - "Community 26"
Cohesion: 1.0
Nodes (1): Dry-run the ablation join/aggregate pipeline on synthetic arm data.

### Community 27 - "Community 27"
Cohesion: 1.0
Nodes (1): QWarm-RL: GNN-DQN with persistent expert replay for dynamic routing.

### Community 38 - "Community 38"
Cohesion: 1.0
Nodes (1): QWarm-RL ICDM 2026 Demo — two-mode Streamlit app.  REACH MODE (25x25 or 50x50)

### Community 39 - "Community 39"
Cohesion: 1.0
Nodes (1): Smoke tests for the ICDM demo app (streamlit.testing.v1.AppTest).  Run:     uv r

### Community 40 - "Community 40"
Cohesion: 1.0
Nodes (1): First 1-based episode whose full-window rolling goal-reach rate exceeds     thre

### Community 41 - "Community 41"
Cohesion: 1.0
Nodes (1): Across-cell median/IQR treating never as +inf (quantiles reported only     when

### Community 42 - "Community 42"
Cohesion: 1.0
Nodes (1): First 1-based episode whose full-window rolling goal-reach rate exceeds     thre

## Knowledge Gaps
- **137 isolated node(s):** `warm_strict=True AND (cold_strict=False OR warm_cost < cold_cost)`, `Mean warm_cost_ratio over records where warm_strict=True (reached cells only).`, `Median warm_cost_ratio over records where warm_strict=True.`, `Check a scalar value with relative tolerance.`, `Check a time scalar with relative tolerance.` (+132 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Community 25`** (5 nodes): `Headless smoke test: boots the demo app in-process and exercises every endpoint`, `test_smoke_oracle_source_arms_25x25()`, `test_smoke_reach_both_scales()`, `test_smoke_sandbox_endpoint()`, `test_demo_smoke.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 26`** (2 nodes): `Dry-run the ablation join/aggregate pipeline on synthetic arm data.`, `_ablation_dryrun.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 27`** (2 nodes): `__init__.py`, `QWarm-RL: GNN-DQN with persistent expert replay for dynamic routing.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 38`** (1 nodes): `QWarm-RL ICDM 2026 Demo — two-mode Streamlit app.  REACH MODE (25x25 or 50x50)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 39`** (1 nodes): `Smoke tests for the ICDM demo app (streamlit.testing.v1.AppTest).  Run:     uv r`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 40`** (1 nodes): `First 1-based episode whose full-window rolling goal-reach rate exceeds     thre`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 41`** (1 nodes): `Across-cell median/IQR treating never as +inf (quantiles reported only     when`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 42`** (1 nodes): `First 1-based episode whose full-window rolling goal-reach rate exceeds     thre`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GNNDQN` connect `Community 0` to `Community 1`, `Community 2`, `Community 3`, `Community 4`, `Community 5`, `Community 6`, `Community 7`, `Community 9`, `Community 10`, `Community 11`, `Community 12`, `Community 13`, `Community 14`, `Community 18`, `Community 20`?**
  _High betweenness centrality (0.277) - this node is a cross-community bridge._
- **Why does `DynamicGraph` connect `Community 3` to `Community 0`, `Community 1`, `Community 2`, `Community 4`, `Community 5`, `Community 6`, `Community 7`, `Community 8`, `Community 9`, `Community 11`, `Community 12`, `Community 14`, `Community 15`, `Community 19`, `Community 20`?**
  _High betweenness centrality (0.124) - this node is a cross-community bridge._
- **Why does `ExpertReplayBuffer` connect `Community 0` to `Community 1`, `Community 2`, `Community 5`, `Community 6`, `Community 7`, `Community 9`, `Community 11`, `Community 12`, `Community 20`?**
  _High betweenness centrality (0.079) - this node is a cross-community bridge._
- **Are the 251 inferred relationships involving `GNNDQN` (e.g. with `Deserialise graph into worker-local globals once per worker process.` and `A* search in a worker process. Returns path cost (float).`) actually correct?**
  _`GNNDQN` has 251 INFERRED edges - model-reasoned connections that need verification._
- **Are the 143 inferred relationships involving `ExpertReplayBuffer` (e.g. with `Deserialise graph into worker-local globals once per worker process.` and `A* search in a worker process. Returns path cost (float).`) actually correct?**
  _`ExpertReplayBuffer` has 143 INFERRED edges - model-reasoned connections that need verification._
- **Are the 114 inferred relationships involving `ClassicalAStar` (e.g. with `Deserialise graph into worker-local globals once per worker process.` and `A* search in a worker process. Returns path cost (float).`) actually correct?**
  _`ClassicalAStar` has 114 INFERRED edges - model-reasoned connections that need verification._
- **Are the 94 inferred relationships involving `QuantumInspiredStochasticOracle` (e.g. with `Deserialise graph into worker-local globals once per worker process.` and `A* search in a worker process. Returns path cost (float).`) actually correct?**
  _`QuantumInspiredStochasticOracle` has 94 INFERRED edges - model-reasoned connections that need verification._