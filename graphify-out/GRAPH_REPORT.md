# Graph Report - Demo - Copy  (2026-06-13)

## Corpus Check
- 105 files · ~103,224 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1005 nodes · 2632 edges · 28 communities detected
- Extraction: 46% EXTRACTED · 54% INFERRED · 0% AMBIGUOUS · INFERRED: 1423 edges (avg confidence: 0.69)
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
- [[_COMMUNITY_Community 34|Community 34]]
- [[_COMMUNITY_Community 35|Community 35]]
- [[_COMMUNITY_Community 36|Community 36]]

## God Nodes (most connected - your core abstractions)
1. `GNNDQN` - 198 edges
2. `ExpertReplayBuffer` - 129 edges
3. `ClassicalAStar` - 98 edges
4. `QuantumInspiredStochasticOracle` - 86 edges
5. `DynamicGraph` - 75 edges
6. `ExpertLibrary` - 75 edges
7. `FaithfulSimulatedQAOA` - 66 edges
8. `load()` - 48 edges
9. `Transition` - 46 edges
10. `PathfindingEnv` - 42 edges

## Surprising Connections (you probably didn't know these)
- `_fmt_ratio()` --calls--> `reach_mode()`  [INFERRED]
  C:\Users\amirh\Desktop\Demo\app.py → demo\demo_app.py
- `Rebuild graph at the SAME state evaluated in the committed sweeps.      The comm` --uses--> `GNNDQN`  [INFERRED]
  demo\demo_app.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py
- `Greedy rollout. Times the encoder pass and each choose_action call     separatel` --uses--> `GNNDQN`  [INFERRED]
  demo\demo_app.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py
- `Optimal cost AND path under the same composite edge cost as the rollout.` --uses--> `GNNDQN`  [INFERRED]
  demo\demo_app.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py
- `All active edges as one polyline trace with None separators.` --uses--> `GNNDQN`  [INFERRED]
  demo\demo_app.py → C:\Users\amirh\Desktop\Demo\src\qwarm\agents\gnn_dqn.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.04
Nodes (137): Build an ExpertLibrary for a given seed.  Trains a brief warm agent on the gra, Compute MC Q-targets for each hop in the path using PathfindingEnv., Build ExpertLibrary per cell against long-trained V1 encoders (n=15 experiment)., Sample n (src, dst) pairs with euclidean >= 0.4 * diagonal and BFS reachability., Build ExpertLibrary for each of the 6 V1-realtime cells.  Loads the static-tra, ClassicalAStar, Classical A* oracle — verbatim logic from legacy baseline., Heavy path: load agents, rebuild graph, run both rollouts + Dijkstra,     build (+129 more)

### Community 1 - "Community 1"
Cohesion: 0.05
Nodes (88): Adaptive-lambda rollout, returning per-step diagnostics., Fixed lambda=0.5 rollout., _rollout_v2(), _rollout_v3(), _apply_config(), main(), build_cell_library(), _build_graph() (+80 more)

### Community 2 - "Community 2"
Cohesion: 0.05
Nodes (64): _mc_returns(), _mc_returns(), _mc_returns(), Convert an oracle path into MC-return transitions and store in expert_pool., _build_nx_graph(), _compute_transitions(), discover_all_paths(), seed_buffer_from_oracles() (+56 more)

### Community 3 - "Community 3"
Cohesion: 0.03
Nodes (63): ClassicalDijkstra, Classical Dijkstra oracle — verbatim logic from legacy baseline., calculate_cost(), Shared edge-cost function — verbatim from legacy baseline., _cache_path(), get_expert_paths(), Disk cache for expert paths keyed on (seed, source, dest).  Eliminates the 400, Return cached (cost, path) pairs for (seed, source, dest); generate if missing. (+55 more)

### Community 4 - "Community 4"
Cohesion: 0.04
Nodes (71): Run one training cell in an isolated subprocess with a hard timeout.  Motivation, Execute module_name.fn_name(**kwargs) in a spawn subprocess.      Returns (statu, run_isolated(), load(), ExpertLibrary — persistent, queryable store of expert (state, action, q_target), build_oracle_pool(), pool_pre_seed_k_paths(), _arm_summary() (+63 more)

### Community 5 - "Community 5"
Cohesion: 0.04
Nodes (55): dijkstra_path(), discounted(), main(), path_returns(), Reward-design diagnosis: discounted return of reaching the goal vs. an immediate, Dijkstra under the env cost formula; returns node path ([] if unreachable)., (total env cost, per-step reward sequence incl. +100 on the final step)., _build_graph() (+47 more)

### Community 6 - "Community 6"
Cohesion: 0.05
Nodes (51): _dijkstra_next_hop(), main(), _rollout_with_qvals(), Open a JSONL trace file; one line per gradient step is appended., Run encoder on the graph snapshot and cache the result., Build [N, max_deg] adjacency index and active-mask tensors.          Cached by, Vectorised greedy rollout: B queries advance in parallel on the GPU., _build_graph() (+43 more)

### Community 7 - "Community 7"
Cohesion: 0.09
Nodes (29): evaluate_agent(), evaluate_tabular_agent(), Honest path evaluator — checks path[-1] == destination; non-reaching paths cost, Greedy rollout for a GNNDQN agent.      When library is provided and the agent, Greedy rollout for a QLearningAgent — same honest goal-check., main(), QLearningAgent, Tabular Q-learning agent — verbatim from legacy baseline. (+21 more)

### Community 8 - "Community 8"
Cohesion: 0.11
Nodes (25): medium_graph(), 5x5 grid, seeded deterministically., tiny_graph(), get_logger(), main(), Suite B — Transfer benchmark script.  Usage:     uv run python scripts/run_tr, _build_eval_graph(), _ckpt_path() (+17 more)

### Community 9 - "Community 9"
Cohesion: 0.08
Nodes (19): _agent_and_lib(), _agg(), _astar(), _fleet(), _fmt_ratio(), _latest_fleet_json(), QWarm-RL — Thesis Defence Dashboard (4 tabs)., Base GNN greedy rollout (no library). (+11 more)

### Community 10 - "Community 10"
Cohesion: 0.1
Nodes (17): maybe_compile(), torch.compile wrapper with platform fallback (triton unavailable on Windows)., Apply torch.compile when supported; return module unchanged otherwise.      Fa, assert_on(), Single source of truth for device selection and defensive device assertions., Raise RuntimeError if any argument is not on `device`. For hot-path debug checks, Return the best available device matching `preferred`.      "auto" → cuda:0 →, resolve_device() (+9 more)

### Community 11 - "Community 11"
Cohesion: 0.15
Nodes (21): composite_route_cost(), _dijkstra_cost(), evaluate_with_reasonableness(), Six acceptance-gate metrics., Unconstrained Dijkstra using the same edge-cost formula as evaluate_agent., Evaluate agent and flag whether cost is within k_threshold of Dijkstra optimal., ReachabilityVerdict, _FixedPathAgent (+13 more)

### Community 12 - "Community 12"
Cohesion: 0.14
Nodes (23): _agent_panel(), compute_reach(), _coords(), _device(), dijkstra(), _edge_segments(), fleet_mode(), _fmt_ratio() (+15 more)

### Community 13 - "Community 13"
Cohesion: 0.11
Nodes (20): analyze(), bootstrap_median_ci(), _fin(), holm(), _inf_aware_diffs(), _load(), main(), Re-analysis of all paired warm-vs-cold statistics across scales.  READ-ONLY on e (+12 more)

### Community 14 - "Community 14"
Cohesion: 0.16
Nodes (16): dijkstra(), load_agent(), main(), Check 1: evaluate pre-trained 25x25 warm/cold agents on 5 seed-42 scenarios.  Th, rebuild_graph(), rollout(), _is_reachable(), Reproducible (source, goal) scenario sampler for multi-seed sweeps.  Generates (+8 more)

### Community 15 - "Community 15"
Cohesion: 0.16
Nodes (16): episodes_to_threshold(), load_arm_records(), main(), median_iqr_with_never(), Sample-efficiency statistics from per-episode training traces (measured data onl, Across-cell median/IQR treating never as +inf (quantiles reported only     when, First 1-based episode whose full-window rolling goal-reach rate exceeds     thre, Across-cell median/IQR treating never as +inf (quantiles reported only     when (+8 more)

### Community 16 - "Community 16"
Cohesion: 0.21
Nodes (14): Drop expert transitions older than staleness_window iterations.          Retur, Return a mixed batch of expert + online transitions.          The ratio is bes, _t(), test_add_expert_path_skips_invalid_transitions(), test_add_expert_path_valid_path(), test_add_online_grows_online_pool(), test_determinism(), test_expert_pool_separate_from_online() (+6 more)

### Community 17 - "Community 17"
Cohesion: 0.18
Nodes (5): Return (cost, path, wall_time_s) via QAOA on the active subgraph., QUBO builder runs without error on a 3×3 graph., SparsePauliOp returned by _qubo_to_sparse_pauli matches edge count., test_qubo_build_does_not_crash(), test_sparse_pauli_op_has_correct_qubit_count()

### Community 18 - "Community 18"
Cohesion: 0.4
Nodes (10): compute_demo_diversity(), _entry(), Tests for demonstration-diversity metrics computed at buffer-seeding time., test_empty_library(), test_jaccard_disjoint_node_sets_is_one(), test_jaccard_identical_node_sets_is_zero(), test_jaccard_partial_overlap(), test_single_path_has_no_pairwise_distance() (+2 more)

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
Cohesion: 1.0
Nodes (1): Dry-run the ablation join/aggregate pipeline on synthetic arm data.

### Community 24 - "Community 24"
Cohesion: 1.0
Nodes (1): QWarm-RL: GNN-DQN with persistent expert replay for dynamic routing.

### Community 34 - "Community 34"
Cohesion: 1.0
Nodes (1): First 1-based episode whose full-window rolling goal-reach rate exceeds     thre

### Community 35 - "Community 35"
Cohesion: 1.0
Nodes (1): Across-cell median/IQR treating never as +inf (quantiles reported only     when

### Community 36 - "Community 36"
Cohesion: 1.0
Nodes (1): First 1-based episode whose full-window rolling goal-reach rate exceeds     thre

## Knowledge Gaps
- **97 isolated node(s):** `QWarm-RL ICDM 2026 Demo — two-mode Streamlit app.  REACH MODE (25x25 or 50x50)`, `Smoke tests for the ICDM demo app (streamlit.testing.v1.AppTest).  Run:     uv r`, `Legacy working baseline — the user's prior notebook, saved verbatim.  This is`, `Calculates the step cost for a given edge.`, `Simulates a dynamic environment with a grid plus random extra edges.` (+92 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Community 23`** (2 nodes): `Dry-run the ablation join/aggregate pipeline on synthetic arm data.`, `_ablation_dryrun.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 24`** (2 nodes): `__init__.py`, `QWarm-RL: GNN-DQN with persistent expert replay for dynamic routing.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 34`** (1 nodes): `First 1-based episode whose full-window rolling goal-reach rate exceeds     thre`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 35`** (1 nodes): `Across-cell median/IQR treating never as +inf (quantiles reported only     when`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 36`** (1 nodes): `First 1-based episode whose full-window rolling goal-reach rate exceeds     thre`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GNNDQN` connect `Community 0` to `Community 1`, `Community 3`, `Community 4`, `Community 5`, `Community 6`, `Community 7`, `Community 8`, `Community 9`, `Community 10`, `Community 12`, `Community 14`, `Community 20`?**
  _High betweenness centrality (0.238) - this node is a cross-community bridge._
- **Why does `DynamicGraph` connect `Community 5` to `Community 0`, `Community 1`, `Community 2`, `Community 3`, `Community 4`, `Community 6`, `Community 7`, `Community 8`, `Community 9`, `Community 10`, `Community 11`, `Community 12`, `Community 14`, `Community 16`, `Community 19`, `Community 20`?**
  _High betweenness centrality (0.150) - this node is a cross-community bridge._
- **Why does `ExpertReplayBuffer` connect `Community 0` to `Community 1`, `Community 2`, `Community 3`, `Community 4`, `Community 6`, `Community 7`, `Community 8`, `Community 10`, `Community 14`, `Community 16`, `Community 20`?**
  _High betweenness centrality (0.102) - this node is a cross-community bridge._
- **Are the 183 inferred relationships involving `GNNDQN` (e.g. with `Rebuild graph at the SAME state evaluated in the committed sweeps.      The comm` and `Greedy rollout. Times the encoder pass and each choose_action call     separatel`) actually correct?**
  _`GNNDQN` has 183 INFERRED edges - model-reasoned connections that need verification._
- **Are the 122 inferred relationships involving `ExpertReplayBuffer` (e.g. with `Train warm + cold demo agents for 25x25 and 50x50 reach mode.  Configs are locke` and `Train one fresh warm+cold pair on a single scenario; evaluate both on     the po`) actually correct?**
  _`ExpertReplayBuffer` has 122 INFERRED edges - model-reasoned connections that need verification._
- **Are the 94 inferred relationships involving `ClassicalAStar` (e.g. with `Train warm + cold demo agents for 25x25 and 50x50 reach mode.  Configs are locke` and `Train one fresh warm+cold pair on a single scenario; evaluate both on     the po`) actually correct?**
  _`ClassicalAStar` has 94 INFERRED edges - model-reasoned connections that need verification._
- **Are the 82 inferred relationships involving `QuantumInspiredStochasticOracle` (e.g. with `Train warm + cold demo agents for 25x25 and 50x50 reach mode.  Configs are locke` and `Train one fresh warm+cold pair on a single scenario; evaluate both on     the po`) actually correct?**
  _`QuantumInspiredStochasticOracle` has 82 INFERRED edges - model-reasoned connections that need verification._