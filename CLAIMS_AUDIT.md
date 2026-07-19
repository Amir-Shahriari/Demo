# CLAIMS_AUDIT.md — ICDM 2026 Demo Paper vs. Repository

Audit date: 2026-07-03. Repo root: `C:\Users\amirh\Desktop\Demo` (working repo).
Public repo: https://github.com/Amir-Shahriari/demo (commit `63bba76e`, 50 files — demo app + minimal `qwarm` only).

**Verdict legend:**
- **VERIFIED** — re-executed code/artifacts in this audit and confirmed.
- **VERIFIED-STATIC** — confirmed by code/artifact inspection only.
- **PARTIAL** — substantially true, with a caveat a reviewer could catch.
- **UNSUPPORTED** — nothing in the repo backs it.
- **CONTRADICTED** — the repo says otherwise.

Canonical artifacts used: `runs/sweep_phase3_final.json` (25×25, 1×),
`runs/sweep_50x50/sweep_v1_50x50_1x.json` and `_4x.json`,
`runs/eval_reachability_audit.json` (regenerated this audit),
`benchmarks/results/fleet_workload.csv`, `runs/demo_source_ablation.log`.
The repo's own gate `verify_demo_claims.py` was re-run: **ALL CHECKS PASSED**.

---

## A. Headline numbers

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | 25×25 (1×): warm 96%, cold 52% | `runs/sweep_phase3_final.json`: warm 24/25 = 96.0%, cold 13/25 = 52.0% (recomputed this audit; also `verify_demo_claims.py` PASS) | **VERIFIED** |
| 2 | 50×50 (1×): warm 88%, cold 12% (exactly 3 cells) | `runs/sweep_50x50/sweep_v1_50x50_1x.json`: warm 22/25 = 88%, cold 3/25 = 12% | **VERIFIED** |
| 3 | Warm wins 84% of paired comparisons at both scales | Recomputed: 21/25 = 84% at 25×25 AND 21/25 = 84% at 50×50 (1×), treating non-reach as cost = ∞ | **VERIFIED** |
| 4 | 50×50 (4×): warm 100%, cold 8%, win 96% | `sweep_v1_50x50_4x.json`: warm 25/25, cold 2/25 = 8%, wins 24/25 = 96% | **VERIFIED** |
| 5 | Mean cost ratio: 4.42× / 17.3× / 14.8× | Recomputed: 4.418× (25×25), 17.319× (50×50 1×), 14.827× (50×50 4×) | **VERIFIED** |
| 6 | Median 50×50 ratio 10.5× (1×) → 4.3× (4×) | Recomputed: 10.457× → 4.288×; median passes the 5× gate at 4×, mean (14.8×) does not | **VERIFIED** |
| 7 | 25 cells/condition, paired warm/cold on the SAME perturbation realisation | 5 seeds × 5 scenarios in both sweep scripts (`run_multi_seed_warm_vs_cold.py:64-65`, `run_sweep_50x50.py:69-70`). Warm and cold graphs are separate `DynamicGraph` instances built from the same `scenario.grid_seed`; each instance's private RNG is consumed only by the same `n_iterations` × `update_graph` calls (`train_gnn_dqn.py:155`). `discover_all_paths` perturbs during pre-seeding but restores full state **including RNG** (`expert_seeding.py:166,233`; `dynamic_graph.py:92-112`), so warm and cold see byte-identical perturbation sequences. Cross-validated: reconstructing "fresh graph + n×update_graph" reproduces every recorded `dijkstra_cost` exactly (audit output below) | **VERIFIED** |
| 8 | 3 unreached 50×50 (1×) cells are disconnected → warm 22/22 solvable | Re-ran `scripts/audit_eval_reachability.py` this audit: exactly 3/25 cells unreachable at 50×50 (seed2024/s2, seed7/s4, seed314159/s0 — the same 3 cells warm missed); "Reconstruction validated … on every cell"; "reach over solvable: 100.0% (22/22)". Bonus: the single unreached 25×25 cell (seed2024/seed518677876_s1, Node_623→Node_50) was independently reconstructed on 2026-07-02: destination node inactive, Dijkstra = inf → warm is also 24/24 solvable at 25×25 | **VERIFIED** |
| 9 | At 4×, perturbation depth scales with iteration count | `run_sweep_50x50.py:911,936` passes `n_iterations` (10 vs 40) into `train_gnn_dqn`, which calls `dyn_graph.update_graph()` once per iteration (`train_gnn_dqn.py:155`); evaluation runs on the post-training graph (`run_sweep_50x50.py:328-330`). So 4× eval graphs are 40-perturbation states, 1× are 10-perturbation states — genuinely different instances | **VERIFIED-STATIC** |
| 10 | Ablation: classical-only, quantum-only, full-pool each reach 100% of solvable 25×25 cells; harness holds all else fixed | Harness: `run_demo_source_ablation.py:101-135` imports `GRID_TEMPLATE`/`TRAIN_CFG` from the headline sweep script and varies **only** `pool=arm` + `pool_pre_seed_k_paths` (Yen off for quantum_only); same seeds, same cells, same `GNNDQN` constructor. Numbers: parsed all 50 log-recorded runs from `runs/demo_source_ablation.log` — classical_only 24/25, quantum_only 24/25, the single miss in each arm being the **known-unsolvable** cell (seed2024, Node_623→Node_50) ⇒ 24/24 = 100% solvable per arm; full-pool = traced sweep warm = 24/24 solvable. **Caveat:** the canonical joined artifacts (`demo_source_ablation_results.json` / `_aggregate.json`) were never written — the pipeline **aborted its join** because the traced sweep's warm costs differ >1% from the published sweep on 14/25 cells (baseline 5; `runs/demo_source_ablation_sanity.json`). Zero strict-reach flips, so the 100%-reach claim is unaffected, but no single canonical file backs the ablation table | **PARTIAL** |

## B. Method / architecture

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 11 | Warm/cold identical except expert seeding | Diffed `_run_cell` in both sweep scripts: identical `GNNDQN(node_in_dim, hidden_dim, [gamma,] seed)`, identical `n_iterations/episodes/grad_steps/batch_size`, identical default lr=1e-4, ε 0.40→0.05, target_update=100, buffer capacities. Differences: `oracles` list, `expert_ratio` (0.40/0.30 vs 0.0), `re_seed_experts_each_iteration`, pre-seed params — all seeding-related. Nuance: realized gradient budgets differ ~0.4% (50×50: warm 8000 vs cold 7960–7972 steps) because cold's empty buffer delays its first gradient step a few episodes; this is a consequence of seeding, not a config asymmetry, and it is recorded per cell in the 4x/1x JSONs (`warm_grad_steps_total`) | **VERIFIED-STATIC** |
| 12 | GraphSAGE encoder + DQN head; test-time = one forward pass, oracle-free | `gnn_dqn.py:50-51` (two `SAGEConv`), `QHead` MLP (`:63-85`); eval path `path_evaluator.evaluate_agent` → `choose_action(…, epsilon=0.0)` → cached-embedding Q-head forward; no oracle imports anywhere in the eval path. (`select_action_with_library` exists but committed sweeps pass `library=None` — `--use-library` was not set.) | **VERIFIED-STATIC** |
| 13 | DQfD: experts in every batch at fixed ratio + large-margin loss | Mixing: `ExpertReplayBuffer.sample()` (`expert_replay_buffer.py:142-177`) draws `round(batch*expert_ratio)` expert transitions per batch (best-effort backfill if a pool is short). Margin loss: `gnn_dqn.py:550-565` — `relu(max Q(s,a≠aE) + margin − Q(s,aE))`, margin 0.8, λ 1.0, expert transitions only | **VERIFIED-STATIC** |
| 14 | Buffer populated by (a) simulated QAOA, (b) noisy stochastic A*, (c) k-shortest-paths | All three exist and are wired: `faithful_qaoa.py` (a), `quantum_inspired_stochastic.py` (b — A* with Gaussian-noise heuristic), Yen's `nx.shortest_simple_paths` inside `discover_all_paths` (`expert_seeding.py:180`) (c). **Caveat:** the full pool also contains a fourth source, deterministic `ClassicalAStar` (`pool.py:69`), and per-iteration inline re-seeding (`train_gnn_dqn.py:137-152`) uses the oracles too. If the paper enumerates exactly three sources, it under-describes the pool | **PARTIAL** |

## C. QAOA oracle

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 15 | ≤20-edge corridor subgraph per query | `faithful_qaoa.py:57` `max_edges_in_subgraph=20`; corridor = union of k=5 shortest paths (`:112-119`), pruned to the 20 most frequent edges (`_prune_edges`) | **VERIFIED-STATIC** |
| 16 | Shortest path as QUBO over edge indicators | `_build_qubo` (`:213-252`): one binary per candidate edge, flow-conservation penalties (Lucas 2014 §6.4), edge costs as linear terms | **VERIFIED-STATIC** |
| 17 | p=2 QAOA, state-vector simulator, ≤~20 qubits, faithful | `p_layers=2` (`pool.py:29` and `run_sweep_50x50.py:159`); `AerSimulator(method="statevector")` + `StatevectorEstimator` (`:81-82`); qubits = #edges ≤ 20; genuine parameterized circuit (H → RZ/CX-RZ-CX cost layers → RX mixers, `:296-320`), COBYLA restarts, measured sampling, bitstring→path decoding. Caveat: on decode failure it falls back to the best classical k-shortest path (`:146-149`) — demos labelled `faithful_qaoa` are those where decoding succeeded or fell back; the fallback path is still recorded under the QAOA provenance name | **VERIFIED-STATIC** (fallback nuance) |
| 18 | QAOA used for 25×25 demo warm-starts; NOT at 50×50 | `demo_agents/manifest.json` records `qaoa_demos` per 25×25 scenario (10/232/8/8/10 QAOA-derived demos); 50×50 entries have no such field. Gating: `faithful_qaoa.py:104` returns `inf` immediately when `len(nodes) > 1000` (2500 at 50×50). Disclosed in `runs/sweep_50x50/REPORT.md`: "QAOA contributed ZERO paths at either [50×50/100×100] scale" | **VERIFIED-STATIC** |
| 19 | Bottleneck = k-shortest-paths subgraph construction above ~1k nodes | The actual gate is the node-count guard at `faithful_qaoa.py:101-105`, whose comment states exactly this reason ("On large graphs K-shortest-paths enumeration is too slow"). Plausible: Yen's on a 2500-node DiGraph per oracle call per iteration is the dominant cost; the QAOA circuit itself stays ≤20 qubits regardless of scale | **VERIFIED-STATIC** |

## D. Environment

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 20 | Four perturbation mechanisms | `dynamic_graph.py:update_graph` (`:68-90`): per-edge deactivation (`deactivate_prob`), edge-weight jitter (±factor on distance and time), peak-traffic window (time ×1.5 for iterations 2–3), node-penalty resampling U(0,5) — plus node deactivation (`node_deactivate_prob`). All four present | **VERIFIED-STATIC** |
| 21 | Graph fixed within a trajectory, perturbed between iterations | Eval rollouts (`path_evaluator.evaluate_agent`, `run_sweep_50x50._eval_dual_budget`, demo `_rollout`) never call `update_graph`. Training perturbs once per iteration, before episodes (`train_gnn_dqn.py:155`). `PathfindingEnv.realtime_perturb` defaults to `False` and no reported-results script sets it `True` (grep: zero hits) | **VERIFIED** (grep + code path) |
| 22 | Generator + seeds behind every result released | In **this working repo**: yes — `DynamicGraph` + `sample_scenarios` are fully deterministic from seeds; outer seeds `[42, 1337, 2024, 7, 314159]` pinned in `run_multi_seed_warm_vs_cold.py:64` and `run_sweep_50x50.py:69`; grid seeds recorded in every sweep JSON. **In the public repo** (`github.com/Amir-Shahriari/demo`): NO — sweep scripts, seed lists, result JSONs, and eval code are not published (only `demo_app/`, minimal `src/qwarm/`, checkpoints). See fix list | **PARTIAL** |

## E. Demo app (launched and exercised this audit)

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 23 | Browser-based, launches and runs | Launched `python -m demo_app.server`; startup completed; `GET /` serves `demo_app/static/index.html`; all API endpoints returned 200 | **VERIFIED** |
| 24 | Select scale, perturbation level, scenario | `GET /cells` returned all 10 evaluated cells across both scales (5× 25×25, 5× 50×50); UI scenario dropdown labels include scale (`index.html:615`); perturbation selector (`index.html:374`) posts `perturb_multiplier` to `/reach`, which rebuilds the graph live for non-1× values (`server.py:673-697`). Tested `perturb_multiplier=2.0`: live rollout returned | **VERIFIED** |
| 25 | Arbitrary source–destination probing with honest failure | `/sandbox` accepts any `src_idx`/`dst_idx` (+ blocked nodes). Tested an OOD pair: warm `reached: false`, cold `reached: true` — reported as-is. At 2× perturbation both agents failed and both were reported failed. UI renders ∞ for failed costs (`index.html:974`) and replaces JSON `Infinity` safely (`:751`) | **VERIFIED** |
| 26 | Warm and cold race on the SAME realised graph, animated step-by-step | One `DynamicGraph` per cell; both rollouts run on it (`server.py:408,426`); paths returned as node-index sequences; UI Play button animates step-wise (`index.html:387`, animation loop) | **VERIFIED** |
| 27 | Panel: reached, steps, cost, ratio vs Dijkstra (same graph), latency | Wire format per agent: `reached, steps, cost, raw_cost, cost_ratio_vs_dijkstra, mean_latency_ms, encode_ms`; Dijkstra computed on the identical graph object with the identical cost formula (`server.py:123-163,400`). Confirmed in live responses | **VERIFIED** |
| 28 | Cost ratio ALWAYS displayed next to reach indicator | Ratio columns adjacent to reach badges in both the scenario table and dropdown labels (`index.html:453-454,614-615,699`); UI text: "Cost ratio is always real regardless of outcome" (`:494`) | **VERIFIED** |
| 29 | Oracle-source mode at 25×25 only | `server.py:522` gates loading on `scale_key == "25x25"`. Live: all three arms returned 200 on `25x25_s1` (full_pool ratio 14.32×, classical_only 1.97×, quantum_only 27.78×); `50x50_s1` returned **404**. Same cold baseline + same graph reused for all arms (`server.py:544-571`) | **VERIFIED** |
| 30 | Demo uses the SAME inference code path as the paper's numbers | Shared: the model forward path — `GNNDQN.encode` + `choose_action(ε=0)` from `qwarm.agents.gnn_dqn`, and `DynamicGraph`/`dynamic_graph_to_pyg` — identical classes to the sweeps. NOT shared: the demo re-implements the greedy rollout loop and Dijkstra inside `server.py` (`_rollout`, `_dijkstra`) instead of importing `qwarm.eval.path_evaluator.evaluate_agent` / `qwarm.eval.metrics._dijkstra_cost`. The logic is line-for-line equivalent (same valid-action rule, same cost formula, same visited-set greedy), and demo `max_steps=500` vs sweep 300 only extends the budget — but strictly the app carries a **parallel implementation** of the evaluation harness. Also note: the demo's displayed per-scenario numbers come from demo-retrained per-scenario agents (see #31), not from the paper's sweep cells | **PARTIAL** |
| 31 | Checkpoints for all reported conditions present and loadable | Present + loaded at startup: 25×25 warm/cold s0–s4, 50×50 warm/cold s0–s4 (`demo_agents/`), all 50 ablation-arm checkpoints (classical_only + quantum_only × 25 cells, `runs/traces_25x25/*/arm/agent.pt`). **Missing:** (a) the actual sweep agents behind the headline tables were never checkpointed (`run_multi_seed_warm_vs_cold.py` and `run_sweep_50x50.py` save no weights); the demo agents are *separately trained* per-scenario agents whose ratios (e.g. s1 warm 14.32×) differ from the sweep's seed-42 rows (3.50×); (b) no 50×50 **4×-tier** checkpoints exist anywhere. If the paper says checkpoints for "all reported conditions" are included, that is not true for 1×/4× sweep agents | **PARTIAL** |
| 32 | Config files reproducing every number, hyperparameters match | 100×100: `configs/default.yaml`. 25×25 and 50×50: configs are pinned **inside the scripts** (`GRID_TEMPLATE`/`TRAIN_CFG` in `run_multi_seed_warm_vs_cold.py:47-63`, `GRID_CFG`/`TRAIN_CFG` in `run_sweep_50x50.py:73-92`), not in YAML files. Bit-exact reproduction is **not guaranteed**: the repo's own `runs_rerun/REPRODUCTION_REPORT.md` documents 5/25 warm cells changing cost on rerun (reach outcomes stable), and the ablation sanity run found 14/25 traced-vs-published cost diffs. Reach/win/ratio-level claims reproduce; per-cell costs drift | **PARTIAL** |
| 33 | Public repo at github.com/Amir-Shahriari/demo | Both this working repo and the published staging repo have `origin = https://github.com/Amir-Shahriari/demo.git`; pushed commit `63bba76e` is live. URL matches. (But see #22/#32: the public repo contains only the demo, not the evaluation pipeline.) | **VERIFIED** |

## F. Negative / scope claims

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 34 | No claim of beating Dijkstra | Root `README.md`, public-repo README, and the UI make no such claim; `benchmarks/results/main_ladder.csv` explicitly labels GNN routes "APPROXIMATE — routes are ~Nx Dijkstra cost"; UI shows the ratio on every result. **One stale doc:** `demo_app/README.md` ("Booth Operator Guide") describes a "Fleet Tab" with a "138× speedup" walkthrough — the current app has no fleet tab (endpoints: reach/oracle_reach/sandbox only). The 138× number itself is backed (`fleet_workload.csv`, verify gate PASS) and is throughput-vs-A*, not quality, but the stale guide could mislead a reviewer at the booth | **VERIFIED** (with stale-doc flag) |
| 35 | Within-trajectory perturbation not in reported results | The capability exists (`PathfindingEnv.realtime_perturb`, `server_/_apply_realtime_perturbation`) but defaults to `False`; no sweep/demo script sets it `True` (repo-wide grep: 0 hits in `scripts/`, `src/`, `demo/`, `demo_app/`). V3 realtime experiments live in separate scripts/artifacts not feeding claims 1–10 | **VERIFIED-STATIC** |
| 36 | 100×100 not part of demo claims | 100×100 artifacts exist (`configs/default.yaml`, `runs/sweep_v1_on_100x100.json` — warm 24% there) but none of the audited claim numbers derive from them. Note the reachability audit shows at 100×100 warm reaches only 6/22 solvable cells — the "reaches every solvable cell" wording is safe **only** because the paper scopes it to 25×25/50×50 | **VERIFIED** |

---

## Prioritized fix list

1. **(High — reproducibility of the paper's own pointer)** The public repo at `github.com/Amir-Shahriari/demo` does not contain the sweep scripts, seed lists, result JSONs (`sweep_phase3_final.json`, `sweep_50x50/*.json`), `verify_demo_claims.py`, or `qwarm.eval`. Any paper sentence implying the released repo reproduces or backs the reported numbers (claims 1–10, 22, 32) is currently only true of the private working tree. Either push `scripts/`, `configs/`, the three canonical sweep JSONs, the ablation artifacts, and `verify_demo_claims.py` to the public repo, or scope the paper's repo sentence to "the live demo" only.

2. **(High — claim 31)** No checkpoints exist for the headline sweep agents (either tier) or the 50×50 4× tier; demo checkpoints are separately retrained per-scenario agents with different per-cell numbers. If the paper says trained checkpoints for "all reported conditions" are released, reword to "checkpoints for every demo scenario and all three oracle-source arms" — or re-run the sweeps with weight saving.

3. **(Medium — claim 10)** The ablation has no canonical aggregate artifact: the join was aborted by the repo's own sanity gate (14/25 traced-vs-published warm-cost diffs > the documented 5/25 baseline; zero reach flips). Re-run `run_demo_source_ablation.py --no-train --force-join` (documenting the cost-drift rationale) so `demo_source_ablation_aggregate.json` exists, or cite the per-arm reach numbers to the training log + per-cell checkpoints explicitly.

4. **(Medium — claim 30)** `demo_app/server.py` re-implements the rollout loop and Dijkstra rather than importing `qwarm.eval.path_evaluator` / `qwarm.eval.metrics`. If the paper literally says "no number in this paper comes from code separate from what the demonstration runs," either refactor the app to import the shared evaluator or soften to "the demo runs the same model inference code (`GNNDQN.choose_action`) and environment as the reported experiments."

5. **(Medium — claim 14)** The full warm pool contains a fourth demonstration source — deterministic `ClassicalAStar` — beyond the three the paper lists (QAOA, noisy stochastic A*, k-shortest-paths). Add it to the pool description (it also matters for the ablation framing, since `classical_only` = A* + Yen).

6. **(Low — claim 32)** 25×25 and 50×50 hyperparameters are pinned in scripts, not config files; and per-cell costs are documented to drift on rerun (5/25 baseline). If the paper says "configs reproduce every reported number," qualify: reach/win-rate/aggregate-ratio reproduce; per-cell costs vary within a documented envelope.

7. **(Low — claim 17)** QAOA decode failures silently fall back to the best classical k-shortest path while retaining the `faithful_qaoa` provenance label. If the paper counts "QAOA-derived demonstrations" (e.g. the manifest's `qaoa_demos`), a one-line disclosure of the fallback is advisable.

8. **(Low — housekeeping)** `demo_app/README.md` (booth guide) describes a Fleet Tab that the current app does not have, and the `/oracle_reach` docstring says oracle mode excludes s0 while it is actually served for all five 25×25 cells. Update both before a reviewer follows them.

9. **(Low — claim 11 wording)** If the paper says "identical training budget," note the realized gradient-step counts differ by ~0.4% (cold's buffer fill delay), recorded per cell in the 50×50 JSONs. "Identical training configuration and episode budget" is unimpeachable.

---

## What was verified by re-execution vs. inspection

**Re-executed this audit:** `verify_demo_claims.py` (all 17 internal checks PASS); recomputation of every Section-A statistic from the three sweep JSONs; `scripts/audit_eval_reachability.py` (75-cell Dijkstra reconstruction, validated against recorded costs); independent Dijkstra reconstruction of the unreached 25×25 cell; ablation per-cell outcomes parsed from the full 50-run training log; demo server launched and all endpoints exercised live (`/cells`, `/reach` at 1× and 2×, `/oracle_reach` ×3 arms + 50×50 rejection, `/sandbox` OOD pair + blocked nodes).

**Inspection only:** training-loop/loss/buffer code paths (11–14), QAOA implementation (15–17, 19), env mechanisms (20), scenario sampler (7, 22). Full sweep retraining was not re-run (≈ days of GPU time); per-cell cost drift on rerun is documented in-repo at 5/25 cells.

---

# Round 2 — thesis-derived additions

Audit date: 2026-07-03. Verified against `runs/` artifacts of the working repo,
recomputing statistics from raw rows/traces wherever feasible.

**Disclosure / remediation:** Round 1's re-run of `scripts/audit_eval_reachability.py`
rewrote `runs/eval_reachability_audit.json` with only the 75 base sweep records,
dropping the 15 `tier="4x_long_train"` records that `audit_eval_reachability_longtrain.py`
appends. That script was re-run this round; the file now holds all 90 records again,
and the re-run independently re-verified claim 1e below.

## Claim Set 1 — Cold-4x compute control (100×100)

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1a | Warm-4x 10/15, cold-4x 1/15 | Recomputed from raw rows: `v1_long_train_subset_results.json` warm_strict = 10/15; `cold_4x_control_results.json` cold_strict = 1/15 (same at 1000-step budget). Aggregate agrees (`cold_4x_control_aggregate.json .budget_300`) | **VERIFIED** |
| 1b | Discordant pairs 9 warm / 0 cold | Recomputed 2x2 by pairing on (seed, scenario_id), all 15 keys match: both=1, warm-only=**9**, cold-only=**0**, neither=5. Matches stored `contingency_2x2` | **VERIFIED** |
| 1c | McNemar p-value provenance | **Artifact stores** `mcnemar_warm_vs_cold_p = 0.007660761135179439` at both budgets. **Variant used:** continuity-corrected chi-square McNemar — chi2 = (abs(9-0)-1)^2/9 = 64/9 = 7.111, p = P(chi2_1 > 7.111) = 0.0076607611 (my recomputation matches to full precision; same formula as `_mcnemar_p` in `run_sweep_50x50.py:490-496`). **Exact binomial McNemar** (my recomputation): p = 2*(1/2)^9 = **0.00390625**. Thesis "0.0077" and "0.008" are both roundings of the artifact's CC-chi2 value — internally consistent, but the paper must (i) pick one rounding and (ii) name the test. Note: with b+c = 9 discordant pairs, the exact binomial test is the textbook-recommended variant; it is *more* significant (0.0039), so the CC-chi2 number is the conservative choice — safe, but should be labelled "McNemar with continuity correction" | **VERIFIED** (with labelling requirement) |
| 1d | Identical at 300- and 1000-step budgets | Recomputed per-cell: `cold_strict` and `cold_strict_1000` produce the identical 2x2 (both=1, w=9, c=0, n=5); aggregate's two budget blocks are byte-identical. Caveat stored in the artifact itself: `"warm_strict budget is not recorded in the subset JSON"` — the invariance is strictly a property of the **cold** arm's evaluations; warm 10/15 comes from a single recorded budget | **VERIFIED** (cold-side; warm has one budget on record) |
| 1e | All 15 cells 100×100, solvable at the iteration-40 eval state | All 30 raw rows carry grid 100×100 (recomputed: 1 distinct grid dict), `compute_multiplier: 4`. Re-ran `audit_eval_reachability_longtrain.py`: for **all 15 cells** the recorded `dijkstra_cost` matches the reconstructed iteration-40 state exactly (iter-5: 0 matches, iter-10: 0, iter-40: 15) and **15/15 are reachable** at that state; none of the 5 warm-4x failures is an unreachable cell. Records now in `eval_reachability_audit.json` (tier=`4x_long_train`) | **VERIFIED** (re-executed) |
| 1f | Cold's single success = cold's unique 1x reach | Cold-4x success = (seed 7, `seed2029167941_s3`). In `sweep_v1_on_100x100.json` that is the **only** cell with `cold_strict=true` at 1x — and there cold was the unique reacher (warm failed it) | **VERIFIED** |

## Claim Set 2 — Sample efficiency (was [VERIFY]-tagged)

Recomputed **from raw traces** (`runs/traces_25x25/<cell>/{warm,cold}/episodes.jsonl`,
`reached_goal` flags, 25-episode trailing window, full windows only, 500-episode budget),
not from summary fields.

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 2a/2b | 50% threshold: warm 17/24, cold 1/24; warm median 351, Q1 272; 7 warm cells never cross | Raw recomputation: warm crossed = **17/24**, never = **7**, median (never = +inf) = **351.0**, lower quartile = **272.0**; cold crossed = **1/24**. Per-cell values match the stored `sample_efficiency` block in `learning_curves_25x25.json` **exactly** (0 mismatches at threshold 0.5) | **VERIFIED** |
| 2c | 80% threshold: warm 10/24, cold 1/24 | Raw recomputation: warm **10/24**, cold **1/24**. Note: at 0.8 the stored per-cell episode numbers correspond to a >=-comparison (window mean >= 0.8, i.e. >=20/25 goals — floating-point in the rolling mean makes the script's `>` behave as `>=`); with a strict >0.8 (>=21/25) the counts are unchanged but individual crossing episodes shift by 1–42. Headline counts are robust to the comparator | **VERIFIED** |
| 2d | Excluded cell = seed2024/seed518677876_s1; denominator 24 | `learning_curves_25x25.json .sample_efficiency.excluded_cells = ["seed2024_seed518677876_s1"]`; 25 trace dirs − 1 excluded = 24 = n_cells in every stored block; matches the reachability audit (that cell is the unique unreachable 25×25 cell, destination inactive — re-verified by reconstruction on 2026-07-02) | **VERIFIED** |
| 2e | Report corrections if any | None needed — every number as claimed | — |

## Claim Set 3 — Demonstration diversity

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 3a | Classical-only 33.5 unique paths/cell; quantum-only 4.8 | The numbers are correct, **but not from the cited source**. `demo_source_ablation_partial.json` holds only 9 rows (5 classical, 4 quantum) giving means **35.60 / 5.25**. The 33.5/4.8 figures are the means of `n_unique_paths` over the per-cell `runs/traces_25x25/<cell>/<arm>/seeding_diversity.json` files restricted to the **24 solvable cells**: classical_only = 33.458 → **33.5**, quantum_only = 4.792 → **4.8** (all 25 cells: 33.24/4.72; full-pool warm, same 24 cells: 33.54) | **VERIFIED with source correction** |
| 3b | Sample size / wording | The paper should cite the trace-root `seeding_diversity.json` files (25 per arm on disk, all present), state "mean unique demonstration paths per cell over the 24 solvable cells", and **not** cite `demo_source_ablation_partial.json`, which cannot reproduce these means | **MISMATCH in cited source** (numbers fine) |

## Claim Set 4 — Within-trajectory robustness

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 4a | Condition A reaches 6/6 at Delta in {inf, 50, 30, 15}; survival ratio 1.00 | `v3_realtime_25x25_aggregate.json`: A.reach_count = 6 (n_cells = 6) at all four frequency keys => survival ratio 6/6 / 6/6 = 1.00 at every Delta | **VERIFIED-STATIC** |
| 4b | Condition A = static-trained; "never exposed to mid-episode perturbation in training" literally true | `run_v3_realtime_eval.py:3-4` — "Conditions (all use STATIC-trained V1 agent): A: pure GNN (no library)"; loads `runs/agents_v1_realtime_v2/static_seed*_scen*.pt` (`:47-48`). The checkpoint files themselves embed `"kind": "static"` and `training_config.realtime_perturb: False` (inspected `static_seed42_scen0.pt`) — the wording is literally true of the checkpoints in this artifact. (The same dir also holds `realtime_*` checkpoints, but condition A never loads them.) | **VERIFIED** |

## Claim Set 5 — Fleet benchmark

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 5a | 999 queries, 100×100, 5 repeats, A* 17.49 s, GNN 0.126±0.063 s, 138.5×, serial A* | `runs/fleet_1779277545_seed42/fleet_results.json`: n_queries 999 (1000 sampled, 1 self-pair dropped), astar_total_s 17.4894, gnn_total_s 0.12629 ± 0.06325, throughput_ratio 138.49, n_repeats 5. A* is a plain sequential Python loop over queries, one full search each (`fleet_benchmark.py:52-56`) — single-threaded/serial. Two caveats: (i) grid size is **not recorded in the artifact**; 100×100 rests on the script default `--grid-size 100` (`run_fleet_benchmark.py:30`) and the booth guide's description; (ii) the **5 repeats apply to the GNN batch only** — A* is "timed once — deterministic" (`fleet_benchmark.py:52`). If the sentence reads "5 repeats each", reword to "GNN timed over 5 repeats; A* timed once" | **VERIFIED-STATIC** (two wording caveats) |

## Claim Set 6 — Repro sentence vs public repo

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 6a | "The live system and its trained demonstration checkpoints are available at [URL]" is fully true; public README doesn't overclaim | Fetched `origin/main` (now at `0829336a`, two README-only commits after the initial push — attribution line trimmed and a UI screenshot added). Repo contains the complete live system (`demo_app/`, minimal `src/qwarm/`, `pyproject.toml`) and **all 30 checkpoints the demo loads** (20 warm/cold + 10 oracle-arm `.pt` + `manifest.json`); a fresh-venv CPU install + full endpoint smoke test passed at publish time. The public README describes install/run/usage only — no sweep numbers, no reproduction claims | **VERIFIED** |
| 6b | Files needed for the stronger sentence ("configuration files that reproduce every number") | Would require pushing: **(1) sweep drivers + pinned configs** — `scripts/run_multi_seed_warm_vs_cold.py`, `scripts/run_sweep_50x50.py`, `configs/default.yaml`, `scripts/cell_watchdog.py`; **(2) missing qwarm modules** the drivers import — `src/qwarm/eval/` (metrics, path_evaluator, scenario_sampler, statistics), `src/qwarm/training/` (train_gnn_dqn, expert_seeding), `src/qwarm/oracles/` (classical_astar, quantum_inspired_stochastic, faithful_qaoa, classical_dijkstra, pool, _cost), `src/qwarm/replay/expert_library.py`; **(3) canonical result artifacts + verifier** — `verify_demo_claims.py`, `runs/sweep_phase3_final.json`, `runs/sweep_50x50/sweep_v1_50x50_{1x,4x}.json`, `runs/sweep_v1_on_100x100.json`, `runs/eval_reachability_audit.json` (90-record version), `runs/cold_4x_control_{results,aggregate}.json`, `runs/v1_long_train_subset_results.json` + `_aggregate_15cell.json`, `runs/learning_curves_25x25.json`, per-cell `seeding_diversity.json` files (or a consolidated diversity JSON), `runs/v3_realtime_25x25_aggregate.json`, `runs/fleet_1779277545_seed42/fleet_results.json`, `benchmarks/results/*`; **(4) analysis scripts behind derived stats** — `audit_eval_reachability.py`, `audit_eval_reachability_longtrain.py`, `compute_sample_efficiency.py`, `run_fleet_benchmark.py`, `run_v3_realtime_eval.py`, `run_demo_source_ablation.py`, `reanalyze_stats.py`; **(5) dependency additions** to `pyproject.toml` — scipy, networkx, pandas, pyyaml (+ qiskit/qiskit-aer extra for the QAOA arm). Even then, note bit-exact per-cell cost reproduction is not guaranteed (documented 5/25 rerun drift); "reproduce every number" is safest phrased as "reproduce every aggregate statistic" | **CANNOT-VERIFY as currently published** (gap list above) |

## Go / no-go for the paper edits

**Safe to ship as written:**
- Cold-4x control: 10/15 vs 1/15, discordant 9–0, identical at both cold budgets, all 15 cells solvable at the iteration-40 state, cold's lone success = its unique 1x reach (1a, 1b, 1d, 1e, 1f).
- Sample efficiency, all numbers: 17/24 vs 1/24 at 50%, median 351, Q1 272, 7 never; 10/24 vs 1/24 at 80%; excluded cell and denominator 24 (2a–2d). The [VERIFY] tag can be removed.
- Within-trajectory robustness: condition A 6/6 at every Delta, survival 1.00; "never exposed to mid-episode perturbation in training" is literally true of the checkpoints (4a, 4b).
- Reworded repro sentence ("live system and its trained demonstration checkpoints are available at [URL]") (6a).

**Ship after a small correction:**
- McNemar (1c): keep 0.0077 (or 0.008 — pick ONE) and label it "McNemar test with continuity correction"; or switch to the exact binomial McNemar and report p = 0.0039. Do not leave two roundings in different places.
- Diversity (3a/3b): keep 33.5 / 4.8 but cite the per-cell `seeding_diversity.json` trace artifacts and say "mean per cell over the 24 solvable cells" — the currently cited `demo_source_ablation_partial.json` cannot produce these numbers.
- Fleet (5a), if kept: numbers are right; avoid implying A* was repeated 5 times (repeats are GNN-only) and note grid size comes from the run config, not the artifact.

**Drop or do not strengthen:**
- Do not revert to "configuration files that reproduce every number are available at [URL]" unless the 6b file list is pushed; and even then, phrase as reproducing aggregate statistics, not bit-exact per-cell costs.
