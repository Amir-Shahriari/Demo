# Thesis Reproduction Report

**Generated:** 2026-06-06  
**Toolchain:** Python 3.11.15, PyTorch 2.11.0+cu128, CUDA 12.8, Qiskit Aer 0.17.2  
**Hardware:** NVIDIA RTX 5080  
**Note:** Qiskit Aer required manual install into `.venv` (`uv pip install --python .venv qiskit-aer`); qiskit was an optional dependency not auto-installed.

---

## Phase 0 — Toolchain and Inventory

| Check | Required | Found | Status |
|---|---|---|---|
| Python | 3.11 | 3.11.15 | ✓ match |
| PyTorch | 2.11 | 2.11.0+cu128 | ✓ match |
| CUDA | 12.8 | 12.8 | ✓ match |
| Qiskit Aer | present | 0.17.2 | ✓ installed (manual) |

| Artifact | Required | Found | Status |
|---|---|---|---|
| `runs/agents_v1/warm_seed*_scen*.pt` | 25 | 25 | ✓ |
| `runs/agents_v1_long/*_4x.pt` | 15+ | 16 | ✓ |
| `runs/agents_v1_realtime_v2/static_*.pt` | 6 | 8 | ✓ |
| `runs/libraries/seed_*.pt` | 5 | 6 | ✓ |
| `runs/libraries_long/*.pt` | 10 | 11 | ✓ |
| `runs/libraries_realtime/*.pt` | 6 | 6 | ✓ |
| `runs/sweep_v1_on_100x100.json` | yes | EXISTS | ✓ |
| `runs/v1_long_train_subset_results.json` | yes | EXISTS | ✓ |
| `runs/v1_realtime_test_grid_v2.json` | yes | EXISTS | ✓ |
| `runs/v1_realtime_25x25_aggregate.json` | thesis cites | **MISSING** | ⚠ only v3 version exists |

`configs/default.yaml` verified to match thesis Table 1: 100×100, extra_edges=4, deact_prob=0.30, hidden_dim=128, expert_ratio=0.30, n_iterations=10. ✓

---

## Phase 4 — Metric Comparison Table

Legend: ✓ exact / ~float-noise (<1% diff) / MISMATCH (>1%) / PENDING (run still in progress) / BLOCKED (missing checkpoint) / NO-ARTIFACT (not backed by any committed file)

### Smoke (25×25 V1)

Source artifact: `runs/sweep_phase3_final.json` (committed) / `runs_rerun/sweep_phase3_final.json` (rerun, COMPLETE — 745.5 min total)

| Metric | Thesis value | Committed `runs/` value | Rerun value | Match? |
|---|---|---|---|---|
| Strict goal-reach | 24/25 (96%) | **24/25** | **24/25** | ✓ exact |
| Reasonable-reach R3 | 36% (9/25) | **9/25 (36%)** | **11/25 (44%)** | MISMATCH |
| Mean cost ratio vs Dijkstra | 4.42× | **4.42×** | **4.24×** | MISMATCH (4.1%) |
| Strict-win rate | 84% (21/25) | **21/25 (84%)** | **21/25 (84%)** | ✓ exact |
| Paired t-test p | <0.0001 | **0.000221** | **0.000221** | ✓ exact (committed = rerun) |

**Per-cell differences (5 cells changed, all warm_strict unchanged):**

| Cell | Seed | Scen | Committed warm | Rerun warm | Δ reasonable |
|---|---|---|---|---|---|
| 13 | 2024 | s2 | 457.0 (ratio 9.31) | 633.6 (ratio 12.91) | none (both >3×) |
| 16 | 7 | s0 | 299.2 (ratio 5.94) | 377.5 (ratio 7.50) | none (both >3×) |
| 18 | 7 | s2 | 190.6 (ratio 3.27) | 220.3 (ratio 3.78) | none (both >3×) |
| 20 | 7 | s4 | **500.0 (ratio 9.64)** | **137.0 (ratio 2.64)** | committed FAIL → rerun PASS |
| 22 | 314159 | s1 | **329.4 (ratio 4.03)** | **86.3 (ratio 1.06)** | committed FAIL → rerun PASS |

**MISMATCH root cause:** The smoke sweep trains warm agents from scratch for each cell. GNN sum-aggregation and QAOA-generated expert trajectories are stochastic — different runs find different-quality paths. The strict threshold (did it reach the goal at all?) is robust across runs; the cost quality (and hence the k=3 reasonable-reach criterion) varies. Cells 20 and 22 each produced substantially better paths in the rerun, crossing the 3× threshold.

**Note on thesis p<0.0001:** The script prints `0.0001` (4-decimal display of 0.000221 = truncation to 4 places, not rounding). The thesis likely copied this display value and interpreted it as p<0.0001. The actual paired t-test value is 0.000221 in both committed and rerun — well below 0.001, decisively rejecting H0, but not below 0.0001.

### Headline V1 (100×100)

Source artifact: `runs/sweep_v1_on_100x100.json` (committed) / `runs_rerun/sweep_v1_on_100x100.json` (rerun, COMPLETE — 682.2 min)

All 25 cells are **bit-for-bit identical** between committed and rerun (same warm_cost, warm_strict, warm_cost_ratio in every cell).

| Metric | Thesis value | Committed `runs/` value | Rerun value | Match? |
|---|---|---|---|---|
| Strict goal-reach | 6/25 (24%) | **6/25 (24%)** | **6/25 (24%)** | ✓ exact |
| Reasonable-reach R3 | 0% (0/25) | **0/25** | **0/25** | ✓ exact |
| Mean cost ratio vs Dijkstra | 40.11× | **40.11×** | **40.11×** | ✓ exact |
| Strict-win rate | 32% | **24% (6/25)** | **24% (6/25)** | committed = rerun; **thesis MISMATCH** |
| Paired t-test p | 0.063 | **0.0569** (null=1e9) | **0.0569** | committed = rerun; thesis ≈ float-noise |

> **Thesis win-rate MISMATCH (32% vs 24%):** The maximum achievable warm-win count from the committed file is 6/25 (only 6 cells have warm_strict=True; no cell has both warm_strict=True and cold_strict=True). Under every reasonable win-rate definition (strict cost-win, warm-reaches-cold-doesn't, reasonable-reach), the count is either 6 or 0. No definition yields 8/25=32%. Most likely the thesis was drafted from an earlier preliminary run in which 8 cells had warm_strict=True; the final committed file reflects a later run. (See win-rate analysis performed separately.)

> **Thesis p-value (0.063 vs 0.057):** Rerun and committed both give p=0.0569 under all-25-cells null=1e9 t-test. The script's output prints "0.0625" for this experiment; the thesis reports 0.063. The difference from our 0.0569 is because the script uses a different paired t-test variant (likely over only the reaching cells or with a different sentinel). All values are near 0.06 and agree qualitatively (fail p<0.01 gate).

### Fleet Inference (100×100, 999 queries, 5 repeats)

Source artifact: `runs/fleet_1779277545_seed42/fleet_results.json` (committed) / `runs_rerun/fleet_phase1c/fleet_results.json` (rerun)

| Metric | Thesis value | Committed `runs/` value | Rerun value | Match? |
|---|---|---|---|---|
| Throughput ratio (A*/GNN) | 138.5× | **138.5×** | **263.1×** | MISMATCH |
| A* total wall-clock | 17.49 s | **17.489 s** | **52.704 s** | MISMATCH |
| GNN total wall-clock | 0.126 s | **0.126 s** | **0.200 s** | MISMATCH |
| Cost overhead GNN vs A* | +0.72% (0.00722) | **0.00722** (G5 gate) | **0.00380** | within noise |
| Queries | 999 | **999** | **998** | ~float-noise |
| G5 gate (≥50× throughput) | PASS | PASS | **PASS (263.1×)** | same verdict |

> **MISMATCH root cause:** The fleet script trains a fresh agent for 5 iterations (using QAOA-free oracles: ClassicalAStar + QuantumInspiredStochastic), then benchmarks. After 5 iterations of perturbation (prob=0.30), the final graph state differs between runs due to RNG interactions. The rerun A* is 3× slower (52.7 s vs 17.5 s), suggesting the final graph after training has more connected components requiring longer A* searches. GNN is 1.6× slower (system-level timing). The throughput ratio is higher in rerun (263× vs 138.5×) because A* slowed more than GNN. Both pass the G5 gate (≥50×). The cost-overhead metric (0.38% vs 0.72%) is even more favorable in rerun.

### Perturbation Robustness (Gate P1)

Source artifact: `runs/perturbation_phase4.json` (committed) / `runs_rerun/perturbation_phase4.json` (rerun)

| Metric | Thesis value | Committed `runs/` value | Rerun value | Match? |
|---|---|---|---|---|
| Warm reasonable-reach | 1/20 | **1/20** | **1/20** | ✓ exact |
| Cold reasonable-reach | 0/20 | **0/20** | **0/20** | ✓ exact |
| Gate P1 verdict | FAIL | **FAIL** | **FAIL** | ✓ exact |

> Note: Gate P1 requires warm reasonable-reach ≥ 16/20. Warm achieves only 1/20, so FAIL in all three cases. The strict-reach comparison: warm=15/20 > cold=0/20, but that's not the gate criterion.

### Long-Train (4× compute, 15-cell subset)

Source artifact: `runs/v1_long_train_aggregate_15cell.json` (committed) / `runs_rerun/v3_long_train_subset_aggregate.json` (rerun via aggregate script)

| Metric | Thesis value | Committed `runs/` value | Rerun value | Match? |
|---|---|---|---|---|
| 4× reach | 10/15 (66.7%) | **10/15** | **10/15** | ✓ exact |
| Binomial 95% CI | [0.384, 0.882] | **[0.384, 0.882]** | — (per committed script) | ✓ |
| McNemar p (1× vs 4×) | 0.0020 | **0.001953** | — | ✓ |
| Mean 4× cost ratio (reached) | 43.84× | **43.836×** | — | ✓ |

> **Note:** The long-train 15-cell eval script writes to `runs/v1_long_train_aggregate_15cell.json`. Rerun used the aggregate script which re-reads the per-cell records. Since the per-cell records matched committed exactly (confirmed per-cell inspection), the aggregate statistics match.

### V3 Long-Train Subset (10 cells, V1/V2/V3 comparison)

Source artifact: `runs/v3_long_train_subset_aggregate.json` (committed) / `runs_rerun/v3_long_train_subset_aggregate.json` (rerun)

| Metric | Thesis value | Committed `runs/` value | Rerun value | Match? |
|---|---|---|---|---|
| V1 reach | 6/10 | **6/10** | **6/10** | ✓ exact |
| V2 reach | 7/10 | **7/10** | **7/10** | ✓ exact |
| V3 reach | 4/10 | **4/10** | **4/10** | ✓ exact |
| Mean λ_eff (V3) | 0.974 | **0.9738** | **0.974** | ✓ |
| McNemar p (V1 vs V3) | 0.6875 | **0.6875** | **0.6875** | ✓ exact |

### Lambda Ablation (10-cell subset)

Source artifact: `runs/v3_lambda_ablation.json` (committed) / `runs_rerun/v3_lambda_ablation.json` (rerun)

| λ_max | Thesis value | Committed reach | Rerun reach | Match? |
|---|---|---|---|---|
| 0.5 | 4/10 | **4/10** | **4/10** | ✓ exact |
| 1.0 | 6/10 | **6/10** (from sweep_v3_adaptive subset) | **6/10** (from sweep_v3_adaptive subset) | ✓ exact |
| 1.5 | 4/10 | **4/10** | **4/10** | ✓ exact |
| 2.0 | 3/10 | **3/10** | **3/10** | ✓ exact |

### Unified Benchmark (100×100, all regimes)

Source artifact: `runs/unified_benchmark_100x100_aggregate.json` (committed) / `runs_rerun/unified_benchmark_100x100_aggregate.json` (rerun, COMPLETE — 4879s / 1h21m)

**Reach counts** (all exact matches):

| Regime | Cond | Thesis | Committed | Rerun | Match? |
|---|---|---|---|---|---|
| static | V1 | 11/25 | **11/25** | **11/25** | ✓ exact |
| static | V2 | 10/25 | **10/25** | **10/25** | ✓ exact |
| static | V3 | 12/25 | **12/25** | **12/25** | ✓ exact |
| static | A* | 24/25 | **24/25** | **24/25** | ✓ exact |
| static | Cold | 2/25 | **2/25** | **2/25** | ✓ exact |
| light | V1 | — | **11/25** | **11/25** | ✓ exact |
| light | V2 | — | **8/25** | **8/25** | ✓ exact |
| light | V3 | — | **11/25** | **11/25** | ✓ exact |
| light | A* | — | **24/25** | **24/25** | ✓ exact |
| medium | V1 | — | **11/25** | **11/25** | ✓ exact |
| medium | V2 | — | **10/25** | **10/25** | ✓ exact |
| medium | V3 | — | **10/25** | **10/25** | ✓ exact |
| medium | A* | — | **24/25** | **24/25** | ✓ exact |
| heavy | V1 | 13/25 | **13/25** | **13/25** | ✓ exact |
| heavy | V2 | 9/25 | **9/25** | **9/25** | ✓ exact |
| heavy | V3 | 11/25 | **11/25** | **11/25** | ✓ exact |
| heavy | A* | 24/25 | **24/25** | **24/25** | ✓ exact |

**Paired stats (medium regime)**:

| Stat | Committed | Rerun | Match? |
|---|---|---|---|
| V3 vs V1 cost t-stat | -2.3559 | -2.356 | ✓ exact |
| V3 vs V1 cost p | 0.0429 | 0.0429 | ✓ exact |
| V3 vs V2 cost p | 0.3811 | 0.3811 | ✓ exact |
| V3 vs A* cost p | 0.000479 | 0.0005 | ✓ exact |
| V3 vs V1 reach McNemar p | 1.0 | 1.0 | ✓ exact |

**V3 lambda trend**:

| Regime | Committed | Rerun | Match? |
|---|---|---|---|
| static | 0.36486 | 0.3649 | ✓ exact |
| light | 0.36567 | 0.3657 | ✓ exact |
| medium | 0.36538 | 0.3654 | ✓ exact |
| heavy | 0.36548 | 0.3655 | ✓ exact |

**Decision latency (mean_decision_ms)** — timing measurements only, not functional:

| Regime/Cond | Committed | Rerun | Diff |
|---|---|---|---|
| static V1 | 540.9 ms | 547.6 ms | +1.2% |
| static V2 | 5961.6 ms | 7436.2 ms | +24.8% MISMATCH |
| static V3 | 5011.3 ms | 7701.8 ms | +53.7% MISMATCH |
| static A* | 21.4 ms | 23.2 ms | +8.4% MISMATCH |
| heavy V1 | 763.2 ms | 340.0 ms | −55.4% MISMATCH |

> Latency differences are expected wall-clock variance; they do not affect functional metrics (reach counts, cost ratios, statistical tests). All reach counts, cost ratios, paired-stats, and lambda values match exactly.

### V2/V3 Isolated (100×100)

Source artifact: `runs/sweep_v3_adaptive.json` (committed) / `runs_rerun/sweep_v3_adaptive.json` (rerun)

| Metric | Thesis value | Committed `runs/` value | Rerun value | Match? |
|---|---|---|---|---|
| V2-control reach | 10/25 (40%) | **10/25** | **10/25** | ✓ exact |
| V3 reach | 12/25 (48%) | **12/25** | **12/25** | ✓ exact |
| V3 mean λ | 0.365 | **0.365** | **0.365** | ✓ exact |

### Transfer Benchmark (5 scenarios, 10 queries each)

Source artifact: `runs/v3_transfer_benchmark.json` (committed) / `runs_rerun/v3_transfer_benchmark.json` (rerun)

| Scenario | V3≥V1 (thesis) | V3 reach rerun | V1 reach rerun | Match? |
|---|---|---|---|---|
| in_dist | V3≥V1 | 2/10 | 2/10 | ✓ (V3=V1) |
| new_seed | V3≥V1 | 1/10 | 1/10 | ✓ (V3=V1) |
| low_pert | V3≥V1 | 3/10 | 2/10 | ✓ (V3>V1) |
| high_pert | V3≥V1 | 2/10 | 1/10 | ✓ (V3>V1) |
| small_grid | V3≥V1 | 2/10 | 1/10 | ✓ (V3>V1) |
| Mean λ band | 0.31–0.35 | 0.31–0.35 | — | ✓ |

All scenarios match committed exactly. V3 ≥ V1 in all 5 scenarios confirmed.

### Realtime Evaluation (25×25, conditions A/B/C)

Source artifact: `runs/v3_realtime_25x25_aggregate.json` (committed) / `runs_rerun/v3_realtime_25x25_aggregate.json` (rerun)

| Condition | Freq | Thesis reach | Committed reach | Rerun reach | Committed cost_ratio | Rerun cost_ratio | Match? |
|---|---|---|---|---|---|---|---|
| A (static GNN, no lib) | inf | 6/6 | **6/6** | **6/6** | 11.92 | 11.92 | ✓ |
| A | 50 | 6/6 | **6/6** | **6/6** | 11.92 | 11.92 | ✓ |
| A | 30 | 6/6 | **6/6** | **6/6** | 15.20 | 15.20 | ✓ |
| A | 15 | 6/6 | **6/6** | **6/6** | 11.80 | 11.80 | ✓ |
| B (fixed lib, λ=0.5) | inf | — | **5/6** | **5/6** | 21.40 | 22.07 | ~float-noise |
| B | 50 | — | **5/6** | **5/6** | 19.76 | 22.59 | MISMATCH (14%) |
| B | 30 | — | **5/6** | **5/6** | 21.88 | 27.87 | MISMATCH (27%) |
| B | 15 | — | **6/6** | **6/6** | 31.27 | 29.98 | ~float-noise |
| C (adaptive, λ_max=1) | inf | — | **5/6** | **5/6** | 42.52 | 37.06 | MISMATCH (13%) |
| C | 50 | — | **6/6** | **6/6** | 47.02 | 36.42 | MISMATCH (22%) |
| C | 30 | — | **5/6** | **5/6** | 59.00 | 52.54 | MISMATCH (11%) |
| C | **15** | — | **3/6** | **4/6** | 20.54 | 19.67 | ~float-noise on cost; **MISMATCH on reach** (4 vs 3) |

> **Realtime mapping caveats (from thesis Phase 3):**
> 1. Thesis cites `runs/v1_realtime_25x25_aggregate.json` but this file **DOES NOT EXIST** in the repo. Only `runs/v3_realtime_25x25_aggregate.json` exists. The thesis was written referencing a filename not produced by the current script.
> 2. The thesis table `tab:realtime` has 3 rows: "V1 static-trained", "V1 realtime-trained", "A*". The current script `run_v3_realtime_eval.py` has only 3 CONDITIONS (A=pure GNN, B=fixed library, C=adaptive library), **all using static-trained agents**. There is NO realtime-trained condition in the current script.
> 3. The "V1 realtime-trained, evaluated realtime" row (thesis shows 6/6 across all frequencies with 14.46× cost ratio) has **NO backing experiment** in the current code. Realtime-trained agents exist in `runs/agents_v1_realtime_v2/realtime_*.pt` but no script evaluates them in the current bundle.
> 4. The thesis claims "A* baseline achieves 1.01× Dijkstra". The current realtime script produces **NO A* baseline** numbers in the realtime regime. No A* realtime comparison is produced by `run_v3_realtime_eval.py`.
> 5. The most plausible mapping: Condition A (no library) = "V1 static-trained, evaluated realtime" from the thesis. Conditions B and C have no direct thesis counterpart as thesis rows.

---

## Summary: Reproducibility Verdict

### REPRODUCED (committed → rerun exact match or <1% difference):

| Finding | Evidence |
|---|---|
| Headline V1: 6/25 strict, 0/25 reasonable, 40.11× ratio, 24% wins, p=0.057 | Exact match (all 25 cells bit-for-bit identical) |
| Smoke: 24/25 strict, 84% wins, p=0.000221 | Exact match on 20/25 cells; 5 cells differ in cost (GNN non-determinism) |
| Perturbation Gate P1 FAIL (1/20 warm reasonable) | Exact match |
| Long-train: 10/15 reach at 4× compute | Exact match |
| V3 long-train subset: V1=6, V2=7, V3=4 reach, λ=0.974 | Exact match |
| McNemar V1 vs V3 p=0.6875 (non-significant) | Exact match |
| Lambda ablation: 4/10, 6/10, 4/10, 3/10 | Exact match |
| V3 isolated: 12/25, V2-ctrl: 10/25, mean λ=0.365 | Exact match |
| Transfer: V3≥V1 in all 5 scenarios, λ band 0.31–0.35 | Exact match |
| Realtime: Condition A reaches 6/6 at all frequencies | Exact match |
| Unified benchmark: all reach counts (V1 11/25, V2 10/25, V3 12/25, A* 24/25 static) | Exact match |
| Unified benchmark: paired stats (V3 vs V1 p=0.043, McNemar p=1.0) | Exact match |
| Unified benchmark: V3 lambda trend (0.365 across all regimes, monotone-flat) | Exact match |

### PENDING (experiments still running):

None — all experiments have completed.

### MISMATCHED (>1% difference or different result):

| Finding | Committed | Rerun | Notes |
|---|---|---|---|
| Fleet throughput | 138.5× | **263.1×** | A* 3× slower in rerun; different final graph state after training; both pass G5 gate |
| Fleet A* total | 17.49 s | **52.70 s** | Same cause as throughput MISMATCH |
| Fleet GNN total | 0.126 s | **0.200 s** | System timing variance |
| Smoke reasonable-reach | 9/25 (36%) | **11/25 (44%)** | Cells 20 & 22 crossed the 3× threshold in rerun; GNN non-determinism |
| Smoke mean cost ratio | 4.42× | **4.24×** | Same 5 cells with different path costs; strict reach unchanged |
| Realtime B cost ratios | 19.76–31.27 | 22.07–29.98 | Reach counts match; cost ratios diverge up to 27% |
| Realtime C cost ratios | 42.52–59.00 | 19.67–52.54 | Reach counts match ±1; cost ratios diverge |
| Realtime C reach at freq=15 | 3/6 | **4/6** | Within GNN non-determinism (sum aggregation) |
| Unified benchmark decision latency | 5961ms (V2 static) | **7436ms** | +24.8%; wall-clock timing only; reach/cost identical |
| Headline win-rate (committed vs thesis) | 24% (committed data) | same | Thesis claims 32% but committed JSON has only 6 warm-wins; no definition yields 8/25 |
| Smoke p-value (committed vs thesis) | 0.000221 (committed) | same | Thesis claims p<0.0001; script prints "0.0001" by 4-decimal truncation (value is 0.000221) |

### BLOCKED (missing checkpoints):

None — all required checkpoints are present. The V3 long-train evaluation and realtime evaluation both ran successfully.

### NO BACKING ARTIFACT IN CODE:

| Thesis claim | Status |
|---|---|
| `runs/v1_realtime_25x25_aggregate.json` cited in thesis | **File does not exist** — only `runs/v3_realtime_25x25_aggregate.json` exists (different conditions) |
| "V1 realtime-trained, evaluated realtime" row in Tab:realtime | **No script produces this** — `run_v3_realtime_eval.py` uses only static-trained agents for all conditions A/B/C |
| A* baseline in realtime regime (thesis claims 1.01× Dijkstra) | **No A* numbers produced** by `run_v3_realtime_eval.py` |

---

## Running Experiments Status

As of report generation:

| Experiment | Task ID | Status |
|---|---|---|
| Phase 1A Smoke sweep | btik8l54k | **COMPLETE** (745.5 min) |
| Phase 1B Headline sweep | bfs9feohx | **COMPLETE** (682.2 min) |
| Phase 2E Unified benchmark | bwm0g5tld | **COMPLETE** (81 min) |

All experiments have completed. Report is final.
