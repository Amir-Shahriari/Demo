# Build V1 — Frozen Baseline (Pre-Option-B)

> **Purpose of this document:** Capture the exact state of the QWarm-RL build immediately before Option B (Memory-Augmented Q-Learning) is implemented. This is the *rollback target* if V2 underperforms.

**Snapshot date:** 2026-05-20
**Snapshot trigger:** Completion of `sweep_phase3_final.json` (headline 25-cell sweep)
**Project folder:** `C:\Users\amirh\Desktop\myproject2`

---

## 1. Architecture (V1)

| Component | Specification |
|---|---|
| Encoder | 2-layer GraphSAGE, `hidden_dim=128`, `aggr="sum"`, `dropout=0.1` |
| Policy | DQN with target network (update interval 100) |
| Optimizer | AdamW, `lr=1e-4`, `weight_decay=1e-5`, grad-clip 1.0 |
| Loss | TD loss + DQfD large-margin loss (`margin=0.8`, `λ=1.0`) |
| Expert replay | Pre-populated buffer, mixed-batch sampling, `expert_ratio=0.30` default / 0.40 smoke |
| Expert source | QAOA on Qiskit Aer state-vector simulator (p=2 layers, 1024 shots) + k-shortest paths |
| Expert lifecycle | **Regenerated per (source, dest) cell** ← V1 limitation |
| **Library at inference** | **NOT used — expert demos only influence training, not runtime decisions** ← V1 limitation |
| Reward | +100 goal, −5 invalid/loop, −(d + 0.1τ + c) per step |
| Max steps | 150 per episode |
| Hardware | NVIDIA RTX 5080 (Windows WDDM), CUDA deterministic algorithms ON |

## 2. Key files (V1)

These are the files that **must be snapshotted** before Option B work begins:

| File | Role |
|---|---|
| `src/qwarm/agents/gnn_dqn.py` | GraphSAGEEncoder + QHead + GNNDQN class, DQfD margin loss |
| `src/qwarm/env/pathfinding_env.py` | Env with rewards and step logic |
| `src/qwarm/replay/expert_replay_buffer.py` | Mixed-batch sampler, MC returns, expert_ratio |
| `src/qwarm/oracles/faithful_qaoa.py` | QAOA generator (Qiskit Aer) |
| `src/qwarm/oracles/quantum_inspired_stochastic.py` | Fast heuristic expert |
| `scripts/run_multi_seed_warm_vs_cold.py` | The sweep driver currently running |
| `configs/default.yaml` | Headline config (50×50ish, expert_ratio 0.30) |
| `configs/small.yaml` | Smoke config (25×25, expert_ratio 0.40) |

## 3. V1 Sweep Results — Headline Config (`sweep_phase3_final.json`)

> Numbers below are from the 24 cells visible in the live sweep at the time of snapshot. **Update the 25th-cell row and aggregate stats once the run completes.**

### Per-cell summary

| # | Seed | Path (dist) | Warm cost | Cold cost | Winner | Time (s) |
|---|---|---|---|---|---|---|
| 1 | 42 | 537→54 (20.6) | 297 | 529 | **warm** | 1756 |
| 2 | 42 | 476→449 (23.1) | 206 | inf | **warm** | 1673 |
| 3 | 42 | 81→525 (25.5) | 332 | inf | **warm** | 1333 |
| 4 | 42 | 274→101 (23.8) | 23 | 722 | **warm** | 1053 |
| 5 | 42 | 427→398 (21.1) | 345 | inf | **warm** | 1629 |
| 6 | 1337 | 576→245 (23.6) | 698 | 1532 | **warm** | 1849 |
| 7 | 1337 | 562→150 (21.4) | 44 | 44 | tie/cold | 3198 |
| 8 | 1337 | 41→451 (22.7) | 664 | 364 | **cold** | 1888 |
| 9 | 1337 | 482→250 (20.6) | 324 | 2590 | **warm** | 1386 |
| 10 | 1337 | 177→599 (27.2) | 71 | inf | **warm** | 2732 |
| 11 | 2024 | 423→58 (20.5) | 54 | inf | **warm** | 1869 |
| 12 | 2024 | 623→50 (23.1) | inf | inf | tie | 489 |
| 13 | 2024 | 50→104 (21.2) | 457 | 2157 | **warm** | 873 |
| 14 | 2024 | 174→451 (25.9) | 27 | 27 | tie | 566 |
| 15 | 2024 | 562→123 (21.1) | 309 | 585 | **warm** | 955 |
| 16 | 7 | 160→620 (20.6) | 299 | inf | **warm** | 1618 |
| 17 | 7 | 155→621 (24.1) | 43 | 542 | **warm** | 1748 |
| 18 | 7 | 121→606 (25.0) | 191 | inf | **warm** | 1693 |
| 19 | 7 | 168→604 (22.8) | 57 | inf | **warm** | 1373 |
| 20 | 7 | 551→117 (24.1) | 500 | inf | **warm** | 1167 |
| 21 | 314159 | 77→494 (23.3) | 195 | 2706 | **warm** | 867 |
| 22 | 314159 | 326→625 (26.4) | 329 | 1572 | **warm** | 1555 |
| 23 | 314159 | 205→549 (23.0) | 52 | inf | **warm** | 1148 |
| 24 | 314159 | 399→401 (23.0) | 55 | inf | **warm** | 1720 |
| 25 | 314159 | 551→623 (22.1) | 244 | 590 | **warm** | 2131 |

### Aggregate stats (FINAL — from `sweep_phase3_final.json`, 25 cells complete)

| Metric | Warm | Cold |
|---|---|---|
| **Strict wins (warm < cold)** | **21 / 25 (84%)** | 1 / 25 (4%) |
| Ties / both fail | 3 / 25 | 3 / 25 |
| **Goal reached** | **24 / 25 (96%)** | 14 / 25 (56%) |
| Failed (cost=inf) | 1 / 25 (4%) | 11 / 25 (44%) |
| **Composite cost (mean ± std)** | **242 ± 197** | 1074 ± 932 |
| **Mean cost ratio (warm/Dijkstra)** | **4.42** | n/a |
| **Reasonable-reach rate (k=3 × Dijkstra)** | **36%** | 8% |
| **Inference latency (mean ± std, ms)** | **7.5 ± 10.5** | 51.5 ± 83.5 |

### Statistical tests (from `sweep_phase3_final.json`)

- Paired t-test (warm vs cold composite cost): **p = 0.0001**
- Inference latency paired test: **p = 0.0151**

### Gate verdict (Phase 3)

| Gate | Target | Result | Status |
|---|---|---|---|
| **M1** | Win rate ≥ 0.80 | **84.00%** | ✓ **PASS** |
| **M2** | Mean warm/Dijkstra ≤ 5.0 | **4.42** | ✓ **PASS** |
| **M3** | Paired t-test p < 0.01 | **0.0001** | ✓ **PASS** |

### Total sweep wall-clock: 637.9 min (~10.6 h)

## 3a. V1 Perturbation Results — Phase 4 (`perturbation_phase4.json`)

Training seed 1337, 5 perturbation steps per pseed, 20 fresh perturbation seeds, scenario 576→245.

| Metric | Value |
|---|---|
| Warm reasonable-reach rate (k=3, post-perturbation) | **1 / 20** |
| Cold reasonable-reach rate (k=3, post-perturbation) | 0 / 20 |
| **Strict win rate (warm cost < cold cost)** | **12 / 20 (60%)** |
| **Mean cost ratio (warm / cold)** | **0.340** |
| Warm reaches goal at all | 15 / 20 |
| Cold reaches goal at all | 7 / 20 |

### Gate verdict (Phase 4)

| Gate | Target | Result | Status |
|---|---|---|---|
| **P1** | warm_reach ≥ cold_reach AND warm ≥ 16/20 | warm=1/20, cold=0/20 | ✗ **FAIL** |

**Interpretation:** Warm retains a relative advantage under perturbation (60% strict win, 0.34× mean cost ratio, 2× goal-reach), but neither agent consistently finds high-quality paths. This is the specific weakness Option B is designed to address: expert paths are compiled into network weights and not consulted when topology changes.

## 3b. V1 Fleet Benchmark Results (`runs/fleet_1779277545_seed42/fleet_results.json`)

100×100 grid (10,000 nodes), 999 queries, 5 repeats, seed 42.

| Metric | Result |
|---|---|
| **A\* total** | 17.489 s |
| **A\* per-query** | 17.507 ms |
| **GNN total** | 0.126 s |
| **GNN per-query** | 0.1264 ± 0.0633 ms |
| **Throughput ratio (A\* / GNN)** | **138.5×** |
| **GNN/A\* cost ratio (quality)** | 0.00722 |
| GPU2 fleet-mode latency | 126.3 ms |

### Gate verdict (Fleet)

| Gate | Target | Result | Status |
|---|---|---|---|
| **GPU3** | Throughput ≥ 50× | **138.5×** | ✓ **PASS** |
| **G5** | GNN/A* cost ≤ 0.02 | **0.00722** | ✓ **PASS** |

## 3c. V1 Overall Gate Scorecard

| Phase | Gate | Target | Result | Status |
|---|---|---|---|---|
| 3 | M1 | Win rate ≥ 80% | 84.00% | ✓ PASS |
| 3 | M2 | Warm/Dijkstra ≤ 5.0 | 4.42 | ✓ PASS |
| 3 | M3 | Paired t-test p < 0.01 | 0.0001 | ✓ PASS |
| 4 | P1 | Perturbation reasonable ≥ 16/20 | 1/20 | ✗ FAIL |
| Fleet | GPU3 | Throughput ≥ 50× | 138.5× | ✓ PASS |
| Fleet | G5 | GNN/A* cost ≤ 0.02 | 0.00722 | ✓ PASS |

**Final V1 score: 5 / 6 gates pass.** The single failing gate (P1, perturbation robustness) is the explicit motivation for Build V2 (Option B).

### Known V1 limitations (post-final-sweep)

1. **P1 perturbation failure (confirmed)** — warm reasonable-reach 1/20 vs cold 0/20; both far below the 16/20 target. Warm retains a relative edge (60% strict win, 0.34× cost ratio) but the absolute quality is poor. **Primary motivation for Option B.**
2. **M2 cost ratio at smoke was 7.48 → at headline 4.42 (PASSES)** — undertraining hypothesis at smoke was likely correct; headline training depth fixes it.
3. **Expert demos regenerated per cell** — QAOA simulation takes 400-2700s per cell, dominating sweep runtime (~80-90% of warm time). No persistence across cells. **Option B's expert cache also fixes this.**
4. **Defensible win rate (84%) but not "exponential"** — strong publishable result; the original thesis claim of "exceeding 2,000% improvement" was not borne out at headline scale. Methods report v4 already softened this claim.

## 4. Rollback procedure

Before any V2 work begins, snapshot the V1 code:

```powershell
cd C:\Users\amirh\Desktop\myproject2
git add -A
git commit -m "V1 baseline snapshot — pre-Option-B (memory-augmented Q-learning)"
git tag v1-baseline
```

To roll back from V2 to V1:

```powershell
cd C:\Users\amirh\Desktop\myproject2
git reset --hard v1-baseline
```

The V1 sweep results JSON (`runs/sweep_phase3_final.json`) is itself committed, so the rollback restores both code AND results.

If `myproject2` is not a git repo yet, run once before snapshotting:

```powershell
cd C:\Users\amirh\Desktop\myproject2
git init
git add -A
git commit -m "Initial V1 baseline commit"
git tag v1-baseline
```

## 5. Decision criteria for keeping V2

V2 is kept (i.e. Option B becomes the new default) only if **at least three of four** criteria are met:

| # | Criterion | V1 baseline | V2 target |
|---|---|---|---|
| 1 | Strict win rate (warm < cold) on headline sweep | 83% | ≥ 83% (no regression) |
| 2 | Warm goal-reach rate on headline sweep | 96% | ≥ 95% (no regression) |
| 3 | P1 perturbation reasonable rate (warm) | 0 / 20 | ≥ 8 / 20 (substantial gain) |
| 4 | Sweep wall-clock per cell | ~26 min | ≤ 30 min (no meaningful slowdown) |

If V2 fails the decision criteria → roll back to V1 and write up Option A or C as alternative for the PhD.

---

**Next document:** see `BUILD_V2_OPTION_B_PLAN.md` for the implementation plan.
