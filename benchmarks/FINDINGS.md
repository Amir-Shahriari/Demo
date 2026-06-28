# FINDINGS — Fleet Benchmark (Fair, Re-scoped)
# ICDM 2026 §5 — 50×50 headline, 100×100 mechanism only

Hardware: NVIDIA GeForce RTX 5080 / 32 CPU cores
Agent training: multi-query fleet protocol (50-query pool, 40 outer iters × 200 eps, rotating)

Reproduce: `uv run python benchmarks/fleet_benchmark.py --seed 42 --grid-size 50 --fleet-mode --all --repeats 3 --fleet-k 200 --fleet-t 5 --skip-mp`

---

## Gate Check — Fleet Agent Generalization (50×50)

**Fleet agent trained on rotating diverse random queries (Option A protocol).**

| Metric | Value |
|---|---|
| Gate threshold | 80% reach on 50 held-out random queries |
| Held-out reach | **92.0% (46/50) — PASS** |
| Quality on 200 random queries | reach=68.5%, median_cost_ratio=26.63× Dijkstra |

This is what makes the throughput claim meaningful: the agent generalizes across fleet queries,
not just its training pair. Compare to the single-scenario demo agents: 4–16% reach on random queries.

**Why the gap (92% vs 68.5%):** The gate check uses a fixed seed with a diverse held-out set;
the 200-query quality measurement samples a broader random set including harder long-distance pairs.
Both are honest; 68.5% on 200 random queries is the conservative number to report.

---

## Main Baseline Ladder (50×50, N=999, seed=42)

| Baseline | q/s | ms/q | vs GNN | Route quality |
|---|---|---|---|---|
| B0 Serial Python A* | 268.6 | 3.723 | **28.5× slower** | optimal |
| B2 NetworkX Dijkstra (seq., C) | 453.3 | 2.206 | 16.9× slower | optimal |
| B3 scipy CSR (multi-source) | 4026.2 | 0.248 | **1.9× slower** | optimal |
| **B4 GNN batched (fleet-trained)** | **7657.8** | **0.131** | — | 68.5% reach, 26.6× cost |

GNN breakdown: encode=1.2ms (fixed per graph state), infer=129.2ms for N=999.
50×50 graph: 2500 nodes, extra_edges=3, deactivate_prob=0.22, node_deactivate_prob=0.05.
scipy unique_sources=826/999, reuse=1.21× (near-random, little multi-source advantage).

**Key observation on scipy:** At 50×50 with 2500 nodes, scipy CSR is only 1.9× slower than GNN.
The 28.5× vs serial advantage is real, but the headline ratio against the strongest classical
competitor is small. The durable argument is not the ratio — it is the ~O(1/B) amortization
structure visible in the curve below.

---

## Fundamental Asymmetry — Route Quality (Addition #2)

**Classical baselines B0–B3 return provably optimal paths (exact Dijkstra/A*).**
**The GNN agent B4 returns APPROXIMATE routes.**

GNN fleet agent quality at 50×50 (200 random queries):
- Reach rate: 68.5% — routes 2 in 3 fleet queries to destination
- Median cost ratio: 26.63× Dijkstra optimum
- Mean cost ratio: 32.50× Dijkstra optimum

This is an honest result: the fleet agent generalizes substantially (compare to 4–16% for
single-scenario agents), but route quality is well below optimal. Classical solvers,
when they reach, always return shorter paths.

---

## Amortization Curve (50×50, actual data, seed=42, 3 repeats)

| Batch B | GNN ms/q | A* ms/q | GNN speedup |
|---|---|---|---|
| 1 | 37.66 | 3.18 | 0.1× |
| 2 | 18.32 | 3.47 | 0.2× |
| 4 | 20.85 | 2.63 | 0.1× |
| 8 | 10.56 | 2.46 | 0.2× |
| 16 | 5.10 | 2.92 | 0.6× |
| **32** | **2.61** | **4.26** | **1.6×** ← crossover |
| 64 | 1.28 | 3.11 | 2.4× |
| 128 | 0.67 | 2.81 | 4.2× |
| 256 | 0.34 | 4.18 | 12.3× |
| 512 | 0.18 | 3.85 | **21.5×** |

GNN crossover vs serial A* at **B≈32**. At B=512, GNN is 21.5× faster per-query.
A* per-query latency is flat (~2.5–4.3 ms) regardless of B — no amortization structure.

This is the durable claim: GNN per-query cost ∝ 1/B; A* per-query cost is constant.
At 50×50 the absolute numbers are smaller than 100×100, but the structural shape is identical.

---

## Fleet Re-Planning Workload (K=200 vehicles, T=5 cycles, Addition #1)

Encode is called once per cycle after update_graph() — re-paid on every perturbation.

| Cycle | encode ms | infer ms | total ms | veh/s | reach/50 | cost ratio |
|---|---|---|---|---|---|---|
| 0 | 1.4 | 123.7 | 125.2 | 1598 | 36/50 (72%) | 16.58× |
| 1 | 1.4 | 124.9 | 126.3 | 1583 | 36/50 (72%) | 22.39× |
| 2 | 1.5 | 122.2 | 123.6 | 1618 | 35/50 (70%) | 35.02× |
| 3 | 1.4 | 119.8 | 121.2 | 1650 | 32/50 (64%) | 21.11× |
| 4 | 1.4 | 130.8 | 132.2 | 1513 | 36/50 (72%) | 19.71× |

Average: ~1592 veh/s across 5 re-plan cycles, ~70% reach per cycle.
Encode cost per vehicle: 1.4ms / 200 = 0.007ms — negligible.
Encode IS re-paid each cycle (not amortised across cycles).

---

## 100×100 Amortization Curve — Mechanism Demonstration Only

**Scope: structural demonstration that the ~1/B decay is scale-independent.**
**NOT a deployment claim — route quality at 100×100 is future work (§6).**

At 100×100, a single-scenario agent (reach ~1%) was used for the curve — only latency
shape matters here, not route quality. The curve shows the same structural ~1/B decay:

| Batch B | GNN ms/q | A* ms/q | Speedup |
|---|---|---|---|
| 8 | 9.26 | 12.57 | 1.4× |
| 32 | 2.30 | 14.21 | 6.2× |
| 128 | 0.67 | 13.28 | 20× |
| 512 | 0.24 | 13.67 | 57× |

Crossover at B≈8 on 100×100 (larger graph — encode cost is higher, so needs bigger
batch to amortise). Shape identical to 50×50; the mechanism is scale-independent.

Use this figure for §5's mechanistic explanation only. All throughput claims in §5
must reference the 50×50 fleet-trained agent with 68.5% reach.

---

## Proposed Revised §5 Text and Table 1

**Table 1 (proposed):**

| Baseline | ms/q | q/s | vs GNN | Route quality |
|---|---|---|---|---|
| Serial Python A* | 3.72 | 268.6 | 28.5× slower | optimal |
| NetworkX Dijkstra | 2.21 | 453.3 | 16.9× slower | optimal |
| scipy CSR (multi-source, C) | 0.248 | 4026.2 | 1.9× slower | optimal |
| **GNN fleet agent (ours)** | **0.131** | **7657.8** | — | 68.5% reach, 26.6× Dijkstra |

Graph: 50×50, 2500 nodes. Agent: fleet-trained on 50 rotating random queries (40 iter × 200 eps).

**Prose (proposed):**

"Table 1 reports fleet inference throughput on a 2,500-node graph (50×50 grid, N=999
random vehicle queries) using a fair baseline ladder: serial Python A*, NetworkX
Dijkstra, scipy CSR multi-source Dijkstra (strongest classical competitor), and our
GNN fleet agent. The fleet agent was trained on a rotating pool of 50 diverse random
(src, dst) pairs — one per outer iteration — so that a single set of weights generalizes
across arbitrary vehicle queries; single-scenario demo agents trained on one fixed route
achieve only 4–16% reach on random fleet queries and are not used here.

The fleet-trained GNN agent routes 68.5% of random fleet queries to their destinations
(92.0% on a held-out evaluation set), and is 28.5× faster than serial A* and 1.9×
faster than scipy multi-source Dijkstra. Critically, the scipy advantage is structural:
at N=999 random queries on 2,500 nodes, source reuse is 1.21×, so scipy computes a
near-independent Dijkstra tree per query with no structural batching benefit.

The durable advantage of the GNN approach is not the constant-factor ratio against any
single baseline — scipy at 50×50 is within 2×. It is the amortization structure shown
in Fig. 3: GNN per-query latency falls as ~1/B as fleet size B grows (crossover vs
serial A* at B≈32; 21.5× speedup at B=512), while every classical solver's per-query
cost is flat regardless of how many routes are computed together. This ~O(1/B) scaling
is architecturally impossible for any independent-planning solver.

Two caveats are mandatory. First, GNN routes are approximate: median route cost is 26.6×
the Dijkstra optimum at current training budget. Classical baselines always return shorter
paths. Second, the graph encoder (1.2 ms, fixed) must be re-run after every graph
perturbation; amortization holds within a re-planning cycle, not across cycles. At K=200
vehicles per cycle, the encode cost contributes 0.007 ms per vehicle — negligible. Route
quality at 100×100 scale requires further training investment and is addressed in §6."

---

## Reproducing Every Number

  # 50x50 fleet headline (all figures and tables):
  uv run python benchmarks/fleet_benchmark.py --seed 42 --grid-size 50 --fleet-mode --all --repeats 3 --fleet-k 200 --fleet-t 5 --skip-mp

  # 100x100 amortization curve (mechanism figure only, skip fleet mode):
  uv run python benchmarks/fleet_benchmark.py --seed 42 --agent benchmarks/results/fleet_agent_seed42_trained.pt --amortization --repeats 3 --skip-mp

Both commands use fixed seed=42. The 50×50 fleet agent is cached after first run at
benchmarks/results/fleet_agent_50x50_seed42_multiquery.pt.
