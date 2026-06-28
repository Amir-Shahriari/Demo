# Fleet Benchmark Summary

**Seed:** 42  **Graph:** 100×100 (10 000 nodes, extra_edges=4, deactivate=0.30)
**Hardware:** NVIDIA GeForce RTX 5080 / 32 CPU cores  (`AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD`)  torch 2.11.0+cu128

> **Fundamental asymmetry (Addition #2):** Classical baselines (A*, NetworkX,
> scipy) return provably optimal paths. The GNN agent returns approximate routes
> at several× Dijkstra cost. These methods solve *different problems*: exact
> optimality vs. batched approximate planning. Speed comparisons are meaningful
> only in the context of this quality trade-off.

## Main Baseline Ladder (N=999 queries, 100×100 graph)

| Baseline | Queries/s | Per-query (ms) | 95% CI (ms) | Route quality |
|---|---|---|---|---|
| Serial A* | 70.2 | 14.2532 | ±0.2400 | exact optimal (Dijkstra-equivalent) |
| NetworkX Dijkstra (C-backed, seq.) | 57.8 | 17.3145 | ±0.1628 | exact optimal (Dijkstra-equivalent) |
| scipy CSR Dijkstra (multi-source) | 649.4 | 1.5399 | ±0.0054 | exact optimal (Dijkstra-equivalent) |
| GNN batched (GraphSAGE-DQN) | 9327.5 | 0.1072 | ±0.0928 | APPROXIMATE — routes are ~Nx Dijkstra cost (see quality metrics) |

## GNN Agent Route Quality
- Reach rate: 2.0% of queries reached destination
- Median cost ratio vs Dijkstra: 36.11×
- Mean cost ratio: 40.18×
- (n_reached=4/200)

## Amortization Curve (per-query latency vs batch size)

| Batch size | GNN (ms/q) | A* (ms/q) | Speedup |
|---|---|---|---|
| 1 | 74.9908 | 1.6193 | 0.0× |
| 2 | 36.6662 | 2.9040 | 0.1× |
| 4 | 18.6563 | 3.0337 | 0.2× |
| 8 | 9.2553 | 12.5661 | 1.4× |
| 16 | 4.5789 | 15.7171 | 3.4× |
| 32 | 2.2965 | 14.2059 | 6.2× |
| 64 | 1.1516 | 14.1128 | 12.3× |
| 128 | 0.6654 | 13.2822 | 20.0× |
| 256 | 0.3030 | 14.2235 | 46.9× |
| 512 | 0.2389 | 13.6650 | 57.2× |

## Fleet Re-Planning Workload

> **Addition #1:** encode() is called once per cycle after update_graph().
> Amortisation holds within a cycle (K vehicles share one encode call),
> but the encoder cost is re-paid on every perturbation — not free across cycles.

| Cycle | K | Encode (ms) | Infer (ms) | Total (ms) | Veh/s | Reach | Cost ratio |
|---|---|---|---|---|---|---|---|
| 0 | 500 | 3.5 | 233.4 | 236.9 | 2111 | 4% | 45.551× |
| 1 | 500 | 1.5 | 138.9 | 140.4 | 3562 | 2% | 54.682× |
| 2 | 500 | 1.4 | 175.2 | 176.7 | 2830 | 2% | 35.073× |
| 3 | 500 | 1.5 | 174.3 | 175.8 | 2844 | 2% | 51.194× |
| 4 | 500 | 1.8 | 184.0 | 185.8 | 2691 | 2% | 31.415× |

## scipy Source-Cardinality Note (Addition #3)
> Computes full SP trees from 951 unique sources (source_reuse=1.05×). Favoured when source_reuse >> 1; with random queries, reuse≈1.
> source_reuse_ratio = 1.05× (≈1 means scipy's multi-source batch provides negligible speedup vs per-query).