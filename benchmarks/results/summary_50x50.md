# Fleet Benchmark Summary

**Seed:** 42  **Graph:** 50×50 (2 500 nodes, extra_edges=3, deactivate=0.22)
**Hardware:** NVIDIA GeForce RTX 5080 / 32 CPU cores  (`AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD`)  torch 2.11.0+cu128

> **Fundamental asymmetry (Addition #2):** Classical baselines (A*, NetworkX,
> scipy) return provably optimal paths. The GNN agent returns approximate routes
> at several× Dijkstra cost. These methods solve *different problems*: exact
> optimality vs. batched approximate planning. Speed comparisons are meaningful
> only in the context of this quality trade-off.

## Main Baseline Ladder (N=999 queries, 50×50 (2 500 nodes, extra_edges=3, deactivate=0.22))

| Baseline | Queries/s | Per-query (ms) | 95% CI (ms) | Route quality |
|---|---|---|---|---|
| Serial A* | 268.6 | 3.7227 | ±0.0334 | exact optimal (Dijkstra-equivalent) |
| NetworkX Dijkstra (C-backed, seq.) | 453.3 | 2.2063 | ±0.0384 | exact optimal (Dijkstra-equivalent) |
| scipy CSR Dijkstra (multi-source) | 4026.2 | 0.2484 | ±0.0048 | exact optimal (Dijkstra-equivalent) |
| GNN batched (GraphSAGE-DQN) | 7657.8 | 0.1306 | ±0.1588 | APPROXIMATE — routes are ~Nx Dijkstra cost (see quality metrics) |

## GNN Agent Route Quality
- Reach rate: 68.5% of queries reached destination
- Median cost ratio vs Dijkstra: 26.63×
- Mean cost ratio: 32.50×
- (n_reached=137/200)

## Amortization Curve (per-query latency vs batch size)

| Batch size | GNN (ms/q) | A* (ms/q) | Speedup |
|---|---|---|---|
| 1 | 37.6569 | 3.1759 | 0.1× |
| 2 | 18.3170 | 3.4651 | 0.2× |
| 4 | 20.8477 | 2.6279 | 0.1× |
| 8 | 10.5591 | 2.4619 | 0.2× |
| 16 | 5.0995 | 2.9208 | 0.6× |
| 32 | 2.6085 | 4.2634 | 1.6× |
| 64 | 1.2789 | 3.1114 | 2.4× |
| 128 | 0.6686 | 2.8132 | 4.2× |
| 256 | 0.3398 | 4.1829 | 12.3× |
| 512 | 0.1789 | 3.8546 | 21.5× |

## Fleet Re-Planning Workload

> **Addition #1:** encode() is called once per cycle after update_graph().
> Amortisation holds within a cycle (K vehicles share one encode call),
> but the encoder cost is re-paid on every perturbation — not free across cycles.

| Cycle | K | Encode (ms) | Infer (ms) | Total (ms) | Veh/s | Reach | Cost ratio |
|---|---|---|---|---|---|---|---|
| 0 | 200 | 1.4 | 123.7 | 125.2 | 1598 | 72% | 16.582× |
| 1 | 200 | 1.4 | 124.9 | 126.3 | 1583 | 72% | 22.388× |
| 2 | 200 | 1.5 | 122.2 | 123.6 | 1618 | 70% | 35.025× |
| 3 | 200 | 1.4 | 119.8 | 121.2 | 1650 | 64% | 21.114× |
| 4 | 200 | 1.4 | 130.8 | 132.2 | 1513 | 72% | 19.707× |

## scipy Source-Cardinality Note (Addition #3)
> Computes full SP trees from 826 unique sources (source_reuse=1.21×). Favoured when source_reuse >> 1; with random queries, reuse≈1.
> source_reuse_ratio = 1.21× (≈1 means scipy's multi-source batch provides negligible speedup vs per-query).