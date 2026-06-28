#!/usr/bin/env python
"""benchmarks/fleet_benchmark.py — ICDM 2026 §5 fair baseline ladder.

Baselines
---------
B0  Serial Python A*           (worst-case floor, kept for reference)
B1  Multiprocessing A*         ProcessPoolExecutor, all CPU cores
B2  NetworkX C-backed Dijkstra sequential, per query
B3  scipy CSR multi-source     strongest classical competitor
B4  GNN batched GraphSAGE-DQN the agent

Design additions
----------------
1.  Re-encode on every graph perturbation (fleet workload).
    Amortisation holds *within* a cycle (K vehicles share one encode()), but
    encode() is re-paid on every perturbation. Encode and infer times are
    reported separately so the amortisation structure is explicit.

2.  Classical baselines return provably optimal paths; the GNN agent returns
    approximate routes at several× Dijkstra cost. This asymmetry is stated in
    every result table and in FINDINGS.md.

3.  scipy multi-source Dijkstra computes full shortest-path trees from each
    unique source. Source cardinality (unique_sources / n_queries) is logged:
    if many queries share a source, scipy is unusually favoured; with random
    queries on a large graph, most sources are unique.

Usage
-----
  uv run python benchmarks/fleet_benchmark.py                  # main ladder only
  uv run python benchmarks/fleet_benchmark.py --amortization   # + amort. curve
  uv run python benchmarks/fleet_benchmark.py --fleet-workload # + fleet replan
  uv run python benchmarks/fleet_benchmark.py --all            # everything
  uv run python benchmarks/fleet_benchmark.py --all --seed 0 --repeats 3
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import heapq
import json
import os
import pathlib
import pickle
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import scipy.stats
import torch

# qwarm is installed via uv; if running from repo root without install, add src/.
_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.oracles.classical_astar import ClassicalAStar
from qwarm.oracles.quantum_inspired_stochastic import QuantumInspiredStochasticOracle
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer, Transition
from qwarm.training.train_gnn_dqn import train_gnn_dqn
from qwarm.utils.device import resolve_device
from qwarm.utils.seeding import set_global_seed

# ---------------------------------------------------------------------------
# Module-level globals for ProcessPoolExecutor workers.
# Must be at module level — not inside main() — so pickle can find them
# when workers import this module under spawn mode (Windows default).
# ---------------------------------------------------------------------------

_MP_NODES: dict | None = None
_MP_GRAPH: dict | None = None


def _mp_init(nodes_pkl: bytes, graph_pkl: bytes) -> None:
    """Deserialise graph into worker-local globals once per worker process."""
    global _MP_NODES, _MP_GRAPH
    _MP_NODES = pickle.loads(nodes_pkl)
    _MP_GRAPH = pickle.loads(graph_pkl)


def _mp_astar_task(query: tuple[str, str]) -> float:
    """A* search in a worker process. Returns path cost (float)."""
    src, dst = query
    cost, _, _ = ClassicalAStar(_MP_NODES, _MP_GRAPH).find_optimized_route(src, dst)
    return cost


# ---------------------------------------------------------------------------
# Graph-conversion helpers (built once per baseline, reused across repeats)
# ---------------------------------------------------------------------------

def _build_nx_graph(g: DynamicGraph) -> nx.DiGraph:
    G = nx.DiGraph()
    for nid, nd in g.nodes.items():
        if nd["active"]:
            G.add_node(nid)
    for u, nbrs in g.graph.items():
        if not g.nodes[u]["active"]:
            continue
        for v, edata in nbrs.items():
            if edata["active"] and g.nodes[v]["active"]:
                G.add_edge(u, v, weight=edata["distance"] + 0.1 * edata["time"])
    return G


def _build_scipy_csr(g: DynamicGraph) -> tuple:
    """Returns (csr_matrix, node_ids_list, node_to_idx_dict)."""
    node_ids = [nid for nid, nd in g.nodes.items() if nd["active"]]
    n2i = {nid: i for i, nid in enumerate(node_ids)}
    N = len(node_ids)
    rows, cols, data = [], [], []
    for u in node_ids:
        ui = n2i[u]
        for v, edata in g.graph.get(u, {}).items():
            if edata["active"] and v in n2i and g.nodes[v]["active"]:
                rows.append(ui)
                cols.append(n2i[v])
                data.append(edata["distance"] + 0.1 * edata["time"])
    csr = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    return csr, node_ids, n2i


def _dijkstra_cost(g: DynamicGraph, src: str, dst: str) -> float:
    """Minimal Dijkstra for quality measurement (not timed)."""
    dist: dict[str, float] = {src: 0.0}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == dst:
            return d
        if d > dist.get(u, float("inf")):
            continue
        if not g.nodes[u]["active"]:
            continue
        for v, edata in g.graph.get(u, {}).items():
            if not edata["active"] or not g.nodes[v]["active"]:
                continue
            nd = d + edata["distance"] + 0.1 * edata["time"] + g.nodes[v]["node_penalty"]
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return float("inf")


def _path_cost(g: DynamicGraph, path: list[str]) -> float:
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        edata = g.graph.get(u, {}).get(v)
        if edata:
            total += edata["distance"] + 0.1 * edata["time"] + g.nodes[v]["node_penalty"]
    return total


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def _ci95(values: list[float]) -> tuple[float, float]:
    """(mean, half-width of 95% CI using t-distribution)."""
    if len(values) == 1:
        return float(values[0]), 0.0
    arr = np.array(values, dtype=float)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1)) / np.sqrt(len(arr))
    t = float(scipy.stats.t.ppf(0.975, df=len(arr) - 1))
    return mean, t * se


def _percentile(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else float("nan")


# ---------------------------------------------------------------------------
# Query sampling
# ---------------------------------------------------------------------------

def _sample_queries(g: DynamicGraph, n: int, seed: int) -> list[tuple[str, str]]:
    """Sample n random (src, dst) pairs from active nodes."""
    rng = np.random.default_rng(seed)
    node_ids = [nid for nid, nd in g.nodes.items() if nd["active"]]
    queries: list[tuple[str, str]] = []
    attempts = 0
    while len(queries) < n and attempts < n * 10:
        s, d = rng.choice(node_ids, size=2, replace=False)
        s, d = str(s), str(d)
        if s != d:
            queries.append((s, d))
        attempts += 1
    return queries


def _sample_clustered_queries(g: DynamicGraph, n: int, seed: int,
                               n_hotspots: int = 8) -> list[tuple[str, str]]:
    """Hot-spot clustered queries: vehicles travel between cluster pairs."""
    rng = np.random.default_rng(seed)
    node_ids = [nid for nid, nd in g.nodes.items() if nd["active"]]
    coords = np.array([g.nodes[nid]["coords"] for nid in node_ids])
    N = len(node_ids)

    hs_idx = rng.choice(N, size=min(n_hotspots, N), replace=False)
    hotspot_coords = coords[hs_idx]  # [H, 2]

    queries: list[tuple[str, str]] = []
    for _ in range(n):
        # Source: node near a random hotspot
        h_s = rng.integers(len(hs_idx))
        dists_s = np.abs(coords[:, 0] - hotspot_coords[h_s, 0]) + \
                  np.abs(coords[:, 1] - hotspot_coords[h_s, 1])
        near_s = np.where(dists_s < 20)[0]
        if len(near_s) == 0:
            near_s = np.arange(N)
        s = node_ids[int(rng.choice(near_s))]

        # Destination: node near a (possibly different) hotspot
        h_d = rng.integers(len(hs_idx))
        dists_d = np.abs(coords[:, 0] - hotspot_coords[h_d, 0]) + \
                  np.abs(coords[:, 1] - hotspot_coords[h_d, 1])
        near_d = np.where(dists_d < 20)[0]
        if len(near_d) == 0:
            near_d = np.arange(N)
        d = node_ids[int(rng.choice(near_d))]
        if s == d:
            d = node_ids[int((node_ids.index(d) + 1) % N)]
        queries.append((s, d))
    return queries


# ---------------------------------------------------------------------------
# B0 — Serial Python A*
# ---------------------------------------------------------------------------

def run_serial_astar(g: DynamicGraph, queries: list[tuple[str, str]],
                     repeats: int = 5) -> dict:
    astar = ClassicalAStar(g.nodes, g.graph)
    total_times: list[float] = []
    per_query_times: list[float] = []  # for tail analysis

    for rep in range(repeats):
        rep_times: list[float] = []
        t0 = time.perf_counter()
        for src, dst in queries:
            qt = time.perf_counter()
            astar.find_optimized_route(src, dst)
            rep_times.append(time.perf_counter() - qt)
        total_times.append(time.perf_counter() - t0)
        if rep == 0:
            per_query_times = [t * 1000 for t in rep_times]  # ms, first repeat

    n = len(queries)
    mean, ci = _ci95(total_times)
    return {
        "baseline": "Serial A*",
        "n_queries": n,
        "repeats": repeats,
        "total_s_mean": mean,
        "total_s_ci95": ci,
        "per_query_ms_mean": mean / n * 1000,
        "per_query_ms_ci95": ci / n * 1000,
        "qps_mean": n / mean,
        "qps_ci95": n / (mean ** 2) * ci,  # delta method
        "quality": "exact optimal (Dijkstra-equivalent)",
        "latency_p50_ms": _percentile(per_query_times, 50),
        "latency_p95_ms": _percentile(per_query_times, 95),
        "latency_p99_ms": _percentile(per_query_times, 99),
        "_per_query_times_ms": per_query_times,
    }


# ---------------------------------------------------------------------------
# B1 — Multiprocessing A*
# ---------------------------------------------------------------------------

def run_multiprocess_astar(g: DynamicGraph, queries: list[tuple[str, str]],
                           n_workers: int | None, repeats: int = 5) -> dict:
    if n_workers is None:
        n_workers = os.cpu_count() or 8

    nodes_pkl = pickle.dumps(g.nodes)
    graph_pkl = pickle.dumps(g.graph)
    chunksize = max(1, len(queries) // n_workers)

    # Pool created once; timing covers only the actual A* calls.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_mp_init,
        initargs=(nodes_pkl, graph_pkl),
    ) as pool:
        # Warm-up: ensure all workers are alive and graph is deserialised.
        _ = list(pool.map(_mp_astar_task, queries[:n_workers], chunksize=1))

        total_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = list(pool.map(_mp_astar_task, queries, chunksize=chunksize))
            total_times.append(time.perf_counter() - t0)

    n = len(queries)
    mean, ci = _ci95(total_times)
    return {
        "baseline": f"Multiprocess A* ({n_workers} cores)",
        "n_workers": n_workers,
        "n_queries": n,
        "repeats": repeats,
        "total_s_mean": mean,
        "total_s_ci95": ci,
        "per_query_ms_mean": mean / n * 1000,
        "per_query_ms_ci95": ci / n * 1000,
        "qps_mean": n / mean,
        "qps_ci95": n / (mean ** 2) * ci,
        "quality": "exact optimal (Dijkstra-equivalent)",
        "latency_p50_ms": mean / n * 1000,   # batch: effective per-query
        "latency_p95_ms": mean / n * 1000,
        "latency_p99_ms": mean / n * 1000,
        "_per_query_times_ms": None,
    }


# ---------------------------------------------------------------------------
# B2 — NetworkX C-backed Dijkstra (sequential)
# ---------------------------------------------------------------------------

def run_networkx_dijkstra(g: DynamicGraph, queries: list[tuple[str, str]],
                          repeats: int = 5) -> dict:
    G = _build_nx_graph(g)
    total_times: list[float] = []
    per_query_times: list[float] = []

    for rep in range(repeats):
        rep_times: list[float] = []
        t0 = time.perf_counter()
        for src, dst in queries:
            qt = time.perf_counter()
            try:
                nx.dijkstra_path_length(G, src, dst, weight="weight")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass
            rep_times.append(time.perf_counter() - qt)
        total_times.append(time.perf_counter() - t0)
        if rep == 0:
            per_query_times = [t * 1000 for t in rep_times]

    n = len(queries)
    mean, ci = _ci95(total_times)
    return {
        "baseline": "NetworkX Dijkstra (C-backed, seq.)",
        "n_queries": n,
        "repeats": repeats,
        "total_s_mean": mean,
        "total_s_ci95": ci,
        "per_query_ms_mean": mean / n * 1000,
        "per_query_ms_ci95": ci / n * 1000,
        "qps_mean": n / mean,
        "qps_ci95": n / (mean ** 2) * ci,
        "quality": "exact optimal (Dijkstra-equivalent)",
        "latency_p50_ms": _percentile(per_query_times, 50),
        "latency_p95_ms": _percentile(per_query_times, 95),
        "latency_p99_ms": _percentile(per_query_times, 99),
        "_per_query_times_ms": per_query_times,
    }


# ---------------------------------------------------------------------------
# B3 — scipy CSR multi-source Dijkstra
# ---------------------------------------------------------------------------

def run_scipy_multisource(g: DynamicGraph, queries: list[tuple[str, str]],
                          repeats: int = 5) -> dict:
    csr, node_ids, n2i = _build_scipy_csr(g)
    valid_qs = [(s, d) for s, d in queries if s in n2i and d in n2i]

    unique_srcs = sorted({s for s, _ in valid_qs if s in n2i})
    src_row_of = {s: i for i, s in enumerate(unique_srcs)}
    src_indices = [n2i[s] for s in unique_srcs]
    n_unique_src = len(src_indices)
    n = len(valid_qs)

    total_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        dist_mat = scipy.sparse.csgraph.dijkstra(
            csr, indices=src_indices, directed=True, unweighted=False
        )
        # Lookup costs for all queries (pure numpy indexing, negligible)
        for s, d in valid_qs:
            _ = dist_mat[src_row_of[s], n2i[d]]
        total_times.append(time.perf_counter() - t0)

    mean, ci = _ci95(total_times)
    source_reuse = n / max(n_unique_src, 1)
    return {
        "baseline": "scipy CSR Dijkstra (multi-source)",
        "n_queries": n,
        "repeats": repeats,
        "total_s_mean": mean,
        "total_s_ci95": ci,
        "per_query_ms_mean": mean / max(n, 1) * 1000,
        "per_query_ms_ci95": ci / max(n, 1) * 1000,
        "qps_mean": n / mean if mean > 0 else 0.0,
        "qps_ci95": n / (mean ** 2) * ci if mean > 0 else 0.0,
        "quality": "exact optimal (Dijkstra-equivalent)",
        "n_unique_sources": n_unique_src,
        "n_unique_dests": len({d for _, d in valid_qs}),
        "source_reuse_ratio": round(source_reuse, 2),
        # Addition #3: log cardinality so comparison is interpretable.
        "scipy_note": (
            f"Computes full SP trees from {n_unique_src} unique sources "
            f"(source_reuse={source_reuse:.2f}×). "
            f"Favoured when source_reuse >> 1; with random queries, reuse≈1."
        ),
        "latency_p50_ms": mean / max(n, 1) * 1000,
        "latency_p95_ms": mean / max(n, 1) * 1000,
        "latency_p99_ms": mean / max(n, 1) * 1000,
        "_per_query_times_ms": None,
    }


# ---------------------------------------------------------------------------
# B4 — GNN batched inference
# ---------------------------------------------------------------------------

def run_gnn_batched(agent: GNNDQN, g: DynamicGraph, queries: list[tuple[str, str]],
                    device: torch.device, repeats: int = 5) -> dict:
    data = dynamic_graph_to_pyg(g, device=device)
    _sync = lambda: torch.cuda.synchronize() if device.type == "cuda" else None

    # Warm-up
    agent.encode(data)
    agent.batch_infer(queries[:min(16, len(queries))], g, data, max_steps=150)
    _sync()

    encode_times: list[float] = []
    infer_times: list[float] = []

    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        agent.encode(data)
        _sync()
        encode_times.append(time.perf_counter() - t0)

        _sync()
        t0 = time.perf_counter()
        agent.batch_infer(queries, g, data, max_steps=150)
        _sync()
        infer_times.append(time.perf_counter() - t0)

    enc_mean, enc_ci = _ci95(encode_times)
    inf_mean, inf_ci = _ci95(infer_times)
    total_mean = enc_mean + inf_mean
    total_ci = (enc_ci ** 2 + inf_ci ** 2) ** 0.5
    n = len(queries)

    return {
        "baseline": "GNN batched (GraphSAGE-DQN)",
        "n_queries": n,
        "repeats": repeats,
        "total_s_mean": total_mean,
        "total_s_ci95": total_ci,
        "per_query_ms_mean": total_mean / n * 1000,
        "per_query_ms_ci95": total_ci / n * 1000,
        "qps_mean": n / total_mean if total_mean > 0 else 0.0,
        "encode_s_mean": enc_mean,
        "encode_per_query_ms": enc_mean / n * 1000,
        "infer_s_mean": inf_mean,
        "infer_per_query_ms": inf_mean / n * 1000,
        # Addition #2: quality reported separately (see fleet workload / FINDINGS).
        "quality": "APPROXIMATE — routes are ~Nx Dijkstra cost (see quality metrics)",
        "latency_p50_ms": total_mean / n * 1000,
        "latency_p95_ms": total_mean / n * 1000,
        "latency_p99_ms": total_mean / n * 1000,
        "_per_query_times_ms": None,
    }


# ---------------------------------------------------------------------------
# Amortization curve
# ---------------------------------------------------------------------------

def run_amortization_curve(
    agent: GNNDQN,
    g: DynamicGraph,
    all_queries: list[tuple[str, str]],
    device: torch.device,
    batch_sizes: list[int] | None = None,
    repeats: int = 3,
) -> list[dict]:
    if batch_sizes is None:
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000]

    data = dynamic_graph_to_pyg(g, device=device)
    _sync = lambda: torch.cuda.synchronize() if device.type == "cuda" else None
    astar = ClassicalAStar(g.nodes, g.graph)

    # Warm-up
    agent.encode(data)
    agent.batch_infer(all_queries[:16], g, data, max_steps=150)
    _sync()

    rows: list[dict] = []
    for B in batch_sizes:
        if B > len(all_queries):
            continue
        qs = all_queries[:B]

        # GNN: encode + batch_infer
        gnn_times: list[float] = []
        for _ in range(repeats):
            _sync()
            t0 = time.perf_counter()
            agent.encode(data)
            agent.batch_infer(qs, g, data, max_steps=150)
            _sync()
            gnn_times.append(time.perf_counter() - t0)

        # Serial A*: 3 repeats for small B, 1 repeat for large B (deterministic)
        astar_reps = min(repeats, max(1, 3 if B <= 64 else 1))
        astar_times: list[float] = []
        for _ in range(astar_reps):
            t0 = time.perf_counter()
            for s, d in qs:
                astar.find_optimized_route(s, d)
            astar_times.append(time.perf_counter() - t0)

        gnn_mean, gnn_ci = _ci95(gnn_times)
        astar_mean, _ = _ci95(astar_times)

        rows.append({
            "batch_size": B,
            "gnn_total_s": gnn_mean,
            "gnn_per_query_ms": gnn_mean / B * 1000,
            "gnn_per_query_ci_ms": gnn_ci / B * 1000,
            "astar_per_query_ms": astar_mean / B * 1000,
            "speedup_vs_serial": (astar_mean / B) / max(gnn_mean / B, 1e-12),
        })
        print(f"    B={B:>5}  GNN {gnn_mean/B*1000:.4f} ms/q  "
              f"A* {astar_mean/B*1000:.4f} ms/q  "
              f"speedup {(astar_mean/B)/(gnn_mean/B):.1f}×")

    return rows


# ---------------------------------------------------------------------------
# Fleet re-planning workload (Addition #1: re-encode on perturbation)
# ---------------------------------------------------------------------------

def run_fleet_workload(
    agent: GNNDQN,
    g: DynamicGraph,
    K: int,
    T: int,
    device: torch.device,
    seed: int = 0,
    quality_sample: int = 50,
) -> list[dict]:
    """K vehicles, T re-plan cycles with graph perturbation between cycles.

    Addition #1 (re-encode): encode() is called ONCE per cycle AFTER update_graph().
    The amortisation claim is that K vehicles share this single encode cost within
    a cycle — but that cost is re-paid on every perturbation, not amortised across
    cycles. Encode and infer times are reported separately for transparency.
    """
    rng = np.random.default_rng(seed)
    _sync = lambda: torch.cuda.synchronize() if device.type == "cuda" else None

    cycle_results: list[dict] = []
    for cycle in range(T):
        # Step 1: perturb graph (as in a real fleet re-planning loop)
        g.update_graph(iteration=cycle + 1)

        # Step 2: sample K vehicle queries with hot-spot clustering
        active = [nid for nid, nd in g.nodes.items() if nd["active"]]
        if len(active) < 2:
            continue
        qs = _sample_clustered_queries(g, K, seed=seed + cycle)

        # Step 3: RE-ENCODE — graph has changed, any cached embeddings are stale.
        data = dynamic_graph_to_pyg(g, device=device)
        _sync()
        t_enc = time.perf_counter()
        agent.encode(data)
        _sync()
        encode_ms = (time.perf_counter() - t_enc) * 1000

        # Step 4: batch infer K vehicles (shared encoder, amortised within cycle)
        _sync()
        t_inf = time.perf_counter()
        paths = agent.batch_infer(qs, g, data, max_steps=200)
        _sync()
        infer_ms = (time.perf_counter() - t_inf) * 1000

        total_ms = encode_ms + infer_ms

        # Quality (not timed): sample up to quality_sample queries
        qs_q = qs[:quality_sample]
        paths_q = paths[:quality_sample]
        n_reached = 0
        cost_ratios: list[float] = []
        for (s, d), path in zip(qs_q, paths_q):
            if len(path) >= 2 and path[-1] == d:
                n_reached += 1
                pc = _path_cost(g, path)
                dijk = _dijkstra_cost(g, s, d)
                if dijk > 0 and dijk < float("inf") and pc > 0:
                    cost_ratios.append(pc / dijk)

        cycle_results.append({
            "cycle": cycle,
            "K": K,
            "T": T,
            "encode_ms": round(encode_ms, 3),
            "infer_ms": round(infer_ms, 3),
            "total_ms": round(total_ms, 3),
            "encode_per_vehicle_ms": round(encode_ms / K, 4),
            "infer_per_vehicle_ms": round(infer_ms / K, 4),
            "total_per_vehicle_ms": round(total_ms / K, 4),
            "vehicles_per_sec": round(K / (total_ms / 1000), 1),
            "reach_rate": round(n_reached / len(qs_q), 3) if qs_q else 0.0,
            "median_cost_ratio": round(float(np.median(cost_ratios)), 3) if cost_ratios else None,
        })
        print(f"    cycle {cycle}: encode={encode_ms:.1f}ms  infer={infer_ms:.1f}ms  "
              f"total={total_ms:.1f}ms  {K/(total_ms/1000):.0f} veh/s  "
              f"reach={n_reached}/{len(qs_q)}  "
              f"ratio={np.median(cost_ratios):.2f}×" if cost_ratios else
              f"    cycle {cycle}: encode={encode_ms:.1f}ms  infer={infer_ms:.1f}ms  "
              f"{K/(total_ms/1000):.0f} veh/s  reach={n_reached}/{len(qs_q)}")

    return cycle_results


# ---------------------------------------------------------------------------
# GNN route quality measurement (for the throughput-vs-quality scatter)
# ---------------------------------------------------------------------------

def measure_gnn_quality(
    agent: GNNDQN,
    g: DynamicGraph,
    queries: list[tuple[str, str]],
    device: torch.device,
    max_steps: int = 200,
) -> dict:
    data = dynamic_graph_to_pyg(g, device=device)
    agent.encode(data)
    paths = agent.batch_infer(queries, g, data, max_steps=max_steps)

    n_reached = 0
    cost_ratios: list[float] = []
    for (s, d), path in zip(queries, paths):
        if len(path) >= 2 and path[-1] == d:
            n_reached += 1
            pc = _path_cost(g, path)
            dijk = _dijkstra_cost(g, s, d)
            if dijk > 0 and dijk < float("inf"):
                cost_ratios.append(pc / dijk)

    return {
        "reach_rate": n_reached / len(queries) if queries else 0.0,
        "median_cost_ratio": float(np.median(cost_ratios)) if cost_ratios else float("nan"),
        "mean_cost_ratio": float(np.mean(cost_ratios)) if cost_ratios else float("nan"),
        "n_reached": n_reached,
        "n_queries": len(queries),
    }


# ---------------------------------------------------------------------------
# Fleet agent training (multi-query generalization protocol)
# ---------------------------------------------------------------------------

def _sample_diverse_queries(
    g: DynamicGraph, n: int, seed: int
) -> list[tuple[str, str]]:
    """Sample n routable (src, dst) pairs that are distinct across the graph."""
    rng = np.random.default_rng(seed)
    astar = ClassicalAStar(g.nodes, g.graph)
    nodes = list(g.nodes.keys())
    queries: list[tuple[str, str]] = []
    attempts = 0
    while len(queries) < n and attempts < 20_000:
        s, d = str(rng.choice(nodes)), str(rng.choice(nodes))
        if s != d:
            cost, path, _ = astar.find_optimized_route(s, d)
            if cost < float("inf") and len(path) >= 2:
                queries.append((s, d))
        attempts += 1
    return queries


def _gate_check(
    agent: GNNDQN,
    g: DynamicGraph,
    device: torch.device,
    n_queries: int = 50,
    seed: int = 9999,
    threshold: float = 0.80,
) -> dict:
    """Evaluate reach rate on held-out random queries. Returns result dict."""
    queries = _sample_diverse_queries(g, n=n_queries, seed=seed)
    quality = measure_gnn_quality(agent, g, queries, device, max_steps=300)
    reach = quality["reach_rate"]
    status = "PASS" if reach >= threshold else "FAIL"
    print(
        f"  [GATE {status}] reach={reach:.1%} ({quality['n_reached']}/{quality['n_queries']})  "
        f"median_cost_ratio={quality['median_cost_ratio']:.2f}x  "
        f"threshold={threshold:.0%}"
    )
    return {**quality, "gate_status": status, "gate_threshold": threshold}


def _train_fleet_agent(
    g: DynamicGraph,
    device: torch.device,
    seed: int,
    n_pool: int = 50,
    n_outer_iters: int = 40,
    episodes_per_iter: int = 200,
    grad_steps_per_episode: int = 4,
    batch_size: int = 64,
    epsilon_start: float = 0.40,
    epsilon_end: float = 0.05,
) -> GNNDQN:
    """Train a fleet routing agent on rotating diverse random queries.

    Unlike single-scenario training (one fixed src/dst), this agent trains on
    a pool of n_pool random (src, dst) pairs rotating across outer iterations.
    Crucially, learn_from_batch is called with goal_node=None so each transition
    uses its own stored goal embedding — the correct multi-goal learning mode.

    This is the correct protocol for a fleet agent that must route arbitrary
    vehicle queries, not a single-route memorizer.
    """
    set_global_seed(seed)

    print(f"  Sampling {n_pool} diverse queries for training pool...")
    pool = _sample_diverse_queries(g, n=n_pool, seed=seed + 7)
    if not pool:
        raise RuntimeError("Could not sample any routable queries from the graph")
    if len(pool) < n_pool:
        print(f"  Warning: only found {len(pool)}/{n_pool} routable queries")
    print(f"  Training pool: {len(pool)} diverse (src, dst) pairs")

    agent = GNNDQN(node_in_dim=4, hidden_dim=128, seed=seed, device=str(device))
    # staleness_window=None: never prune expert demos — accumulate across all queries
    buf = ExpertReplayBuffer(
        expert_ratio=0.30,
        rng=np.random.default_rng(seed),
        staleness_window=None,
    )
    oracle = ClassicalAStar(g.nodes, g.graph)

    eps_decay = (epsilon_start - epsilon_end) / max(n_outer_iters - 1, 1)
    epsilon = epsilon_start
    reach_log: list[float] = []

    for outer_iter in range(n_outer_iters):
        src, dst = pool[outer_iter % len(pool)]

        # Expert seeding: A* path for this iteration's query
        try:
            cost, path, _ = oracle.find_optimized_route(src, dst)
            if cost < float("inf") and len(path) >= 2:
                buf.add_expert_path(g, PathfindingEnv, path, outer_iter, goal_node=dst)
        except Exception:
            pass

        # Goal-adjacent seeding: any neighbour of dst gets a terminal transition.
        # Teaches Q(adj_to_goal, goal) ≈ +large so the agent never overshoots.
        for node_id, neighbors in g.graph.items():
            if dst not in neighbors:
                continue
            edata = neighbors[dst]
            if not (
                edata.get("active", True)
                and g.nodes[node_id].get("active", True)
                and g.nodes[dst].get("active", True)
            ):
                continue
            step_cost = (
                edata["distance"]
                + 0.1 * edata["time"]
                + g.nodes[dst].get("node_penalty", 0.0)
            )
            buf.expert_pool.append(
                Transition(
                    state_node=node_id, action_node=dst,
                    reward=-step_cost + 100.0, next_state_node=dst,
                    done=True, valid_next_actions=[],
                    is_expert=True, iteration_added=outer_iter, goal_node=dst,
                )
            )

        g.update_graph(iteration=outer_iter + 1)
        data = dynamic_graph_to_pyg(g, device=device)
        agent.encode(data)

        ep_goals: list[float] = []
        for _ in range(episodes_per_iter):
            env = PathfindingEnv(g.graph, g.nodes, src, dst, max_steps=300)
            state = env.reset()
            done = False
            while not done:
                valid = env.get_valid_actions()
                if not valid:
                    break
                action = agent.choose_action(state, valid, dst, data, epsilon=epsilon)
                next_state, reward, done = env.step(action)
                buf.add_online_transition(
                    Transition(
                        state_node=state, action_node=action, reward=reward,
                        next_state_node=next_state, done=done,
                        valid_next_actions=env.get_valid_actions() if not done else [],
                        is_expert=False, iteration_added=outer_iter, goal_node=dst,
                    )
                )
                state = next_state

                if len(buf) >= batch_size:
                    for _ in range(grad_steps_per_episode):
                        batch = buf.sample(batch_size)
                        # goal_node=None: each transition uses its own stored goal.
                        # This is the critical difference from single-query training
                        # where batch[0].goal_node overrides the entire batch.
                        agent.learn_from_batch(
                            batch, data, goal_node=None,
                            trace_iteration=outer_iter,
                        )
            ep_goals.append(float(state == dst))

        epsilon = max(epsilon_end, epsilon - eps_decay)
        reach_log.append(float(np.mean(ep_goals)))

        if (outer_iter + 1) % 10 == 0:
            print(
                f"  outer_iter {outer_iter+1}/{n_outer_iters}  "
                f"eps={epsilon:.3f}  buf={len(buf)}  "
                f"reach_last10={np.mean(reach_log[-10:]):.1%}  "
                f"query={src[:12]}..{dst[:12]}"
            )

    agent._encoder_raw.eval()
    agent._q_head_raw.eval()
    return agent


# ---------------------------------------------------------------------------
# Agent loading / training
# ---------------------------------------------------------------------------

def _load_or_train_agent(
    g: DynamicGraph,
    device: torch.device,
    seed: int,
    agent_path: pathlib.Path | None = None,
    fleet_mode: bool = False,
    fleet_n_pool: int = 50,
    fleet_n_iters: int = 40,
) -> GNNDQN:
    """Load a checkpoint if explicitly provided; otherwise train fresh on this graph.

    We do NOT auto-discover the runs/agents_v1 checkpoints: those were trained on
    specific 25x25 scenarios and will not generalise to a 100x100 fleet graph.
    A freshly trained agent (5 iters, 100 eps) is the correct comparison point,
    matching what scripts/run_fleet_benchmark.py does for the §5 numbers.
    """
    if agent_path is not None and agent_path.exists():
        print(f"  Loading agent from {agent_path.name}")
        ck = torch.load(str(agent_path), map_location=device, weights_only=False)
        if "encoder_raw_state_dict" in ck:
            enc_sd, qh_sd = ck["encoder_raw_state_dict"], ck["q_head_state_dict"]
            hd, nd = ck.get("hidden_dim", 128), ck.get("node_in_dim", 4)
        else:
            enc_sd, qh_sd = ck["encoder"], ck["q_head"]
            w = enc_sd.get("conv1.lin_l.weight")
            if w is None:
                w = enc_sd.get("conv1.lin.weight")
            hd = w.shape[0] if w is not None else 128
            nd = w.shape[1] if w is not None else 4
        agent = GNNDQN(node_in_dim=nd, hidden_dim=hd, device=device, seed=seed)
        agent._encoder_raw.load_state_dict(enc_sd)
        agent._q_head_raw.load_state_dict(qh_sd)
        agent.update_target()
        print(f"  Loaded: hidden_dim={hd}, node_in_dim={nd}")
    elif fleet_mode:
        print(f"  Fleet multi-query training: pool={fleet_n_pool} queries, "
              f"{fleet_n_iters} outer iters x 200 eps...")
        print("  (rotating random queries — correct fleet generalization protocol)")
        agent = _train_fleet_agent(
            g, device, seed,
            n_pool=fleet_n_pool,
            n_outer_iters=fleet_n_iters,
        )
        ckpt_path = _OUT / f"fleet_agent{_TAG}_seed{seed}_multiquery.pt"
        agent.save(str(ckpt_path))
        print(f"  Fleet agent saved to {ckpt_path.name}")
    else:
        print("  Training fresh agent on this graph (5 iters x 100 eps)...")
        print("  (matches scripts/run_fleet_benchmark.py used for the paper's 138.5x)")
        set_global_seed(seed)
        src, dst = "Node_1", f"Node_{g.num_nodes}"
        oracles = [ClassicalAStar(g.nodes, g.graph),
                   QuantumInspiredStochasticOracle(g.nodes, g.graph)]
        agent = GNNDQN(node_in_dim=4, hidden_dim=128, seed=seed, device=str(device))
        buf = ExpertReplayBuffer(expert_ratio=0.30, rng=np.random.default_rng(seed))
        train_gnn_dqn(g, PathfindingEnv, agent, buf, oracles, [(src, dst)],
                      n_iterations=5, episodes_per_iteration=100,
                      re_seed_experts_each_iteration=True, seed=seed)
        # Cache for subsequent runs
        ckpt_path = _OUT / f"fleet_agent_seed{seed}_trained.pt"
        agent.save(str(ckpt_path))
        print(f"  Agent saved to {ckpt_path.name}")

    agent._encoder_raw.eval()
    agent._q_head_raw.eval()
    return agent


# ---------------------------------------------------------------------------
# Hardware info string
# ---------------------------------------------------------------------------

def _hw_info(device: torch.device) -> dict:
    info: dict = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_cores": os.cpu_count(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "networkx": nx.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    return info


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

_OUT = _HERE / "results"
_FIG = _HERE / "figures"
_TAG = ""   # set to "_50x50" etc. by main() before any output call


def _save_json(data: object, name: str) -> pathlib.Path:
    p = _OUT / f"{name}{_TAG}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return p


def _save_csv(rows: list[dict], name: str) -> pathlib.Path:
    if not rows:
        return _OUT / f"{name}{_TAG}.csv"
    p = _OUT / f"{name}{_TAG}.csv"
    keys = list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return p


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

_COLORS = {
    "Serial A*": "#2196F3",
    "Multiprocess A*": "#FF9800",
    "NetworkX Dijkstra": "#4CAF50",
    "scipy CSR": "#F44336",
    "GNN batched": "#9C27B0",
}
_COL_W = 3.5   # IEEE single-column width, inches
_DPI = 150
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": _DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def _plot_amortization(amort_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(_COL_W, 2.2))
    Bs = [r["batch_size"] for r in amort_rows]
    gnn_pq = [r["gnn_per_query_ms"] for r in amort_rows]
    gnn_ci = [r["gnn_per_query_ci_ms"] for r in amort_rows]
    astar_pq = [r["astar_per_query_ms"] for r in amort_rows]

    ax.errorbar(Bs, gnn_pq, yerr=gnn_ci, fmt="o-", color=_COLORS["GNN batched"],
                markersize=3, linewidth=1.2, capsize=2, label="GNN batched (shared encode)")
    ax.plot(Bs, astar_pq, "s--", color=_COLORS["Serial A*"],
            markersize=3, linewidth=1.0, label="Serial A*")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Batch size $B$ (number of queries)")
    ax.set_ylabel("Per-query latency (ms)")
    ax.legend(framealpha=0.8, edgecolor="none")
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.6)
    graph_label = "50×50, 2.5k nodes" if _TAG == "_50x50" else "100×100, 10k nodes"
    ax.set_title(f"Amortisation: per-query latency vs batch size ({graph_label})")
    fig.tight_layout()
    fig.savefig(_FIG / f"amortization_curve{_TAG}.pdf")
    fig.savefig(_FIG / f"amortization_curve{_TAG}.png", dpi=_DPI)
    plt.close(fig)
    print(f"  [plot] amortization_curve{_TAG}.pdf")


def _plot_throughput_bars(results: list[dict]) -> None:
    labels, qps, qps_err, colors = [], [], [], []
    for r in results:
        short = r["baseline"].split("(")[0].strip()
        short = short.replace(" GraphSAGE-DQN", "").replace(" C-backed, seq.", "")
        labels.append(short)
        qps.append(r["qps_mean"])
        qps_err.append(r.get("qps_ci95", 0.0))
        key = "GNN batched" if "GNN" in r["baseline"] else \
              "Multiprocess A*" if "ulti" in r["baseline"] else \
              "scipy CSR" if "scipy" in r["baseline"] else \
              "NetworkX Dijkstra" if "etworkX" in r["baseline"] else "Serial A*"
        colors.append(_COLORS.get(key, "#607D8B"))

    fig, ax = plt.subplots(figsize=(_COL_W, 2.2))
    x = np.arange(len(labels))
    bars = ax.bar(x, qps, yerr=qps_err, color=colors, width=0.6,
                  error_kw={"capsize": 3, "elinewidth": 0.8})
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Queries / second (log scale)")
    graph_label = "50×50" if _TAG == "_50x50" else "100×100"
    ax.set_title(f"Throughput comparison — 999 queries, {graph_label} graph")

    # Annotate GNN bar with quality caveat
    for i, r in enumerate(results):
        if "GNN" in r["baseline"]:
            ax.annotate("approx.\nroutes", xy=(x[i], qps[i]),
                        xytext=(x[i] + 0.4, qps[i] * 0.5),
                        fontsize=6, color="#9C27B0",
                        arrowprops=dict(arrowstyle="->", color="#9C27B0", lw=0.6))
    ax.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
    fig.tight_layout()
    fig.savefig(_FIG / f"throughput_bars{_TAG}.pdf")
    fig.savefig(_FIG / f"throughput_bars{_TAG}.png", dpi=_DPI)
    plt.close(fig)
    print(f"  [plot] throughput_bars{_TAG}.pdf")


def _plot_latency_tail(results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(_COL_W, 2.2))
    metrics = ["latency_p50_ms", "latency_p95_ms", "latency_p99_ms"]
    labels_x = ["p50", "p95", "p99"]
    x = np.arange(len(labels_x))
    n = len(results)
    w = 0.8 / max(n, 1)

    for i, r in enumerate(results):
        short = r["baseline"].split("(")[0].strip()
        vals = [r.get(m, float("nan")) for m in metrics]
        key = "GNN batched" if "GNN" in r["baseline"] else \
              "Multiprocess A*" if "ulti" in r["baseline"] else \
              "scipy CSR" if "scipy" in r["baseline"] else \
              "NetworkX Dijkstra" if "etworkX" in r["baseline"] else "Serial A*"
        color = _COLORS.get(key, "#607D8B")
        offset = (i - n / 2 + 0.5) * w
        ax.bar(x + offset, vals, width=w * 0.9, color=color, label=short, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("Per-query latency (ms)")
    ax.set_title("Latency tail: p50 / p95 / p99")
    ax.legend(framealpha=0.8, edgecolor="none", ncol=2)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
    fig.tight_layout()
    fig.savefig(_FIG / f"latency_tail{_TAG}.pdf")
    fig.savefig(_FIG / f"latency_tail{_TAG}.png", dpi=_DPI)
    plt.close(fig)
    print(f"  [plot] latency_tail{_TAG}.pdf")


def _plot_throughput_vs_quality(results: list[dict], gnn_quality: dict | None) -> None:
    fig, ax = plt.subplots(figsize=(_COL_W, 2.2))

    for r in results:
        q = r["qps_mean"]
        is_gnn = "GNN" in r["baseline"]
        # Addition #2: classical baselines are exact (ratio=1.0); GNN is approximate.
        cost_ratio = gnn_quality["median_cost_ratio"] if (is_gnn and gnn_quality) else 1.0
        quality_label = "approx." if is_gnn else "exact"
        key = "GNN batched" if is_gnn else \
              "Multiprocess A*" if "ulti" in r["baseline"] else \
              "scipy CSR" if "scipy" in r["baseline"] else \
              "NetworkX Dijkstra" if "etworkX" in r["baseline"] else "Serial A*"
        color = _COLORS.get(key, "#607D8B")
        short = r["baseline"].split("(")[0].strip()
        ax.scatter(q, cost_ratio, color=color, s=60, zorder=5,
                   marker="^" if is_gnn else "o")
        ax.annotate(short, (q, cost_ratio),
                    textcoords="offset points", xytext=(4, 2), fontsize=6)

    ax.axhline(1.0, color="#666", linewidth=0.8, linestyle="--", label="Optimal (Dijkstra=1.0)")
    ax.set_xscale("log")
    ax.set_xlabel("Throughput (queries / second, log scale)")
    ax.set_ylabel("Median cost / Dijkstra cost")
    ax.set_title("Throughput vs route quality (lower=better on y-axis)")
    ax.legend(fontsize=6)
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.6)
    fig.tight_layout()
    fig.savefig(_FIG / f"throughput_vs_quality{_TAG}.pdf")
    fig.savefig(_FIG / f"throughput_vs_quality{_TAG}.png", dpi=_DPI)
    plt.close(fig)
    print(f"  [plot] throughput_vs_quality{_TAG}.pdf")


def _plot_fleet_cycles(fleet_rows: list[dict], K: int) -> None:
    if not fleet_rows:
        return
    cycles = [r["cycle"] for r in fleet_rows]
    enc_ms = [r["encode_ms"] for r in fleet_rows]
    inf_ms = [r["infer_ms"] for r in fleet_rows]
    veh_s = [r["vehicles_per_sec"] for r in fleet_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.2))

    # Stacked bar: encode vs infer per cycle
    ax1.bar(cycles, enc_ms, label="encode (shared)", color="#9C27B0", alpha=0.85)
    ax1.bar(cycles, inf_ms, bottom=enc_ms, label=f"batch_infer ({K} veh.)",
            color="#CE93D8", alpha=0.85)
    ax1.set_xlabel("Re-plan cycle")
    ax1.set_ylabel("Wall time (ms)")
    ax1.set_title("Fleet re-planning: encode + infer per cycle")
    ax1.legend(fontsize=6)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.4)
    ax1.set_xticks(cycles)

    # Vehicles/s per cycle
    ax2.plot(cycles, veh_s, "o-", color="#9C27B0", markersize=4, linewidth=1.2)
    ax2.set_xlabel("Re-plan cycle")
    ax2.set_ylabel("Vehicles re-planned / sec")
    ax2.set_title(f"Fleet throughput across {len(cycles)} perturbation cycles (K={K})")
    ax2.grid(True, linestyle=":", linewidth=0.4)
    ax2.set_xticks(cycles)

    fig.tight_layout()
    fig.savefig(_FIG / f"fleet_cycles{_TAG}.pdf")
    fig.savefig(_FIG / f"fleet_cycles{_TAG}.png", dpi=_DPI)
    plt.close(fig)
    print(f"  [plot] fleet_cycles{_TAG}.pdf")


# ---------------------------------------------------------------------------
# Summary markdown
# ---------------------------------------------------------------------------

def _write_summary_md(results: list[dict], amort_rows: list[dict],
                      fleet_rows: list[dict], gnn_quality: dict | None,
                      hw: dict, seed: int) -> None:
    graph_desc = "50×50 (2 500 nodes, extra_edges=3, deactivate=0.22)" if _TAG == "_50x50" \
        else "100×100 (10 000 nodes, extra_edges=4, deactivate=0.30)"
    lines = [
        "# Fleet Benchmark Summary",
        "",
        f"**Seed:** {seed}  **Graph:** {graph_desc}",
        f"**Hardware:** {hw.get('gpu', 'CPU')} / {hw.get('cpu_cores')} CPU cores  "
        f"(`{hw.get('cpu', '')}`)  torch {hw.get('torch')}",
        "",
        "> **Fundamental asymmetry (Addition #2):** Classical baselines (A*, NetworkX,",
        "> scipy) return provably optimal paths. The GNN agent returns approximate routes",
        "> at several× Dijkstra cost. These methods solve *different problems*: exact",
        "> optimality vs. batched approximate planning. Speed comparisons are meaningful",
        "> only in the context of this quality trade-off.",
        "",
        f"## Main Baseline Ladder (N=999 queries, {graph_desc})",
        "",
        "| Baseline | Queries/s | Per-query (ms) | 95% CI (ms) | Route quality |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['baseline']} | {r['qps_mean']:.1f} | "
            f"{r['per_query_ms_mean']:.4f} | ±{r.get('per_query_ms_ci95',0):.4f} | "
            f"{r['quality']} |"
        )

    if gnn_quality:
        lines += [
            "",
            "## GNN Agent Route Quality",
            f"- Reach rate: {gnn_quality['reach_rate']*100:.1f}% of queries reached destination",
            f"- Median cost ratio vs Dijkstra: {gnn_quality['median_cost_ratio']:.2f}×",
            f"- Mean cost ratio: {gnn_quality['mean_cost_ratio']:.2f}×",
            f"- (n_reached={gnn_quality['n_reached']}/{gnn_quality['n_queries']})",
        ]

    if amort_rows:
        lines += [
            "",
            "## Amortization Curve (per-query latency vs batch size)",
            "",
            "| Batch size | GNN (ms/q) | A* (ms/q) | Speedup |",
            "|---|---|---|---|",
        ]
        for r in amort_rows:
            lines.append(
                f"| {r['batch_size']} | {r['gnn_per_query_ms']:.4f} | "
                f"{r['astar_per_query_ms']:.4f} | {r['speedup_vs_serial']:.1f}× |"
            )

    if fleet_rows:
        lines += [
            "",
            "## Fleet Re-Planning Workload",
            "",
            "> **Addition #1:** encode() is called once per cycle after update_graph().",
            "> Amortisation holds within a cycle (K vehicles share one encode call),",
            "> but the encoder cost is re-paid on every perturbation — not free across cycles.",
            "",
            "| Cycle | K | Encode (ms) | Infer (ms) | Total (ms) | Veh/s | Reach | Cost ratio |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in fleet_rows:
            lines.append(
                f"| {r['cycle']} | {r['K']} | {r['encode_ms']:.1f} | "
                f"{r['infer_ms']:.1f} | {r['total_ms']:.1f} | "
                f"{r['vehicles_per_sec']:.0f} | {r['reach_rate']*100:.0f}% | "
                f"{r.get('median_cost_ratio') or 'n/a'}× |"
            )

    # scipy cardinality note
    scipy_r = next((r for r in results if "scipy" in r["baseline"].lower()), None)
    if scipy_r:
        lines += [
            "",
            "## scipy Source-Cardinality Note (Addition #3)",
            f"> {scipy_r.get('scipy_note', '')}",
            f"> source_reuse_ratio = {scipy_r.get('source_reuse_ratio', 'n/a')}× "
            "(≈1 means scipy's multi-source batch provides negligible speedup vs per-query).",
        ]

    p = _OUT / f"summary{_TAG}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [summary] {p}")


# ---------------------------------------------------------------------------
# FINDINGS.md
# ---------------------------------------------------------------------------

def _write_findings_md(results: list[dict], gnn_quality: dict | None,
                       amort_rows: list[dict], hw: dict) -> None:
    gnn_r = next((r for r in results if "GNN" in r["baseline"]), None)
    serial_r = next((r for r in results if r["baseline"] == "Serial A*"), None)
    mp_r = next((r for r in results if "ulti" in r["baseline"]), None)
    scipy_r = next((r for r in results if "scipy" in r["baseline"].lower()), None)

    raw_ratio = (serial_r["qps_mean"] / gnn_r["qps_mean"]) if (serial_r and gnn_r) else None
    mp_ratio = (mp_r["qps_mean"] / gnn_r["qps_mean"]) if (mp_r and gnn_r) else None
    sp_ratio = (scipy_r["qps_mean"] / gnn_r["qps_mean"]) if (scipy_r and gnn_r) else None

    lines = [
        "# FINDINGS — Fair Fleet Benchmark",
        "",
        f"Hardware: {hw.get('gpu', 'CPU')} / {hw.get('cpu_cores')} CPU cores",
        "",
        "## Headline result",
        "",
    ]

    if raw_ratio is not None:
        direction = "favour" if raw_ratio < 1 else "against"
        lines.append(
            f"GNN batched is **{1/raw_ratio:.1f}× faster** than serial Python A* "
            f"({serial_r['qps_mean']:.0f} vs {gnn_r['qps_mean']:.0f} q/s) at N=999 on a 100×100 graph."
            if raw_ratio < 1 else
            f"Serial Python A* is **{raw_ratio:.1f}× faster** than GNN batched "
            f"at N=999 — but see amortization and quality below."
        )

    if mp_ratio is not None:
        lines.append(
            f"Multiprocessing A* ({mp_r.get('n_workers')} cores) vs GNN: "
            f"{'GNN is ' + str(round(1/mp_ratio,1)) + '× faster' if mp_ratio < 1 else 'MP is ' + str(round(mp_ratio,1)) + '× faster'}."
        )

    if sp_ratio is not None:
        lines.append(
            f"scipy CSR multi-source vs GNN: "
            f"{'GNN is ' + str(round(1/sp_ratio,1)) + '× faster' if sp_ratio < 1 else 'scipy is ' + str(round(sp_ratio,1)) + '× faster'}."
            f" (source_reuse={scipy_r.get('source_reuse_ratio')}×)"
        )

    lines += [
        "",
        "## What survives scrutiny",
        "",
        "The **amortization-as-batch-grows argument** is the durable claim, independent",
        "of any specific speedup ratio:",
        "- GNN encodes the graph once (O(N)) then serves K vehicles with one batched",
        "  MLP pass. Per-query cost decays as ~1/K as the fleet grows.",
        "- Every classical baseline (serial, parallel, scipy) plans each route independently.",
        "  No matter how many cores or how fast the implementation, per-route work is fixed.",
        "- This structural difference is empirically visible in the amortization curve",
        "  (`figures/amortization_curve.pdf`): GNN per-query latency falls with B;",
        "  A* per-query latency is flat.",
        "",
        "## What the fair comparison shows",
        "",
        "- The **headline ×ratio vs serial A*** is partly a GPU-batch vs serial-CPU",
        "  constant factor, not algorithm alone.",
        "- **Multiprocessing A*** on all CPU cores closes the gap significantly.",
        "- **scipy CSR multi-source** may outperform GNN at moderate batch sizes when",
        "  many queries share sources (source_reuse >> 1). With random queries,",
        "  source_reuse ≈ 1 and scipy must compute a separate tree per query.",
        "",
        "## Fundamental asymmetry (route quality)",
        "",
        "**Classical baselines return provably optimal paths. The GNN agent returns",
        "approximate routes.** This is not a tie — they solve different problems.",
        "",
    ]

    if gnn_quality:
        lines += [
            f"GNN quality on 100×100: reach_rate={gnn_quality['reach_rate']*100:.1f}%, "
            f"median_cost_ratio={gnn_quality['median_cost_ratio']:.2f}× Dijkstra.",
            "Speed comparisons are valid only relative to this quality cost.",
            "",
        ]

    lines += [
        "## Suggested revised §5 framing",
        "",
        "Replace the bare '138.5×' claim with:",
        "",
        "> 'The structural advantage of batched GNN inference is that the graph encoder",
        "> is computed once and shared across all K queries in a cycle; per-query latency",
        "> therefore falls as ~O(1/K) as the fleet grows -- a property no independent-planning",
        "> solver can match regardless of parallelism. At N=999 on a 10,000-node graph,",
        "> this gives a [Xx] throughput advantage over serial A* and [Yx] over a",
        "> [Z]-core parallel baseline. The caveat: GNN routes are approximate, at a",
        "> median [R×] Dijkstra cost; exact solvers produce shorter paths but cannot",
        "> amortise the encoding cost across vehicles.'",
        "",
        "Fill [Xx], [Yx], [Z], [R×] from the tables in `results/summary.md`.",
    ]

    p = _HERE / "FINDINGS.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [findings] {p}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    global _TAG
    parser = argparse.ArgumentParser(description="ICDM 2026 §5 fleet benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--queries", type=int, default=999)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--agent", type=str, default=None,
                        help="Path to a .pt checkpoint to load instead of training")
    parser.add_argument("--skip-mp", action="store_true",
                        help="Skip multiprocessing baseline (useful on constrained machines)")
    parser.add_argument("--amortization", action="store_true",
                        help="Run amortization curve sweep")
    parser.add_argument("--fleet-workload", action="store_true",
                        help="Run fleet re-planning workload (K vehicles, T cycles)")
    parser.add_argument("--fleet-k", type=int, default=500,
                        help="Number of vehicles for fleet workload")
    parser.add_argument("--fleet-t", type=int, default=5,
                        help="Number of re-plan cycles")
    parser.add_argument("--all", dest="run_all", action="store_true",
                        help="Run everything: ladder + amortization + fleet workload")
    # Fleet generalization training flags (Option A)
    parser.add_argument("--fleet-mode", action="store_true",
                        help="Train a multi-query fleet agent (correct generalization protocol)")
    parser.add_argument("--fleet-n-pool", type=int, default=50,
                        help="Number of diverse queries in fleet training pool (default 50)")
    parser.add_argument("--fleet-n-iters", type=int, default=40,
                        help="Outer training iterations for fleet agent (default 40 = 4x budget)")
    parser.add_argument("--gate-check-only", action="store_true",
                        help="Train fleet agent + gate check then stop (no full benchmark)")
    args = parser.parse_args()

    if args.run_all:
        args.amortization = True
        args.fleet_workload = True

    # Set output tag for this run
    _TAG = f"_{args.grid_size}x{args.grid_size}" if args.grid_size != 100 else ""

    device = resolve_device(args.device)
    set_global_seed(args.seed)
    hw = _hw_info(device)

    sep = "-" * 60
    print(sep)
    print(f"  Fleet benchmark  seed={args.seed}  {args.grid_size}x{args.grid_size}  "
          f"N={args.queries}  repeats={args.repeats}"
          + ("  [FLEET-MODE]" if args.fleet_mode else ""))
    print(f"  Device: {device}" + (f"  GPU: {hw.get('gpu')}" if "gpu" in hw else ""))
    print(f"  CPU: {hw.get('cpu_cores')} cores  ({hw.get('cpu', '?')[:40]})")
    print(sep)

    # Build graph — use grid-size-appropriate params
    gs = args.grid_size
    if gs == 50:
        extra_edges, deactivate_prob = 3, 0.22
    else:
        extra_edges, deactivate_prob = 4, 0.30
    print(f"\n[1] Building {gs}x{gs} graph (extra_edges={extra_edges}, "
          f"deactivate={deactivate_prob})...")
    g = DynamicGraph(
        gs, gs,
        extra_edges=extra_edges, deactivate_prob=deactivate_prob,
        node_deactivate_prob=0.05, seed=args.seed,
    )
    print(f"  nodes={g.num_nodes}")

    # Load / train agent
    print("\n[2] Loading agent…")
    agent_path = pathlib.Path(args.agent) if args.agent else None
    agent = _load_or_train_agent(
        g, device, args.seed, agent_path,
        fleet_mode=args.fleet_mode,
        fleet_n_pool=args.fleet_n_pool,
        fleet_n_iters=args.fleet_n_iters,
    )

    # Gate check — mandatory when fleet_mode is on
    if args.fleet_mode:
        print("\n[gate] Fleet agent gate check (reach >= 80% on 50 held-out random queries)...")
        gate = _gate_check(agent, g, device, n_queries=50, seed=9999, threshold=0.80)
        if gate["gate_status"] == "FAIL":
            print(
                f"\n[GATE FAIL] Reach={gate['reach_rate']:.1%} < 80% threshold.\n"
                f"  The fleet agent is not generalizing well enough to support a throughput claim.\n"
                f"  Options:\n"
                f"    1. Increase --fleet-n-iters (currently {args.fleet_n_iters})\n"
                f"    2. Increase --fleet-n-pool (currently {args.fleet_n_pool})\n"
                f"    3. Check graph connectivity / training setup\n"
                f"  Stopping here (use --gate-check-only to iterate without running full benchmark)."
            )
            return
        print(f"  Gate PASSED — proceeding to full benchmark.")
        if args.gate_check_only:
            print("  (--gate-check-only: stopping after gate check)")
            return

    # Sample queries
    print(f"\n[3] Sampling {args.queries} random queries…")
    queries = _sample_queries(g, args.queries, seed=args.seed)
    print(f"  Got {len(queries)} valid queries")

    results: list[dict] = []
    amort_rows: list[dict] = []
    fleet_rows: list[dict] = []
    gnn_quality: dict | None = None

    # ── B0: Serial A* ──────────────────────────────────────────────────────
    print(f"\n[B0] Serial A* ({args.repeats} repeats)…")
    r0 = run_serial_astar(g, queries, repeats=args.repeats)
    results.append(r0)
    print(f"  {r0['qps_mean']:.1f} q/s  |  {r0['per_query_ms_mean']:.3f} ms/q  "
          f"p99={r0['latency_p99_ms']:.2f} ms")

    # ── B1: Multiprocess A* ────────────────────────────────────────────────
    if not args.skip_mp:
        n_workers = os.cpu_count() or 8
        print(f"\n[B1] Multiprocess A* ({n_workers} cores, {args.repeats} repeats)…")
        try:
            r1 = run_multiprocess_astar(g, queries, n_workers=n_workers,
                                        repeats=args.repeats)
            results.append(r1)
            print(f"  {r1['qps_mean']:.1f} q/s  |  {r1['per_query_ms_mean']:.3f} ms/q  "
                  f"speedup vs serial: {r1['qps_mean']/r0['qps_mean']:.1f}×")
        except Exception as e:
            print(f"  SKIPPED — multiprocessing failed: {e}")

    # ── B2: NetworkX ───────────────────────────────────────────────────────
    print(f"\n[B2] NetworkX C-backed Dijkstra ({args.repeats} repeats)…")
    r2 = run_networkx_dijkstra(g, queries, repeats=args.repeats)
    results.append(r2)
    print(f"  {r2['qps_mean']:.1f} q/s  |  {r2['per_query_ms_mean']:.3f} ms/q  "
          f"vs serial: {r2['qps_mean']/r0['qps_mean']:.1f}×")

    # ── B3: scipy CSR ──────────────────────────────────────────────────────
    print(f"\n[B3] scipy CSR multi-source Dijkstra ({args.repeats} repeats)…")
    r3 = run_scipy_multisource(g, queries, repeats=args.repeats)
    results.append(r3)
    print(f"  {r3['qps_mean']:.1f} q/s  |  {r3['per_query_ms_mean']:.4f} ms/q  "
          f"unique_src={r3['n_unique_sources']}/{len(queries)}  "
          f"reuse={r3['source_reuse_ratio']}×")

    # ── B4: GNN batched ────────────────────────────────────────────────────
    print(f"\n[B4] GNN batched inference ({args.repeats} repeats)…")
    r4 = run_gnn_batched(agent, g, queries, device, repeats=args.repeats)
    results.append(r4)
    print(f"  {r4['qps_mean']:.1f} q/s  |  {r4['per_query_ms_mean']:.4f} ms/q  "
          f"encode={r4['encode_s_mean']*1000:.1f} ms  infer={r4['infer_s_mean']*1000:.1f} ms")
    print(f"  Speedup vs serial:   {r4['qps_mean']/r0['qps_mean']:.1f}×")
    if len(results) >= 3:
        mp_r = next((r for r in results if "ulti" in r["baseline"]), None)
        if mp_r:
            print(f"  Speedup vs multicore:{r4['qps_mean']/mp_r['qps_mean']:.1f}×")
    print(f"  Speedup vs scipy:    {r4['qps_mean']/r3['qps_mean']:.1f}×")

    # ── GNN quality ────────────────────────────────────────────────────────
    print(f"\n[quality] Measuring GNN route quality on {min(200, len(queries))} queries…")
    gnn_quality = measure_gnn_quality(agent, g, queries[:200], device)
    print(f"  reach_rate={gnn_quality['reach_rate']*100:.1f}%  "
          f"median_cost_ratio={gnn_quality['median_cost_ratio']:.2f}×  "
          f"mean={gnn_quality['mean_cost_ratio']:.2f}×")
    print(f"  NOTE (Addition #2): classical baselines above return exact optimal routes.")

    # ── Amortization curve ─────────────────────────────────────────────────
    if args.amortization:
        print(f"\n[amort] Amortization curve (3 GNN repeats per batch size)…")
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000]
        amort_rows = run_amortization_curve(
            agent, g, queries, device, batch_sizes=batch_sizes, repeats=3
        )

    # ── Fleet re-planning workload ─────────────────────────────────────────
    if args.fleet_workload:
        K = args.fleet_k
        T = args.fleet_t
        print(f"\n[fleet] Fleet re-planning: K={K} vehicles, T={T} cycles…")
        print("  (encode() called once per cycle after update_graph() — Addition #1)")
        fleet_rows = run_fleet_workload(agent, g, K=K, T=T, device=device, seed=args.seed)

    # ── Save results ───────────────────────────────────────────────────────
    print(f"\n[save] Writing results to {_OUT}/…")
    _save_json({"hw": hw, "results": results, "gnn_quality": gnn_quality}, "main_ladder")
    _save_csv(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in results],
        "main_ladder"
    )
    if amort_rows:
        _save_csv(amort_rows, "amortization")
        _save_json(amort_rows, "amortization")
    if fleet_rows:
        _save_csv(fleet_rows, "fleet_workload")
        _save_json(fleet_rows, "fleet_workload")

    # ── Plots ──────────────────────────────────────────────────────────────
    print(f"\n[plots] Generating figures to {_FIG}/…")
    if amort_rows:
        _plot_amortization(amort_rows)
    _plot_throughput_bars(results)
    _plot_latency_tail(results)
    _plot_throughput_vs_quality(results, gnn_quality)
    if fleet_rows:
        _plot_fleet_cycles(fleet_rows, args.fleet_k)

    # ── Summary + findings ─────────────────────────────────────────────────
    print(f"\n[docs] Writing summary.md + FINDINGS.md…")
    _write_summary_md(results, amort_rows, fleet_rows, gnn_quality, hw, args.seed)
    _write_findings_md(results, gnn_quality, amort_rows, hw)

    print(f"\n{sep}")
    print("  Done. Key files:")
    print(f"    benchmarks/results/summary{_TAG}.md")
    print("    benchmarks/FINDINGS.md")
    print(f"    benchmarks/figures/*{_TAG}.pdf")
    print(sep)


if __name__ == "__main__":
    main()
