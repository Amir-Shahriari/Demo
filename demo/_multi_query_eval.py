"""Check 1: evaluate pre-trained 25x25 warm/cold agents on 5 seed-42 scenarios.

These are the SAME scenarios the committed sweep_phase3_final.json used for seed=42.
The agents (warm_25x25.pt, cold_25x25.pt) were trained on scenario s0 only —
this is a transfer check to see if warm has learned anything that generalises,
NOT a re-run of the exact committed protocol (which trains a fresh agent per cell).

Eval graph state: Fix A — for each scenario, rebuild DynamicGraph(seed=grid_seed)
and advance 5 iterations to match the state the agents trained against.
"""
import heapq
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.eval.scenario_sampler import sample_scenarios

GRID_TEMPLATE = {
    "grid_width": 25, "grid_height": 25,
    "extra_edges": 2, "deactivate_prob": 0.15,
}
N_ITERS = 5


def load_agent(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    agent = GNNDQN(node_in_dim=ck["node_in_dim"], hidden_dim=ck["hidden_dim"],
                   device=device, seed=0)
    agent._encoder_raw.load_state_dict(ck["encoder_raw_state_dict"])
    agent._q_head_raw.load_state_dict(ck["q_head_state_dict"])
    agent.update_target()
    agent._encoder_raw.eval()
    agent._q_head_raw.eval()
    return agent


def rebuild_graph(grid_seed):
    g = DynamicGraph(
        grid_width=GRID_TEMPLATE["grid_width"],
        grid_height=GRID_TEMPLATE["grid_height"],
        extra_edges=GRID_TEMPLATE["extra_edges"],
        deactivate_prob=GRID_TEMPLATE["deactivate_prob"],
        seed=grid_seed,
    )
    for i in range(1, N_ITERS + 1):
        g.update_graph(iteration=i)
    return g


def dijkstra(g, src, dst):
    q = [(0.0, src)]
    best = {src: 0.0}
    vis: set = set()
    while q:
        c, node = heapq.heappop(q)
        if node in vis:
            continue
        vis.add(node)
        if node == dst:
            return c
        for nb, edge in g.graph[node].items():
            if not edge["active"] or not g.nodes[nb]["active"]:
                continue
            nc = c + edge["distance"] + 0.1 * edge["time"] + g.nodes[nb]["node_penalty"]
            if nc < best.get(nb, 1e18):
                best[nb] = nc
                heapq.heappush(q, (nc, nb))
    return float("inf")


def rollout(agent, g, src, dst, max_steps=300):
    data = dynamic_graph_to_pyg(g, device=agent.device)
    agent.encode(data)
    path = [src]
    visited = {src}
    current = src
    cost = 0.0
    t0 = time.perf_counter()
    for _ in range(max_steps):
        valid = [
            nb for nb, d in g.graph[current].items()
            if d["active"] and g.nodes[nb]["active"] and nb not in visited
        ]
        if not valid:
            break
        action = agent.choose_action(current, valid, dst, data, epsilon=0.0)
        edge = g.graph[current][action]
        cost += edge["distance"] + 0.1 * edge["time"] + g.nodes[action]["node_penalty"]
        path.append(action)
        visited.add(action)
        current = action
        if current == dst:
            break
    ms = (time.perf_counter() - t0) * 1000
    reached = path[-1] == dst
    return {
        "reached": reached,
        "cost": cost if reached else float("inf"),
        "steps": len(path) - 1,
        "ms": ms,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(device)}")

    root = pathlib.Path(__file__).parent.parent
    ckpt_dir = root / "demo_agents"

    warm_agent = load_agent(str(ckpt_dir / "warm_25x25.pt"), device)
    cold_agent = load_agent(str(ckpt_dir / "cold_25x25.pt"), device)
    print("Agents loaded OK\n")

    # Same scenario sampling as the committed sweep for seed=42
    rng = np.random.default_rng(42)
    scenarios = sample_scenarios(GRID_TEMPLATE, n_scenarios=5, rng=rng)

    # Load committed _final seed=42 rows for reference
    final_path = root / "runs" / "sweep_phase3_final.json"
    with open(final_path) as fh:
        committed = {r["scenario_id"]: r for r in json.load(fh) if r["seed"] == 42}

    print(f"{'sc':>4}  {'src':>10} {'dst':>10}  {'dij':>6}  "
          f"{'W?':>3}  {'W_cost':>8}  {'W_ratio':>7}  "
          f"{'C?':>3}  {'C_cost':>8}  {'C_ratio':>7}  "
          f"{'ref_W?':>6}  {'ref_C?':>6}")
    print("-" * 100)

    rows = []
    for i, sc in enumerate(scenarios):
        g = rebuild_graph(sc.grid_seed)
        src, dst = sc.source_node, sc.destination_node

        dij = dijkstra(g, src, dst)
        wr = rollout(warm_agent, g, src, dst)
        cr = rollout(cold_agent, g, src, dst)

        w_ratio = wr["cost"] / dij if wr["reached"] and dij > 0 else float("inf")
        c_ratio = cr["cost"] / dij if cr["reached"] and dij > 0 else float("inf")

        ref = committed.get(sc.scenario_id, {})
        ref_w = "YES" if ref.get("warm_strict") else "NO"
        ref_c = "YES" if ref.get("cold_strict") else "NO"

        w_cost_s = f"{wr['cost']:.1f}" if wr["reached"] else "inf"
        c_cost_s = f"{cr['cost']:.1f}" if cr["reached"] else "inf"
        w_ratio_s = f"{w_ratio:.2f}x" if wr["reached"] else "inf"
        c_ratio_s = f"{c_ratio:.2f}x" if cr["reached"] else "inf"

        dij_s = f"{dij:.1f}" if dij < 1e17 else "inf"

        print(f"s{i:>1}  {src:>10} {dst:>10}  {dij_s:>6}  "
              f"{'YES' if wr['reached'] else 'NO ':>3}  {w_cost_s:>8}  {w_ratio_s:>7}  "
              f"{'YES' if cr['reached'] else 'NO ':>3}  {c_cost_s:>8}  {c_ratio_s:>7}  "
              f"{ref_w:>6}  {ref_c:>6}")

        rows.append({
            "scenario_id": sc.scenario_id, "src": src, "dst": dst,
            "dijkstra": dij,
            "warm_reached": wr["reached"], "warm_cost": wr["cost"], "warm_ratio": w_ratio,
            "cold_reached": cr["reached"], "cold_cost": cr["cost"], "cold_ratio": c_ratio,
            "committed_warm_strict": ref.get("warm_strict"),
            "committed_cold_strict": ref.get("cold_strict"),
        })

    print("-" * 100)

    warm_reach = sum(r["warm_reached"] for r in rows)
    cold_reach = sum(r["cold_reached"] for r in rows)
    finite_w_ratios = [r["warm_ratio"] for r in rows if r["warm_reached"] and r["dijkstra"] > 0]
    mean_w_ratio = sum(finite_w_ratios) / len(finite_w_ratios) if finite_w_ratios else float("inf")

    print(f"\nAGGREGATE (5 scenarios, seed=42 transfer eval — agents trained on s0 only)")
    print(f"  Warm reach : {warm_reach}/5  ({warm_reach/5:.0%})")
    print(f"  Cold reach : {cold_reach}/5  ({cold_reach/5:.0%})")
    print(f"  Mean warm cost/dijkstra (reached only): {mean_w_ratio:.2f}x")

    # Committed _final seed=42 reference
    ref_w_reach = sum(1 for r in committed.values() if r.get("warm_strict"))
    ref_c_reach = sum(1 for r in committed.values() if r.get("cold_strict"))
    ref_ratios = [r["warm_cost_ratio"] for r in committed.values()
                  if r.get("warm_cost_ratio") is not None]
    ref_mean = sum(ref_ratios) / len(ref_ratios) if ref_ratios else float("inf")
    print(f"\nCOMMITTED _final seed=42 reference (trained fresh per cell WITH QAOA):")
    print(f"  Warm reach : {ref_w_reach}/5  ({ref_w_reach/5:.0%})")
    print(f"  Cold reach : {ref_c_reach}/5  ({ref_c_reach/5:.0%})")
    print(f"  Mean warm cost/dijkstra: {ref_mean:.2f}x")


if __name__ == "__main__":
    main()
