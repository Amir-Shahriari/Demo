"""Per-cell sweep: train fresh warm+cold per scenario, evaluate on own training query.

Replicates run_multi_seed_warm_vs_cold.py _run_cell() for seed=42 (s0..s4)
WITHOUT QAOA, using GPU.  Each agent is evaluated on the same DynamicGraph
instance that train_gnn_dqn() left behind — no graph rebuild needed.

Issue 2 instrumentation: prints expert_pool_size per iteration from the training
logs returned by train_gnn_dqn, confirming oracle seeding actually happened.
"""
from __future__ import annotations

import gc
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.eval.metrics import evaluate_with_reasonableness
from qwarm.eval.scenario_sampler import sample_scenarios
from qwarm.oracles.classical_astar import ClassicalAStar
from qwarm.oracles.quantum_inspired_stochastic import QuantumInspiredStochasticOracle
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer
from qwarm.training.train_gnn_dqn import train_gnn_dqn
from qwarm.utils.seeding import set_global_seed

GRID_TEMPLATE = {
    "grid_width": 25, "grid_height": 25,
    "extra_edges": 2, "deactivate_prob": 0.15,
}
TRAIN_CFG = {
    "n_iterations": 5, "episodes_per_iteration": 100,
    "grad_steps_per_episode": 4, "batch_size": 64,
    "hidden_dim": 64, "expert_ratio": 0.40,
    "pre_seed_n_states": 5, "pre_seed_k_paths": 10,
}
SEED = 42
K_THRESHOLD = 3.0


def run_cell(scenario, device: torch.device, cell_idx: int) -> dict:
    src, dst = scenario.source_node, scenario.destination_node
    queries = [(src, dst)]
    set_global_seed(SEED)

    print(f"\n  [{cell_idx}/5] {scenario.scenario_id}  {src} -> {dst}  "
          f"(euclid={scenario.euclidean_distance:.1f}  grid_seed={scenario.grid_seed})")

    # ── Warm agent ────────────────────────────────────────────────────────────
    g_warm = DynamicGraph(
        grid_width=GRID_TEMPLATE["grid_width"],
        grid_height=GRID_TEMPLATE["grid_height"],
        extra_edges=GRID_TEMPLATE["extra_edges"],
        deactivate_prob=GRID_TEMPLATE["deactivate_prob"],
        seed=scenario.grid_seed,
    )
    oracles = [
        ClassicalAStar(g_warm.nodes, g_warm.graph),
        QuantumInspiredStochasticOracle(g_warm.nodes, g_warm.graph),
    ]
    warm_agent = GNNDQN(node_in_dim=4, hidden_dim=TRAIN_CFG["hidden_dim"],
                        device=device, seed=SEED)
    warm_buf = ExpertReplayBuffer(
        expert_ratio=TRAIN_CFG["expert_ratio"],
        rng=np.random.default_rng(SEED),
    )

    print(f"     [warm] training (oracles: ClassicalAStar + QuantumInspiredStochastic)...")
    t0 = time.perf_counter()
    warm_logs = train_gnn_dqn(
        g_warm, PathfindingEnv, warm_agent, warm_buf, oracles, queries,
        n_iterations=TRAIN_CFG["n_iterations"],
        episodes_per_iteration=TRAIN_CFG["episodes_per_iteration"],
        grad_steps_per_episode=TRAIN_CFG["grad_steps_per_episode"],
        batch_size=TRAIN_CFG["batch_size"],
        re_seed_experts_each_iteration=True,
        seed=SEED,
        pre_seed_n_states=TRAIN_CFG["pre_seed_n_states"],
        pre_seed_k_paths=TRAIN_CFG["pre_seed_k_paths"],
    )
    warm_s = time.perf_counter() - t0

    # Issue 2: expert pool sizes per iteration (non-zero confirms seeding worked)
    ep_sizes = warm_logs["expert_pool_size"]
    gr_rates = warm_logs["goal_reach_rate"]
    print(f"     [warm] done in {warm_s:.0f}s  steps={warm_agent._step_count}")
    print(f"     [warm] expert_pool per iter: {ep_sizes}")
    print(f"     [warm] goal_reach_rate /iter: {[f'{r:.2f}' for r in gr_rates]}")

    # Evaluate on the same graph instance (post-training state)
    data_warm = dynamic_graph_to_pyg(g_warm, device=warm_agent.device)
    warm_v = evaluate_with_reasonableness(
        g_warm, warm_agent, src, dst, k_threshold=K_THRESHOLD, data=data_warm
    )

    # ── Cold agent ────────────────────────────────────────────────────────────
    g_cold = DynamicGraph(
        grid_width=GRID_TEMPLATE["grid_width"],
        grid_height=GRID_TEMPLATE["grid_height"],
        extra_edges=GRID_TEMPLATE["extra_edges"],
        deactivate_prob=GRID_TEMPLATE["deactivate_prob"],
        seed=scenario.grid_seed,
    )
    cold_agent = GNNDQN(node_in_dim=4, hidden_dim=TRAIN_CFG["hidden_dim"],
                        device=device, seed=SEED)
    cold_buf = ExpertReplayBuffer(
        expert_ratio=0.0,
        rng=np.random.default_rng(SEED),
    )

    print(f"     [cold] training (no oracles)...")
    t0 = time.perf_counter()
    cold_logs = train_gnn_dqn(
        g_cold, PathfindingEnv, cold_agent, cold_buf, [], queries,
        n_iterations=TRAIN_CFG["n_iterations"],
        episodes_per_iteration=TRAIN_CFG["episodes_per_iteration"],
        grad_steps_per_episode=TRAIN_CFG["grad_steps_per_episode"],
        batch_size=TRAIN_CFG["batch_size"],
        re_seed_experts_each_iteration=False,
        seed=SEED,
    )
    cold_s = time.perf_counter() - t0

    cold_gr_rates = cold_logs["goal_reach_rate"]
    print(f"     [cold] done in {cold_s:.0f}s")
    print(f"     [cold] goal_reach_rate /iter: {[f'{r:.2f}' for r in cold_gr_rates]}")

    data_cold = dynamic_graph_to_pyg(g_cold, device=cold_agent.device)
    cold_v = evaluate_with_reasonableness(
        g_cold, cold_agent, src, dst, k_threshold=K_THRESHOLD, data=data_cold
    )

    # ── Cell result ───────────────────────────────────────────────────────────
    w_ratio_s = f"{warm_v.cost_ratio:.2f}x" if warm_v.reached_goal_strict else "inf"
    c_ratio_s = f"{cold_v.cost_ratio:.2f}x" if cold_v.reached_goal_strict else "inf"
    winner = ("WARM<cold" if (warm_v.reached_goal_strict and cold_v.reached_goal_strict
                              and warm_v.cost < cold_v.cost)
              else "WARM_only" if warm_v.reached_goal_strict and not cold_v.reached_goal_strict
              else "COLD_only" if cold_v.reached_goal_strict and not warm_v.reached_goal_strict
              else "BOTH_fail" if not warm_v.reached_goal_strict and not cold_v.reached_goal_strict
              else "COLD<warm")
    print(f"     RESULT: warm={'YES' if warm_v.reached_goal_strict else 'NO'} "
          f"ratio={w_ratio_s}  cold={'YES' if cold_v.reached_goal_strict else 'NO'} "
          f"ratio={c_ratio_s}  [{winner}]")

    return {
        "scenario_id": scenario.scenario_id,
        "src": src, "dst": dst,
        "euclidean_distance": scenario.euclidean_distance,
        "warm_reached": warm_v.reached_goal_strict,
        "warm_cost": warm_v.cost,
        "warm_ratio": warm_v.cost_ratio,
        "warm_dijkstra": warm_v.dijkstra_reference_cost,
        "cold_reached": cold_v.reached_goal_strict,
        "cold_cost": cold_v.cost,
        "cold_ratio": cold_v.cost_ratio,
        "warm_train_s": round(warm_s, 1),
        "cold_train_s": round(cold_s, 1),
        "warm_expert_pool_per_iter": ep_sizes,
        "warm_goal_reach_per_iter": gr_rates,
        "cold_goal_reach_per_iter": cold_gr_rates,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(device)}")

    root = pathlib.Path(__file__).parent.parent

    # Same scenario sampling as the committed sweep for seed=42
    rng = np.random.default_rng(SEED)
    scenarios = sample_scenarios(GRID_TEMPLATE, n_scenarios=5, rng=rng)

    # Load committed _final seed=42 for reference comparison
    with open(root / "runs" / "sweep_phase3_final.json") as fh:
        committed = {r["scenario_id"]: r for r in json.load(fh) if r["seed"] == 42}

    print(f"\nPer-cell sweep — seed={SEED}, 5 scenarios, no QAOA")
    print(f"Config: {GRID_TEMPLATE['grid_width']}x{GRID_TEMPLATE['grid_height']} "
          f"n_iter={TRAIN_CFG['n_iterations']} eps={TRAIN_CFG['episodes_per_iteration']} "
          f"expert_ratio={TRAIN_CFG['expert_ratio']} "
          f"pre_seed={TRAIN_CFG['pre_seed_n_states']}x{TRAIN_CFG['pre_seed_k_paths']}")
    t_total = time.perf_counter()

    rows = []
    for i, sc in enumerate(scenarios):
        try:
            row = run_cell(sc, device, i)
        except Exception as exc:
            print(f"     ERROR: {exc}")
            gc.collect()
            continue
        rows.append(row)
        gc.collect()

    elapsed = time.perf_counter() - t_total
    print(f"\nSweep complete in {elapsed/60:.1f} min")

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'sc':>4}  {'scenario_id':>28}  "
          f"{'W?':>3}  {'W_ratio':>7}  "
          f"{'C?':>3}  {'C_ratio':>7}  "
          f"{'ref_W?':>6}  {'ref_C?':>6}  ref_W_ratio")
    print("-" * 100)
    for i, row in enumerate(rows):
        ref = committed.get(row["scenario_id"], {})
        ref_w = "YES" if ref.get("warm_strict") else "NO"
        ref_c = "YES" if ref.get("cold_strict") else "NO"
        ref_ratio = f"{ref['warm_cost_ratio']:.2f}x" if ref.get("warm_cost_ratio") else "N/A"
        w_r = f"{row['warm_ratio']:.2f}x" if row["warm_reached"] else "inf"
        c_r = f"{row['cold_ratio']:.2f}x" if row["cold_reached"] else "inf"
        print(f"s{i:>1}  {row['scenario_id']:>28}  "
              f"{'YES' if row['warm_reached'] else 'NO ':>3}  {w_r:>7}  "
              f"{'YES' if row['cold_reached'] else 'NO ':>3}  {c_r:>7}  "
              f"{ref_w:>6}  {ref_c:>6}  {ref_ratio}")
    print("-" * 100)

    warm_reach = sum(r["warm_reached"] for r in rows)
    cold_reach = sum(r["cold_reached"] for r in rows)
    n = len(rows)
    finite_w = [r["warm_ratio"] for r in rows if r["warm_reached"]]
    mean_w = sum(finite_w) / len(finite_w) if finite_w else float("inf")

    print(f"\nAGGREGATE  (no QAOA, per-cell fresh agents, n={n})")
    print(f"  Warm reach : {warm_reach}/{n}  ({warm_reach/n:.0%})")
    print(f"  Cold reach : {cold_reach}/{n}  ({cold_reach/n:.0%})")
    print(f"  Mean warm cost ratio (reached): {mean_w:.2f}x")

    ref_w_r = sum(1 for r in committed.values() if r.get("warm_strict"))
    ref_c_r = sum(1 for r in committed.values() if r.get("cold_strict"))
    ref_ratios = [r["warm_cost_ratio"] for r in committed.values()
                  if r.get("warm_cost_ratio") is not None]
    ref_mean = sum(ref_ratios) / len(ref_ratios) if ref_ratios else float("inf")
    print(f"\nCOMMITTED _final seed=42 (WITH QAOA):")
    print(f"  Warm reach : {ref_w_r}/5  ({ref_w_r/5:.0%})")
    print(f"  Cold reach : {ref_c_r}/5  ({ref_c_r/5:.0%})")
    print(f"  Mean warm cost ratio: {ref_mean:.2f}x")

    out = root / "demo" / "_per_cell_sweep_results.json"
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
