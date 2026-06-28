"""Train warm + cold demo agents for 25x25 and 50x50 reach mode.

Configs are locked to the committed sweeps that produced the paper numbers:
  25x25  — matches run_multi_seed_warm_vs_cold.py TRAIN_CFG
  50x50  — matches runs/sweep_50x50/ (aggregate_50x50.json + REPORT.md)

A fresh warm+cold pair is trained PER SCENARIO (the paper's per-cell
methodology — "fresh agent per scenario"), so every scenario in the demo
picker has its own agents. Checkpoints are saved in the same format as
runs/agents_v1/*.pt so that scripts/_inspect_ckpt.py and the unified demo
loader both work unchanged.

Usage:
    python demo/train_demo_agents.py --scales 25 --device auto              # default scenario only
    python demo/train_demo_agents.py --scales 25 --scenarios all            # all 5 scenarios
    python demo/train_demo_agents.py --scales 25 50 --scenarios 0 1 3 4     # specific scenarios
"""
from __future__ import annotations

import argparse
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
from qwarm.oracles.pool import build_oracle_pool, pool_pre_seed_k_paths
from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer
from qwarm.training.train_gnn_dqn import train_gnn_dqn
from qwarm.utils.device import resolve_device
from qwarm.utils.seeding import set_global_seed

# ── Locked configs — do NOT change; must match committed sweep regimes ─────────
_SCALE_CONFIGS: dict[int, dict] = {
    25: {
        # Source: run_multi_seed_warm_vs_cold.py GRID_TEMPLATE + TRAIN_CFG
        "grid": {
            "grid_width": 25, "grid_height": 25,
            "extra_edges": 2, "deactivate_prob": 0.15,
        },
        "train": {
            "n_iterations": 5, "episodes_per_iteration": 100,
            "grad_steps_per_episode": 4, "batch_size": 64,
            "hidden_dim": 64, "expert_ratio": 0.40,
            "pre_seed_n_states": 5, "pre_seed_k_paths": 10,
        },
    },
    50: {
        # Source: runs/sweep_50x50/aggregate_50x50.json (confirmed against REPORT.md)
        "grid": {
            "grid_width": 50, "grid_height": 50,
            "extra_edges": 3, "deactivate_prob": 0.22,
            "node_deactivate_prob": 0.05,
        },
        "train": {
            "n_iterations": 10, "episodes_per_iteration": 200,
            "grad_steps_per_episode": 4, "batch_size": 64,
            "hidden_dim": 128, "expert_ratio": 0.30,
            "pre_seed_n_states": 3, "pre_seed_k_paths": 3,
        },
    },
}

_DEMO_SEED = 42
_K_THRESHOLD = 3.0


class _CountingOracle:
    """Wraps an oracle to count successful path discoveries (cost < inf, len >= 2)."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.name = inner.name
        self.demo_count = 0

    def find_optimized_route(self, source, destination, **kwargs):
        cost, path, t = self._inner.find_optimized_route(source, destination, **kwargs)
        if cost < float("inf") and len(path) >= 2:
            self.demo_count += 1
        return cost, path, t


# Scenario index used as the default demo scenario per scale.
# s2 for 25x25: warm 1.74x vs cold 39.28x — representative of the typical warm
# advantage without being the single most extreme cell in seed-42's distribution.
# s0 for 50x50.
_DEMO_SCENARIO_INDEX = {25: 2, 50: 0}
_N_SCENARIOS_TO_SAMPLE = 5


# ── Checkpoint save (mirrors runs/agents_v1/*.pt key-set exactly) ──────────────

def _save_checkpoint(
    agent: GNNDQN,
    path: pathlib.Path,
    grid_cfg: dict,
    train_cfg: dict,
    kind: str,
    scenario_id: str,
    seed: int,
) -> None:
    # grid dict saved without node_deactivate_prob to match v1 key-set;
    # that param is captured in the manifest's full grid_cfg instead.
    grid_for_ckpt = {k: v for k, v in grid_cfg.items()
                     if k != "node_deactivate_prob"}
    torch.save(
        {
            "encoder_raw_state_dict": agent._encoder_raw.state_dict(),
            "q_head_state_dict":      agent._q_head_raw.state_dict(),
            "hidden_dim":   train_cfg["hidden_dim"],
            "node_in_dim":  4,
            "seed":         seed,
            "scenario_id":  scenario_id,
            "grid":         grid_for_ckpt,
            "train":        train_cfg,
            "kind":         kind,
            "build_version": "demo_v1",
        },
        path,
    )


# ── Per-scenario training (the paper's per-cell methodology) ───────────────────

def _dg_kwargs(grid_cfg: dict, grid_seed: int) -> dict:
    kw: dict = {
        "grid_width":  grid_cfg["grid_width"],
        "grid_height": grid_cfg["grid_height"],
        "extra_edges": grid_cfg["extra_edges"],
        "deactivate_prob": grid_cfg["deactivate_prob"],
        "seed": grid_seed,
    }
    if "node_deactivate_prob" in grid_cfg:
        kw["node_deactivate_prob"] = grid_cfg["node_deactivate_prob"]
    return kw


def _sample_extra_queries(
    g: DynamicGraph,
    main_src: str,
    main_dst: str,
    n_extra: int,
    seed: int,
    min_euclidean: float = 8.0,
) -> list[tuple[str, str]]:
    """Sample additional (src, dst) pairs from active nodes for multi-query training.

    Pairs must be at least min_euclidean apart (in grid coordinate units) to
    avoid trivial near-neighbour queries. The main training query is excluded.
    """
    rng = np.random.default_rng(seed)
    active = [nid for nid, nd in g.nodes.items() if nd["active"]]
    if len(active) < 2:
        return []
    pairs: list[tuple[str, str]] = []
    attempts = 0
    max_attempts = n_extra * 100
    while len(pairs) < n_extra and attempts < max_attempts:
        s, d = rng.choice(active, size=2, replace=False)
        s, d = str(s), str(d)
        if s == d or (s == main_src and d == main_dst):
            attempts += 1
            continue
        sx, sy = g.nodes[s]["coords"]
        dx, dy = g.nodes[d]["coords"]
        if ((sx - dx) ** 2 + (sy - dy) ** 2) ** 0.5 >= min_euclidean:
            pairs.append((s, d))
        attempts += 1
    return pairs


def train_pair(
    scale: int,
    scenario: dict,
    sc_idx: int,
    device: torch.device,
    out_dir: pathlib.Path,
    n_queries: int = 1,
) -> dict:
    """Train one fresh warm+cold pair on a single scenario; evaluate both on
    the post-training graph state; save checkpoints. Returns the manifest
    fields for this scenario."""
    cfg = _SCALE_CONFIGS[scale]
    grid_cfg  = cfg["grid"]
    train_cfg = cfg["train"]
    hidden_dim = train_cfg["hidden_dim"]
    n_iters    = train_cfg["n_iterations"]

    src, dst = scenario["source"], scenario["destination"]
    grid_seed = scenario["grid_seed"]
    primary_query: tuple[str, str] = (src, dst)  # used for cold training and evaluation
    queries: list[tuple[str, str]] = [primary_query]
    scenario_id = f"demo_{scale}x{scale}_gseed{grid_seed}_s{sc_idx}"

    print(f"\n  [{scale}x{scale} s{sc_idx}] {src} -> {dst}  (grid_seed={grid_seed})")
    set_global_seed(_DEMO_SEED)

    # ── Warm agent ─────────────────────────────────────────────────────────────
    g_warm  = DynamicGraph(**_dg_kwargs(grid_cfg, grid_seed))

    if n_queries > 1:
        extra = _sample_extra_queries(
            g_warm, src, dst,
            n_extra=n_queries - 1,
            seed=_DEMO_SEED + sc_idx * 1000,
        )
        queries.extend(extra)
        print(f"     [warm] multi-query: {len(queries)} queries "
              f"({src}->{dst} + {len(extra)} sampled)")

    # Build full oracle pool (ClassicalAStar + QuantumInspiredStochastic + FaithfulQAOA).
    # Abort loudly if QAOA is unavailable — silent fallback is the exact bug being fixed.
    raw_oracles = build_oracle_pool(
        g_warm.nodes, g_warm.graph, pool="full", seed=_DEMO_SEED,
    )
    qaoa_counter: _CountingOracle | None = None
    oracles = []
    for o in raw_oracles:
        if getattr(o, "name", "") == "faithful_qaoa":
            qaoa_counter = _CountingOracle(o)
            oracles.append(qaoa_counter)
        else:
            oracles.append(o)
    if qaoa_counter is None:
        raise SystemExit(
            "STOP: build_oracle_pool('full') did not include FaithfulSimulatedQAOA. "
            "Check qiskit / qiskit-aer installation (uv sync --extra qiskit_backend)."
        )
    print(f"     [warm] oracle pool: {[getattr(o, 'name', type(o).__name__) for o in oracles]}")

    warm_agent = GNNDQN(node_in_dim=4, hidden_dim=hidden_dim,
                        device=device, seed=_DEMO_SEED)
    warm_buf = ExpertReplayBuffer(
        expert_ratio=train_cfg["expert_ratio"],
        rng=np.random.default_rng(_DEMO_SEED),
    )

    print("     [warm] training ...")
    t0 = time.perf_counter()
    train_gnn_dqn(
        g_warm, PathfindingEnv, warm_agent, warm_buf, oracles, queries,
        n_iterations=n_iters,
        episodes_per_iteration=train_cfg["episodes_per_iteration"],
        grad_steps_per_episode=train_cfg["grad_steps_per_episode"],
        batch_size=train_cfg["batch_size"],
        re_seed_experts_each_iteration=True,
        seed=_DEMO_SEED,
        pre_seed_n_states=train_cfg["pre_seed_n_states"],
        pre_seed_k_paths=pool_pre_seed_k_paths("full", train_cfg["pre_seed_k_paths"]),
    )
    warm_s = time.perf_counter() - t0
    print(f"     [warm] QAOA demos contributed: {qaoa_counter.demo_count}")

    # Evaluate on the same graph instance (post-training state — exactly what
    # the demo app reconstructs via rebuild_eval_graph).
    data_warm = dynamic_graph_to_pyg(g_warm, device=warm_agent.device)
    warm_v = evaluate_with_reasonableness(
        g_warm, warm_agent, src, dst, k_threshold=_K_THRESHOLD, data=data_warm)
    print(f"     [warm] done in {warm_s:.0f}s  reached={warm_v.reached_goal_strict}  "
          f"ratio={warm_v.cost_ratio if warm_v.reached_goal_strict else float('inf'):.2f}x")

    warm_name = f"warm_{scale}x{scale}_s{sc_idx}.pt"
    _save_checkpoint(warm_agent, out_dir / warm_name, grid_cfg, train_cfg,
                     "warm", scenario_id, _DEMO_SEED)

    # ── Cold agent ─────────────────────────────────────────────────────────────
    g_cold = DynamicGraph(**_dg_kwargs(grid_cfg, grid_seed))
    cold_agent = GNNDQN(node_in_dim=4, hidden_dim=hidden_dim,
                        device=device, seed=_DEMO_SEED)
    cold_buf = ExpertReplayBuffer(
        expert_ratio=0.0,
        rng=np.random.default_rng(_DEMO_SEED),
    )

    print("     [cold] training (no oracles) ...")
    t0 = time.perf_counter()
    train_gnn_dqn(
        g_cold, PathfindingEnv, cold_agent, cold_buf, [], [primary_query],
        n_iterations=n_iters,
        episodes_per_iteration=train_cfg["episodes_per_iteration"],
        grad_steps_per_episode=train_cfg["grad_steps_per_episode"],
        batch_size=train_cfg["batch_size"],
        re_seed_experts_each_iteration=False,
        seed=_DEMO_SEED,
    )
    cold_s = time.perf_counter() - t0

    data_cold = dynamic_graph_to_pyg(g_cold, device=cold_agent.device)
    cold_v = evaluate_with_reasonableness(
        g_cold, cold_agent, src, dst, k_threshold=_K_THRESHOLD, data=data_cold)
    print(f"     [cold] done in {cold_s:.0f}s  reached={cold_v.reached_goal_strict}")

    cold_name = f"cold_{scale}x{scale}_s{sc_idx}.pt"
    _save_checkpoint(cold_agent, out_dir / cold_name, grid_cfg, train_cfg,
                     "cold", scenario_id, _DEMO_SEED)

    return {
        "warm": warm_name,
        "cold": cold_name,
        "warm_train_s": round(warm_s, 1),
        "cold_train_s": round(cold_s, 1),
        "warm_reached": bool(warm_v.reached_goal_strict),
        "warm_ratio": (round(float(warm_v.cost_ratio), 2)
                       if warm_v.reached_goal_strict else None),
        "cold_reached": bool(cold_v.reached_goal_strict),
        "cold_ratio": (round(float(cold_v.cost_ratio), 2)
                       if cold_v.reached_goal_strict else None),
        "qaoa_demos": qaoa_counter.demo_count if qaoa_counter else 0,
    }


# ── Manifest scaffolding ───────────────────────────────────────────────────────

def build_entry_skeleton(scale: int) -> dict:
    """Sample scenarios (deterministic — same rng stream as the original
    trainer and the committed sweeps) and build the manifest entry shell."""
    cfg = _SCALE_CONFIGS[scale]
    grid_cfg  = cfg["grid"]
    train_cfg = cfg["train"]
    rng = np.random.default_rng(_DEMO_SEED)
    grid_tmpl = {k: v for k, v in grid_cfg.items()
                 if k in ("grid_width", "grid_height", "extra_edges", "deactivate_prob")}
    train_idx = _DEMO_SCENARIO_INDEX[scale]
    n_sample = max(_N_SCENARIOS_TO_SAMPLE, train_idx + 1)
    all_scenarios = sample_scenarios(grid_tmpl, n_scenarios=n_sample, rng=rng)
    sc = all_scenarios[train_idx]
    return {
        "grid": grid_cfg,
        "train": train_cfg,
        "hidden_dim": train_cfg["hidden_dim"],
        "node_in_dim": 4,
        "grid_seed": sc.grid_seed,
        "source": sc.source_node,
        "destination": sc.destination_node,
        "scenario_id": f"demo_{scale}x{scale}_gseed{sc.grid_seed}_s{train_idx}",
        "training_scenario_index": train_idx,
        "scenarios": [
            {
                "scenario_id": s.scenario_id,
                "source": s.source_node,
                "destination": s.destination_node,
                "euclidean_distance": round(s.euclidean_distance, 4),
                "grid_seed": s.grid_seed,
            }
            for s in all_scenarios
        ],
    }


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train per-scenario demo agents for reach mode (25x25 / 50x50)."
    )
    parser.add_argument(
        "--scales", nargs="+", type=int, default=[25], choices=[25, 50],
        help="Grid scales to train (25 and/or 50; default: 25)",
    )
    parser.add_argument(
        "--scenarios", nargs="+", type=str, default=None,
        help="Scenario indices to train (e.g. 0 1 3), or 'all'. "
             "Default: the locked demo scenario for each scale.",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: cuda / cpu / auto (default: auto)",
    )
    parser.add_argument(
        "--out", type=str, default="demo_agents",
        help="Output directory (default: demo_agents/)",
    )
    parser.add_argument(
        "--n-queries", type=int, default=1,
        help="Number of (src, dst) query pairs to train the warm agent on. "
             "Values > 1 sample additional pairs from the graph for better "
             "generalisation (e.g. --n-queries 10 for sandbox mode).",
    )
    parser.add_argument(
        "--n-iterations", type=int, default=None,
        help="Override n_iterations in the locked training config (e.g. --n-iterations 8).",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)

    if device.type != "cuda":
        if args.device == "cuda":
            print("ERROR: --device cuda requested but no CUDA GPU found. Aborting.")
            sys.exit(1)
        print(f"WARNING: running on {device} — training will be slow.")
        print("         Pass --device cuda to use the GPU.")
    else:
        print(f"Device: {device}")
        print(f"GPU:    {torch.cuda.get_device_name(device)}")

    if args.n_iterations is not None:
        for cfg in _SCALE_CONFIGS.values():
            cfg["train"]["n_iterations"] = args.n_iterations
        print(f"n_iterations overridden to {args.n_iterations}")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as fh:
            manifest: dict = json.load(fh)
    else:
        manifest = {}

    for scale in sorted(set(args.scales)):
        key = f"{scale}x{scale}"
        skeleton = build_entry_skeleton(scale)
        entry = manifest.get(key)
        if entry is None:
            entry = skeleton
            manifest[key] = entry
        else:
            # Refresh scenario list but keep any per-scenario fields already there.
            old_scs = entry.get("scenarios", [])
            for i, sc in enumerate(skeleton["scenarios"]):
                if i < len(old_scs):
                    merged = dict(old_scs[i])
                    merged.update({k: sc[k] for k in
                                   ("scenario_id", "source", "destination",
                                    "euclidean_distance", "grid_seed")})
                    skeleton["scenarios"][i] = merged
            entry.update({k: v for k, v in skeleton.items() if k != "scenarios"})
            entry["scenarios"] = skeleton["scenarios"]

        if args.scenarios is None:
            indices = [_DEMO_SCENARIO_INDEX[scale]]
        elif len(args.scenarios) == 1 and args.scenarios[0].lower() == "all":
            indices = list(range(len(entry["scenarios"])))
        else:
            indices = sorted({int(s) for s in args.scenarios})

        train_idx = entry["training_scenario_index"]
        for i in indices:
            result = train_pair(scale, entry["scenarios"][i], i, device, out_dir,
                                n_queries=args.n_queries)
            entry["scenarios"][i].update(result)
            if i == train_idx:
                # Keep top-level defaults in sync for backward compatibility.
                entry["warm"] = result["warm"]
                entry["cold"] = result["cold"]
                entry["warm_train_s"] = result["warm_train_s"]
                entry["cold_train_s"] = result["cold_train_s"]
            # Persist after every pair so a long run can be interrupted safely.
            with open(manifest_path, "w") as fh:
                json.dump(manifest, fh, indent=2)
            print(f"     manifest updated: {manifest_path}")

    print("\nAll done. Launch demo with:")
    print("  uv run streamlit run demo/demo_app.py\n")


if __name__ == "__main__":
    main()
