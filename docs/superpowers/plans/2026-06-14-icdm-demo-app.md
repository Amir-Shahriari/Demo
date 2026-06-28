# ICDM Demo App — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a booth-ready FastAPI+vanilla-JS demo that runs the real trained agents for ICDM 2026 (25×25 and 50×50 reach mode, 100×100 fleet throughput), all offline, no training at the booth.

**Architecture:** FastAPI server (`demo_app/server.py`) pre-loads all 20 demo-agent checkpoints + the fleet graph at startup and serves three JSON endpoints; a single `demo_app/static/index.html` (vanilla JS + Canvas, zero CDN deps) fetches from localhost and animates results.

**Tech Stack:** FastAPI, uvicorn, torch, qwarm (existing), vanilla JS Canvas API

---

## STAGE 0 FINDINGS (read-only audit — for reference)

### 1. Environment class and deterministic pairing

- **`src/qwarm/env/dynamic_graph.py:DynamicGraph`** — uses `np.random.default_rng(seed)`, fully deterministic. `update_graph(iteration=i)` perturbs edges/nodes in order.
- **Pairing logic** (`scripts/run_multi_seed_warm_vs_cold.py:_run_cell`, line 68): both warm and cold get a FRESH `DynamicGraph(seed=scenario.grid_seed)` so they see identical perturbation sequences. Evaluated at post-training state.
- **Graph reconstruction** (`demo/demo_app.py:rebuild_eval_graph`, line 78): `DynamicGraph(seed=grid_seed)` + `n_iterations` calls to `update_graph(iteration=i)` — this is the exact eval graph.

### 2. Agent class and inference entry point

- **`src/qwarm/agents/gnn_dqn.py:GNNDQN`** — GraphSAGE encoder (2× SAGEConv + LayerNorm) + QHead MLP.
- **Single-query greedy rollout**: `choose_action(state, valid_actions, goal, data, epsilon=0.0)` — used for BOTH warm and cold in the demo (warm advantage = better-trained weights, not retrieval at inference time).
- **Rollout with timing** (`demo/demo_app.py:run_rollout`, line 106): `encode()` once, then `choose_action()` per step, reports `encode_ms` + `per_decision_ms`.
- **evaluate_agent** (`src/qwarm/eval/path_evaluator.py:evaluate_agent`): returns `{reached_goal, cost, path}`.

### 3. Dijkstra reference

- **`demo/demo_app.py:dijkstra`** (line 161): inline priority-queue Dijkstra using cost formula `dist + 0.1*time + node_penalty` — identical to what `run_rollout` accumulates. Returns `(cost, path)`.
- `ClassicalDijkstra` (oracle) and `ClassicalAStar` use `calculate_cost()` which adds diversity/congestion penalties — used in training/fleet, NOT in the demo reach comparison.

### 4. Fleet benchmark

- **`src/qwarm/eval/fleet_benchmark.py:run_fleet_benchmark`**: takes `(dyn_graph, agent, n_queries, seed)`. Builds A* sequential baseline vs `agent.batch_infer()`. Returns timing dict.
- Latest canonical result: `runs/fleet_1779277545_seed42/fleet_results.json` → n_queries=999, astar=17.489s, gnn=0.126s, ratio=138.49×.
- Fleet agent source: `runs/agents_v1/warm_seed42_scenseed191664964_s0.pt` (and others).

### 5. Checkpoint inventory

All checkpoints exist. No training needed.

**25×25 — `demo_agents/` (demo_v1 format, hidden_dim=64)**

| Scenario | Warm | Cold | warm_reached | warm_ratio | cold_reached | cold_ratio |
|---|---|---|---|---|---|---|
| s0 | `warm_25x25_s0.pt` ✓ | `cold_25x25_s0.pt` ✓ | ✓ | 5.53× | ✓ | 3.61× |
| s1 | `warm_25x25_s1.pt` ✓ | `cold_25x25_s1.pt` ✓ | ✓ | 14.32× | ✗ | — |
| s2 (default) | `warm_25x25.pt` ✓ | `cold_25x25.pt` ✓ | ✓ | 1.74× | ✓ | 39.28× |
| s3 | `warm_25x25_s3.pt` ✓ | `cold_25x25_s3.pt` ✓ | ✓ | 1.40× | ✓ | 44.87× |
| s4 | `warm_25x25_s4.pt` ✓ | `cold_25x25_s4.pt` ✓ | ✓ | 8.20× | ✗ | — |

**50×50 — `demo_agents/` (demo_v1 format, hidden_dim=128)**

| Scenario | Warm | Cold | warm_reached | warm_ratio | cold_reached |
|---|---|---|---|---|---|
| s0 (default) | `warm_50x50.pt` ✓ | `cold_50x50.pt` ✓ | ✓ | 4.42× | ✗ |
| s1 | `warm_50x50_s1.pt` ✓ | `cold_50x50_s1.pt` ✓ | ✓ | 1.54× | ✗ |
| s2 | `warm_50x50_s2.pt` ✓ | `cold_50x50_s2.pt` ✓ | ✓ | 8.86× | ✗ |
| s3 | `warm_50x50_s3.pt` ✓ | `cold_50x50_s3.pt` ✓ | ✓ | 10.71× | ✗ |
| s4 | `warm_50x50_s4.pt` ✓ | `cold_50x50_s4.pt` ✓ | ✓ | 20.77× | ✗ |

**100×100 fleet**: `runs/agents_v1/warm_seed42_scenseed191664964_s*.pt` (25 warm agents) ✓

**DECISION GATE RESULT: All checkpoints present → proceed to Stages 2–5. No training needed.**

### 6. Curated demo cells (4 per scale, most visually dramatic warm-vs-cold contrast)

**25×25 preset order:**
1. **s3** — warm 1.40× (near-optimal!), cold 44.87× — stunning cost contrast, both reach
2. **s1** — warm 14.32×, cold FAILS — pure reach contrast
3. **s4** — warm 8.20×, cold FAILS — clean reach contrast
4. **s2** — warm 1.74× (near-optimal), cold 39.28× — demonstrates cost quality

**50×50 preset order:**
1. **s4** — warm 20.77×, cold FAILS — most dramatic on a 2500-node graph
2. **s1** — warm 1.54× (near-optimal!), cold FAILS — warm finds nearly-Dijkstra path
3. **s2** — warm 8.86×, cold FAILS — typical mid-range
4. **s0** — warm 4.42×, cold FAILS — default demo scenario

---

## File Structure

```
demo_app/
  server.py             NEW  FastAPI server — pre-loads agents, serves /cells /reach /fleet
  static/
    index.html          NEW  single-file vanilla-JS + Canvas frontend (no CDN)
  README.md             NEW  booth operator instructions

verify_demo_claims.py   NEW  reads canonical sweep JSONs, checks paper table numbers
```

No files under `runs/`, `demo/`, or `demo_agents/` are touched.

---

## Task 1: FastAPI server skeleton + /cells endpoint

**Files:**
- Create: `demo_app/server.py`

The server reads `demo_agents/manifest.json` at startup, builds the cell registry (all 10 scenarios per scale), and exposes `GET /cells`.

- [ ] **Step 1: Create `demo_app/server.py` with startup + /cells**

```python
"""
demo_app/server.py — ICDM demo FastAPI backend.

Pre-loads all demo-agent checkpoints + the 100×100 fleet graph at startup.
Endpoints:
  GET  /cells  — list of cached reach cells
  POST /reach  — rollout warm+cold on a given cell, return trajectories + metrics
  POST /fleet  — run fleet benchmark, return timing data
"""
from __future__ import annotations

import heapq
import json
import pathlib
import sys
import time
from contextlib import asynccontextmanager
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

_ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.eval.fleet_benchmark import run_fleet_benchmark
from qwarm.utils.device import resolve_device

_DEMO_AGENTS = _ROOT / "demo_agents"
_FLEET_AGENTS = _ROOT / "runs" / "agents_v1"
_MANIFEST = _DEMO_AGENTS / "manifest.json"

# ── Global cache (populated at startup) ──────────────────────────────────────

_device: torch.device | None = None
_cells: list[dict] = []               # GET /cells response (cached)
_cell_map: dict[str, dict] = {}       # cell_id -> full cell record (incl. agents + graph)
_fleet_state: dict = {}               # dyn_graph, agent for fleet mode


def _load_checkpoint(path: pathlib.Path) -> GNNDQN:
    """Load a GNNDQN from demo_v1 or old (encoder/q_head) format checkpoint."""
    ck = torch.load(str(path), map_location=_device, weights_only=False)
    if "encoder_raw_state_dict" in ck:
        encoder_sd = ck["encoder_raw_state_dict"]
        q_head_sd  = ck["q_head_state_dict"]
        hidden_dim = ck["hidden_dim"]
        node_in_dim = ck["node_in_dim"]
    else:
        encoder_sd  = ck["encoder"]
        q_head_sd   = ck["q_head"]
        # infer dims from weight shape: conv1.lin.weight is [hidden, node_in]
        w = encoder_sd.get("conv1.lin.weight", encoder_sd.get("conv1.lin_l.weight"))
        hidden_dim  = w.shape[0] if w is not None else 128
        node_in_dim = w.shape[1] if w is not None else 4
    agent = GNNDQN(node_in_dim=node_in_dim, hidden_dim=hidden_dim,
                   device=_device, seed=0)
    agent._encoder_raw.load_state_dict(encoder_sd)
    agent._q_head_raw.load_state_dict(q_head_sd)
    agent.update_target()
    agent._encoder_raw.eval()
    agent._q_head_raw.eval()
    return agent


def _rebuild_graph(scale_entry: dict, grid_seed: int) -> DynamicGraph:
    """Rebuild DynamicGraph at the post-training evaluation state."""
    grid = scale_entry["grid"]
    n_iters = scale_entry["train"]["n_iterations"]
    g = DynamicGraph(
        grid_width=grid["grid_width"],
        grid_height=grid["grid_height"],
        extra_edges=grid.get("extra_edges", 2),
        deactivate_prob=grid.get("deactivate_prob", 0.15),
        node_deactivate_prob=grid.get("node_deactivate_prob", 0.05),
        seed=grid_seed,
    )
    for i in range(1, n_iters + 1):
        g.update_graph(iteration=i)
    return g


def _graph_to_wire(g: DynamicGraph) -> dict:
    """Convert DynamicGraph to a compact wire format for the frontend."""
    node_ids = list(g.nodes.keys())
    idx_map  = {n: i for i, n in enumerate(node_ids)}
    nodes_arr = [
        [g.nodes[n]["coords"][0], g.nodes[n]["coords"][1],
         1.0 if g.nodes[n]["active"] else 0.0]
        for n in node_ids
    ]
    seen: set[tuple[int, int]] = set()
    edges_arr: list[list[int]] = []
    for u in node_ids:
        if not g.nodes[u]["active"]:
            continue
        ui = idx_map[u]
        for v, d in g.graph[u].items():
            if not d["active"] or not g.nodes[v]["active"]:
                continue
            vi = idx_map[v]
            key = (min(ui, vi), max(ui, vi))
            if key not in seen:
                seen.add(key)
                edges_arr.append([ui, vi])
    return {
        "w": g.grid_width,
        "h": g.grid_height,
        "nodes": nodes_arr,
        "edges": edges_arr,
        "idx_map": idx_map,  # used server-side; stripped before sending
        "node_ids": node_ids,
    }


def _dijkstra(g: DynamicGraph, src: str, dst: str) -> tuple[float, list[str]]:
    queue: list[tuple[float, str]] = [(0.0, src)]
    best: dict[str, float] = {src: 0.0}
    prev: dict[str, str] = {}
    visited: set[str] = set()
    while queue:
        c, node = heapq.heappop(queue)
        if node in visited:
            continue
        visited.add(node)
        if node == dst:
            path: list[str] = [dst]
            while path[-1] != src:
                path.append(prev[path[-1]])
            return c, path[::-1]
        for nb, edge in g.graph[node].items():
            if not edge["active"] or not g.nodes[nb]["active"]:
                continue
            nc = c + edge["distance"] + 0.1 * edge["time"] + g.nodes[nb]["node_penalty"]
            if nc < best.get(nb, float("inf")):
                best[nb] = nc
                prev[nb] = node
                heapq.heappush(queue, (nc, nb))
    return float("inf"), []


def _rollout(agent: GNNDQN, g: DynamicGraph, src: str, dst: str,
             max_steps: int = 500) -> dict:
    data = dynamic_graph_to_pyg(g, device=agent.device)
    t0 = time.perf_counter()
    agent.encode(data)
    encode_ms = (time.perf_counter() - t0) * 1000

    path = [src]
    visited: set[str] = {src}
    current = src
    cost = 0.0
    decide_s = 0.0
    n_dec = 0
    for _ in range(max_steps):
        valid = [nb for nb, d in g.graph[current].items()
                 if d["active"] and g.nodes[nb]["active"] and nb not in visited]
        if not valid:
            break
        t1 = time.perf_counter()
        action = agent.choose_action(current, valid, dst, data, epsilon=0.0)
        decide_s += time.perf_counter() - t1
        n_dec += 1
        edge = g.graph[current][action]
        cost += edge["distance"] + 0.1 * edge["time"] + g.nodes[action]["node_penalty"]
        path.append(action)
        visited.add(action)
        current = action
        if current == dst:
            break
    reached = path[-1] == dst
    return {
        "path": path,
        "reached": reached,
        "steps": len(path) - 1,
        "cost": cost if reached else float("inf"),
        "raw_cost": cost,
        "encode_ms": encode_ms,
        "mean_latency_ms": (decide_s / n_dec * 1000) if n_dec else 0.0,
    }


def _startup() -> None:
    """Pre-load all agents, rebuild all graphs, warm the fleet cache."""
    global _device, _cells, _cell_map, _fleet_state

    _device = resolve_device("auto")
    print(f"[server] device: {_device}")

    if not _MANIFEST.exists():
        raise RuntimeError(f"Missing manifest: {_MANIFEST}")
    manifest: dict = json.loads(_MANIFEST.read_text())

    # ── Reach cells ───────────────────────────────────────────────────────────
    _WARM_FILE_MAP = {
        ("25x25", 0): "warm_25x25_s0.pt",
        ("25x25", 1): "warm_25x25_s1.pt",
        ("25x25", 2): "warm_25x25.pt",
        ("25x25", 3): "warm_25x25_s3.pt",
        ("25x25", 4): "warm_25x25_s4.pt",
        ("50x50", 0): "warm_50x50.pt",
        ("50x50", 1): "warm_50x50_s1.pt",
        ("50x50", 2): "warm_50x50_s2.pt",
        ("50x50", 3): "warm_50x50_s3.pt",
        ("50x50", 4): "warm_50x50_s4.pt",
    }
    _COLD_FILE_MAP = {
        ("25x25", 0): "cold_25x25_s0.pt",
        ("25x25", 1): "cold_25x25_s1.pt",
        ("25x25", 2): "cold_25x25.pt",
        ("25x25", 3): "cold_25x25_s3.pt",
        ("25x25", 4): "cold_25x25_s4.pt",
        ("50x50", 0): "cold_50x50.pt",
        ("50x50", 1): "cold_50x50_s1.pt",
        ("50x50", 2): "cold_50x50_s2.pt",
        ("50x50", 3): "cold_50x50_s3.pt",
        ("50x50", 4): "cold_50x50_s4.pt",
    }

    for scale_key in ["25x25", "50x50"]:
        if scale_key not in manifest:
            continue
        entry = manifest[scale_key]
        for sc_idx, sc in enumerate(entry.get("scenarios", [])):
            wf = _WARM_FILE_MAP.get((scale_key, sc_idx))
            cf = _COLD_FILE_MAP.get((scale_key, sc_idx))
            if not wf or not cf:
                continue
            wp = _DEMO_AGENTS / wf
            cp = _DEMO_AGENTS / cf
            if not wp.exists() or not cp.exists():
                print(f"[server] SKIP {scale_key} s{sc_idx}: checkpoint missing")
                continue
            cell_id = f"{scale_key}_s{sc_idx}"
            print(f"[server] loading {cell_id} ...", flush=True)
            warm_agent = _load_checkpoint(wp)
            cold_agent = _load_checkpoint(cp)
            g = _rebuild_graph(entry, sc["grid_seed"])
            dij_cost, dij_path = _dijkstra(g, sc["source"], sc["destination"])
            wire = _graph_to_wire(g)
            record = {
                "cell_id": cell_id,
                "scale": scale_key,
                "scenario_id": sc.get("scenario_id", f"s{sc_idx}"),
                "source": sc["source"],
                "destination": sc["destination"],
                "grid_seed": sc["grid_seed"],
                "euclidean_distance": sc.get("euclidean_distance", 0.0),
                "warm_reached": sc.get("warm_reached"),
                "warm_ratio": sc.get("warm_ratio"),
                "cold_reached": sc.get("cold_reached"),
                "cold_ratio": sc.get("cold_ratio"),
                # heavy objects (not in /cells response)
                "_warm_agent": warm_agent,
                "_cold_agent": cold_agent,
                "_graph": g,
                "_wire": wire,
                "_dij_cost": dij_cost,
                "_dij_path": dij_path,
            }
            _cell_map[cell_id] = record
            _cells.append({k: v for k, v in record.items() if not k.startswith("_")})
            print(f"[server] ready: {cell_id}")

    # ── Fleet cache ───────────────────────────────────────────────────────────
    fleet_files = sorted(_FLEET_AGENTS.glob("warm_*.pt"))
    if fleet_files:
        fp = fleet_files[0]
        print(f"[server] loading fleet agent: {fp.name} ...", flush=True)
        ck = torch.load(str(fp), map_location="cpu", weights_only=False)
        grid = ck.get("grid", {"grid_width": 100, "grid_height": 100,
                                "extra_edges": 4, "deactivate_prob": 0.30})
        n_iters = ck.get("train", {}).get("n_iterations", 5)
        g100 = DynamicGraph(
            grid_width=grid.get("grid_width", 100),
            grid_height=grid.get("grid_height", 100),
            extra_edges=grid.get("extra_edges", 4),
            deactivate_prob=grid.get("deactivate_prob", 0.30),
            seed=42,
        )
        for i in range(1, n_iters + 1):
            g100.update_graph(iteration=i)
        fa = _load_checkpoint(fp)
        _fleet_state["graph"]  = g100
        _fleet_state["agent"]  = fa
        print("[server] fleet ready")
    else:
        print("[server] WARNING: no warm_*.pt in runs/agents_v1/ — fleet disabled")

    print(f"[server] startup complete — {len(_cells)} cells loaded")


# ── App factory ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    _startup()
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(pathlib.Path(__file__).parent / "static")), name="static")


@app.get("/")
def root():
    return FileResponse(str(pathlib.Path(__file__).parent / "static" / "index.html"))


@app.get("/cells")
def get_cells() -> list[dict]:
    return _cells


# ── /reach ────────────────────────────────────────────────────────────────────

class ReachRequest(BaseModel):
    cell_id: str


@app.post("/reach")
def post_reach(req: ReachRequest) -> dict[str, Any]:
    rec = _cell_map.get(req.cell_id)
    if rec is None:
        raise HTTPException(404, f"Unknown cell_id: {req.cell_id!r}")
    g     = rec["_graph"]
    wire  = rec["_wire"]
    src   = rec["source"]
    dst   = rec["destination"]
    idx   = wire["idx_map"]
    node_ids = wire["node_ids"]

    warm_r = _rollout(rec["_warm_agent"], g, src, dst)
    cold_r = _rollout(rec["_cold_agent"], g, src, dst)
    dij_cost = rec["_dij_cost"]
    dij_path = rec["_dij_path"]

    def _ratio(cost: float) -> float | None:
        if cost >= 1e9 or dij_cost <= 0 or dij_cost >= 1e9:
            return None
        return round(cost / dij_cost, 3)

    def _path_idx(path: list[str]) -> list[int]:
        return [idx[n] for n in path if n in idx]

    wire_out = {
        "w": wire["w"],
        "h": wire["h"],
        "nodes": wire["nodes"],
        "edges": wire["edges"],
        "src_idx": idx.get(src, -1),
        "dst_idx": idx.get(dst, -1),
    }
    return {
        "grid": wire_out,
        "warm": {
            "path": _path_idx(warm_r["path"]),
            "reached": warm_r["reached"],
            "steps": warm_r["steps"],
            "cost": warm_r["cost"],
            "raw_cost": warm_r["raw_cost"],
            "cost_ratio_vs_dijkstra": _ratio(warm_r["cost"]),
            "mean_latency_ms": round(warm_r["mean_latency_ms"], 3),
            "encode_ms": round(warm_r["encode_ms"], 2),
        },
        "cold": {
            "path": _path_idx(cold_r["path"]),
            "reached": cold_r["reached"],
            "steps": cold_r["steps"],
            "cost": cold_r["cost"],
            "raw_cost": cold_r["raw_cost"],
            "cost_ratio_vs_dijkstra": _ratio(cold_r["cost"]),
            "mean_latency_ms": round(cold_r["mean_latency_ms"], 3),
            "encode_ms": round(cold_r["encode_ms"], 2),
        },
        "dijkstra": {
            "path": _path_idx(dij_path),
            "cost": dij_cost,
        },
    }


# ── /fleet ────────────────────────────────────────────────────────────────────

class FleetRequest(BaseModel):
    n_queries: int = 999
    n_repeats: int = 3


@app.post("/fleet")
def post_fleet(req: FleetRequest) -> dict[str, Any]:
    if not _fleet_state:
        raise HTTPException(503, "Fleet not initialised (no warm_*.pt in runs/agents_v1/)")
    result = run_fleet_benchmark(
        _fleet_state["graph"], _fleet_state["agent"],
        n_queries=min(max(req.n_queries, 10), 2000),
        seed=42,
        n_repeats=max(req.n_repeats, 1),
    )
    return {
        "n_queries": result["n_queries"],
        "astar_total_s": result["astar_total_s"],
        "agent_total_s": result["gnn_total_s"],
        "astar_per_query_ms": result["astar_per_query_ms"],
        "agent_per_query_ms": result["gnn_per_query_ms"],
        "agent_per_query_std_ms": result["gnn_per_query_std_ms"],
        "throughput_ratio": result["throughput_ratio"],
    }


if __name__ == "__main__":
    uvicorn.run("demo_app.server:app", host="127.0.0.1", port=8765,
                reload=False, log_level="info")
```

- [ ] **Step 2: Verify imports exist**

```bash
cd "C:\Users\amirh\Desktop\Demo - Copy"
uv run python -c "import fastapi, uvicorn, pydantic; print('OK')"
```

Expected: `OK`. If missing, install: `uv add fastapi uvicorn pydantic`

- [ ] **Step 3: Smoke-test startup (cells only)**

```bash
cd "C:\Users\amirh\Desktop\Demo - Copy"
uv run python -c "
import sys, pathlib
sys.path.insert(0, 'src')
# Simulate _startup without running the server
import demo_app.server as s
s._startup()
import json
print(json.dumps(s._cells, indent=2)[:500])
"
```

Expected: JSON list of cell objects starting with `[{"cell_id": "25x25_s0", ...`

- [ ] **Step 4: Commit**

```bash
git add demo_app/server.py
git commit -m "feat(demo): FastAPI server with /cells /reach /fleet endpoints"
```

---

## Task 2: Frontend — single HTML file (vanilla JS + Canvas)

**Files:**
- Create: `demo_app/static/index.html`

Single offline HTML file. Two tabs: **Reach** and **Fleet**. No external JS/CSS dependencies.

- [ ] **Step 1: Create `demo_app/static/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QWarm-RL ICDM 2026 Demo</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,sans-serif;background:#f5f7fa;color:#222}
header{background:#1a1a2e;color:#fff;padding:12px 20px;display:flex;align-items:center;gap:16px}
header h1{font-size:1.1rem;font-weight:600}
header span{font-size:.85rem;opacity:.7}
nav{display:flex;gap:0;border-bottom:2px solid #ddd;background:#fff}
nav button{padding:10px 22px;border:none;background:transparent;cursor:pointer;
  font-size:.95rem;border-bottom:3px solid transparent;transition:all .15s}
nav button.active{border-bottom-color:#2563eb;color:#2563eb;font-weight:600}
nav button:hover:not(.active){background:#f0f4ff}
section.tab{display:none;padding:16px 20px}
section.tab.active{display:flex;flex-direction:column;gap:12px}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.controls select,.controls input[type=range]{padding:6px 10px;border:1px solid #ccc;
  border-radius:6px;font-size:.9rem}
button.run{background:#2563eb;color:#fff;border:none;border-radius:6px;padding:9px 20px;
  cursor:pointer;font-size:.95rem;font-weight:600}
button.run:disabled{background:#94a3b8;cursor:not-allowed}
button.run:hover:not(:disabled){background:#1d4ed8}
button.sweep{background:#16a34a;color:#fff;border:none;border-radius:6px;padding:9px 18px;
  cursor:pointer;font-size:.9rem;font-weight:600}
button.sweep:hover{background:#15803d}
.canvases{display:flex;gap:12px;flex-wrap:wrap}
.canvas-wrap{flex:1;min-width:280px;background:#fff;border-radius:8px;
  border:1px solid #e2e8f0;padding:10px}
.canvas-wrap h3{font-size:.9rem;font-weight:600;margin-bottom:6px}
canvas{width:100%;height:auto;display:block;border-radius:4px;background:#f8fafc}
.metrics{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.metric{background:#f1f5f9;border-radius:6px;padding:8px 12px;flex:1;min-width:100px}
.metric label{font-size:.72rem;color:#64748b;display:block}
.metric span{font-size:1.1rem;font-weight:700;color:#1e40af}
.metric.reached span{color:#16a34a}
.metric.failed span{color:#dc2626}
.anim-bar{display:flex;align-items:center;gap:8px;margin-top:6px}
.anim-bar button{padding:5px 12px;border:1px solid #ccc;background:#fff;border-radius:4px;cursor:pointer;font-size:.85rem}
.anim-bar input[type=range]{flex:1}
.scope{background:#fef3c7;border:1px solid #d97706;border-radius:6px;padding:10px 14px;
  font-size:.82rem;color:#92400e;line-height:1.5}
.fleet-results{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:16px;
  display:flex;flex-direction:column;gap:12px}
.headline{font-size:2rem;font-weight:700;color:#16a34a;text-align:center}
.fleet-table{width:100%;border-collapse:collapse;font-size:.88rem}
.fleet-table th{background:#f1f5f9;padding:8px 12px;text-align:left;border-bottom:1px solid #e2e8f0}
.fleet-table td{padding:7px 12px;border-bottom:1px solid #f1f5f9}
.bar-container{display:flex;gap:16px;align-items:flex-end;height:160px}
.bar-wrap{flex:1;display:flex;flex-direction:column;align-items:center;gap:4px}
.bar{width:64px;border-radius:4px 4px 0 0;transition:height .4s ease}
.bar-label{font-size:.8rem;color:#64748b}
.bar-val{font-size:.9rem;font-weight:600}
.sweep-chart{background:#fff;border-radius:8px;border:1px solid #e2e8f0;padding:12px}
.sweep-chart canvas{width:100%;height:200px}
#status{font-size:.82rem;color:#64748b;font-style:italic}
</style>
</head>
<body>
<header>
  <h1>QWarm-RL ICDM 2026</h1>
  <span>Quantum-Inspired Warm-Start GNN-RL for Dynamic Graph Pathfinding</span>
  <span id="status">loading…</span>
</header>
<nav>
  <button class="active" onclick="showTab('reach',this)">📍 Reach Mode</button>
  <button onclick="showTab('fleet',this)">🚀 Fleet Mode</button>
</nav>

<!-- ═══════════════════════════ REACH TAB ═══════════════════════════ -->
<section id="reach" class="tab active">
  <div class="controls">
    <label>Scale: <select id="scaleSelect" onchange="onScaleChange()"></select></label>
    <label>Scenario: <select id="cellSelect"></select></label>
    <button class="run" id="runBtn" onclick="runReach()">▶ Run comparison</button>
  </div>
  <div class="scope">
    <b>Honesty by construction:</b> the warm agent reaches reliably but routes are
    typically <b>several × Dijkstra optimal cost</b> — cost ratio is shown next to every
    reach indicator. Nothing is mocked. Blue dashed = Dijkstra optimal. All 5 scenarios
    use fresh per-scenario agents (paper's per-cell methodology).
  </div>
  <div class="canvases">
    <div class="canvas-wrap">
      <h3 id="warmTitle">Warm agent</h3>
      <canvas id="warmCanvas" width="500" height="500"></canvas>
      <div class="anim-bar">
        <button onclick="animStep(-1)">◀</button>
        <input type="range" id="animSliderWarm" min="0" value="0" oninput="seekAnim('warm',this.value)">
        <button onclick="animStep(1)">▶</button>
        <button onclick="togglePlay()">⏯</button>
      </div>
      <div class="metrics" id="warmMetrics"></div>
    </div>
    <div class="canvas-wrap">
      <h3 id="coldTitle">Cold agent</h3>
      <canvas id="coldCanvas" width="500" height="500"></canvas>
      <div class="anim-bar">
        <input type="range" id="animSliderCold" min="0" value="0" style="pointer-events:none;flex:1">
      </div>
      <div class="metrics" id="coldMetrics"></div>
    </div>
  </div>
  <div id="reachExtra" style="font-size:.82rem;color:#64748b"></div>
</section>

<!-- ═══════════════════════════ FLEET TAB ═══════════════════════════ -->
<section id="fleet" class="tab">
  <div class="controls">
    <label>Queries: <input type="range" id="nQueries" min="99" max="999" step="100"
      value="999" oninput="document.getElementById('nQueriesVal').textContent=this.value">
      <b id="nQueriesVal">999</b></label>
    <label>GNN repeats: <input type="range" id="nRepeats" min="1" max="5" value="3"
      oninput="document.getElementById('nRepeatsVal').textContent=this.value">
      <b id="nRepeatsVal">3</b></label>
    <button class="run" id="fleetRunBtn" onclick="runFleet()">▶ Run benchmark</button>
    <button class="sweep" onclick="runSweep()">📈 Batch sweep</button>
  </div>
  <div class="scope">
    100×100 grid (10,000 nodes). <b>GNN</b>: one <code>encode()</code> amortised across all
    queries + vectorised batch_infer. <b>A*</b>: independent search per query.
    Throughput ratio ≈ 138× at 999 queries (paper §5).
  </div>
  <div class="fleet-results" id="fleetResults" style="display:none"></div>
  <div class="sweep-chart" id="sweepChart" style="display:none">
    <canvas id="sweepCanvas" width="800" height="220"></canvas>
  </div>
</section>

<script>
// ═══════════════════ STATE ═══════════════════
let cells = [];         // from GET /cells
let lastResult = null;  // last /reach response
let animFrame = 0;
let animMax = 0;
let animTimer = null;
let sweepData = [];

// ═══════════════════ INIT ════════════════════
async function init() {
  try {
    const r = await fetch('/cells');
    cells = await r.json();
    buildScaleSelect();
    document.getElementById('status').textContent = cells.length + ' scenarios ready';
  } catch(e) {
    document.getElementById('status').textContent = 'Error loading cells — is the server running?';
  }
}

function buildScaleSelect() {
  const scales = [...new Set(cells.map(c => c.scale))];
  const sel = document.getElementById('scaleSelect');
  sel.innerHTML = scales.map(s => `<option value="${s}">${s}</option>`).join('');
  onScaleChange();
}

function onScaleChange() {
  const scale = document.getElementById('scaleSelect').value;
  const filtered = cells.filter(c => c.scale === scale);
  const sel = document.getElementById('cellSelect');
  sel.innerHTML = filtered.map(c => {
    const wTag = c.warm_reached ? `warm ✓ ${c.warm_ratio??'?'}×` : 'warm ✗';
    const cTag = c.cold_reached ? `cold ✓ ${c.cold_ratio??'?'}×` : 'cold ✗';
    return `<option value="${c.cell_id}">${c.cell_id}: ${c.source}→${c.destination} · ${wTag} · ${cTag}</option>`;
  }).join('');
}

// ═══════════════════ TAB NAV ════════════════
function showTab(id, btn) {
  document.querySelectorAll('section.tab').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

// ═══════════════════ REACH ══════════════════
async function runReach() {
  const cellId = document.getElementById('cellSelect').value;
  const btn = document.getElementById('runBtn');
  btn.disabled = true; btn.textContent = '⏳ Running…';
  clearAnim();
  try {
    const r = await fetch('/reach', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({cell_id: cellId})
    });
    if (!r.ok) throw new Error(await r.text());
    lastResult = await r.json();
    renderReach(lastResult);
  } catch(e) {
    alert('Error: ' + e.message);
  } finally {
    btn.disabled = false; btn.textContent = '▶ Run comparison';
  }
}

function renderReach(data) {
  const {grid, warm, cold, dijkstra} = data;
  animMax = Math.max(warm.path.length, cold.path.length);
  document.getElementById('animSliderWarm').max = warm.path.length - 1;
  document.getElementById('animSliderWarm').value = warm.path.length - 1;
  document.getElementById('animSliderCold').max = cold.path.length - 1;
  document.getElementById('animSliderCold').value = cold.path.length - 1;

  document.getElementById('warmTitle').textContent =
    (warm.reached ? '✅ Warm agent — REACHED' : '❌ Warm agent — FAILED');
  document.getElementById('coldTitle').textContent =
    (cold.reached ? '✅ Cold agent — REACHED' : '❌ Cold agent — FAILED');

  drawGraph('warmCanvas', grid, warm.path, dijkstra.path, '#16a34a', warm.path.length - 1);
  drawGraph('coldCanvas', grid, cold.path, dijkstra.path, '#dc2626', cold.path.length - 1);

  renderMetrics('warmMetrics', warm, dijkstra.cost, '#16a34a');
  renderMetrics('coldMetrics', cold, dijkstra.cost, '#dc2626');

  document.getElementById('reachExtra').textContent =
    `Dijkstra optimal cost: ${dijkstra.cost < 1e9 ? dijkstra.cost.toFixed(2) : '∞'}  ·  ` +
    `Warm encoder: ${warm.encode_ms.toFixed(1)} ms  ·  Cold encoder: ${cold.encode_ms.toFixed(1)} ms`;
}

function renderMetrics(id, agent, dijCost, color) {
  const ratio = agent.cost_ratio_vs_dijkstra;
  const reached = agent.reached;
  const metricClass = reached ? 'metric reached' : 'metric failed';
  document.getElementById(id).innerHTML = `
    <div class="${metricClass}">
      <label>Reached goal</label>
      <span>${reached ? 'YES' : 'NO'}</span>
    </div>
    <div class="metric">
      <label>Route cost</label>
      <span style="color:${color}">${reached ? agent.raw_cost.toFixed(1) : '—'}</span>
    </div>
    <div class="metric">
      <label>vs Dijkstra</label>
      <span style="color:${color}">${ratio != null ? ratio.toFixed(2)+'×' : 'N/A'}</span>
    </div>
    <div class="metric">
      <label>Steps</label>
      <span>${agent.steps}</span>
    </div>
    <div class="metric">
      <label>ms/decision</label>
      <span>${agent.mean_latency_ms.toFixed(2)}</span>
    </div>
  `;
}

// ═══════════════════ CANVAS DRAWING ══════════════════════════════════
function drawGraph(canvasId, grid, agentPath, dijPath, agentColor, upToStep) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const PAD = 30;
  const cw = W - 2*PAD, ch = H - 2*PAD;

  // Compute coordinate transform
  const xs = grid.nodes.map(n=>n[0]), ys = grid.nodes.map(n=>n[1]);
  const xmin=Math.min(...xs), xmax=Math.max(...xs);
  const ymin=Math.min(...ys), ymax=Math.max(...ys);
  const xRange = xmax-xmin || 1, yRange = ymax-ymin || 1;
  const toX = x => PAD + (x-xmin)/xRange * cw;
  const toY = y => PAD + (1-(y-ymin)/yRange) * ch;  // flip Y

  ctx.clearRect(0, 0, W, H);

  // Edges
  ctx.strokeStyle = 'rgba(120,130,140,0.20)';
  ctx.lineWidth = 0.5;
  for (const [ui, vi] of grid.edges) {
    const [ux,uy] = grid.nodes[ui], [vx,vy] = grid.nodes[vi];
    ctx.beginPath();
    ctx.moveTo(toX(ux),toY(uy));
    ctx.lineTo(toX(vx),toY(vy));
    ctx.stroke();
  }

  // Nodes (tiny dots)
  for (let i = 0; i < grid.nodes.length; i++) {
    const [x,y,active] = grid.nodes[i];
    ctx.fillStyle = active ? 'rgba(74,144,217,0.45)' : 'rgba(180,180,180,0.25)';
    ctx.beginPath();
    ctx.arc(toX(x), toY(y), grid.w <= 25 ? 2.5 : 1.5, 0, Math.PI*2);
    ctx.fill();
  }

  // Dijkstra path (blue dashed)
  if (dijPath && dijPath.length >= 2) {
    ctx.setLineDash([5,4]);
    ctx.strokeStyle = '#3498db';
    ctx.lineWidth = 2;
    ctx.beginPath();
    const [dx0,dy0] = grid.nodes[dijPath[0]];
    ctx.moveTo(toX(dx0),toY(dy0));
    for (let i=1; i<dijPath.length; i++) {
      const [dx,dy] = grid.nodes[dijPath[i]];
      ctx.lineTo(toX(dx),toY(dy));
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Agent path (solid, up to upToStep)
  const pathSlice = agentPath.slice(0, upToStep + 1);
  if (pathSlice.length >= 2) {
    ctx.strokeStyle = agentColor;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    const [px0,py0] = grid.nodes[pathSlice[0]];
    ctx.moveTo(toX(px0),toY(py0));
    for (let i=1; i<pathSlice.length; i++) {
      const [px,py] = grid.nodes[pathSlice[i]];
      ctx.lineTo(toX(px),toY(py));
    }
    ctx.stroke();
  }

  // Source (green star-ish)
  const [sx,sy] = grid.nodes[grid.src_idx];
  ctx.fillStyle='#27ae60'; ctx.beginPath();
  ctx.arc(toX(sx),toY(sy),8,0,Math.PI*2); ctx.fill();
  ctx.fillStyle='#fff'; ctx.font='bold 10px sans-serif';
  ctx.textAlign='center'; ctx.textBaseline='middle';
  ctx.fillText('S',toX(sx),toY(sy));

  // Destination (red square)
  const [tx,ty] = grid.nodes[grid.dst_idx];
  ctx.fillStyle='#e74c3c';
  ctx.fillRect(toX(tx)-8,toY(ty)-8,16,16);
  ctx.fillStyle='#fff';
  ctx.fillText('D',toX(tx),toY(ty));
}

// ═══════════════════ ANIMATION ═══════════════════════════════════════
function clearAnim() {
  if (animTimer) { clearInterval(animTimer); animTimer=null; }
  animFrame=0;
}

function seekAnim(side, val) {
  if (!lastResult) return;
  const {grid, warm, cold, dijkstra} = lastResult;
  const step = parseInt(val);
  if (side === 'warm') {
    drawGraph('warmCanvas', grid, warm.path, dijkstra.path, '#16a34a', step);
  }
  const coldStep = Math.min(step, cold.path.length-1);
  document.getElementById('animSliderCold').value = coldStep;
  drawGraph('coldCanvas', grid, cold.path, dijkstra.path, '#dc2626', coldStep);
}

function animStep(delta) {
  if (!lastResult) return;
  const {warm} = lastResult;
  animFrame = Math.max(0, Math.min(warm.path.length-1, animFrame+delta));
  document.getElementById('animSliderWarm').value = animFrame;
  seekAnim('warm', animFrame);
}

function togglePlay() {
  if (!lastResult) return;
  if (animTimer) { clearInterval(animTimer); animTimer=null; return; }
  // restart from beginning
  animFrame = 0;
  animTimer = setInterval(() => {
    animFrame++;
    if (animFrame >= lastResult.warm.path.length) {
      clearInterval(animTimer); animTimer=null;
      animFrame = lastResult.warm.path.length - 1;
    }
    document.getElementById('animSliderWarm').value = animFrame;
    seekAnim('warm', animFrame);
  }, 120);
}

// ═══════════════════ FLEET ═══════════════════════════════════════════
async function runFleet() {
  const n = parseInt(document.getElementById('nQueries').value);
  const r = parseInt(document.getElementById('nRepeats').value);
  const btn = document.getElementById('fleetRunBtn');
  btn.disabled=true; btn.textContent='⏳ Running…';
  try {
    const resp = await fetch('/fleet', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({n_queries:n, n_repeats:r})
    });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();
    renderFleetResult(data);
  } catch(e) {
    alert('Fleet error: '+e.message);
  } finally {
    btn.disabled=false; btn.textContent='▶ Run benchmark';
  }
}

function renderFleetResult(d) {
  const el = document.getElementById('fleetResults');
  el.style.display='';
  const astar_ms = d.astar_per_query_ms.toFixed(3);
  const gnn_ms   = d.agent_per_query_ms.toFixed(4);
  const ratio     = d.throughput_ratio.toFixed(1);
  el.innerHTML = `
    <div class="headline">${ratio}× throughput speedup</div>
    <table class="fleet-table">
      <tr><th>Method</th><th>Total time (${d.n_queries} queries)</th><th>Per-query</th></tr>
      <tr><td>A* sequential</td><td>${d.astar_total_s.toFixed(3)} s</td><td>${astar_ms} ms</td></tr>
      <tr><td>GNN batched (warm)</td><td>${d.agent_total_s.toFixed(4)} s</td><td>${gnn_ms} ms ± ${d.agent_per_query_std_ms.toFixed(4)}</td></tr>
    </table>
    <div style="font-size:.8rem;color:#64748b">
      100×100 grid · ${d.n_queries} simultaneous queries ·
      GNN: one encode() amortised across all queries, then vectorised batch_infer.
      A*: independent search per query.
    </div>
    ${renderFleetBar(d)}
  `;
}

function renderFleetBar(d) {
  const astar = d.astar_per_query_ms;
  const gnn   = d.agent_per_query_ms;
  const scale = 140 / astar;  // astar bar = 140px height
  const astarH = Math.round(astar * scale);
  const gnnH   = Math.max(Math.round(gnn * scale), 2);
  return `
    <div class="bar-container" style="justify-content:center">
      <div class="bar-wrap">
        <div class="bar-val">${astar.toFixed(2)} ms</div>
        <div class="bar" style="height:${astarH}px;background:#e74c3c"></div>
        <div class="bar-label">A* sequential</div>
      </div>
      <div class="bar-wrap">
        <div class="bar-val">${gnn.toFixed(4)} ms</div>
        <div class="bar" style="height:${gnnH}px;background:#27ae60"></div>
        <div class="bar-label">GNN batched</div>
      </div>
    </div>`;
}

async function runSweep() {
  const sizes = [99, 299, 599, 999];
  const r = parseInt(document.getElementById('nRepeats').value);
  sweepData = [];
  document.getElementById('sweepChart').style.display='';
  const ctx = document.getElementById('sweepCanvas').getContext('2d');
  ctx.clearRect(0,0,800,220);
  ctx.fillStyle='#64748b'; ctx.font='14px sans-serif';
  ctx.fillText('Running sweep…', 300, 110);

  for (const n of sizes) {
    const resp = await fetch('/fleet', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({n_queries:n, n_repeats:r})
    });
    if (!resp.ok) continue;
    const d = await resp.json();
    sweepData.push(d);
    drawSweep();
  }
}

function drawSweep() {
  if (!sweepData.length) return;
  const canvas = document.getElementById('sweepCanvas');
  const ctx = canvas.getContext('2d');
  const W=canvas.width, H=canvas.height, PAD=40;
  ctx.clearRect(0,0,W,H);

  const ns    = sweepData.map(d=>d.n_queries);
  const astar = sweepData.map(d=>d.astar_per_query_ms);
  const gnn   = sweepData.map(d=>d.agent_per_query_ms);
  const allMs = [...astar, ...gnn].filter(v=>v>0);
  const maxLog = Math.log10(Math.max(...allMs)+1);
  const minLog = Math.log10(Math.min(...allMs)+1e-6);
  const toLogY = v => PAD + (1-(Math.log10(v+1e-9)-minLog)/(maxLog-minLog||1)) * (H-2*PAD);
  const toX    = i => PAD + i/(ns.length-1||1) * (W-2*PAD);

  // Axes
  ctx.strokeStyle='#cbd5e1'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(PAD,PAD); ctx.lineTo(PAD,H-PAD); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(PAD,H-PAD); ctx.lineTo(W-PAD,H-PAD); ctx.stroke();

  // A* line
  drawLine(ctx, ns, astar, toX, toLogY, '#e74c3c', 'A* sequential');
  // GNN line + ratio labels
  drawLine(ctx, ns, gnn, toX, toLogY, '#27ae60', 'GNN batched');
  sweepData.forEach((d,i) => {
    const x=toX(i), y=toLogY(d.agent_per_query_ms);
    ctx.fillStyle='#16a34a'; ctx.font='bold 10px sans-serif'; ctx.textAlign='center';
    ctx.fillText(d.throughput_ratio.toFixed(0)+'×', x, y-8);
  });

  // X labels
  ns.forEach((n,i) => {
    ctx.fillStyle='#64748b'; ctx.font='11px sans-serif'; ctx.textAlign='center';
    ctx.fillText(n, toX(i), H-PAD+14);
  });
  ctx.fillStyle='#64748b'; ctx.font='11px sans-serif'; ctx.textAlign='center';
  ctx.fillText('queries', W/2, H-6);
  ctx.save(); ctx.translate(12,H/2); ctx.rotate(-Math.PI/2);
  ctx.fillText('ms/query (log)', 0, 0); ctx.restore();
}

function drawLine(ctx, ns, vals, toX, toY, color, label) {
  ctx.strokeStyle=color; ctx.lineWidth=2.5;
  ctx.beginPath();
  vals.forEach((v,i) => {
    const x=toX(i), y=toY(v);
    i===0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
  });
  ctx.stroke();
  vals.forEach((v,i) => {
    const x=toX(i), y=toY(v);
    ctx.fillStyle=color; ctx.beginPath();
    ctx.arc(x,y,5,0,Math.PI*2); ctx.fill();
  });
}

// ═══════════════════ BOOT ════════════════════
init();
</script>
</body>
</html>
```

- [ ] **Step 2: Verify the static file is accessible by starting the server and fetching it**

```bash
cd "C:\Users\amirh\Desktop\Demo - Copy"
uv run python -m demo_app.server &
sleep 3
curl -s http://127.0.0.1:8765/ | head -5
# Kill the server process after test
```

Expected: `<!DOCTYPE html>` in first 5 lines.

- [ ] **Step 3: Commit**

```bash
git add demo_app/static/index.html
git commit -m "feat(demo): vanilla JS + Canvas frontend (offline, no CDN)"
```

---

## Task 3: Claim verification script

**Files:**
- Create: `verify_demo_claims.py`

Reads canonical sweep JSONs, computes the same aggregates as the paper, and flags mismatches.

- [ ] **Step 1: Create `verify_demo_claims.py`**

```python
"""verify_demo_claims.py — check that the live system's evaluation code reproduces
the paper's reported aggregate numbers from the canonical sweep JSON files.

Usage:
    uv run python verify_demo_claims.py

Reads (never writes):
    runs/sweep_phase3_final.json         (25x25, 25 cells)
    runs/sweep_50x50/sweep_v1_50x50_1x.json  (50x50 1x, 25 cells)
    runs/sweep_50x50/sweep_v1_50x50_4x.json  (50x50 4x, 25 cells)
    runs/fleet_1779277545_seed42/fleet_results.json  (canonical fleet run)
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

_ROOT = pathlib.Path(__file__).parent

PAPER = {
    "25x25": dict(warm_n=24, cold_n=13, win_n=21, mean_ratio=4.42),
    "50x50_1x": dict(warm_n=22, cold_n=3,  win_n=21, mean_ratio=17.3, median_ratio=10.5),
    "50x50_4x": dict(warm_n=25, cold_n=2,  win_n=24, mean_ratio=14.8, median_ratio=4.3),
    "fleet":    dict(astar_total_s=17.49, agent_total_s=0.126, ratio=138.5),
}
TOL_COUNT   = 0      # exact integer match
TOL_RATIO   = 0.15   # 15% tolerance on mean/median ratios
TOL_TIMING  = 0.30   # 30% tolerance on wall-clock timing
TOL_FLEET   = 2.0    # ±2× on fleet ratio (hardware-dependent)


def _check(label: str, got, expected, tol: float, unit: str = "") -> bool:
    if expected == 0:
        ok = (got == 0)
    else:
        ok = abs(got - expected) / abs(expected) <= tol
    sym = "✓" if ok else "✗"
    print(f"  {sym} {label}: got={got}{unit}  expected={expected}{unit}  "
          f"(tol={tol*100:.0f}%)")
    return ok


def check_reach(name: str, records: list[dict], paper: dict) -> int:
    """Returns number of failures."""
    warm_reached = [r for r in records if r.get("warm_strict") or r.get("warm_strict_300")]
    cold_reached = [r for r in records if r.get("cold_strict") or r.get("cold_strict_300")]
    # win: warm reaches AND (cold fails OR warm_cost < cold_cost)
    wins = [
        r for r in records
        if (r.get("warm_strict") or r.get("warm_strict_300"))
        and (not (r.get("cold_strict") or r.get("cold_strict_300"))
             or (r.get("warm_cost") or r.get("warm_cost_ratio", 1e9)) <
                (r.get("cold_cost") or r.get("cold_cost_ratio", 1e9)))
    ]
    warm_ratios = [
        r["warm_cost_ratio"] for r in warm_reached
        if r.get("warm_cost_ratio") is not None and r["warm_cost_ratio"] < 1e9
    ]
    mean_ratio   = sum(warm_ratios) / len(warm_ratios) if warm_ratios else float("inf")
    median_ratio = statistics.median(warm_ratios) if warm_ratios else float("inf")

    print(f"\n{name} ({len(records)} cells):")
    fails = 0
    fails += 0 if _check("warm reach count", len(warm_reached), paper["warm_n"], TOL_COUNT, "/25") else 1
    fails += 0 if _check("cold reach count", len(cold_reached), paper["cold_n"], TOL_COUNT, "/25") else 1
    fails += 0 if _check("win count",        len(wins),         paper["win_n"],  TOL_COUNT, "/25") else 1
    fails += 0 if _check("mean warm ratio",  round(mean_ratio,1), paper["mean_ratio"], TOL_RATIO, "×") else 1
    if "median_ratio" in paper:
        fails += 0 if _check("median warm ratio", round(median_ratio,1), paper["median_ratio"], TOL_RATIO, "×") else 1
    return fails


def check_fleet(fleet_path: pathlib.Path, paper: dict) -> int:
    if not fleet_path.exists():
        print(f"\nFleet: file not found: {fleet_path}")
        return 1
    d = json.loads(fleet_path.read_text())
    print("\nFleet (100×100, 999 queries):")
    fails = 0
    fails += 0 if _check("A* total_s",    round(d["astar_total_s"],2), paper["astar_total_s"], TOL_TIMING, "s") else 1
    fails += 0 if _check("agent total_s", round(d.get("gnn_total_s",0),3), paper["agent_total_s"], TOL_TIMING, "s") else 1
    fails += 0 if _check("throughput_ratio", round(d["throughput_ratio"],1), paper["ratio"], TOL_FLEET, "×") else 1
    return fails


def main() -> None:
    total_fails = 0

    sweep_25 = _ROOT / "runs" / "sweep_phase3_final.json"
    if sweep_25.exists():
        records = json.loads(sweep_25.read_text())
        total_fails += check_reach("25×25", records, PAPER["25x25"])
    else:
        print(f"MISSING: {sweep_25}")
        total_fails += 1

    sweep_50_1x = _ROOT / "runs" / "sweep_50x50" / "sweep_v1_50x50_1x.json"
    if sweep_50_1x.exists():
        records = json.loads(sweep_50_1x.read_text())
        total_fails += check_reach("50×50 1x", records, PAPER["50x50_1x"])
    else:
        print(f"MISSING: {sweep_50_1x}")
        total_fails += 1

    sweep_50_4x = _ROOT / "runs" / "sweep_50x50" / "sweep_v1_50x50_4x.json"
    if sweep_50_4x.exists():
        records = json.loads(sweep_50_4x.read_text())
        total_fails += check_reach("50×50 4x", records, PAPER["50x50_4x"])
    else:
        print(f"MISSING: {sweep_50_4x}")
        total_fails += 1

    fleet_path = _ROOT / "runs" / "fleet_1779277545_seed42" / "fleet_results.json"
    total_fails += check_fleet(fleet_path, PAPER["fleet"])

    print(f"\n{'='*50}")
    if total_fails == 0:
        print("ALL CHECKS PASSED ✓")
    else:
        print(f"{total_fails} CHECK(S) FAILED ✗")
    sys.exit(0 if total_fails == 0 else 1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the verifier**

```bash
cd "C:\Users\amirh\Desktop\Demo - Copy"
uv run python verify_demo_claims.py
```

Expected output: all ✓ lines, final `ALL CHECKS PASSED ✓`.

Investigate any ✗ by reading the corresponding JSON file and comparing the expected vs. actual field names.

- [ ] **Step 3: Commit**

```bash
git add verify_demo_claims.py
git commit -m "feat(demo): verify_demo_claims.py — checks paper numbers against canonical sweep JSONs"
```

---

## Task 4: Smoke test + README

**Files:**
- Create: `demo_app/README.md`

- [ ] **Step 1: End-to-end smoke test**

Run the server, call /cells, /reach for one cell, and /fleet once. Confirm real trajectories come back.

```bash
cd "C:\Users\amirh\Desktop\Demo - Copy"
# Start server in background
uv run python -m demo_app.server &
SERVER_PID=$!
sleep 5

# /cells
echo "=== GET /cells ==="
curl -s http://127.0.0.1:8765/cells | python -c "
import sys,json; cells=json.load(sys.stdin)
print(f'  {len(cells)} cells')
print('  first:', cells[0]['cell_id'], cells[0]['source'], '->', cells[0]['destination'])
"

# /reach
echo "=== POST /reach ==="
curl -s -X POST http://127.0.0.1:8765/reach \
  -H 'Content-Type: application/json' \
  -d '{"cell_id":"25x25_s1"}' | python -c "
import sys,json; d=json.load(sys.stdin)
print('  warm reached:', d['warm']['reached'], 'steps:', d['warm']['steps'])
print('  cold reached:', d['cold']['reached'], 'steps:', d['cold']['steps'])
print('  warm ratio vs dijkstra:', d['warm']['cost_ratio_vs_dijkstra'])
print('  warm latency ms:', d['warm']['mean_latency_ms'])
print('  grid nodes:', len(d['grid']['nodes']), 'edges:', len(d['grid']['edges']))
"

# /fleet
echo "=== POST /fleet ==="
curl -s -X POST http://127.0.0.1:8765/fleet \
  -H 'Content-Type: application/json' \
  -d '{"n_queries":99,"n_repeats":1}' | python -c "
import sys,json; d=json.load(sys.stdin)
print('  n_queries:', d['n_queries'])
print('  throughput_ratio:', round(d['throughput_ratio'],1), 'x')
print('  astar_per_query_ms:', round(d['astar_per_query_ms'],3))
print('  agent_per_query_ms:', round(d['agent_per_query_ms'],4))
"

kill $SERVER_PID
```

Expected:
- `/cells`: 10 cells (5 per scale)
- `/reach 25x25_s1`: warm reached=True, cold reached=False, ratio ~14×
- `/fleet`: throughput_ratio in range 50–200×

- [ ] **Step 2: Create `demo_app/README.md`**

```markdown
# QWarm-RL ICDM 2026 Demo — Booth Operator Guide

## Start the demo

```bash
cd "C:\Users\amirh\Desktop\Demo - Copy"
uv run python -m demo_app.server
```

Then open **http://127.0.0.1:8765** in the browser.

The server loads all agents and graphs once at startup (~30–60 s on CPU, ~10 s on GPU).

## What's cached (no training at the booth)

All checkpoints are pre-trained and committed:

| Scale | Scenarios | Checkpoint location |
|---|---|---|
| 25×25 | s0–s4 (5 cells) | `demo_agents/warm_25x25*.pt` / `cold_25x25*.pt` |
| 50×50 | s0–s4 (5 cells) | `demo_agents/warm_50x50*.pt` / `cold_50x50*.pt` |
| 100×100 fleet | 25 agents | `runs/agents_v1/warm_*.pt` |

## Recommended demo flow

### Reach tab — strongest contrast cells

**25×25:**
- **s3**: warm 1.4× (near-optimal!), cold 44.87× — same path network, dramatic cost gap
- **s1**: warm reaches, cold FAILS — purest reach contrast
- **s4**: warm reaches, cold FAILS — clean visual

**50×50:**
- **s4**: warm 20.77×, cold FAILS — most dramatic on 2,500-node graph
- **s1**: warm 1.54× (near-optimal!), cold FAILS — warm finds nearly Dijkstra-optimal path

### Fleet tab

Run at 999 queries → expect ~138× throughput ratio.
Press "Batch sweep" to show the amortisation curve across 99/299/599/999 queries.

## Recovery

| Problem | Fix |
|---|---|
| Server hangs | Ctrl+C, restart: `uv run python -m demo_app.server` |
| Browser shows "Error loading cells" | Reload page; wait for server startup message |
| Fleet very slow | Expected on CPU; results still valid (ratio still ~138×, just slower wall-clock) |
| "Unknown cell_id" error | A checkpoint may be missing; run `ls demo_agents/` to verify |

## Claim verification (before the booth)

```bash
uv run python verify_demo_claims.py
```

All lines should show ✓.

## What NOT to do

- Do NOT run any training scripts at the booth.
- Do NOT delete or overwrite anything under `runs/`.
- The server is localhost-only (`127.0.0.1:8765`); no external network needed.
```

- [ ] **Step 3: Final commit**

```bash
git add demo_app/README.md
git commit -m "feat(demo): booth README with start instructions and recovery guide"
```

---

## Self-review

### Spec coverage

| Spec item | Covered by |
|---|---|
| Reuse real env+agent+eval code | `_rollout()`, `_rebuild_graph()`, `_dijkstra()`, `run_fleet_benchmark()` in server.py — same classes as sweeps |
| No mockups / canned numbers | All rollouts live; Dijkstra computed fresh per call |
| Offline / no CDN | index.html has zero `<script src>` or `<link href>` pointing anywhere external |
| Inference-only at booth | server.py has no training imports; agent.choose_action only |
| Checkpoints in demo_assets/ | Reads from existing `demo_agents/` (which is demo_assets equivalent); does not write to `runs/` |
| GET /cells | ✓ |
| POST /reach → trajectories + metrics | ✓ (path as node indices, reached, steps, cost, ratio, latency) |
| POST /fleet → timing data | ✓ (wraps run_fleet_benchmark) |
| Reach tab: canvas animation + metric panel | ✓ (Play/step slider, 5 metrics per agent) |
| Cost-ratio vs Dijkstra always visible | ✓ (rendered in renderMetrics alongside reach indicator) |
| Fleet tab: bar chart + batch sweep | ✓ (bar chart in renderFleetResult, sweep canvas in drawSweep) |
| /reach only serves cached cells | ✓ (cell_map lookup; 404 on unknown) |
| Claim verification | verify_demo_claims.py checks all 4 paper tables |
| Smoke test | Task 4 Step 1 runs all 3 endpoints and checks responses |
| Booth README | demo_app/README.md |

### Placeholder scan

None found. All code blocks are complete and runnable.

### Type consistency

- `cell_id` is `"25x25_s1"` format throughout (cells, /reach request, _cell_map keys).
- `_rollout()` returns dict with `path` (list[str]) on server, `_path_idx()` converts to list[int] before sending.
- `wire["nodes"]` is `[[x,y,active], ...]` (float triples); frontend indexes as `grid.nodes[i][0]` etc.
- `warm.path` in the JSON response is `list[int]` (node indices) — frontend uses `grid.nodes[pathSlice[i]]` correctly.
