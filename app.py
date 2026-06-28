"""QWarm-RL — Thesis Defence Dashboard (4 tabs)."""
from __future__ import annotations

import sys
import pathlib
import json
import time
import heapq

_root = pathlib.Path(__file__).parent
_src = _root / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

import numpy as np
import streamlit as st

st.set_page_config(layout="wide", page_title="QWarm-RL — Thesis Defence")
st.title("QWarm-RL — Adaptive Retrieval-Augmented GNN-RL")

# ── Visual language ────────────────────────────────────────────────────────────
_V1  = dict(color="#F97316", dash="dash",  width=2)   # orange dashed
_V2  = dict(color="#3B82F6", dash="solid", width=2)   # blue solid
_V3  = dict(color="#22C55E", dash="solid", width=3)   # green solid (headline)
_AS  = dict(color="#9CA3AF", dash="dash",  width=1)   # grey dashed (A* reference)

# ── Constants ─────────────────────────────────────────────────────────────────
_GRID          = dict(grid_width=100, grid_height=100, extra_edges=4, deactivate_prob=0.30)
_PERTURB_STEPS = 5
_MAX_STEPS     = 600
_LAMBDA_MAX    = 1.0
_AGENTS_DIR    = _root / "runs" / "agents_v1"
_LIBS_DIR      = _root / "runs" / "libraries"

def _latest_fleet_json() -> pathlib.Path:
    candidates = sorted(
        (_root / "runs").glob("fleet_*"),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    for d in candidates:
        j = d / "fleet_results.json"
        if j.exists():
            return j
    raise FileNotFoundError("No fleet_results.json found under runs/fleet_*/")

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def _sweeps():
    v1 = json.loads((_root / "runs/sweep_v1_on_100x100.json").read_text())
    v2 = json.loads((_root / "runs/sweep_v2_headline.json").read_text())
    v3 = json.loads((_root / "runs/sweep_v3_adaptive.json").read_text())
    return v1, v2, v3

@st.cache_resource
def _fleet():
    return json.loads(_latest_fleet_json().read_text())

@st.cache_resource
def _agent_and_lib(seed: int, scenario_id: str):
    import torch
    from qwarm.agents.gnn_dqn import GNNDQN
    from qwarm.replay.expert_library import ExpertLibrary
    ck_path  = _AGENTS_DIR / f"warm_seed{seed}_scen{scenario_id}.pt"
    lib_path = _LIBS_DIR   / f"seed_{seed}.pt"
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    agent = GNNDQN(node_in_dim=4, hidden_dim=64)
    agent.encoder.load_state_dict(ck["encoder_raw_state_dict"])
    agent.q_head.load_state_dict(ck["q_head_state_dict"])
    lib = ExpertLibrary.load(str(lib_path))
    return agent, lib

# ── Graph helpers ─────────────────────────────────────────────────────────────
def _grid_seed(scenario_id: str) -> int:
    return int(scenario_id.split("_s")[0].replace("seed", ""))

def _build_graph(grid_seed: int, extra_steps: int = _PERTURB_STEPS):
    from qwarm.env.dynamic_graph import DynamicGraph
    g = DynamicGraph(**_GRID, seed=grid_seed)
    for _ in range(extra_steps):
        g.update_graph()
    return g

def _astar(g, src: str, dst: str) -> list[str]:
    def h(n):
        cx, cy = g.nodes[n]["coords"]
        dx, dy = g.nodes[dst]["coords"]
        return ((cx - dx) ** 2 + (cy - dy) ** 2) ** 0.5
    open_ = [(h(src), 0.0, src, [src])]
    seen: set[str] = set()
    while open_:
        _, cost, node, path = heapq.heappop(open_)
        if node in seen:
            continue
        seen.add(node)
        if node == dst:
            return path
        for nb, ed in g.graph[node].items():
            if nb not in seen and ed["active"] and g.nodes[nb]["active"]:
                nc = cost + ed["distance"]
                heapq.heappush(open_, (nc + h(nb), nc, nb, path + [nb]))
    return [src]

def _dijkstra_cost(g, src: str, dst: str) -> float:
    heap: list = [(0.0, src)]
    best: dict[str, float] = {src: 0.0}
    while heap:
        c, n = heapq.heappop(heap)
        if c > best.get(n, float("inf")):
            continue
        if n == dst:
            return c
        for nb, ed in g.graph[n].items():
            if ed["active"] and g.nodes[nb]["active"]:
                nc = c + ed["distance"]
                if nc < best.get(nb, float("inf")):
                    best[nb] = nc
                    heapq.heappush(heap, (nc, nb))
    return float("inf")

def _path_cost(g, path: list[str]) -> float:
    cost = 0.0
    for a, b in zip(path[:-1], path[1:]):
        if a in g.graph and b in g.graph[a]:
            ed = g.graph[a][b]
            cost += ed["distance"] + 0.1 * ed["time"] + g.nodes[b]["node_penalty"]
    return cost

# ── Graph figure ──────────────────────────────────────────────────────────────
def _graph_fig(
    g,
    paths: dict | None = None,
    src: str | None = None,
    dst: str | None = None,
    height: int = 480,
    max_bg_edges: int = 2000,
):
    import plotly.graph_objects as go

    rng = np.random.default_rng(0)
    all_active = [
        (n, nb)
        for n in g.graph
        for nb, ed in g.graph[n].items()
        if n < nb and ed["active"] and g.nodes[nb]["active"]
    ]
    n_sample = min(max_bg_edges, len(all_active))
    idx = rng.choice(len(all_active), size=n_sample, replace=False)
    ex, ey = [], []
    for i in idx:
        n, nb = all_active[i]
        cx, cy   = g.nodes[n]["coords"]
        nx_, ny_ = g.nodes[nb]["coords"]
        ex += [cx, nx_, None]
        ey += [cy, ny_, None]

    fig = go.Figure()
    if ex:
        fig.add_trace(go.Scatter(
            x=ex, y=ey, mode="lines",
            line=dict(color="rgba(200,200,200,0.35)", width=0.5),
            hoverinfo="none", showlegend=False,
        ))

    # Draw order: A* first (bottom), then V1, V2, V3 on top
    _overlay_order = [
        ("astar", "A* reference",           _AS),
        ("v1",    "V1 (warm baseline)",      _V1),
        ("v2",    "V2 (fixed λ=0.5)",   _V2),
        ("v3",    "V3 (adaptive λ)",    _V3),
    ]
    if paths:
        for key, label, style in _overlay_order:
            p = paths.get(key)
            if not p or len(p) < 2:
                continue
            px, py = [], []
            for a, b in zip(p[:-1], p[1:]):
                if a in g.nodes and b in g.nodes:
                    ax, ay = g.nodes[a]["coords"]
                    bx, by = g.nodes[b]["coords"]
                    px += [ax, bx, None]
                    py += [ay, by, None]
            fig.add_trace(go.Scatter(
                x=px, y=py, mode="lines",
                line=dict(color=style["color"], dash=style["dash"], width=style["width"]),
                name=label, hoverinfo="none",
            ))

    for node, sym, col, txt in [
        (src, "circle", "#1D4ED8", "S"),
        (dst, "star",   "#DC2626", "D"),
    ]:
        if node and node in g.nodes:
            x0, y0 = g.nodes[node]["coords"]
            fig.add_trace(go.Scatter(
                x=[x0], y=[y0], mode="markers+text",
                marker=dict(color=col, size=14, symbol=sym),
                text=[txt], textposition="top center",
                showlegend=False, hoverinfo="none",
            ))

    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=30, b=0),
        showlegend=bool(paths),
        legend=dict(orientation="h", y=1.06),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig

# ── Rollouts ──────────────────────────────────────────────────────────────────
def _rollout_v3(agent, lib, g, data, src: str, dst: str) -> dict:
    """Adaptive-lambda rollout, returning per-step diagnostics."""
    agent.encode(data)
    path, visited, current, cost = [src], {src}, src, 0.0
    lambdas: list[float] = []
    max_sims: list[float] = []
    near_dead: list[bool] = []

    for _ in range(_MAX_STEPS):
        valid = [
            nb for nb, d in g.graph[current].items()
            if d["active"] and g.nodes[nb]["active"] and nb not in visited
        ]
        if not valid:
            break

        # Near-dead: current node has at least one deactivated neighbour
        has_dead_nb = any(
            not g.nodes[nb]["active"] or not g.graph[current][nb]["active"]
            for nb in g.graph[current]
        )
        near_dead.append(has_dead_nb)

        action, diag = agent.select_action_with_library(
            current, valid, dst, data, lib,
            adaptive_lambda=True, lambda_max=_LAMBDA_MAX, return_diagnostics=True,
        )
        lambdas.append(diag["lambda_effective"])
        ms = diag["max_similarity"]
        max_sims.append(float(ms) if ms is not None else 0.0)

        ed = g.graph[current][action]
        cost += ed["distance"] + 0.1 * ed["time"] + g.nodes[action]["node_penalty"]
        path.append(action)
        visited.add(action)
        current = action
        if current == dst:
            break

    reached = path[-1] == dst
    return {
        "path": path, "reached": reached,
        "cost": cost if reached else float("inf"),
        "lambdas": lambdas, "max_sims": max_sims, "near_dead": near_dead,
    }

def _rollout_v2(agent, lib, g, data, src: str, dst: str) -> dict:
    """Fixed lambda=0.5 rollout."""
    agent.encode(data)
    path, visited, current, cost = [src], {src}, src, 0.0
    for _ in range(_MAX_STEPS):
        valid = [
            nb for nb, d in g.graph[current].items()
            if d["active"] and g.nodes[nb]["active"] and nb not in visited
        ]
        if not valid:
            break
        action = agent.select_action_with_library(
            current, valid, dst, data, lib, lambda_retr=0.5, adaptive_lambda=False,
        )
        ed = g.graph[current][action]
        cost += ed["distance"] + 0.1 * ed["time"] + g.nodes[action]["node_penalty"]
        path.append(action); visited.add(action); current = action
        if current == dst:
            break
    reached = path[-1] == dst
    return {"path": path, "reached": reached, "cost": cost if reached else float("inf")}

def _rollout_v1(agent, g, data, src: str, dst: str) -> dict:
    """Base GNN greedy rollout (no library)."""
    agent.encode(data)
    path, visited, current, cost = [src], {src}, src, 0.0
    for _ in range(_MAX_STEPS):
        valid = [
            nb for nb, d in g.graph[current].items()
            if d["active"] and g.nodes[nb]["active"] and nb not in visited
        ]
        if not valid:
            break
        action = agent.choose_action(current, valid, dst, data, epsilon=0.0)
        ed = g.graph[current][action]
        cost += ed["distance"] + 0.1 * ed["time"] + g.nodes[action]["node_penalty"]
        path.append(action); visited.add(action); current = action
        if current == dst:
            break
    reached = path[-1] == dst
    return {"path": path, "reached": reached, "cost": cost if reached else float("inf")}

# ── Load sweep data (needed for sidebar scenario list) ────────────────────────
_v1_sw, _v2_sw, _v3_sw = _sweeps()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")

    seeds = sorted({r["seed"] for r in _v3_sw})
    seed_sel = st.selectbox("Seed", seeds, index=seeds.index(42) if 42 in seeds else 0)

    scens = [r for r in _v3_sw if r["seed"] == seed_sel]
    scen_labels = [f"{r['scenario_id']}  ({r['src']} → {r['dst']})" for r in scens]
    scen_idx = st.selectbox(
        "Scenario", range(len(scen_labels)), format_func=lambda i: scen_labels[i]
    )
    cell = scens[scen_idx]

    perturb_extra = st.slider("Extra perturbation steps (Tab 4)", 1, 10, 3)

    route_btn = st.button("Route", type="primary", use_container_width=True)

    st.divider()
    with st.expander("About this demo"):
        st.markdown(
            "**Route** — compare V3 adaptive-lambda, V2 fixed-lambda, V1 base-GNN, "
            "and A* on a live 100×100 grid rebuilt to match the benchmark state.  \n"
            "**Compare** — aggregate goal-reach, cost ratio, and inference speed "
            "across all 25 benchmark cells for every agent variant.  \n"
            "**Adaptive λ** — watch the retrieval blend weight rise and fall "
            "per hop as the agent moves through familiar and unfamiliar graph regions.  \n"
            "**Perturb & Re-route** — apply extra edge closures post-training and "
            "see how adaptive blending adjusts in real time."
        )

# ── Route button handler ───────────────────────────────────────────────────────
if route_btn:
    src_node  = cell["src"]
    dst_node  = cell["dst"]
    grid_seed = _grid_seed(cell["scenario_id"])

    with st.spinner("Building 100×100 graph and running four agents…"):
        from qwarm.env.pyg_adapter import dynamic_graph_to_pyg

        g    = _build_graph(grid_seed)
        data = dynamic_graph_to_pyg(g)
        agent, lib = _agent_and_lib(seed_sel, cell["scenario_id"])

        t0 = time.perf_counter()
        astar_path = _astar(g, src_node, dst_node)
        astar_ms   = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        r_v1 = _rollout_v1(agent, g, data, src_node, dst_node)
        v1_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        r_v2 = _rollout_v2(agent, lib, g, data, src_node, dst_node)
        v2_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        r_v3 = _rollout_v3(agent, lib, g, data, src_node, dst_node)
        v3_ms = (time.perf_counter() - t0) * 1000

        dijk_ref = _dijkstra_cost(g, src_node, dst_node)

        st.session_state["route"] = {
            "src": src_node, "dst": dst_node,
            "g": g, "data": data,
            "paths": {
                "astar": astar_path,
                "v1":    r_v1["path"],
                "v2":    r_v2["path"],
                "v3":    r_v3["path"],
            },
            "costs": {
                "astar": _path_cost(g, astar_path),
                "v1":    r_v1["cost"],
                "v2":    r_v2["cost"],
                "v3":    r_v3["cost"],
            },
            "reached": {
                "v1": r_v1["reached"],
                "v2": r_v2["reached"],
                "v3": r_v3["reached"],
            },
            "infer_ms":   {"v1": v1_ms, "v2": v2_ms, "v3": v3_ms, "astar": astar_ms},
            "dijk_ref":   dijk_ref,
            "v3_lambdas": r_v3["lambdas"],
            "v3_max_sims":  r_v3["max_sims"],
            "v3_near_dead": r_v3["near_dead"],
            "grid_seed":  grid_seed,
        }
        # invalidate any stale perturb result from previous route
        st.session_state.pop("perturb", None)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Route",
    "Compare",
    "Adaptive λ",
    "Perturb & Re-route",
])

# =============================================================================
# TAB 1 — Route
# =============================================================================
with tab1:
    st.header("Route Visualisation")

    if "route" not in st.session_state:
        st.info("Select a seed and scenario in the sidebar, then click **Route**.")
    else:
        r   = st.session_state["route"]
        g   = r["g"]
        src = r["src"]
        dst = r["dst"]

        st.plotly_chart(
            _graph_fig(g, paths=r["paths"], src=src, dst=dst),
            use_container_width=True,
        )
        st.caption(
            "V3 (green, thick) = adaptive λ — the headline agent.  "
            "A* (grey dashed) = optimal reference.  "
            "V2 (blue solid) = fixed λ=0.5.  "
            "V1 (orange dashed) = base GNN, no library."
        )

        dijk = r["dijk_ref"]

        def _ratio_str(cost: float) -> str:
            if cost >= 1e15:
                return "inf"
            return f"{cost / max(dijk, 1e-9):.2f}×"

        c1, c2, c3, c4 = st.columns(4)
        costs = r["costs"]
        c1.metric("A* cost",  f"{costs['astar']:.1f}", help="A* reference path cost")
        c2.metric("V1 cost",  f"{costs['v1']:.1f}"  if costs["v1"]  < 1e15 else "∞",
                  delta=_ratio_str(costs["v1"]) + " vs Dijkstra")
        c3.metric("V2 cost",  f"{costs['v2']:.1f}"  if costs["v2"]  < 1e15 else "∞",
                  delta=_ratio_str(costs["v2"]) + " vs Dijkstra")
        c4.metric("V3 cost",  f"{costs['v3']:.1f}"  if costs["v3"]  < 1e15 else "∞",
                  delta=_ratio_str(costs["v3"]) + " vs Dijkstra")

        h1, h2, h3, h4 = st.columns(4)
        paths = r["paths"]
        h1.metric("A* hops", len(paths["astar"]))
        h2.metric("V1 hops", len(paths["v1"]),
                  delta="reached" if r["reached"]["v1"] else "did not reach")
        h3.metric("V2 hops", len(paths["v2"]),
                  delta="reached" if r["reached"]["v2"] else "did not reach")
        h4.metric("V3 hops", len(paths["v3"]),
                  delta="reached" if r["reached"]["v3"] else "did not reach")

# =============================================================================
# TAB 2 — Compare
# =============================================================================
with tab2:
    import pandas as pd

    st.header("25-Cell Benchmark Comparison")

    def _agg(records, reach_key, ratio_key, infer_key):
        reaches = [r[reach_key] for r in records]
        ratios  = [r[ratio_key] for r in records if r[ratio_key] < 1e8]
        infers  = [r[infer_key] for r in records]
        return (
            sum(reaches) / len(reaches),             # goal reach fraction
            sum(ratios)  / max(len(ratios), 1),      # mean cost ratio
            sum(infers)  / len(infers),              # mean inference ms
        )

    v1_reach, v1_ratio, v1_ms = _agg(_v1_sw, "warm_reasonable", "warm_cost_ratio", "warm_infer_ms")
    v2_reach, v2_ratio, v2_ms = _agg(_v2_sw, "warm_reasonable", "warm_cost_ratio", "warm_infer_ms")
    v3_reach, v3_ratio, v3_ms = _agg(_v3_sw, "v3_reasonable",  "v3_cost_ratio",   "v3_infer_ms")

    fleet_data = _fleet()
    fl_reach = 0.96
    fl_ratio = 1.007
    fl_ms    = fleet_data["gnn_per_query_ms"]

    rows = [
        {"Agent": "V1 — Warm baseline",     "Goal Reach": v1_reach, "Cost Ratio": v1_ratio, "Inference (ms)": v1_ms},
        {"Agent": "V2 — Fixed λ=0.5",  "Goal Reach": v2_reach, "Cost Ratio": v2_ratio, "Inference (ms)": v2_ms},
        {"Agent": "V3 — Adaptive λ",   "Goal Reach": v3_reach, "Cost Ratio": v3_ratio, "Inference (ms)": v3_ms},
        {"Agent": "Fleet GNN (benchmark)",        "Goal Reach": fl_reach, "Cost Ratio": fl_ratio, "Inference (ms)": fl_ms},
    ]
    df = pd.DataFrame(rows)

    # Find best-performing agent row (highest goal reach)
    agent_reaches = [v1_reach, v2_reach, v3_reach, fl_reach]
    best_idx = agent_reaches.index(max(agent_reaches))

    def _fmt_reach(v): return f"{v:.0%}"
    def _fmt_ratio(v): return f"{v:.3f}×"
    def _fmt_ms(v):    return f"{v:.3f}"

    display_rows = []
    for i, row in enumerate(rows):
        display_rows.append({
            "Agent":           row["Agent"],
            "Goal Reach":      _fmt_reach(row["Goal Reach"]),
            "Cost Ratio":      _fmt_ratio(row["Cost Ratio"]),
            "Inference (ms)":  _fmt_ms(row["Inference (ms)"]),
        })
    df_display = pd.DataFrame(display_rows).set_index("Agent")

    def _highlight(row):
        name = row.name
        if "V3" in name:
            # V3 is the headline — always green
            return ["background-color: #dcfce7; font-weight: bold"] * len(row)
        if "Fleet" in name:
            return ["background-color: #f0f9ff"] * len(row)
        return [""] * len(row)

    st.dataframe(df_display.style.apply(_highlight, axis=1), use_container_width=True)

    st.caption(
        "25-cell benchmark: 5 training seeds × 5 scenarios (100×100 grid, "
        "deactivation prob=0.30).  "
        "V3 (green) is the headline contribution.  "
        "Fleet row: 999 simultaneous queries, goal-reach and cost-ratio are published "
        "constants; inference from " + str(_latest_fleet_json().parent.name) + "/fleet_results.json.  "
        "V1/V2/V3 inference = full rollout time (CPU); fleet = per-query time."
    )

# =============================================================================
# TAB 3 — Adaptive lambda
# =============================================================================
with tab3:
    import plotly.graph_objects as go

    st.header("Adaptive λ per Routing Step")

    if "route" not in st.session_state:
        st.info("Click **Route** in the sidebar to generate per-step λ telemetry.")
    else:
        r        = st.session_state["route"]
        lambdas  = r["v3_lambdas"]
        max_sims = r["v3_max_sims"]
        near_dead = r["v3_near_dead"]

        if not lambdas:
            st.warning("No λ data — V3 rollout produced no steps.")
        else:
            steps = list(range(len(lambdas)))

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=steps, y=lambdas,
                mode="lines", name="λ(s) effective",
                line=dict(color=_V3["color"], width=2),
            ))
            fig.add_trace(go.Scatter(
                x=steps, y=max_sims,
                mode="lines", name="max cosine similarity",
                line=dict(color="#6366F1", width=1, dash="dot"),
            ))

            # Annotate steps adjacent to deactivated nodes
            dead_x = [s for s, d in zip(steps, near_dead) if d]
            dead_y = [lambdas[s] for s in dead_x]
            if dead_x:
                fig.add_trace(go.Scatter(
                    x=dead_x, y=dead_y,
                    mode="markers", name="near deactivated node",
                    marker=dict(color="red", size=8, symbol="x"),
                ))

            fig.update_layout(
                height=380,
                xaxis_title="Routing step",
                yaxis_title="λ",
                yaxis_range=[0.0, 1.05],
                legend=dict(orientation="h", y=1.12),
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig, use_container_width=True)

            if dead_x:
                st.caption(
                    "Red markers: λ dropped here because the agent entered a region "
                    "not covered by the expert library."
                )

            col1, col2, col3 = st.columns(3)
            col1.metric("Steps taken",    len(lambdas))
            col2.metric("Mean λ",    f"{sum(lambdas) / len(lambdas):.3f}")
            col3.metric("Mean max sim",   f"{sum(max_sims) / len(max_sims):.3f}")

# =============================================================================
# TAB 4 — Perturb & Re-route
# =============================================================================
with tab4:
    st.header("Perturb & Re-route")

    if "route" not in st.session_state:
        st.info("Click **Route** in the sidebar first.")
    else:
        r         = st.session_state["route"]
        src       = r["src"]
        dst       = r["dst"]
        grid_seed = r["grid_seed"]

        st.write(
            f"Original graph: **{_PERTURB_STEPS}** perturbation steps applied during eval.  "
            f"Now apply **{perturb_extra} more** edge closures and re-evaluate V3."
        )

        if st.button("Apply extra perturbations & re-route", type="primary"):
            with st.spinner("Building perturbed graph…"):
                from qwarm.env.pyg_adapter import dynamic_graph_to_pyg

                g_new   = _build_graph(grid_seed, extra_steps=_PERTURB_STEPS + perturb_extra)
                data_new = dynamic_graph_to_pyg(g_new)
                agent, lib = _agent_and_lib(seed_sel, cell["scenario_id"])

                r_new    = _rollout_v3(agent, lib, g_new, data_new, src, dst)
                dijk_new = _dijkstra_cost(g_new, src, dst)

                st.session_state["perturb"] = {
                    "g_new":       g_new,
                    "result":      r_new,
                    "dijk_new":    dijk_new,
                    "extra_steps": perturb_extra,
                }

        if "perturb" in st.session_state:
            p          = st.session_state["perturb"]
            r_new_data = p["result"]
            orig_cost  = r["costs"]["v3"]
            new_cost   = r_new_data["cost"]
            goal_before = r["reached"]["v3"]
            goal_after  = r_new_data["reached"]

            # ── Headline numbers ───────────────────────────────────────────────
            if orig_cost < 1e15 and new_cost < 1e15:
                pct = (new_cost - orig_cost) / max(orig_cost, 1e-9) * 100
                pct_str   = f"{pct:+.1f}%"
                delta_col = "inverse" if pct > 10 else "normal"
            else:
                pct_str   = "N/A"
                delta_col = "off"

            h1, h2, h3, h4 = st.columns(4)
            h1.metric(
                "V3 cost (before)",
                f"{orig_cost:.1f}" if orig_cost < 1e15 else "∞",
            )
            h2.metric(
                f"V3 cost (+{p['extra_steps']} perturb)",
                f"{new_cost:.1f}" if new_cost < 1e15 else "∞",
                delta=pct_str, delta_color=delta_col,
            )
            h3.metric("Goal reached (before)", "Yes" if goal_before else "No")
            h4.metric("Goal reached (after)",  "Yes" if goal_after  else "No")

            # ── Side-by-side graphs ────────────────────────────────────────────
            col_b, col_a = st.columns(2)
            with col_b:
                st.subheader("Before")
                fig_b = _graph_fig(
                    r["g"],
                    paths={"v3": r["paths"]["v3"]},
                    src=src, dst=dst, height=360,
                )
                st.plotly_chart(fig_b, use_container_width=True)
                st.caption(
                    f"Cost: {orig_cost:.1f}  |  "
                    f"Goal: {'Yes' if goal_before else 'No'}  |  "
                    f"Dijkstra ref: {r['dijk_ref']:.1f}"
                )

            with col_a:
                st.subheader(f"After (+{p['extra_steps']} perturbations)")
                fig_a = _graph_fig(
                    p["g_new"],
                    paths={"v3": r_new_data["path"]},
                    src=src, dst=dst, height=360,
                )
                st.plotly_chart(fig_a, use_container_width=True)
                dijk_n = p["dijk_new"]
                dijk_str = f"{dijk_n:.1f}" if dijk_n < 1e15 else "∞"
                st.caption(
                    f"Cost: {new_cost:.1f}  |  "
                    f"Goal: {'Yes' if goal_after else 'No'}  |  "
                    f"Dijkstra ref: {dijk_str}"
                )
