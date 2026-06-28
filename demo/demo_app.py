"""QWarm-RL ICDM 2026 Demo — two-mode Streamlit app.

REACH MODE (25x25 or 50x50)
  Loads pre-trained warm + cold agents, runs both on the SAME perturbed graph
  from the same source→destination, animates both attempts step by step, and
  reports reach / cost / cost-vs-Dijkstra / per-decision latency side by side.
  Evaluates at the SAME graph state the agent trained against (Fix A).
  Defaults to the agent's training query (Fix B).

FLEET MODE (100x100)
  Loads a committed warm agent from runs/agents_v1/, runs batched GNN inference
  vs sequential A*, reports the throughput ratio, and (optionally) sweeps the
  batch size to show per-query cost falling as queries are added.

Launch:
    uv run streamlit run demo/demo_app.py
"""
from __future__ import annotations

import heapq
import json
import pathlib
import sys
import time

import plotly.graph_objects as go
import streamlit as st
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.eval.fleet_benchmark import run_fleet_benchmark
from qwarm.utils.device import resolve_device

# ── Paths ──────────────────────────────────────────────────────────────────────
_ROOT         = pathlib.Path(__file__).parent.parent
_DEMO_AGENTS  = _ROOT / "demo_agents"
_FLEET_AGENTS = _ROOT / "runs" / "agents_v1"

_WARM_COLOR = "#27AE60"
_COLD_COLOR = "#E74C3C"
_DIJ_COLOR  = "#3498DB"

_MAX_ANIM_FRAMES = 60


# ── Device (resolved once; shown in sidebar) ───────────────────────────────────
@st.cache_resource
def _device() -> torch.device:
    return resolve_device("auto")


# ── Unified checkpoint loader (handles both demo_v1 and runs/agents_v1 format) ─

@st.cache_resource(show_spinner="Loading agent …")
def load_agent(path: str, device_str: str) -> GNNDQN:
    device = torch.device(device_str)
    ck = torch.load(path, map_location=device, weights_only=False)
    agent = GNNDQN(
        node_in_dim=ck["node_in_dim"],
        hidden_dim=ck["hidden_dim"],
        device=device,
        seed=0,
    )
    agent._encoder_raw.load_state_dict(ck["encoder_raw_state_dict"])
    agent._q_head_raw.load_state_dict(ck["q_head_state_dict"])
    agent.update_target()
    agent._encoder_raw.eval()
    agent._q_head_raw.eval()
    return agent


# ── Graph reconstruction ───────────────────────────────────────────────────────

def rebuild_eval_graph(manifest_entry: dict) -> DynamicGraph:
    """Rebuild graph at the SAME state evaluated in the committed sweeps.

    The committed sweeps (run_multi_seed_warm_vs_cold.py, run_sweep_50x50.py)
    evaluate on the same DynamicGraph instance right after train_gnn_dqn returns.
    train_gnn_dqn calls update_graph(iteration=i+1) for i in 0..n_iterations-1.
    discover_all_paths saves/restores the RNG (expert_seeding.py:165,230),
    so it has zero net effect on the perturbation sequence.
    Reproducing final state: fresh DynamicGraph(seed=grid_seed) + n_iterations
    calls to update_graph.
    """
    grid = manifest_entry["grid"]
    n_iters = manifest_entry["train"]["n_iterations"]
    g = DynamicGraph(
        grid_width=grid["grid_width"],
        grid_height=grid["grid_height"],
        extra_edges=grid.get("extra_edges", 2),
        deactivate_prob=grid.get("deactivate_prob", 0.15),
        node_deactivate_prob=grid.get("node_deactivate_prob", 0.05),
        seed=manifest_entry["grid_seed"],
    )
    for i in range(1, n_iters + 1):
        g.update_graph(iteration=i)
    return g


# ── Inference ─────────────────────────────────────────────────────────────────

def run_rollout(
    agent: GNNDQN,
    dyn_graph: DynamicGraph,
    src: str,
    dst: str,
    max_steps: int = 300,
) -> dict:
    """Greedy rollout. Times the encoder pass and each choose_action call
    separately so the panel can report mean per-decision inference latency
    (the metric promised in the paper), not Python loop overhead."""
    t0 = time.perf_counter()
    data = dynamic_graph_to_pyg(dyn_graph, device=agent.device)
    agent.encode(data)
    encode_ms = (time.perf_counter() - t0) * 1000

    path = [src]
    visited: set[str] = {src}
    current = src
    cost = 0.0
    decide_s = 0.0
    n_decisions = 0
    for _ in range(max_steps):
        valid = [
            nb for nb, d in dyn_graph.graph[current].items()
            if d["active"] and dyn_graph.nodes[nb]["active"] and nb not in visited
        ]
        if not valid:
            break
        t1 = time.perf_counter()
        action = agent.choose_action(current, valid, dst, data, epsilon=0.0)
        decide_s += time.perf_counter() - t1
        n_decisions += 1
        edge = dyn_graph.graph[current][action]
        cost += (
            edge["distance"]
            + 0.1 * edge["time"]
            + dyn_graph.nodes[action]["node_penalty"]
        )
        path.append(action)
        visited.add(action)
        current = action
        if current == dst:
            break
    reached = path[-1] == dst
    return {
        "path": path,
        "reached": reached,
        "cost": cost if reached else float("inf"),
        "raw_cost": cost,
        "steps": len(path) - 1,
        "encode_ms": encode_ms,
        "per_decision_ms": (decide_s / n_decisions * 1000) if n_decisions else 0.0,
    }


def dijkstra(dyn_graph: DynamicGraph, src: str, dst: str) -> tuple[float, list[str]]:
    """Optimal cost AND path under the same composite edge cost as the rollout."""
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
            path = [dst]
            while path[-1] != src:
                path.append(prev[path[-1]])
            return c, path[::-1]
        for nb, edge in dyn_graph.graph[node].items():
            if not edge["active"] or not dyn_graph.nodes[nb]["active"]:
                continue
            nc = c + edge["distance"] + 0.1 * edge["time"] + dyn_graph.nodes[nb]["node_penalty"]
            if nc < best.get(nb, float("inf")):
                best[nb] = nc
                prev[nb] = node
                heapq.heappush(queue, (nc, nb))
    return float("inf"), []


# ── Plotly figures ─────────────────────────────────────────────────────────────

def _coords(dyn_graph: DynamicGraph, nodes: list[str]) -> tuple[list, list]:
    xs = [dyn_graph.nodes[n]["coords"][0] for n in nodes]
    ys = [dyn_graph.nodes[n]["coords"][1] for n in nodes]
    return xs, ys


def _edge_segments(dyn_graph: DynamicGraph) -> tuple[list, list]:
    """All active edges as one polyline trace with None separators."""
    xs: list = []
    ys: list = []
    seen: set[tuple[str, str]] = set()
    nodes = dyn_graph.nodes
    for u, nbrs in dyn_graph.graph.items():
        if not nodes[u]["active"]:
            continue
        for v, d in nbrs.items():
            if not d["active"] or not nodes[v]["active"]:
                continue
            key = (u, v) if u < v else (v, u)
            if key in seen:
                continue
            seen.add(key)
            xs += [nodes[u]["coords"][0], nodes[v]["coords"][0], None]
            ys += [nodes[u]["coords"][1], nodes[v]["coords"][1], None]
    return xs, ys


def make_reach_fig(
    dyn_graph: DynamicGraph,
    path: list[str],
    src: str,
    dst: str,
    label: str,
    path_color: str,
    dij_path: list[str] | None = None,
) -> go.Figure:
    """Animated rollout figure: static graph context + step-by-step path reveal.

    Trace order: 0 edges, 1 nodes, 2 dijkstra, 3 agent path (animated),
    4 source, 5 destination. Frames only update trace 3, so the animation is
    cheap even on the 50x50 graph.
    """
    nodes = dyn_graph.nodes
    node_ids = list(nodes.keys())
    nxs, nys = _coords(dyn_graph, node_ids)
    node_colors = ["#4A90D9" if nodes[n]["active"] else "#D5D8DC" for n in node_ids]
    exs, eys = _edge_segments(dyn_graph)
    pxs, pys = _coords(dyn_graph, path)

    fig = go.Figure()
    fig.add_trace(go.Scatter(                                   # 0: edges
        x=exs, y=eys, mode="lines",
        line=dict(color="rgba(120,130,140,0.25)", width=0.7),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(                                   # 1: nodes
        x=nxs, y=nys, mode="markers",
        marker=dict(color=node_colors, size=4, opacity=0.55),
        hoverinfo="skip", showlegend=False,
    ))
    if dij_path:                                                # 2: dijkstra
        dxs, dys = _coords(dyn_graph, dij_path)
        fig.add_trace(go.Scatter(
            x=dxs, y=dys, mode="lines",
            line=dict(color=_DIJ_COLOR, width=2, dash="dash"),
            name="Dijkstra optimal",
        ))
    else:
        fig.add_trace(go.Scatter(x=[], y=[], mode="lines", showlegend=False))
    fig.add_trace(go.Scatter(                                   # 3: agent path
        x=pxs[:1], y=pys[:1], mode="lines+markers",
        line=dict(color=path_color, width=3),
        marker=dict(size=6, color=path_color),
        name="agent path",
    ))
    sx, sy = _coords(dyn_graph, [src])
    tx, ty = _coords(dyn_graph, [dst])
    fig.add_trace(go.Scatter(                                   # 4: source
        x=sx, y=sy, mode="markers",
        marker=dict(color="#27AE60", size=15, symbol="star",
                    line=dict(color="white", width=1)),
        name="Source",
    ))
    fig.add_trace(go.Scatter(                                   # 5: destination
        x=tx, y=ty, mode="markers",
        marker=dict(color="#E74C3C", size=14, symbol="square",
                    line=dict(color="white", width=1)),
        name="Destination",
    ))

    # Animation frames: cap at _MAX_ANIM_FRAMES, always end on the full path.
    n = len(path)
    if n >= 2:
        stride = max(1, (n - 1) // _MAX_ANIM_FRAMES + 1)
        cut_points = list(range(1, n, stride))
        if cut_points[-1] != n - 1:
            cut_points.append(n - 1)
        frames = [
            go.Frame(
                data=[go.Scatter(x=pxs[: k + 1], y=pys[: k + 1])],
                traces=[3],
                name=str(k),
            )
            for k in cut_points
        ]
        fig.frames = frames
        fig.update_layout(
            updatemenus=[dict(
                type="buttons",
                direction="left",
                x=0.0, y=1.12, xanchor="left", yanchor="top",
                buttons=[
                    dict(label="▶ Play", method="animate",
                         args=[None, dict(
                             frame=dict(duration=120, redraw=False),
                             transition=dict(duration=0),
                             fromcurrent=True)]),
                    dict(label="⏸ Pause", method="animate",
                         args=[[None], dict(
                             frame=dict(duration=0, redraw=False),
                             mode="immediate")]),
                ],
            )],
            sliders=[dict(
                active=len(frames) - 1,
                x=0.22, y=1.14, xanchor="left", yanchor="top",
                len=0.78,
                currentvalue=dict(prefix="step ", font=dict(size=11)),
                pad=dict(t=0, b=0),
                steps=[dict(
                    method="animate",
                    label=str(k),
                    args=[[str(k)], dict(
                        frame=dict(duration=0, redraw=False),
                        mode="immediate")],
                ) for k in cut_points],
            )],
        )
        # Start with the full path visible (slider at the end); Play replays it.
        fig.data[3].x = pxs
        fig.data[3].y = pys

    fig.update_layout(
        title=dict(text=label, x=0.5, xanchor="center"),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   scaleanchor="x"),
        margin=dict(l=5, r=5, t=80, b=5),
        height=460,
        legend=dict(orientation="h", y=-0.02, font=dict(size=11)),
        plot_bgcolor="white",
    )
    return fig


def make_fleet_fig(result: dict) -> go.Figure:
    astar_ms = result["astar_per_query_ms"]
    gnn_ms   = result["gnn_per_query_ms"]
    gnn_std  = result["gnn_per_query_std_ms"]
    ratio    = result["throughput_ratio"]

    fig = go.Figure([
        go.Bar(
            name="A* sequential",
            x=["Per-query latency (ms)"],
            y=[astar_ms],
            marker_color=_COLD_COLOR,
        ),
        go.Bar(
            name="GNN batched",
            x=["Per-query latency (ms)"],
            y=[gnn_ms],
            error_y=dict(type="constant", value=gnn_std, visible=True),
            marker_color="#2ECC71",
        ),
    ])
    fig.add_annotation(
        text=f"<b>{ratio:.1f}× speedup</b>",
        xref="paper", yref="paper",
        x=0.5, y=0.88,
        showarrow=False,
        font=dict(size=22),
    )
    fig.update_layout(
        title="Fleet throughput — GNN batched vs A* sequential",
        yaxis_title="ms per query (log scale)",
        yaxis_type="log",
        barmode="group",
        height=420,
        margin=dict(l=10, r=10, t=50, b=30),
    )
    return fig


def make_sweep_fig(sweep: list[dict]) -> go.Figure:
    """Per-query latency vs batch size — the amortisation argument, §5 of the paper."""
    ns        = [r["n_queries"] for r in sweep]
    astar_ms  = [r["astar_per_query_ms"] for r in sweep]
    gnn_ms    = [r["gnn_per_query_ms"] for r in sweep]
    ratios    = [r["throughput_ratio"] for r in sweep]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ns, y=astar_ms, mode="lines+markers",
        name="A* sequential", line=dict(color=_COLD_COLOR, width=2.5),
        marker=dict(size=9),
    ))
    fig.add_trace(go.Scatter(
        x=ns, y=gnn_ms, mode="lines+markers+text",
        name="GNN batched", line=dict(color="#2ECC71", width=2.5),
        marker=dict(size=9),
        text=[f"{r:.0f}×" for r in ratios],
        textposition="bottom center",
        textfont=dict(size=12),
    ))
    fig.update_layout(
        title="Per-query latency vs batch size — the shared encoder pass amortises",
        xaxis_title="simultaneous queries",
        yaxis_title="ms per query (log scale)",
        yaxis_type="log",
        height=440,
        margin=dict(l=10, r=10, t=50, b=40),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
    )
    return fig


# ── Scope note (always visible) ───────────────────────────────────────────────

_SCOPE_SUMMARY = (
    "**Honesty by construction:** the warm agent reaches reliably but its routes are "
    "typically **several × the Dijkstra optimum** — the cost ratio is shown next to "
    "every reach indicator. Nothing is mocked; details below."
)

_SCOPE_NOTE = """
**Scope note (ICDM 2026):**
Warm starts reliably but routes are typically **several × Dijkstra optimal** cost —
cost-ratio vs Dijkstra is shown next to each reach indicator.
Across all **5 seed-42 cells** (fresh agent per scenario, same training config):
**warm 5/5 (100%) vs cold 3/5 (60%)** reach rate.
The default scenario is illustrative of the typical warm advantage, not the most extreme cell.
At **50×50** (2 500 nodes) FaithfulQAOA returns immediately (>1 000-node limit), so the
warm signal is **classical A\\* + quantum-inspired-stochastic only** — no QAOA contribution.
All paths and timings come from real trained agents; nothing is mocked.
"""


def _scope_panel() -> None:
    st.info(_SCOPE_SUMMARY)
    with st.expander("Full scope note"):
        st.markdown(_SCOPE_NOTE)


# ── REACH mode ─────────────────────────────────────────────────────────────────

def _fmt_ratio(c: float, d: float) -> str:
    if c >= 1e9 or d <= 0 or d >= 1e9:
        return "N/A"
    return f"{c / d:.2f}×"


def _agent_panel(col, res: dict, fig: go.Figure, dij: float, key: str) -> None:
    with col:
        # Key must be unique per run config: keyed Plotly charts preserve
        # frontend element state, so a fixed key would keep showing the
        # previous scenario's animation after a new run.
        st.plotly_chart(fig, width="stretch", key=key)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Route cost", f"{res['raw_cost']:.1f}"
                  if res["reached"] else "—")
        m2.metric("vs Dijkstra", _fmt_ratio(res["cost"], dij))
        m3.metric("Steps", str(res["steps"]))
        m4.metric("ms / decision", f"{res['per_decision_ms']:.2f}")


def compute_reach(entry: dict, selected_sc: dict, device_str: str,
                  warm_file: str, cold_file: str) -> dict:
    """Heavy path: load agents, rebuild graph, run both rollouts + Dijkstra,
    build figures. Returns everything the render path needs."""
    warm_agent = load_agent(str(_DEMO_AGENTS / warm_file), device_str)
    cold_agent = load_agent(str(_DEMO_AGENTS / cold_file), device_str)

    # All scenarios in a scale share the same grid_seed, so the graph topology
    # is identical across scenarios — only (src, dst) differs.
    eval_entry = dict(entry)
    eval_entry["grid_seed"] = selected_sc["grid_seed"]
    g = rebuild_eval_graph(eval_entry)

    src = selected_sc["source"]
    dst = selected_sc["destination"]
    if src not in g.nodes or dst not in g.nodes:
        return {"error": f"Node not found in graph: src={src!r} or dst={dst!r}"}

    warm_res = run_rollout(warm_agent, g, src, dst)
    cold_res = run_rollout(cold_agent, g, src, dst)
    dij_cost, dij_path = dijkstra(g, src, dst)

    warm_title = ("✅ Warm agent — REACHED" if warm_res["reached"]
                  else "❌ Warm agent — FAILED")
    cold_title = ("✅ Cold agent — REACHED" if cold_res["reached"]
                  else "❌ Cold agent — FAILED")
    warm_fig = make_reach_fig(g, warm_res["path"], src, dst, warm_title,
                              _WARM_COLOR, dij_path)
    cold_fig = make_reach_fig(g, cold_res["path"], src, dst, cold_title,
                              _COLD_COLOR, dij_path)
    return {
        "warm": warm_res, "cold": cold_res,
        "warm_fig": warm_fig, "cold_fig": cold_fig,
        "dij_cost": dij_cost,
        "src": src, "dst": dst,
        "device_str": device_str,
    }


def reach_mode(device: torch.device) -> None:
    st.header("Reach Mode — warm vs cold on the same perturbed graph")

    manifest_path = _DEMO_AGENTS / "manifest.json"
    if not manifest_path.exists():
        st.error(
            f"No manifest found at `{manifest_path}`.  "
            "Run the trainer first:\n\n"
            "```\npython demo/train_demo_agents.py --scales 25 --device auto\n```"
        )
        return

    with open(manifest_path) as fh:
        manifest: dict = json.load(fh)

    available_scales = [k for k in ["25x25", "50x50"] if k in manifest]
    if not available_scales:
        st.error("Manifest exists but contains no trained scales. Re-run the trainer.")
        return

    scale_key = st.sidebar.selectbox("Grid scale", available_scales)
    entry = manifest[scale_key]

    # Scenario picker: all sampled scenarios selectable; training scenario default.
    train_idx = entry.get("training_scenario_index", 0)
    scenarios_list = entry.get("scenarios", [
        # Fallback for old manifests that only stored one scenario
        {"scenario_id": entry.get("scenario_id", "?"),
         "source": entry["source"], "destination": entry["destination"],
         "euclidean_distance": 0.0, "grid_seed": entry["grid_seed"]},
    ])

    def _sc_has_agents(sc: dict) -> bool:
        return bool(sc.get("warm")) and (_DEMO_AGENTS / sc["warm"]).exists() \
            and bool(sc.get("cold")) and (_DEMO_AGENTS / sc["cold"]).exists()

    def _sc_label(i: int, sc: dict) -> str:
        tag = " [trained]" if _sc_has_agents(sc) else " [no agents yet]"
        if i == train_idx:
            tag = " [default]"
        return (f"s{i}: {sc['source']} → {sc['destination']}"
                f"  (d={sc['euclidean_distance']:.1f}){tag}")

    scenario_options = [_sc_label(i, s) for i, s in enumerate(scenarios_list)]
    selected_sc_label = st.sidebar.selectbox(
        "Scenario",
        options=scenario_options,
        index=train_idx,
    )
    selected_sc_idx = scenario_options.index(selected_sc_label)
    selected_sc = scenarios_list[selected_sc_idx]

    # Each scenario has its own fresh warm+cold pair (the paper's per-cell
    # methodology). Fall back to the default pair only if this scenario's
    # agents have not been trained yet.
    if _sc_has_agents(selected_sc):
        warm_file, cold_file = selected_sc["warm"], selected_sc["cold"]
        if "warm_reached" in selected_sc:
            flags = (
                f"warm {'✓' if selected_sc['warm_reached'] else '✗'}"
                + (f" ({selected_sc['warm_ratio']}× Dijkstra)"
                   if selected_sc.get("warm_ratio") else "")
                + f" · cold {'✓' if selected_sc['cold_reached'] else '✗'}"
            )
            st.sidebar.caption(f"Trainer's post-training eval: {flags}")
    else:
        warm_file, cold_file = entry["warm"], entry["cold"]
        if selected_sc_idx != train_idx:
            st.sidebar.warning(
                "No per-scenario agents trained for this scenario yet — "
                f"falling back to the s{train_idx} agents "
                "(off-training-distribution; results may not reflect the "
                "headline warm-vs-cold contrast). Train them with:\n\n"
                f"`python demo/train_demo_agents.py --scales "
                f"{scale_key.split('x')[0]} --scenarios {selected_sc_idx}`"
            )

    run_btn = st.sidebar.button("▶ Run comparison", type="primary")

    _scope_panel()

    if run_btn:
        with st.spinner("Loading agents, rebuilding graph, running rollouts …"):
            out = compute_reach(entry, selected_sc, str(device),
                                warm_file, cold_file)
            out["scale_key"] = scale_key
            out["scenario_idx"] = selected_sc_idx
            st.session_state["reach_result"] = out

    res = st.session_state.get("reach_result")
    if res is None:
        st.markdown(
            f"**Scale:** {scale_key}  |  "
            f"**Scenario:** `{selected_sc['source']}` → `{selected_sc['destination']}`  "
            f"(grid_seed={selected_sc['grid_seed']})"
        )
        st.markdown(
            f"Warm trained in {entry.get('warm_train_s', '?')}s, "
            f"cold in {entry.get('cold_train_s', '?')}s.  "
            "Press **Run comparison** to launch both agents on the same graph."
        )
        return
    if "error" in res:
        st.error(res["error"])
        return

    if (res.get("scale_key") != scale_key
            or res.get("scenario_idx") != selected_sc_idx):
        st.warning(
            f"Showing the last completed run: **{res.get('scale_key')}**, "
            f"scenario s{res.get('scenario_idx')}. Press **Run comparison** to "
            "run the currently selected scale/scenario."
        )

    st.caption(
        f"`{res['src']}` → `{res['dst']}`  ·  identical architecture and training "
        "budget — only the expert pool differs  ·  blue dashed line = Dijkstra "
        "optimal route  ·  press ▶ Play to replay step by step"
    )

    run_tag = f"{res.get('scale_key')}_{res.get('scenario_idx')}"
    col1, col2 = st.columns(2)
    _agent_panel(col1, res["warm"], res["warm_fig"], res["dij_cost"],
                 f"fig_warm_{run_tag}")
    _agent_panel(col2, res["cold"], res["cold_fig"], res["dij_cost"],
                 f"fig_cold_{run_tag}")

    st.markdown("---")
    dij_str = f"{res['dij_cost']:.2f}" if res["dij_cost"] < 1e9 else "∞"
    d1, d2, d3 = st.columns(3)
    d1.metric("Dijkstra optimal cost", dij_str)
    d2.metric("Warm encoder pass", f"{res['warm']['encode_ms']:.1f} ms")
    d3.metric("Device", res["device_str"])
    st.caption(
        "ms/decision is the mean latency of a single choose_action call "
        "(the per-decision inference latency reported in the paper); the encoder "
        "pass is paid once per graph and shared by every decision."
    )


# ── FLEET mode ─────────────────────────────────────────────────────────────────

_SWEEP_SIZES = [99, 299, 599, 999]


def fleet_mode(device: torch.device) -> None:
    st.header("Fleet Mode — 100×100, batched GNN vs sequential A*")

    warm_files = sorted(_FLEET_AGENTS.glob("warm_*.pt"))
    if not warm_files:
        st.error(f"No warm_*.pt files found in `{_FLEET_AGENTS}`.")
        return

    selected = st.sidebar.selectbox(
        "Agent checkpoint",
        options=[f.name for f in warm_files],
    )
    n_queries = st.sidebar.slider("Queries", min_value=99, max_value=999,
                                  value=999, step=100)
    n_repeats = st.sidebar.slider("GNN timing repeats", min_value=1, max_value=5,
                                  value=3)
    run_btn = st.sidebar.button("▶ Run benchmark", type="primary")
    sweep_btn = st.sidebar.button("📈 Batch-size sweep (≈1 min)")

    _scope_panel()

    agent_path = str(_FLEET_AGENTS / selected)
    device_str = str(device)

    def _build_graph_and_agent() -> tuple[DynamicGraph, GNNDQN]:
        agent = load_agent(agent_path, device_str)
        ck = torch.load(agent_path, map_location="cpu", weights_only=False)
        grid = ck["grid"]
        n_iters = ck.get("train", {}).get("n_iterations", 10)
        g = DynamicGraph(
            grid_width=grid["grid_width"],
            grid_height=grid["grid_height"],
            extra_edges=grid.get("extra_edges", 4),
            deactivate_prob=grid.get("deactivate_prob", 0.30),
            seed=42,
        )
        for _i in range(1, n_iters + 1):
            g.update_graph(iteration=_i)
        return g, agent

    if run_btn:
        with st.spinner(
            f"Loading agent, building 100×100 graph, running "
            f"{n_queries} queries × {n_repeats} repeats …"
        ):
            g, agent = _build_graph_and_agent()
            out = run_fleet_benchmark(
                g, agent, n_queries=n_queries, seed=42, n_repeats=n_repeats,
            )
            out["checkpoint"] = selected
            st.session_state["fleet_result"] = out

    if sweep_btn:
        g, agent = _build_graph_and_agent()
        sweep_results: list[dict] = []
        prog = st.progress(0.0, text="Batch-size sweep …")
        for i, n in enumerate(_SWEEP_SIZES):
            prog.progress(i / len(_SWEEP_SIZES),
                          text=f"Batch-size sweep: {n} queries …")
            sweep_results.append(run_fleet_benchmark(
                g, agent, n_queries=n, seed=42, n_repeats=1))
        prog.progress(1.0, text="Sweep complete")
        st.session_state["fleet_sweep"] = {
            "checkpoint": selected, "results": sweep_results,
        }

    result = st.session_state.get("fleet_result")
    sweep_state = st.session_state.get("fleet_sweep")
    sweep = sweep_state["results"] if sweep_state else None

    if result is None and sweep is None:
        st.markdown(
            f"Fleet benchmark: **{n_queries}** simultaneous queries on a "
            "100×100 graph.  GNN runs all queries in one `batch_infer` call; "
            "A* runs them sequentially."
        )
        st.caption(
            "The throughput ratio grows with query count — the GNN amortises one "
            "`encode()` pass across all queries, so the advantage only pays off at scale.  "
            "At 99 queries expect ~12×; at 999 (the paper setting) expect ~140×.  "
            "First run after load may be slower due to GPU warmup.  "
            "**Batch-size sweep** plots the amortisation curve across "
            f"{_SWEEP_SIZES} queries."
        )
        return

    if result is not None:
        st.caption(f"Last benchmark: `{result.get('checkpoint', selected)}`, "
                   f"{result['n_queries']} queries, "
                   f"{result.get('n_repeats', '?')} GNN timing repeat(s).")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Throughput ratio", f"{result['throughput_ratio']:.1f}×",
                      help="A* sequential / GNN batched")
            st.metric("A* per query", f"{result['astar_per_query_ms']:.3f} ms")
            st.metric(
                "GNN per query",
                f"{result['gnn_per_query_ms']:.4f} ± "
                f"{result['gnn_per_query_std_ms']:.4f} ms",
            )
            st.metric("A* total", f"{result['astar_total_s']:.3f} s")
            st.metric("GNN total", f"{result['gnn_total_s']:.3f} s")
            st.metric("Queries", str(result["n_queries"]))
            device_label = (
                f"CUDA — {torch.cuda.get_device_name(device)}"
                if device.type == "cuda" else str(device)
            )
            st.caption(f"Device: {device_label}")
        with col2:
            st.plotly_chart(make_fleet_fig(result), width="stretch")

    if sweep is not None:
        st.markdown("---")
        st.plotly_chart(make_sweep_fig(sweep), width="stretch")
        st.caption(
            "GNN per-query latency falls as the batch grows (one shared encoder "
            "pass amortised over all queries); sequential A* stays flat, so total "
            "cost grows linearly with fleet size."
        )


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="QWarm-RL — ICDM 2026 Demo",
        page_icon="🔀",
        layout="wide",
    )
    st.title("QWarm-RL — Quantum-Inspired Warm-Start GNN-RL Pathfinding")
    st.caption("ICDM 2026 Demo Track · reach reliability + fleet throughput")

    device = _device()
    device_label = (
        f"CUDA — {torch.cuda.get_device_name(device)}"
        if device.type == "cuda" else str(device)
    )
    st.sidebar.markdown(f"**Device:** {device_label}")
    st.sidebar.divider()

    mode = st.sidebar.radio("Mode", ["REACH", "FLEET"], index=0)
    st.sidebar.divider()

    if mode == "REACH":
        reach_mode(device)
    else:
        fleet_mode(device)


if __name__ == "__main__":
    main()
