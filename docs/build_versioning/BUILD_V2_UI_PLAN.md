# Build V2 — Interactive UI Implementation Plan

> **Purpose:** Lay out, end-to-end, how to turn the V2 (memory-augmented) warm agent + per-seed expert libraries into an interactive web UI where you can pick any (source, destination) pair on the 100×100 graph, watch the warm agent route in real time, perturb edges/nodes, and side-by-side compare warm-with-library vs warm-without-library vs cold.
>
> Read in tandem with `BUILD_V2_OPTION_B_PLAN.md` (architecture) and `BUILD_V1_BASELINE.md` (V1 metrics this UI will let you reproduce on demand).

**Status:** Planning (not yet applied)
**Project folder:** `C:\Users\amirh\Desktop\myproject2`
**Target audience for the UI:** you (research / demo), your thesis examiners (live demo), and optional public read-only deployment for the thesis defense.

---

## 0. Why this is non-trivial

A library `.pt` file alone is **not** enough to run inference. The library stores `(state_emb, action_emb, q_target)` triples — embeddings produced by **a specific encoder**. To recover an action at runtime you also need:

1. The trained **encoder** (so a freshly-observed graph state can be embedded into the same space as the library entries), and
2. The trained **Q-head** (so `Q_network(s, a)` exists), and
3. The exact **graph topology** the library was built on (the library keys actions by `node_id`).

The current `scripts/build_expert_library.py` saves (1) only implicitly — the library captures embeddings post-hoc but the encoder weights themselves are discarded when the Python process exits. **This is the single biggest fix needed before any UI work begins.** It is Phase 0 of this plan.

---

## 1. Goals and non-goals

### Goals
- **G1**: Pick any source and destination on the 100×100 graph and see the warm agent's chosen path step-by-step, with per-step Q-network and Q-retrieval contributions visualised.
- **G2**: Toggle library on/off (and slide `λ_retr` between 0.0 and 1.0) live to see the effect on the same query.
- **G3**: Side-by-side warm-vs-cold comparison: identical query, run both agents, render both paths, report total cost / hops / goal reach.
- **G4**: Perturbation testing: click an edge or node to deactivate it; re-run the agent on the same (src, dst) and see whether it adapts. (This is the visual analogue of the V1 P1 gate that failed 1/20.)
- **G5**: Load any of the 5 seeded graphs (42, 1337, 2024, 7, 314159) and switch between them without a server restart.

### Non-goals
- Training from inside the UI (training takes hours on the GPU; the UI is inference-only).
- A from-scratch redesign of the agent or library API.
- Mobile-first or touch-first design — desktop browser is fine.
- Persisting user-edited perturbations between sessions (a "scenario save" feature is nice-to-have, not a goal).

---

## 2. User stories

| # | As a... | I want to... | So that... |
|---|---|---|---|
| U1 | Researcher | pick (src, dst) and watch the warm agent route | I can sanity-check that the library actually helps on specific cases |
| U2 | Researcher | drag a slider for `λ_retr` between 0 and 1 | I can find the sweet spot empirically and report it in Chapter 4 |
| U3 | Researcher | run warm and cold on the same query and overlay the two paths | I can produce a clean "before/after" figure for the thesis |
| U4 | Researcher | click an edge to deactivate it, then re-run | I can stress-test the agent in front of an examiner without a full sweep |
| U5 | Examiner / viewer | hover over any node and see its `(x, y)`, `node_penalty`, and active flag | I can verify the perturbation is doing what the demonstrator claims |
| U6 | Researcher | flip between seed 42, 1337, 2024, 7, 314159 from a dropdown | I can show that the result is not a one-graph fluke |
| U7 | Researcher | export the current view (graph + paths + decision trace) as a PNG | I can drop it straight into the thesis or a slide |

---

## 3. Architecture overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                            Browser (frontend)                         │
│   - graph canvas (10,000 nodes)                                       │
│   - src/dst picker, λ slider, seed dropdown                           │
│   - perturbation toolbox (click-to-deactivate)                        │
│   - decision-trace panel (per-step Q breakdown)                       │
│                                                                       │
│              HTTP/JSON  (or WebSocket for streamed steps)             │
│                              ↕                                        │
│  ┌────────────────────────────────────────────────────────────────┐   │
│  │                FastAPI inference service (Python)               │   │
│  │   - GET  /seeds                  → list available seeds         │   │
│  │   - GET  /graph/{seed}           → node positions, edges        │   │
│  │   - POST /route                  → run agent, return path+trace │   │
│  │   - POST /perturb                → deactivate edges/nodes       │   │
│  │   - POST /compare                → warm vs cold on same query   │   │
│  │                                                                  │   │
│  │   In-process state:                                              │   │
│  │     - one DynamicGraph per seed (loaded lazily)                  │   │
│  │     - one GNNDQN(warm) checkpoint per seed                       │   │
│  │     - one ExpertLibrary per seed                                 │   │
│  │     - one GNNDQN(cold) checkpoint per seed                       │   │
│  └────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
```

The backend is a thin shim — it owns the heavy objects (graph + agent + library), exposes pure inference endpoints, and never touches the training code.

The frontend is whatever is easiest to ship; see §4 for the recommendation.

---

## 4. Tech stack — recommendation and alternatives

| Stack | Effort | Demo polish | When to pick |
|---|---|---|---|
| **FastAPI backend + Streamlit frontend** (recommended) | ~1 week | Medium-high | Default. You get all 7 user stories with one Python codebase. |
| FastAPI + Dash (Plotly) | ~1 week | Medium | Pick if you already like Dash's callback model. |
| FastAPI + React/Vite + Plotly.js or D3 | ~3 weeks | High | Pick only if you want a polished web app you can deploy publicly. |
| Streamlit only (no separate backend) | ~3 days | Low-medium | Pick for a quick-and-dirty version 0. State management gets painful past U3. |
| Jupyter notebook + ipywidgets | ~2 days | Low | Pick for a one-off figure-generator, not for a defense demo. |

**Recommendation: FastAPI + Streamlit.**

Reasons:
- Single language (Python) — you stay in the same toolchain as the rest of `myproject2`.
- Streamlit + Plotly handles the 10,000-node scatter natively (Plotly scattergl renders ≤50k points smoothly).
- The FastAPI separation means a React frontend can be bolted on later without rewriting the inference layer — important if you decide to publish the thesis as a web demo.
- Hot reload + caching mean iteration is fast.

The rest of this plan assumes FastAPI + Streamlit unless noted.

---

## 5. Phase 0 — Save trained agents (PREREQUISITE)

**Why this is Phase 0:** As explained in §0, library `.pt` files cannot drive inference alone. Without this phase, the UI cannot reach Phase 2.

### 5.1 Modify `scripts/build_expert_library.py`

Add a checkpoint save after `train_gnn_dqn(...)` completes:

```python
# After training, before encoding paths
ckpt_path = pathlib.Path(args.out).with_suffix("").with_name(
    pathlib.Path(args.out).stem + "_agent.pt"
)
torch.save({
    "encoder_raw_state_dict": agent._encoder_raw.state_dict(),
    "q_head_state_dict":     agent.q_head.state_dict(),
    "hidden_dim":            _TRAIN["hidden_dim"],
    "node_in_dim":           4,
    "seed":                  args.seed,
    "grid":                  _GRID,
    "train":                 _TRAIN,
}, ckpt_path)
print(f"  Saved agent checkpoint to {ckpt_path}")
```

This produces, alongside each existing `seed_42.pt`, a matching `seed_42_agent.pt`.

### 5.2 Implication for the existing builds

The libraries you already built for seeds 42, 1337, 2024 do **not** have a matching agent checkpoint. Two options:

- **Option A (recommended):** add the checkpoint-save line and rebuild only seeds 7 and 314159 with the new code. For the three already-built seeds, run a "checkpoint-only" pass that retrains the brief agent identically (same seed, same config) and saves the checkpoint. The library itself can stay as-is because the encoder is deterministic given the seed. Cost: ~3 × 20 min of brief retraining (not the full 6 h sweep — only the brief warm-up).
- **Option B:** rebuild all 5 libraries from scratch with the new code. Cost: ~5 × 6.3 h.

Pick Option A unless you doubt the determinism of the brief-train step.

### 5.3 New helper: `scripts/restore_agent_checkpoint.py`

Single-purpose script that runs the brief warm-up exactly as `build_expert_library.py` does but only writes the agent checkpoint (skips library construction). Used to retrofit existing library files.

### 5.4 Acceptance for Phase 0

- [ ] After running Phase 0, each `runs/libraries/seed_{X}.pt` has a sibling `seed_{X}_agent.pt`.
- [ ] A new file `scripts/sanity_check_checkpoint.py` loads both and runs one greedy rollout from a known (src, dst) — confirms agent + library are mutually loadable and the path is non-empty.

**Effort:** ~2 hours of coding + ~1 hour rebuild for Option A.

---

## 6. Phase 1 — FastAPI inference service

### 6.1 New file: `src/qwarm/serve/inference_service.py`

```python
"""FastAPI inference service for the V2 UI."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch, pathlib

from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.env.pathfinding_env import PathfindingEnv
from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.replay.expert_library import ExpertLibrary

app = FastAPI(title="qwarm V2 inference")

# In-process caches keyed by seed
_GRAPHS:   dict[int, DynamicGraph]   = {}
_AGENTS:   dict[int, GNNDQN]         = {}
_LIBS:     dict[int, ExpertLibrary]  = {}
_PYG_DATA: dict[int, "torch_geometric.data.Data"] = {}

def _load_seed(seed: int) -> None:
    if seed in _AGENTS:
        return
    ckpt = torch.load(f"runs/libraries/seed_{seed}_agent.pt", map_location="cpu")
    g = DynamicGraph(**ckpt["grid"], seed=seed)
    agent = GNNDQN(node_in_dim=ckpt["node_in_dim"],
                   hidden_dim=ckpt["hidden_dim"], seed=seed)
    agent._encoder_raw.load_state_dict(ckpt["encoder_raw_state_dict"])
    agent.q_head.load_state_dict(ckpt["q_head_state_dict"])
    agent._encoder_raw.eval(); agent.q_head.eval()
    _GRAPHS[seed]  = g
    _AGENTS[seed]  = agent
    _LIBS[seed]    = ExpertLibrary.load(f"runs/libraries/seed_{seed}.pt")
    _PYG_DATA[seed] = dynamic_graph_to_pyg(g, device=agent.device)
```

### 6.2 Endpoints

| Method | Path | Body / params | Returns |
|---|---|---|---|
| GET  | `/seeds` | — | `[42, 1337, 2024, 7, 314159]` |
| GET  | `/graph/{seed}` | — | nodes (id, x, y, active, penalty), edges (src, dst, distance, time, active) |
| POST | `/route` | `{seed, src, dst, use_library, lambda_retr, max_steps}` | `{path: [...], total_reward, hops, goal_reached, trace: [...]}` |
| POST | `/compare` | `{seed, src, dst, lambda_retr}` | `{warm_with_lib: {...}, warm_no_lib: {...}, cold: {...}}` |
| POST | `/perturb` | `{seed, op: "edge"\|"node", id, active}` | `{ok: true}` (mutates the cached graph) |
| POST | `/perturb/reset` | `{seed}` | rebuilds the graph from seed (drops user edits) |

The `trace` field is an array, one entry per step: `{state, action, q_network_top5, q_retrieval_top5, valid_actions, picked_index}`. The frontend uses this for the decision-trace panel (U2).

### 6.3 Critical implementation detail: `/route` must mirror `select_action_with_library`

The GNNDQN doesn't currently expose Q-network and Q-retrieval as separate signals (only `select_action_with_library` returns the picked action). The endpoint should re-implement the same logic but return both halves so the UI can display them:

```python
def step_action_with_split_q(agent, library, state_node, valid, dst, data, lam):
    with torch.no_grad():
        emb = agent._encoder_raw(data.x, data.edge_index)
        s_emb = emb[data.node_id_to_idx[state_node]]
        action_embs = torch.stack([emb[data.node_id_to_idx[v]] for v in valid])
        # Q-network
        q_net = agent._compute_q_values(s_emb, action_embs, dst, emb)
        # Q-retrieval (only if lam > 0 and library nonempty)
        q_ret = (library.query(s_emb, action_embs, k=5)
                 if lam > 0 and len(library) > 0
                 else torch.zeros_like(q_net))
        q_final = q_net + lam * q_ret
        idx = int(q_final.argmax().item())
    return valid[idx], q_net.tolist(), q_ret.tolist(), q_final.tolist(), idx
```

(Exact signature of `_compute_q_values` may differ — adapt during implementation.)

### 6.4 Endpoints to deliberately *not* expose

- No training endpoints — training is multi-hour, not interactive.
- No library-edit endpoints — the library is treated as immutable per seed.
- No file-upload endpoints — graphs are seed-derived.

### 6.5 Acceptance for Phase 1

- [ ] `uv run uvicorn qwarm.serve.inference_service:app --reload` starts cleanly.
- [ ] `curl localhost:8000/seeds` returns 5 ints.
- [ ] `curl -X POST localhost:8000/route -d '{"seed":42,"src":"<some-node>","dst":"<some-node>","use_library":true,"lambda_retr":0.5,"max_steps":400}'` returns a non-empty path.
- [ ] Toggling `use_library` between true/false for the same query measurably changes the returned path on at least 1 of 5 hand-picked queries (proves the library is actually wired in).
- [ ] `/perturb` then `/route` shows the agent re-routing.

**Effort:** ~2 days.

---

## 7. Phase 2 — Streamlit frontend (MVP)

### 7.1 New file: `ui/app.py`

Sidebar:
- Seed dropdown (5 options).
- Source node picker (text or numeric input).
- Destination node picker.
- `λ_retr` slider (0.0 – 1.0, step 0.05, default 0.5).
- "Use library" checkbox (default on).
- Buttons: "Route", "Compare warm vs cold", "Reset perturbations".

Main area, two columns:
- **Left:** Plotly scattergl figure with the 100×100 grid. Nodes coloured by active flag; edges drawn as a single line trace for speed. The selected source is a green star, destination a red star, the chosen path a yellow line, the cold-agent path (when compared) a blue dashed line.
- **Right:** Decision-trace panel — for each step in the path, show a small bar chart of `Q_network`, `Q_retrieval`, and `Q_final` for the top 5 candidate next-hops. This makes the contribution of the library obvious. U2.

Below the columns:
- Stats row: total reward, hops, goal reached (✓/✗), wall-clock.

### 7.2 Rendering 10,000 nodes

- Use `plotly.graph_objects.Scattergl` (WebGL-accelerated). On a modern laptop this is smooth.
- Edges: pre-flatten all edges into one trace with `None` separators between segments — one trace, ~80,000 line segments, renders in <500 ms.
- Hover tooltip via `customdata`: `(node_id, x, y, active, penalty)`.
- Click handler via Plotly `clickData` → set src or dst from the click (toggle which one is being set with a radio button).

### 7.3 Streamlit state management

- `st.session_state["seed"]`, `["src"]`, `["dst"]`, `["lambda_retr"]`, `["use_library"]` for inputs.
- Cache `/graph/{seed}` response with `@st.cache_data(ttl=None)` keyed on seed.
- Do **not** cache `/route` — it depends on the user-mutated graph state.

### 7.4 Acceptance for Phase 2

- [ ] Pick seed 42, src=some-corner-node, dst=opposite-corner-node, click Route → a yellow path is overlaid on the grid in <2 s.
- [ ] Move the `λ_retr` slider from 0.5 to 0.0 and re-run → at least one of the 5 default queries produces a different path.
- [ ] All 7 user stories U1-U7 are exercised by the UI.

**Effort:** ~3 days.

---

## 8. Phase 3 — Perturbation testing UI

This is the visual answer to V1's failed P1 gate.

### 8.1 Edge / node deactivation

- A "Perturb mode" toggle in the sidebar. When on, clicking a node deactivates it and a `POST /perturb` fires.
- A small panel lists current perturbations (`<node-37> deactivated`, `<edge a→b> deactivated`) with "undo" links.
- "Reset" button restores the seed-pristine graph.

### 8.2 Re-route on perturbation

- After any perturbation change, automatically re-run `/route` with the current (src, dst) and re-render. The previous path is shown as a faded line so the user sees the change.

### 8.3 Stress mode (optional U4+)

- A button "Deactivate 20 random edges along the current path" runs a one-click stress test — emulates P1.
- Reports: did the agent recover (still reach goal)? What was the cost increase? This produces, in one click, the same data point that the failed V1 P1 gate measured.

### 8.4 Acceptance for Phase 3

- [ ] Deactivating a node on the current path triggers an auto re-route.
- [ ] The new path avoids the deactivated node.
- [ ] Stress mode reports a numeric result, not just a path.

**Effort:** ~2 days.

---

## 9. Phase 4 — Comparison view (warm vs cold vs no-library)

### 9.1 `/compare` endpoint already returns three result blocks (§6.2)

Frontend renders three columns side-by-side, each with a small Plotly figure showing only its own path on the grid, plus a stats row.

Below the three columns: a "delta" row — `warm_with_lib − cold` for reward, hops, goal reach. Coloured green / red.

### 9.2 Multi-query batch mode (optional)

- An "Evaluate on 20 default queries" button runs the same 20 scenario sampler used in the sweep, returns aggregate win-rate + goal-reach + perturbation reasonable rate.
- This produces, in one click, the same numbers the headline sweep produces — but for a single seed, so it runs in seconds.

### 9.3 Acceptance for Phase 4

- [ ] `/compare` returns three blocks; UI shows three figures.
- [ ] Aggregate win-rate from multi-query batch mode is within ±5 pp of the saved sweep result for the same seed.

**Effort:** ~2 days.

---

## 10. Phase 5 — Polish and (optional) public demo

- Export-as-PNG (Plotly built-in).
- "Permalink" — encode `(seed, src, dst, λ, perturbations)` into a URL hash so a specific demo state can be linked.
- Light/dark theme toggle.
- Auth / rate limit if you want to host this on a public URL for the thesis defense. Recommend Cloudflare Tunnel + a basic-auth password for the defense session.

**Effort:** ~2 days.

---

## 11. File / module layout

```
myproject2/
├── docs/build_versioning/
│   ├── BUILD_V1_BASELINE.md
│   ├── BUILD_V2_OPTION_B_PLAN.md
│   ├── BUILD_V2_CHANGELOG.md
│   ├── BUILD_V1_vs_V2_COMPARISON.md
│   └── BUILD_V2_UI_PLAN.md           ← this doc
├── scripts/
│   ├── build_expert_library.py        (MODIFY in Phase 0)
│   ├── restore_agent_checkpoint.py    (NEW in Phase 0)
│   └── sanity_check_checkpoint.py     (NEW in Phase 0)
├── src/qwarm/
│   └── serve/
│       ├── __init__.py                (NEW)
│       └── inference_service.py       (NEW in Phase 1)
├── ui/
│   ├── app.py                         (NEW in Phase 2)
│   ├── components.py                  (NEW in Phase 2 — Plotly helpers)
│   └── api_client.py                  (NEW in Phase 2 — wraps httpx calls)
└── runs/libraries/
    ├── seed_42.pt
    ├── seed_42_agent.pt               (NEW in Phase 0)
    ├── seed_1337.pt
    ├── seed_1337_agent.pt             (NEW in Phase 0)
    ├── seed_2024.pt
    ├── seed_2024_agent.pt             (NEW in Phase 0)
    ├── seed_7.pt
    ├── seed_7_agent.pt                (NEW in Phase 0)
    ├── seed_314159.pt
    └── seed_314159_agent.pt           (NEW in Phase 0)
```

---

## 12. Dependencies to add

To `pyproject.toml`:

```toml
[project.optional-dependencies]
ui = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.32",
    "streamlit>=1.40",
    "plotly>=5.24",
    "httpx>=0.27",
    "pydantic>=2.9",
]
```

Install with `uv sync --extra ui`. Keeps the core training environment lean (the GPU run on the lab machine doesn't need FastAPI installed).

---

## 13. Run commands

After Phase 2:

```bash
# Terminal 1 — backend
uv run uvicorn qwarm.serve.inference_service:app --reload --port 8000

# Terminal 2 — frontend
uv run streamlit run ui/app.py --server.port 8501
```

Browser: `http://localhost:8501`.

---

## 14. Performance targets

| Operation | Target | Notes |
|---|---|---|
| Load a seed (cold-cache) | ≤ 5 s | Loading checkpoint + building DynamicGraph + computing PyG data. |
| `/graph/{seed}` JSON serialise | ≤ 200 ms | 10k nodes + ~80k edges. Pre-cache on backend boot. |
| `/route` end-to-end | ≤ 1 s for ≤100-hop paths | GPU-accelerated; library lookup is O(library_size). |
| Streamlit re-render | ≤ 500 ms | Plotly scattergl is the bottleneck. |
| `/compare` (3 rollouts) | ≤ 3 s | Triple of `/route` cost. |

If any of these are missed by >2× in dev, optimise before the demo.

---

## 15. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| `agent._encoder_raw` / `agent.q_head` attribute names change | Low | Phase 0 sanity-check script catches this immediately. |
| Plotly scattergl chokes on 10k nodes in some browsers | Low | Fall back to PixiJS canvas if Firefox lab machine struggles. Provide an "edges-off" toggle for low-end devices. |
| Library query is non-deterministic across CPU/GPU due to softmax ties | Low | All inference forced to CPU in `inference_service.py` for reproducibility. |
| Examiner sees a path that goes through a "deactivated" node and assumes a bug | Medium | Greyed-out nodes are rendered with X marker + disabled hover. Add an "are inactive nodes traversable?" tooltip with the answer. |
| 6 h library rebuild needed if encoder API changes | High | Snapshot the existing 5 `.pt` files into `runs/libraries/_archive/` before any Phase 0 changes. |
| Streamlit state desync (slider doesn't trigger re-route) | Medium | Use `on_change` callbacks, not bare widgets. Cover in QA pass before demo. |

---

## 16. Implementation order and effort estimate

| Phase | Description | Effort | Blocks demo? |
|---|---|---|---|
| 0 | Save agent checkpoints alongside libraries | 0.5 day | Yes |
| 1 | FastAPI inference service + 5 endpoints | 2 days | Yes |
| 2 | Streamlit MVP (U1, U2, U3, U6) | 3 days | Yes |
| 3 | Perturbation UI (U4, U5) | 2 days | Optional for v0.1 |
| 4 | Warm-vs-cold comparison view (U3, batch mode) | 2 days | Optional for v0.1 |
| 5 | Polish, export, permalink, auth | 2 days | No |

**Total minimum for a working demo (Phases 0-2):** ~5.5 days of focused work.
**Total for a defense-ready demo (Phases 0-4):** ~9.5 days.
**Total for a public-deployable demo (Phases 0-5):** ~11.5 days.

---

## 17. Open decisions requiring input

These should be resolved before Phase 1 starts. Defaults are noted in parentheses.

1. **Backend host:** local-only, or also deployed (Cloudflare Tunnel) for remote viewing? *(default: local-only)*
2. **Persist user perturbations across reloads?** *(default: no)*
3. **Show Q-trace for every step or only on hover?** Every step gets verbose; hover keeps the figure clean. *(default: hover)*
4. **Multi-query batch evaluation runs all 5 seeds or just the active one?** All 5 takes ~5 s × 5 = 25 s. *(default: active seed only, with a "run all seeds" button)*
5. **Source/destination input: free-text node ID, or click-on-graph only?** *(default: both — free text + click)*
6. **A/B mode where two `λ_retr` values are run simultaneously?** Nice for U2 but adds UI complexity. *(default: no for v0.1, yes for v0.2)*

---

## 18. What this contributes to the thesis

Beyond being a demo, the UI is itself thesis material:

- **Chapter 4 (Results)** gets a new figure: "Real-time decision trace for a single perturbed query, with Q-network and Q-retrieval contributions broken out." Much more compelling than aggregate numbers.
- **Chapter 5 (Conclusion)** can include screenshots of failure modes the UI surfaced — these are the kind of qualitative findings a sweep cannot produce.
- **Defense:** A live demo where the examiner picks the (src, dst), watches the agent route, then deactivates a node and watches the agent re-route is significantly more persuasive than slides of mean ± SD. This is the single biggest argument for building the UI.

---

**Next document (when implementation starts):** `BUILD_V2_UI_CHANGELOG.md` — same format as `BUILD_V2_CHANGELOG.md`, tracking each phase as it lands.
