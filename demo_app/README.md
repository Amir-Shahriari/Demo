# GNN-DQN Warm-Start Pathfinding — ICDM 2026 Demo
## Booth Operator Guide

---

## Prerequisites

- Python 3.11+ with **uv** installed (`pip install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`)
- No internet connection required at the booth — all agents and assets are local
- Ensure `demo_agents/` contains the `.pt` checkpoint files (10 warm + 10 cold agents)

---

## Start the Server

```bash
cd "Demo - Copy"
uv run python -m demo_app.server
```

**Startup time: ~60 seconds.** Watch the terminal — it prints progress for each of the
10 scenarios. Wait for `All startup tasks complete. Server ready.` before opening the browser.

---

## Open the UI

Navigate to: **http://127.0.0.1:8765**

---

## Reach Tab Walkthrough

1. In the **Scenario** dropdown, select any cell (e.g. `25x25_s1` for the most dramatic contrast).
2. Click **Load** — the graph renders immediately (data is precomputed at startup).
3. Click **Play** to animate the agent paths step-by-step.
   - Green path = warm-start agent (pre-trained, transfer-learned).
   - Orange path = cold-start agent (trained from scratch on this graph only).
   - Blue path = Dijkstra optimal reference.
4. Read the **Metrics Panel** on the right:
   - `reached` — did the agent find the destination?
   - `cost ratio vs Dijkstra` — how much more expensive than optimal?
   - `mean latency ms` — per-step decision time.

---

## Fleet Tab Walkthrough

1. Click **Run Benchmark**.
2. Wait ~30 seconds — the benchmark runs 999 queries on a 100×100 graph, 3 repeats each for A\* and GNN.
3. Read the result:
   - **Throughput ratio** — how many times faster the GNN fleet is vs A\*.
   - Paper claim: **138× speedup**.

---

## Key Numbers to Point to (Paper Claims)

| Claim | Value |
|---|---|
| Warm reach rate (50×50, 1x train) | 22 / 25 cells |
| Cold reach rate (50×50, 1x train) | 3 / 25 cells |
| Win rate (warm beats cold, 50×50 1x) | 21 / 25 cells |
| Fleet throughput vs A\* (100×100, 999 queries) | **138×** |
| Mean warm cost ratio (25×25) | 4.42× Dijkstra |

Run `uv run python verify_demo_claims.py` to re-verify all 17 claims from the sweep JSON files.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No agents found` / scenario list empty | Check `demo_agents/` — must contain `.pt` files and `manifest.json` |
| `[startup] SKIP cell_id: checkpoint missing` | Re-copy missing `.pt` files into `demo_agents/` |
| `[Errno 10048] address already in use` | Another server is running; kill it: `netstat -ano \| findstr 8765` then `taskkill /PID <pid> /F` |
| Browser shows connection refused | Server not ready yet — wait for `Server ready.` in terminal |
| Fleet endpoint returns 503 | `runs/agents_v1/` directory missing or empty; fleet agent failed to load |
