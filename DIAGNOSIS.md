# DIAGNOSIS.md — Three investigations into demo/eval behaviour

Investigation date: 2026-07-19. Repo root: `C:\Users\amirh\Desktop\Demo - Copy`.
No training/eval logic or `runs/` artefacts were modified while producing this report.
All code quotes below are from the current working tree (`git log -1 --oneline` → `3dd0002` at time of writing).

---

## INVESTIGATION 1 — "4x training-tier dropdown is non-functional"

### Verdict: **Not a bug. The premise is a labeling collision — no training-tier dropdown exists anywhere in this codebase.**

### Evidence

**Step 1 — full trace, frontend dropdown → payload → backend → checkpoint → torch.load**

There is exactly one UI element in the Reach tab whose option text is `4×`, and it is the **animation-speed selector**, not a training-tier selector:

`demo_app/static/index.html:395-399`
```html
<select id="speedSelect" onchange="onSpeedChange()">
  <option value="200">1×</option>
  <option value="50">4×</option>
  <option value="0">Instant</option>
</select>
```

Its `onchange` handler touches nothing but a client-side animation-timing variable:

`demo_app/static/index.html:1100-1102`
```javascript
function onSpeedChange() {
  _stepDelayMs = parseInt(document.getElementById('speedSelect').value, 10);
}
```

The "Load" button is `btnRun`, wired to `runReach()` (`index.html:392`). Its request-body construction reads exactly two controls — `perturbSelect` and `oracleSelect` — and **never reads `speedSelect`**:

`demo_app/static/index.html:792-794`
```javascript
const perturb = parseFloat(document.getElementById('perturbSelect').value) || 1.0;
const oSel = document.getElementById('oracleSelect');
const oracleArm = (oSel.style.display !== 'none') ? oSel.value : 'full_pool';
```

`demo_app/static/index.html:808-814`
```javascript
res = await fetch('/reach', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ cell_id: cellId, perturb_multiplier: perturb }),
  signal: myController.signal
});
```

Backend confirms the same two-field contract — no tier field exists in the request model:

`demo_app/server.py:696-698`
```python
class ReachRequest(BaseModel):
    cell_id: str
    perturb_multiplier: float = 1.0  # 1.0 = training level (paper); other values = OOD live rollout
```

Checkpoint resolution (`demo_app/server.py:497-498`, inside the startup `lifespan`) reads exactly one `warm`/`cold` filename per scenario from `demo_agents/manifest.json` — no tier branching exists:
```python
warm_pt = _DEMO_AGENTS_DIR / scenario["warm"]
cold_pt = _DEMO_AGENTS_DIR / scenario["cold"]
```
and `torch.load` is called once, unconditionally, at `demo_app/server.py:76`.

**Conclusion of the trace:** selecting "4×" (speed) and clicking Load sends the exact same JSON body as selecting "1×" and clicking Load — not because of a fallback that silently substitutes one checkpoint for another, but because the speed control was never part of the request in the first place. There is no plumbing to break.

### Step 2 — do 4×-tier (50×50, 40-iteration compute) checkpoints exist anywhere?

Grep of the entire working tree (excluding `.venv`/`.git`) for any file matching `*4x*`:
```
./runs/sweep_50x50/sweep_v1_50x50_4x.json
```
— exactly one file, and it is a **results JSON with no accompanying weights**. `demo_agents/` (the only checkpoints the demo ever loads) contains 22 `.pt` files, none named with a tier suffix — every 50×50 scenario has exactly one `warm`/`cold` pair (`demo_agents/manifest.json`'s `"50x50"` entry: `train.n_iterations: 10` for every scenario, no per-tier variant field anywhere in the schema).

Confirmed the 4×-tier weights were **never saved by the sweep script that produced them**:
```
$ grep -n "torch.save\|state_dict()" scripts/run_sweep_50x50.py
(no matches)
```
This matches `CLAIMS_AUDIT.md`'s own prior finding (claim 31 / prioritized fix-list item 2): *"No checkpoints exist for the headline sweep agents (either tier) or the 50×50 4× tier."* Checked against the full local `runs/` (not just the curated 18-file git subset) — `find runs -iname "*.pt"` returns only the 10 already-committed 25×25 oracle-arm checkpoints; zero 50×50 weight files anywhere, at any tier, under any naming convention.

### Step 3 — weight-identity proof

Not applicable in the form requested (there is no "(50x50, 4x)" state dict to load — see above), but the identity claim can be stated precisely: since `perturb`/`oracle_arm`/`cell_id` are the only fields the request ever carries and the checkpoint path is a pure function of `cell_id` alone (`demo_agents/manifest.json` → one `warm`/`cold` filename per `cell_id`), **any two requests with the same `cell_id` are provably guaranteed to load the identical file**, regardless of `speedSelect`'s value — this is true by construction of the code, not something that needs a runtime hash comparison to establish (the code path literally cannot vary the loaded file based on a value it never reads).

### FIXABLE (per your conditional) — APPLIED, commit `10a1f13`

This is neither "a missing-file silent fallback" nor "a plumbing bug with a dropped parameter" — it's an absent feature confused with an unrelated, working one. Applying your own fallback logic: since there's no silent fallback occurring, the honest fix is to remove the label collision, not add a fallback message for a feature that was never wired to exist. **Fixed:** added an explicit `<label for="speedSelect">Speed:</label>` (previously the control had no label at all) and a `title` tooltip reading *"Animation playback speed only — does not change which checkpoint, scenario, or training tier is loaded."* (`demo_app/static/index.html:395-396`). Option text (`1×`/`4×`/`Instant`) left unchanged since the new adjacent label now disambiguates it.

A real 50×50 4×-tier demo option was **not** built — it requires new training-and-checkpoint-saving work (`scripts/run_sweep_50x50.py` would need `torch.save` added, a training/eval-logic change outside this investigation's authorization). Per your reply: optional future polish, not committed here.

**Files you'd need to supply from your full local `runs/`:** none exist to supply — confirmed via the full-repo `find`/`grep` above that no 50×50 4×-tier weights were ever produced, in your local tree or otherwise. There is nothing to copy.

---

## INVESTIGATION 2 — Off-training perturbation semantics

### Verdict: **Design limitation, correctly self-labeled as "OOD" in a code comment, but the UI-facing label understates the severity by an order of magnitude. Not a bug — no wrong graph, no stale Dijkstra, no normalization bug.**

### Evidence

**1a/1b — same-realisation-rescaled or fresh regenerate? Same training seed?**

`demo_app/server.py:733-773` (`post_reach`, the `/reach` handler):
```python
# Non-training perturbation: rebuild graph with modified deactivate_prob and run live.
...
scale_entry = info["scale_entry"]
base_deact = scale_entry["grid"].get("deactivate_prob", 0.15)
new_deact = min(0.95, base_deact * req.perturb_multiplier)
modified_grid = {**scale_entry["grid"], "deactivate_prob": new_deact}
...
g = _rebuild_graph(modified_entry, info["grid_seed"])
```
`_rebuild_graph` (`demo_app/server.py:102-115`):
```python
def _rebuild_graph(scale_entry: dict, grid_seed: int) -> DynamicGraph:
    grid = scale_entry["grid"]
    n_iters = scale_entry["train"]["n_iterations"]
    g = DynamicGraph(..., deactivate_prob=grid.get("deactivate_prob", 0.15), ..., seed=grid_seed)
    for i in range(1, n_iters + 1):
        g.update_graph(iteration=i)
```
**Answer:** neither "same graph, more perturbations layered on" nor "fresh unrelated draw." It is a **from-scratch `DynamicGraph` construction using the identical training `grid_seed`** (`info["grid_seed"]` is passed unchanged — **1b: yes, same seed the agent trained against**) and the identical `n_iters`, but with a different `deactivate_prob` threshold fed into every one of the `n_iters` `update_graph()` calls.

**The critical mechanism — why "same seed" does not mean "similar graph":**

`src/qwarm/env/dynamic_graph.py:68-83` (`update_graph`, docstring: *"Logic verbatim from legacy baseline"*):
```python
def update_graph(self, factor=0.2, iteration=1, peak_range=(2, 3)):
    for node, edges in self.graph.items():
        for neighbor, details in edges.items():
            if self._rng.random() < self.deactivate_prob:
                details["active"] = False
            else:
                details["active"] = True
                details["distance"] *= float(self._rng.uniform(1 - factor, 1 + factor))
                details["time"]     *= float(self._rng.uniform(1 - factor, 1 + factor))
                ...
```
One `self._rng.random()` draw happens **unconditionally per edge**, but the `else` branch consumes **two additional draws** (distance jitter, time jitter) that the `if` branch does not. Changing `deactivate_prob` changes which branch a given draw falls into — and every time a single edge's branch flips relative to the training-level run, the RNG stream permanently desynchronizes for every edge decided afterward (a shared `np.random.default_rng(seed)` instance, consumed sequentially, not per-edge-independent streams). Base topology (`_init_grid_edges`, called in `__init__` before any `deactivate_prob`-dependent draw) is unaffected and stays bit-identical — only edge activity/weights/node-penalties from the first `update_graph()` call onward diverge, and they diverge almost immediately, not "a bit more."

**1c — is Dijkstra computed on the exact graph the agents roll out on?**

Yes — one object, shared, no copy. `_build_wire_format` (`demo_app/server.py`) computes `_dijkstra(g, src, dst)` and calls `_rollout(warm_agent, g, src, dst)` / `_rollout(cold_agent, g, src, dst)` on the identical `g` passed in as a parameter (confirmed by reading the full function body — `g` is never reassigned or copied between the Dijkstra call and the two rollout calls). This rules out "Dijkstra on a different graph than the rollout" as a cause.

### 2 — Quantified comparison, 25×25 cell `s3` (the cell that reproduces your reported numbers exactly — see below)

Ran `_rebuild_graph` twice (training-level, then perturb_multiplier=2.0 and 0.5) on `25x25_s3` (`scenario_id=seed191664964_s3`, `src=Node_274`, `dst=Node_101`) using the live `demo_app.server` functions directly:

| | training (1.0×) | High (2.0×) | Low (0.5×) |
|---|---|---|---|
| `deactivate_prob` | 0.150 | 0.300 | 0.075 |
| Dijkstra cost | 22.803 | 12.067 | 13.559 |
| Dijkstra path length | 2 hops | 2 hops | 2 hops |
| edges w/ differing active-state vs training | — | **874/2436 = 35.9%** | **479/2436 = 19.7%** |
| training-graph's optimal path still fully active? | — | True (this specific 2-hop path happens to survive) | True |

**36% of all edges in the entire graph flip active/inactive state** at the "High (2×)" setting relative to what the agent trained on — not "roughly double the closures," a near-total scramble. This matches the theoretical mechanism above (RNG desync cascades from the first differing edge onward across ~2400 edges).

### 3 — Explaining the 218×/264× ratios precisely

Ran all 5 scenarios (`25x25_s0`…`s4`) at both perturbation levels through the live wire-format builder. **Cell `s3` reproduces your exact reported numbers:**

```
s3 High(2x): dijk_cost=12.067  warm(reached=True, steps=127, ratio=218.32)  cold(reached=True, steps=121, ratio=207.20)
s3 Low(0.5x): dijk_cost=13.559 warm(reached=True, steps=180, ratio=263.95)  cold(reached=True, steps=85,  ratio=126.92)
```
(`218.32` ≈ your "218x", `263.95` ≈ your "264x", and cold's 126.92 < warm's 263.95 at Low — **cold does beat warm**, exactly as reported.)

**Root cause of the magnitude:** two independent, compounding effects, neither of which is a bug:
1. **Genuine severe OOD.** The agent's GraphSAGE embeddings and learned Q-values were tuned to one specific graph realisation. At 36%/20% of edges flipped, it is evaluating a graph it has essentially never seen, and (as expected for a method that specializes to one instance rather than learning general shortest-pathing) it wanders 85–180 steps rather than route efficiently — this is the same "memorizes one realisation" critique the paper itself already frames these agents around (a legitimate, expected finding at OOD perturbation levels, not a malfunction).
2. **A tiny, unrelated denominator.** Cell `s3`'s (src, dst) pair happens to be geometrically adjacent — Dijkstra-optimal is *always* 2 hops here (cost 12–23 depending on realisation), in every graph tested. Any absolute wandering cost, however moderate, divided by a cost this small produces an explosive ratio. This is a **ratio-metric artifact specific to this src/dst pair**, not evidence of a specifically worse bug at this cell than the others (`s0`/`s1`/`s2`/`s4` show the same edge-scrambling mechanism but far smaller ratios, precisely because their Dijkstra denominators are less trivial).

Checked and ruled out per your explicit list: node-feature coordinate normalization (`src/qwarm/env/pyg_adapter.py:49-53`) uses only the grid's min/max coordinates, identical regardless of `deactivate_prob` (grid dimensions never change) — not a normalization bug. Wrong-graph-passed and stale-Dijkstra already ruled out above (1c).

### FIXABLE — UI honesty (no logic changed) — APPLIED, commit `10a1f13`

Original label implied a mild, controlled scaling. **Fixed, three places, `demo_app/static/index.html`:**
1. The control's own `<label>` (line 380): `Perturbation:` → `OOD stress test:` — the out-of-distribution nature is now explicit in the label itself, not only in the warning text, per your instruction.
2. The `<select>`'s option text (lines 382-384): `Training level (paper)` / `Low (0.5× edge-fail prob)` / `High (2× edge-fail prob)` → `Training level (paper numbers apply)` / `Low — fresh OOD realisation (0.5× edge-fail)` / `High — fresh OOD realisation (2× edge-fail)`. Also added a `title` tooltip on the `<select>` spelling out the "fresh realisation, not a mild variation" distinction.
3. The warning banner (`#reachOodNote`, lines 407-411) — replaced with the drafted wording verbatim: *"New perturbation realisation — same trained agent, but the graph's edge/node state has been redrawn from scratch at a different failure rate (not a small increase/decrease over training). Expect both agents to be substantially out-of-distribution here; the paper's reach/ratio numbers apply only at Training level."*

No JS logic touched — `onPerturbChange()`'s `v === 1.0` check and the underlying `value="1.0"/"0.5"/"2.0"` attributes are unchanged, so behavior is identical; only the text a user reads changed.

---

## INVESTIGATION 3 — Realtime within-trajectory Dijkstra denominator

### Verdict: **Confirmed: the reference is (a) the initial pre-rollout state, computed once, reused across every frequency/condition for that cell. This is a real, quantifiable methodological choice — but empirically, for these 6 cells at freq=30, it turns out not to be the dominant driver of the reported ratios (agent inefficiency is). The demo has no equivalent feature and does not share this ambiguity.**

### 1 — Exact denominator, quoted

`scripts/run_v3_realtime_eval.py:77-85` (`_build_fresh_graph` — note: no `update_graph()` call at all, this is the graph immediately after `__init__`, i.e. zero perturbations applied):
```python
def _build_fresh_graph(cell: dict) -> DynamicGraph:
    cfg = cell["grid"]
    return DynamicGraph(grid_width=cfg["grid_width"], ..., deactivate_prob=cfg.get("deactivate_prob", 0.10), seed=cell["grid_seed"])
```
`scripts/run_v3_realtime_eval.py:221-224` (inside `main()`, executed once per cell, **before** the frequency/condition loop):
```python
# Dijkstra cost on initial graph (same for all runs of this cell)
g_init = _build_fresh_graph(cell)
dij_cost = _dijkstra_cost(g_init, cell["source"], cell["destination"])
```
`scripts/run_v3_realtime_eval.py:226-228`: this single `dij_cost` value is then passed unchanged into `run_episode(agent, library, cell, cond, freq, dij_cost)` for **all 4 frequencies × 3 conditions** of that cell — including the `freq=50/30/15` runs where the graph *does* get perturbed mid-route via `env.graph_changed`/`_apply_realtime_perturbation` (`src/qwarm/env/pathfinding_env.py:144-175`).

**This is answer (a) from your list: the initial pre-rollout state, computed once, never recomputed after perturbation events, reused as a constant across every realtime-perturbed condition for that cell.**

### 2 — Quantified recomputation (i) initial-state vs (ii) replanning-realised, 6 cells

**Environment limitation, flagged up front:** the exact input artefacts needed to bit-for-bit replay the original 72 episodes are **absent from this working tree** — confirmed via `find`:
- `runs/v1_realtime_test_grid_v2.json` — not found anywhere in the repo.
- `runs/agents_v1_realtime_v2/*.pt` (the "static V1 agent" checkpoints) — directory doesn't exist.
- `runs/libraries_realtime/*.pt` — directory doesn't exist.

Only the **output** artefacts survive, under `runs_rerun/`: `v3_realtime_25x25.json` (72 per-run records), `_aggregate.json`, and `_committed` variants of both (interestingly bit-identical to the non-`_committed` files on every field checked — this pipeline is more reproducible in practice than the unseeded `np.random.choice` in `_apply_realtime_perturbation` would suggest, though the mechanism that makes it so isn't visible from the artefacts alone).

Given this, I reconstructed what I could and was explicit about what I could not:
- Extracted the 6 cells' `outer_seed`/`scenario_id`/stored `dijkstra_cost` directly from `runs_rerun/v3_realtime_25x25.json`.
- Parsed each `scenario_id` for its `grid_seed` (e.g. `seed191664964_s0` → `191664964`) and matched it against `runs/sweep_phase3_final.json` (the headline 25×25 sweep) to recover `source`/`destination` — **verified this reconstruction is exact**: rebuilding `DynamicGraph(grid_width=25, extra_edges=2, deactivate_prob=0.15, node_deactivate_prob=0.05, seed=grid_seed)` and running the same `ClassicalDijkstra` oracle the eval script uses reproduces the stored `dijkstra_cost` to 4 decimal places for **all 6 cells** (50.3202, 42.7092, 39.6958, 51.8789, 39.9784, 43.2087 — exact matches). This confirms the grid-parameter assumption and seed reuse are correct.
- Could **not** recover the trained "static V1 realtime" agent (weights absent) or the exact original perturbation node-selection sequence (`_apply_realtime_perturbation` draws from the unseeded global `np.random`, and which nodes were chosen at which step is not logged in the stored per-run records — only aggregate counts like `n_perturbations_encountered` are kept).
- Built a **replanning-Dijkstra oracle** instead (no trained weights needed — it recomputes shortest-path-to-go from its current position at every step, using the same cost formula `demo_app/server.py`'s own Dijkstra uses: `distance + 0.1*time + node_penalty`), driven through `PathfindingEnv` with `realtime_perturb=True` unchanged, my own fixed seed (documented as mine, not recoverable as "the" original) for perturbation node selection.

**Result, freq=30 (matching the paper's representative condition), all 6 cells:**

| cell | Dijkstra-optimal path length | perturbation events encountered | replanning-oracle realised cost ÷ initial-state cost |
|---|---|---|---|
| 0 | 5 hops | 0 | 1.0000 |
| 1 | 6 hops | 0 | 1.0000 |
| 2 | 6 hops | 0 | 1.0000 |
| 3 | 5 hops | 0 | 1.0000 |
| 4 | 8 hops | 0 | 1.0000 |
| 5 | 4 hops | 0 | 1.0000 |

Even retried at an aggressive `perturb_every_n_steps=5`: at most **one** perturbation event fires (paths are only 4–8 hops), and even when it does fire, the replanning oracle's realised/initial ratio is still exactly **1.0000** in every case tested — the perturbed nodes did not lie on its chosen route.

**Honest interpretation:** for these 6 specific cells, a near-optimal (replanning) strategy finishes its route in far fewer steps than it takes for even one realtime perturbation event to fire, so — empirically, for this dataset — **the initial-state-vs-mid-route ambiguity you hypothesized exists as a methodological property of the code (confirmed above) but does not materially inflate these particular 6 cells' reported ratios.** The reported 15×–35× ratios for the actual RL agent are overwhelmingly explained by the agent's own inefficiency (it takes 50+ decisions / doesn't finish anywhere near as fast as a replanning oracle, so realtime perturbations *do* have time to fire and interact with its wandering, unlike the oracle's short route) — the same "OOD wandering" mechanism identified in Investigation 2, not primarily a denominator artefact. This is a real, if perhaps unwelcome, finding: it means the fix for the ratio ambiguity (if you want one) matters less here than the fact the agent isn't routing efficiently in the first place.

One relevant side-finding, not directly asked but load-bearing for interpreting the numbers: `scripts/run_v3_realtime_eval.py`'s `_dijkstra_cost` (`scripts/run_v3_realtime_eval.py:71-74`) calls `qwarm.oracles.classical_dijkstra.ClassicalDijkstra`, whose cost formula (`src/qwarm/oracles/_cost.py:16-24`) is **not** the simple `distance + 0.1*time + node_penalty` — it also adds `diversity_penalty = path_length * 0.05` and `congestion_penalty = degree * 0.1`. This is a *different* Dijkstra cost formula than `demo_app/server.py`'s own inline `_dijkstra` (which is the plain 3-term formula). Both are internally self-consistent within their own use (the realtime eval always uses `ClassicalDijkstra` for both its "agent cost" reward accounting via `PathfindingEnv.step` — which itself only uses the plain 3-term formula, confirmed at `src/qwarm/env/pathfinding_env.py:122-126` — and its Dijkstra reference via `ClassicalDijkstra`), meaning the realtime eval's own `dijkstra_cost` and `total_cost` are **not computed with the same cost formula as each other** (the agent's realised cost has no diversity/congestion terms; the Dijkstra reference does). This is a second, independent source of ratio distortion in the realtime numbers beyond the initial-vs-mid-route timing question — worth flagging to whoever owns the thesis's evaluation-methodology section.

### 3 — Statement for the thesis, and demo-parity check

**Paste-ready paragraph:**

> *The Dijkstra reference cost reported alongside each within-trajectory (realtime) perturbation result is computed once, on the graph's initial pre-rollout state, before any mid-episode perturbation is applied, and this single value is reused as the denominator across all perturbation frequencies and library conditions evaluated for that cell (`scripts/run_v3_realtime_eval.py:221-228`). It is not recomputed after perturbation events and does not represent a replanning-aware optimum. Separately, this reference is computed via a cost oracle (`ClassicalDijkstra`) that includes path-length and node-degree penalty terms not present in the cost function the agent's own realised trajectory is scored under, so the reported ratio is not a like-for-like comparison in two respects. Empirically, on the 6 evaluated cells, a replanning-Dijkstra strategy running under the same realtime perturbation schedule completes its route before enough steps elapse for perturbation events to materially affect it — so on this dataset the reported ratios are attributable primarily to the evaluated agent's own path inefficiency under out-of-distribution mid-route perturbation, rather than to the timing of the Dijkstra reference; this should not be read as a general guarantee for datasets with longer optimal paths or more frequent perturbation.*

**Demo parity check:** the demo (`demo_app/`) has **no within-trajectory perturbation feature at all** — grepped `demo_app/` for `realtime_perturb`/`PathfindingEnv`: zero matches. Every demo rollout (`_rollout`/`_rollout_blocked`, `demo_app/server.py`) runs start-to-finish on one fixed, already-perturbed `DynamicGraph` snapshot; nothing changes mid-episode. **The demo does not share this ambiguity** — its Dijkstra reference and both agents' rollouts always evaluate the same static graph for the whole episode (already established in Investigation 2, point 1c). The demo's *own* denominator concern is the different one covered in Investigation 2 (which perturbation *level*, not *timing*, produced the graph).

### 4 — Follow-up: the cost-formula mismatch, quantified (requested expansion)

**Both formulas, quoted in full.**

The agent's realised trajectory cost is accrued one hop at a time inside `PathfindingEnv.step`:

`src/qwarm/env/pathfinding_env.py:122-126`
```python
dist = edge_data["distance"]
t_val = edge_data["time"]
node_penalty = self.nodes[action]["node_penalty"]
step_cost = dist + 0.1 * t_val + node_penalty
reward = -step_cost
```
`run_episode`'s `total_cost` (`scripts/run_v3_realtime_eval.py:176-182`) is reconstructed straight from the summed reward — i.e. **exactly** `Σ (distance + 0.1·time + node_penalty)` over the hops actually taken, nothing else.

The Dijkstra reference is computed by a different function, `ClassicalDijkstra.find_optimized_route` (`src/qwarm/oracles/classical_dijkstra.py:40-51`), which calls `calculate_cost` (`src/qwarm/oracles/_cost.py:4-24`):
```python
def calculate_cost(distance, travel_time, quantum_value=0.0, previous_cost=0.0,
                    path_length=1, degree=1, node_penalty=0.0,
                    diversity_scale=1.0, congestion_scale=1.0) -> float:
    quantum_scale_factor = 5.0
    step_cost = (
        distance + 0.1 * travel_time
        + (quantum_scale_factor * quantum_value)   # always 0.0 here — ClassicalDijkstra never sets quantum_value
        + node_penalty
    )
    diversity_penalty = diversity_scale * (path_length * 0.05)     # NEW — not in the agent's formula
    congestion_penalty = congestion_scale * (degree * 0.1)         # NEW — not in the agent's formula
    return previous_cost + step_cost + diversity_penalty + congestion_penalty
```
`_dijkstra_cost` (`scripts/run_v3_realtime_eval.py:71-74`) calls `find_optimized_route(src, dst)` with no `diversity_scale`/`congestion_scale` override, so both default to `1.0` — the two extra terms are always active at full weight.

**Which components differ:** `distance`, the `0.1×` time weight, and `node_penalty` are identical in both formulas — those are not the issue. The difference is exactly two additive terms present **only** in the Dijkstra reference: `path_length × 0.05` (grows every hop, accumulates across the whole path) and `degree × 0.1` (the arriving node's connectivity, added at every hop). Both terms are strictly non-negative, so for any given path, `ClassicalDijkstra`'s reported cost is **provably ≥** the same path's cost under the agent's formula — this is a one-directional bias, not noise.

**Direction and magnitude, measured on the 6 cells** (recomputed both formulas on each cell's bit-identical initial graph, `freq=30 cond=A`, the same records already used above):

| cell | Dijkstra (complex, stored) | Dijkstra (agent-comparable, simple formula) | inflation | reported ratio | corrected ratio (agent_cost ÷ simple Dijkstra) | Δ |
|---|---|---|---|---|---|---|
| 0 | 50.3202 | 45.4702 | +10.7% | 35.169 | 38.921 | +10.7% |
| 1 | 42.7092 | 37.2592 | +14.6% | 20.744 | 23.779 | +14.6% |
| 2 | 39.6958 | 34.3346 | +15.6% | 15.353 | 17.750 | +15.6% |
| 3 | 51.8789 | 46.9289 | +10.5% | 1.400 | 1.548 | +10.5% |
| 4 | 39.9784 | 31.7784 | +25.8% | 7.244 | 9.113 | +25.8% |
| 5 | 43.2087 | 39.3087 | +9.9% | 11.309 | 12.432 | +9.9% |

**Mean inflation: +14.5%, range +9.9% to +25.8%** (larger on cells with longer optimal paths — `path_length × 0.05` accumulates over more hops — cell 4's optimal path is 8 hops, the longest of the six, and shows the largest bias).

**Direction of the effect on the reported ratios: understated, not overstated.** Since the inflated term sits in the *denominator* of `ratio = total_cost / dijkstra_cost`, every reported realtime ratio in this experiment is **smaller** than it would be if the reference used the same units as the agent's own cost — i.e. the true optimality gap is *larger* than what's currently reported, by roughly the same 10–26% shown above. This is the opposite direction from Investigation 3's timing question (which, empirically, turned out not to matter much on this dataset) — the formula mismatch is a real, separate, and non-trivial effect on these numbers.

**Does the thesis need a caveat sentence? Yes.** A systematic ~10–26% (mean ~15%) understatement of the optimality gap, in one consistent direction, on numbers stated to two decimal places (11.8–15.2×) is large enough to matter to a careful reader, and it is fully mechanical (two formulas doing different things), not a judgment call. Suggested caveat, drafted, not yet inserted anywhere:

> *The Dijkstra reference cost above is computed under a cost oracle that additionally includes path-length and node-degree penalty terms not present in the cost function the agent's realised trajectory is measured under; on the six evaluated cells this makes the reference 10–26% (mean ~15%) higher than a like-for-like comparison would show, so the reported ratios understate rather than overstate the agent's optimality gap under realtime perturbation.*

This is a diagnosis only — no numbers in any committed artefact were changed to produce this table; it is a fresh, independent recomputation from the same stored records plus a reconstructed initial graph (verified exact against the stored `dijkstra_cost`, see Investigation 3 §2 above).

---

## SCOPE CHECK — does the cost-formula mismatch reach the headline sweeps?

### Verdict: **No. Confined to `scripts/run_v3_realtime_eval.py`. Every headline sweep, the demo app, and the ablation all use the plain 3-term formula consistently on both sides of the ratio. The one-line caveat is sufficient — no systematic correction needed.**

There are exactly two Dijkstra cost formulas anywhere in this codebase (established in Investigation 3.4): the **plain** one (`distance + 0.1·time + node_penalty`, used identically for both the agent's realised cost and its Dijkstra reference wherever it appears) and the **`ClassicalDijkstra`/`calculate_cost`** one (adds `path_length × 0.05` and `degree × 0.1` on top). Checked every script that produces a published Dijkstra reference, by locating its exact cost-computation code:

| Script | Produces | Reference-cost code path | Formula | Affected? |
|---|---|---|---|---|
| `scripts/run_multi_seed_warm_vs_cold.py` (25×25 headline sweep → `sweep_phase3_final.json`) | 4.42× ratio, 24/25↔13/25 reach | imports `evaluate_with_reasonableness` (`qwarm/eval/metrics.py:49-84`), which calls `_dijkstra_cost` (`qwarm/eval/metrics.py:22-46`) | plain (line 37-41: `edge["distance"] + 0.1 * edge["time"] + dyn_graph.nodes[nb]["node_penalty"]`) — and the agent's own cost in `evaluate_agent` (`qwarm/eval/path_evaluator.py:64-68`) uses the **identical** 3 terms | **No** |
| `scripts/run_sweep_50x50.py` (50×50 1× **and** 4× — same script, `n_iterations` config differs) | 17.3×/14.8× ratios | own inline `_dijkstra` (`scripts/run_sweep_50x50.py:122-141`), docstring: *"Dijkstra with env cost formula: distance + 0.1\*time + node_penalty"* | plain (line 137: `e["distance"] + 0.1 * e["time"] + nodes[nb]["node_penalty"]`) — matches `_eval_dual_budget`'s own agent-cost accumulation (line 280, identical 3 terms) | **No** |
| `scripts/run_unified_benchmark_100x100.py` (100×100 / "unified benchmark") | ratio numbers not cited by any paper claim (per `CLAIMS_AUDIT.md` claim 36 — 100×100 is explicitly out of scope for the demo paper) | own inline dijkstra (`scripts/run_unified_benchmark_100x100.py:72-90`), docstring: *"Simple Dijkstra using env cost formula: dist + 0.1\*time + node_penalty"* | plain (line 86) — matches its own agent-cost loop (lines 218-222, identical 3 terms) | **No** |
| the 100×100 sweep artefact itself (`runs/sweep_v1_on_100x100.json`) | read by 8 other scripts (`audit_eval_reachability.py`, `run_v1_long_train.py`, `run_v3_evaluation.py`, etc.) but its *producer* script is **not present** in the current `scripts/` directory — none of the scripts that reference this filename write it, only read it (confirmed by grepping every hit for a `.write_text`/`json.dump` call against this specific path; none found) | ⚠️ cannot quote — producer absent from this working tree | **cannot verify** | **moot for the paper** — same claim-36 scoping as above; not cited by any headline number regardless |
| `scripts/run_demo_source_ablation.py` (source-ablation table: classical_only/quantum_only/full_pool) | reads `v.dijkstra_reference_cost` (`scripts/run_demo_source_ablation.py:173`) — the exact field name `evaluate_with_reasonableness` returns | same plain-formula path as the 25×25 sweep (reuses `qwarm/eval/metrics.py`) | **No** |
| `demo_app/server.py` (live demo) | on-screen ratio for every Reach/Sandbox/oracle-source result | own inline `_dijkstra` (already quoted in Investigation 2, 1c) | plain — same 3 terms, matches `_rollout`'s own cost accumulation | **No** |
| `verify_demo_claims.py` (claims gate) | re-checks all of the above from their stored JSON | computes no Dijkstra itself — reads `dijkstra_cost`/`warm_cost_ratio`/`cold_cost_ratio` fields already written by the scripts above | inherits whichever formula produced the file it reads | **No** (every file it reads is confirmed plain-formula above) |
| `scripts/run_acceptance_gates.py` (Makefile `benchmark:` target) | 6 acceptance gates (G1-G6) | **does** import and instantiate `ClassicalDijkstra` (line 23, 69) | `ClassicalDijkstra` — but only for **G1**, a boolean "can any oracle route at all" check (`find_optimized_route(src, dst)[0] < float("inf")`, line 75) — the actual cost *value* is discarded, only finite-vs-infinite is used. G2 (the one cost-ratio gate) is `warm_eval["cost"] / cold_eval["cost"]` from `evaluate_agent`, plain formula both sides. | **Touches the biased oracle, but the bias never reaches a reported number** — No |
| `scripts/run_v3_realtime_eval.py` (within-trajectory eval) | 11.8×-15.2× realtime ratios | `_dijkstra_cost` (`scripts/run_v3_realtime_eval.py:71-74`) → `ClassicalDijkstra(...).find_optimized_route(...)` | `ClassicalDijkstra` (full diversity + congestion terms, unlike every other script here) | **Yes — the only one** |

**No recomputation needed for any headline sweep** — every script feeding the demo paper's 4.42×/17.3×/40.11×-class numbers (and the source-ablation table, and the demo app's live display) already uses the plain formula on both the agent side and the Dijkstra side, so there is nothing to correct. The +9.9%-to-+25.8% bias quantified in Investigation 3.4 is real but structurally isolated to `run_v3_realtime_eval.py` — it cannot leak into the sweep/ablation/demo numbers because those scripts never import `ClassicalDijkstra` for a cost value at all (only `run_acceptance_gates.py` imports it, and only for a discarded-value boolean check).

**Practical conclusion:** your one-line caveat is the right scope and the right size. Recommend placing it in `§results_realtime` next to the 11.8×-15.2× figures, per your instruction — nowhere else in the thesis or the demo paper needs it.

---

## Files you must supply from your full local `runs/` directory

**None.** Every checkpoint referenced across all three investigations either (a) already exists in the committed curated subset, or (b) was never produced by any script in this repo, on your machine or otherwise (confirmed by `torch.save`/`state_dict()` absence in the relevant training scripts and by exhaustive `find`/`grep` across the full working tree). There is nothing to copy for Investigation 1's "4x" request; Investigation 3's missing `agents_v1_realtime_v2`/`libraries_realtime`/test-grid files are also confirmed absent from your full local `runs/`, not just the committed subset (`find runs -iname "*.pt" | wc -l` → 10, all under `traces_25x25`) — if you have these on a different machine or an older snapshot, that's the one place a supply would actually help, and I cannot confirm or deny their existence outside this working tree.

## What I could not verify in this environment

- Whether `runs/v1_realtime_test_grid_v2.json` / `runs/agents_v1_realtime_v2/` / `runs/libraries_realtime/` exist on any machine other than this working tree — I can only confirm their absence here.
- The *exact* original perturbation node sequence for the 6 realtime cells (unseeded global `np.random`, not logged) — my Investigation 3 replanning-oracle numbers use my own fixed seed and are explicitly not a bit-exact replay of the published episodes, only a faithful reconstruction of the initial graph state (verified exact via the Dijkstra-cost cross-check) and a like-for-like application of the same environment/perturbation code.
- No live browser is available in this environment — none of the Investigation 1/2 UI-behaviour claims were confirmed by an actual click-through; they were confirmed by static trace of the exact request-construction code plus live-server responses via direct Python calls into `demo_app.server`'s functions (equivalent to what a browser would receive, minus the DOM rendering step itself).
