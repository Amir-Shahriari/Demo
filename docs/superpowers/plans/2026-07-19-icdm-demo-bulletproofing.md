# ICDM 2026 Demo Bulletproofing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the ICDM 2026 demo (`demo_app/server.py` FastAPI app + `verify_demo_claims.py` claims gate) launch in one command, run fully offline, never show a reviewer or attendee a stack trace, and have its headline numbers automatically re-derivable from committed artefacts in CI.

**Architecture:** No changes to `src/qwarm/*` (agents, env, oracles) or to any training/eval logic. All work is additive: dependency/lockfile hygiene, a curated slice of `runs/` force-added to git, a launcher script, error-boundary wrapping in `demo_app/server.py` + `demo_app/static/index.html`, an extended (never-shrunk) `verify_demo_claims.py`, two new pytest files, a GitHub Actions workflow, and a rewritten `README.md`.

**Tech Stack:** Python 3.11, FastAPI/Starlette, uvicorn, PyTorch (CPU wheel by default), pytest, uv, GitHub Actions (ubuntu-latest, CPU-only runners).

## Global Constraints

- Do NOT retrain models or change any algorithm, reward, or evaluation logic in `src/qwarm/*`. Checkpoints under `demo_agents/` and `runs/traces_25x25/*/{classical_only,quantum_only}/agent.pt` must stay byte-identical (never re-save, never re-run training scripts).
- Do NOT change any existing threshold/expected-value inside `verify_demo_claims.py`'s current checks (25×25 warm 24±1, cold 13±2, etc.). Only **add** new `check_*` calls. If a new check fails against real committed data, stop and report the discrepancy — do not adjust the check to make it pass.
- CPU-only must be the default install and default runtime path everywhere (pyproject, uv.lock, README, CI). GPU use must remain possible but opt-in.
- Every commit must be small and self-contained (see Task Right-Sizing) — one task = one or a few commits, never one giant commit at the end.
- Windows is the primary dev/attendee platform (PowerShell); GitHub Actions CI runs on `ubuntu-latest`. Anything cross-platform (launcher, tests) must work on both.
- Per user decision: `runs/` stays gitignored in bulk; only a curated allow-list of exact files gets force-added (see Task 2). Per user decision: the ablation claims check covers exactly the cells that have recorded classical_only/quantum_only training data (5 and 4 of 24 solvable 25×25 cells) — it must not claim full 24/24 coverage for those two arms. Per user decision: `demo/` (the legacy Streamlit app) moves under `legacy/`.

---

### Task 1: CPU-first PyTorch dependency (unblock fresh clone on any machine)

**Files:**
- Modify: `pyproject.toml:1-65`
- Modify (regenerate): `uv.lock`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: a `uv sync` that succeeds on a CPU-only machine (Linux/Windows/macOS) without needing the `pytorch-cu128` index. Later tasks (launcher, CI) assume plain `uv sync --extra dev` works without any CUDA index.

**Context:** `pyproject.toml` currently has `[[tool.uv.index]] name = "pytorch-cu128" ... explicit = true` and `[tool.uv.sources]` forcing `torch` (and unused `torchvision`/`torchaudio`, which aren't in `dependencies` and aren't imported anywhere under `src/`) onto that CUDA-only index. `uv.lock` correspondingly has exactly one `torch` package block, version `2.11.0+cu128`, with wheels only for `manylinux_2_28_{aarch64,x86_64}` and `win_amd64` — no macOS wheel, no CPU-tagged wheel. This is the #1 fresh-clone blocker identified in the audit.

- [ ] **Step 1: Remove the CUDA-only index pin, add an opt-in CUDA extra**

Edit `pyproject.toml`. Replace lines 54–65 (the `[[tool.uv.index]]` / `[tool.uv.sources]` block and its comment) with nothing — delete that whole section so `torch` resolves from plain PyPI (which publishes CPU wheels for Linux/Windows/macOS). Add a new optional-dependency group for people who explicitly want CUDA:

```toml
[project.optional-dependencies]
qiskit_backend = ["qiskit>=1.0,<2", "qiskit-aer>=0.13"]
dev = [
    "pytest>=8.3",
    "pytest-cov>=5",
    "pytest-asyncio>=0.24",
    "httpx>=0.27",
    "ruff>=0.6",
    "mypy>=1.11",
    "hypothesis>=6.112",
]
```

(`httpx` is required by FastAPI's `TestClient`, used in Tasks 6 and 7 — it isn't currently a dependency anywhere. `pytest-asyncio` is added defensively for any future async test needs; not otherwise used in this plan.)

Do not add a `cuda` extra with a hard index pin — that reintroduces the same fragility for the one audience (people with an RTX box) who can already `uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --upgrade` by hand after `uv sync`. Document that one-liner in the README instead (Task 13) rather than encoding it in `pyproject.toml`.

- [ ] **Step 2: Regenerate the lockfile**

Run: `uv lock`
Expected: `uv.lock` is rewritten; `grep -c "pytorch-cu128" uv.lock` returns `0`; `grep -A3 'name = "torch"' uv.lock` shows a `source = { registry = "https://pypi.org/simple" }` (or equivalent default index) entry with wheels for multiple platforms including a `macosx` tag and a plain (non-`+cu128`) version string.

If this environment has no outbound network access, this step cannot be completed or verified here — flag it explicitly rather than hand-editing `uv.lock` (it's a generated lockfile with hashes; hand-editing it will produce an inconsistent/unverifiable lock).

- [ ] **Step 3: Verify existing tests still collect against the new lock**

Run: `uv sync --extra dev && uv run pytest --collect-only -q`
Expected: same test count as before the change, no import errors (confirms `torch` still imports fine from the CPU wheel on this machine, whether or not a GPU is present — `resolve_device("auto")` in `src/qwarm/utils/device.py:14-19` already falls back to `cuda:0` only `if torch.cuda.is_available()`, so a CPU wheel with no CUDA build simply reports `cuda.is_available() == False` and everything downstream uses `cpu`).

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "build: make CPU-only torch the default install, drop hard CUDA index pin"
```

---

### Task 2: Commit the curated `runs/` artefact subset the demo and gate need

**Files:**
- Modify: `.gitignore:2`
- Add (force-add, exact paths, byte-identical to what's on disk today — do not regenerate any of these):
  - `runs/sweep_phase3_final.json`
  - `runs/sweep_phase3_traced.json`
  - `runs/sweep_50x50/sweep_v1_50x50_1x.json`
  - `runs/sweep_50x50/sweep_v1_50x50_4x.json`
  - `runs/fleet_1779277545_seed42/fleet_results.json`
  - `runs/eval_reachability_audit.json`
  - `runs/demo_source_ablation.log`
  - `runs/demo_source_ablation_partial.json`
  - `runs/traces_25x25/seed42_seed191664964_s0/classical_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s0/quantum_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s1/classical_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s1/quantum_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s2/classical_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s2/quantum_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s3/classical_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s3/quantum_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s4/classical_only/agent.pt`
  - `runs/traces_25x25/seed42_seed191664964_s4/quantum_only/agent.pt`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: `runs/` paths above exist on a fresh clone. Task 5 (claims gate extension), Task 6 (backend), and Task 8 (smoke test) all depend on these paths being present without running any training/sweep script.

**Context:** `runs/` (176MB / 545 files total) is entirely gitignored today (`git check-ignore -v runs/sweep_phase3_final.json` confirms `.gitignore:2:runs/`). `verify_demo_claims.py` already reads the first 4 files above; `demo_app/server.py:41,527` reads the 10 `agent.pt` files above (only seed42 — `_ORACLE_SEED = 42` at `server.py:42` — has committed oracle-arm checkpoints; the other 4 seeds only have `episodes.jsonl`/`training_trace.jsonl` under `traces_25x25`, no `agent.pt`, which is why oracle-source mode is 25×25-only and doesn't need the other 96MB of `traces_25x25`). The 10 checkpoint files are 92KB each (~920KB total); the JSON/log files above are all under 30KB each. Total addition to git: well under 1MB — nowhere near the full 176MB `runs/` tree, matching the "curated subset" decision.

- [ ] **Step 1: Un-ignore exactly these paths**

Edit `.gitignore`. Change line 2 from `runs/` to a negated allow-list pattern (git requires parent dirs to also be un-ignored before a nested file exception works):

```gitignore
runs/*
!runs/sweep_phase3_final.json
!runs/sweep_phase3_traced.json
!runs/eval_reachability_audit.json
!runs/demo_source_ablation.log
!runs/demo_source_ablation_partial.json
!runs/sweep_50x50/
!runs/sweep_50x50/sweep_v1_50x50_1x.json
!runs/sweep_50x50/sweep_v1_50x50_4x.json
!runs/fleet_1779277545_seed42/
!runs/fleet_1779277545_seed42/fleet_results.json
!runs/traces_25x25/
!runs/traces_25x25/seed42_seed191664964_s0/
!runs/traces_25x25/seed42_seed191664964_s0/classical_only/
!runs/traces_25x25/seed42_seed191664964_s0/classical_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s0/quantum_only/
!runs/traces_25x25/seed42_seed191664964_s0/quantum_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s1/
!runs/traces_25x25/seed42_seed191664964_s1/classical_only/
!runs/traces_25x25/seed42_seed191664964_s1/classical_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s1/quantum_only/
!runs/traces_25x25/seed42_seed191664964_s1/quantum_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s2/
!runs/traces_25x25/seed42_seed191664964_s2/classical_only/
!runs/traces_25x25/seed42_seed191664964_s2/classical_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s2/quantum_only/
!runs/traces_25x25/seed42_seed191664964_s2/quantum_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s3/
!runs/traces_25x25/seed42_seed191664964_s3/classical_only/
!runs/traces_25x25/seed42_seed191664964_s3/classical_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s3/quantum_only/
!runs/traces_25x25/seed42_seed191664964_s3/quantum_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s4/
!runs/traces_25x25/seed42_seed191664964_s4/classical_only/
!runs/traces_25x25/seed42_seed191664964_s4/classical_only/agent.pt
!runs/traces_25x25/seed42_seed191664964_s4/quantum_only/
!runs/traces_25x25/seed42_seed191664964_s4/quantum_only/agent.pt
```

- [ ] **Step 2: Force-add exactly the allow-listed files and verify nothing else slipped in**

```bash
git add .gitignore
git add runs/sweep_phase3_final.json runs/sweep_phase3_traced.json \
  runs/eval_reachability_audit.json runs/demo_source_ablation.log \
  runs/demo_source_ablation_partial.json \
  runs/sweep_50x50/sweep_v1_50x50_1x.json runs/sweep_50x50/sweep_v1_50x50_4x.json \
  runs/fleet_1779277545_seed42/fleet_results.json \
  "runs/traces_25x25/seed42_seed191664964_s0/classical_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s0/quantum_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s1/classical_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s1/quantum_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s2/classical_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s2/quantum_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s3/classical_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s3/quantum_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s4/classical_only/agent.pt" \
  "runs/traces_25x25/seed42_seed191664964_s4/quantum_only/agent.pt"
git status --short
```
Expected: `git status --short` lists exactly `.gitignore` (M) and the 18 files above (A) — nothing else under `runs/` shows as staged. Also run `git ls-files runs/ | wc -l` and confirm it equals `18`.

- [ ] **Step 3: Commit**

```bash
git commit -m "chore: commit curated runs/ artefacts needed by the claims gate and oracle demo mode"
```

---

### Task 3: Relocate the legacy Streamlit app and fix the stale README

**Files:**
- Move: `demo/demo_app.py` → `legacy/demo_streamlit_app.py`
- Move: `demo/DEMO_README.md` → `legacy/DEMO_STREAMLIT_README.md`
- Move: `demo/test_demo_app.py` → `legacy/test_demo_streamlit_app.py`
- Delete: `demo/_multi_query_eval.py`, `demo/_per_cell_sweep.py`, `demo/_per_cell_sweep.log`, `demo/_per_cell_sweep_results.json`, `demo/_retrain_25x25.log`, `demo/_sanity_25x25.py`, `demo/_train_50x50.log`, `demo/_train_per_scenario_25.log`, `demo/_train_per_scenario_50.log`, `demo/train_demo_agents.py` (one-off scripts/logs used to produce the already-committed `demo_agents/` checkpoints; not needed to run or reproduce anything going forward — the checkpoints they produced are already in git)
- Modify: `demo_app/README.md`

**Interfaces:**
- Consumes: nothing from other tasks (independent of Tasks 1–2, but do it before Task 4/12 so the launcher and README don't reference a moving target).
- Produces: a repo where `demo_app/server.py` is unambiguously "the demo," referenced consistently from `demo_app/README.md`.

**Context:** `demo/demo_app.py` is a Streamlit app (REACH + FLEET tabs) superseded by the current FastAPI app `demo_app/server.py` (`/`, `/cells`, `/reach`, `/oracle_reach`, `/sandbox*` — no fleet endpoint). `demo_app/README.md` currently has a "Fleet Tab Walkthrough" section (lines ~47-54) describing the old Streamlit app's UI, which doesn't exist in `demo_app/server.py` / `demo_app/static/index.html` — flagged in `CLAIMS_AUDIT.md` claim 34 as something that "could mislead a reviewer at the booth." `legacy/` already holds one file (`legacy/legacy_working_baseline.py`), so this follows an existing convention.

- [ ] **Step 1: Move the Streamlit app and its test/README into `legacy/`**

```bash
git mv demo/demo_app.py legacy/demo_streamlit_app.py
git mv demo/DEMO_README.md legacy/DEMO_STREAMLIT_README.md
git mv demo/test_demo_app.py legacy/test_demo_streamlit_app.py
```

- [ ] **Step 2: Remove the one-off training/sweep scripts and logs left in `demo/`**

```bash
git rm demo/_multi_query_eval.py demo/_per_cell_sweep.py demo/_per_cell_sweep.log \
  demo/_per_cell_sweep_results.json demo/_retrain_25x25.log demo/_sanity_25x25.py \
  demo/_train_50x50.log demo/_train_per_scenario_25.log demo/_train_per_scenario_50.log \
  demo/train_demo_agents.py
rmdir demo 2>/dev/null || true
```
Expected: `demo/` directory no longer exists (or is empty and untracked); `git status --short` shows only renames (`R`) and deletions (`D`).

- [ ] **Step 3: Add a one-line deprecation note to the relocated README**

Edit `legacy/DEMO_STREAMLIT_README.md`. At the very top, above the existing first line, insert:

```markdown
> **Superseded.** This describes the old Streamlit demo (`legacy/demo_streamlit_app.py`).
> The current ICDM 2026 demo is the FastAPI app in `demo_app/` — see `demo_app/README.md`.
> Kept here for history; not part of the live demo path.

```

- [ ] **Step 4: Fix `demo_app/README.md` to drop the stale Fleet Tab section**

Read `demo_app/README.md` in full first. Remove the "Fleet Tab Walkthrough" section (and any other prose describing fleet mode, throughput/138×, or a tab that isn't Reach/Sandbox/Oracle-source), since `demo_app/server.py` has no fleet endpoint. Keep everything describing `/cells`, `/reach`, `/oracle_reach`, `/sandbox*`, and the Reach/Sandbox tabs, which matches the real app.

- [ ] **Step 5: Commit**

```bash
git add legacy/ demo_app/README.md
git commit -m "docs: relocate superseded Streamlit demo under legacy/, fix stale Fleet Tab section in demo_app/README.md"
```

---

### Task 4: Backend failure-proofing — never let a request 500 with a traceback

**Files:**
- Modify: `demo_app/server.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: every `demo_app/server.py` endpoint returns a JSON error body of the shape `{"error": true, "message": str, "code": str}` on failure instead of an unhandled-exception traceback. `_rollout` and `_rollout_blocked` gain a `"hit_step_budget": bool` field. `_build_wire_format`'s `dijkstra_section` gains a `"structurally_unsolvable": bool` field. These new fields are consumed by Task 5 (frontend).

**Context:** FastAPI's default behavior on an unhandled exception inside an `async def` endpoint is a bare 500 with (in dev) a traceback in the response body, or a generic "Internal Server Error" — either way, not a "friendly in-UI message." None of the 5 POST/GET handlers in `server.py` currently catch exceptions from `_rollout`, `_build_wire_format`, or checkpoint loading. Also, `_rollout`'s `for _ in range(max_steps)` loop (line 196) exits identically whether it ran out of budget or got stuck with no valid actions — the returned dict doesn't distinguish them, so the UI can't show "budget expired" vs. generic failure.

- [ ] **Step 1: Add a global exception handler that returns structured JSON, never a bare 500**

In `demo_app/server.py`, after the `app = FastAPI(...)` line (currently line 613), add:

```python
from fastapi.requests import Request


@app.exception_handler(Exception)
async def _friendly_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Never leak a Python traceback to the browser — always a small JSON error."""
    print(f"[error] {request.method} {request.url.path}: {type(exc).__name__}: {exc}", flush=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "code": type(exc).__name__,
            "message": "Something went wrong running this scenario. Click Reset and try again.",
        },
    )
```

`HTTPException`s raised deliberately (404s for unknown `cell_id`, 400s for bad sandbox input) already carry a clear `detail` message and are handled by FastAPI's built-in `HTTPException` machinery — leave those as-is; this new handler only catches genuinely unexpected exceptions (checkpoint corruption, a bad grid rebuild, etc.).

- [ ] **Step 2: Track step-budget exhaustion in `_rollout` and `_rollout_blocked`**

In `_rollout` (`server.py:170-237`), change the `for _ in range(max_steps):` loop to track whether it ran out of iterations while `current != dst` and valid actions still existed. Replace:

```python
    for _ in range(max_steps):
        if current == dst:
            break

        valid_actions: list[str] = []
```

with:

```python
    hit_step_budget = False
    for step_i in range(max_steps):
        if current == dst:
            break

        valid_actions: list[str] = []
```

and after the loop (where `reached = current == dst` is computed), add:

```python
    else:
        # for/else: loop completed all max_steps without a `break`
        hit_step_budget = (current != dst) and bool(valid_actions)

    reached = current == dst
```

Note: Python's `for...else` `else` clause runs when the loop finishes without `break` — attach it to the `for step_i in range(max_steps):` loop by re-indenting so the `else:` lines up with `for`, not with the inner `if not valid_actions: break`. Add `"hit_step_budget": hit_step_budget,` to the returned dict. Apply the identical change to `_rollout_blocked` (`server.py:280-346`).

- [ ] **Step 3: Write a unit test for the budget-exhaustion flag**

Create `tests/test_demo_app_server.py`:

```python
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from demo_app.server import _rollout
from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.utils.device import resolve_device


def test_rollout_flags_step_budget_exhaustion_not_genuine_stuck():
    """A tiny max_steps on a graph the agent can't solve that fast should set hit_step_budget."""
    device = resolve_device("cpu")
    g = DynamicGraph(grid_width=10, grid_height=10, extra_edges=2, seed=7)
    for i in range(1, 4):
        g.update_graph(iteration=i)
    agent = GNNDQN(node_in_dim=4, hidden_dim=32, device=device, seed=0)
    node_ids = list(g.nodes.keys())
    src, dst = node_ids[0], node_ids[-1]
    result = _rollout(agent, g, src, dst, max_steps=1)
    assert result["hit_step_budget"] is True
    assert result["reached"] is False
```

- [ ] **Step 4: Run the new test**

Run: `uv run pytest tests/test_demo_app_server.py -v`
Expected: `test_rollout_flags_step_budget_exhaustion_not_genuine_stuck` PASSES.

- [ ] **Step 5: Add a `structurally_unsolvable` flag derived from the live Dijkstra run**

In `_build_wire_format` (`server.py:353-449`), the `dijkstra_section` currently only carries `path`/`cost`. Change:

```python
    dijkstra_section = {
        "path": dijk_path_idx,
        "cost": dijk_cost if dijk_cost != float("inf") else None,
    }
```

to:

```python
    dijkstra_section = {
        "path": dijk_path_idx,
        "cost": dijk_cost if dijk_cost != float("inf") else None,
        "structurally_unsolvable": dijk_cost == float("inf"),
    }
```

This is computed live from the same Dijkstra call already used for the cost-ratio denominator (not from the `scenario.get("unsolvable")` manifest flag), so it also works correctly for the `/sandbox` endpoint's blocked-node case where a user-drawn obstacle disconnects the graph. Apply the identical one-line addition to the `dijkstra_section` built in `post_sandbox` (`server.py:864-867`, using `_dijkstra_blocked`'s result).

- [ ] **Step 6: Run full server-side test suite**

Run: `uv run pytest tests/test_demo_app_server.py -v`
Expected: all tests still pass (2 tests: budget-exhaustion + any added later in this task).

- [ ] **Step 7: Commit**

```bash
git add demo_app/server.py tests/test_demo_app_server.py
git commit -m "fix(demo): never surface raw tracebacks; flag step-budget exhaustion and structural unsolvability in the wire format"
```

---

### Task 5: Frontend failure-proofing — friendly banners, reset, budget/unsolvable states, kiosk hardening

**Files:**
- Modify: `demo_app/static/index.html`

**Interfaces:**
- Consumes: `hit_step_budget` (Task 4 Step 2) and `dijkstra.structurally_unsolvable` (Task 4 Step 5) fields from the `/reach`, `/oracle_reach`, `/sandbox` JSON responses.
- Produces: a page-level error banner + "Reset to defaults" button; per-agent-card messaging for the unsolvable and budget-expired cases; debounced Run/Play buttons; abortable in-flight requests.

**Context:** `index.html` already has decent per-request error handling (`try/catch` around each `fetch`, `showError`/`hideError` helpers — grep confirmed no other `catch` blocks exist beyond the ones around individual fetches). What's missing: (a) a *global* safety net for JS errors outside those try/catch blocks (`window.onerror`, unhandled promise rejections), (b) any UI distinction between "agent failed to reach" vs. "budget expired" vs. "no path exists structurally," (c) a one-click "restore known-good scenario" control distinct from `resetAnim()` (which only rewinds the step slider), (d) protection against a user mashing "Run"/switching scenario mid-request causing a stale response to clobber a newer one.

- [ ] **Step 1: Add a global error banner and window-level safety net**

In `demo_app/static/index.html`, inside the `<main>` element, right before the closing `</main>` (currently line 526), add a page-level banner (hidden by default, works regardless of which tab is active):

```html
<div id="globalErrorBanner" style="display:none;position:fixed;bottom:0;left:0;right:0;background:#7a1f1f;color:#fff;padding:12px 20px;font-size:14px;z-index:9999;display:flex;align-items:center;justify-content:space-between;">
  <span id="globalErrorMsg">Something went wrong.</span>
  <button onclick="resetToDefaults()" style="margin-left:16px;">Reset to defaults</button>
</div>
```

In the `<script>` block, near the top (after the `_transform` declaration, currently line 563), add:

```javascript
function showGlobalError(msg) {
  document.getElementById('globalErrorMsg').textContent = msg;
  document.getElementById('globalErrorBanner').style.display = 'flex';
}

function hideGlobalError() {
  document.getElementById('globalErrorBanner').style.display = 'none';
}

window.addEventListener('error', (e) => {
  showGlobalError('An unexpected error occurred. Click Reset to recover.');
});
window.addEventListener('unhandledrejection', (e) => {
  showGlobalError('An unexpected error occurred. Click Reset to recover.');
});
```

- [ ] **Step 2: Add `resetToDefaults()` — the known-good one-click recovery**

Add to the `<script>` block:

```javascript
async function resetToDefaults() {
  hideGlobalError();
  stopPlay();
  if (_inFlightController) { _inFlightController.abort(); _inFlightController = null; }
  document.getElementById('perturbSelect').value = '1.0';
  document.getElementById('oracleSelect').value = 'full_pool';
  const sel = document.getElementById('scenSelect');
  const prefer = _cells.findIndex(c => c.cell_id === '25x25_s1');
  if (prefer >= 0) sel.selectedIndex = prefer;
  onPerturbChange();
  await runReach();
}
```

Add a visible "Reset to defaults" button next to the existing controls: find the existing `<button id="btnReset" ...>` element for the animation-step reset (referenced by `document.getElementById('btnReset')` in `onScenarioChange`/`onOracleChange`/`onPerturbChange`, around line 656) and add an adjacent button in the same toolbar:

```html
<button onclick="resetToDefaults()" title="Restore the known-good default scenario (25x25_s1, 1x, full pool)">↺ Reset to defaults</button>
```

- [ ] **Step 3: Debounce Run/Play and make in-flight requests abortable**

Add a module-level variable near the other state (after `let _isPlaying = false;`, currently line 560):

```javascript
let _inFlightController = null;
```

In `runReach()` (`server.py`... i.e. `index.html:714`), replace the body's fetch calls to use an `AbortController` and guard against concurrent invocations. Change the top of the function:

```javascript
async function runReach() {
  const cellId = document.getElementById('scenSelect').value;
  if (!cellId) return;
  if (_inFlightController) { _inFlightController.abort(); }
  _inFlightController = new AbortController();
  const myController = _inFlightController;

  stopPlay();
  clearCanvases();
  clearMetrics();
  hideError('reachError');
  hideGlobalError();
  setLoading(true);
  document.getElementById('btnRun').disabled = true;
```

Pass `signal: myController.signal` as an option to both `fetch('/oracle_reach', {...})` and `fetch('/reach', {...})` calls inside the function. After the `try/catch` block (right after `setLoading(false);` on success, and in the `catch` branch), add `document.getElementById('btnRun').disabled = false;` in both places, and in the `catch` branch add a guard so an aborted (superseded) request doesn't show a spurious error:

```javascript
  } catch(e) {
    document.getElementById('btnRun').disabled = false;
    if (e.name === 'AbortError') { setLoading(false); return; }
    showError('reachError', 'Failed to load scenario: ' + e.message);
    setLoading(false);
    return;
  }
```

Also guard the success path so a superseded response never overwrites newer state — right after parsing `_reach = JSON.parse(fixed);`, add:

```javascript
  if (myController !== _inFlightController) return; // a newer request has since started
```

- [ ] **Step 4: Render the structurally-unsolvable and budget-expired states distinctly**

`renderMetrics()` (`index.html:946-969`) and its helper `metricHtml()` (`index.html:971-983`) currently build the warm/cold badges and metric rows from `w.reached`/`c.reached` only, with no awareness of `hit_step_budget` or `dijkstra.structurally_unsolvable`. Change `metricHtml` to accept the two new flags and branch on them:

```javascript
function metricHtml(reached, steps, cost, ratio, latency_ms, hitBudget, structurallyUnsolvable) {
  const okBad = reached ? 'ok' : 'bad';
  let reachStr;
  if (structurallyUnsolvable) {
    reachStr = '⊘ no path exists (verified by Dijkstra)';
  } else if (!reached && hitBudget) {
    reachStr = '⏱ budget expired';
  } else {
    reachStr = reached ? '✓ reached' : '✗ failed';
  }
  const costStr  = (cost === Infinity || cost === null) ? '∞' : cost.toFixed(1);
  const ratioStr = ratio != null ? ratio.toFixed(2) + '×' : 'N/A';
  return `
    <span class="metric-item"><span class="metric-val ${okBad}">${reachStr}</span></span>
    <span class="metric-item"><span class="metric-label">steps=</span><span class="metric-val">${steps}</span></span>
    <span class="metric-item"><span class="metric-label">cost=</span><span class="metric-val">${costStr}</span></span>
    <span class="metric-item"><span class="metric-label">ratio=</span><span class="metric-val">${ratioStr}</span></span>
    <span class="metric-item"><span class="metric-label">lat=</span><span class="metric-val">${latency_ms != null ? latency_ms.toFixed(2) + 'ms' : '—'}</span></span>
  `;
}
```

Update the two call sites in `renderMetrics()` (`index.html:961-964`):

```javascript
  document.getElementById('warmMetrics').innerHTML =
    metricHtml(w.reached, w.steps, w.cost, w.cost_ratio_vs_dijkstra, w.mean_latency_ms,
               w.hit_step_budget, d.structurally_unsolvable);
  document.getElementById('coldMetrics').innerHTML =
    metricHtml(c.reached, c.steps, c.cost, c.cost_ratio_vs_dijkstra, c.mean_latency_ms,
               c.hit_step_budget, d.structurally_unsolvable);
```

Also update the badges (`index.html:953-959`) so a structurally-unsolvable cell doesn't read as an agent "FAILED" (which would misleadingly imply the agent is at fault):

```javascript
  const warmBadge = document.getElementById('warmBadge');
  warmBadge.textContent = d.structurally_unsolvable ? 'NO PATH' : (w.reached ? 'REACHED' : 'FAILED');
  warmBadge.className = 'badge ' + (d.structurally_unsolvable ? 'unsolvable' : (w.reached ? 'reached' : 'failed'));

  const coldBadge = document.getElementById('coldBadge');
  coldBadge.textContent = d.structurally_unsolvable ? 'NO PATH' : (c.reached ? 'REACHED' : 'FAILED');
  coldBadge.className = 'badge ' + (d.structurally_unsolvable ? 'unsolvable' : (c.reached ? 'reached' : 'failed'));
```

Add a `.badge.unsolvable` CSS rule next to the existing `.badge.reached`/`.badge.failed` rules (find them in the `<style>` block near the top of the file and add a sibling rule, e.g. `background: var(--muted, #555); color: #fff;` — match the existing badges' property names, don't invent new custom properties).

- [ ] **Step 5: Manual verification in a browser**

Start the app (`uv run python -m demo_app.server`), open `http://127.0.0.1:8765`, and manually: (a) select `25x25_s0` (the known-unsolvable cell per `demo_agents/manifest.json` — destination `Node_54` inactive) and confirm both agent cards show "No path exists in this realisation (verified by Dijkstra)" rather than a generic failure; (b) click "Reset to defaults" after switching scenarios and perturbation, and confirm it lands back on `25x25_s1` at 1× with full_pool; (c) rapidly double-click "Run" and confirm no console errors and only the latest response renders; (d) refresh the browser mid-animation and confirm the page reloads cleanly with no leftover error banner.

- [ ] **Step 6: Commit**

```bash
git add demo_app/static/index.html
git commit -m "feat(demo): global error banner, one-click reset-to-defaults, and distinct unsolvable/budget-expired states"
```

---

### Task 6: Animation speed control (1x / 4x / instant)

**Files:**
- Modify: `demo_app/static/index.html`

**Interfaces:**
- Consumes: existing `_animStep`/`_maxStep`/`step()`/`renderAll()` from Task 5's untouched animation code.
- Produces: a `speedSelect` control read by `step()`.

**Context:** `step()` (`index.html:1029-1040`) currently hardcodes `setTimeout(step, 200)` — 200ms per step regardless of scale, which is the "smoothness at 50×50" and "attendee stuck watching a long episode" concern from requirement 6. There is currently no speed control anywhere in the file (grep for `speed` returned nothing beyond this task's future addition).

- [ ] **Step 1: Add the speed selector to the Reach tab toolbar**

Add next to the existing Play button:

```html
<select id="speedSelect" onchange="onSpeedChange()">
  <option value="200">1×</option>
  <option value="50">4×</option>
  <option value="0">Instant</option>
</select>
```

- [ ] **Step 2: Wire it into the animation loop**

Add module state (near `let _playTimer = null;`, currently line 559):

```javascript
let _stepDelayMs = 200;

function onSpeedChange() {
  _stepDelayMs = parseInt(document.getElementById('speedSelect').value, 10);
}
```

Change `step()` (`index.html:1029-1040`) from:

```javascript
function step() {
  if (!_isPlaying) return;
  if (_animStep >= _maxStep) {
    stopPlay();
    return;
  }
  _animStep++;
  document.getElementById('stepSlider').value = _animStep;
  updateStepLabel();
  renderAll();
  _playTimer = setTimeout(step, 200);
}
```

to:

```javascript
function step() {
  if (!_isPlaying) return;
  if (_stepDelayMs === 0) {
    // Instant: jump straight to the final frame.
    _animStep = _maxStep;
    document.getElementById('stepSlider').value = _animStep;
    updateStepLabel();
    renderAll();
    stopPlay();
    return;
  }
  if (_animStep >= _maxStep) {
    stopPlay();
    return;
  }
  _animStep++;
  document.getElementById('stepSlider').value = _animStep;
  updateStepLabel();
  renderAll();
  _playTimer = setTimeout(step, _stepDelayMs);
}
```

- [ ] **Step 3: Manual verification**

Start the app, select `50x50_s2`, click Play at each of the three speed settings, and confirm: 1× animates smoothly step-by-step, 4× is visibly faster, Instant jumps directly to the final path with no intermediate frames.

- [ ] **Step 4: Commit**

```bash
git add demo_app/static/index.html
git commit -m "feat(demo): add 1x/4x/instant animation speed control"
```

---

### Task 7: One-command launcher

**Files:**
- Add: `scripts/run_demo.py`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `pyproject.toml`/`uv.lock` from Task 1 (CPU-first install must already work); `demo_agents/manifest.json` (already tracked) for the checkpoint existence pre-flight check.
- Produces: `make demo` (POSIX/git-bash) and `uv run python scripts/run_demo.py` (any shell, including plain Windows PowerShell) both do: dependency check → checkpoint presence check → launch `demo_app.server` → open the browser.

**Context:** Today the only documented launch path is `uv run python -m demo_app.server`, with no dependency install step, no checkpoint pre-flight, and no browser auto-open — a reviewer has to know to run `uv sync --extra dev` first and manually navigate to `http://127.0.0.1:8765`.

- [ ] **Step 1: Write the launcher script**

Create `scripts/run_demo.py`:

```python
#!/usr/bin/env python3
"""One-command launcher for the ICDM 2026 demo.

Usage: uv run python scripts/run_demo.py [--no-browser] [--port 8765]

Checks that dependencies are importable and that demo checkpoints exist,
then starts the FastAPI app and opens the browser once it's ready.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _check_deps() -> None:
    missing = []
    for mod in ("torch", "fastapi", "uvicorn", "torch_geometric", "networkx"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"[run_demo] Missing dependencies: {missing}", file=sys.stderr)
        print("[run_demo] Run: uv sync --extra dev", file=sys.stderr)
        sys.exit(1)


def _check_checkpoints() -> None:
    manifest_path = ROOT / "demo_agents" / "manifest.json"
    if not manifest_path.exists():
        print(f"[run_demo] FATAL: {manifest_path} not found.", file=sys.stderr)
        sys.exit(1)
    manifest = json.loads(manifest_path.read_text())
    missing = []
    for scale_entry in manifest.values():
        for scenario in scale_entry["scenarios"]:
            for key in ("warm", "cold"):
                ckpt = ROOT / "demo_agents" / scenario[key]
                if not ckpt.exists():
                    missing.append(str(ckpt))
    if missing:
        print(f"[run_demo] FATAL: missing checkpoints: {missing}", file=sys.stderr)
        sys.exit(1)
    print(f"[run_demo] All checkpoints present ({manifest_path}).")


def _open_browser_when_ready(url: str, timeout_s: float = 30.0) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=1)
            webbrowser.open(url)
            return
        except Exception:
            time.sleep(0.5)
    print(f"[run_demo] Server did not become ready within {timeout_s}s; open {url} manually.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    _check_deps()
    _check_checkpoints()

    import uvicorn

    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    print(f"[run_demo] Starting server at {url} ...")
    uvicorn.run("demo_app.server:app", host="127.0.0.1", port=args.port, reload=False)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add the `demo` Makefile target**

Edit `Makefile`. Add after the existing `smoke:` target (currently lines 13-14):

```makefile
demo:
	uv sync --extra dev
	uv run python scripts/run_demo.py
```

Also update the `.PHONY` line (currently line 1) to include `demo`:

```makefile
.PHONY: install lint test smoke demo benchmark figures gpu-bench verify-claims all clean
```//
(the `verify-claims` phony target is added in Task 9 — include it here now so this edit doesn't need to be revisited.)

- [ ] **Step 3: Verify it runs**

Run: `uv run python scripts/run_demo.py --no-browser --port 8766` (use a non-default port to avoid clashing with any already-running instance), let it print `[run_demo] Starting server at http://127.0.0.1:8766 ...` and `[startup] All startup tasks complete. Server ready.`, then in another terminal `curl http://127.0.0.1:8766/cells` and confirm it returns a non-empty JSON array. Stop the server (Ctrl-C).

- [ ] **Step 4: Commit**

```bash
git add scripts/run_demo.py Makefile
git commit -m "feat: add one-command demo launcher (make demo / scripts/run_demo.py)"
```

---

### Task 8: Offline-operation test

**Files:**
- Add: `tests/test_offline.py`

**Interfaces:**
- Consumes: `demo_app.server` app object; the curated `demo_agents/` checkpoints (already tracked) and Task 2's curated `runs/traces_25x25` oracle checkpoints.
- Produces: a pytest that blocks all outbound network access (allowing only loopback, since the FastAPI `TestClient` talks to the app in-process over an ASGI transport rather than real sockets, but we block real sockets defensively anyway) and drives one full `/reach` episode per scale for both warm and cold agents.

**Context:** `demo_app/static/index.html` was already confirmed to have zero external network references. This test proves the *backend* — model loading, graph rebuild, inference — needs no network either, satisfying requirement 2's "add a test that runs the demo with network access blocked."

- [ ] **Step 1: Write the offline test**

Create `tests/test_offline.py`:

```python
"""Confirms the demo runs a full episode per scale with all outbound network blocked."""
from __future__ import annotations

import socket

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def block_network(monkeypatch):
    """Raise on any attempt to open a real outbound socket; loopback stays usable
    only insofar as TestClient itself doesn't need real sockets (ASGI in-process)."""
    real_socket = socket.socket

    def _guarded_socket(*args, **kwargs):
        raise OSError("Network access is blocked in this test (offline-operation check)")

    monkeypatch.setattr(socket, "socket", _guarded_socket)
    yield
    monkeypatch.setattr(socket, "socket", real_socket)


def test_full_episode_warm_and_cold_both_scales_offline(block_network):
    from demo_app.server import app

    with TestClient(app) as client:
        cells = client.get("/cells").json()
        assert len(cells) > 0

        seen_scales = set()
        for cell in cells:
            if cell["scale"] in seen_scales:
                continue
            seen_scales.add(cell["scale"])
            resp = client.post("/reach", json={"cell_id": cell["cell_id"], "perturb_multiplier": 1.0})
            assert resp.status_code == 200
            wire = resp.json()
            assert "warm" in wire and "cold" in wire
            assert wire["warm"]["steps"] >= 0
            assert wire["cold"]["steps"] >= 0

        assert seen_scales == {"25x25", "50x50"}
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_offline.py -v`
Expected: `test_full_episode_warm_and_cold_both_scales_offline` PASSES. (`TestClient` uses an in-process ASGI transport, not real sockets, so blocking `socket.socket` proves nothing in the app's request path opens a real socket — if this test failed with the network-blocked error, that would mean something in startup or rollout genuinely tries to dial out.)

- [ ] **Step 3: Commit**

```bash
git add tests/test_offline.py
git commit -m "test: verify the demo completes a full warm+cold episode at both scales with network access blocked"
```

---

### Task 9: Extend the claims-verification gate (additive only)

**Files:**
- Modify: `verify_demo_claims.py`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `runs/eval_reachability_audit.json`, `runs/demo_source_ablation_partial.json`, `runs/sweep_phase3_traced.json` (all committed in Task 2).
- Produces: `make verify-claims` target; gate now also checks (a) reach-over-solvable-cells (24/24 at 25×25, 22/22 at 50×50 1×) and (b) source-ablation reach for classical_only/quantum_only over exactly the cells that have recorded data (5/5 and 4/4), plus full/cold over all 24 solvable 25×25 cells. All of the file's existing checks (25×25/50×50 warm/cold/win/ratio, fleet) are left byte-for-byte unmodified.

**Context:** Per the user's explicit decision, this gate must not claim 24/24 coverage for classical_only/quantum_only — only for the cells that were actually trained. `runs/eval_reachability_audit.json` contains the audited list of which cells are structurally solvable (used to compute the "over solvable cells" denominator); `runs/demo_source_ablation_partial.json` has exactly 5 `classical_only` + 4 `quantum_only` records, all `strict: true` (verified in the audit above). Read both files' exact structure before writing checks — don't assume field names beyond what's confirmed here: `eval_reachability_audit.json` entries and `demo_source_ablation_partial.json` entries both need a quick inspection of their top-level shape (`python -c "import json; d=json.load(open('runs/eval_reachability_audit.json')); print(type(d), list(d)[:3] if isinstance(d, dict) else d[:1])"`) as the first action of Step 1, since the exact key names for "is this cell solvable" weren't captured verbatim during planning.

- [ ] **Step 1: Inspect the exact shape of `eval_reachability_audit.json`**

Run: `uv run python -c "import json; d = json.load(open('runs/eval_reachability_audit.json')); print(json.dumps(d, indent=2)[:1500])"` and note the exact keys used to mark a cell solvable/unsolvable and to identify scale + cell/scenario id, so Step 2's `_solvable_cell_count` helper reads the correct fields.

- [ ] **Step 2: Add new check functions to `verify_demo_claims.py`**

Add near the top of `verify_demo_claims.py`, after the existing `SWEEP_25`/`SWEEP_50_1X`/`SWEEP_50_4X`/`FLEET` path constants (currently lines 14-17):

```python
REACHABILITY_AUDIT = ROOT / "runs" / "eval_reachability_audit.json"
ABLATION_PARTIAL = ROOT / "runs" / "demo_source_ablation_partial.json"
```

Add a new function (placed after `check_time`, before `main`):

```python
def check_ablation_subset_reach(rows, arm, expected_n, results):
    """Check that every recorded row for `arm` in the ablation partial results is strict=True.

    NOTE: this checks the cells that were actually trained for this arm (expected_n of them),
    not full 24/24 coverage — classical_only/quantum_only were never trained on all 24
    solvable 25x25 cells (see CLAIMS_AUDIT.md fix-list item 3). Do not widen this without
    new training data.
    """
    arm_rows = [r for r in rows if r.get("arm") == arm]
    n = len(arm_rows)
    reached = sum(1 for r in arm_rows if r.get("strict"))
    label = f"ablation {arm} reach (subset of {expected_n} trained cells, NOT full 24)"
    mark = "PASS" if (n == expected_n and reached == n) else "FAIL"
    print(f"  [{mark}] {label}: got={reached}/{n}  expected={expected_n}/{expected_n}")
    if not (n == expected_n and reached == n):
        results.append(f"{label}: got={reached}/{n}, expected={expected_n}/{expected_n}")
```

(Adjust the exact `check_ablation_subset_reach` signature/body if Step 1's inspection reveals `strict`/`arm` aren't the right keys in this particular file — `demo_source_ablation_partial.json`'s shape was already confirmed above with `arm` and `strict` keys present, so this should not need changes, but re-verify against the live file since this is the artefact the gate will actually read.)

Add a solvable-cells-reach check function:

```python
def check_solvable_reach(label, records, audit_solvable_ids, id_key, expected_num, expected_den, results):
    """Reach over structurally-solvable cells only (excludes known-unsolvable instances)."""
    solvable_records = [r for r in records if r.get(id_key) in audit_solvable_ids]
    den = len(solvable_records)
    num = sum(1 for r in solvable_records if r.get("warm_strict"))
    mark = "PASS" if (num == expected_num and den == expected_den) else "FAIL"
    print(f"  [{mark}] {label}: got={num}/{den}  expected={expected_num}/{expected_den}")
    if not (num == expected_num and den == expected_den):
        results.append(f"{label}: got={num}/{den}, expected={expected_num}/{expected_den}")
```

- [ ] **Step 3: Wire the new checks into `main()`**

In `main()`, after the existing `50x50 4x` block and before the `Fleet` block (currently around line 154), add:

```python
    # ── Reach over solvable cells only (excludes known-unsolvable instances) ──
    audit = load_json(REACHABILITY_AUDIT)
    # NOTE: adjust `id_key` / how solvable ids are extracted from `audit` to match
    # the exact shape found in Step 1's inspection before this runs for real.
    solvable_ids_25 = {r["scenario_id"] for r in audit if r.get("scale") == "25x25" and r.get("solvable")}
    solvable_ids_50 = {r["scenario_id"] for r in audit if r.get("scale") == "50x50" and r.get("solvable")}

    print("\nReach over solvable cells only:")
    check_solvable_reach("25x25 warm reach / solvable", recs25, solvable_ids_25, "scenario_id", 24, 24, failures)
    check_solvable_reach("50x50 1x warm reach / solvable", recs1x, solvable_ids_50, "scenario_id", 22, 22, failures)

    # ── Source ablation: reach over the cells actually trained per arm ────────
    print("\nSource ablation (subset actually trained per arm):")
    ablation_rows = load_json(ABLATION_PARTIAL)
    check_ablation_subset_reach(ablation_rows, "classical_only", 5, failures)
    check_ablation_subset_reach(ablation_rows, "quantum_only", 4, failures)
```

Re-check the exact key names (`scenario_id`, `scale`, `solvable`) against Step 1's actual inspection output and correct them before running — do not guess if the printed JSON shows different key names.

- [ ] **Step 4: Run the extended gate and confirm it passes on the real committed data**

Run: `uv run python verify_demo_claims.py`
Expected: every original check still prints `PASS` (unchanged from before this task), plus the 4 new checks (`25x25 warm reach / solvable`, `50x50 1x warm reach / solvable`, `ablation classical_only reach`, `ablation quantum_only reach`) also print `PASS`, and the script exits 0 (`echo $?` → `0`). If any new check prints `FAIL`, stop and report the exact discrepancy — per the global constraint, do not edit the expected numbers to force a pass.

- [ ] **Step 5: Add the `verify-claims` Makefile target**

Edit `Makefile`, add after the `benchmark:` target (currently lines 16-17):

```makefile
verify-claims:
	uv run python verify_demo_claims.py
```

- [ ] **Step 6: Commit**

```bash
git add verify_demo_claims.py Makefile
git commit -m "test(claims): add solvable-cell-reach and source-ablation-subset checks to the claims gate; wire make verify-claims"
```

---

### Task 10: Headless smoke test (both scales, warm + cold)

**Files:**
- Add: `tests/test_demo_smoke.py`

**Interfaces:**
- Consumes: `demo_app.server:app`.
- Produces: a pytest usable directly by CI's "smoke test that launches the app headless and runs one warm+cold episode at each scale" requirement (distinct from Task 8's offline test — this one doesn't block the network, it's the CI equivalent of a human clicking through the app once).

**Context:** Task 8 already proves an offline episode works; this task exists because requirement 4 explicitly asks for a *separate* CI smoke test step. Reuse the same `TestClient` pattern without the network-blocking fixture, and additionally hit `/oracle_reach` for the 25×25 oracle-source arms and `/sandbox` once.

- [ ] **Step 1: Write the smoke test**

Create `tests/test_demo_smoke.py`:

```python
"""Headless smoke test: boots the demo app in-process and exercises every endpoint once."""
from __future__ import annotations

from fastapi.testclient import TestClient


def test_smoke_reach_both_scales():
    from demo_app.server import app

    with TestClient(app) as client:
        cells = client.get("/cells").json()
        by_scale = {}
        for c in cells:
            by_scale.setdefault(c["scale"], c)

        assert set(by_scale) == {"25x25", "50x50"}
        for scale, cell in by_scale.items():
            resp = client.post("/reach", json={"cell_id": cell["cell_id"], "perturb_multiplier": 1.0})
            assert resp.status_code == 200, resp.text
            wire = resp.json()
            for agent_key in ("warm", "cold"):
                assert "reached" in wire[agent_key]
                assert "mean_latency_ms" in wire[agent_key]
                assert wire[agent_key]["mean_latency_ms"] >= 0.0


def test_smoke_oracle_source_arms_25x25():
    from demo_app.server import app

    with TestClient(app) as client:
        cells = client.get("/cells").json()
        oracle_cell = next(c for c in cells if c["scale"] == "25x25" and c["oracle_available"])
        for arm in ("full_pool", "classical_only", "quantum_only"):
            resp = client.post(
                "/oracle_reach", json={"cell_id": oracle_cell["cell_id"], "oracle_arm": arm}
            )
            assert resp.status_code == 200, resp.text


def test_smoke_sandbox_endpoint():
    from demo_app.server import app

    with TestClient(app) as client:
        scenarios = client.get("/sandbox/scenarios").json()
        assert len(scenarios) > 0
        cell_id = scenarios[0]["cell_id"]
        grid = client.get(f"/sandbox/grid?cell_id={cell_id}").json()
        src_idx = grid["train_src_idx"]
        dst_idx = grid["train_dst_idx"]
        resp = client.post(
            "/sandbox", json={"blocked": [], "src_idx": src_idx, "dst_idx": dst_idx, "cell_id": cell_id}
        )
        assert resp.status_code == 200, resp.text
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_demo_smoke.py -v`
Expected: all 3 tests PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_demo_smoke.py
git commit -m "test: add headless smoke test covering reach/oracle_reach/sandbox endpoints at both scales"
```

---

### Task 11: CI workflow

**Files:**
- Add: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: Task 1 (CPU-first lockfile — required for `ubuntu-latest` runners, which have no GPU), Task 8's `tests/test_offline.py`, Task 9's `make verify-claims`, Task 10's `tests/test_demo_smoke.py`.
- Produces: a GitHub Actions workflow gating PRs/pushes to `main`.

**Context:** No CI exists at all today (`.github/` doesn't exist; confirmed no `.gitlab-ci.yml`/`azure-pipelines.yml` either). This is the first CI this repo will have.

- [ ] **Step 1: Write the workflow**

Create `.github/workflows/ci.yml`:

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          version: "latest"

      - name: Set up Python
        run: uv python install 3.11

      - name: Install dependencies (CPU-only)
        run: uv sync --extra dev

      - name: Lint
        run: |
          uv run ruff check src tests
          uv run mypy src

      - name: Unit tests
        run: uv run pytest -m "not slow" --cov=qwarm --cov-fail-under=85

      - name: Offline-operation test
        run: uv run pytest tests/test_offline.py -v

      - name: Headless demo smoke test
        run: uv run pytest tests/test_demo_smoke.py -v

      - name: Claims verification gate
        run: uv run python verify_demo_claims.py
```

- [ ] **Step 2: Verify the workflow file is valid YAML and matches Makefile targets**

Run: `python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"` — expected: no exception. Cross-check each `run:` line against a Makefile target or a command already verified to work in Tasks 1–10 (it intentionally calls `pytest`/`verify_demo_claims.py` directly rather than `make test`/`make verify-claims`, so it doesn't depend on `make` being present on the `ubuntu-latest` runner — GNU Make is preinstalled on `ubuntu-latest` images, but calling the underlying commands directly is more transparent in CI logs).

- [ ] **Step 3: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "ci: add GitHub Actions workflow (lint, tests, offline check, smoke test, claims gate)"
```

Note: this workflow cannot be executed or observed passing from within this local environment — it only runs once pushed to GitHub. Flag this explicitly as unverified-in-this-session when reporting completion; recommend the user watch the first Actions run after pushing.

---

### Task 12: Startup performance — parallelize precompute + client-side loading indicator

**Files:**
- Modify: `demo_app/server.py`
- Modify: `demo_app/static/index.html`

**Interfaces:**
- Consumes: nothing new from other tasks (independent of Tasks 1–11, but must land before Task 13's README claims a launch-time number).
- Produces: a faster (parallelized, same results) startup lifespan in `server.py`; a `#startupOverlay` loading state in `index.html` that's visible from page load until `/cells` first succeeds.

**Context:** Measured directly in this session: `uv run python -m demo_app.server` takes **16.1s** from process start to `Uvicorn running` on this GPU machine (10 scenarios × graph rebuild + warm/cold rollout + 2 oracle-arm rollouts for 5 of them, all run sequentially in the `lifespan` function, `server.py:474-601`). This already exceeds the "~10s" target on a GPU machine; a CPU-only machine (the new default per Task 1) will be slower still, since none of this per-scenario work is currently parallelized despite each scenario being fully independent (separate `DynamicGraph`, separate `GNNDQN` instances, no shared mutable state during the loop body other than the three module-level dicts each scenario writes its own key into). Requirement 6 asks both to precompute/cache with a visible indicator *and* to get close to that ~10s figure — do both rather than picking one.

- [ ] **Step 1: Parallelize the per-scenario startup loop**

In `demo_app/server.py`, the `lifespan` function's body (`server.py:474-601`) currently has one `for scale_key, scale_entry in manifest.items(): for sc_idx, scenario in enumerate(...)：` nested loop that does graph rebuild + checkpoint loading + rollouts + oracle loading sequentially per scenario, writing into `_CELL_CACHE`, `_SANDBOX_CELLS`, `_ORACLE_AGENTS`, `_ORACLE_CACHE`, `_CELL_SUMMARIES`. Refactor so the per-scenario body becomes a standalone function `_load_one_scenario(scale_key, scale_entry, sc_idx, scenario, device) -> dict` returning everything currently assigned into the four module dicts plus the summary dict, without itself mutating any module-level state. Then run all scenarios concurrently:

```python
    from concurrent.futures import ThreadPoolExecutor

    jobs = [
        (scale_key, scale_entry, sc_idx, scenario)
        for scale_key, scale_entry in manifest.items()
        for sc_idx, scenario in enumerate(scale_entry["scenarios"])
    ]
    print(f"[startup] Loading {len(jobs)} scenarios across {len(manifest)} scales (parallel)...")
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        results = list(pool.map(
            lambda job: _load_one_scenario(*job, device=device), jobs,
        ))
    for r in results:
        cell_id = r["cell_id"]
        _CELL_CACHE[cell_id] = r["wire"]
        _SANDBOX_CELLS[cell_id] = r["sandbox_entry"]
        if r["oracle_agents"] is not None:
            _ORACLE_AGENTS[cell_id] = r["oracle_agents"]
        for k, v in r["oracle_cache_entries"].items():
            _ORACLE_CACHE[k] = v
        _CELL_SUMMARIES.append(r["summary"])
```

This is a pure refactor of *when/how* the existing per-scenario computation runs (concurrently instead of sequentially) — every value computed (graph rebuild, checkpoint load, rollout, Dijkstra) is byte-identical to before since each scenario's computation reads no state written by any other scenario. Move the existing per-scenario body (lines currently inside the loop, roughly 476-600) into `_load_one_scenario`, replacing direct assignments into `_CELL_CACHE[cell_id] = wire` etc. with building and returning the equivalent dict instead, and replacing the `scenario_count` running-counter print statements with a per-scenario `print(f"[startup] {cell_id}: done...")` that doesn't depend on shared mutable counter state (safe to print concurrently from multiple threads — each call is a single `print`, which is atomic enough for log readability purposes here; don't add a lock, it's not needed for correctness of the underlying computation, only for tidy log interleaving, which isn't a correctness requirement).

- [ ] **Step 2: Measure the parallelized startup time**

Run the same measurement approach as above: start `uv run python -m demo_app.server`, time from process start to `Uvicorn running on http://127.0.0.1:8765`. Record the actual number — do not assume it hits 10s; if it's still above 10s (plausible: `ThreadPoolExecutor` doesn't parallelize CPU-bound pure-Python or single-GPU-stream work perfectly, and CPU-only torch inference for 10 scenarios might still take a while), that's the honest number Task 13's README must report, not a rounded-down guess.

- [ ] **Step 3: Add a client-side loading overlay**

In `demo_app/static/index.html`, add near the top of `<body>` (before the existing `<main>`, or as a sibling covering the viewport):

```html
<div id="startupOverlay" style="position:fixed;inset:0;background:rgba(0,0,0,0.85);color:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center;z-index:10000;font-size:16px;">
  <div>Loading demo checkpoints and precomputing scenarios…</div>
  <div id="startupElapsed" style="margin-top:8px;color:#aaa;">0s</div>
</div>
```

Change the `DOMContentLoaded` handler (`index.html:580-583`) to poll `/cells` with retry/backoff instead of a single attempt, hiding the overlay once it succeeds:

```javascript
window.addEventListener('DOMContentLoaded', async () => {
  initAllCanvases();
  await waitForServerReady();
  document.getElementById('startupOverlay').style.display = 'none';
});

async function waitForServerReady() {
  const startedAt = Date.now();
  const elapsedEl = document.getElementById('startupElapsed');
  const tick = () => { elapsedEl.textContent = Math.floor((Date.now() - startedAt) / 1000) + 's'; };
  const ticker = setInterval(tick, 500);
  while (true) {
    try {
      const res = await fetch('/cells');
      if (res.ok) {
        const data = await res.json();
        if (data.length > 0) {
          clearInterval(ticker);
          _cells = data;
          populateSelector();
          populateCellsTable();
          const sel = document.getElementById('scenSelect');
          const prefer = _cells.findIndex(c => c.cell_id === '25x25_s1');
          if (prefer >= 0) sel.selectedIndex = prefer;
          document.getElementById('btnRun').disabled = false;
          _updateOracleVisibility();
          return;
        }
      }
    } catch (e) { /* server not up yet, or still in lifespan startup — keep polling */ }
    await new Promise(r => setTimeout(r, 500));
  }
}
```

This replaces the body of the old `loadCells()` (`index.html:585-601`) — `loadCells` itself can be deleted since `waitForServerReady` now does the same job plus the wait/retry loop and the overlay hide. Confirm no other call site still references `loadCells()` (grep the file) before deleting it; if any remain, keep `loadCells` as a thin wrapper calling `waitForServerReady`'s fetch-and-populate logic instead of duplicating it.

- [ ] **Step 4: Manual verification**

Start the app fresh (`uv run python -m demo_app.server`), immediately open `http://127.0.0.1:8765` in a browser before the server finishes its lifespan startup, and confirm: the loading overlay is visible with a ticking elapsed-seconds counter, and it disappears automatically (no manual refresh needed) once `/cells` starts returning data — replacing the previous behavior where an early page load would silently fail with "Failed to load cells" if the timing raced against server startup.

- [ ] **Step 5: Run the full test suite to confirm the refactor didn't change any computed results**

Run: `uv run pytest tests/test_demo_app_server.py tests/test_demo_smoke.py tests/test_offline.py -v`
Expected: all PASS, same as before this task (this is the regression check that parallelizing startup produced byte-identical `_CELL_CACHE`/`_CELL_SUMMARIES` content, not just "didn't crash").

- [ ] **Step 6: Commit**

```bash
git add demo_app/server.py demo_app/static/index.html
git commit -m "perf(demo): parallelize per-scenario startup precompute; add client-side loading overlay with elapsed-time indicator"
```

---

### Task 13: Reviewer-facing README rewrite

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: exact commands from Tasks 1, 7, 9 (`make demo`, `make verify-claims`, `uv sync --extra dev`); the actual measured startup time and loading-overlay behavior from Task 12.
- Produces: final `README.md` top section per requirement 5.

**Context:** Current `README.md` (23 lines) is a minimal thesis-implementation blurb with no demo-launch instructions, no screenshot, no reproduction section, no troubleshooting. This task writes the reviewer-facing rewrite last, once every command it references actually exists and works.

- [ ] **Step 1: Capture a screenshot of Reach mode**

Start the demo (`uv run python scripts/run_demo.py --no-browser`), open `http://127.0.0.1:8765` in a browser, select `25x25_s1`, click Run, let the animation play to completion, and take a screenshot. Save it as `docs/img/demo_reach_mode.png` (create `docs/img/` if it doesn't exist). If no screenshot tool is available in this environment, note this explicitly as unverified/not-produced rather than fabricating an image reference — in that case, reference the path in the README anyway with a one-line HTML comment `<!-- TODO: attach docs/img/demo_reach_mode.png -->` so the gap is visible rather than a silently broken link with no signal.

- [ ] **Step 2: Rewrite `README.md`'s top section**

Replace `README.md` lines 1-18 (keep the "Trained artifacts" section below it, lines 20-31, unchanged) with:

```markdown
# QWarm-RL — ICDM 2026 Demo

Interactive browser demo: race a **warm-started** vs. **cold-started** GraphSAGE-DQN
routing agent on the same perturbed dynamic grid (25×25 and 50×50), with an
oracle-source mode (QAOA / classical / full-pool) at 25×25. Warm-start reaches
96% of 25×25 cells (52% cold) and 88% of 50×50 cells (12% cold) — see
[Reproducing the paper's numbers](#reproducing-the-papers-numbers) below.

![Reach mode screenshot](docs/img/demo_reach_mode.png)

## Quick start (one command)

```bash
git clone <this repo>
cd qwarm-rl
make demo
```

This installs pinned CPU-only dependencies, verifies all demo checkpoints are
present, starts the server, and opens `http://127.0.0.1:8765` in your browser —
a loading screen with an elapsed-time counter is shown until the server finishes
precomputing all 10 scenarios. **Measured startup time: fill in the actual
number from Task 12 Step 2 here (16.1s pre-parallelization on a GPU dev
machine, before this task's `ThreadPoolExecutor` change and before switching to
the CPU-only default) — do not publish an unmeasured "~10s" claim.** This is on
top of `uv sync`'s one-time dependency-install time, which depends entirely on
network speed and whether uv's cache is warm.

Works fully offline once dependencies are installed — no network calls at
runtime (see `tests/test_offline.py`).

**Hardware:** CPU-only, no GPU required. ~4GB RAM. ~1GB disk for the repo
including committed checkpoints. An NVIDIA GPU is used automatically if
present (see `src/qwarm/utils/device.py`) but is never required — to force
GPU-accelerated wheels instead of the CPU-only default, run
`uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --upgrade`
after `uv sync`.

Without `make`, run directly: `uv sync --extra dev && uv run python scripts/run_demo.py`.

## Reproducing the paper's numbers

```bash
make verify-claims
```

Re-derives the paper's headline numbers from the committed per-cell artefacts
in `runs/` (no retraining) and fails loudly if anything diverges:

| Claim | Command / artefact |
|---|---|
| 25×25 warm 96% / cold 52%, 88%/12% at 50×50, 84% paired win-rate, mean gaps 4.42×/17.3× | `runs/sweep_phase3_final.json`, `runs/sweep_50x50/sweep_v1_50x50_{1x,4x}.json` |
| 24/24 and 22/22 reach over structurally-solvable cells | `runs/eval_reachability_audit.json` |
| Source-ablation reach (classical_only/quantum_only/full-pool) | `runs/demo_source_ablation_partial.json`, `runs/sweep_phase3_traced.json` — see `CLAIMS_AUDIT.md` claim 10 for the exact coverage caveat (5 and 4 of 24 solvable cells were trained for classical_only/quantum_only respectively; this is not full 24/24 coverage) |
| Fleet throughput (138×) | `runs/fleet_1779277545_seed42/fleet_results.json` |

Full training/eval provenance and seeds: `scripts/run_multi_seed_warm_vs_cold.py`
(25×25) and `scripts/run_sweep_50x50.py` (50×50), outer seeds
`[42, 1337, 2024, 7, 314159]`.

## Troubleshooting

- **Port 8765 already in use:** `uv run python scripts/run_demo.py --port 8766`.
- **Wrong Python version:** this project requires Python 3.11 (`requires-python = ">=3.11,<3.12"` in `pyproject.toml`). `uv python install 3.11` if you don't have it, then re-run `uv sync`.
- **"missing checkpoint" error at startup:** `demo_agents/*.pt` and `runs/traces_25x25/seed42_*/{classical_only,quantum_only}/agent.pt` must be present — these are committed to git, not downloaded; if they're missing you likely have a shallow/partial clone. Re-clone fully.
- **`uv sync` tries to reach the network and fails (fully offline machine):** dependencies must be resolved with network access at least once (to populate uv's cache); after that, `uv sync --offline` works from cache. There is no way to install Python packages with zero network access ever, but subsequent launches need none.
- **CUDA/GPU errors:** the default install is CPU-only and never touches CUDA; if you manually installed a CUDA build of torch and it's misconfigured, `uv pip install torch --index-url https://download.pypi.org/whl/cu128 --force-reinstall` or just re-run `uv sync` to fall back to the CPU wheel.

```

- [ ] **Step 3: Verify every command in the new README actually works**

Run each of: `make demo` (Ctrl-C after it opens), `make verify-claims`, `uv sync --extra dev` — confirm none error out. Confirm `docs/img/demo_reach_mode.png` exists or the TODO comment is in place per Step 1.

- [ ] **Step 4: Commit**

```bash
git add README.md docs/img/ 2>/dev/null; git add README.md
git commit -m "docs: rewrite README for reviewers (one-command launch, claims reproduction, troubleshooting)"
```

---

## Post-plan verification (not a task — a final check after Task 13)

Run, in order, and capture output for the final report to the user:

```bash
git clone <this repo> /tmp/fresh-clone-check   # or an equivalent isolated checkout
cd /tmp/fresh-clone-check
make demo        # Ctrl-C once it's up and the browser opens
make verify-claims
uv run pytest tests/test_offline.py tests/test_demo_smoke.py -v
```

If this environment cannot actually perform a true "fresh clone in a clean venv/container" (no network, no ability to spin up an isolated environment), say so explicitly rather than claiming it was verified — per the user's own instruction to flag anything not verifiable in this environment.
