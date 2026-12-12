# MANIFEST.md — public-release allowlist for `qwarm-gnn-rl`

Classifies every path in this repo's current tracked tree (280 files) as
INCLUDE or EXCLUDE for the new, minimal public repo. Default is EXCLUDE;
every INCLUDE is justified below. **This file itself is EXCLUDE** — it's a
staging artefact for this session, not part of the shipped release.

**INCLUDE total: 128 files.** Full list generated and cross-checked against
`git ls-files`; see the per-category breakdown below.

---

## INCLUDE

### `demo_app/` — 3 files (the live system)
```
demo_app/__init__.py
demo_app/server.py
demo_app/static/index.html
```
The FastAPI server + static UI — the actual "live system" the paper's
release sentence refers to.

**Excluded from this directory:** `demo_app/README.md` (the "Booth Operator
Guide"). Reason: keeping two READMEs in sync was a real, recurring problem
in this project's history (`ALIGNMENT_AUDIT.md` documented it drifting —
stale startup-time claim, stale gate-check count) and the new root README
(Phase 3) covers one-command launch on its own. One authoritative README is
safer for a minimal package.

### `src/qwarm/` — 40 files (the full package)
Every file under `src/qwarm/` (9 subpackages: `agents`, `env`, `eval`,
`experts`, `oracles`, `replay`, `training`, `utils`, plus the package root).
Included wholesale, not curated file-by-file — this is the package `demo_app`
and every included script imports from; splitting it would risk a missing
transitive import. Confirmed `tests/` doesn't reach outside it (see below).

### `scripts/` — 7 files (only the cited producers + one transitive dependency)
| File | Why included |
|---|---|
| `run_multi_seed_warm_vs_cold.py` | Produces the 25×25 headline sweep (`sweep_phase3_final.json`) — cited by README and the gate. |
| `run_sweep_50x50.py` | Produces the 50×50 sweep (both tiers) — cited by README and the gate. |
| `run_demo_source_ablation.py` | Produces the source-ablation artefacts (`demo_source_ablation.log`/`_partial.json`) the gate checks. |
| `run_shaping_control.py` | Produces the reward-shaping control artefacts — gate-checked (31 checks total). |
| `audit_eval_reachability.py` | Produces `eval_reachability_audit.json` — gate-checked. |
| `run_demo.py` | The one-command demo launcher (`uv run python scripts/run_demo.py`). |
| `cell_watchdog.py` | **Not on the original cited list** — added because `run_multi_seed_warm_vs_cold.py` and `run_demo_source_ablation.py` both do a lazy `from cell_watchdog import run_isolated`, triggered by default (`--cell-timeout` defaults to `5400`, not `0`). Without this file, running either sweep script with its own default arguments raises `ImportError`. Verified: `cell_watchdog.py` itself has zero further script-to-script dependencies (stdlib only). |

**Excluded:** all other 32 scripts — legacy V1/V2/V3 sweep variants, 100×100
tooling (`run_unified_benchmark_100x100.py`, `run_v1_long_train.py`,
`run_acceptance_gates.py`, etc. — the 100×100 tier isn't part of this
package's reproduced claims), analysis/plotting one-offs
(`analyze_*.py`, `plot_learning_curves.py`, `reanalyze_stats.py`), library-
building tools, `run_sanity_check.py` + `_sanity_v1_eval.py` (compares
against a legacy backup tree that doesn't exist in this package), and
`troubleshoot_m2.py`/`verify_oracle_checkpoints.py`/`_inspect_ckpt.py`
(one-off dev tools). None of these are imported by anything in the
INCLUDE set (verified by grep) and none are read by `verify_demo_claims.py`.

### `demo_agents/` — 21 files (manifest + exactly the checkpoints it references)
`demo_agents/manifest.json` plus the 20 `.pt` files it actually names (cross-
checked programmatically: every `"warm"`/`"cold"` filename anywhere in the
manifest's per-scale and per-scenario entries — 5×`{warm,cold}` at 25×25,
5×`{warm,cold}` at 50×50, deduplicated against the two scale-level defaults).

**Excluded (11 files, currently tracked but unreferenced by manifest.json):**
`cold_25x25.pt`, `warm_25x25.pt` (superseded bare-name variants),
`cold_25x25_s1_sandbox_8i.pt`, `warm_25x25_s1_sandbox_20q8i.pt` (sandbox
experiment leftovers), and all 7 files under `demo_agents/backup_noqaoa/`
(pre-QAOA backup checkpoints). None of these are loaded by `server.py`,
which resolves every checkpoint path through `manifest.json`, not a
hardcoded filename. Also excluded: the 5 `.log` files under `demo_agents/`
(`retrain_*.log`, `server_*.log` — internal retraining/test logs, not
needed to run the demo).

**Note on "oracle subtree":** the brief's phrasing (`demo_agents/oracle/`)
matches the *old* public repo's layout. In this codebase, oracle-mode
checkpoints live under `runs/traces_25x25/` instead (see below) — same
content, different path convention after this project evolved. Flagging
explicitly rather than silently include-neither or include-both.

### `runs/` — 24 files (exactly what's already curated, plus the oracle checkpoints)
Every path `verify_demo_claims.py` opens (8 constants): `sweep_phase3_final.json`,
`sweep_50x50/{sweep_v1_50x50_1x,sweep_v1_50x50_4x}.json`,
`fleet_1779277545_seed42/fleet_results.json`, `eval_reachability_audit.json`,
`demo_source_ablation.log`, `demo_source_ablation_partial.json`,
`shaping_control/aggregate.json` — plus `shaping_control/lambda_{0.5,1.0,2.0,4.0,8.0}.json`
(the per-arm records the aggregate is derived from) and `sweep_phase3_traced.json`
(cited in the README's ablation-caveat row, not gate-opened directly but
part of the ablation claim's evidence chain).

Plus **10 oracle-mode checkpoints**: `traces_25x25/seed42_seed191664964_s{0-4}/{classical_only,quantum_only}/agent.pt`
— not read by the gate, but required for `demo_app/server.py`'s oracle-source
mode to actually function (without them it degrades gracefully with a startup
warning, but the paper's oracle-source-mode claim wouldn't be demonstrable).
Included because the goal is "run the demo," not just "pass the gate."

This is the repo's *entire* current `runs/` tracked set — the existing
`.gitignore` there was already a curated allowlist; nothing to trim.

### `tests/` — 26 files (all)
Full test suite. Checked for dependencies outside the INCLUDE set: only
`test_batch_infer.py`, `test_fleet_benchmark.py`, `test_transfer_benchmark.py`
reference "benchmark" by name, and all three import from
`qwarm.eval.{fleet_benchmark,transfer_benchmark}` — inside `src/qwarm/`,
already included — not from the excluded top-level `benchmarks/` directory
or the excluded `scripts/run_fleet_benchmark.py`. No dangling imports.

### Root — 6 files
`README.md` (rewritten, Phase 3), `LICENSE` (MIT), `pyproject.toml`,
`uv.lock`, `verify_demo_claims.py`, `.gitignore` (written fresh for the new
repo's minimal layout, not copied from the old one's legacy-cruft rules).

### `.github/workflows/` — 1 file
`ci.yml`, unmodified — every path/command it runs (`uv sync --extra dev`,
`pytest -m "not slow"`, `test_offline.py`, `test_demo_smoke.py`,
`verify_demo_claims.py`) is inside the INCLUDE set.

---

## EXCLUDE (152 files / paths)

| Path | Reason |
|---|---|
| `ALIGNMENT_AUDIT.md`, `CLAIMS_AUDIT.md`, `DIAGNOSIS.md`, `RELEASE_VERIFICATION.md`, `SHAPING_HUNT.md` | Internal audit/investigation trail — narrates work sessions, not needed to run or reproduce anything. |
| `docs/build_versioning/*` (5 files, incl. any `*_PROMPT.md`) | Internal build-process docs written for/about driving implementation sessions. |
| `docs/superpowers/*` (4 files) | Internal planning docs under a directory literally named after an AI-agent skill framework. |
| `docs/option_b_retrieval.md`, `docs/reward_variants.md` | Supporting design docs, not cited by the gate/README reproduction table; not necessary to run or reproduce. |
| `app.py` | A separate, older Streamlit "Thesis Defence Dashboard" — not the live system (`demo_app/`) the paper describes. Shipping it alongside the real demo would be confusing, not helpful. |
| `Makefile` | Several targets (`figures`, `gpu-bench`, `lint`) reference excluded paths (`benchmarks/`, `run_acceptance_gates.py`, dev-lint tooling) — shipping it as-is would have dangling targets. README uses direct `uv run` commands instead (already the documented "without make" fallback). |
| `V1/`, `runs_rerun/`, `benchmarks/`, `report/`, `legacy/` | Old snapshots, reruns, benchmark figures/results, and legacy code — none read by the gate or needed to run the demo. |
| `graphify-out/` | Not tracked (already gitignored in the source repo) — an internal tool's cache/output. |
| `*.bundle` (pre-filter-repo backup) | Not tracked — a session-local git safety backup, irrelevant to the release. |
| `.coverage`, `server_stdout.log`, `server_stderr.log` | Stray local artifacts (a regenerated coverage DB; one has a Fortran-runtime crash trace from a past local run) — not tracked-and-shippable content. |
| `configs/*.yaml` (3 files) | Only referenced by the 100×100 tooling and docstrings, which is itself excluded; the 25×25/50×50 scripts this package ships use in-script defaults (`GRID_TEMPLATE`/`TRAIN_CFG`), no external config needed. |
| `demo_app/README.md` | See above (kept out to avoid a two-README drift problem). |
| 32 non-cited `scripts/` files | See scripts/ table above. |
| 11 non-manifest `demo_agents/` files + 5 logs | See demo_agents/ section above. |
| `__pycache__/`, `.venv/`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `.claude/`, editor configs, `.DS_Store` | Not tracked in the source repo already; explicitly re-confirmed excluded here. |

---

## Open decisions for you

1. **Paper link** — Phase 3's README needs "a link to the paper." I don't have a URL for it (never seen one in this conversation or the repo). Needs your input.
2. **Screenshot/GIF** — confirmed absent everywhere (no `demo_ui.png` or similar exists in this repo, per prior audit). The new README will need one; I can't capture a real screenshot without a browser/screenshot tool, so this needs to be supplied or the README will note it's missing.
3. **`pyproject.toml` carries an unused `streamlit` dependency** (only used by the now-excluded `app.py`/`legacy/`). I'm leaving `pyproject.toml`/`uv.lock` byte-for-byte as-is rather than hand-trim dependencies — that risks a lockfile re-resolution and is out of scope for "which files ship" vs. "which packages install." Flagging so it's a known, not hidden, inefficiency.
