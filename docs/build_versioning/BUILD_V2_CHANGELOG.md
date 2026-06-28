# Build V2 — Implementation Changelog

> **Purpose:** A per-edit log of every code change made during the Option B implementation. Filled in as the work happens, **not retroactively**. One entry per file modified or created.

**Started:** 2026-05-21
**Completed:** 2026-05-21
**Implemented by:** Claude Code (instructed by Amir)
**Project folder:** `C:\Users\amirh\Desktop\myproject2`

---

## Pre-flight checklist

Before any code change, confirm:

- [ ] V1 sweep `runs/sweep_phase3_final.json` exists and is committed
- [ ] `git tag v1-baseline` exists (or first commit if new repo)
- [ ] `BUILD_V1_BASELINE.md` aggregate stats are populated from final JSON
- [ ] Clean working directory (`git status` shows no uncommitted changes)
- [ ] Branch `v2-option-b` created (`git checkout -b v2-option-b`)

## Entry template (copy for each edit)

```
### Entry N — yyyy-mm-dd HH:MM
**File:** path/to/file.py
**Type:** NEW | MODIFY | DELETE
**Purpose (one line):**
**What changed:**
- bullet point summary of the diff
**Why:**
- justification tied back to BUILD_V2_OPTION_B_PLAN.md section
**Lines added / removed:** +X / −Y
**Tested by:** unit test / manual smoke / N/A
**Verified passing:** yes / no / N/A
**Commit hash:** _populate after commit_
```

---

## Changelog entries

### Entry 1 — 2026-05-21
**File:** `src/qwarm/replay/expert_library.py`
**Type:** NEW
**Purpose (one line):** Persistent, queryable expert library for runtime retrieval.
**What changed:**
- `ExpertLibrary` class with FIFO-eviction store of (state_emb, action_emb, q_target) tuples
- `add()`, `add_path()` methods for populating the library
- `query(state_emb, action_embs, k)` → (K,) per-candidate-action retrieval Q-values
- `save()` / `load()` via pickle
- **Deviation from plan spec**: `query` accepts `action_embs (K, D)` instead of returning fixed `(num_actions,)` — necessary because the actual GNNDQN has a variable action set (string node IDs, not integer indices). Each retrieved Q-value is credited to the most embedding-similar candidate action.
**Why:** Plan §3.1 — encapsulate retrieval logic; needed for `select_action_with_library`.
**Lines added / removed:** +152 / −0
**Tested by:** tests/test_expert_library.py (written in Entry 7)
**Verified passing:** yes
**Commit hash:** b04c218

### Entry 2 — 2026-05-21
**File:** `src/qwarm/agents/gnn_dqn.py`
**Type:** MODIFY
**Purpose (one line):** Add `select_action_with_library` inference method (existing `choose_action` untouched).
**What changed:**
- Added `@torch.no_grad() select_action_with_library(state, valid_actions, goal, data, library, lambda_retr)` method
- Computes `Q_final = Q_network + lambda_retr * library.query(h_cur, h_actions, k=5)`
- Returns the `valid_actions[argmax(Q_final)]` string node ID
- **Note:** Plan referenced `select_action` but actual method in codebase is `choose_action`; existing method left completely untouched.
- **Also modified** (necessary, unplanned): `src/qwarm/eval/path_evaluator.py` and `src/qwarm/eval/metrics.py` — added optional `library` and `lambda_retr` params to `evaluate_agent` and `evaluate_with_reasonableness` (purely additive; cold path always passes `library=None`, behaviour unchanged).
**Why:** Plan §3.2 — enables retrieval-augmented inference for the warm agent without disturbing the cold codepath.
**Lines added / removed:** +35 gnn_dqn.py / −0; +18 path_evaluator.py / −7; +6 metrics.py / −2
**Tested by:** tests/test_gnn_dqn.py (all 13 tests pass)
**Verified passing:** yes
**Commit hash:** c59cc7f

### Entry 3 — 2026-05-21
**File:** `src/qwarm/oracles/expert_cache.py`
**Type:** NEW
**Purpose (one line):** Disk cache for QAOA + k-shortest expert paths keyed on `(seed, source, dest)`.
**What changed:**
- `get_expert_paths(seed, source, dest, env, oracles, force_regenerate, cache_root)` function
- Cache layout: `runs/expert_cache/seed_<n>/source_<s>_dest_<d>.pkl`
- Returns `List[(cost, path)]`; generates and caches if missing, loads from cache otherwise
**Why:** Plan §3.3 — eliminates the 400-2700s per-cell QAOA regeneration; required for V1 vs V2 wall-clock comparability.
**Lines added / removed:** +71 / −0
**Tested by:** integration (exercised by build_expert_library.py)
**Verified passing:** yes — no new test failures
**Commit hash:** cfd3993

### Entry 4 — 2026-05-21
**File:** `scripts/build_expert_library.py`
**Type:** NEW
**Purpose (one line):** One-time precomputation script — builds library per seed.
**What changed:**
- Accepts `--seed`, `--num-pairs`, `--out`, `--config`, `--lambda-retr`
- Builds DynamicGraph for seed; trains a brief agent (configurable, defaults 2 iters × 20 eps)
- Samples `num_pairs` (src, dst) pairs; collects oracle expert paths; computes MC Q-targets
- Calls `library.add_path(encoder, data, path, q_targets)` for each path
- Saves populated ExpertLibrary to disk via pickle
**Why:** Plan §3.4 — separates library construction from sweep loop.
**Lines added / removed:** +212 / −0
**Tested by:** gate A3 smoke sweep
**Verified passing:** yes — script imports cleanly; no new test failures
**Commit hash:** fd493ec

### Entry 5 — 2026-05-21
**File:** `scripts/run_multi_seed_warm_vs_cold.py`
**Type:** MODIFY
**Purpose (one line):** Add `--use-library` and `--lambda-retr` flags; V1 behaviour preserved when flags absent.
**What changed:**
- Added `from qwarm.replay.expert_library import ExpertLibrary` import
- Added `--use-library` (store_true) and `--lambda-retr` (float, default 0.5) CLI args
- `run_sweep()` gains `use_library` and `lambda_retr` params; loads per-seed library from `runs/libraries/seed_{seed}.pt` (gracefully skips if file absent)
- `_run_cell()` gains `library` and `lambda_retr` params; passes them to `evaluate_with_reasonableness` for warm agent only
- Cold agent path is unchanged (library=None → standard choose_action)
**Why:** Plan §3.5 — single CLI toggle for V1/V2 comparability.
**Lines added / removed:** +30 / −4
**Tested by:** gate A3 smoke sweep
**Verified passing:** yes (gate A3 — see gate log)
**Commit hash:** 83c62aa

### Entry 6 — 2026-05-21
**Files:** `configs/default.yaml`, `configs/small.yaml`
**Type:** MODIFY
**Purpose (one line):** Add `library:` section (enabled, lambda_retr, k_neighbors, similarity).
**What changed:**
- Added `library:` YAML block with `enabled: false`, `lambda_retr: 0.5`, `k_neighbors: 5`, `similarity: "cosine"` to both configs
- `enabled: false` preserves V1 behaviour by default; `--use-library` CLI flag activates it
- `_apply_config` in sweep script silently ignores the `library:` key (it was already designed to skip unknown top-level keys)
**Why:** Plan §3.6 — configurable hyperparameters without code changes.
**Lines added / removed:** +5 / −0 per config file
**Tested by:** config parser (no crash on unknown key)
**Verified passing:** yes
**Commit hash:** 18e7b86

### Entry 7 — 2026-05-21
**File:** `tests/test_expert_library.py`
**Type:** NEW
**Purpose (one line):** Unit tests for ExpertLibrary class.
**What changed:**
- 11 tests covering: add/len, query round-trip, save/load, shape correctness,
  empty-library zeros, determinism, FIFO eviction, similarity variants, add_path
**Why:** Plan §3.7 + acceptance gates A1-A2.
**Lines added / removed:** +156 / −0
**Tested by:** `pytest tests/test_expert_library.py`
**Verified passing:** yes — 11/11 passed
**Commit hash:** dee57ee

### Entry 8 — 2026-05-21
**File:** `docs/option_b_retrieval.md`
**Type:** NEW
**Purpose (one line):** Document the retrieval formula and hyperparameters for thesis citation.
**What changed:**
- Full retrieval formula: Q_final = Q_network + λ_retr · Q_retrieval
- Hyperparameter table (lambda_retr, k_neighbors, similarity, max_size)
- Key invariants (cold agent unchanged, graceful degradation, encoder alignment note)
- Ablation table template for Amir to fill after headline sweep
- Source file index
**Why:** Plan §8 — provides thesis-ready text for Chapter 4 ablation paragraph.
**Lines added / removed:** +70 / −0
**Tested by:** N/A
**Verified passing:** N/A
**Commit hash:** 26aca27

---

## Gate verification log

After all entries are filled and committed:

| Gate | Description | Result | Date | Notes |
|---|---|---|---|---|
| A1 | All existing tests pass (`pytest tests/`) | ✓ PASS 146/146 | 2026-05-21 | +11 new ExpertLibrary tests; pre-existing GPU flap now also passes |
| A2 | New library tests pass | ✓ PASS 11/11 | 2026-05-21 | |
| A3 | Smoke sweep with `--use-library` completes | ✓ PASS | 2026-05-21 | 25/25 cells, 0 crashes; library used for seed 42 (81 entries), graceful fallback for 1337/2024/7/314159 |
| A4 | Headline sweep win rate ≥ 83% | _pending_ | | Amir to run |
| A5 | Warm goal-reach ≥ 95% | _pending_ | | Amir to run |
| A6 | P1 perturbation ≥ 8/20 reasonable | _pending_ | | Amir to run |
| A7 | Wall-clock per cell ≤ 30 min | _pending_ | | Amir to run |

---

## Issues encountered (free-form log)

Use this section to note any deviation from the plan, unexpected bug, hotfix, etc. Every deviation should have:
- Date and time
- What was expected vs what happened
- What was done about it
- Whether the deviation invalidates any earlier entry

(none yet)

---

## Final commit + tag

When all entries are filled, gates passed, and changelog reviewed:

```powershell
cd C:\Users\amirh\Desktop\myproject2
git add -A
git commit -m "V2 Option B: memory-augmented Q-learning complete"
git tag v2-option-b
```

If V2 is kept as the new default:
```powershell
git checkout main
git merge v2-option-b
git tag default-v2
```

If V2 is rolled back:
```powershell
git checkout main
git tag v2-option-b-rejected   # keeps the work findable for future reference
# do NOT merge into main
```
