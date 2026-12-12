# SHAPING_HUNT.md — reward-shaping control (λ-sweep, A5-iv) machine-wide search

Search date: 2026-07-20. Scope: entire machine, read-only outside this repo.

## Verdict: **ABSENT-ON-THIS-MACHINE**

No producing script and no result artefact for the demonstration-free,
potential-based Dijkstra-shaping control (λ ∈ {0.5, 1, 2, 4, 8}, reported
60% best-arm reach vs warm 96%/p=0.004 vs cold 52%/p=0.75) exists anywhere
searched: this working tree, its full git history (2 commits total — see
note below), every sibling copy of the project, every backup snapshot, both
non-base conda environments, WSL, D:\, or PowerShell command history.

This independently confirms — and is independently confirmed by — a second
audit already sitting on this machine (`Demo - Copy\ALIGNMENT_AUDIT.md`,
dated 2026-07-19, row A5-iv): *"Searched entire working tree for a producing
script or result artefact: no script trains/evaluates a lambda_shape-swept
25×25 reach experiment... This experiment's artefact does not exist in this
repository at all."* That audit only checked its own working tree and
explicitly flagged the outside-this-repo question as open — this search
answers it.

**One correction to the mission brief:** it stated a prior search covered
"all 38 commits of git history." This repo's actual history is 2 commits
(`git log --all --oneline`). Worth knowing in case "38 commits" refers to a
different repository than this one.

## What was searched, and what was found

### Step 1 — candidate locations

| Path | Last modified | Notes |
|---|---|---|
| `C:\Users\amirh\Desktop\Demo` | 2026-07-19 | this repo (working copy) |
| `C:\Users\amirh\Desktop\Demo - Copy` | 2026-07-19 20:29 | full sibling copy, most recently active; has `ALIGNMENT_AUDIT.md`, `DIAGNOSIS.md` not present here |
| `C:\Users\amirh\Desktop\backups\myproject2` | 2026-05-23 | older project snapshot |
| `C:\Users\amirh\Desktop\backups\V1` | 2026-05-25 (runs: 2026-05-31) | older project snapshot |
| `C:\Users\amirh\Desktop\backups\v2` | 2026-05-23 | older project snapshot |
| `D:\` | — | Fortnite / Riot Games / SteamLibrary only — not a project location |
| WSL `Ubuntu` (stopped, v2) | — | home dir contains only dotfiles (`.bashrc`, `.claude`, etc.); no project directories |
| conda envs: `base`, `myproject` (active), `qwarm-demo` | — | no `.egg-link` / `__editable__*.pth` in any env's site-packages pointing to an unlisted project copy |
| `Documents`, `Downloads`, `OneDrive` | — | no project directories, no `.zip`/`.7z`/`.tar.gz` archives |

No directories matching `*thesis*`, `*mres*`, `*routing*`, `*gnn*` (as
separate project roots) were found anywhere; all hits are inside the `Demo`
family of copies above.

### Step 2/3 — filename + content fingerprint search

`lambda_shape` (the parameter) appears in the **same 4 files, in every copy**
(main repo, Demo - Copy, backups/{myproject2,V1,v2}):
- `src/qwarm/env/pathfinding_env.py` — the definition (constructor param,
  `_static_dist_to_goal` reverse-Dijkstra, applied in `step()`)
- `src/qwarm/replay/expert_replay_buffer.py`, `src/qwarm/training/expert_seeding.py` —
  incidental substring hits, not the shaping term
- `tests/test_reward_shaping.py` — unit tests validating the shaping math
  (additivity, telescoping sum, goal-bonus invariance) on a **5×5 tiny
  synthetic graph**, not the 25×25 experiment

No file anywhere contains: the literal set `{0.5, 1, 2, 4, 8}` as a
lambda_shape sweep; a JSON with a `60%`/`96%`/`52%` reach triple; or `0.004`
co-occurring with `0.75` in a shaping context. `runs/` (this repo and every
sibling/backup copy) has no `shaping_control/`, `reward_shaping_sweep/`, or
similarly named directory. `runs/reward_ablation/` exists but is a **different
experiment** (`invalid_penalty_mode`: legacy/scaled/nonterminal at 100×100 —
see project memory `project-reward-ablation-state`), not this one.

One near-miss, ruled out: `Demo - Copy\scripts\run_v3_lambda_ablation.py`
sweeps a parameter also named "lambda" — but it's `lambda_max` for the V3
adaptive-library-trust mechanism (`select_action_with_library`,
values `{0.5, 1.5, 2.0}`, at 100×100), unrelated to potential-based reward
shaping.

### Step 4 — forensics

- **PowerShell history** (`%APPDATA%\...\ConsoleHost_history.txt`, plus
  `Documents\PowerShell` / `Documents\WindowsPowerShell`): the Roaming
  history file exists and has zero lines matching `shap|lambda_shape|
  lambda-max|shaping_control|run_shaping`. The other two don't exist.
- **`__pycache__` scan** across all 5 project copies for `*shap*.pyc`: every
  hit is either a third-party package (`numpy`, `torch`, `qiskit`, `sympy`,
  `plotly`, `torch_geometric` — all containing "shape" as a normal word) or
  the compiled `tests/test_reward_shaping.py` unit test. No cached
  `run_shaping_control`-type script anywhere.
- **VSCode / PyCharm recent-project lists**: no VSCode `storage.json` /
  PyCharm `recentProjects.xml` found pointing to any project location not
  already enumerated in Step 1.
- **Structural evidence the experiment was never runnable end-to-end**:
  `train_gnn_dqn()` (`src/qwarm/training/train_gnn_dqn.py`, pre-existing
  code) hardcoded `env_class(dyn_graph.graph, dyn_graph.nodes, src, dst,
  max_steps=400)` with no kwargs passthrough — there was no way to get
  `lambda_shape` from a training script into the environment it actually
  trains against. Only the isolated unit test constructs `PathfindingEnv`
  directly. This is consistent with the experiment existing only as a
  paper/thesis claim, not as executed code.

## Copy plan

None — nothing found to copy.

## Path B: scaffold (done)

Per the mission's step 6, since the verdict is ABSENT:

1. **`src/qwarm/training/train_gnn_dqn.py`** — added an `env_kwargs: dict |
   None = None` parameter, merged into the existing `env_class(...)` call.
   Backward-compatible (default `None` → identical behavior to before);
   this is the minimal change needed to make `lambda_shape` reachable from
   any training script at all.
2. **`scripts/run_shaping_control.py`** (new) — implements the protocol:
   25×25 smoke config identical to `run_multi_seed_warm_vs_cold.py`, same 5
   seeds × 5 scenarios (scenario IDs line up with `sweep_phase3_final.json`
   for a paired test), demonstration-free (`oracles=[]`, `expert_ratio=0.0`,
   matching the cold arm's training config exactly except for
   `env_kwargs={"lambda_shape": lm}`), λ swept over `{0.5, 1, 2, 4, 8}`,
   evaluation via the same `evaluate_with_reasonableness` call used
   elsewhere in this repo. Writes one JSON per arm to
   `runs/shaping_control/lambda_<lm>.json` plus `aggregate.json` with
   per-arm reach, best-arm selection (by reach count), and exact binomial
   McNemar tests paired against the stored warm/cold arms in
   `sweep_phase3_final.json` (same test variant `CLAIMS_AUDIT.md` used for
   the paper's other McNemar claim).
   - **Does not launch training.** Default invocation only prints the
     wall-clock estimate; training requires an explicit `--train` flag.
   - **Estimate:** 5 arms × 25 cells = 125 runs. Demonstration-free training
     matches the cold arm's config, so cold's recorded per-cell training
     time is the right basis: mean **162 s/cell** (from
     `sweep_phase3_final.json`'s 25 `cold_train_s` values) → **~5.6 h**
     serial wall-clock. (Not warm's 1368 s/cell mean — warm pays for oracle
     pre-seeding that this demonstration-free arm never does.)
3. **`verify_demo_claims.py`** — added a commented-out check block (after
   the Fleet section) reading `runs/shaping_control/aggregate.json`,
   checking best-arm reach ≈ 15/25, McNemar-vs-warm ≈ 0.004, McNemar-vs-cold
   ≈ 0.75. Left fully commented out with an explicit note that these are the
   paper's *claimed* values to check against, not confirmed by any run —
   flip the comment once `aggregate.json` exists. `verify_demo_claims.py`
   re-run after the edit: **ALL CHECKS PASSED** (existing 21 checks
   unaffected).

## Recommendation

Given two independent audits (`CLAIMS_AUDIT.md` 2026-07-03, `ALIGNMENT_AUDIT.md`
2026-07-19) and this machine-wide search all reach the same conclusion, the
open question is no longer "did I search hard enough" — it's whether this
experiment ran on a machine/codebase this search cannot reach (e.g. the
thesis's own separate repository), as `ALIGNMENT_AUDIT.md` itself
speculated. Only you can resolve that. Until then, the paper's A5-iv claim
rests on the thesis's authority alone, with nothing in any copy of this
codebase to back it.
