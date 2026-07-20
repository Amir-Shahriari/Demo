# SHAPING_HUNT.md — reward-shaping control (λ-sweep, A5-iv) machine-wide search

Search date: 2026-07-20.

**Repo-identity note (important):** this search initially ran against
`C:\Users\amirh\Desktop\Demo`, which turned out to be a stale fork frozen at
the 2 root commits (`a899a14`, `5905ea0`) shared with this repo — 35 commits
behind. **This file documents the search re-verified against this repo**
(`C:\Users\amirh\Desktop\Demo - Copy`, 37 commits, the canonical tree as of
2026-07-20), including a full git-history pickaxe search this repo's extra
history made possible. The original "38 commits" figure quoted to start this
search was close to this repo's actual 37 — it's likely that number always
referred to this tree, and the stale-fork mixup (not a fabricated premise)
is why the first pass here couldn't reproduce it.

## Verdict: **ABSENT-ON-THIS-MACHINE**

No producing script and no result artefact for the demonstration-free,
potential-based Dijkstra-shaping control (λ ∈ {0.5, 1, 2, 4, 8}, reported
60% best-arm reach vs warm 96%/p=0.004 vs cold 52%/p=0.75) exists anywhere
searched: this repo's working tree, its **full 37-commit git history**
(pickaxe-searched, not just the current snapshot), the stale `Demo` fork,
older backup snapshots, both non-base conda environments, WSL, D:\, or
PowerShell command history.

This repo's own `ALIGNMENT_AUDIT.md` (commit `3809d82`, 2026-07-19, row
A5-iv) already reached the same conclusion from a working-tree-only search:
*"Searched entire working tree for a producing script or result artefact: no
script trains/evaluates a lambda_shape-swept 25×25 reach experiment... This
experiment's artefact does not exist in this repository at all."* This
search extends that with a full-history git pickaxe and a machine-wide sweep
outside this repo, and reaches the same verdict.

## What was searched, and what was found

### Git history (this repo, 37 commits total)

`git log --all --oneline -S"lambda_shape"` (pickaxe — every commit that ever
changed a line containing the string) returns exactly 3 commits:
- `5905ea0` "Initial commit" — the parameter's original definition in
  `pathfinding_env.py` (present from the start)
- `63bba76` "Live demo: warm-vs-cold GNN-RL routing + oracle-source mode" —
  unrelated touch (demo app work, not a shaping-control experiment)
- `3809d82` "docs: add ALIGNMENT_AUDIT.md" — the audit documenting the
  absence, not the experiment itself

`git log --all --oneline -S"[0.5, 1, 2, 4, 8]"` (the literal lambda sweep
list): **zero hits**, in any commit, ever.

`git log --all --oneline --diff-filter=A -- '*shap*'` (any file ever added
whose path contains "shap"): only `5905ea0`'s initial add of
`pathfinding_env.py` itself (path doesn't contain "shap" — this is a
false-positive match on the *content* pattern, not a real hit; no
`shaping_control`-named path was ever added in any commit).

**Structural evidence the experiment was never runnable end-to-end (until
today):** `train_gnn_dqn()` (`src/qwarm/training/train_gnn_dqn.py`)
hardcoded `env_class(dyn_graph.graph, dyn_graph.nodes, src, dst,
max_steps=400)` with no kwargs passthrough, in every commit up to and
including `43ef2b4` (HEAD before today's port) — there was no way to get
`lambda_shape` from a training script into the environment it actually
trains against. Only the isolated unit test (`tests/test_reward_shaping.py`,
5×5 tiny graph) ever constructed `PathfindingEnv` directly with
`lambda_shape` set. This is consistent with the experiment existing only as
a paper/thesis claim, never as executed code in this codebase.

### Step 1 — candidate locations outside this repo

| Path | Last modified | Notes |
|---|---|---|
| `C:\Users\amirh\Desktop\Demo` | 2026-07-19 | **stale fork** — 2 commits, 17-check gate, superseded by this tree (see below) |
| `C:\Users\amirh\Desktop\backups\myproject2` | 2026-05-23 | older project snapshot |
| `C:\Users\amirh\Desktop\backups\V1` | 2026-05-25 (runs: 2026-05-31) | older project snapshot |
| `C:\Users\amirh\Desktop\backups\v2` | 2026-05-23 | older project snapshot |
| `D:\` | — | Fortnite / Riot Games / SteamLibrary only — not a project location |
| WSL `Ubuntu` (stopped, v2) | — | home dir contains only dotfiles (`.bashrc`, `.claude`, etc.); no project directories |
| conda envs: `base`, `myproject` (active), `qwarm-demo` | — | no `.egg-link` / `__editable__*.pth` in any env's site-packages pointing to an unlisted project copy |
| `Documents`, `Downloads`, `OneDrive` | — | no project directories, no `.zip`/`.7z`/`.tar.gz` archives |

### Step 2/3 — filename + content fingerprint search

`lambda_shape` (the parameter) appears in the **same 4 files, in every
copy** found on this machine (this repo, the stale `Demo` fork,
`backups/{myproject2,V1,v2}`):
- `src/qwarm/env/pathfinding_env.py` — the definition
- `src/qwarm/replay/expert_replay_buffer.py`, `src/qwarm/training/expert_seeding.py` —
  incidental substring hits, not the shaping term
- `tests/test_reward_shaping.py` — unit tests only (5×5 tiny graph)

No file anywhere contains: the literal set `{0.5, 1, 2, 4, 8}` as a
lambda_shape sweep; a JSON with a `60%`/`96%`/`52%` reach triple; or `0.004`
co-occurring with `0.75` in a shaping context. No `runs/shaping_control/` or
similarly named directory existed anywhere before today. `runs/reward_ablation/`
exists but is a **different experiment** (`invalid_penalty_mode`:
legacy/scaled/nonterminal at 100×100 — see project memory
`project-reward-ablation-state`), not this one.

One near-miss, ruled out: `scripts/run_v3_lambda_ablation.py` (this repo)
sweeps a parameter also named "lambda" — but it's `lambda_max` for the V3
adaptive-library-trust mechanism (`select_action_with_library`, values
`{0.5, 1.5, 2.0}`, at 100×100), unrelated to potential-based reward shaping.

### Step 4 — forensics

- **PowerShell history**: zero lines matching
  `shap|lambda_shape|lambda-max|shaping_control|run_shaping`.
- **`__pycache__` scan** for `*shap*.pyc` across all project copies: every
  hit is a third-party package (`numpy`, `torch`, `qiskit`, `sympy`,
  `plotly`, `torch_geometric`) or the compiled `test_reward_shaping.py` unit
  test. No cached shaping-control driver script anywhere.
- **VSCode / PyCharm recent-project lists**: no pointer to any project
  location not already enumerated above.

## Copy plan

None — nothing found to copy.

## Path B: scaffold (done, in this repo)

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
     `sweep_phase3_final.json`'s 25 `cold_train_s` values, identical file in
     both trees) → **~5.6 h** serial wall-clock. (Not warm's 1368 s/cell
     mean — warm pays for oracle pre-seeding that this demonstration-free
     arm never does.)
3. **`verify_demo_claims.py`** — added a commented-out check block (after
   the Fleet section, before Summary) reading
   `runs/shaping_control/aggregate.json`, checking best-arm reach ≈ 15/25,
   McNemar-vs-warm ≈ 0.004, McNemar-vs-cold ≈ 0.75. Left fully commented out
   with an explicit note that these are the paper's *claimed* values to
   check against, not confirmed by any run — flip the comment once
   `aggregate.json` exists. Gate re-run after the edit: **ALL 26 CHECKS
   PASSED** (existing checks unaffected).

## Recommendation

Given this repo's own `ALIGNMENT_AUDIT.md`, its full 37-commit git history,
and a machine-wide search outside it all reaching the same conclusion, the
open question is no longer "did I search hard enough" — it's whether this
experiment ran on a machine/codebase this search cannot reach (e.g. the
thesis's own separate repository), as `ALIGNMENT_AUDIT.md` itself
speculated. Only you can resolve that. Until then, the paper's A5-iv claim
rests on the thesis's authority alone, with nothing in any copy of this
codebase to back it.
