# RELEASE_VERIFICATION.md — public repo consolidation, 2026-07-20

## The paper sentence this makes true

> "The live system and its trained demonstration checkpoints are available at
> https://github.com/Amir-Shahriari/demo; the sweep scripts, random seeds,
> and per-cell result artefacts are released as an accompanying
> reproducibility package."

**Status: TRUE as of commit `d6d1fb1` on `origin/main`.** Verified below, not asserted.

---

## What happened

`C:\Users\amirh\Desktop\Demo - Copy` (42 commits) was made the single
canonical source and force-pushed to replace
`https://github.com/Amir-Shahriari/demo`'s previous history, which contained
only the live demo app (no sweep scripts, seeds, or result artefacts — see
`ALIGNMENT_AUDIT.md` row A9-ii and `CLAIMS_AUDIT.md` fix-list item 1, both of
which flagged this gap before this session).

The previous public history (4 commits, original tip `0829336a`, "demo-app-only")
was **not deleted** — it's preserved at tag
[`legacy-demo-only-2026-07-20`](https://github.com/Amir-Shahriari/demo/releases/tag/legacy-demo-only-2026-07-20)
for recoverability.

## Attribution cleanup (post-push)

After the initial push, all Claude/Anthropic tool attribution was stripped
from the history via `git-filter-repo` (author/committer identities were
already `Amir Hossein Shahriari <amirhossein.shahriari@yahoo.com>` on every
commit; only 9 `Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>`
message trailers and one internal working-prompt file needed removal —
`docs/build_versioning/BUILD_V2_CLAUDE_CODE_PROMPT.md`, purged from all
history, not just the tip). Verified zero `claude`/`anthropic` hits across
every commit message and file content (except the intentionally-kept
`.gitignore`'s `.claude/` rule and `SHAPING_HUNT.md`'s WSL directory-listing
mention, neither of which is attribution). Commit count unchanged (42 before
and after); tree contents diffed against the pre-rewrite tip and confirmed
identical except the three files touched by the tip-level attribution
cleanup itself. The `legacy-demo-only-2026-07-20` tag's target hash changed
(`0829336a` → `c6bd89a`) purely as a side effect of GPG-signature stripping
on those GitHub-web-signed commits — tree content there is byte-identical,
verified — and was re-pushed to match. Full audit trail in the conversation
history; this is a summary.

## Pre-push fixes applied this session

1. **LICENSE restored** (`4212f71`) — was absent from this working tree
   entirely (not gitignored, just missing); the old public repo had it.
   Restored verbatim (MIT) from `origin/main` before it was overwritten, so
   the rewritten history doesn't silently drop licensing terms that were
   already public.
2. **`graphify-out/` excluded** (`9c4ed95`) — 139 files, 6.1MB of an internal
   tool's cache/output, not code or a reproducibility artefact. `git rm -r
   --cached` + `.gitignore` entry; files remain on disk locally, just
   untracked.
3. **`scripts/run_sanity_check.py` hardcoded path removed** (`9c4ed95`) —
   replaced `C:/Users/amirh/Desktop/backups/V1/src` with a required
   `--baseline-src` CLI argument and an explicit error if the path doesn't
   exist. Not referenced by README/Makefile/CI, so this changed no
   documented workflow.

## Checklist — remote-verified

Every path below was checked against `git ls-tree -r origin/main` **after**
the push and a fresh `git fetch`, not just the local working tree:

| Component | Remote path(s) | Verified |
|---|---|---|
| Live system | `demo_app/server.py`, `demo_app/static/index.html` | ✅ |
| Trained checkpoints | `demo_agents/manifest.json` + 31 `.pt` files; oracle-arm checkpoints at `runs/traces_25x25/*/{classical_only,quantum_only}/agent.pt` (10 files) | ✅ |
| Sweep scripts | `run_multi_seed_warm_vs_cold.py`, `run_sweep_50x50.py`, `run_demo_source_ablation.py`, `run_shaping_control.py`, `audit_eval_reachability.py`, `run_acceptance_gates.py` + full `scripts/` (39 files) | ✅ |
| Random seeds | `[42, 1337, 2024, 7, 314159]` in-script; `configs/default.yaml`, `fleet.yaml`, `small.yaml` | ✅ |
| Per-cell result artefacts | all 8 paths `verify_demo_claims.py` opens (`sweep_phase3_final.json`, `sweep_50x50/{1x,4x}.json`, `eval_reachability_audit.json`, `demo_source_ablation.log`, `demo_source_ablation_partial.json`, `fleet_results.json`) | ✅ |
| The gate | `verify_demo_claims.py` | ✅ |
| Full source, tests, deps | `src/qwarm/` (40 files, 9 subpackages — not the old 6-file slice), `tests/` (26 files), `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`, `README.md`, `demo_app/README.md`, `LICENSE` | ✅ |
| Internal audit trail | `ALIGNMENT_AUDIT.md`, `CLAIMS_AUDIT.md`, `DIAGNOSIS.md`, `SHAPING_HUNT.md` | ✅ included, as decided |
| Excluded by decision | `graphify-out/` | ✅ absent (0 hits) |

Total remote tree: 274 tracked files.

## Clone-test commands a reviewer would run

These are exactly what was validated locally (twice — once against a
superset env, once against the literal CI/README command) before the push,
and match what the pushed `README.md` documents:

```bash
git clone https://github.com/Amir-Shahriari/demo.git
cd demo
uv sync --extra dev
uv run pytest -m "not slow" --cov=qwarm      # 158 passed, 10 skipped, 7 deselected
uv run pytest tests/test_offline.py -v        # 1 passed
uv run pytest tests/test_demo_smoke.py -v     # 3 passed
uv run python verify_demo_claims.py           # 26/26, exit 0
uv run python scripts/run_demo.py             # serves on :8765, GET / -> 200
```

All five ran clean from a genuine `file://` fresh clone + fresh `uv` env
during this session, immediately before the push (see conversation history
for full output).

## CI status — unresolved, needs your attention

Pushing `main` should trigger `.github/workflows/ci.yml` (`on: push:
branches: [main]`) for the first time ever on this repo. As of this
writing:

- `https://api.github.com/repos/Amir-Shahriari/demo/actions/runs` → `total_count: 0`
- `https://github.com/Amir-Shahriari/demo/actions` → workflow "CI" is
  recognized (listed by name), but the page states **"There are no workflow
  runs yet."** No "Actions disabled" banner was shown.

I cannot determine from outside the repo why the push didn't trigger a run.
**Check yourself at:** https://github.com/Amir-Shahriari/demo/actions

If it's still empty when you look: check **Settings → Actions → General →
Actions permissions** — some repos default to a restrictive policy (e.g.
"Disable actions" or an allowlist that excludes `astral-sh/setup-uv`) that
blocks runs silently rather than erroring. If permissions look fine, a
trivial empty commit or a manual "Re-run all jobs" / workflow_dispatch would
confirm whether it's a one-time propagation issue.

## Left for you

1. **CI status** — see above, needs a manual check.
2. **Repo settings** — description/topics aren't something I can verify or
   set from here (no `gh` CLI available in this environment, and repo
   settings require the web UI or an authenticated API call). Worth setting
   a description/topics for discoverability now that the repo has real
   content.
3. **Tagged release `v1.0-icdm`** — not created. Your call whether to cut
   one for the submission; the current tip is `d6d1fb1`.
4. **`test_warm_outperforms_cold_on_smoke_grid`** — did not block this push
   (correctly, since it's excluded from CI's `-m "not slow"` path and is a
   pre-existing issue unrelated to the reproducibility-package work).
   Investigation follows in this session, separately, per your instructions
   — not folded into this file since it's a code-correctness question, not
   a release-verification one.
