# STALE — this is not the canonical repo

**This tree is 35 commits behind. Do not work here.**

Canonical repo: `C:\Users\amirh\Desktop\Demo - Copy`
(37 commits, HEAD `03fef4d` as of 2026-07-20, 26-check `verify_demo_claims.py` gate)

This directory (`C:\Users\amirh\Desktop\Demo`) is frozen at the two shared
root commits (`a899a14`, `5905ea0`) and was never advanced. On 2026-07-20 a
session mistakenly ran here, producing uncommitted work (reward-shaping
control scaffold — `SHAPING_HUNT.md`, `scripts/run_shaping_control.py`,
`train_gnn_dqn.py` env_kwargs, `verify_demo_claims.py` gate stub) that was
identified as duplicate/stale and has since been ported and committed
properly into `Demo - Copy` (commit `03fef4d`). Nothing here is canonical.

**This directory could not be renamed or archived automatically** — the
session that discovered the duplication had its own working directory
anchored inside this folder, and Windows refused the rename/move
(`Rename-Item`: "in use"; `mv`: "Device or resource busy") because of that
self-lock. Once no active session has this folder open (e.g. after closing
this Claude Code session), rename or delete it manually — e.g.:

```
Rename-Item "C:\Users\amirh\Desktop\Demo" "C:\Users\amirh\Desktop\Demo - STALE (superseded by Demo - Copy, 2026-07-20)"
```

or delete it outright if `Demo - Copy` covers everything you need.
