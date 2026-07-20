# QWarm-RL — ICDM 2026 Demo

Interactive browser demo: race a **warm-started** vs. **cold-started** GraphSAGE-DQN
routing agent on the same perturbed dynamic grid (25×25 and 50×50), with an
oracle-source mode (QAOA / classical / full-pool) at 25×25. Warm-start reaches
96% of 25×25 cells (52% cold) and 88% of 50×50 cells (12% cold) — see
[Reproducing the paper's numbers](#reproducing-the-papers-numbers) below.

<!-- TODO: attach docs/img/demo_reach_mode.png (screenshot of Reach mode, 25x25_s1, animation played to completion) -->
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
precomputing all 10 scenarios. Demo becomes interactive within roughly 20s of
`make demo` finishing dependency install (measured sequential startup on a
CPU-only-capable dev machine: ~17-18s). An earlier attempt to parallelize this
startup with a `ThreadPoolExecutor` was measured to make it *slower*, not
faster (CPU thread oversubscription — each rollout already saturates PyTorch's
own intra-op thread pool, so running several concurrently just adds
contention), and was reverted — the shipped code is the plain sequential loop
in `demo_app/server.py`'s `lifespan()`. This is on top of `uv sync`'s one-time
dependency-install time, which depends entirely on network speed and whether
uv's cache is warm.

Works fully offline once dependencies are installed — no network calls at
runtime (see `tests/test_offline.py`).

**Hardware:** CPU-only, no GPU required. ~4GB RAM. ~1GB disk for the repo
including committed checkpoints. An NVIDIA GPU is used automatically if
present (see `src/qwarm/utils/device.py`) but is never required. Note: on
**Linux** specifically, the standard PyPI `torch` wheel that `uv sync` resolves
to still pulls in the full NVIDIA CUDA runtime as unconditional transitive
dependencies (PyPI's plain index has no CPU-only variant of the wheel — that
split only exists on PyTorch's own `cpu`/`cu128` indices), so the *install* is
not minimal in disk/bandwidth terms there even though the *runtime* path is
genuinely CPU-only (`resolve_device` falls back automatically). macOS and
Windows wheels do not have this issue. To force GPU-accelerated wheels instead,
run `uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --upgrade`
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
| Source-ablation reach (classical_only/quantum_only/full-pool) | `runs/demo_source_ablation_partial.json`, `runs/sweep_phase3_traced.json` — covers only the cells actually trained per arm (5/24 and 4/24 of the solvable 25×25 cells for classical_only/quantum_only respectively, all reached); this is not full 24/24 coverage — see `CLAIMS_AUDIT.md` claim 10 and the `check_ablation_subset_reach` docstring in `verify_demo_claims.py` for the exact caveat |
| Fleet throughput (138×) | `runs/fleet_1779277545_seed42/fleet_results.json` |
| Reward-shaping control (demonstration-free λ-sweep, 5 arms) | `scripts/run_shaping_control.py`, `runs/shaping_control/{lambda_*.json,aggregate.json}` — range claim over all five arms, not a single "best arm" number; see `SHAPING_HUNT.md` for why this experiment had no prior artefact before 2026-07-20 |

Full training/eval provenance and seeds: `scripts/run_multi_seed_warm_vs_cold.py`
(25×25) and `scripts/run_sweep_50x50.py` (50×50), outer seeds
`[42, 1337, 2024, 7, 314159]`.

Note: `uv sync --extra dev` (the install path above) does not include
`qiskit`/`qiskit-aer`, so it cannot reproduce the `oracle_pool="full"`
warm arm used by these scripts — full-pool training raises an
`ImportError` on `FaithfulSimulatedQAOA` without it. `make verify-claims`
and the live demo don't need it (they read committed artefacts / loaded
checkpoints); only *fresh* full-pool retraining does — in that case run
`uv sync --extra dev --extra qiskit_backend` first.

## Troubleshooting

- **Port 8765 already in use:** `uv run python scripts/run_demo.py --port 8766`.
- **Wrong Python version:** this project requires Python 3.11 (`requires-python = ">=3.11,<3.12"` in `pyproject.toml`). `uv python install 3.11` if you don't have it, then re-run `uv sync`.
- **"missing checkpoint" error at startup:** `demo_agents/*.pt` and `runs/traces_25x25/seed42_*/{classical_only,quantum_only}/agent.pt` must be present — these are committed to git, not downloaded; if they're missing you likely have a shallow/partial clone. Re-clone fully.
- **`uv sync` tries to reach the network and fails (fully offline machine):** dependencies must be resolved with network access at least once (to populate uv's cache); after that, `uv sync --offline` works from cache. There is no way to install Python packages with zero network access ever, but subsequent launches need none.
- **CUDA/GPU errors:** the default install is CPU-only and never touches CUDA at runtime; if you manually installed a CUDA build of torch and it's misconfigured, `uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --force-reinstall` or just re-run `uv sync` to fall back to the CPU wheel.
- **CI reference:** `.github/workflows/ci.yml` runs, in order: unit tests (`pytest -m "not slow" --cov=qwarm`, coverage reported for visibility only — no `--fail-under` threshold is enforced in CI), the offline-operation test (`tests/test_offline.py`), the headless demo smoke test (`tests/test_demo_smoke.py`), and this same claims-verification gate. There is intentionally no lint/mypy step and no coverage-threshold gate in CI — pre-existing lint/type debt in this codebase was judged out of scope for this hardening pass; see `.github/workflows/ci.yml` itself for the exact, current step list.

## Trained artifacts

`runs/agents_v1_long/` holds the 16 V1 long-train (4x compute, 40-iteration)
checkpoints behind `runs/v1_long_train_subset_results.json`. **Neither is
committed to git** (both are gitignored, matched by `runs/*`) and neither is
present in this working tree right now — this section documents a prior local
validation, not something a fresh clone can currently reproduce. Their entry
point is `scripts/run_v1_long_train.py` — a documented recreation of the lost
original, validated (when the checkpoints were present locally) to reproduce
the recorded evaluation exactly (e.g. cell 7/seed2029167941_s3: cost
579.2011531065497, reach=True) via:

```bash
uv run python scripts/run_v1_long_train.py --eval-only 7/seed2029167941_s3 --device cpu
```

If you need this to be reproducible on a fresh clone, either commit
`runs/agents_v1_long/` and `runs/v1_long_train_subset_results.json` (un-ignore
them the same way the curated `runs/` subset was force-added earlier in this
project), or drop this section until they are.
