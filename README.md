# QWarm-RL

Quantum-Inspired Warm-Start GNN-RL Path Optimizer — MRes thesis implementation.

Fuses quantum-inspired routing oracles, a GraphSAGE-based GNN, and a DQN agent
with a persistent Expert Replay Buffer that prevents catastrophic forgetting of
oracle demonstrations. See `docs/` for architecture details.

## Quick start

```bash
uv sync --extra dev
make test
make smoke
make benchmark
```

See `docs/superpowers/plans/2026-05-05-qwarm-rl-v2.md` for the full build plan.

## Trained artifacts

`runs/agents_v1_long/` (committed) holds the 16 V1 long-train (4x compute,
40-iteration) checkpoints behind `runs/v1_long_train_subset_results.json`.
Their entry point is `scripts/run_v1_long_train.py` — a documented recreation
of the lost original, validated to reproduce the recorded evaluation exactly
(e.g. cell 7/seed2029167941_s3: cost 579.2011531065497, reach=True) via:

```bash
uv run python scripts/run_v1_long_train.py --eval-only 7/seed2029167941_s3 --device cpu
```
