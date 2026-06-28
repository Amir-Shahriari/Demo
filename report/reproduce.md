# Reproduction Guide — qwarm-rl

All commands assume the project root as working directory.

## Prerequisites

```bash
# Install dependencies
uv sync

# Verify CUDA is available (optional — CPU fallback exists)
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

## Step 1 — Unit and Acceptance Tests

```bash
# All tests including GPU gates (~40 s on GPU, ~90 s CPU-only)
uv run pytest tests/ -x -q

# GPU-only gates in isolation
uv run pytest tests/test_gpu_utilization.py tests/test_batch_infer.py -v
```

Expected output (GPU machine):
```
tests/test_gpu_utilization.py ....                     [  30%]
tests/test_batch_infer.py .........                    [ 100%]
13 passed in 36s
```

GPU gate thresholds:
- GPU1: > 5 MB GPU memory allocated during 100-query fleet inference
- GPU2: ≤ 110 ms for 1 000-query batch_infer (max_steps=150, 100×100 grid)
- GPU3: ≥ 50× throughput vs sequential A* at B=1 000

## Step 2 — Phase 3: Multi-Seed × Multi-Scenario Sweep

```bash
# Smoke-test config: 25×25 grid, 5 iters × 100 eps (38 min, 25 cells)
uv run python scripts/run_multi_seed_warm_vs_cold.py

# Full-scale config (requires 100×100 grid, longer training — ~37 hrs for 25 cells):
uv run python scripts/run_multi_seed_warm_vs_cold.py \
    --seeds 42 1337 2024 7 314159 --n-scenarios 5

# Results saved to: runs/sweep_<timestamp>.json
```

Expected smoke-test aggregate (see report/results.md for full per-cell table):
```
Win rate (warm < cold):  48%     [M1 FAIL at smoke-test scale]
Mean warm/Dijkstra:      22.76   [M2 FAIL at smoke-test scale]
Paired t-test p:         0.694   [M3 FAIL at smoke-test scale]
```

Note: M1/M2/M3 gates require full-scale training config to pass. The smoke-test
config validates code correctness only.

## Step 3 — Phase 4: Perturbation Robustness

```bash
# 20 perturbation seeds, 5 perturbation steps, training seed=1337 (~35 min)
uv run python scripts/run_perturbation_robustness.py

# Custom output path
uv run python scripts/run_perturbation_robustness.py --out runs/perturbation_custom.json

# Results saved to: runs/perturbation_<timestamp>.json
```

Expected output (smoke-test config):
```
Gate P1 (warm_reach >= cold_reach AND >= 16/20): FAIL (warm=0/20, cold=1/20)
```

Note: P1 also requires a converged (well-trained) agent as starting point. The
5-iteration smoke-test training produces an under-trained agent that doesn't
reliably navigate on perturbed graphs.

## Step 4 — Phase 5: Convergence Time (M4 gate)

```bash
# Run convergence benchmark (if available)
uv run python scripts/run_convergence_benchmark.py

# M4 gate: warm reaches 95%-of-optimal in <= 0.5x iterations cold requires
# Evaluated automatically in the Streamlit Convergence tab when run data exists.
```

## Step 5 — Streamlit Dashboard

```bash
uv run streamlit run app.py
# Navigate to: http://localhost:8501
```

Dashboard tabs:
- **Setup**: Configure graph, seed, training hyperparameters
- **Live Graph**: Interactive graph visualisation with dynamic edge updates
- **Algorithm Runs**: Oracle comparison (A*, QAOA) with Dijkstra reference and reasonableness flags
- **Warm vs Cold**: Train and compare warm/cold agents; load sweep + perturbation results
- **Convergence**: Goal-reach rate curves with M4 annotation
- **Transfer**: Zero-shot transfer benchmark (G4 gate)
- **Fleet**: Batch inference throughput (G5 gate)
- **Thesis Defence**: Single-page gate summary loaded from all run files

## Step 6 — Full GPU Benchmark (for reproducible timing)

```bash
# Run on a freshly rebooted machine for most reproducible timing
uv run python scripts/run_fleet_benchmark.py

# Or via Makefile:
make gpu-bench
```

## File Locations

| Artifact | Path |
|----------|------|
| Sweep results | `runs/sweep_<timestamp>.json` |
| Perturbation results | `runs/perturbation_<timestamp>.json` |
| Convergence runs | `runs/convergence_<name>/convergence_logs.json` |
| Results narrative | `report/results.md` |
| Defence brief | `report/defence_brief.md` |
| This file | `report/reproduce.md` |

## Environment

```
Python:          3.11.x
PyTorch:         2.x + CUDA 12.x
torch_geometric: 2.7.x
Platform:        Windows 11 (WDDM) or Linux/WSL2
GPU:             Any CUDA-capable RTX series
```
