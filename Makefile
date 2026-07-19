.PHONY: install lint test smoke demo benchmark figures gpu-bench verify-claims all clean

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests
	uv run mypy src

test:
	uv run pytest -m "not slow" --cov=qwarm

smoke:
	uv run pytest tests/test_smoke_pipeline.py -q

demo:
	uv sync --extra dev
	uv run python scripts/run_demo.py

benchmark:
	uv run python scripts/run_acceptance_gates.py --config configs/default.yaml --seed 42

verify-claims:
	uv run python verify_demo_claims.py

gpu-bench:
	uv run python scripts/run_fleet_benchmark.py --seed 42 --grid-size 100 --queries 1000 --repeats 5

figures:
	uv run python scripts/run_convergence_benchmark.py --config configs/default.yaml --seed 42
	uv run python scripts/run_transfer_benchmark.py --seed 42
	uv run python scripts/run_fleet_benchmark.py --seed 42 --grid-size 100 --repeats 5

all: install lint test benchmark figures

clean:
	python -c "import shutil, pathlib, subprocess; runs=pathlib.Path('runs'); tracked=set(subprocess.run(['git','ls-files','runs'],capture_output=True,text=True).stdout.splitlines()); [f.unlink() for f in runs.rglob('*') if f.is_file() and f.as_posix() not in tracked] if runs.exists() else None; [d.rmdir() for d in sorted([p for p in runs.rglob('*') if p.is_dir()], key=lambda p: -len(p.parts)) if not list(d.iterdir())] if runs.exists() else None; shutil.rmtree('report/figures', ignore_errors=True); pathlib.Path('report/results.md').unlink(missing_ok=True)"
