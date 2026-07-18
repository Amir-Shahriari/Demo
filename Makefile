.PHONY: install lint test smoke demo benchmark figures gpu-bench verify-claims all clean

install:
	uv sync --extra dev

lint:
	uv run ruff check src tests
	uv run mypy src

test:
	uv run pytest -m "not slow" --cov=qwarm --cov-fail-under=85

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
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['runs', 'report/figures']]; pathlib.Path('report/results.md').unlink(missing_ok=True)"
