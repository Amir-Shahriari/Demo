#!/usr/bin/env python3
"""
verify_demo_claims.py — Read-only claim verification gate for ICDM 2026 demo.
Reads canonical sweep JSON files and checks paper's reported numbers.
Exit code: 0 if all pass, 1 if any fail.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SWEEP_25 = ROOT / "runs" / "sweep_phase3_final.json"
SWEEP_50_1X = ROOT / "runs" / "sweep_50x50" / "sweep_v1_50x50_1x.json"
SWEEP_50_4X = ROOT / "runs" / "sweep_50x50" / "sweep_v1_50x50_4x.json"
FLEET = ROOT / "runs" / "fleet_1779277545_seed42" / "fleet_results.json"
# No artefact exists yet — see SHAPING_HUNT.md and scripts/run_shaping_control.py.
# Wire the checks below into main() once runs/shaping_control/aggregate.json exists.
SHAPING_CONTROL = ROOT / "runs" / "shaping_control" / "aggregate.json"


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def win(rec):
    """warm_strict=True AND (cold_strict=False OR warm_cost < cold_cost)"""
    if not rec.get("warm_strict"):
        return False
    cold_strict = rec.get("cold_strict", False)
    if not cold_strict:
        return True
    # Both strict — compare costs
    warm_c = rec.get("warm_cost") if rec.get("warm_cost") is not None else math.inf
    cold_c = rec.get("cold_cost") if rec.get("cold_cost") is not None else math.inf
    return warm_c < cold_c


def mean_warm_ratio(records):
    """Mean warm_cost_ratio over records where warm_strict=True (reached cells only)."""
    ratios = [r["warm_cost_ratio"] for r in records
              if r.get("warm_strict") and r.get("warm_cost_ratio") is not None]
    if not ratios:
        return float("nan")
    return sum(ratios) / len(ratios)


def median_warm_ratio(records):
    """Median warm_cost_ratio over records where warm_strict=True."""
    ratios = sorted(r["warm_cost_ratio"] for r in records
                    if r.get("warm_strict") and r.get("warm_cost_ratio") is not None)
    if not ratios:
        return float("nan")
    n = len(ratios)
    mid = n // 2
    if n % 2 == 0:
        return (ratios[mid - 1] + ratios[mid]) / 2.0
    return ratios[mid]


def check_count(label, got, expected, tol, total, results):
    if isinstance(tol, (int, float)):
        abs_tol = tol
        passed = abs(got - expected) <= abs_tol
        tol_str = f"±{tol}"
    else:
        passed = False
        tol_str = str(tol)

    mark = "PASS" if passed else "FAIL"
    if passed:
        print(f"  [{mark}] {label}: got={got}/{total}  expected={expected}/{total}")
    else:
        print(f"  [{mark}] {label}: got={got}/{total}  expected={expected}/{total}  (tol={tol_str})")
    if not passed:
        results.append(f"{label}: got={got}, expected={expected}")


def check_ratio(label, got, expected, rel_tol, results):
    """Check a scalar value with relative tolerance."""
    if expected == 0:
        return got == 0
    passed = abs(got - expected) / expected <= rel_tol
    mark = "PASS" if passed else "FAIL"
    pct = rel_tol * 100
    if passed:
        print(f"  [{mark}] {label}: got={got:.3f}x  expected={expected:.3f}x")
    else:
        print(f"  [{mark}] {label}: got={got:.3f}x  expected={expected:.3f}x  (tol={pct:.0f}% rel)")
    if not passed:
        results.append(f"{label}: got={got:.3f}, expected={expected:.3f}")


def check_time(label, got, expected, rel_tol, unit, results):
    """Check a time scalar with relative tolerance."""
    passed = abs(got - expected) / expected <= rel_tol
    mark = "PASS" if passed else "FAIL"
    pct = rel_tol * 100
    if passed:
        print(f"  [{mark}] {label}: got={got:.4f}{unit}  expected={expected:.4f}{unit}")
    else:
        print(f"  [{mark}] {label}: got={got:.4f}{unit}  expected={expected:.4f}{unit}  (tol={pct:.0f}% rel)")
    if not passed:
        results.append(f"{label}: got={got:.4f}, expected={expected:.4f}")


def main():
    failures = []

    # ── 25×25 ──────────────────────────────────────────────────────────────
    recs25 = load_json(SWEEP_25)
    n25 = len(recs25)
    warm_reach_25 = sum(1 for r in recs25 if r.get("warm_strict"))
    cold_reach_25 = sum(1 for r in recs25 if r.get("cold_strict"))
    win_25 = sum(1 for r in recs25 if win(r))
    mean_ratio_25 = mean_warm_ratio(recs25)

    print(f"25x25 ({n25} cells):")
    check_count("warm reach", warm_reach_25, 24, 1, n25, failures)
    check_count("cold reach", cold_reach_25, 13, 2, n25, failures)
    check_count("win count", win_25, 21, 2, n25, failures)
    check_ratio("mean warm cost ratio", mean_ratio_25, 4.42, 0.20, failures)

    # ── 50×50 1x ───────────────────────────────────────────────────────────
    recs1x = load_json(SWEEP_50_1X)
    n1x = len(recs1x)
    warm_reach_1x = sum(1 for r in recs1x if r.get("warm_strict"))
    cold_reach_1x = sum(1 for r in recs1x if r.get("cold_strict"))
    win_1x = sum(1 for r in recs1x if win(r))
    mean_ratio_1x = mean_warm_ratio(recs1x)
    med_ratio_1x = median_warm_ratio(recs1x)

    print(f"\n50x50 1x ({n1x} cells):")
    check_count("warm reach", warm_reach_1x, 22, 1, n1x, failures)
    check_count("cold reach", cold_reach_1x, 3, 1, n1x, failures)
    check_count("win count", win_1x, 21, 1, n1x, failures)
    check_ratio("mean warm ratio", mean_ratio_1x, 17.3, 0.20, failures)
    check_ratio("median warm ratio", med_ratio_1x, 10.5, 0.25, failures)

    # ── 50×50 4x ───────────────────────────────────────────────────────────
    recs4x = load_json(SWEEP_50_4X)
    n4x = len(recs4x)
    warm_reach_4x = sum(1 for r in recs4x if r.get("warm_strict"))
    cold_reach_4x = sum(1 for r in recs4x if r.get("cold_strict"))
    win_4x = sum(1 for r in recs4x if win(r))
    mean_ratio_4x = mean_warm_ratio(recs4x)
    med_ratio_4x = median_warm_ratio(recs4x)

    print(f"\n50x50 4x ({n4x} cells):")
    check_count("warm reach", warm_reach_4x, 25, 0, n4x, failures)
    check_count("cold reach", cold_reach_4x, 2, 1, n4x, failures)
    check_count("win count", win_4x, 24, 1, n4x, failures)
    check_ratio("mean warm ratio", mean_ratio_4x, 14.8, 0.20, failures)
    check_ratio("median warm ratio", med_ratio_4x, 4.3, 0.30, failures)

    # ── Fleet ──────────────────────────────────────────────────────────────
    fleet = load_json(FLEET)
    n_q = fleet["n_queries"]
    astar_s = fleet["astar_total_s"]
    gnn_s = fleet["gnn_total_s"]
    tput = fleet["throughput_ratio"]

    print(f"\nFleet ({n_q} queries):")
    check_time("A* total_s", astar_s, 17.49, 0.30, "s", failures)
    check_time("GNN total_s", gnn_s, 0.126, 0.50, "s", failures)
    check_ratio("throughput_ratio", tput, 138.5, 0.50, failures)

    # ── Reward-shaping control (SKIPPED — no artefact exists yet) ────────────
    # Uncomment once runs/shaping_control/aggregate.json has been produced by
    # `uv run python scripts/run_shaping_control.py --train`. Numbers below
    # are the paper's claimed values (60% best-arm reach at lambda_shape=2,
    # p=0.004 vs warm, p=0.75 vs cold) — placeholders to check AGAINST, not
    # yet confirmed by any run. See SHAPING_HUNT.md for provenance.
    #
    # if SHAPING_CONTROL.exists():
    #     shaping = load_json(SHAPING_CONTROL)
    #     best_lm = shaping["best_arm_lambda_shape"]
    #     best = shaping["arms"][str(best_lm)]
    #     print(f"\nReward-shaping control (best arm lambda_shape={best_lm}):")
    #     check_count("best-arm reach", best["reach"], 15, 1, best["n_cells"], failures)
    #     check_ratio("best-arm vs warm McNemar p", best["mcnemar_vs_warm_p"], 0.004, 0.50, failures)
    #     check_ratio("best-arm vs cold McNemar p", best["mcnemar_vs_cold_p"], 0.75, 0.50, failures)
    # else:
    #     print(f"\n[SKIP] Reward-shaping control: {SHAPING_CONTROL} not found")

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n===")
    if failures:
        print(f"{len(failures)} checks failed")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
