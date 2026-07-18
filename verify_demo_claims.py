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
REACHABILITY_AUDIT = ROOT / "runs" / "eval_reachability_audit.json"
ABLATION_PARTIAL = ROOT / "runs" / "demo_source_ablation_partial.json"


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


def check_ablation_subset_reach(rows, arm, expected_n, results):
    """Check that every recorded row for `arm` in the ablation partial results is strict=True.

    NOTE: this checks the cells that were actually trained for this arm (expected_n of them),
    not full 24/24 coverage — classical_only/quantum_only were never trained on all 24
    solvable 25x25 cells (see CLAIMS_AUDIT.md fix-list item 3). Do not widen this without
    new training data.
    """
    arm_rows = [r for r in rows if r.get("arm") == arm]
    n = len(arm_rows)
    reached = sum(1 for r in arm_rows if r.get("strict"))
    label = f"ablation {arm} reach (subset of {expected_n} trained cells, NOT full 24)"
    mark = "PASS" if (n == expected_n and reached == n) else "FAIL"
    print(f"  [{mark}] {label}: got={reached}/{n}  expected={expected_n}/{expected_n}")
    if not (n == expected_n and reached == n):
        results.append(f"{label}: got={reached}/{n}, expected={expected_n}/{expected_n}")


def check_solvable_reach(label, records, audit_solvable_ids, id_key, expected_num, expected_den, results):
    """Reach over structurally-solvable cells only (excludes known-unsolvable instances)."""
    solvable_records = [r for r in records if r.get(id_key) in audit_solvable_ids]
    den = len(solvable_records)
    num = sum(1 for r in solvable_records if r.get("warm_strict"))
    mark = "PASS" if (num == expected_num and den == expected_den) else "FAIL"
    print(f"  [{mark}] {label}: got={num}/{den}  expected={expected_num}/{expected_den}")
    if not (num == expected_num and den == expected_den):
        results.append(f"{label}: got={num}/{den}, expected={expected_num}/{expected_den}")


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

    # ── Reach over solvable cells only (excludes known-unsolvable instances) ──
    # NOTE: eval_reachability_audit.json's actual key for "structurally solvable"
    # is `reachable` (boolean), NOT `solvable` — the brief's guessed key name did
    # not match the real committed file. `scenario_id` and `scale` guesses were
    # correct and verified against the live file.
    audit = load_json(REACHABILITY_AUDIT)
    solvable_ids_25 = {r["scenario_id"] for r in audit if r.get("scale") == "25x25" and r.get("reachable")}
    solvable_ids_50 = {r["scenario_id"] for r in audit if r.get("scale") == "50x50" and r.get("reachable")}

    print("\nReach over solvable cells only:")
    check_solvable_reach("25x25 warm reach / solvable", recs25, solvable_ids_25, "scenario_id", 24, 24, failures)
    check_solvable_reach("50x50 1x warm reach / solvable", recs1x, solvable_ids_50, "scenario_id", 22, 22, failures)

    # ── Source ablation: reach over the cells actually trained per arm ────────
    print("\nSource ablation (subset actually trained per arm):")
    ablation_rows = load_json(ABLATION_PARTIAL)
    check_ablation_subset_reach(ablation_rows, "classical_only", 5, failures)
    check_ablation_subset_reach(ablation_rows, "quantum_only", 4, failures)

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
