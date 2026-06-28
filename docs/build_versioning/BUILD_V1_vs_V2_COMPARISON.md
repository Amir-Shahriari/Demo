# Build V1 vs V2 — Head-to-Head Comparison

> **Purpose:** Empirically compare V1 (DQfD-only, baseline) against V2 (DQfD + Memory-Augmented Q) on the same headline config. Final go/no-go decision lives at the bottom.

**Comparison date:** _yyyy-mm-dd_
**V1 results file:** `runs/sweep_phase3_final.json`
**V2 results file:** `runs/sweep_phase3_v2_option_b.json` _(to be populated after V2 sweep)_
**V2 perturbation file:** `runs/perturbation_phase4_v2.json` _(to be populated after V2 P1 run)_

---

## 1. Side-by-side headline sweep metrics

| Metric | V1 (DQfD only) | V2 (DQfD + Retrieval) | Δ | Interpretation |
|---|---|---|---|---|
| Cells | 25 | _pending_ | | |
| Seeds × scenarios | 5 × 5 | 5 × 5 | | |
| **Strict win rate (warm < cold)** | 83% (20/24)¹ | _pending_ | | |
| Ties | 3 / 24 | _pending_ | | |
| **Warm goal-reach rate** | 96% (23/24) | _pending_ | | |
| **Cold goal-reach rate** | 54% (13/24) | 54% | _expected 0_² | Cold codepath unchanged. |
| Mean warm cost (where both finished) | ~265 | _pending_ | | |
| Median warm/cold cost ratio | ~0.21 | _pending_ | | |
| Paired t-test p-value (warm < cold) | _populate_ | _pending_ | | |
| Wilcoxon p-value (warm < cold) | _populate_ | _pending_ | | |

¹ Update once 25th cell completes (currently 24 visible).
² If cold metrics change between V1 and V2 → a bug. Cold codepath must be byte-identical.

## 2. Per-cell raw comparison

Fill from both JSON files once V2 finishes.

| # | Seed | Path | V1 warm | V1 cold | V2 warm | V2 cold | V1 warm wins? | V2 warm wins? | V2 vs V1 warm (Δ) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 42 | 537→54 | 297 | 529 | _pending_ | _pending_ | yes | _pending_ | |
| 2 | 42 | 476→449 | 206 | inf | _pending_ | _pending_ | yes | _pending_ | |
| ... | | | | | | | | | |

(Auto-populate after both sweeps complete. A Python one-liner is suggested below.)

```python
import json
v1 = json.load(open("runs/sweep_phase3_final.json"))
v2 = json.load(open("runs/sweep_phase3_v2_option_b.json"))
# ... build comparison table
```

## 3. Perturbation (P1) head-to-head — the key V2 gate

This is where V2 is designed to win. V1's P1 was the weakest result:

| Metric | V1 baseline | V2 target | V2 actual |
|---|---|---|---|
| Warm reasonable / 20 perturbations (strict) | 0 / 20 | ≥ 8 / 20 | _pending_ |
| Cold reasonable / 20 (strict) | 1 / 20 | 1 / 20 | _pending_ |
| Warm reasonable / 20 (lenient) | 11 / 20 | ≥ 16 / 20 | _pending_ |
| Cold reasonable / 20 (lenient) | 13 / 20 | 13 / 20 | _pending_ |

**Why this gate matters most:** V2's whole justification is making the warm agent robust to topology changes. If P1 doesn't improve meaningfully, V2 has no thesis-level contribution.

## 4. Wall-clock comparison

| | V1 | V2 (with cached library) | V2 (cold-start library build) |
|---|---|---|---|
| Per-cell mean time | ~26 min | _pending_ | N/A (one-time) |
| Total sweep time | ~10.8 h | _pending_ | + ~2 h (one-time per seed batch) |
| Per-step inference (ms) | ~5-10 | _pending_ | N/A |

Expected: V2 should be **faster** in sweep time once the library is built, because expert generation is amortised across all cells of a given seed.

## 5. Ablation: `λ_retr` sweep (V2 only)

Optionally re-run the smoke sweep with several `lambda_retr` values to find the right setting:

| λ_retr | Strict wins | Warm goal-reach | P1 reasonable / 20 |
|---|---|---|---|
| 0.0 (≡ V1) | _pending_ | _pending_ | _pending_ |
| 0.3 | _pending_ | _pending_ | _pending_ |
| 0.5 (default) | _pending_ | _pending_ | _pending_ |
| 1.0 | _pending_ | _pending_ | _pending_ |
| 2.0 | _pending_ | _pending_ | _pending_ |

This table is itself a thesis-ready ablation figure for Chapter 4.

## 6. Decision matrix

Apply the criteria from `BUILD_V1_BASELINE.md §5`:

| # | Gate | V1 baseline | V2 target | V2 actual | Pass/Fail |
|---|---|---|---|---|---|
| 1 | Strict win rate ≥ 83% | 83% | ≥ 83% | _pending_ | _pending_ |
| 2 | Warm goal-reach ≥ 95% | 96% | ≥ 95% | _pending_ | _pending_ |
| 3 | P1 perturbation (warm, lenient) ≥ 16/20 | 11/20 | ≥ 16/20 | _pending_ | _pending_ |
| 4 | Wall-clock per cell ≤ 30 min | ~26 min | ≤ 30 min | _pending_ | _pending_ |

**Rule:** V2 becomes the new default if **at least 3 of 4** gates pass **and** Gate 3 (P1) passes (P1 is the primary motivation — non-negotiable).

## 7. Final decision

_To be filled in after V2 sweep completes:_

- **Decision:** KEEP V2 / ROLL BACK to V1 / KEEP V1 + WRITE UP V2 AS ABLATION
- **Justification:** _one paragraph tying decision back to gates above_
- **Action taken:**
  - [ ] `git checkout main && git merge v2-option-b` (if keeping)
  - [ ] `git reset --hard v1-baseline` (if rolling back)
  - [ ] Keep both branches; cite V1 as primary result, V2 as ablation (if mixed)
- **Thesis implication:** _what goes in Chapter 4 results section and Chapter 5 conclusion_

## 8. If V2 is rolled back — what next?

The rollback is not a failure — it's an empirical finding. Options:

1. **Try a different `λ_retr`** before fully abandoning Option B (cheapest)
2. **Try Option A (Plan-and-Repair)** — explicit fallback when an edge is blocked
3. **Try Option C (Hierarchical)** — classical waypoint planner + local RL
4. **Keep V1 as final** and write up Option B as "explored but did not improve" in the future-work section — still a legitimate thesis contribution

Recommended next attempt if V2 underperforms: **Option A with the same library infrastructure** — uses 80% of the same code, swaps the inference rule from "blend Q-values" to "follow expert path with RL detour on blockage". The library code from V2 is fully reusable.

---

## 9. Files referenced

- `BUILD_V1_BASELINE.md` — frozen baseline state
- `BUILD_V2_OPTION_B_PLAN.md` — implementation plan
- `BUILD_V2_CHANGELOG.md` — per-edit log
- `runs/sweep_phase3_final.json` — V1 headline sweep results
- `runs/sweep_phase3_v2_option_b.json` — V2 headline sweep results
- `runs/perturbation_phase4.json` — V1 perturbation results
- `runs/perturbation_phase4_v2.json` — V2 perturbation results
