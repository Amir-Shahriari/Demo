# Build V2 — Option B (Memory-Augmented Q-Learning) — Implementation Plan

> **Purpose:** Lay out exactly what changes to make, in which files, and why — before any code is touched. Read in tandem with `BUILD_V1_BASELINE.md`.

**Status:** Planning (not yet applied)
**Project folder:** `C:\Users\amirh\Desktop\myproject2`
**Target:** Implement Option B without breaking V1 functionality, so the sweep script can be re-run for direct comparison.

---

## 1. Design summary

Add a **runtime retrieval mechanism** so the warm-start agent consults the expert library at inference (not just during training). The library is built once per seed and persists across sweep cells.

```
Q_final(s, a) = Q_network(s, a) + λ_retr · Q_retrieval(s, a)
```

Where `Q_retrieval(s, a)` is a similarity-weighted average Q-value over expert (state, action) pairs whose state is nearest to `s`.

**Key invariants preserved from V1:**
- GraphSAGE encoder unchanged
- DQfD training loss unchanged
- Expert generation (QAOA + k-shortest) unchanged
- Cold agent **completely unchanged** (no library access — keeps V1 vs V2 cold comparable)
- Reward function unchanged

**New capabilities:**
- Persistent expert library cached per seed (also fixes the per-cell QAOA regeneration cost)
- Runtime library lookup at inference for the warm agent
- Plan-and-repair fallback when an edge in the candidate next-step is blocked

## 2. Files to modify

| # | File | Change type | Lines added (est) |
|---|---|---|---|
| 1 | `src/qwarm/replay/expert_library.py` | **NEW** | ~150 |
| 2 | `src/qwarm/agents/gnn_dqn.py` | Add `select_action_with_library()` method | ~40 |
| 3 | `src/qwarm/oracles/expert_cache.py` | **NEW** | ~80 |
| 4 | `scripts/build_expert_library.py` | **NEW** | ~60 |
| 5 | `scripts/run_multi_seed_warm_vs_cold.py` | Add `--use-library` flag, load cached library | ~30 |
| 6 | `configs/default.yaml` | Add `library` section | ~10 |
| 7 | `configs/small.yaml` | Add `library` section | ~10 |
| 8 | `tests/test_expert_library.py` | **NEW** | ~80 |

**Total new code:** ~460 lines across 8 files. No existing logic is deleted — only additive.

## 3. Detailed changes per file

### 3.1 NEW: `src/qwarm/replay/expert_library.py`

**Purpose:** A persistent, queryable store of expert (state, action, q_target) tuples.

**Public API:**
```python
class ExpertLibrary:
    def __init__(self, embed_dim: int = 128, device: str = "cuda"):
        self.states = []          # tensor of node embeddings, shape (N, embed_dim)
        self.actions = []         # int actions
        self.q_targets = []       # MC return for each (state, action)
        self.meta = []            # source/dest/path-id for traceability

    def add_path(self, encoder, env, path, q_targets): ...
    def query(self, state_embedding, k: int = 5) -> torch.Tensor:
        """Return a (num_actions,) tensor of similarity-weighted expert Q-values."""
    def save(self, path: str): ...
    @classmethod
    def load(cls, path: str) -> "ExpertLibrary": ...
    def __len__(self) -> int: ...
```

**Reasoning:** Encapsulates retrieval logic separate from the agent. Library is graph-specific (one per seed), serialized as a `.pt` file under `runs/libraries/`.

### 3.2 MODIFY: `src/qwarm/agents/gnn_dqn.py`

**Add a new method** (do not remove existing `select_action`):

```python
def select_action_with_library(self, state, library: ExpertLibrary, lambda_retr: float = 0.5):
    with torch.no_grad():
        node_emb = self.encoder(state.x, state.edge_index)
        current_emb = node_emb[state.current_node]
        Q_network = self.q_head(node_emb, state.action_mask)
        Q_retrieval = library.query(current_emb, k=5)
        Q_final = Q_network + lambda_retr * Q_retrieval
        Q_final[~state.action_mask] = -float("inf")
        return Q_final.argmax().item()
```

**Reasoning:** Adding (not replacing) `select_action` means the cold agent still uses the V1 path. Only the warm agent calls the new method, controlled by a flag.

### 3.3 NEW: `src/qwarm/oracles/expert_cache.py`

**Purpose:** Wrap QAOA + k-shortest expert generation with a disk cache keyed on `(seed, source, dest)`.

**Public API:**
```python
def get_expert_paths(seed: int, source: int, dest: int, env, force_regenerate: bool = False) -> list[Path]:
    """Returns cached expert paths if available, else generates and caches."""
```

**Cache layout:**
```
runs/expert_cache/
  seed_42/
    source_537_dest_54.pt
    source_476_dest_449.pt
    ...
```

**Reasoning:** Eliminates the 400-2700s per-cell QAOA regeneration. Also makes the V1 vs V2 sweep comparable in wall-clock terms (both versions read from cache after the first build).

### 3.4 NEW: `scripts/build_expert_library.py`

**Purpose:** One-time pre-computation script. Run per seed before the sweep.

```bash
uv run python scripts/build_expert_library.py --seed 42 --num-pairs 20 --out runs/libraries/seed_42.pt
```

**What it does:** Builds the graph deterministically from the seed, generates expert paths for a configurable set of (source, dest) pairs, and saves the populated `ExpertLibrary` to disk.

### 3.5 MODIFY: `scripts/run_multi_seed_warm_vs_cold.py`

**Add CLI flag:** `--use-library` (default `False` for V1 parity).

**When `--use-library` is set:**
- Before the sweep loop, load `runs/libraries/seed_{seed}.pt` for each seed
- Pass the library into the warm agent's training step
- At evaluation, call `warm_agent.select_action_with_library(state, library, lambda_retr=cfg.lambda_retr)` instead of `warm_agent.select_action(state)`

**When `--use-library` is NOT set:** behaviour is identical to V1.

**Reasoning:** Single flag toggles V1 vs V2 cleanly. The cold agent is never touched.

### 3.6 MODIFY: `configs/default.yaml` and `configs/small.yaml`

```yaml
library:
  enabled: false             # default-off; sweep script sets to true via CLI
  lambda_retr: 0.5           # weight on retrieval Q
  k_neighbors: 5             # how many expert pairs to retrieve per query
  similarity: "cosine"       # cosine | dot | euclidean
```

### 3.7 NEW: `tests/test_expert_library.py`

Unit tests for:
- Library add/query round-trip
- Library save/load round-trip
- Query returns valid Q-tensor with correct shape `(num_actions,)`
- Empty library returns zero-vector (graceful degradation to pure-DQN behaviour)
- Determinism: same query state → same Q-retrieval output

## 4. Acceptance criteria for V2

Before declaring V2 the new default, the following must pass:

| Gate | Criterion | Method |
|---|---|---|
| A1 | All existing tests still pass | `pytest tests/` |
| A2 | New library tests pass | `pytest tests/test_expert_library.py` |
| A3 | Smoke sweep with `--use-library` completes without crash | Run on `configs/small.yaml` |
| A4 | Headline sweep strict-win-rate ≥ 83% | Same `run_multi_seed_warm_vs_cold.py` config + `--use-library` |
| A5 | Warm goal-reach rate ≥ 95% | Same |
| A6 | P1 perturbation reasonable rate (warm) ≥ 8/20 | Run `scripts/run_perturbation_eval.py --use-library` |
| A7 | Wall-clock per cell ≤ 30 min | Timed in sweep output |

A1-A3 are correctness gates (must pass). A4-A7 are decision gates (≥3 of 4 must pass to keep V2).

## 5. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| Library lookup adds Q-bias that overrides correct network decisions in unseen states | Medium | Start with `lambda_retr=0.3` (low). Add ablation: 0.0, 0.3, 0.5, 1.0. |
| Memory blow-up if library grows too large | Low | Cap library size at 5000 entries. Use FIFO eviction. |
| Cold agent accidentally affected | Low | Cold codepath is guarded by `if self.warm: ... else: ...` — verify in code review. |
| Cosine similarity numerically unstable on large embeddings | Low | Normalise embeddings before similarity computation. |
| V2 sweep slower than V1 (library queries add wall-clock) | Low | Per-step overhead is ~1-2ms; expected total +10-20s per cell. Acceptable. |
| Library cache files become stale (graph rebuild changes node IDs) | Medium | Include graph-hash in cache filename; invalidate on mismatch. |

## 6. Rollback plan

If V2 fails ≥2 of the decision gates (A4-A7):

1. `git reset --hard v1-baseline` — restores all V1 code
2. Mark `BUILD_V2_CHANGELOG.md` as "ROLLED BACK on YYYY-MM-DD" with the failing gate noted
3. Re-evaluate: try Option A (Plan-and-Repair) or Option C (Hierarchical) as the next candidate
4. The V1 sweep results remain the thesis result

## 7. Execution order (when sweep finishes)

1. ✅ Save current sweep output: `runs/sweep_phase3_final.json` is the V1 result
2. Snapshot V1 code: `git tag v1-baseline` (or initial commit if no git yet)
3. Implement files 1-8 in the order listed above
4. Run gates A1-A3 (correctness)
5. Run smoke sweep with `--use-library` (5×5=25 cells, ~40min)
6. If smoke passes → run headline sweep with `--use-library` (~12h)
7. Fill in `BUILD_V1_vs_V2_COMPARISON.md`
8. Make keep/rollback decision against §4 gates

## 8. What this contributes to the thesis

Even if V2 underperforms V1 in some metrics, **the iteration itself is a thesis contribution**:

- Chapter 4 (Results) gets a new ablation: "V1 (DQfD-only) vs V2 (DQfD + retrieval-augmented inference)"
- Chapter 5 (Conclusion) reports the trade-off cleanly: *"Retrieval improved perturbation robustness from X% to Y% but cost Z% on the headline win rate, suggesting the hyperparameter `λ_retr` is the key tuning lever for future deployment."*
- This is exactly the kind of principled engineering iteration examiners reward — much stronger than a single "look, it works" result.

---

**Next document:** `BUILD_V2_CHANGELOG.md` (filled in during implementation)
