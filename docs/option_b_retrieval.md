# Option B — Memory-Augmented Q-Learning: Retrieval Formula and Hyperparameters

> This document is the thesis-citation source for the Option B ablation described
> in Chapter 4 (Results §4.x) and Chapter 5 (Conclusion §5.x).

## Retrieval formula

At each inference step the warm-start agent computes:

```
Q_final(s, a) = Q_network(s, a) + λ_retr · Q_retrieval(s, a)
```

where:

- **Q_network(s, a)** — the DQfD-trained GraphSAGE+DQN network's estimate of the Q-value
  for being at node *s* and taking action (moving to neighbour) *a*.

- **Q_retrieval(s, a)** — a similarity-weighted estimate derived from the expert library:

  1. Find the *k* stored expert entries `(ŝ, â, q̂)` whose state embedding **ŝ** is most
     similar to the current state embedding **s** (cosine similarity by default).
  2. Apply softmax over the top-*k* similarity scores to obtain weights **w₁…wₖ**.
  3. For each retrieved entry, credit its Q-value `q̂` to whichever candidate action
     has an embedding most similar to the stored action embedding **â**:

     ```
     Q_retrieval(s, aᵢ) = Σⱼ wⱼ · q̂ⱼ · 𝟙[aᵢ = argmax_{a'} cosine(â_j, emb(a'))]
     ```

- **λ_retr** — blending weight (default 0.5). Controls how aggressively the agent
  defers to retrieved demonstrations vs network generalisation.

## Hyperparameters

| Parameter | Default | Config key | Description |
|---|---|---|---|
| `lambda_retr` | 0.5 | `library.lambda_retr` | Retrieval blending weight |
| `k_neighbors` | 5 | `library.k_neighbors` | Nearest-expert entries retrieved per step |
| `similarity` | `"cosine"` | `library.similarity` | State similarity metric (`cosine`, `dot`, `euclidean`) |
| `max_size` | 5000 | hardcoded | FIFO library capacity |

## Key invariants

- **Cold agent unchanged**: the library is only passed to the warm agent's evaluation
  path. The cold agent always calls `choose_action` with no retrieval augmentation.
- **Graceful degradation**: if the library is empty, `Q_retrieval = 0` and the agent
  falls back to pure-DQN behaviour.
- **Encoder alignment**: the library is built with a briefly-trained agent's encoder.
  For highest retrieval quality (A4-A7 gates), rebuild the library using the fully-trained
  sweep encoder (see `scripts/build_expert_library.py`).

## Ablation table (to be filled by Amir after headline sweep)

| λ_retr | Strict win rate | Warm goal-reach | P1 reasonable | Wall-clock / cell |
|---|---|---|---|---|
| 0.0 (V1 baseline) | 84% | 96% | 1/20 | ~26 min |
| 0.3 | _pending_ | _pending_ | _pending_ | _pending_ |
| 0.5 (V2 default) | _pending_ | _pending_ | _pending_ | _pending_ |
| 1.0 | _pending_ | _pending_ | _pending_ | _pending_ |

## Source files

| Role | File |
|---|---|
| Expert library class | `src/qwarm/replay/expert_library.py` |
| Library pre-computation | `scripts/build_expert_library.py` |
| Expert path disk cache | `src/qwarm/oracles/expert_cache.py` |
| Retrieval inference method | `src/qwarm/agents/gnn_dqn.py` → `select_action_with_library` |
| Sweep integration | `scripts/run_multi_seed_warm_vs_cold.py` → `--use-library` |
