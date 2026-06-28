# Invalid-Action Reward Variants (config-flagged, default OFF)

Motivation: at 100x100 scale the legacy reward gives an *exploring* (still
suboptimal) agent a strong escape hatch. An immediate invalid action returns
exactly **-5 and terminates the episode**, while any long exploratory
trajectory accumulates step costs of ~15-36 each. A 200-step trajectory at
gamma=0.95 has a discounted return of roughly -350 even if it eventually
reaches the goal (the +100 bonus is attenuated by gamma^T to ~0 at that depth).
Early invalid termination is therefore a local optimum that competes with
learning at scale.

Important nuance (see `scripts/analyze_invalid_action_returns.py`): the
*Dijkstra-optimal* path is short at every scale (~5-10 hops, the `extra_edges`
shortcuts make the graph small-world), so the optimal policy's discounted
return (+13 to +48 at 100x100) comfortably beats -5. The problem is the
return landscape *during training*, not at the optimum.

## Flags (`PathfindingEnv.__init__`, `src/qwarm/env/pathfinding_env.py`)

| Flag | Default | Meaning |
|------|---------|---------|
| `invalid_penalty_mode` | `"legacy"` | `"legacy"` \| `"scaled"` \| `"nonterminal"` |
| `invalid_scaled_floor` | `-50.0` | Lower bound on the scaled penalty |
| `invalid_nonterminal_penalty` | `-40.0` | Per-attempt penalty in nonterminal mode |

The default reproduces the legacy behavior bit-for-bit; all existing results
are unaffected.

### `legacy` (default)
Invalid action (unknown neighbor, inactive edge/node, or revisit) returns
`-5.0` and terminates the episode. Verbatim original behavior.

### `scaled`
Invalid action is still **terminal**, but the penalty equals the expected
remaining optimal cost from the current node:

```
penalty = max(-(dist_to_goal[current_node]), invalid_scaled_floor)
```

`dist_to_goal` is the reverse-Dijkstra map already used for potential-based
shaping (`_compute_dist_to_goal`), computed once at env construction. If the
goal is unreachable from the current node the floor (-50) is used. Giving up
is then never cheaper than finishing optimally, which removes the escape
hatch while keeping the episode semantics (terminal invalid) intact.

Caveats:
- The dist map is computed on the construction-time graph state; under
  `realtime_perturb` it can go stale (the floor bounds the error).
- Construction cost: one reverse Dijkstra per env instantiation. The training
  loop builds one env per episode, so at 100x100 this adds noticeable
  overhead (~0.1-0.3 s/episode in pure Python).

### `nonterminal`
Invalid action is **not terminal**: the agent receives
`invalid_nonterminal_penalty` (-40), stays on its current node, and the
episode continues. Each invalid attempt consumes one step of the `max_steps`
budget, so repeated invalid actions cannot loop forever (the existing step
limit caps them). Cheapest variant; directly removes deliberate early
termination as an action.

## Gamma threading

`gamma` was already a `GNNDQN` constructor argument, but the expert
Monte-Carlo returns were hardcoded to 0.95 in two places. It is now a
parameter (default 0.95 — existing callers unchanged) threaded through:

- `train_gnn_dqn(..., gamma=...)` → `buffer.add_expert_path(..., gamma=...)`
  and `discover_all_paths(..., gamma=...)` → `_compute_transitions`.

When sweeping gamma, pass the same value to **both** `GNNDQN(gamma=...)` and
`train_gnn_dqn(gamma=...)`, otherwise expert MC targets and bootstrapped TD
targets disagree.

## Supporting fix

`ExpertReplayBuffer.add_expert_path` truncated oracle paths at the first
invalid hop by checking the legacy sentinel `reward == -5.0`. That check is
now mode-agnostic (`next_state != action`): invalid moves leave the agent in
place in every mode, valid moves never do. Legacy behavior is identical.

## Ablation

`scripts/run_reward_ablation_100x100.py` trains warm-start V1 (1x budget) on
the 5 long-train-subset cells (first failing cell per seed) at
gamma x reward-mode and writes results in the
`runs/v1_long_train_subset_results.json` format. See the script docstring.

Tests: `tests/test_reward_variants.py`.
