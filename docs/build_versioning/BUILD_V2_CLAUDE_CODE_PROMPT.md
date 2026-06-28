# Prompt for Claude Code — Implement Option B (V2)

> Copy-paste this entire document to Claude Code in the `myproject2` repo when ready. It contains everything Claude Code needs to implement V2 cleanly with full traceability.

---

## Context

You are implementing **Option B (Memory-Augmented Q-Learning)** on top of the existing QWarm-RL build in this repo (`C:\Users\amirh\Desktop\myproject2`). The current build is **V1** — a DQfD-trained GraphSAGE+DQN agent that compiles expert demonstrations into network weights at training time and ignores them at inference. The V1 headline sweep just completed and is saved at `runs/sweep_phase3_final.json` showing 83% strict warm win rate and 96% warm goal-reach. V1's known weakness is perturbation handling (P1 gate: warm 0/20 strict reasonable).

**Read these three documents on the Desktop before starting any code:**
1. `BUILD_V1_BASELINE.md` — what V1 looks like today
2. `BUILD_V2_OPTION_B_PLAN.md` — the detailed change plan you will execute
3. `BUILD_V2_CHANGELOG.md` — the per-edit log you must fill in as you work

## Hard rules

1. **Do NOT touch the cold-agent codepath.** Cold must be byte-identical between V1 and V2. The V1 sweep is our control group.
2. **Add, don't replace.** Add `select_action_with_library()` to `gnn_dqn.py`; do not delete the existing `select_action`. Add `--use-library` to the sweep script; default `False` preserves V1 behaviour.
3. **One commit per file modified** with a message of the form `V2-Bn: <file> — <one-line purpose>`. After every commit, append a filled-in entry to `BUILD_V2_CHANGELOG.md` with the commit hash.
4. **Branch:** all V2 work goes on branch `v2-option-b`. Tag `v1-baseline` exists at the V1 head; never reset main without explicit instruction.
5. **Run tests after each file:** `pytest tests/` must pass continuously. If a test fails, fix it before moving to the next file.

## Implementation order (strict)

Implement in this order, committing after each:

1. `src/qwarm/replay/expert_library.py` (NEW) — see Plan §3.1
2. `tests/test_expert_library.py` (NEW) — see Plan §3.7; tests run NOW, not at the end
3. `src/qwarm/oracles/expert_cache.py` (NEW) — see Plan §3.3
4. `scripts/build_expert_library.py` (NEW) — see Plan §3.4
5. `src/qwarm/agents/gnn_dqn.py` (MODIFY, add method only) — see Plan §3.2
6. `configs/default.yaml` + `configs/small.yaml` (MODIFY, add `library:` section) — see Plan §3.6
7. `scripts/run_multi_seed_warm_vs_cold.py` (MODIFY, add `--use-library` flag) — see Plan §3.5

## Verification gates (run in this order)

After all files are committed, run:

```powershell
# Gate A1 — existing tests
pytest tests/ -v

# Gate A2 — new library tests
pytest tests/test_expert_library.py -v

# Gate A3 — smoke sweep with V2
uv run python scripts/build_expert_library.py --seed 42 --num-pairs 10 --out runs/libraries/seed_42.pt
uv run python scripts/run_multi_seed_warm_vs_cold.py --config configs/small.yaml --use-library --out runs/sweep_v2_smoke.json

# Gate A4-A7 — only if A1-A3 pass
# (these are run by Amir, not Claude Code — Amir owns the long sweeps)
```

## Reporting back

After each commit, post a brief status update with:
- Filename committed
- Commit hash
- Test result (pass/fail)
- Any deviations from the plan + reason

If you hit a blocker, **stop and report** — do not improvise. The whole point of this versioning structure is that every change is traceable.

## Sign-off

Once gates A1-A3 pass, post:

> V2 implementation complete on branch `v2-option-b`.
> Files changed: <list>.
> All 8 changelog entries filled.
> Gates A1-A3 passing.
> Ready for Amir to run the headline V2 sweep (Gate A4-A7).

Then stop. Do not run the headline sweep yourself.

---

## Reference: full file-by-file diff specs

These are reproduced from `BUILD_V2_OPTION_B_PLAN.md` §3 for convenience.

### `src/qwarm/replay/expert_library.py`

```python
"""
ExpertLibrary — persistent, queryable store of expert (state, action, q_target) tuples.
Used at runtime by the warm-start agent to bias Q-values toward known-good demonstrations.
"""
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
import pickle

class ExpertLibrary:
    def __init__(
        self,
        embed_dim: int = 128,
        num_actions: int = 8,            # adapt to env action space
        max_size: int = 5000,
        similarity: str = "cosine",
        device: str = "cuda",
    ):
        self.embed_dim = embed_dim
        self.num_actions = num_actions
        self.max_size = max_size
        self.similarity = similarity
        self.device = device

        self._embeddings: List[torch.Tensor] = []     # each (embed_dim,)
        self._actions: List[int] = []
        self._q_targets: List[float] = []
        self._meta: List[dict] = []

    def add(self, embedding: torch.Tensor, action: int, q_target: float, meta: Optional[dict] = None):
        if len(self._embeddings) >= self.max_size:
            # FIFO eviction
            self._embeddings.pop(0)
            self._actions.pop(0)
            self._q_targets.pop(0)
            self._meta.pop(0)
        self._embeddings.append(embedding.detach().cpu())
        self._actions.append(action)
        self._q_targets.append(float(q_target))
        self._meta.append(meta or {})

    def add_path(self, encoder, env_states, path, q_targets):
        """Bulk-add an expert trajectory."""
        with torch.no_grad():
            for state, action, q in zip(env_states, path, q_targets):
                node_emb = encoder(state.x, state.edge_index)
                self.add(node_emb[state.current_node], action, q, meta={"path_id": id(path)})

    def query(self, state_embedding: torch.Tensor, k: int = 5) -> torch.Tensor:
        """
        Return a (num_actions,) tensor of similarity-weighted expert Q-values.
        If library is empty, returns zeros (graceful degradation to pure-DQN).
        """
        if len(self._embeddings) == 0:
            return torch.zeros(self.num_actions, device=state_embedding.device)

        all_emb = torch.stack(self._embeddings).to(state_embedding.device)
        if self.similarity == "cosine":
            sims = F.cosine_similarity(state_embedding.unsqueeze(0), all_emb, dim=-1)
        elif self.similarity == "dot":
            sims = (all_emb @ state_embedding).squeeze()
        elif self.similarity == "euclidean":
            sims = -torch.norm(all_emb - state_embedding, dim=-1)
        else:
            raise ValueError(f"Unknown similarity: {self.similarity}")

        # top-k
        k_eff = min(k, len(self._embeddings))
        top_sims, top_idx = torch.topk(sims, k_eff)
        weights = F.softmax(top_sims, dim=0)

        q_retrieval = torch.zeros(self.num_actions, device=state_embedding.device)
        for w, idx in zip(weights, top_idx):
            a = self._actions[idx.item()]
            q_retrieval[a] += w * self._q_targets[idx.item()]
        return q_retrieval

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "embed_dim": self.embed_dim,
                "num_actions": self.num_actions,
                "max_size": self.max_size,
                "similarity": self.similarity,
                "embeddings": self._embeddings,
                "actions": self._actions,
                "q_targets": self._q_targets,
                "meta": self._meta,
            }, f)

    @classmethod
    def load(cls, path: str, device: str = "cuda") -> "ExpertLibrary":
        with open(path, "rb") as f:
            d = pickle.load(f)
        lib = cls(
            embed_dim=d["embed_dim"],
            num_actions=d["num_actions"],
            max_size=d["max_size"],
            similarity=d["similarity"],
            device=device,
        )
        lib._embeddings = d["embeddings"]
        lib._actions = d["actions"]
        lib._q_targets = d["q_targets"]
        lib._meta = d["meta"]
        return lib

    def __len__(self) -> int:
        return len(self._embeddings)
```

### Method to add in `gnn_dqn.py`

```python
@torch.no_grad()
def select_action_with_library(self, state, library, lambda_retr: float = 0.5):
    """
    Memory-augmented inference: blend network Q-values with library Q-values.
    Used by the warm-start agent at inference; cold agent still uses select_action.
    """
    node_emb = self.encoder(state.x, state.edge_index)
    current_emb = node_emb[state.current_node]
    Q_network = self.q_head(node_emb, state.action_mask)         # (num_actions,)
    Q_retrieval = library.query(current_emb, k=5)                # (num_actions,)
    Q_final = Q_network + lambda_retr * Q_retrieval
    Q_final[~state.action_mask] = -float("inf")
    return Q_final.argmax().item()
```

### CLI flag for sweep script

```python
parser.add_argument("--use-library", action="store_true",
                    help="Enable Option B memory-augmented inference for the warm agent.")
parser.add_argument("--lambda-retr", type=float, default=0.5)
# ...
if args.use_library:
    library = ExpertLibrary.load(f"runs/libraries/seed_{seed}.pt")
    action = warm_agent.select_action_with_library(state, library, lambda_retr=args.lambda_retr)
else:
    action = warm_agent.select_action(state)
```

That should be everything you need. Begin.
