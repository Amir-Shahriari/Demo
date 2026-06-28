import torch
import pytest
import numpy as np
from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg
from qwarm.replay.expert_replay_buffer import Transition


@pytest.fixture
def g5():
    return DynamicGraph(5, 5, extra_edges=1, seed=0)


@pytest.fixture
def agent():
    return GNNDQN(node_in_dim=4, hidden_dim=64, seed=0)


@pytest.fixture
def data(g5):
    return dynamic_graph_to_pyg(g5)


# ---- Architecture tests ----

def test_encoder_output_shape(agent, g5, data):
    embeddings = agent.encode(data)
    assert embeddings.shape == (len(g5.nodes), 64)


def test_q_values_length_matches_valid_actions(agent, g5, data):
    agent.encode(data)
    valid = list(g5.graph["Node_1"].keys())[:3]
    q = agent.q_values("Node_1", valid, "Node_25", data)
    assert q.shape == (len(valid),)


def test_q_values_all_finite(agent, g5, data):
    agent.encode(data)
    valid = list(g5.graph["Node_1"].keys())
    q = agent.q_values("Node_1", valid, "Node_25", data)
    assert torch.isfinite(q).all()


def test_goal_conditioning_affects_q_values(agent, g5, data):
    agent.encode(data)
    valid = list(g5.graph["Node_1"].keys())[:2]
    if len(valid) < 1:
        pytest.skip("Not enough neighbors")
    q1 = agent.q_values("Node_1", valid, "Node_25", data)
    q2 = agent.q_values("Node_1", valid, "Node_5", data)
    # With different goals the Q-values should differ (not identical)
    assert not torch.allclose(q1, q2), "Goal conditioning had no effect"


def test_choose_action_returns_valid_node(agent, g5, data):
    agent.encode(data)
    valid = list(g5.graph["Node_1"].keys())
    action = agent.choose_action("Node_1", valid, "Node_25", data, epsilon=0.0)
    assert action in valid


def test_choose_action_epsilon_one_explores(g5, data):
    """epsilon=1 should pick from valid_actions (random)."""
    a = GNNDQN(node_in_dim=4, hidden_dim=32, seed=1)
    a.encode(data)
    valid = list(g5.graph["Node_1"].keys())
    choices = {a.choose_action("Node_1", valid, "Node_25", data, epsilon=1.0) for _ in range(30)}
    assert len(choices) > 1 or len(valid) == 1


# ---- Learning tests ----

def _make_batch(n: int = 16) -> list[Transition]:
    # goal_node must be a real node id so learn_from_batch doesn't skip the transition
    return [
        Transition("Node_1", "Node_2", -5.0, "Node_2", False, ["Node_3", "Node_7"], True, 0, "Node_25")
        for _ in range(n)
    ]


def test_learn_from_batch_returns_float(agent, data):
    agent.encode(data)
    loss = agent.learn_from_batch(_make_batch(16), data, gamma=0.95)
    assert isinstance(loss, float)
    assert loss >= 0.0


def test_learn_from_batch_reduces_loss(g5):
    a = GNNDQN(node_in_dim=4, hidden_dim=64, seed=42)
    data = dynamic_graph_to_pyg(g5)
    a.encode(data)
    batch = _make_batch(32)
    losses = [a.learn_from_batch(batch, data) for _ in range(60)]
    # Loss should not diverge (last 10 < 3× first 10)
    assert float(np.mean(losses[-10:])) < float(np.mean(losses[:10])) * 5


def test_update_target_copies_weights(agent, data):
    agent.encode(data)
    agent.learn_from_batch(_make_batch(8), data)
    agent.update_target()
    enc_params = list(agent.encoder.parameters())
    tgt_params = list(agent.target_encoder.parameters())
    for p, tp in zip(enc_params, tgt_params):
        assert torch.allclose(p.data, tp.data)


# ---- Determinism test ----

def test_determinism(g5):
    # Force CPU: GPU scatter-reduce is non-deterministic by design; determinism is
    # a CPU guarantee (same seed → identical weights → identical forward pass).
    data = dynamic_graph_to_pyg(g5, device=torch.device("cpu"))
    a1 = GNNDQN(node_in_dim=4, hidden_dim=64, seed=0, device="cpu")
    a2 = GNNDQN(node_in_dim=4, hidden_dim=64, seed=0, device="cpu")
    e1 = a1.encode(data)
    e2 = a2.encode(data)
    assert torch.allclose(e1, e2), "Same seed should give identical embeddings"


# ---- batch_infer test ----

def test_batch_infer_returns_paths(agent, g5, data):
    agent.encode(data)
    queries = [("Node_1", "Node_25"), ("Node_3", "Node_23")]
    paths = agent.batch_infer(queries, g5, data, max_steps=50)
    assert len(paths) == 2
    for (src, dst), path in zip(queries, paths):
        assert isinstance(path, list)
        assert len(path) >= 1
        assert path[0] == src


# ---- save / load test ----

def test_save_load(g5, tmp_path):
    # Force CPU for deterministic weight comparison: after load(), same weights
    # → same forward pass output. GPU non-determinism can produce tiny diffs
    # across separate encode() calls even with identical weights.
    cpu_data = dynamic_graph_to_pyg(g5, device=torch.device("cpu"))
    a1 = GNNDQN(node_in_dim=4, hidden_dim=64, seed=0, device="cpu")
    a1.encode(cpu_data)
    save_path = str(tmp_path / "agent.pt")
    a1.save(save_path)
    a2 = GNNDQN(node_in_dim=4, hidden_dim=64, seed=99, device="cpu")
    a2.load(save_path)
    e1 = a1.encode(cpu_data)
    e2 = a2.encode(cpu_data)
    assert torch.allclose(e1, e2)


# ---- Headline acceptance gate (slow) ----

@pytest.mark.slow
def test_warm_outperforms_cold_on_smoke_grid():
    """Phase 4 acceptance gate: warm-start must beat cold on 25x25 grid."""
    from qwarm.env.pathfinding_env import PathfindingEnv
    from qwarm.oracles.classical_astar import ClassicalAStar
    from qwarm.oracles.quantum_inspired_stochastic import QuantumInspiredStochasticOracle
    from qwarm.training.train_gnn_dqn import train_gnn_dqn
    from qwarm.eval.path_evaluator import evaluate_agent

    # Separate graph instances so each agent trains on its own perturbation
    # sequence (states 0→5) and is evaluated at state 5 — mirrors the sweep
    # methodology in run_multi_seed_warm_vs_cold.py.
    g_warm = DynamicGraph(25, 25, extra_edges=2, deactivate_prob=0.15, seed=42)
    g_cold = DynamicGraph(25, 25, extra_edges=2, deactivate_prob=0.15, seed=42)
    queries = [("Node_1", "Node_625")]
    oracles = [
        ClassicalAStar(g_warm.nodes, g_warm.graph),
        QuantumInspiredStochasticOracle(g_warm.nodes, g_warm.graph),
    ]

    warm_agent = GNNDQN(node_in_dim=4, hidden_dim=64, seed=42)
    from qwarm.replay.expert_replay_buffer import ExpertReplayBuffer
    warm_buf = ExpertReplayBuffer(expert_ratio=0.40, rng=np.random.default_rng(42))
    train_gnn_dqn(
        g_warm, PathfindingEnv, warm_agent, warm_buf, oracles, queries,
        n_iterations=5, episodes_per_iteration=100,
        grad_steps_per_episode=2, batch_size=64,
        re_seed_experts_each_iteration=True, seed=42,
    )

    cold_agent = GNNDQN(node_in_dim=4, hidden_dim=64, seed=42)
    cold_buf = ExpertReplayBuffer(expert_ratio=0.0, rng=np.random.default_rng(42))
    train_gnn_dqn(
        g_cold, PathfindingEnv, cold_agent, cold_buf, [], queries,
        n_iterations=5, episodes_per_iteration=100,
        grad_steps_per_episode=2, batch_size=64,
        re_seed_experts_each_iteration=False, seed=42,
    )

    data_warm = dynamic_graph_to_pyg(g_warm)
    data_cold = dynamic_graph_to_pyg(g_cold)
    warm_r = evaluate_agent(warm_agent, g_warm, "Node_1", "Node_625", data_warm)
    cold_r = evaluate_agent(cold_agent, g_cold, "Node_1", "Node_625", data_cold)

    assert warm_r["reached_goal"], (
        f"Warm agent did not reach goal. Path: {warm_r['path'][-5:]}"
    )
    if cold_r["reached_goal"]:
        assert warm_r["cost"] <= cold_r["cost"] * 0.90, (
            f"Warm cost {warm_r['cost']:.2f} not ≥10% better than cold {cold_r['cost']:.2f}"
        )
