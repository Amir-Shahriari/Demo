"""Quick sanity rollout: load 25x25 checkpoints, run warm vs cold on training query."""
import heapq, json, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

import torch
from qwarm.agents.gnn_dqn import GNNDQN
from qwarm.env.dynamic_graph import DynamicGraph
from qwarm.env.pyg_adapter import dynamic_graph_to_pyg


def load_agent(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    agent = GNNDQN(node_in_dim=ck["node_in_dim"], hidden_dim=ck["hidden_dim"],
                   device=device, seed=0)
    agent._encoder_raw.load_state_dict(ck["encoder_raw_state_dict"])
    agent._q_head_raw.load_state_dict(ck["q_head_state_dict"])
    agent.update_target()
    agent._encoder_raw.eval()
    agent._q_head_raw.eval()
    return agent


def rebuild_eval_graph(entry):
    grid = entry["grid"]
    n_iters = entry["train"]["n_iterations"]
    g = DynamicGraph(
        grid_width=grid["grid_width"],
        grid_height=grid["grid_height"],
        extra_edges=grid.get("extra_edges", 2),
        deactivate_prob=grid.get("deactivate_prob", 0.15),
        node_deactivate_prob=grid.get("node_deactivate_prob", 0.05),
        seed=entry["grid_seed"],
    )
    for i in range(1, n_iters + 1):
        g.update_graph(iteration=i)
    return g


def rollout(agent, g, src, dst, max_steps=300):
    data = dynamic_graph_to_pyg(g, device=agent.device)
    agent.encode(data)
    path = [src]
    visited = {src}
    current = src
    cost = 0.0
    t0 = time.perf_counter()
    for _ in range(max_steps):
        valid = [
            nb for nb, d in g.graph[current].items()
            if d["active"] and g.nodes[nb]["active"] and nb not in visited
        ]
        if not valid:
            break
        action = agent.choose_action(current, valid, dst, data, epsilon=0.0)
        edge = g.graph[current][action]
        cost += edge["distance"] + 0.1 * edge["time"] + g.nodes[action]["node_penalty"]
        path.append(action)
        visited.add(action)
        current = action
        if current == dst:
            break
    ms = (time.perf_counter() - t0) * 1000
    reached = path[-1] == dst
    return {
        "reached": reached,
        "cost": cost if reached else float("inf"),
        "steps": len(path) - 1,
        "ms": ms,
    }


def dijkstra(g, src, dst):
    q = [(0.0, src)]
    best = {src: 0.0}
    vis: set = set()
    while q:
        c, node = heapq.heappop(q)
        if node in vis:
            continue
        vis.add(node)
        if node == dst:
            return c
        for nb, edge in g.graph[node].items():
            if not edge["active"] or not g.nodes[nb]["active"]:
                continue
            nc = c + edge["distance"] + 0.1 * edge["time"] + g.nodes[nb]["node_penalty"]
            if nc < best.get(nb, 1e18):
                best[nb] = nc
                heapq.heappush(q, (nc, nb))
    return float("inf")


def main():
    device = torch.device("cuda:0")
    print(f"Device: {device}  GPU: {torch.cuda.get_device_name(device)}")

    root = pathlib.Path(__file__).parent.parent
    with open(root / "demo_agents" / "manifest.json") as fh:
        manifest = json.load(fh)

    entry = manifest["25x25"]
    src, dst = entry["source"], entry["destination"]
    print(f"Query  : {src} -> {dst}")
    print(f"grid_seed = {entry['grid_seed']}  n_iters = {entry['train']['n_iterations']}")

    warm_agent = load_agent(str(root / "demo_agents" / entry["warm"]), device)
    cold_agent = load_agent(str(root / "demo_agents" / entry["cold"]), device)
    print("Checkpoints loaded OK (no key errors)")

    g = rebuild_eval_graph(entry)
    print(f"Graph rebuilt: {g.num_nodes} nodes")

    dij = dijkstra(g, src, dst)
    warm_r = rollout(warm_agent, g, src, dst)
    cold_r = rollout(cold_agent, g, src, dst)

    print()
    print(f"Dijkstra optimal : {dij:.2f}")
    print()
    reached_str = lambda r: "YES" if r["reached"] else "NO (did not reach)"
    ratio_str = lambda r: f"{r['cost']/dij:.2f}x" if r["reached"] and dij > 0 else "N/A"

    print(f"WARM  reached={reached_str(warm_r)}  "
          f"cost={warm_r['cost']:.2f}  "
          f"cost_ratio={ratio_str(warm_r)}  "
          f"steps={warm_r['steps']}  "
          f"latency={warm_r['ms']:.1f}ms")
    cold_cost_str = f"{cold_r['cost']:.2f}" if cold_r["reached"] else "inf"
    print(f"COLD  reached={reached_str(cold_r)}  "
          f"cost={cold_cost_str}  "
          f"steps={cold_r['steps']}  "
          f"latency={cold_r['ms']:.1f}ms")


if __name__ == "__main__":
    main()
