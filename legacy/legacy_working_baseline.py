"""
Legacy working baseline — the user's prior notebook, saved verbatim.

This is the reference implementation that empirically produced clean warm-start
gains on a synthetic dynamic grid. Treat this file as the frozen, read-only
ground truth for:
  - DynamicGraph (synthetic env)
  - PathfindingEnv (reward + termination)
  - QLearningAgent (tabular RL baseline)
  - incorporate_expert_path (the warm-start mechanism that demonstrably worked)
  - run_dynamic_simulation (per-iteration loop with live expert re-injection)

Do not modify this file. New modules must IMPORT from it or COPY classes
verbatim into clean library modules.

Known bug to fix in the new pipeline (do NOT replicate):
  - get_path_from_agent() returns a path even when the agent did not reach
    the destination. The new evaluator must check `path[-1] == destination`
    and mark non-reaching paths as Blocked with cost = inf.

Known v1 failure mode the v2 build must address:
  - incorporate_expert_path writes Q-values once, then 1500 episodes of
    online TD updates overwrite them (catastrophic forgetting). v2 replaces
    this one-shot mechanism with a persistent ExpertReplayBuffer mixed into
    every gradient batch.
"""

#############################################################################
#                           Imports                                          #
#############################################################################
import random
import heapq
import time
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

# Qiskit imports — optional in v2; numpy fallback is the default
from qiskit import QuantumCircuit, Aer, execute

import torch
import torch.nn as nn
import torch.optim as optim


#############################################################################
#                      Cost Calculation Function                           #
#############################################################################
def calculate_cost(distance,
                   travel_time,
                   quantum_value=0,
                   previous_cost=0,
                   path_length=1,
                   degree=1,
                   node_penalty=0.0,
                   diversity_scale=1.0,
                   congestion_scale=1.0):
    """
    Calculates the step cost for a given edge.
    """
    quantum_scale_factor = 5.0
    step_cost = distance + 0.1 * travel_time + (quantum_scale_factor * quantum_value) + node_penalty

    diversity_penalty = diversity_scale * (path_length * 0.05)
    congestion_penalty = congestion_scale * (degree * 0.1)

    return previous_cost + step_cost + diversity_penalty + congestion_penalty


#############################################################################
#                       Dynamic Graph / Node Simulation                      #
#############################################################################
class DynamicGraph:
    """
    Simulates a dynamic environment with a grid plus random extra edges.
    """
    def __init__(self,
                 grid_width=25,
                 grid_height=25,
                 extra_edges=2,
                 max_distance=30.0,
                 max_time=15.0,
                 deactivate_prob=0.1,
                 node_deactivate_prob=0.05):
        self.deactivate_prob = deactivate_prob
        self.node_deactivate_prob = node_deactivate_prob
        self.grid_width = grid_width
        self.grid_height = grid_height

        # Create node coordinate dictionary
        self.nodes = {}
        node_id = 1
        for r in range(grid_height):
            for c in range(grid_width):
                self.nodes[f"Node_{node_id}"] = {
                    "coords": (float(c), float(r)),
                    "active": True,
                    "node_penalty": 0.0
                }
                node_id += 1

        # Create adjacency list
        self.graph = {node: {} for node in self.nodes}
        self.num_nodes = len(self.nodes)
        self.max_distance = max_distance
        self.max_time = max_time

        # Initialize grid edges and extra random edges
        self._init_grid_edges(extra_edges)

    def _init_grid_edges(self, extra_edges):
        node_list = list(self.nodes.keys())

        # 1) Set grid-based neighbors
        for row in range(self.grid_height):
            for col in range(self.grid_width):
                idx = row * self.grid_width + col
                current = node_list[idx]

                # Right neighbor
                if col < self.grid_width - 1:
                    right = node_list[idx + 1]
                    self._add_edge(current, right)

                # Down neighbor
                if row < self.grid_height - 1:
                    down = node_list[idx + self.grid_width]
                    self._add_edge(current, down)

        # 2) Add random extra edges
        for node in node_list:
            for _ in range(extra_edges):
                neighbor = random.choice(node_list)
                if neighbor != node:
                    self._add_edge(node, neighbor)

    def _add_edge(self, node_a, node_b):
        if node_b not in self.graph[node_a]:
            dist = random.uniform(1.0, self.max_distance)
            tval = random.uniform(1.0, self.max_time)
            self.graph[node_a][node_b] = {"distance": dist, "time": tval, "active": True}
            self.graph[node_b][node_a] = {"distance": dist, "time": tval, "active": True}

    def update_graph(self,
                     factor=0.2,
                     iteration=1,
                     peak_range=(2, 3)):
        for node, edges in self.graph.items():
            for neighbor, details in edges.items():
                if random.random() < self.deactivate_prob:
                    details["active"] = False
                else:
                    details["active"] = True
                    details["distance"] *= random.uniform(1 - factor, 1 + factor)
                    details["time"] *= random.uniform(1 - factor, 1 + factor)
                    if peak_range[0] <= iteration <= peak_range[1]:
                        details["time"] *= 1.5

        for node, info in self.nodes.items():
            if random.random() < self.node_deactivate_prob:
                info["active"] = False
            else:
                info["active"] = True
            info["node_penalty"] = random.uniform(0.0, 5.0)

    def is_edge_active(self, node, neighbor):
        return (self.graph[node][neighbor]['active'] and
                self.nodes[node]["active"] and
                self.nodes[neighbor]["active"])

    def get_node_penalty(self, node):
        return self.nodes[node]["node_penalty"] if self.nodes[node]["active"] else float('inf')


#############################################################################
#                   Quantum A* Implementation                              #
#############################################################################
class QuantumAStar:
    def __init__(self, nodes, adjacency_list):
        self.nodes = nodes
        self.graph = adjacency_list
        self.backend = Aer.get_backend('qasm_simulator')

    def quantum_heuristic(self, current, destination):
        try:
            qc = QuantumCircuit(6, 6)
            current_coords = self.nodes[current]['coords']
            dest_coords = self.nodes[destination]['coords']
            distance = np.hypot(current_coords[0] - dest_coords[0],
                                current_coords[1] - dest_coords[1])

            for i in range(6):
                qc.p(distance / (2 ** i), i)

            qc.measure(range(6), range(6))
            result = execute(qc, self.backend, shots=512).result()
            counts = result.get_counts()
            if not counts:
                return float('inf')

            measured_str = max(counts, key=counts.get)
            heuristic_int = int(measured_str, 2)
            heuristic_val = heuristic_int / 512.0
            return heuristic_val * random.uniform(0.9, 1.1)

        except Exception:
            return float('inf')

    def find_optimized_route(self, source, destination,
                             diversity_scale=1.0, congestion_scale=1.0):
        t0 = time.time()
        queue = [(0, source, [source], 0)]
        visited = set()

        while queue:
            f_cost, current, path, g_cost = heapq.heappop(queue)
            if current in visited:
                continue
            visited.add(current)

            if current == destination:
                t1 = time.time()
                return f_cost, path, (t1 - t0)

            for neighbor, data in self.graph[current].items():
                if not data['active'] or not self.nodes[neighbor]["active"] or not self.nodes[current]["active"]:
                    continue
                if neighbor not in visited:
                    dist = data['distance']
                    t_val = data['time']
                    degree = len(self.graph[neighbor])
                    node_penalty = self.nodes[neighbor]["node_penalty"]

                    new_g_cost = calculate_cost(
                        distance=dist, travel_time=t_val, quantum_value=0,
                        previous_cost=g_cost, path_length=len(path),
                        degree=degree, node_penalty=node_penalty,
                        diversity_scale=diversity_scale,
                        congestion_scale=congestion_scale,
                    )
                    h = self.quantum_heuristic(neighbor, destination)
                    new_f = new_g_cost + h
                    heapq.heappush(queue, (new_f, neighbor, path + [neighbor], new_g_cost))

        t1 = time.time()
        return float('inf'), [], (t1 - t0)


#############################################################################
#                Quantum Modified Dijkstra Implementation                  #
#############################################################################
class QuantumModifiedDijkstra:
    def __init__(self, nodes, adjacency_list):
        self.nodes = nodes
        self.graph = adjacency_list
        self.backend = Aer.get_backend('qasm_simulator')

    def phase_estimation(self, distance, travel_time):
        try:
            qc = QuantumCircuit(6, 6)
            qc.h(range(6))
            composite_metric = distance + 0.1 * travel_time
            for i in range(6):
                qc.p(composite_metric / (2 ** i), i)
            qc.measure(range(6), range(6))
            result = execute(qc, self.backend, shots=512).result()
            counts = result.get_counts()
            if not counts:
                return float('inf')

            measured_str = max(counts, key=counts.get)
            quantum_metric = int(measured_str, 2)
            return quantum_metric / 512.0 * random.uniform(0.9, 1.1)

        except Exception:
            return float('inf')

    def modified_dijkstra(self, source, destination,
                          diversity_scale=1.0, congestion_scale=1.0):
        t0 = time.time()
        queue = [(0, source, [source])]
        visited = set()

        while queue:
            cost_so_far, current, path = heapq.heappop(queue)
            if current == destination:
                t1 = time.time()
                return cost_so_far, path, (t1 - t0)

            if current in visited:
                continue
            visited.add(current)

            for neighbor, details in self.graph[current].items():
                if not details["active"] or not self.nodes[neighbor]["active"] or not self.nodes[current]["active"]:
                    continue
                if neighbor not in visited:
                    dist = details['distance']
                    t_val = details['time']
                    quantum_val = self.phase_estimation(dist, t_val)
                    if quantum_val == float('inf'):
                        continue

                    degree = len(self.graph[neighbor])
                    node_penalty = self.nodes[neighbor]["node_penalty"]
                    new_cost = calculate_cost(
                        distance=dist, travel_time=t_val,
                        quantum_value=quantum_val,
                        previous_cost=cost_so_far, path_length=len(path),
                        degree=degree, node_penalty=node_penalty,
                        diversity_scale=diversity_scale,
                        congestion_scale=congestion_scale,
                    )
                    heapq.heappush(queue, (new_cost, neighbor, path + [neighbor]))

        t1 = time.time()
        return float('inf'), [], (t1 - t0)


#############################################################################
#                   Simulated QAOA Implementation                          #
#############################################################################
class NormalizedSimulatedQAOA:
    def __init__(self, graph, nodes):
        self.graph = graph
        self.nodes = nodes

    def heuristic(self, current, destination):
        current_coords = self.nodes[current]['coords']
        dest_coords = self.nodes[destination]['coords']
        base_dist = np.hypot(current_coords[0] - dest_coords[0],
                             current_coords[1] - dest_coords[1])
        congestion_penalty = len(self.graph[current]) * random.uniform(0.05, 0.1)
        quantum_variability = random.gauss(0, 0.05 * base_dist)

        return (base_dist / 100.0 + congestion_penalty + quantum_variability) * random.uniform(0.9, 1.1)

    def solve(self, source, destination,
              diversity_scale=1.0, congestion_scale=1.0):
        t0 = time.perf_counter()
        visited = set()
        queue = [(0, source, [source])]

        while queue:
            cost_so_far, current, path = heapq.heappop(queue)
            if current in visited:
                continue
            visited.add(current)

            if current == destination:
                t1 = time.perf_counter()
                return cost_so_far, path, (t1 - t0)

            for neighbor, data in self.graph[current].items():
                if not data['active'] or not self.nodes[neighbor]["active"] or not self.nodes[current]["active"]:
                    continue
                if neighbor not in visited:
                    h = self.heuristic(neighbor, destination)
                    for _ in range(3):
                        h *= random.uniform(0.99, 1.01)

                    degree = len(self.graph[neighbor])
                    node_penalty = self.nodes[neighbor]["node_penalty"]
                    new_cost = calculate_cost(
                        distance=data['distance'], travel_time=data['time'],
                        quantum_value=h, previous_cost=cost_so_far,
                        path_length=len(path), degree=degree,
                        node_penalty=node_penalty,
                        diversity_scale=diversity_scale,
                        congestion_scale=congestion_scale,
                    )
                    heapq.heappush(queue, (new_cost, neighbor, path + [neighbor]))

        t1 = time.perf_counter()
        return float('inf'), [], (t1 - t0)


#############################################################################
#                   Classical A* Implementation                            #
#############################################################################
class ClassicalAStar:
    def __init__(self, nodes, graph):
        self.nodes = nodes
        self.graph = graph

    def heuristic(self, current, destination):
        current_coords = self.nodes[current]['coords']
        dest_coords = self.nodes[destination]['coords']
        return np.hypot(current_coords[0] - dest_coords[0], current_coords[1] - dest_coords[1])

    def find_optimized_route(self, source, destination,
                             diversity_scale=1.0, congestion_scale=1.0):
        t0 = time.time()
        queue = [(0, source, [source], 0)]
        visited = set()

        while queue:
            f_cost, current, path, g_cost = heapq.heappop(queue)
            if current in visited:
                continue
            visited.add(current)

            if current == destination:
                t1 = time.time()
                return f_cost, path, (t1 - t0)

            for neighbor, data in self.graph[current].items():
                if not data['active'] or not self.nodes[neighbor]["active"] or not self.nodes[current]["active"]:
                    continue
                if neighbor not in visited:
                    dist = data['distance']
                    t_val = data['time']
                    degree = len(self.graph[neighbor])
                    node_penalty = self.nodes[neighbor]["node_penalty"]

                    new_g_cost = calculate_cost(
                        distance=dist, travel_time=t_val, quantum_value=0,
                        previous_cost=g_cost, path_length=len(path),
                        degree=degree, node_penalty=node_penalty,
                        diversity_scale=diversity_scale,
                        congestion_scale=congestion_scale,
                    )
                    h = self.heuristic(neighbor, destination)
                    new_f = new_g_cost + h
                    heapq.heappush(queue, (new_f, neighbor, path + [neighbor], new_g_cost))

        t1 = time.time()
        return float('inf'), [], (t1 - t0)


#############################################################################
#                 Classical Dijkstra Implementation                        #
#############################################################################
class ClassicalDijkstra:
    def __init__(self, nodes, graph):
        self.nodes = nodes
        self.graph = graph

    def find_optimized_route(self, source, destination,
                             diversity_scale=1.0, congestion_scale=1.0):
        t0 = time.time()
        queue = [(0, source, [source])]
        visited = set()

        while queue:
            cost_so_far, current, path = heapq.heappop(queue)
            if current == destination:
                t1 = time.time()
                return cost_so_far, path, (t1 - t0)
            if current in visited:
                continue
            visited.add(current)

            for neighbor, details in self.graph[current].items():
                if not details["active"] or not self.nodes[neighbor]["active"] or not self.nodes[current]["active"]:
                    continue
                if neighbor not in visited:
                    dist = details['distance']
                    t_val = details['time']
                    degree = len(self.graph[neighbor])
                    node_penalty = self.nodes[neighbor]["node_penalty"]
                    new_cost = calculate_cost(
                        distance=dist, travel_time=t_val, quantum_value=0,
                        previous_cost=cost_so_far, path_length=len(path),
                        degree=degree, node_penalty=node_penalty,
                        diversity_scale=diversity_scale,
                        congestion_scale=congestion_scale,
                    )
                    heapq.heappush(queue, (new_cost, neighbor, path + [neighbor]))
        t1 = time.time()
        return float('inf'), [], (t1 - t0)


#############################################################################
#                      RL Environment & Q-Learning                           #
#############################################################################
class PathfindingEnv:
    """A simple environment for Q-learning with a tabular Q-table."""
    def __init__(self, graph, nodes, source, destination, max_steps=200):
        self.graph = graph
        self.nodes = nodes
        self.source = source
        self.destination = destination
        self.max_steps = max_steps
        self.current_node = None
        self.steps_taken = 0
        self.visited_nodes = set()

    def reset(self):
        self.current_node = self.source
        self.steps_taken = 0
        self.visited_nodes = {self.source}
        return self.current_node

    def step(self, action):
        if action not in self.graph[self.current_node]:
            return self.current_node, -50, True

        edge_data = self.graph[self.current_node][action]
        if not (edge_data["active"] and self.nodes[action]["active"]):
            return self.current_node, -50, True

        if action in self.visited_nodes:
            return self.current_node, -50, True

        dist = edge_data['distance']
        t_val = edge_data['time']
        node_penalty = self.nodes[action]["node_penalty"]
        step_cost = dist + 0.1 * t_val + node_penalty
        reward = -step_cost

        self.current_node = action
        self.steps_taken += 1
        self.visited_nodes.add(action)

        if self.current_node == self.destination:
            reward += 1000.0
            return self.current_node, reward, True

        done = (self.steps_taken >= self.max_steps)
        return self.current_node, reward, done

    def get_valid_actions(self):
        return list(self.graph[self.current_node].keys())


class QLearningAgent:
    """A tabular Q-learning agent."""
    def __init__(self, alpha=0.05, gamma=0.95, epsilon=0.2):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}

    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def set_q_value(self, state, action, value):
        self.q_table[(state, action)] = value

    def choose_action(self, state, valid_actions):
        if random.random() < self.epsilon:
            return random.choice(valid_actions)
        q_vals = [(self.get_q_value(state, a), a) for a in valid_actions]
        return max(q_vals, key=lambda x: x[0])[1]

    def update_q(self, state, action, reward, next_state, next_valid_actions):
        old_q = self.get_q_value(state, action)
        if not next_valid_actions:
            future_q = 0.0
        else:
            future_q = max(self.get_q_value(next_state, a) for a in next_valid_actions)
        new_q = old_q + self.alpha * (reward + self.gamma * future_q - old_q)
        self.set_q_value(state, action, new_q)


def run_episode(env, agent):
    state = env.reset()
    done = False
    path = [state]
    total_reward = 0.0

    while not done:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break

        action = agent.choose_action(state, valid_actions)
        next_state, reward, done = env.step(action)
        total_reward += reward

        next_valid_actions = env.get_valid_actions() if not done else []
        agent.update_q(state, action, reward, next_state, next_valid_actions)

        if next_state != state:
            path.append(next_state)
        state = next_state

    return total_reward, path


def train_qlearning_agent(dyn_graph, source, destination, episodes=3000, agent=None):
    env = PathfindingEnv(dyn_graph.graph, dyn_graph.nodes, source, destination, max_steps=200)
    if agent is None:
        agent = QLearningAgent(alpha=0.05, gamma=0.95, epsilon=0.2)

    for ep in range(episodes):
        run_episode(env, agent)

        if ep % 500 == 0 and agent.epsilon > 0.01:
            agent.epsilon *= 0.99

    return agent


def get_path_from_agent(dyn_graph, agent, source, destination):
    """
    KNOWN BUG (do NOT replicate in the new pipeline):
      Returns whatever path the agent took, even if the final node is
      not `destination`. The new evaluator must check
      `path[-1] == destination` and treat non-reaching paths as Blocked
      with cost = inf.
    """
    env = PathfindingEnv(dyn_graph.graph, dyn_graph.nodes, source, destination, max_steps=300)
    state = env.reset()
    path = [state]

    for _ in range(300):
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break
        best_q = float('-inf')
        best_action = None
        for a in valid_actions:
            q_val = agent.get_q_value(state, a)
            if q_val > best_q:
                best_q = q_val
                best_action = a

        if best_action is None:
            break

        next_state, reward, done = env.step(best_action)
        if next_state != state:
            path.append(next_state)
        state = next_state
        if done:
            break

    return path


#############################################################################
#         Incorporating Expert (Quantum/Dijkstra/QAOA/Classical) Paths      #
#############################################################################
def incorporate_expert_path(dyn_graph, agent, path, gamma=0.95, num_passes=10, expert_weight=2.0):
    """
    Incorporate expert transitions into the Q-table.

    KNOWN v1 FAILURE MODE (the reason the v2 build replaces this with an
    ExpertReplayBuffer):
      One-shot Q-table writes here are overwritten by 1500 episodes of
      online TD updates in train_qlearning_agent. By the time the agent
      is evaluated, the warm-start signal is gone. v2 fixes this by
      mixing expert transitions into every gradient batch instead.
    """
    env = PathfindingEnv(dyn_graph.graph, dyn_graph.nodes, path[0], path[-1], max_steps=9999)

    for _ in range(num_passes):
        for i in range(len(path) - 1):
            s = path[i]
            a = path[i + 1]
            env.current_node = s
            if s not in env.visited_nodes:
                env.visited_nodes.add(s)

            next_state, reward, done = env.step(a)
            if reward == -50:
                continue

            old_q = agent.get_q_value(s, a)
            if not done:
                n_valid = env.get_valid_actions()
                future_q = max(agent.get_q_value(next_state, na) for na in n_valid) if n_valid else 0
            else:
                future_q = 0

            td_error = reward + agent.gamma * future_q - old_q
            new_q = old_q + agent.alpha * expert_weight * td_error
            agent.set_q_value(s, a, new_q)

            if done:
                break
