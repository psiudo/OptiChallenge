"""공통 통로의 이득, 실행 가능성, 기존 탐색과의 연결을 확인한다."""

import unittest
from importlib.util import find_spec

from roro import Problem, solve, validate_solution
from roro.construction import Checkpoint
from roro.packing import PackingConstructor
from roro.passage import PassagePolicy, action_menu, graph_state


def shared_hub():
    raw = {
        "N": 10,
        "P": 3,
        "F": 100,
        "LB": 0,
        "E": [
            [0, 1],
            [1, 2],
            [2, 3],
            [0, 4],
            [4, 5],
            [0, 6],
            [6, 7],
            [0, 8],
            [8, 9],
            [3, 5],
            [3, 7],
            [3, 9],
        ],
        "K": [[[0, 2], 4], [[0, 1], 3]],
    }
    problem = Problem.from_mapping(raw)
    prefix = PackingConstructor(problem, relocate=False)
    prefix.checkpoints.append(Checkpoint(tuple(prefix.occupancy), 0))
    prefix.load_one(0, [0, 1, 2, 3], 0)
    for target in (5, 7, 9):
        prefix.load_one(0, [0, target - 1, target], 1)
    for blocker in (4, 6, 8):
        prefix.load_one(0, [0, blocker], 0)
    prefix.checkpoints.append(Checkpoint(tuple(prefix.occupancy), prefix.total_cost))
    return raw, problem, prefix


class PassageTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "GNN 선택 기능은 NumPy가 필요합니다")
    def test_graph_node_labels_do_not_change_scores(self):
        import numpy as np

        _, _, prefix = shared_hub()
        distance, parents, reachable = prefix.empty_bfs(0)
        actions = action_menu(prefix, 1, {5, 7, 9}, distance, parents, reachable)
        state = graph_state(prefix, 1, actions, 0)
        width = 4
        shapes = {
            "input_weight": (width, 14),
            "input_bias": (width,),
            "head_weight": (width, 2 * width + 8),
            "head_bias": (width,),
            "output_weight": (width,),
            "output_bias": (),
        }
        for layer in range(3):
            shapes[f"self_{layer}"] = (width, width)
            shapes[f"bias_{layer}"] = (width,)
            for relation in range(2):
                shapes[f"relation_{layer}_{relation}"] = (width, width)
        rng = np.random.default_rng(11)
        weights = {key: rng.normal(0, 0.1, shape).tolist() for key, shape in shapes.items()}
        policy = PassagePolicy("gnn", weights=weights)
        node_count = len(state["features"])
        renamed = {
            **state,
            "features": list(reversed(state["features"])),
            "edges": [
                [(node_count - 1 - a, node_count - 1 - b) for a, b in edges]
                for edges in state["edges"]
            ],
            "action_nodes": [
                [node_count - 1 - v for v in nodes] for nodes in state["action_nodes"]
            ],
        }
        np.testing.assert_allclose(policy.logits(state), policy.logits(renamed), atol=1e-6)

    def test_one_shared_blocker_replaces_three_private_blockers(self):
        _, problem, prefix = shared_hub()
        old = PackingConstructor(problem, mode="leaf_near", relocate=False)
        old.run(prefix, 1)
        policy = PassagePolicy()
        new = PackingConstructor(problem, mode="leaf_near", relocate=False, passage_policy=policy)
        new.run(prefix, 1)
        self.assertEqual(validate_solution(problem, old.routes).total_cost, 2034)
        self.assertEqual(validate_solution(problem, new.routes).total_cost, 1636)
        self.assertEqual(policy.statistics["shared_choices"], 1)

    def test_frontier_gain_and_graph_indices(self):
        _, problem, prefix = shared_hub()
        distance, parents, reachable = prefix.empty_bfs(0)
        due = {5, 7, 9}
        actions = action_menu(prefix, 1, due, distance, parents, reachable)
        for action in actions:
            opened = set(action.blockers) | due
            queue = [0]
            seen = {0}
            for node in queue:
                for neighbor in problem.adjacency[node]:
                    if neighbor not in seen and (
                        prefix.occupancy[neighbor] == -1 or neighbor in opened
                    ):
                        seen.add(neighbor)
                        queue.append(neighbor)
            self.assertEqual(action.gain, len(seen & due))
        state = graph_state(prefix, 1, actions, 0)
        self.assertEqual(len(state["features"][0]), 14)
        self.assertTrue(
            all(
                0 <= v < len(state["features"])
                for edges in state["edges"]
                for pair in edges
                for v in pair
            )
        )

    def test_full_solver_and_original_portfolio(self):
        raw, problem, _ = shared_hub()
        result = solve(raw, seconds=None, max_trials=20, strategy="passage_rule")
        self.assertEqual(result["trials"], 20)
        self.assertEqual(
            validate_solution(problem, result["solution"]).total_cost, result["total_cost"]
        )


if __name__ == "__main__":
    unittest.main()
