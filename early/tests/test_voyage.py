"""전체 항해를 고치는 선택 기능의 경로·그래프·원본 보존을 검사한다."""

import copy
import importlib.util
import json
import unittest
from pathlib import Path

AVAILABLE = all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "numba"))


@unittest.skipUnless(AVAILABLE, "voyage 선택 의존성이 설치되지 않음")
class VoyageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from roro import voyage

        cls.np = np
        cls.voyage = voyage
        cls.raw = {
            "N": 6,
            "P": 4,
            "E": [[0, 1], [1, 2], [0, 3], [3, 4], [4, 5]],
            "K": [[[0, 2], 2], [[1, 3], 2]],
            "F": 100,
            "LB": 0,
        }
        cls.parameters = json.loads(
            (Path(__file__).resolve().parents[1] / "data/voyage_policy.json").read_text(
                encoding="utf-8"
            )
        )["parameters"]
        voyage.prepare_kernel()

    def test_compiled_voyage_passes_independent_replay(self):
        for method in ("random", "causal", "gnn", "no_messages"):
            result = self.voyage._search(
                self.raw,
                seconds=30,
                seed=17,
                method=method,
                parameters=self.parameters if method in ("gnn", "no_messages") else None,
                max_trials=64,
            )
            checked = self.voyage.validate_solution(self.raw, result["solution"])
            self.assertEqual(checked.total_cost, result["cost"])
            self.assertEqual(result["trials"], 64)

    def test_empty_demand_costs_zero(self):
        raw = dict(self.raw, K=[])
        result = self.voyage._search(raw, seconds=30, max_trials=16)
        self.assertEqual(result["cost"], 0)
        self.assertTrue(all(not routes for routes in result["solution"].values()))

    def test_repair_does_not_mutate_input_or_incumbent(self):
        raw = copy.deepcopy(self.raw)
        problem = self.voyage.Problem.from_mapping(raw)
        data = self.voyage.encode(problem)
        state = self.voyage.initial_state(problem, data)
        saved = copy.deepcopy(state)
        for action in range(6):
            candidate = self.voyage.transition(
                problem, data, state, action, 1, 1, self.np.random.default_rng(17)
            )
            self.voyage.finish(problem, data, candidate)
        self.assertEqual(raw, self.raw)
        for original, after in zip(saved, state, strict=True):
            self.np.testing.assert_array_equal(original, after)

    def test_graph_scores_follow_slot_permutation(self):
        problem = self.voyage.Problem.from_mapping(self.raw)
        state = self.voyage.initial_state(problem, self.voyage.encode(problem))
        features, _ = self.voyage.graph_features(problem, state)
        adjacency = self.voyage.graph_matrix(problem)
        policy = self.voyage.NumpyPolicy(self.parameters)
        permutation = self.np.array([0, 3, 5, 2, 1, 4])
        expected = policy.logits(features, adjacency)[:, permutation]
        actual = policy.logits(features[:, permutation], adjacency[permutation][:, permutation])
        self.np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)

    def test_hybrid_preserves_twenty_candidates_and_their_best_plan(self):
        problem = self.voyage.Problem.from_mapping(self.raw)
        original, count = self.voyage.original_portfolio(problem, float("inf"))
        result = self.voyage._search(self.raw, seconds=30, seed=3, hybrid=True, max_trials=36)
        self.assertEqual(count, 20)
        self.assertEqual(result["original_candidates"], 20)
        self.assertLessEqual(result["cost"], original[0])

    def test_invalid_public_arguments_are_rejected(self):
        for kwargs in ({"seconds": float("nan")}, {"seconds": 0}, {"seed": -1}, {"method": "typo"}):
            with self.assertRaises(ValueError):
                self.voyage.solve(self.raw, **kwargs)

    def test_annealing_keeps_the_best_plan(self):
        result = self.voyage._search(
            self.raw,
            seconds=30,
            seed=17,
            method="gnn",
            parameters=self.parameters,
            max_trials=128,
            temperature=0.25,
        )
        costs = [entry[1] for entry in result["history"]]
        self.assertTrue(all(a >= b for a, b in zip(costs, costs[1:], strict=False)))
        self.assertEqual(result["cost"], min(costs))
        checked = self.voyage.validate_solution(self.raw, result["solution"])
        self.assertEqual(checked.total_cost, result["cost"])

    def test_undirected_input_allows_reverse_internal_edges(self):
        directed = self.voyage.Problem.from_mapping(self.raw)
        undirected = self.voyage.Problem.from_mapping(self.raw, internal_edges="undirected")
        old_moves = self.voyage.encode(directed)[1]
        new_moves = self.voyage.encode(undirected)[1]
        self.assertNotIn(1, old_moves[2])
        self.assertIn(1, new_moves[2])
        result = self.voyage._search(
            self.raw,
            seconds=30,
            max_trials=64,
            internal_edges="undirected",
        )
        checked = self.voyage.validate_solution(undirected, result["solution"])
        self.assertEqual(checked.total_cost, result["cost"])


if __name__ == "__main__":
    unittest.main()
