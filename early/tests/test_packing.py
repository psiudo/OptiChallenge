"""배치 규칙의 통로 보존, 기록된 경로 재현, 정수 배정의 목적함수를 검사한다."""

import importlib.util
import itertools
import json
import unittest
from collections import Counter
from pathlib import Path

from roro import InputError, Problem, solve, validate_solution
from roro.budget import Deadline
from roro.packing import PackingChoice, PackingConstructor

CASES = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))


class PackingTests(unittest.TestCase):
    def test_conflict_rule_leaves_an_early_car_exit_open(self):
        raw = {
            "N": 5,
            "P": 4,
            "E": [[0, 1], [1, 2], [0, 3], [3, 4]],
            "K": [[[0, 1], 1], [[0, 3], 1]],
            "F": 100,
            "LB": 0,
        }
        problem = Problem.from_mapping(raw)
        candidate = PackingConstructor(
            problem, mode="leaf_near", choices=[PackingChoice("conflict")] * 4
        )
        candidate.occupancy[2] = 0
        distances, parents, queue = candidate.empty_bfs(0)
        candidate.pack_leaves(0, [1], distances, parents, queue[1:])
        self.assertEqual(candidate.routes[0], [([0, 3, 4], 1)])
        self.assertEqual(candidate.occupancy[1], -1)

    def test_packing_matches_recorded_development_routes(self):
        """나무·격자·순환 구조의 아홉 입력으로 점수와 동률 처리의 결과를 확인한다."""
        for case in CASES["constructions"]:
            with self.subTest(family=case["family"], rule=case["rule"], noise=case["noise"]):
                problem = Problem.from_mapping(case["problem"])
                candidate = PackingConstructor(
                    problem,
                    mode="leaf_near",
                    relocate=True,
                    seed=7,
                    choices=[PackingChoice(case["rule"], noise=case["noise"])] * 5,
                )
                actual = json.loads(json.dumps(candidate.run()))
                self.assertEqual(actual, [case["solution"], case["objective"]])
                self.assertEqual(
                    validate_solution(problem, candidate.routes).total_cost,
                    candidate.total_cost,
                )

    def test_fixed_trial_search_is_repeatable_and_preserves_cargo(self):
        raw = CASES["search"]
        first = solve(raw, seconds=None, max_trials=25, seed=4)
        second = solve(raw, seconds=None, max_trials=25, seed=4)
        self.assertEqual(first["solution"], second["solution"])
        self.assertEqual(first["trials"], 25)
        self.assertEqual(validate_solution(raw, first["solution"]).total_cost, first["total_cost"])
        with self.assertRaises(InputError):
            solve(raw, strategy="misspelled")


@unittest.skipUnless(importlib.util.find_spec("ortools"), "optional OR-Tools not installed")
class IntegerPackingTests(unittest.TestCase):
    def test_model_optimum_matches_exhaustive_assignment(self):
        from roro.assignment import assign_slots

        raw = {
            "N": 4,
            "P": 3,
            "E": [[0, 1], [1, 2], [0, 3]],
            "K": [[[0, 1], 1], [[0, 2], 1]],
            "F": 10,
            "LB": 0,
        }
        problem = Problem.from_mapping(raw)
        distances, parents = [0, 1, 2, 1], [-1, 0, 1, 0]
        downstream = [Counter(), Counter({1: 1}), Counter(), Counter()]
        optimum = float("inf")
        for values in itertools.product(range(3), repeat=3):
            labels = [0, *values]
            if values.count(1) != 1 or values.count(2) != 1:
                continue
            if labels[1] > labels[2]:
                continue
            cost = sum(
                2 * distances[n] + 20 * sum(q for d, q in downstream[n].items() if d < labels[n])
                for n in (1, 2, 3)
                if labels[n]
            )
            optimum = min(optimum, cost)
        assignment, result = assign_slots(
            problem, [0, 1], distances, parents, [1, 3, 2], downstream, Deadline()
        )
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["objective"], optimum)
        self.assertEqual(Counter(assignment.values()), Counter({1: 1, 2: 1}))

    def test_insufficient_budget_returns_no_assignment(self):
        from roro.assignment import assign_slots

        raw = {"N": 2, "P": 2, "E": [[0, 1]], "K": [[[0, 1], 1]], "F": 10, "LB": 0}
        assignment, result = assign_slots(
            Problem.from_mapping(raw),
            [0],
            [0, 1],
            [-1, 0],
            [1],
            [Counter(), Counter()],
            Deadline(0),
        )
        self.assertIsNone(assignment)
        self.assertEqual(result["status"], "skipped_size_or_time")


if __name__ == "__main__":
    unittest.main()
