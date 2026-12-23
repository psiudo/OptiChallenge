"""우회로의 방해 관계와 배치 재사용, 초기 후보 보존을 검사한다."""

import json
import random
import unittest
from pathlib import Path

from roro import Problem, solve
from roro.graph_policy import CachedChooser, make_graph
from roro.improvement import action_menu
from roro.problem import InputError
from roro.search import restore_candidate


class GraphPolicyTests(unittest.TestCase):
    def test_packaged_graph_weights_can_repair_a_complete_plan(self):
        project = Path(__file__).resolve().parents[1]
        raw = json.loads((project / "data/example.json").read_text(encoding="utf-8"))
        result = solve(
            raw,
            seconds=None,
            max_trials=30,
            seed=7,
            strategy="graph_policy",
            policy_path=str(project / "data/graph_policy.json"),
        )
        self.assertTrue(result["feasible"])
        self.assertGreater(result["repair_statistics"]["attempts"], 0)

    def test_validation_reserve_is_inside_the_total_budget(self):
        raw = {"N": 2, "P": 2, "E": [[0, 1]], "K": [[[0, 1], 1]], "F": 100, "LB": 0}
        result = solve(raw, seconds=10, max_trials=1, validation_reserve=1.5)
        self.assertEqual(result["requested_seconds"], 10)
        self.assertEqual(result["validation_reserve_seconds"], 1.5)
        for reserve in (0, -1, 10, float("nan")):
            with self.assertRaises(InputError):
                solve(raw, seconds=10, validation_reserve=reserve)

    def test_bypass_removes_the_blocking_relation(self):
        raw = {
            "N": 4,
            "P": 4,
            "E": [[0, 1], [1, 2], [2, 3]],
            "K": [[[0, 3], 1], [[0, 2], 1]],
            "F": 100,
            "LB": 0,
        }
        occupancy = (-1, 0, 1, -1)
        chain = make_graph(Problem.from_mapping(raw), 1, occupancy)
        raw["E"] = [[0, 1], [1, 2], [0, 3], [3, 2]]
        bypass = make_graph(Problem.from_mapping(raw), 1, occupancy)
        self.assertIn((1, 2), chain["edges"][2])
        self.assertNotIn((1, 2), bypass["edges"][2])
        self.assertIn((0, 3), bypass["edges"][0])
        self.assertIn((1, 4), bypass["edges"][1])

    def test_all_initial_candidates_are_preserved(self):
        raw = {
            "N": 5,
            "P": 4,
            "E": [[0, 1], [1, 2], [0, 3], [3, 4]],
            "K": [[[0, 3], 1], [[0, 1], 1], [[1, 2], 2]],
            "F": 100,
            "LB": 0,
        }
        original = solve(raw, seconds=None, max_trials=20, seed=11)
        modified = solve(raw, seconds=None, max_trials=20, seed=11, strategy="cached_random")
        self.assertEqual(original["solution"], modified["solution"])
        self.assertEqual(original["trials"], modified["trials"])
        base = restore_candidate(Problem.from_mapping(raw), original["solution"])
        chooser = CachedChooser("cached_random", None)
        chooser.choose(base, random.Random(0))
        cached_actions = chooser.actions
        chooser.choose(base, random.Random(1))
        self.assertIs(chooser.actions, cached_actions)
        actions, _ = action_menu(base, random.Random(0), port_limit=None)
        self.assertEqual(actions, cached_actions)
        # 비용이 같아도 다른 후보 객체이면 항구별 상태를 다시 읽어야 한다.
        replacement = restore_candidate(Problem.from_mapping(raw), original["solution"])
        chooser.choose(replacement, random.Random(2))
        self.assertIsNot(chooser.actions, cached_actions)
        self.assertIs(chooser.last_base, replacement)


if __name__ == "__main__":
    unittest.main()
