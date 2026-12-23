"""순서를 바꾸거나 묶음을 꺼내도 경로·차량 수·비용이 보존되는지 검사한다."""

import random
import unittest

from roro import Problem, solve, validate_solution
from roro.budget import Deadline
from roro.improvement import RepairAction, RepairPolicy, action_menu, apply_action
from roro.search import restore_candidate


class ImprovementTests(unittest.TestCase):
    def setUp(self):
        self.raw = {
            "N": 9,
            "P": 5,
            "E": [[0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 6], [0, 7], [7, 8]],
            "K": [[[0, 4], 2], [[0, 1], 2], [[1, 3], 2], [[1, 2], 2], [[2, 4], 2]],
            "F": 100,
            "LB": 0,
        }
        result = solve(self.raw, seconds=None, max_trials=20)
        self.base = restore_candidate(Problem.from_mapping(self.raw), result["solution"])

    def test_every_action_replays_and_keeps_original_unchanged(self):
        original = repr(self.base.routes)
        actions, features = action_menu(self.base, random.Random(5))
        self.assertEqual(len(actions), len(features))
        removed = changed = 0
        for action in actions:
            candidate = apply_action(self.base, action, 12, Deadline())
            checked = validate_solution(self.raw, candidate.routes)
            self.assertEqual(checked.total_cost, candidate.total_cost)
            self.assertEqual(
                candidate.routes[0] if action.port else [],
                self.base.routes[0] if action.port else [],
            )
            removed += candidate.removed_count
            changed += candidate.order_changes
        self.assertGreater(removed, 0)
        self.assertGreater(changed, 0)
        self.assertEqual(repr(self.base.routes), original)

    def test_expired_repair_preserves_existing_solution(self):
        original = repr(self.base.routes)
        with self.assertRaises(TimeoutError):
            apply_action(self.base, RepairAction(0, "early", "none"), 0, Deadline(0))
        self.assertEqual(repr(self.base.routes), original)

    def test_ablation_masks_and_uniform_policy(self):
        actions, features = action_menu(self.base, random.Random(0), "order")
        self.assertTrue(all(a.scope == "none" for a in actions))
        probabilities = RepairPolicy().probabilities(features)
        self.assertAlmostEqual(sum(probabilities), 1)
        self.assertTrue(all(abs(p - 1 / len(actions)) < 1e-12 for p in probabilities))
        actions, _ = action_menu(self.base, random.Random(0), "group")
        self.assertTrue(all(a.order == "late" for a in actions))


if __name__ == "__main__":
    unittest.main()
