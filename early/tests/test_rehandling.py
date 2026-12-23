"""이동 합치기와 하역 통로 보호의 실행 가능성을 독립적으로 확인한다."""

import unittest

from roro import Problem, solve, validate_solution
from roro.budget import Deadline
from roro.trajectory import compress_trajectories, merge_pair, trace_port


class RehandlingTests(unittest.TestCase):
    def test_solver_compression_replays_and_checks_option(self):
        raw = {"N": 4, "P": 3, "E": [[0, 1], [1, 2], [2, 3]], "K": [[[0, 2], 1]], "F": 10, "LB": 0}
        solution = {0: [([0, 1], 0)], 1: [([1, 2], 0), ([2, 3], 0)], 2: [([3, 2, 1, 0], 0)]}
        result = solve(
            raw, seconds=None, max_trials=0, initial_solution=solution, compress_moves=True
        )
        self.assertEqual(result["compression"]["saving"], 10)
        self.assertEqual(result["total_cost"], 36)
        with self.assertRaises(ValueError):
            solve(raw, compress_moves=1)

    def test_two_internal_moves_become_one(self):
        problem = Problem.from_mapping(
            {"N": 4, "P": 3, "E": [[0, 1], [1, 2], [2, 3]], "K": [[[0, 2], 1]], "F": 10, "LB": 0}
        )
        solution = {0: [([0, 1], 0)], 1: [([1, 2], 0), ([2, 3], 0)], 2: [([3, 2, 1, 0], 0)]}
        before = validate_solution(problem, solution)
        result, stats = compress_trajectories(problem, solution)
        after = validate_solution(problem, result)
        self.assertEqual(before.total_cost - after.total_cost, 10)
        self.assertEqual(stats["saving"], 10)
        self.assertEqual(result[1], [([1, 2, 3], 0)])
        self.assertEqual(len(solution[1]), 2)

    def test_waiting_slot_cannot_block_intervening_traffic(self):
        problem = Problem.from_mapping(
            {
                "N": 5,
                "P": 3,
                "E": [[0, 1], [1, 2], [4, 1], [3, 4], [2, 3]],
                "K": [[[0, 2], 1]] * 3,
                "F": 10,
                "LB": 0,
            }
        )
        initial = [-1, 0, -1, 1, 2]
        routes = [([1, 2], 0), ([4, 1], 2), ([3, 4], 1), ([2, 3], 0)]
        trace = trace_port(initial, routes)
        self.assertIsNone(merge_pair(problem, routes, trace, (0, 3), Deadline()))

    def test_internal_direction_is_preserved(self):
        problem = Problem.from_mapping(
            {"N": 3, "P": 3, "E": [[0, 1], [0, 2]], "K": [[[0, 2], 1]], "F": 10, "LB": 0}
        )
        routes = [([1, 0], 0), ([0, 2], 0)]
        self.assertIsNone(
            merge_pair(problem, routes, trace_port([-1, 0, -1], routes), (0, 1), Deadline())
        )

    def test_deadline_keeps_original_complete_plan(self):
        problem = Problem.from_mapping(
            {"N": 2, "P": 2, "E": [[0, 1]], "K": [[[0, 1], 1]], "F": 10, "LB": 0}
        )
        solution = {0: [([0, 1], 0)], 1: [([1, 0], 0)]}
        result, stats = compress_trajectories(problem, solution, Deadline(0))
        self.assertEqual(result, solution)
        self.assertEqual(stats["saving"], 0)


if __name__ == "__main__":
    unittest.main()
