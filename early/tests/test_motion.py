"""협동 이동과 항구 경계의 의미를 작은 문제의 알려진 정답으로 확인한다."""

import time
import unittest

from roro.budget import Deadline
from roro.motion import repair_window, trace_voyage
from roro.problem import Problem
from roro.search import search
from roro.trajectory import compress_trajectories
from roro.validation import validate_solution


class MotionTests(unittest.TestCase):
    def test_suffix_budget_does_not_cut_the_initial_twenty(self):
        problem = Problem.from_mapping(
            {"N": 3, "P": 2, "E": [[0, 1], [1, 2]], "K": [[[0, 1], 1]], "F": 100, "LB": 0}
        )
        original = search(problem, max_trials=20)
        limited = search(problem, max_trials=100, suffix_deadline=Deadline(time.monotonic() - 1))
        self.assertEqual(limited["trials"], 20)
        self.assertEqual(original["solution"], limited["solution"])
        self.assertEqual(original["objective"], limited["objective"])

    def test_gate_exit_and_reentry_are_two_charged_moves(self):
        problem = Problem.from_mapping(
            {"N": 3, "P": 3, "E": [[0, 1], [0, 2]], "K": [[[0, 2], 1]], "F": 100, "LB": 0},
            internal_edges="undirected",
        )
        solution = {0: [([0, 1], 0)], 1: [([1, 0], 0), ([0, 2], 0)], 2: [([2, 0], 0)]}
        for routing in ("paths", "edges"):
            with self.subTest(routing=routing):
                result = repair_window(problem, solution, (0,), 1, 1, seconds=2, routing=routing)
                self.assertEqual(result["saving"], 0)

    def test_identical_demand_cars_need_not_restore_artificial_identities(self):
        problem = Problem.from_mapping(
            {
                "N": 4,
                "P": 3,
                "E": [[0, 1], [1, 2], [2, 3], [3, 1]],
                "K": [[[0, 2], 2]],
                "F": 100,
                "LB": 0,
            },
            internal_edges="undirected",
        )
        solution = {
            0: [([0, 1, 2], 0), ([0, 1], 0)],
            1: [([2, 3], 0), ([1, 2], 0), ([3, 1], 0)],
            2: [([1, 0], 0), ([2, 1, 0], 0)],
        }
        fixed = repair_window(
            problem, solution, (0, 1), 1, 1, seconds=2, buffer_limit=None, interchangeable=False
        )
        anonymous = repair_window(
            problem, solution, (0, 1), 1, 1, seconds=2, buffer_limit=None, interchangeable=True
        )
        self.assertEqual(fixed["saving"], 0)
        self.assertEqual(anonymous["saving"], 303)
        self.assertEqual(anonymous["solution"][1], [])
        validate_solution(problem, anonymous["solution"])
        edge = repair_window(problem, solution, (0, 1), 1, 1, seconds=2, routing="edges")
        self.assertEqual(edge["saving"], 303)

    def test_two_vehicles_need_a_joint_buffer_move(self):
        problem = Problem.from_mapping(
            {
                "N": 4,
                "P": 3,
                "E": [[0, 1], [1, 2], [2, 3], [3, 1]],
                "K": [[[0, 2], 1], [[0, 2], 1]],
                "F": 100,
                "LB": 0,
            },
            internal_edges="undirected",
        )
        solution = {
            0: [([0, 1, 2], 1), ([0, 1], 0)],
            1: [([1, 0], 0), ([2, 1, 0], 1), ([0, 1, 2], 0), ([0, 1], 1)],
            2: [([1, 0], 1), ([2, 1, 0], 0)],
        }
        old, _ = compress_trajectories(problem, solution, Deadline())
        self.assertEqual(validate_solution(problem, old).total_cost, 812)
        result = repair_window(problem, solution, (0, 1), 1, 1, seconds=2, buffer_limit=None)
        self.assertEqual(result["status"], "IMPROVED")
        self.assertEqual(result["saving"], 103)
        self.assertEqual(result["total_cost"], 709)
        self.assertEqual(result["solution"][0], solution[0])
        self.assertEqual(result["solution"][2], solution[2])
        edge = repair_window(problem, solution, (0, 1), 1, 1, seconds=2, routing="edges")
        self.assertEqual(edge["total_cost"], 709)

    def test_two_ports_can_avoid_a_round_trip(self):
        problem = Problem.from_mapping(
            {
                "N": 3,
                "P": 4,
                "E": [[0, 1], [1, 2]],
                "K": [[[0, 3], 1]],
                "F": 100,
                "LB": 0,
            },
            internal_edges="undirected",
        )
        solution = {0: [([0, 1], 0)], 1: [([1, 2], 0)], 2: [([2, 1], 0)], 3: [([1, 0], 0)]}
        single = repair_window(problem, solution, (0,), 1, 1, seconds=2)
        self.assertEqual(single["saving"], 0)
        result = repair_window(problem, solution, (0,), 1, 2, seconds=2)
        self.assertEqual(result["saving"], 202)
        self.assertEqual(result["solution"][1], [])
        self.assertEqual(result["solution"][2], [])
        self.assertEqual(result["total_cost"], 202)
        edge = repair_window(problem, solution, (0,), 1, 2, seconds=2, routing="edges")
        self.assertEqual(edge["total_cost"], 202)

    def test_vehicle_cannot_wait_on_shore_across_a_port(self):
        problem = Problem.from_mapping(
            {
                "N": 2,
                "P": 4,
                "E": [[0, 1]],
                "K": [[[1, 2], 1]],
                "F": 100,
                "LB": 0,
            }
        )
        solution = {0: [], 1: [([0, 1], 0)], 2: [([1, 0], 0)], 3: []}
        result = repair_window(problem, solution, (0,), 0, 2, seconds=2)
        self.assertEqual(result["saving"], 0)

    def test_expired_budget_cannot_return_an_unchecked_plan(self):
        problem = Problem.from_mapping(
            {"N": 2, "P": 2, "E": [[0, 1]], "K": [[[0, 1], 1]], "F": 100, "LB": 0}
        )
        solution = {0: [([0, 1], 0)], 1: [([1, 0], 0)]}
        result = repair_window(problem, solution, (0,), 0, 1, seconds=1e-9)
        self.assertEqual(result["status"], "TIME_LIMIT")
        self.assertNotIn("solution", result)
        with self.assertRaisesRegex(ValueError, "at most four"):
            repair_window(problem, solution, (0, 1, 2, 3, 4), 0, 1, seconds=1e-9)

    def test_trace_preserves_vehicle_identity(self):
        problem = Problem.from_mapping(
            {"N": 3, "P": 3, "E": [[0, 1], [1, 2]], "K": [[[0, 2], 1]], "F": 100, "LB": 0},
            internal_edges="undirected",
        )
        solution = {0: [([0, 1], 0)], 1: [([1, 2], 0)], 2: [([2, 1, 0], 0)]}
        trace = trace_voyage(problem, solution)
        self.assertEqual(trace.arrivals, ((0,), (1,), (2,)))
        self.assertEqual(trace.departures, ((1,), (2,), (-2,)))
        self.assertTrue(all(move.vehicle == 0 for port in trace.moves for move in port))


if __name__ == "__main__":
    unittest.main()
