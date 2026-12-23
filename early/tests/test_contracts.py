"""잘못된 입력, 차량 보존, 시간·후보 수 제한, 경로 재현성을 검사한다."""

import copy
import json
import math
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from roro import InputError, Problem, SolutionError, solve, validate_solution
from roro.budget import Deadline
from roro.construction import MODES, Constructor
from roro.reservation import reservation_seed
from roro.search import search

ROOT = Path(__file__).resolve().parents[1]
TINY = {"N": 3, "P": 3, "E": [[0, 1], [1, 2]], "K": [[[0, 2], 1]], "F": 10, "LB": 22}
VALID = {0: [([0, 1], 0)], 1: [], 2: [([1, 0], 0)]}


class InputTests(unittest.TestCase):
    def test_valid_and_empty_demands(self):
        self.assertEqual(Problem.from_mapping(TINY).gate_distances, (0, 1, 2))
        result = solve({**TINY, "K": [], "LB": 0}, seconds=None, max_trials=1)
        self.assertEqual(result["total_cost"], 0)

    def test_malformed_problem(self):
        changes = [
            {"N": True},
            {"P": 1},
            {"F": -1},
            {"LB": 1.1},
            {"E": [[0, 1]]},
            {"E": [[0, 0]]},
            {"E": [[0, 1], [0, 1]]},
            {"E": [[0, 9]]},
            {"E": "bad"},
            {"K": [[[2, 0], 1]]},
            {"K": [[[0, 2], 3]]},
            {"K": [[[0, 2], True]]},
            {"K": [[[0, 2], 0]]},
            {"K": [[0, 1, 2]]},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(InputError):
                Problem.from_mapping({**TINY, **change})
        for raw in [None, {}, []]:
            with self.subTest(raw=raw), self.assertRaises(InputError):
                Problem.from_mapping(raw)

    def test_invalid_options(self):
        for seconds in [0, -1, math.nan, math.inf, True, "10"]:
            with self.subTest(seconds=seconds), self.assertRaises(InputError):
                solve(TINY, seconds=seconds)
        for options in [
            {"max_trials": -1},
            {"max_trials": True},
            {"max_trials": 0},
            {"seed": -1},
            {"internal_edges": "typo"},
        ]:
            with self.subTest(options=options), self.assertRaises(InputError):
                solve(TINY, **options)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(InputError):
            Constructor(Problem.from_mapping(TINY), mode="deeep")


class ReplayTests(unittest.TestCase):
    def test_cost_and_json_round_trip(self):
        check = validate_solution(TINY, json.loads(json.dumps(VALID)))
        self.assertEqual((check.total_cost, check.objective, check.route_count), (22, 0, 2))

    def test_bad_solutions(self):
        cases = [
            {},
            {0: [], 1: [], 2: []},
            {**VALID, 3: []},
            {**VALID, "0": []},
            {**VALID, 0: [([0, 1], True)]},
            {**VALID, 0: [([0, 9], 0)]},
            {**VALID, 0: [([0, 1, 0, 1], 0)]},
            {**VALID, 0: [([0, 2], 0)]},
            {**VALID, 0: [([0, 1], 0), ([0, 2], 0)]},
            {0: [([0, 1], 0)], 1: [([1, 0], 0)], 2: []},
        ]
        for solution in cases:
            with self.subTest(solution=solution), self.assertRaises(SolutionError):
                validate_solution(TINY, solution)

    def test_cargo_identity_even_for_equal_od_pairs(self):
        raw = {**TINY, "E": [[0, 1], [0, 2]], "K": [[[0, 2], 1], [[0, 2], 1]]}
        solution = {0: [([0, 1], 0), ([0, 2], 1)], 1: [], 2: [([1, 0], 1), ([2, 0], 0)]}
        with self.assertRaisesRegex(SolutionError, "different cargo"):
            validate_solution(raw, solution)

    def test_explicit_edge_semantics(self):
        solution = {0: [([0, 1, 2], 0)], 1: [([2, 1], 0)], 2: [([1, 0], 0)]}
        with self.assertRaisesRegex(SolutionError, "directed"):
            validate_solution(TINY, solution)
        official = Problem.from_mapping(TINY, internal_edges="undirected")
        self.assertEqual(validate_solution(official, solution).total_cost, 34)

    def test_validation_survives_optimized_python(self):
        code = (
            "from roro import validate_solution, SolutionError\n"
            f"try: validate_solution({TINY!r}, {{0: [], 1: [], 2: []}})\n"
            "except SolutionError: print('rejected')\n"
            "else: raise SystemExit('accepted invalid solution')\n"
        )
        run = subprocess.run(
            [sys.executable, "-O", "-B", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("rejected", run.stdout)


class SearchTests(unittest.TestCase):
    def test_targeted_dijkstra_matches_full_search_with_ties_and_blockers(self):
        raw = {
            "N": 7,
            "P": 4,
            "E": [
                [0, 1],
                [0, 2],
                [1, 3],
                [2, 3],
                [1, 4],
                [2, 5],
                [3, 6],
                [4, 6],
                [5, 6],
            ],
            "K": [[[0, 1], 1], [[0, 3], 1]],
            "F": 10,
            "LB": 0,
        }
        for seed in range(20):
            candidate = Constructor(Problem.from_mapping(raw), seed=seed)
            rng = random.Random(seed)
            candidate.occupancy[1:] = [rng.choice([-1, 0, 1]) for _ in range(6)]
            targets = set(rng.sample(range(1, 7), 3))
            full_distances, full_parents = candidate.weighted_paths(1)
            short_distances, short_parents = candidate.weighted_paths(1, targets)
            target = min(targets, key=lambda node: (full_distances[node], node))
            short_target = min(targets, key=lambda node: (short_distances[node], node))
            self.assertEqual(short_target, target)
            self.assertEqual(short_distances[target], full_distances[target])
            self.assertEqual(
                candidate.path_to(short_parents, target),
                candidate.path_to(full_parents, target),
            )

    def test_reservation_failure_falls_back(self):
        """예약 배치 실패가 일반 구성기의 실행을 막지 않아야 한다."""
        with patch("roro.solver.reservation_seed", return_value=None):
            result = solve(TINY, seconds=3, max_trials=1)
        self.assertEqual(result["initial_plan"], "construction")
        self.assertTrue(result["feasible"])

    def test_trial_cap_includes_first_portfolio(self):
        for trials in [1, 2, 8, 16, 24]:
            with self.subTest(trials=trials):
                result = solve(TINY, seconds=None, max_trials=trials)
                self.assertEqual(result["trials"], trials)

    def test_reservation_matches_recorded_plans(self):
        """작은 두 문제의 예약 배치가 검증해 둔 경로·비용을 유지해야 한다."""
        cases = json.loads((ROOT / "tests/cases.json").read_text(encoding="utf-8"))
        for case in cases["reservations"]:
            problem = Problem.from_mapping(case["problem"])
            solution = reservation_seed(problem, Deadline())
            self.assertEqual(json.loads(json.dumps(solution)), case["solution"])
            self.assertEqual(validate_solution(problem, solution).total_cost, case["cost"])

    def test_reservation_stops_at_deadline(self):
        self.assertIsNone(reservation_seed(Problem.from_mapping(TINY), Deadline(0)))

    def test_initial_solution_zero_trials_and_expired_deadline(self):
        result = search(
            Problem.from_mapping(TINY),
            deadline=Deadline(0),
            max_trials=0,
            initial_solution=VALID,
        )
        self.assertEqual(result["solution"], VALID)
        self.assertEqual(result["objective"], 0)

    def test_expired_deadline_without_seed(self):
        with self.assertRaises(TimeoutError):
            search(Problem.from_mapping(TINY), deadline=Deadline(0))

    def test_leaf_packing_checks_deadline(self):
        candidate = Constructor(Problem.from_mapping(TINY), mode="leaf_near")
        distances, parents, queue = candidate.empty_bfs(0)
        candidate.deadline = Deadline(time.monotonic() - 1)
        with self.assertRaises(TimeoutError):
            candidate.pack_leaves(0, [0], distances, parents, queue[1:])
        self.assertEqual(candidate.total_cost, 0)

    def test_same_seed_and_count_repeat_without_input_mutation(self):
        raw = json.loads((ROOT / "data/example.json").read_text())
        before = copy.deepcopy(raw)
        left = solve(raw, seconds=None, seed=7, max_trials=40)
        right = solve(raw, seconds=None, seed=7, max_trials=40)
        self.assertEqual(left["solution"], right["solution"])
        self.assertEqual(left["objective"], right["objective"])
        self.assertEqual(raw, before)
        objectives = [row["objective"] for row in left["history"]]
        self.assertTrue(all(a > b for a, b in zip(objectives, objectives[1:], strict=False)))

    def test_small_graph_families_conserve_every_cargo(self):
        for seed in range(12):
            rng = random.Random(seed)
            edges = [[rng.randrange(node), node] for node in range(1, 12)]
            if seed % 2:
                edges += [edge for edge in [[0, 11], [1, 10]] if edge not in edges]
            raw = {
                "N": 12,
                "P": 4,
                "E": edges,
                "F": seed * 10,
                "LB": 0,
                "K": [[[0, 2], 4], [[0, 3], 2], [[1, 2], 2], [[2, 3], 5]],
            }
            problem = Problem.from_mapping(raw)
            for mode in MODES:
                with self.subTest(seed=seed, mode=mode):
                    solution, objective = Constructor(problem, mode=mode, relocate=True).run()
                    self.assertEqual(validate_solution(problem, solution).objective, objective)


class CliTests(unittest.TestCase):
    def test_success_and_invalid_input_exit_code(self):
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="test_cli_") as folder:
            output = Path(folder) / "nested/result.json"
            good = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-B",
                    "-m",
                    "roro",
                    "data/example.json",
                    "--trials",
                    "2",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertTrue(json.loads(output.read_text())["feasible"])
            bad = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "roro",
                    "data/example.json",
                    "--seconds",
                    "nan",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertNotIn("Traceback", bad.stderr)


if __name__ == "__main__":
    unittest.main()
