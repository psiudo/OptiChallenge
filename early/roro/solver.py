"""입력 검증 → 초기 배치 → 반복 탐색 → 독립 재생 검증을 연결한다."""

import math
import time
from collections.abc import Mapping
from dataclasses import asdict

from .budget import Deadline
from .problem import InputError, Problem, Solution, integer
from .reservation import reservation_seed
from .search import STRATEGIES, search
from .validation import validate_solution


def solve(
    raw: Mapping,
    seconds: float | None = 10.0,
    seed: int = 0,
    *,
    max_trials: int = 100_000,
    use_reservation_seed: bool = True,
    initial_solution: Solution | None = None,
    internal_edges: str = "checker",
    strategy: str = "heuristic",
    policy_path: str | None = None,
    validation_reserve: float | None = None,
    compress_moves: bool = False,
) -> dict:
    """이동 계획과 비용·실행 측정을 반환하고, 잘못된 입력은 예외로 알린다.

    seconds는 입력 해석과 최종 검증을 포함한 시간 목표이며 강제 종료 제한은 아니다.
    None이면 시간 대신 후보 수만 제한하고 예약 초기 배치도 생략한다.
    internal_edges의 checker는 제공 검사기, undirected는 공식 양방향 규칙을 따른다."""
    start = time.monotonic()
    if seconds is not None and (
        type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
    ):
        raise InputError("seconds must be finite and positive, or None")
    integer(seed, "seed")
    integer(max_trials, "max_trials")
    if type(compress_moves) is not bool:
        raise InputError("compress_moves must be a boolean")
    if strategy not in STRATEGIES:
        raise InputError(f"strategy must be one of {STRATEGIES}")
    if max_trials == 0 and initial_solution is None:
        raise InputError("max_trials=0 requires an initial solution")
    problem = Problem.from_mapping(raw, internal_edges=internal_edges)
    # 마지막 독립 검증에 쓸 시간을 남긴다. 큰 계획이나 운영체제 지연은 초과할 수 있다.
    if validation_reserve is not None and (
        type(validation_reserve) not in (int, float)
        or not math.isfinite(validation_reserve)
        or validation_reserve <= 0
        or seconds is None
        or validation_reserve >= seconds
    ):
        raise InputError("validation_reserve must be positive and smaller than seconds")
    reserve = (
        validation_reserve
        if validation_reserve is not None
        else min(0.25, seconds * 0.1)
        if seconds is not None
        else 0
    )
    deadline = Deadline(start + seconds - reserve) if seconds is not None else Deadline()
    initial_plan = "construction"
    if initial_solution is not None:
        initial_plan = "provided"
    elif (
        use_reservation_seed
        and seconds is not None
        and seconds >= 3
        and problem.node_count <= 64
        and problem.port_count <= 6
    ):
        initial_solution = reservation_seed(
            problem, Deadline(min(deadline.end, time.monotonic() + 2.0))
        )
        if initial_solution is not None:
            initial_plan = "reservation"
    # 전체 예산 안에서 이동 합치기에 최대 0.2초를 남긴다. 후보 목록은 줄이지 않는다.
    compression_reserve = (
        min(0.2, deadline.remaining() * 0.05) if compress_moves and seconds is not None else 0
    )
    search_deadline = Deadline(deadline.end - compression_reserve)
    result = search(
        problem,
        deadline=search_deadline,
        seed=seed,
        max_trials=max_trials,
        initial_solution=initial_solution,
        strategy=strategy,
        policy_path=policy_path,
    )
    if compress_moves:
        from .trajectory import compress_trajectories

        compression_start = time.monotonic()
        compressed, statistics = compress_trajectories(problem, result["solution"], deadline)
        result["solution"] = compressed
        result["objective"] -= statistics["saving"]
        result["compression"] = {
            **statistics,
            "seconds": time.monotonic() - compression_start,
            "reserved_seconds": compression_reserve,
        }
    checked = validate_solution(problem, result["solution"])
    if checked.objective != result["objective"]:
        raise RuntimeError("independent replay disagrees with search cost")
    result.update(asdict(checked))
    result.update(
        feasible=True,
        validation="independent_replay",
        internal_edges=internal_edges,
        initial_plan=initial_plan,
        seed=seed,
        max_trials=max_trials,
        requested_seconds=seconds,
        validation_reserve_seconds=reserve,
        elapsed_seconds=time.monotonic() - start,
    )
    return result


def algorithm(problem: Mapping, timelimit: float = 60) -> Solution:
    """대회 형식 진입점. 항구별 (경로, 수요 ID) 목록만 반환한다."""
    return solve(problem, seconds=timelimit)["solution"]
