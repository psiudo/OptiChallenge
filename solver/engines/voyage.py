"""빈 배에서 시작해 항해 하나를 만들고, 엔진마다 다른 마무리를 한다.

reference, replay, segments, detour, pricing 엔진이 이 코드를 함께 쓴다.
"""

import json
import os
import sys
import time
from pathlib import Path


def solve(problem, deadline, seed, ship_type=None, learned=False, shore=False, finish=None):
    """deadline은 time.monotonic()과 같은 기준의 절대 시각이다.

    learned: 학습한 모형이 고른 배치에서 시작한다.
    shore: 정수모형에 넘기기 전에 우회 경로를 최단경로 기준으로 바꾼다.
    finish: 마지막에 더 하는 수정. None, "pricing", "replay", "segments" 중 하나.
    """
    from integer_search import continue_integer
    from official_util import check_feasibility
    from slot_search import improve

    if ship_type is None:
        from port_engine import Ship as ship_type

    started = time.monotonic()
    horizon = max(0.0, deadline - started)
    raw = dict(problem)
    demands = [[o, d, q] for (o, d), q in raw["K"]]
    ship = ship_type(raw["N"], raw["P"], raw["F"], raw["E"], demands)

    # 제한 시간에는 모듈을 읽고 파일을 쓰는 시간도 들어간다. 마지막 몇 초는 반환에 남겨 둔다.
    calendar_end = started + horizon * (2 / 3) - 0.25
    if learned:
        from initial_policy import initialize

        first = initialize(raw, ship, seed, max(0.001, calendar_end - time.monotonic()))
    else:
        first = ship.solve(
            max(0.001, calendar_end - time.monotonic()),
            seed,
            len(demands),
            True,
            [],
            [],
            [],
            -1,
            -1,
            False,
        )
    candidates, trace = [], []

    def keep(name, route):
        """주최 측 검사기를 통과하고 마감 전에 나온 해만 후보에 넣는다."""
        routes = {int(p): moves for p, moves in route.items()}
        audit = check_feasibility(raw, routes)
        valid = bool(audit["feasible"])
        elapsed = time.monotonic()
        cost = int(audit["obj"] + raw["LB"]) if valid else None
        trace.append(dict(stage=name, cost=cost, valid=valid, remaining=deadline - elapsed))
        if valid and elapsed < deadline:
            candidates.append((cost, routes))

    def cheapest():
        return min(candidates, key=lambda x: x[0])

    keep("calendar", first["solution"])
    if not candidates:
        raise ValueError("초기 항해 검산 실패")

    # segments는 뒤에 할 일이 많아 정수모형과 칸 교환을 일찍 끝낸다.
    segments = finish == "segments"
    integer_end = deadline - (min(15.0, horizon * 0.11) if segments else min(8.0, horizon * 0.06))
    basis = candidates[0][1]
    if shore:
        from interval_region import shore_plan

        basis = shore_plan(raw, basis)
    keep("integer", continue_integer(raw, basis, max(0.0, integer_end - time.monotonic()), seed))
    slot_end = deadline - (min(9.0, horizon * 0.07) if segments else 2.5)
    keep("slot_dp", improve(raw, cheapest()[1], seed, slot_end))

    if segments:
        from segment_polish import polish_segments

        refined, attempts = polish_segments(raw, cheapest()[1], deadline - 1.9, seed)
        keep("segment_assignment", refined)
        trace[-1]["attempt_costs"] = attempts
    if finish in ("pricing", "replay", "segments"):
        from port_transfers import rearrange

        keep("same_boundaries", rearrange(raw, cheapest()[1]))
    if finish in ("replay", "segments"):
        from route_shortcuts import polish

        keep("replay", polish(raw, cheapest()[1], deadline - 0.8))
    cost, plan = cheapest()
    return dict(solution=plan, cost=cost, trace=trace, trials=first["trials"])


def run(solver, **options):
    """명령행의 도면을 풀어 결과 파일에 쓴다."""
    source, dest, deadline, seed, _ = sys.argv[1:]
    raw = json.loads(Path(source).read_text())
    result = solver(raw, float(deadline), int(seed), **options)
    Path(dest).write_text(json.dumps(result))


def learned_start():
    """학습한 시작 배치를 쓸 선박인지. solve.py가 선박을 보고 정한다."""
    return os.environ.get("LEARNED_START") == "1"
