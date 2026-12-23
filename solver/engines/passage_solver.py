"""빈 배에서 출발해 칸 일정 탐색, 여러 칸 매칭, 실제 경로 수정을 이어 간다."""

import time

USE_ALLOCATION = False
ALLOW_SPLIT = False


def solve(raw, deadline, seed):
    from official_util import check_feasibility
    from port_engine import Ship

    start = time.monotonic()
    horizon = deadline - start
    n = raw["N"]
    demand = [[o, d, q] for (o, d), q in raw["K"]]
    ship = Ship(n, raw["P"], raw["F"], raw["E"], demand)
    trace = []

    def exchange(end, voyage=None):
        slots, marker, parents = (
            ([], [], []) if voyage is None else (voyage["slots"], [-2] * n, [-1] * n)
        )
        return ship.solve(
            max(0.001, end - time.monotonic()),
            seed if voyage is None else seed + 47,
            len(demand),
            True,
            slots,
            marker,
            parents,
            -1,
            -1,
            False,
        )

    def record(name, voyage, **details):
        seen = check_feasibility(raw, voyage["solution"])
        assert seen["feasible"] and seen["obj"] + raw["LB"] == voyage["total_cost"]
        trace.append(
            dict(stage=name, cost=voyage["total_cost"], elapsed=time.monotonic() - start, **details)
        )

    if USE_ALLOCATION:
        from original_engine import Ship as ShortestShip
        from passage_assignment import PassageAssignment

        shortest = ShortestShip(n, raw["P"], raw["F"], raw["E"], demand)
        first = shortest.solve(
            max(0.001, start + (0.52 if ALLOW_SPLIT else 0.59) * horizon - time.monotonic()),
            seed,
            len(demand),
            True,
            [],
            [],
            [],
            -1,
            -1,
            False,
        )
        record("shortest", first)
        split = None
        if ALLOW_SPLIT:
            from port_transfers import rearrange, split_schedule

            split = split_schedule(raw, first, ShortestShip, seed + 157, start + 0.73 * horizon)
        assigned, passes = PassageAssignment(raw).improve(first, ship, start + 0.92 * horizon, seed)
        record("global_allocation", assigned, attempts=passes)
        chosen = assigned
        if ALLOW_SPLIT:
            plans = [chosen["solution"], first["solution"]]
            if split is not None:
                plans.append(split[0])
            for plan in plans:
                for candidate in (plan, rearrange(raw, plan)):
                    seen = check_feasibility(raw, candidate)
                    assert seen["feasible"]
                    cost = seen["obj"] + raw["LB"]
                    if cost < chosen["total_cost"]:
                        chosen = dict(total_cost=cost, solution=candidate)
            record("transfer", chosen, splits=0 if split is None else split[1])
        trials = first["trials"]
    else:
        return matching_finish(raw, ship, seed, deadline, start, horizon, exchange, record, trace)
    result = finish(raw, chosen, seed, deadline, start, trace, trials)
    if ALLOW_SPLIT:
        revised = rearrange(raw, result["solution"])
        seen = check_feasibility(raw, revised)
        assert seen["feasible"]
        cost = seen["obj"] + raw["LB"]
        if cost < result["cost"]:
            result.update(cost=cost, solution=revised)
        trace.append(
            dict(stage="port_sequence", cost=result["cost"], elapsed=time.monotonic() - start)
        )
    return result


def matching_finish(raw, ship, seed, deadline, start, horizon, exchange, record, trace):
    from timetable_matching import TimetableMatching

    first = exchange(start + 0.49 * horizon)
    record("initial", first)
    matching = TimetableMatching(raw, ship, seed)
    matched, info = matching.improve(first, start + 0.58 * horizon, seed)
    record("matching", matched, **info)
    resumed = exchange(start + 0.84 * horizon, matched)
    record("resume", resumed)
    chosen, info = matching.improve(resumed, start + 0.90 * horizon, seed + 1)
    record("matching_again", chosen, **info)
    return finish(raw, chosen, seed, deadline, start, trace, first["trials"] + resumed["trials"])


def finish(raw, chosen, seed, deadline, start, trace, trials):
    from integer_search import continue_integer
    from interval_region import shore_plan
    from official_util import check_feasibility

    # 기존 정수모형은 최단경로 DAG만 표현한다. 우회한 해는 정수모형용 시작점만 변환한다.
    basis = shore_plan(raw, chosen["solution"])
    improved = continue_integer(raw, basis, max(0, deadline - time.monotonic() - 3.2), seed)
    seen = check_feasibility(raw, improved)
    cost, plan = chosen["total_cost"], chosen["solution"]
    if seen["feasible"] and seen["obj"] + raw["LB"] < cost:
        cost, plan = seen["obj"] + raw["LB"], improved
    trace.append(dict(stage="integer", cost=cost, elapsed=time.monotonic() - start))
    return dict(cost=cost, solution=plan, trace=trace, trials=trials)
