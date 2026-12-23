"""다음 하역 차량과 새로 탄 장거리 차량이 출입구를 다투면 빈칸을 공동 배정한다."""

import time

from official_util import check_feasibility
from port_transfers import rearrange
from route_shortcuts import polish
from segment_polish import polish_segments


def competing_departures(raw):
    """만선에서 하역한 빈칸을 채운 뒤, 다음 하역까지 떠나지 않을 차가 있는지 본다."""
    supply = raw["K"]
    ports = [p for p in range(raw["P"]) if any(p in od for od, q in supply)]
    for a, b, c in zip(ports, ports[1:], ports[2:]):
        before = sum(q for (o, d), q in supply if o < a <= d)
        unload = sum(q for (o, d), q in supply if d == a)
        reload = sum(q for (o, d), q in supply if o == b)
        staying = sum(q for (o, d), q in supply if o == b and d > c)
        if (
            before == raw["N"] - 1
            and unload == reload
            and staying
            and not any(o == a or d == b for (o, d), q in supply)
            and any(d == c for (o, d), q in supply)
        ):
            return True
    return False


def solve(raw, deadline, seed):
    use_wave = competing_departures(raw)
    if use_wave:
        from wave_phase import solve as initial

        result = initial(raw, deadline, seed)
    else:
        from original_engine import Ship
        from voyage import solve as initial

        result = initial(raw, deadline, seed, ship_type=Ship)
    initial_cost = result["cost"]

    def consider(plan):
        check = check_feasibility(raw, plan)
        assert check["feasible"]
        cost = check["obj"] + raw["LB"]
        if cost < result["cost"]:
            result.update(cost=cost, solution=plan)

    refined, attempts = polish_segments(raw, result["solution"], deadline - 1.25, seed)
    consider(refined)
    if time.monotonic() < deadline - 1.25:
        consider(rearrange(raw, result["solution"]))
    consider(polish(raw, result["solution"], deadline - 0.65))
    result["trace"].append(
        dict(
            stage="fleet",
            wave=use_wave,
            initial=initial_cost,
            cost=result["cost"],
            segment_costs=attempts,
        )
    )
    return result
