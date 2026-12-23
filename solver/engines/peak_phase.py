"""통과 차량이 가장 많은 항구에서 필요한 빈칸을 먼저 이어 놓고 항해 전체를 구성한다."""

import random
import time
from collections import defaultdict

from official_util import check_feasibility
from passage_assignment import PassageAssignment
from port_transfers import rearrange


def connected_prefix(space, depth, rng, turn):
    inside = {0}
    order = []
    frontier = set(space.graph[0])
    noise = {v: rng.random() for v in range(space.n)}
    while frontier:
        v = min(frontier, key=lambda u: depth[u] + noise[u] * (turn % 4) * 1.7)
        frontier.remove(v)
        order.append(v)
        inside.add(v)
        frontier.update(u for u in space.graph[v] if u not in inside and depth[u] == depth[v] + 1)
    return order


def proposal(space, depth, trees, ranked, seed, turn, end):
    rng = random.Random(seed + turn * 7919)
    order = connected_prefix(space, depth, rng, turn)
    keep_count = (4, 2, 3, 1, 5)[turn % 5]
    peaks = [(p, k) for k, p in ranked[:keep_count]]
    closed = [0] * space.n
    outside = [0] * space.n
    for p, k in peaks:
        reserved = set(order[:k])
        for v in range(1, space.n):
            if v in reserved:
                closed[v] |= 1 << p
            else:
                outside[v] |= 1 << p
    prices = defaultdict(list)
    for v in range(1, space.n):
        fees = []
        for (o, d), q in space.demand:
            staying = (1 << d) - (1 << (o + 1))
            ends = (1 << o) | (1 << d)
            if staying & closed[v] or ends & outside[v]:
                fees.append(-1)
                continue
            loss = 2 * depth[v]
            if turn % 3:
                loss += sum(space.fixed // 2 for p in range(o + 1, d) if v in trees[p][0])
                loss += sum(space.fixed // 4 for p in (o, d) if v not in trees[p][2])
            fees.append(loss)
        prices[tuple(fees)].append(v)
    classes = list(prices.items())
    values, status = space.linear(classes, end)
    if values is None:
        return None
    return space.color(classes, values), closed, outside, peaks


def solve(raw, deadline, seed):
    from original_engine import Ship
    from passage_solver import finish
    from peak_engine import Ship as LockedShip

    n = raw["N"]
    supply = [[o, d, q] for (o, d), q in raw["K"]]
    start = time.monotonic()
    budget = deadline - start
    ship = Ship(n, raw["P"], raw["F"], raw["E"], supply)
    locked = LockedShip(n, raw["P"], raw["F"], raw["E"], supply)
    space = PassageAssignment(raw)
    initial = ship.solve(
        max(0.001, start + 0.13 * budget - time.monotonic()),
        seed,
        len(supply),
        True,
        [],
        [],
        [],
        -1,
        -1,
        False,
    )
    depth = {0: 0}
    order = [0]
    for v in order:
        for u in space.graph[v]:
            if u not in depth:
                depth[u] = depth[v] + 1
                order.append(u)
    trees = space.passages(initial, random.Random(seed), 0)
    ranked = sorted(
        (n - 1 - sum(q for o, d, q in supply if o < p < d), p)
        for p in range(1, raw["P"] - 1)
        if any(p in (o, d) for o, d, q in supply)
    )
    ranked = [v for v in ranked if 0 < v[0] <= max(7, (n - 1) * 0.29)]
    best = initial
    start_choice = None
    tries = []
    marker = [-2] * n
    dummy = [-1] * n
    turn = 0
    while ranked and time.monotonic() < start + 0.24 * budget - 0.45 and turn < 10:
        item = proposal(
            space,
            depth,
            trees,
            ranked,
            seed,
            turn,
            min(start + 0.24 * budget, time.monotonic() + 2.1),
        )
        turn += 1
        if item is None:
            continue
        slots, closed, outside, peaks = item
        res = ship.solve(0.0, seed, len(supply), True, slots, marker, dummy, -1, 0, False)
        key = res["total_cost"]
        tries.append(dict(peaks=peaks, cost=key))
        if start_choice is None or key < start_choice[0]:
            start_choice = (key, slots, closed, outside, peaks)
        if key < best["total_cost"]:
            best = res
    if start_choice is None:
        slots, closed, outside, peaks = best["slots"], [0] * n, [0] * n, []
    else:
        _, slots, closed, outside, peaks = start_choice
    res = locked.solve(
        max(0.001, start + 0.86 * budget - time.monotonic()),
        seed + 61,
        len(supply),
        True,
        slots,
        marker,
        dummy,
        -1,
        -1,
        False,
        closed,
        outside,
    )
    if res["total_cost"] < best["total_cost"]:
        best = res
    certified = check_feasibility(raw, best["solution"])
    assert certified["feasible"] and certified["obj"] + raw["LB"] == best["total_cost"]
    trace = [
        dict(stage="initial", cost=initial["total_cost"]),
        dict(
            stage="connected_prefix",
            attempts=tries,
            peaks=peaks,
            cost=res["total_cost"],
            retained=best["total_cost"],
        ),
    ]
    result = finish(raw, best, seed, deadline, start, trace, initial["trials"] + res["trials"])
    final = rearrange(raw, result["solution"])
    audit = check_feasibility(raw, final)
    assert audit["feasible"]
    if audit["obj"] + raw["LB"] < result["cost"]:
        result.update(cost=audit["obj"] + raw["LB"], solution=final)
    return result
