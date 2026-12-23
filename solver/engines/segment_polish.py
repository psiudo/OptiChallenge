"""임시 하역을 포함해 실제로 주행한 운송 구간을 보존하고, 모든 구간의 칸을 다시 배정한다."""

import random
import time
from collections import defaultdict

import numpy as np
from passage_assignment import PassageAssignment
from port_transfers import route_price
from scipy.optimize import linear_sum_assignment


def split_voyage(raw, plan):
    from interval_region import shore_plan

    if any(path[0] and path[-1] for moves in plan.values() for path, g in moves):
        plan = shore_plan(raw, plan)
    active = {}
    legs = defaultdict(list)
    for p in range(raw["P"]):
        for path, g in plan[p]:
            if path[0]:
                a, h = active.pop(path[0])
                assert h == g and a < p
                legs[a, p, g].append(path[0])
            else:
                active[path[-1]] = (p, g)
    assert not active
    by_segment = {k: i for i, k in enumerate(sorted(legs))}
    new = dict(raw, K=[[[a, b], len(legs[a, b, g])] for a, b, g in sorted(legs)])
    slots = [[] for _ in range(raw["N"])]
    next_id = 0
    starting = {}
    for key in sorted(legs):
        for v in legs[key]:
            slots[v].append(next_id)
            next_id += 1
            starting[key[0], key[2], v] = by_segment[key]
    # 트리를 추출할 때 임시 하역도 작업 칸으로 인식하도록 구간 ID로 경로를 표시한다.
    events = {}
    moves = {}
    for p in range(raw["P"]):
        moves[p] = []
        for path, g in plan[p]:
            if path[0]:
                a = events.pop(path[0])
                moves[p].append((path, by_segment[a, p, g]))
            else:
                events[path[-1]] = p
                moves[p].append((path, starting[p, g, path[-1]]))
    return new, slots, moves, [g for a, b, g in sorted(legs)]


def polish_segments(raw, solution, deadline, seed):
    if time.monotonic() > deadline - 0.55:
        return solution, []
    sub, slots, moves, groups = split_voyage(raw, solution)
    space = PassageAssignment(sub)
    rng = random.Random(seed)
    best = sum(route_price(row, raw["F"]) for row in solution.values())
    answer = solution
    attempts = []
    state = dict(solution=moves, slots=slots)
    for turn in range(4):
        if time.monotonic() >= deadline - 0.35:
            break
        trees = space.passages(state, rng, turn)
        classes = space.classes(trees)
        fee = {v: prices for prices, bays in classes for v in bays}
        costs = np.zeros((space.n - 1, space.n - 1))
        illegal = 10**8
        for v in range(1, space.n):
            types = [space.car_group[i] for i in slots[v]]
            if types:
                for u in range(1, space.n):
                    price = [fee[u][g] for g in types]
                    costs[v - 1, u - 1] = illegal if min(price) < 0 else sum(price)
        rows, cols = linear_sum_assignment(costs)
        proposals = []
        if max(costs[rows, cols]) < illegal:
            exchanged = [[] for _ in slots]
            for v, u in zip(rows, cols):
                exchanged[u + 1] = slots[v + 1]
            proposals.append(exchanged)
        if time.monotonic() < deadline - 0.55:
            counts, status = space.linear(classes, min(deadline - 0.16, time.monotonic() + 1.6))
            if counts is not None:
                proposals.append(space.color(classes, counts))
        for placed in proposals:
            candidate = space.sail(placed, trees)
            if candidate["total_cost"] >= best:
                continue
            best = candidate["total_cost"]
            slots = placed
            state = candidate
            answer = {
                p: [(path, groups[g]) for path, g in orders]
                for p, orders in candidate["solution"].items()
            }
        attempts.append(best)
    return answer, attempts
