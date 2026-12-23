"""배의 한 구역을 골라 정수모형으로 다시 푸는 일을 시간이 될 때까지 되풀이한다."""

import math
import random
import time

from interval_region import improve_intervals
from problem import Problem
from validation import validate_solution


def verify(raw, solution):
    return validate_solution(Problem.from_mapping(raw, internal_edges="undirected"), solution)


def select_region(raw, solution, seed, size):
    rng = random.Random(seed)
    weights = [0] + [1] * (raw["N"] - 1)
    for p, moves in solution.items():
        for path, k in moves:
            if path[0] and not path[-1] and raw["K"][k][0][1] > int(p):
                weights[path[0]] += raw["F"]
    center = rng.choices(range(raw["N"]), weights)[0]
    adjacency = [[] for _ in range(raw["N"])]
    for a, b in raw["E"]:
        adjacency[a].append(b)
        adjacency[b].append(a)
    region, pending = {center}, [center]
    while pending and len(region) < size:
        node = pending.pop(0)
        neighbors = adjacency[node][:]
        rng.shuffle(neighbors)
        for other in neighbors:
            if other and other not in region:
                region.add(other)
                pending.append(other)
                if len(region) == size:
                    break
    return region


def continue_integer(raw, solution, seconds, seed):
    started = time.perf_counter()
    best = solution
    cost = verify(raw, best).total_cost
    p = raw["P"]
    per_node = math.comb(p, 2) + max(0, p - 2)
    size = min(raw["N"] - 1, max(0, (1900 - math.comb(p, 3)) // per_node))
    rng = random.Random(seed + 62109000)
    iteration = 0
    while size >= 2:
        remaining = seconds - (time.perf_counter() - started) - 0.25
        if remaining < 0.5:
            break
        region = (
            set(rng.sample(range(1, raw["N"]), size))
            if iteration % 3 == 2
            else select_region(raw, best, seed * 100000 + iteration, size)
        )
        row = improve_intervals(raw, best, region, min(2.0, remaining), seed + iteration)
        checked = verify(raw, row["solution"])
        if checked.total_cost < cost:
            best, cost = row["solution"], checked.total_cost
        iteration += 1
    return best
