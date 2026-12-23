"""같은 항구에 내리는 차끼리 다음 칸을 맞바꾸어 부두 왕복을 선내 이동으로 줄인다."""

import time
from collections import defaultdict


def road(graph, occupied, a, b, old):
    if a == b:
        return []
    if old and not any(v in occupied for v in old[1:]):
        return old
    seen = {a: None}
    queue = [a]
    for v in queue:
        for w in graph[v]:
            if w in seen or w in occupied or (w == 0 and b != 0):
                continue
            seen[w] = v
            if w == b:
                path = [w]
                while path[-1] != a:
                    path.append(seen[path[-1]])
                return path[::-1]
            queue.append(w)
    return None


def replay(raw, p, start, steps, graph=None):
    cargo = start.copy()
    quay = defaultdict(list)
    result = []
    for a, b, nominal, old in steps:
        origin, dest = raw["K"][nominal][0]
        if a:
            actual = cargo.pop(a, None)
            if actual is None or raw["K"][actual][0][1] != dest:
                return None
        elif origin == p:
            actual = nominal
        else:
            waiting = quay[dest]
            if not waiting:
                return None
            actual = nominal if nominal in waiting else waiting[-1]
            waiting.remove(actual)
        if b and b in cargo:
            return None
        path = road(graph, cargo, a, b, old) if graph is not None else old
        if not path:
            return None
        if b:
            cargo[b] = actual
        elif p != dest:
            quay[dest].append(actual)
        result.append((path, actual))
    if any(quay.values()):
        return None
    return result, cargo


def steps(moves):
    return [(road[0], road[-1], g, road) for road, g in moves]


def improve(raw, plan, end):
    plan = {int(p): ms for p, ms in plan.items()}
    graph = [[] for _ in range(raw["N"])]
    for u, v in raw["E"]:
        graph[u].append(v)
        graph[v].append(u)
    before = {}
    log = []
    for p in range(raw["P"]):
        old = steps(plan[p])
        end_state = before.copy()
        for a, b, g, _ in old:
            if a:
                del end_state[a]
            if b:
                end_state[b] = g
        if time.monotonic() >= end:
            break
        groups = raw["K"]
        changed = False
        best_cost = sum(raw["F"] + len(r) - 1 for r, _ in plan[p])
        off = [i for i, (a, b, g, _) in enumerate(old) if not b and groups[g][0][1] > p]
        on = [j for j, (a, b, g, _) in enumerate(old) if not a and groups[g][0][0] < p]
        options = sorted(
            (
                (i, j)
                for i in off
                for j in on
                if i < j and groups[old[i][2]][0][1] == groups[old[j][2]][0][1]
            ),
            key=lambda ij: (old[ij[0]][2] == old[ij[1]][2], ij),
        )
        for i, j in options:
            if time.monotonic() >= end:
                break
            a, _, g, _ = old[i]
            _, b, h, _ = old[j]
            other = old[:i] + old[i + 1 : j] + old[j + 1 :]
            positions = (
                [i]
                if a == b
                else list(dict.fromkeys([i, j - 1, (i + j - 1) // 2, *range(i + 1, j - 1)]))
            )
            for k in positions:
                if time.monotonic() >= end:
                    break
                trial = other if a == b else other[:k] + [(a, b, g, None)] + other[k:]
                got = replay(raw, p, before, trial, graph)
                if got is None:
                    continue
                moves, after = got
                cost = sum(raw["F"] + len(r) - 1 for r, _ in moves)
                if cost >= best_cost:
                    continue
                if {v: groups[x][0][1] for v, x in after.items()} != {
                    v: groups[x][0][1] for v, x in end_state.items()
                }:
                    continue
                tail = {}
                carry = after
                for q in range(p + 1, raw["P"]):
                    decoded = replay(raw, q, carry, steps(plan[q]))
                    if decoded is None:
                        break
                    tail[q], carry = decoded
                if len(tail) != raw["P"] - 1 - p or carry:
                    continue
                best_cost = cost
                best = (moves, after, tail, g, h, a, b)
                changed = True
        if changed:
            moves, after, tail, g, h, a, b = best
            plan[p] = moves
            plan.update(tail)
            log.append(dict(port=p, from_bay=a, to_bay=b, old_groups=[g, h]))
            end_state = after
        before = end_state
    return plan, log
