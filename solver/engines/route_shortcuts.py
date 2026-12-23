"""같은 항구의 임시 하역·재승선을 지우거나 선내 이동 하나로 바꾼 뒤 실제 경로를 재생한다."""

import time
from collections import deque

from port_transfers import route_price


def available(graph, cargo, start, end):
    parent = {start: -1}
    q = deque([start])
    while q:
        u = q.popleft()
        for v in graph[u]:
            if v in parent or v in cargo or (v == 0 and end != 0):
                continue
            parent[v] = u
            if v == end:
                path = [end]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                return path[::-1]
            q.append(v)
    return None


def replay(graph, initial, target, orders, ceiling, fixed):
    cargo = initial.copy()
    moves = []
    cost = len(orders) * fixed
    for a, b, g in orders:
        if (a and cargo.get(a) != g) or (b and b in cargo):
            return None
        path = available(graph, cargo, a, b)
        if path is None:
            return None
        cost += len(path) - 1
        if cost >= ceiling:
            return None
        if a:
            del cargo[a]
        if b:
            cargo[b] = g
        moves.append((path, g))
    if cargo == target:
        return cost, moves
    return None


def polish(raw, plan, deadline):
    graph = [[] for _ in range(raw["N"])]
    for u, v in raw["E"]:
        graph[u].append(v)
        graph[v].append(u)
    fixed = raw["F"]
    output = dict(plan)
    before = {}
    ports = []
    for p in range(raw["P"]):
        after = before.copy()
        for path, g in plan[p]:
            if path[0]:
                del after[path[0]]
            if path[-1]:
                after[path[-1]] = g
        temp = sum(path[-1] == 0 and raw["K"][g][0][1] > p for path, g in plan[p])
        ports.append((temp, p, before, after))
        before = after
    for temp, p, initial, target in sorted(ports, key=lambda t: (-t[0], t[1])):
        if time.monotonic() >= deadline - 0.10:
            break
        best = route_price(plan[p], fixed)
        orders = [(path[0], path[-1], g) for path, g in plan[p]]
        shorten = replay(graph, initial, target, orders, best, fixed)
        if shorten:
            best, output[p] = shorten
        if not temp:
            continue
        while time.monotonic() < deadline - 0.10:
            found = False
            for i, (a, gate, g) in enumerate(orders):
                if gate or raw["K"][g][0][1] <= p:
                    continue
                for j in range(i + 1, len(orders)):
                    depart, b, h = orders[j]
                    if depart or h != g:
                        continue
                    seq = orders[:i] + orders[i + 1 : j] + orders[j + 1 :]
                    # 목적 칸이 비고 출발 칸이 통로로 필요해지기 전인 작업 시점을 찾는다.
                    offsets = (
                        [None]
                        if a == b
                        else dict.fromkeys([i, j - 1, (i + j - 1) // 2, *range(i + 1, j - 1)])
                    )
                    for pos in offsets:
                        if time.monotonic() >= deadline - 0.08:
                            return output
                        trial = seq if pos is None else seq[:pos] + [(a, b, g)] + seq[pos:]
                        improved = replay(graph, initial, target, trial, best, fixed)
                        if improved:
                            best, output[p] = improved
                            orders = trial
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if not found:
                break
    return output
