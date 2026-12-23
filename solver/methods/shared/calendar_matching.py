"""입구까지 연결된 통로를 항구별로 남겨 두고, 여러 칸의 부분 시간표를 동시에 교환한다."""

import random
import time
from itertools import combinations

import numpy as np
from berth_geometry import Geometry, calendars
from scipy.optimize import linear_sum_assignment


def port_corridors(ship, sheets, rng, release=None):
    n, pcount = len(sheets), ship.raw["P"]
    trunk_mask = np.zeros(n, dtype=np.uint64)
    open_mask = np.zeros(n, dtype=np.uint64)
    price = np.zeros((pcount, n), dtype=np.int64)
    for p in range(pcount):
        leaving, entering, staying = ship.events(sheets, p)
        dist, parent, order = ship.walk(staying - (release.get(p, set()) if release else set()))
        terminals = set(leaving) | set(entering)
        assert all(dist[v] >= 0 for v in terminals)
        # 맨 끝 칸은 차 한 대의 목적지로만 쓴다. 그 칸까지의 공통 통로는 비워 둔다.
        trunk = {0}
        for v in terminals:
            u = parent[v]
            while u not in trunk:
                trunk.add(u)
                u = parent[u]
        # 사용 중인 길의 한 겹 밖까지 접근 후보를 늘린다. 원래 주차된 차는 건드리지 않는다.
        grow = rng.choice((0.0, 0.12, 0.35))
        for v in order[1:]:
            if parent[v] in trunk and rng.random() < grow:
                trunk.add(v)
        mask = np.uint64(1 << p)
        for v in trunk:
            trunk_mask[v] |= mask
            open_mask[v] |= mask
            price[p, v] = dist[v]
        for v in range(1, n):
            if v in trunk:
                continue
            near = min((dist[u] for u in ship.graph[v] if u in trunk), default=-1)
            if near >= 0:
                open_mask[v] |= mask
                price[p, v] = near + 1
    return trunk_mask[1:], open_mask[1:], price[:, 1:]


def move_window(ship, sheets, window, corridors):
    n, pcount = len(sheets) - 1, ship.raw["P"]
    begin, end = window
    moving = [[] for _ in range(n)]
    fixed = [[] for _ in range(n)]
    reserved = np.zeros(n, dtype=np.uint64)
    sea = np.zeros(n, dtype=np.uint64)
    through = np.zeros(n, dtype=np.uint64)
    visit = np.zeros(n, dtype=np.uint64)
    work = np.zeros((n, pcount), dtype=np.int64)
    for i, sheet in enumerate(sheets[1:]):
        for a, b, g in sheet:
            sailing = np.uint64((1 << b) - (1 << a))
            if begin <= a and b <= end:
                moving[i].append((a, b, g))
                sea[i] |= sailing
                through[i] |= np.uint64((1 << b) - (1 << (a + 1)))
                visit[i] |= np.uint64((1 << a) | (1 << b))
                work[i, a] += 1
                work[i, b] += 1
            else:
                fixed[i].append((a, b, g))
                reserved[i] |= sailing
    trunk, opened, price = corridors
    costs = work @ price
    forbidden = (
        ((sea[:, None] & reserved) != 0)
        | ((through[:, None] & trunk) != 0)
        | ((visit[:, None] & ~opened) != 0)
    )
    assert not np.any(np.diag(forbidden))
    before = int(np.trace(costs))
    costs[forbidden] = 10**12
    sources, targets = linear_sum_assignment(costs)
    if int(costs[sources, targets].sum()) >= before:
        return None
    for i, j in zip(sources, targets):
        fixed[j].extend(moving[i])
    return [[], *fixed]


def repair(raw, answer, end, seed):
    # 각 항구의 점유 여부를 한 정수에 담는다.
    if raw["P"] > 63:
        return []
    initial = answer["solution"]
    if any(path[0] and path[-1] for moves in initial.values() for path, _ in moves):
        return []
    if time.monotonic() >= end - 0.12:
        return []
    ship = Geometry(raw)
    rng = random.Random(seed)
    for adj in ship.graph:
        rng.shuffle(adj)
    try:
        sheets = calendars(raw, initial)
    except ValueError:
        return []
    parent = ship.decode(sheets)
    if not parent:
        return []
    best = answer["cost"] - raw["LB"]
    history = []
    last = raw["P"] - 1
    windows = [
        (a, b) for a, b in combinations(range(last + 1), 2) if b - a >= 2 and (a, b) != (0, last)
    ]
    rng.shuffle(windows)
    windows = [(0, last), *windows]
    for i in range(6 * len(windows)):
        if time.monotonic() >= end - 0.09:
            break
        if i % len(windows) == 0 and i:
            rng.shuffle(windows)
        window = windows[i % len(windows)]
        corridors = port_corridors(ship, sheets, rng)
        candidate = move_window(ship, sheets, window, corridors)
        if candidate is None:
            continue
        result = ship.decode(candidate)
        if result is None:
            continue
        if result["objective"] < best:
            history.append(dict(window=window, before=best, after=result["objective"]))
            sheets, best = candidate, result["objective"]
            answer.update(solution=result["solution"], cost=best + raw["LB"])
    return history
