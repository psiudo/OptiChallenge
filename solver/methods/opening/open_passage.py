"""우회를 만드는 주차 차량을 찾아 통로를 열고, 그 차량의 새 자리까지 한꺼번에 정한다."""

import random
import time

from berth_geometry import Geometry, calendars
from corridor_master import optimize


def openings(ship, sheets, end):
    opportunities = []
    for p in range(ship.raw["P"]):
        leaving, loading, parked = ship.events(sheets, p)
        work = list(leaving) + list(loading)
        if not work or not parked:
            continue
        old, parent, order = ship.walk(parked)
        detours = [v for v in work if old[v] > ship.depth[v]]
        if not detours:
            continue
        # 내릴 차에서 입구 방향으로 거슬러 올라가며 최단 길을 가로막은 첫 차와 두 번째 차를 찾는다.
        candidates = set()
        todo = {(v, ()) for v in detours}
        seen = set()
        while todo and time.monotonic() < end:
            v, barriers = todo.pop()
            if (v, barriers) in seen:
                continue
            seen.add((v, barriers))
            if v in parked:
                barriers = tuple(sorted((*barriers, v)))
                candidates.add(barriers)
                if len(barriers) >= 2:
                    continue
            for u in ship.graph[v]:
                if ship.depth[u] == ship.depth[v] - 1:
                    todo.add((u, barriers))
        original = sum(old[v] for v in work)
        for bays in sorted(candidates):
            if time.monotonic() >= end:
                break
            dist, _, _ = ship.walk(parked - set(bays))
            gain = original - sum(dist[v] for v in work)
            if gain > 0:
                opportunities.append((gain, p, bays))
        if time.monotonic() >= end:
            break
    return sorted(opportunities, key=lambda r: (-r[0], len(r[2]), r[1], r[2]))


def repair(raw, answer, end, seed):
    if raw["N"] > 250 or raw["P"] > 30:
        return []
    try:
        sheets = calendars(raw, answer["solution"])
    except ValueError:
        return []
    ship = Geometry(raw)
    if not ship.decode(sheets):
        return []
    rng = random.Random(seed)
    candidates = []
    log = []
    for i in range(12):
        now = time.monotonic()
        if now > end - 0.23:
            break
        if i % 4 == 1:
            candidates = openings(
                ship, sheets, min(end - 0.18, now + min(0.15, (end - now) * 0.10))
            )
        for adj in ship.graph:
            rng.shuffle(adj)
        gate = (
            None if i % 4 == 0 or not candidates else candidates[(i - 1) % min(5, len(candidates))]
        )
        release = {gate[1]: set(gate[2])} if gate else {}
        now = time.monotonic()
        route, info = optimize(
            ship,
            sheets,
            rng,
            min(end, now + min(2.2, max(0.5, (end - now) * 0.49))),
            seed + i,
            release,
        )
        before = answer["cost"] - raw["LB"]
        if route and route[0]["objective"] < before:
            proposal, sheets = route
            answer.update(solution=proposal["solution"], cost=proposal["objective"] + raw["LB"])
            candidates = []
        log.append(dict(**info, before=before, after=answer["cost"] - raw["LB"], opening=gate))
    return log
