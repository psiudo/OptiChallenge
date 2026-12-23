"""입항·출항 배치를 보존하면서 부두 하역 두 번을 선내 이동 한 번으로 바꿀 수 있는지 검사한다."""

from collections import deque


def paths(graph, occupied, start, internal=False):
    parent = {start: None}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for u in graph[v]:
            if u not in parent and u not in occupied and (not internal or u):
                parent[u] = v
                queue.append(u)
    return parent


def path_to(parent, end):
    path = [end]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def route_price(moves, fixed):
    return sum(fixed + len(path) - 1 for path, g in moves)


def rearrange(raw, voyage):
    graph = [[] for _ in range(raw["N"])]
    for a, b in raw["E"]:
        graph[a].append(b)
        graph[b].append(a)
    fixed = raw["F"]
    before = {}
    result = {}
    for p in range(raw["P"]):
        old = voyage[p]
        after = before.copy()
        for path, g in old:
            if path[0]:
                del after[path[0]]
            if path[-1]:
                after[path[-1]] = g
        best = old
        extras = any(raw["K"][g][0][0] < p < raw["K"][g][0][1] for path, g in old)
        if extras:
            for internal_first in (False, True):
                occ = before.copy()
                moves = []
                while occ != after:
                    gate = paths(graph, occ, 0)
                    off = []
                    inside = []
                    on = []
                    for v, g in occ.items():
                        if after.get(v) == g:
                            continue
                        if raw["K"][g][0][1] == p:
                            ends = [u for u in graph[v] if u in gate]
                            if ends:
                                short = min((path_to(gate, u) + [v] for u in ends), key=len)
                                off.append((short[::-1], g))
                        else:
                            targets = [u for u, h in after.items() if h == g and u not in occ]
                            if targets:
                                reach = paths(graph, occ, v, internal=True)
                                inside.extend((path_to(reach, u), g) for u in targets if u in reach)
                    for v, g in after.items():
                        if v in gate and v not in occ and raw["K"][g][0][0] == p:
                            on.append((path_to(gate, v), g))
                    first, second = (inside, off) if internal_first else (off, inside)
                    if first or second:
                        path, g = min(first or second, key=lambda pair: len(pair[0]))
                    elif on:
                        path, g = max(on, key=lambda pair: len(pair[0]))
                    else:
                        break
                    if path[0]:
                        del occ[path[0]]
                    if path[-1]:
                        occ[path[-1]] = g
                    moves.append((path, g))
                if occ == after and route_price(moves, fixed) < route_price(best, fixed):
                    best = moves
        result[p] = best
        before = after
    return result


def split_schedule(raw, voyage, ship_type, seed, until):
    """실제로 내렸다 다시 탄 차량만 그 항구에서 두 운송 구간으로 나눈다."""
    import time

    trip = [(o, d, g) for g, ((o, d), q) in enumerate(raw["K"]) for _ in range(q)]
    cuts = [set() for _ in trip]
    for p, moves in voyage["solution"].items():
        for path, g in moves:
            if path[-1] == 0 and raw["K"][g][0][1] > p:
                for car in voyage["slots"][path[0]]:
                    o, d, h = trip[car]
                    if g == h and o < p < d:
                        cuts[car].add(p)
                        break
    if not any(cuts):
        return None
    from collections import defaultdict

    segments = defaultdict(list)
    for v, row in enumerate(voyage["slots"]):
        for car in row:
            o, d, g = trip[car]
            bounds = [o, *sorted(cuts[car]), d]
            for a, b in zip(bounds, bounds[1:]):
                segments[a, b, g].append(v)
    supply = []
    group = []
    slots = [[] for _ in voyage["slots"]]
    index = 0
    for (a, b, g), bays in sorted(segments.items()):
        supply.append([a, b, len(bays)])
        group.append(g)
        for v in bays:
            slots[v].append(index)
            index += 1
    n = raw["N"]
    model = ship_type(n, raw["P"], raw["F"], raw["E"], supply)
    moves = model.solve(
        max(0.001, until - time.monotonic()),
        seed,
        len(supply),
        True,
        slots,
        [-2] * n,
        [-1] * n,
        -1,
        -1,
        False,
    )
    real = {p: [(path, group[g]) for path, g in steps] for p, steps in moves["solution"].items()}
    return real, sum(map(len, cuts))
