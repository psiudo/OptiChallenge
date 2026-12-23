"""칸의 승하선 시간표를 통째로 옮기고 모든 항구에서 실제로 열리는 길을 확인한다."""

import time
from collections import defaultdict
from itertools import combinations

from ortools.sat.python import cp_model


def calendars(raw, solution):
    """각 칸에 차가 머문 구간을 읽는다. 임시 하역 전후는 서로 다른 구간이다."""
    active = {}
    sheets = [[] for _ in range(raw["N"])]
    for port in range(raw["P"]):
        for road, group in solution[str(port)] if str(port) in solution else solution[port]:
            start, end = road[0], road[-1]
            if start and end:
                raise ValueError("선내 이동이 있는 해는 이 실험의 대상 밖이다.")
            if start:
                origin, loaded = active.pop(start)
                if loaded != group or origin >= port:
                    raise ValueError("주차 구간을 분리할 수 없다.")
                sheets[start].append((origin, port, group))
            else:
                assert end not in active
                active[end] = (port, group)
    assert not active
    return sheets


class Geometry:
    def __init__(self, raw):
        self.raw = raw
        self.graph = [[] for _ in range(raw["N"])]
        for u, v in raw["E"]:
            self.graph[u].append(v)
            self.graph[v].append(u)
        self.depth, _, _ = self.walk(set())

    def walk(self, closed):
        n = len(self.graph)
        dist, parent, order = [-1] * n, [-1] * n, [0]
        dist[0] = 0
        for v in order:
            for u in self.graph[v]:
                if u not in closed and dist[u] < 0:
                    dist[u], parent[u] = dist[v] + 1, v
                    order.append(u)
        return dist, parent, order

    @staticmethod
    def events(sheets, p):
        leave, load, stay = {}, {}, set()
        for v, sheet in enumerate(sheets):
            for o, d, g in sheet:
                if d == p:
                    leave[v] = g
                if o == p:
                    load[v] = g
                if o < p < d:
                    stay.add(v)
        return leave, load, stay

    def decode(self, sheets):
        """남아 있는 차를 피해 최단거리로, 가까운 차부터 내리고 먼 차부터 싣는다."""
        plan, distance, detour = {}, 0, 0
        for p in range(self.raw["P"]):
            leave, load, stay = self.events(sheets, p)
            dist, parent, order = self.walk(stay)
            if any(dist[v] < 0 for v in leave.keys() | load.keys()):
                return None
            actions = []
            for loading, jobs, sequence in ((False, leave, order), (True, load, reversed(order))):
                for v in sequence:
                    if v not in jobs:
                        continue
                    route = [v]
                    while route[-1]:
                        route.append(parent[route[-1]])
                    actions.append((route[::-1] if loading else route, jobs[v]))
                    distance += dist[v]
                    detour += dist[v] - self.depth[v]
            plan[p] = actions
        moves = sum(map(len, plan.values()))
        return dict(
            solution=plan,
            distance=distance,
            detour=detour,
            moves=moves,
            objective=moves * self.raw["F"] + distance - self.raw["LB"],
        )

    def opening(self, sheets):
        """한 항구만 떼어 통과 차량 1~2대를 지울 때 줄어드는 우회를 센다."""
        found = []
        for p in range(self.raw["P"]):
            leave, load, stay = self.events(sheets, p)
            tasks = list(leave) + list(load)
            old, _, _ = self.walk(stay)
            excess = sum(old[v] - self.depth[v] for v in tasks)
            if not excess:
                continue
            best = {}
            for k in (1, 2):
                ceiling = -1
                for cells in combinations(sorted(stay), k):
                    dist, _, _ = self.walk(stay.difference(cells))
                    gain = sum(old[v] - dist[v] for v in tasks)
                    if gain > ceiling:
                        ceiling = gain
                        best[k] = dict(
                            bays=cells,
                            gain=gain,
                            groups=[next(g for o, d, g in sheets[v] if o < p < d) for v in cells],
                        )
            found.append(dict(port=p, detour=excess, opening=best))
        return found


def rearrange(ship, sheets, width, slack, seed, deadline):
    """깊이가 비슷한 칸끼리 시간표를 교환한다. 각 항구의 통로는 모형 안에서 정한다."""
    raw, depth = ship.raw, ship.depth
    model = cp_model.CpModel()
    bands = defaultdict(list)
    for v in range(1, raw["N"]):
        bands[(depth[v] - 1) // width].append(v)
    # 차량의 실제 수요 ID는 복원에만 필요하다. 최적화에는 구간의 시작과 끝만 쓴다.
    choices, source = {}, {}
    for band, bays in bands.items():
        types = defaultdict(list)
        for v in bays:
            types[tuple((o, d) for o, d, g in sheets[v])].append(v)
        source[band] = types
        for v in bays:
            choices[v] = {s: model.new_bool_var("") for s in types}
            model.add_exactly_one(choices[v].values())
            for s, bit in choices[v].items():
                model.add_hint(bit, int(v in types[s]))
        for s, original in types.items():
            model.add(sum(choices[v][s] for v in bays) == len(original))

    price = []
    for v, options in choices.items():
        for s, bit in options.items():
            price.append(2 * len(s) * depth[v] * bit)
    # reach[k,v]의 선행점은 허용 길이가 한 칸 작다. 별도의 순환 제거 제약이 필요 없다.
    for p in range(raw["P"]):
        reachable = [
            [model.new_constant(1)] + [model.new_bool_var("") for _ in choices]
            for _ in range(slack + 1)
        ]
        for v, options in choices.items():
            stay = [bit for s, bit in options.items() if any(o < p < d for o, d in s)]
            if stay:
                model.add(reachable[-1][v] + sum(stay) <= 1)
            service = {s: sum((o == p) + (d == p) for o, d in s) for s in options}
            for threshold in (1, 2):
                work = [options[s] for s in options if service[s] >= threshold]
                if not work:
                    continue
                model.add(sum(work) <= reachable[-1][v])
                for k in range(slack):
                    step = model.new_bool_var("")
                    model.add(step >= sum(work) - reachable[k][v])
                    price.append(step)
            for k in range(slack + 1):
                witness = []
                if k:
                    model.add_implication(reachable[k - 1][v], reachable[k][v])
                    witness.append(reachable[k - 1][v])
                for u in ship.graph[v]:
                    allowance = k + depth[v] - depth[u] - 1
                    if allowance >= 0:
                        witness.append(reachable[allowance][u])
                model.add_bool_or([reachable[k][v].Not(), *witness])
    model.minimize(sum(price))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    remaining = deadline - time.monotonic() - 0.12
    if remaining <= 0:
        return dict(status="BUILD_BUDGET"), None
    solver.parameters.max_time_in_seconds = remaining
    status = solver.solve(model)
    info = dict(status=solver.status_name(status), bound=solver.best_objective_bound)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return info, None
    proposed = [[] for _ in sheets]
    for band, bays in bands.items():
        available = {s: list(orig) for s, orig in source[band].items()}
        for v in bays:
            chosen = next(s for s, bit in choices[v].items() if solver.value(bit))
            proposed[v] = sheets[available[chosen].pop()]
    route = ship.decode(proposed)
    assert route is not None and route["distance"] <= round(solver.objective_value)
    info["modeled_distance"] = round(solver.objective_value)
    return info, route
