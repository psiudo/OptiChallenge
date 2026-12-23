"""항구별 통로를 고르면 주차 칸 배정은 운송 구간의 정수 배분으로 줄어든다."""

import random
import time
from collections import Counter, defaultdict, deque

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class PassageAssignment:
    def __init__(self, raw):
        self.n, self.ports, self.fixed = raw["N"], raw["P"], raw["F"]
        self.demand = raw["K"]
        self.car_group = [g for g, (_, count) in enumerate(self.demand) for _ in range(count)]
        self.graph = [[] for _ in range(self.n)]
        for u, v in raw["E"]:
            self.graph[u].append(v)
            self.graph[v].append(u)

    def passages(self, voyage, rng, variant):
        trees = []
        for p, moves in sorted(voyage["solution"].items(), key=lambda item: int(item[0])):
            spine = {0}
            for path, group in moves:
                if int(p) in self.demand[group][0]:
                    spine.update(path[1:-1])
            if variant % 3 == 1:
                fringe = {u for v in spine for u in self.graph[v]} - spine
                spine.update(rng.sample(sorted(fringe), min(len(fringe), max(1, len(fringe) // 8))))
            depth = {0: 0}
            parent = {}
            queue = deque([0])
            while queue:
                v = queue.popleft()
                for u in self.graph[v]:
                    if u in depth:
                        continue
                    parent[u] = v
                    depth[u] = depth[v] + 1
                    if u in spine:
                        queue.append(u)
            # 한 칸 폭의 곁가지는 배정 결과에 따라 하역·승선 칸으로 쓸 수 있다.
            trees.append((spine, parent, depth))
        return trees

    def classes(self, trees):
        by_price = defaultdict(list)
        for v in range(1, self.n):
            prices = []
            for (o, d), _ in self.demand:
                if v not in trees[o][2] or v not in trees[d][2]:
                    prices.append(-1)
                    continue
                cost = trees[o][2][v] + trees[d][2][v]
                for p in range(o + 1, d):
                    spine, _, depth = trees[p]
                    if v in spine:
                        cost += 2 * (self.fixed + depth[v])
                prices.append(cost)
            by_price[tuple(prices)].append(v)
        return list(by_price.items())

    def integers(self, classes, prior, end, seed):
        model = cp_model.CpModel()
        variables = {}
        cost = []
        demand_rows = [[] for _ in self.demand]
        for k, (prices, bays) in enumerate(classes):
            hint = Counter(self.car_group[i] for v in bays for i in prior[v])
            legs = [[] for _ in range(self.ports - 1)]
            for g, ((o, d), q) in enumerate(self.demand):
                if prices[g] < 0:
                    continue
                x = model.new_int_var(0, min(q, len(bays)), "")
                variables[k, g] = x
                cost.append(prices[g] * x)
                demand_rows[g].append(x)
                model.add_hint(x, hint[g])
                for p in range(o, d):
                    legs[p].append(x)
            for row in legs:
                if row:
                    model.add(sum(row) <= len(bays))
        for g, (_, q) in enumerate(self.demand):
            model.add(sum(demand_rows[g]) == q)
        model.minimize(sum(cost))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = seed
        solver.parameters.linearization_level = 2
        remaining = end - time.monotonic() - 0.08
        if remaining < 0.1:
            return None, "deadline"
        solver.parameters.max_time_in_seconds = remaining
        status = solver.solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, solver.status_name(status)
        return {key: solver.value(x) for key, x in variables.items()}, solver.status_name(status)

    def linear(self, classes, end):
        # 희소 선형 완화가 정수이면 분기 없이 최적 배분이 나온다.
        keys, prices, caps, rows, columns = [], [], [], [], []
        groups = len(self.demand)
        legs = self.ports - 1
        lower = [q for od, q in self.demand] + [-np.inf] * (legs * len(classes))
        upper = [q for od, q in self.demand] + [
            len(bays) for _, bays in classes for _ in range(legs)
        ]
        for k, (fees, bays) in enumerate(classes):
            for g, ((o, d), q) in enumerate(self.demand):
                if fees[g] < 0:
                    continue
                j = len(keys)
                keys.append((k, g))
                caps.append(min(q, len(bays)))
                prices.append(fees[g])
                rows.append(g)
                columns.append(j)
                for p in range(o, d):
                    rows.append(groups + k * legs + p)
                    columns.append(j)
        matrix = coo_matrix(
            (np.ones(len(rows)), (rows, columns)), shape=(len(upper), len(keys))
        ).tocsc()
        if end - time.monotonic() < 0.15:
            return None, "deadline"
        solved = milp(
            prices,
            integrality=np.ones(len(keys)),
            bounds=Bounds(0, caps),
            constraints=LinearConstraint(matrix, lower, upper),
            options=dict(time_limit=max(0.05, end - time.monotonic() - 0.12), mip_rel_gap=0),
        )
        if solved.x is None:
            return None, "highs-" + str(solved.status)
        counts = np.rint(solved.x).astype(int)
        actual = matrix @ counts
        if (
            np.any(actual < lower)
            or np.any(actual > upper)
            or np.any(counts < 0)
            or np.any(counts > caps)
        ):
            return None, "fractional"
        return dict(zip(keys, counts)), "highs-" + str(solved.status)

    def color(self, classes, counts):
        supply = defaultdict(list)
        for i, g in enumerate(self.car_group):
            supply[g].append(i)
        slots = [[] for _ in range(self.n)]
        for k, (_, bays) in enumerate(classes):
            released = {v: 0 for v in bays}
            # 구간 그래프에서는 겹치는 수가 칸 수 이하면 시작 순서로 전부 배치할 수 있다.
            for g in sorted(range(len(self.demand)), key=lambda g: self.demand[g][0]):
                if (k, g) not in counts:
                    continue
                o, d = self.demand[g][0]
                eligible = [v for v in bays if released[v] <= o]
                count = counts[k, g]
                assert len(eligible) >= count
                for v in eligible[:count]:
                    slots[v].append(supply[g].pop())
                    released[v] = d
        assert not any(supply.values())
        return slots

    def sail(self, slots, trees):
        plan, cost = {}, 0
        for p, (spine, parent, depth) in enumerate(trees):
            before, after = {}, {}
            needed = {0}
            for v, cars in enumerate(slots):
                for i in cars:
                    g = self.car_group[i]
                    o, d = self.demand[g][0]
                    if d == p or o == p:
                        u = v
                        while u not in needed:
                            needed.add(u)
                            u = parent[u]
                    if o < p <= d:
                        before[v] = g
                    if o <= p < d:
                        after[v] = g
            moves = []
            for loading, occupancy in ((False, before), (True, after)):
                for v in sorted(needed - {0}, key=depth.get, reverse=loading):
                    if v not in occupancy:
                        continue
                    path = [v]
                    while path[-1]:
                        path.append(parent[path[-1]])
                    moves.append((path[::-1] if loading else path, occupancy[v]))
                    cost += self.fixed + len(path) - 1
            plan[p] = moves
        return dict(total_cost=cost, solution=plan, slots=slots)

    def improve(self, voyage, ship, end, seed):
        best = voyage
        rng = random.Random(seed)
        log = []
        while time.monotonic() < end - 0.6:
            trees = self.passages(best, rng, len(log))
            classes = self.classes(trees)
            cutoff = min(end, time.monotonic() + min(9.0, max(1.4, (end - time.monotonic()) * 0.6)))
            if len(log) % 3 == 2:
                counts, status = self.integers(classes, best["slots"], cutoff, seed + len(log))
            else:
                counts, status = self.linear(classes, cutoff)
            trial = dict(classes=len(classes), status=status)
            if counts is not None:
                slots = self.color(classes, counts)
                direct = self.sail(slots, trees)
                reroute = ship.solve(
                    0.0,
                    seed,
                    len(self.demand),
                    True,
                    slots,
                    [-2] * self.n,
                    [-1] * self.n,
                    -1,
                    0,
                    False,
                )
                candidate = min((direct, reroute), key=lambda r: r["total_cost"])
                trial["cost"] = candidate["total_cost"]
                if candidate["total_cost"] < best["total_cost"]:
                    best = candidate
            log.append(trial)
        return best, log
