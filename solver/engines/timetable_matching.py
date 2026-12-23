"""항해의 일부만 잘라 여러 칸의 주차 일정을 최소비용 완전매칭으로 재배치한다."""

import random
import time
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment


class TimetableMatching:
    def __init__(self, problem, ship, seed):
        self.raw = problem
        self.ship = ship
        self.rng = random.Random(seed)
        self.n, self.ports = problem["N"], problem["P"]
        self.fixed = problem["F"]
        self.graph = [[] for _ in range(self.n)]
        for u, v in problem["E"]:
            self.graph[u].append(v)
            self.graph[v].append(u)
        self.depth = self.distances(set())
        self.trip = [tuple(od) for od, q in problem["K"] for _ in range(q)]
        self.sailing = [(1 << d) - (1 << o) for o, d in self.trip]
        self.staying = [(1 << d) - (1 << (o + 1)) for o, d in self.trip]
        self.bays = np.arange(1, self.n)

    def distances(self, blocked):
        cost = np.full(self.n, self.n * 3, dtype=int)
        cost[0] = 0
        queue = deque([0])
        while queue:
            v = queue.popleft()
            for u in self.graph[v]:
                if u not in blocked and cost[u] > cost[v] + 1:
                    cost[u] = cost[v] + 1
                    queue.append(u)
        return cost

    def corridor(self, voyage, slots):
        """실제 승·하역 경로가 지나간 중간 칸과, 통과 차량을 둔 채 갈 수 있는 거리를 복원한다."""
        spine = [[False] * self.n for _ in range(self.ports)]
        for p, moves in voyage["solution"].items():
            for path, group in moves:
                if int(p) in self.raw["K"][group][0]:
                    for v in path[1:-1]:
                        spine[int(p)][v] = True
        held = [set() for _ in range(self.ports)]
        for v, bundle in enumerate(slots):
            for car in bundle:
                o, d = self.trip[car]
                for p in range(o + 1, d):
                    held[p].add(v)
        access = []
        for blocked in held:
            length = self.distances(blocked)
            # 해당 칸의 차를 옮기면 그 자리까지는 갈 수 있다.
            access.append(
                np.array([0] + [1 + min(length[u] for u in self.graph[v]) for v in self.bays])
            )
        return np.asarray(spine), np.asarray(access)

    def move(self, slots, spine, access, turn):
        rng = self.rng
        first, last = sorted(rng.sample(range(self.ports), 2))
        picked, fixed_masks = [], []
        for v in self.bays:
            bundle = slots[v]
            if turn % 4 == 0:
                choice = [rng.choice(bundle)] if bundle else []
            elif turn % 4 == 1:
                choice = [i for i in bundle if self.trip[i][0] <= first < self.trip[i][1]]
            elif turn % 4 == 2:
                choice = [i for i in bundle if first <= self.trip[i][0] and self.trip[i][1] <= last]
            else:
                choice = [i for i in bundle if first <= self.trip[i][0] <= last]
            mask = 0
            for i in bundle:
                if i not in choice:
                    mask |= self.sailing[i]
            picked.append(choice)
            fixed_masks.append(mask)
        if sum(bool(c) for c in picked) < 2:
            return None
        fixed_masks = np.asarray(fixed_masks, dtype=np.int64)
        price = np.zeros((len(picked), len(picked)), dtype=float)
        penalty = rng.choice((0.1, 0.5, 1.0, 2.0)) * self.fixed
        # 같은 칸·항구의 재작업 비용은 차 한 대에만 부과된다.
        trip_prices = {}
        for row, cars in enumerate(picked):
            reserved = 0
            for car in cars:
                od = self.trip[car]
                if od not in trip_prices:
                    o, d = od
                    length = np.minimum(access[o] + access[d], 2 * self.depth + penalty)
                    trip_prices[od] = length[1:] + penalty * spine[o + 1 : d, 1:].sum(axis=0)
                price[row] += trip_prices[od]
                reserved |= self.sailing[car]
            price[row, (fixed_masks & reserved) != 0] = 1e10
        # 같은 대용 비용을 갖는 매칭 중 여러 통로를 탐색한다.
        noise = np.random.default_rng(rng.getrandbits(32)).random(price.shape)
        price += noise * rng.choice((0.02, 0.45, 2.0))
        rows, cols = linear_sum_assignment(price)
        if (price[rows, cols] > 1e9).any():
            raise AssertionError("기존 배치가 매칭에서 누락됨")
        result = [[]] + [[i for i in slots[v] if i not in picked[v - 1]] for v in self.bays]
        for row, col in zip(rows, cols):
            result[col + 1].extend(picked[row])
        return result

    def improve(self, initial, deadline, seed):
        best = current = initial
        spine, access = self.corridor(current, current["slots"])
        stats = dict(trials=0, gains=0, saved=0)
        while time.monotonic() < deadline - 0.15:
            stats["trials"] += 1
            slots = self.move(current["slots"], spine, access, stats["trials"])
            if slots is None:
                continue
            # 매칭 가격은 후보 생성용이다. 채택은 실제 차량 경로의 비용만으로 결정한다.
            candidate = self.ship.solve(
                0.0,
                seed,
                len(self.raw["K"]),
                True,
                slots,
                [-2] * self.n,
                [-1] * self.n,
                -1,
                0,
                False,
            )
            if candidate["total_cost"] < best["total_cost"]:
                best = candidate
                stats["gains"] += 1
            if candidate["total_cost"] <= current["total_cost"]:
                current = candidate
                spine, access = self.corridor(current, current["slots"])
        stats["saved"] = initial["total_cost"] - best["total_cost"]
        return best, stats
