"""아직 배정하지 않은 차량의 승하선 거리를 예상하며 입구 쪽 칸부터 시간표를 만든다."""

import math
import random


class CalendarBuilder:
    def __init__(self, raw, seed):
        self.raw = raw
        self.count = raw["N"]
        self.ports = raw["P"]
        self.graph = [[] for _ in range(self.count)]
        for u, v in raw["E"]:
            self.graph[u].append(v)
            self.graph[v].append(u)
        self.depth = self.distances(set())
        rng = random.Random(seed)
        self.order = sorted(range(1, self.count), key=lambda v: (self.depth[v], rng.random()))
        self.groups = [tuple(od) for od, q in raw["K"]]
        self.no_path = self.count + raw["F"]

    def distances(self, blocked):
        dist = [-1] * self.count
        dist[0] = 0
        queue = [0]
        for u in queue:
            for v in self.graph[u]:
                if dist[v] < 0 and v not in blocked:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    @staticmethod
    def cheapest(sorted_costs, count, missing):
        return sum(sorted_costs[:count]) + max(0, count - len(sorted_costs)) * missing

    def make(self, weight, pinned=None):
        # pinned는 두 보관 해의 첫 차량군을 바꿔 끼우는 진단에서만 사용한다.
        n, stops = self.count, self.ports
        ids = []
        start = 0
        for _, q in self.raw["K"]:
            ids.append(list(range(start, start + q)))
            start += q
        slots = [[] for _ in range(n)]
        occupied = [set() for _ in range(stops)]
        intervals = [[] for _ in range(n)]
        for v, g in pinned or []:
            slots[v].append(ids[g].pop())
            o, d = self.groups[g]
            intervals[v].append((o, d))
            for p in range(o + 1, d):
                occupied[p].add(v)
        for index, v in enumerate(self.order):
            rest = self.order[index + 1 :]
            remaining = [len(row) for row in ids]
            if not any(remaining):
                break
            loads, exits, aboard = [0] * stops, [0] * stops, [0] * stops
            for g, (o, d) in enumerate(self.groups):
                loads[o] += remaining[g]
                exits[d] += remaining[g]
                for p in range(o, d):
                    aboard[p] += remaining[g]
            reserved = {p for o, d in intervals[v] for p in range(o, d)}
            # 현재 칸을 비우면 남은 차량이 다 들어갈 수 없는 출항 구간은 건너뛸 수 없다.
            mandatory = set()
            for p, qty in enumerate(aboard):
                available = len(rest) - sum(any(o <= p < d for o, d in intervals[u]) for u in rest)
                if qty > available:
                    mandatory.add(p)
            board_gain, exit_gain, blockage = [0.0] * stops, [0.0] * stops, [0.0] * stops
            for p in range(stops):
                if not (loads[p] or exits[p]):
                    continue
                open_dist = self.distances(occupied[p])

                def prices(dist, loading):
                    return sorted(
                        dist[u]
                        for u in rest
                        if dist[u] >= 0
                        and not any(
                            (o <= p < d if loading else o < p <= d) for o, d in intervals[u]
                        )
                    )

                near_board = prices(open_dist, True)
                near_exit = prices(open_dist, False)
                target = open_dist[v] if open_dist[v] >= 0 else self.no_path
                for qty, costs, gain in (
                    (loads[p], near_board, board_gain),
                    (exits[p], near_exit, exit_gain),
                ):
                    if qty:
                        gain[p] = (costs[qty - 1] if qty <= len(costs) else self.no_path) - target
                if weight and v not in occupied[p]:
                    closed_dist = self.distances(occupied[p] | {v})
                    for qty, before, loading in (
                        (loads[p], near_board, True),
                        (exits[p], near_exit, False),
                    ):
                        if qty:
                            after = prices(closed_dist, loading)
                            blockage[p] += self.cheapest(after, qty, self.no_path) - self.cheapest(
                                before, qty, self.no_path
                            )
            # 시간축의 한 경로가 이 칸의 전체 일정이다. 대기 또는 한 차량의 체류 구간을 고른다.
            value = [-math.inf] * stops
            prev = [None] * stops
            value[0] = 0.0
            for p in range(stops - 1):
                if not math.isfinite(value[p]):
                    continue
                if p not in mandatory and value[p] > value[p + 1]:
                    value[p + 1], prev[p + 1] = value[p], (p, None)
                for g, (o, d) in enumerate(self.groups):
                    if o != p or not remaining[g] or any(k in reserved for k in range(o, d)):
                        continue
                    reward = (
                        board_gain[o] + exit_gain[d] - weight * sum(blockage[o + 1 : d]) + 0.001
                    )
                    if value[o] + reward > value[d]:
                        value[d], prev[d] = value[o] + reward, (o, g)
            if prev[-1] is None:
                return None
            p = stops - 1
            while p:
                before, g = prev[p]
                if g is not None:
                    slots[v].append(ids[g].pop())
                    for t in range(before + 1, p):
                        occupied[t].add(v)
                p = before
        return slots if all(not row for row in ids) else None
