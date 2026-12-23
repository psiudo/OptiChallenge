"""만선 정도와 출입구 구조가 비슷한 훈련 선박의 결과로 탐색기 하나를 고른다."""

import math
from statistics import mean, pstdev


def features(raw):
    n, ports = raw["N"], raw["P"]
    graph = [[] for _ in range(n)]
    for a, b in raw["E"]:
        graph[a].append(b)
        graph[b].append(a)
    depth = {0: 0}
    order = [0]
    for v in order:
        for u in graph[v]:
            if u not in depth:
                depth[u] = depth[v] + 1
                order.append(u)
    demand = raw["K"]
    cars = sum(q for od, q in demand)
    through = [
        sum(q for (o, d), q in demand if o < p < d) / (n - 1) for p in range(1, ports - 1)
    ] or [0.0]
    occupancy = [sum(q for (o, d), q in demand if o <= p < d) / (n - 1) for p in range(ports - 1)]
    return [
        math.log(n),
        math.log(ports),
        len(graph[0]),
        len(raw["E"]) / n,
        mean(depth.values()) / math.sqrt(n),
        max(depth.values()) / math.sqrt(n),
        cars / (n - 1),
        max(through),
        mean(through),
        mean(t > 0.90 for t in through),
        mean(o > 0.98 for o in occupancy),
        math.log1p(raw["F"] / (1 + mean(depth.values()))),
        len(demand) / (ports * (ports - 1) / 2),
    ]


def predict(x, model):
    samples = model["samples"]
    scale = [max(0.05, pstdev(a["x"][j] for a in samples)) for j in range(len(x))]

    def distance(a):
        return mean(min(16.0, ((u - v) / s) ** 2) for u, v, s in zip(x, a["x"], scale))

    neighbours = sorted(samples, key=distance)[: min(5, len(samples))]
    weight = [1 / (0.16 + distance(a)) for a in neighbours]

    def estimate(method):
        local = sum(w * a["loss"][method] for w, a in zip(weight, neighbours)) / sum(weight)
        prior = mean(a["loss"][method] for a in samples)
        return 0.73 * local + 0.27 * prior

    return min(model["methods"], key=lambda m: (estimate(m), m))
