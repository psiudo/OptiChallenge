"""두 항해가 썼던 칸·체류 구간을 섞어, 각 칸의 시간표를 새로 만든다."""

import time
from collections import Counter, defaultdict


def restore_groups(raw, stays):
    """같은 목적지로 가는 차에 승선 시 원래 수요 번호를 주고, 재승선 때 그 번호를 잇는다."""
    starting = defaultdict(list)
    ending = defaultdict(list)
    labels = {}
    for i, (a, b, d, v) in enumerate(stays):
        starting[a, d].append(i)
        ending[b, d].append(i)
    new = defaultdict(list)
    for g, ((a, d), q) in enumerate(raw["K"]):
        new[a, d].extend([g] * q)
    for p in range(raw["P"]):
        for d in range(p + 1, raw["P"]):
            supply = new[p, d] + [labels[i] for i in ending[p, d]]
            assert len(supply) == len(starting[p, d])
            labels.update(zip(starting[p, d], supply))
    return [(a, b, labels[i], v) for i, (a, b, d, v) in enumerate(stays)]


def combine(raw, parents, deadline, seed):
    from calendar_pool import access_tree
    from ortools.sat.python import cp_model

    n, ports = raw["N"], raw["P"]
    graph = [[] for _ in range(n)]
    for u, v in raw["E"]:
        graph[u].append(v)
        graph[v].append(u)
    # 혼잡한 칸을 비워야 하는 시점도 두 해의 선택에 포함된다.
    maps = []
    for parent in parents:
        by_bay = [set() for _ in graph]
        for a, b, g, v in parent:
            by_bay[v].add((a, b, raw["K"][g][0][1]))
        maps.append(by_bay)
    fixed = [set.intersection(*(m[v] for m in maps)) for v in range(n)]
    model = cp_model.CpModel()
    x = {}
    for v in range(1, n):
        for item in sorted(set.union(*(m[v] for m in maps))):
            if item in fixed[v]:
                x[v, item] = 1
            else:
                bit = model.new_bool_var("")
                model.add_hint(bit, int(item in maps[0][v]))
                x[v, item] = bit
    net = defaultdict(list)
    stays = defaultdict(list)
    after = defaultdict(list)
    jobs = defaultdict(list)
    for (v, (a, b, d)), bit in x.items():
        net[a, d].append(bit)
        net[b, d].append(-bit)
        jobs[a, v].append(bit)
        jobs[b, v].append(bit)
        for p in range(a, b):
            after[p, v].append(bit)
        for p in range(a + 1, b):
            stays[p, v].append(bit)
    demand = Counter()
    for (o, d), q in raw["K"]:
        demand[o, d] += q
        demand[d, d] -= q
    for key in net.keys() | demand.keys():
        model.add(sum(net[key]) == demand[key])
    for bits in after.values():
        if len(bits) > 1:
            model.add(sum(bits) <= 1)
    price = []
    for p in range(ports):
        blocked = {v for v, s in enumerate(maps[0]) if any(a < p < b for a, b, d in s)}
        _, depth = access_tree(graph, blocked)
        active = [model.new_constant(1)] + [model.new_bool_var("") for _ in range(1, n)]
        used = {v for v, s in enumerate(maps[0]) if any(a == p or b == p for a, b, d in s)}
        # 각 칸에서 같은 거리인 모든 최단 출구를 후보로 둔다.
        for v in sorted(range(1, n), key=depth.__getitem__, reverse=True):
            prev = [u for u in graph[v] if depth[u] + 1 == depth[v]]
            model.add_bool_or([active[v].Not(), *(active[u] for u in prev)])
            if stays[p, v]:
                model.add(active[v] + sum(stays[p, v]) <= 1)
            if jobs[p, v]:
                model.add(sum(jobs[p, v]) <= 2 * active[v])
                price.append((raw["F"] + depth[v]) * sum(jobs[p, v]))
            model.add_hint(active[v], int(v in used))
            if v in used:
                choices = [u for u in prev if u not in blocked]
                if choices:
                    used.add(choices[0])
    model.minimize(sum(price))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    seconds = deadline - time.monotonic() - 0.2
    if seconds <= 0.05:
        return [], "BUILD_BUDGET"
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return [], solver.status_name(status)
    result = [(*item, v) for (v, item), bit in x.items() if solver.value(bit)]
    return restore_groups(raw, result), solver.status_name(status)
