"""두 완성 해에서 얻은 칸별 운송 일정을 골라 하나의 항해로 조립한다."""

import json
import random
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

from chain_engine import refine
from chain_select import improve, transport_legs


def access_tree(graph, blocked):
    """현재 통과 차량을 피해 갈 수 있는 칸을 먼저 잇고 나머지 칸을 나중에 붙인다."""
    n = len(graph)
    parent, distance = [-1] * n, [0] * n
    parent[0] = 0
    queue = deque([0])
    order = [0]
    for restricted in (True, False):
        if not restricted:
            queue.extend(order)
        while queue:
            node = queue.popleft()
            for v in graph[node]:
                if parent[v] >= 0 or (restricted and v in blocked):
                    continue
                parent[v], distance[v] = node, distance[node] + 1
                queue.append(v)
                order.append(v)
    return parent, distance


def calendars(n, legs):
    slots = [[] for _ in range(n)]
    for a, b, g, v in legs:
        slots[v].append((a, b, g))
    return [tuple(sorted(s)) for s in slots]


def combine(raw, parents, deadline, seed):
    from ortools.sat.python import cp_model

    n, ports = raw["N"], raw["P"]
    graph = [[] for _ in range(n)]
    for u, v in raw["E"]:
        graph[u].append(v)
        graph[v].append(u)
    primary = parents[0]
    trees = [access_tree(graph, {v for a, b, g, v in primary if a < p < b}) for p in range(ports)]
    sheets = [calendars(n, schedule) for schedule in parents]
    _, depth = access_tree(graph, set())
    by_depth = defaultdict(list)
    for v in range(1, n):
        by_depth[depth[v]].append(v)
    rng = random.Random(seed)
    model = cp_model.CpModel()
    bits, values, balance = {}, {}, defaultdict(list)
    cost = []
    active = [[model.new_bool_var("") for _ in range(n)] for p in range(ports)]
    for v in range(1, n):
        nearby = [
            w for d in range(max(1, depth[v] - 3), depth[v] + 4) for w in by_depth[d] if w != v
        ]
        donors = [v, *graph[v], *rng.sample(nearby, min(6, len(nearby)))]
        alternatives = list(dict.fromkeys(s[w] for w in donors if w for s in sheets))
        if () not in alternatives:
            alternatives.append(())
        values[v] = alternatives
        bits[v] = [model.new_bool_var("") for _ in alternatives]
        model.add_exactly_one(bits[v])
        original = alternatives.index(sheets[0][v])
        for i, (calendar, chosen) in enumerate(zip(alternatives, bits[v])):
            model.add_hint(chosen, int(i == original))
            weight = 0
            changes = defaultdict(int)
            for a, b, g in calendar:
                changes[g, a] += 1
                changes[g, b] -= 1
                weight += 2 * raw["F"] + trees[a][1][v] + trees[b][1][v]
            cost.append(weight * chosen)
            for k, q in changes.items():
                if q:
                    balance[k].append(q * chosen)
        for p in range(ports):
            through = [x for s, x in zip(alternatives, bits[v]) if any(a < p < b for a, b, g in s)]
            service = [
                x for s, x in zip(alternatives, bits[v]) if any(p == a or p == b for a, b, g in s)
            ]
            # 하위 칸에서 작업하는 항구에만 상위 칸을 비운다.
            if through:
                model.add(sum(through) + active[p][v] <= 1)
            if service:
                model.add(active[p][v] >= sum(service))
            u = trees[p][0][v]
            if u:
                model.add(active[p][u] >= active[p][v])
    for g, ((o, d), q) in enumerate(raw["K"]):
        for p in range(ports):
            model.add(sum(balance[g, p]) == (q if p == o else -q if p == d else 0))
    for p, (tree, dist) in enumerate(trees):
        used = {v for a, b, g, v in primary if p == a or p == b}
        for v in sorted(range(1, n), key=dist.__getitem__, reverse=True):
            if v in used:
                used.add(tree[v])
        for v in range(n):
            model.add_hint(active[p][v], int(v in used))
    model.minimize(sum(cost))
    seconds = deadline - time.monotonic() - 0.25
    if seconds <= 0.1:
        return [], "model_build_budget"
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return [], solver.status_name(status)
    legs = [
        (a, b, g, v)
        for v in bits
        for i, x in enumerate(bits[v])
        if solver.value(x)
        for a, b, g in values[v][i]
    ]
    return legs, solver.status_name(status)


def main():
    src, dst, end, seed = sys.argv[1:]
    start = time.monotonic()
    deadline, seed = float(end), int(seed)
    budget = deadline - start
    raw = json.loads(Path(src).read_text())
    from engine_policy import features, predict

    primary = predict(features(raw), json.loads(Path("engine_policy.json").read_text()))
    # 대체 출입로를 탐색한 해를 독립적으로 만든다. 목표 항구·문제 번호에 의존하지 않는다.
    secondary = "detour" if primary != "detour" else "segments"
    target = Path(dst).resolve()
    rows = []
    for label, method, until, trial_seed in [
        ("short", secondary, start + 0.19 * budget, seed + 1009),
        ("main", primary, start + 0.83 * budget, seed),
    ]:
        output = target.with_name(label + ".json")
        run = subprocess.run(
            [
                sys.executable,
                "ship_solver.py",
                str(Path(src).resolve()),
                str(output),
                str(until),
                str(trial_seed),
                "open",
            ],
            cwd=Path("engines") / method,
        )
        if run.returncode == 0:
            rows.append(json.loads(output.read_text()))
    if not rows:
        raise RuntimeError("두 초기 탐색기 모두 해 반환에 실패했습니다.")
    rows.sort(key=lambda r: r["cost"])
    best = rows[0]
    sys.path.insert(0, str((Path("engines") / primary).resolve()))
    from official_util import check_feasibility

    parents = [transport_legs(raw, row["solution"]) for row in rows]
    trace = dict(stage="calendar_pool", parent_costs=[row["cost"] for row in rows])
    if all(parents) and time.monotonic() < deadline - 4:
        legs, status = combine(raw, parents, deadline - min(5.0, budget * 0.035), seed)
        trace["status"] = status
        if legs:
            result = refine(raw["N"], raw["P"], raw["F"], raw["E"], legs, 0.0, seed)
            trace["combined_cost"] = result["cost"]
            if result["cost"] < best["cost"]:
                plan = dict(enumerate(result["moves"]))
                audit = check_feasibility(raw, plan)
                assert audit["feasible"] and audit["obj"] + raw["LB"] == result["cost"]
                best.update(cost=result["cost"], solution=plan)
    best["trace"].append(trace)
    best = improve(raw, best, deadline, seed)
    Path("choice.txt").write_text(primary + "+" + secondary)
    target.write_text(json.dumps(best))


if __name__ == "__main__":
    main()
