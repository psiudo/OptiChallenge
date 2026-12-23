"""환적 위치와 차량의 주차 칸, 각 항구의 우회 경로를 한 모형에서 정한다."""

import time
from collections import Counter, defaultdict

from berth_geometry import Geometry, calendars
from gate_split import alternatives
from ortools.sat.python import cp_model


def joint(raw, original, seed, deadline, slack=2):
    ship = Geometry(raw)
    options = alternatives(raw)
    if not options:
        return {"status": "NO_GATE_CONFLICT"}, None
    try:
        sheets = calendars(raw, original["solution"])
    except ValueError:
        # 선내 이동은 새 모형의 시작 힌트로 쓸 수 없다. 입력 수요와 비용 상한만 사용한다.
        sheets = None
    costs = round(original["cost"])
    known = Counter((o, d) for sheet in (sheets or []) for o, d, _ in sheet)
    base = Counter()
    for (o, d), count in raw["K"]:
        base[o, d] += count
    model = cp_model.CpModel()
    split = {item: model.new_bool_var("") for item in options}
    model.add_exactly_one(split.values())
    sizes = defaultdict(list)
    for (g, p), bit in split.items():
        (o, d), _ = raw["K"][g]
        sizes[o, d].append(-bit)
        sizes[o, p].append(bit)
        sizes[p, d].append(bit)
        prediction = base.copy()
        prediction[o, d] -= 1
        prediction[o, p] += 1
        prediction[p, d] += 1
        if sheets is not None:
            model.add_hint(bit, int(prediction == known))
    bands = sorted(base.keys() | sizes.keys())
    bays = range(1, raw["N"])
    hints = [{(o, d) for o, d, _ in s} for s in sheets] if sheets is not None else None
    assigned = {t: {v: model.new_bool_var("") for v in bays} for t in bands}
    for t, cells in assigned.items():
        model.add(sum(cells.values()) == base[t] + sum(sizes[t]))
        for v, bit in cells.items():
            if hints is not None:
                model.add_hint(bit, int(t in hints[v]))

    # 목적지는 구간이 같으면 서로 바꿀 수 있다. 원래 수요 번호는 경로 복원 때 돌려준다.
    price = [2 * ship.depth[v] * bit for cells in assigned.values() for v, bit in cells.items()]
    full = raw["N"] - 1
    for p in range(raw["P"]):
        stay = [assigned[o, d] for o, d in bands if o < p < d]
        leave = [assigned[o, d] for o, d in bands if d == p]
        load = [assigned[o, d] for o, d in bands if o == p]
        reach = [
            [model.new_constant(1)] + [model.new_bool_var("") for _ in bays]
            for _ in range(slack + 1)
        ]
        for v in bays:
            fixed = sum(row[v] for row in stay)
            departing = sum(row[v] for row in leave)
            boarding = sum(row[v] for row in load)
            model.add(fixed + departing <= 1)
            model.add(fixed + boarding <= 1)
            model.add(reach[-1][v] + fixed <= 1)
            for served in (departing, boarding):
                model.add(served <= reach[-1][v])
                for k in range(slack):
                    extra = model.new_bool_var("")
                    model.add(extra >= served - reach[k][v])
                    price.append(extra)
            for k in range(slack + 1):
                parents = []
                if k:
                    parents.append(reach[k - 1][v])
                    model.add_implication(reach[k - 1][v], reach[k][v])
                for u in ship.graph[v]:
                    prior = k + ship.depth[v] - ship.depth[u] - 1
                    if prior >= 0:
                        parents.append(reach[prior][u])
                model.add_bool_or([reach[k][v].Not(), *parents])
        # 만선으로 들어오거나 떠나면 입구 이웃 중 적어도 하나에서 작업해야 한다.
        onboard = lambda leg: sum(q for (o, d), q in raw["K"] if o <= leg < d)
        for leg, jobs in ((p - 1, leave), (p, load)):
            if jobs and onboard(leg) == full:
                count = sum(row[v] for row in jobs for v in bays)
                active = model.new_bool_var("")
                model.add(count >= 1).only_enforce_if(active)
                model.add(count == 0).only_enforce_if(active.Not())
                model.add(sum(row[v] for row in jobs for v in ship.graph[0]) >= active)
    moves = 2 * (sum(q for _, q in raw["K"]) + 1)
    model.add(sum(price) <= costs - moves * raw["F"] - 1)
    model.minimize(sum(price))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    left = deadline - time.monotonic() - 0.40
    if left < 0.1:
        return {"status": "BUILD_BUDGET"}, None
    solver.parameters.max_time_in_seconds = left
    status = solver.solve(model)
    info = dict(
        status=solver.status_name(status),
        branches=solver.num_branches,
        distance_bound=solver.best_objective_bound,
        solver_seconds=solver.wall_time,
        slack=slack,
        options=len(options),
    )
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return info, None
    ((chosen, transfer),) = [k for k, bit in split.items() if solver.value(bit)]
    labels = defaultdict(list)
    for g, ((o, d), q) in enumerate(raw["K"]):
        labels[o, d].extend([g] * (q - int(g == chosen)))
        if g == chosen:
            labels[o, transfer].append(g)
            labels[transfer, d].append(g)
    new = [[] for _ in ship.graph]
    for (o, d), cells in assigned.items():
        for v, bit in cells.items():
            if solver.value(bit):
                new[v].append((o, d, labels[o, d].pop()))
    route = ship.decode(new)
    assert route and route["moves"] == moves and route["distance"] <= round(solver.objective_value)
    info.update(group=chosen, port=transfer, distance=route["distance"])
    return info, route
