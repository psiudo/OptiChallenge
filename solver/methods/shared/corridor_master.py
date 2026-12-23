"""항구별 통로만 고정하고 전 차량의 주차 칸을 다시 배정한다."""

import random
import time
from collections import defaultdict

from berth_geometry import Geometry, calendars
from calendar_matching import port_corridors


def optimize(ship, sheets, rng, deadline, seed, release=None):
    from ortools.linear_solver import pywraplp
    from ortools.sat.python import cp_model

    trunk, opened, price = port_corridors(ship, sheets, rng, release)
    types = defaultdict(list)
    old = set()
    for bay, sheet in enumerate(sheets):
        for a, b, g in sheet:
            types[a, b].append(g)
            old.add((bay, a, b))
    # 같은 승·하선 항구 쌍은 자리 선정 비용이 같다. 실제 수요 번호는 끝에서 복원한다.
    lp = pywraplp.Solver.CreateSolver("GLOP")
    capacity = {}
    demand = {pair: lp.Constraint(len(groups), len(groups)) for pair, groups in types.items()}
    options = []
    objective = lp.Objective()
    for bay in range(1, len(sheets)):
        busy = int(trunk[bay - 1])
        accessible = int(opened[bay - 1])
        for a, b in types:
            if ((1 << b) - (1 << (a + 1))) & busy or accessible & ((1 << a) | (1 << b)) != (
                (1 << a) | (1 << b)
            ):
                continue
            item = (bay, a, b)
            cost = int(price[a, bay - 1] + price[b, bay - 1])
            x = lp.NumVar(0.0, 1.0, "")
            demand[a, b].SetCoefficient(x, 1.0)
            for p in range(a, b):
                if (bay, p) not in capacity:
                    capacity[bay, p] = lp.Constraint(0.0, 1.0)
                capacity[bay, p].SetCoefficient(x, 1.0)
            objective.SetCoefficient(x, cost)
            options.append((item, cost, x))
    remaining = deadline - time.monotonic()
    if remaining < 0.18:
        return None, {"status": "model_time"}
    objective.SetMinimization()
    lp.SetTimeLimit(max(30, int(remaining * 380)))
    status = lp.Solve()
    if status != lp.OPTIMAL:
        return None, {"status": "LP_" + str(status)}
    vals = [v.solution_value() for _, _, v in options]
    diff = sum(1 for value in vals if 1e-6 < value < 1.0 - 1e-6)
    record = dict(lp=round(objective.Value(), 3), fractional=diff, options=len(vals))
    if not diff:
        chosen = [item for (item, _, _), v in zip(options, vals) if v > 0.5]
        record["status"] = "integral"
    else:
        # LP에 실제로 쓰인 자리와 기존 차량 위치를 보존한다. 나머지 중 가격이 낮은 대안도 남긴다.
        model = cp_model.CpModel()
        by_type = defaultdict(list)
        by_leg = defaultdict(list)
        choices = {}
        amount = []
        candidate_indices = defaultdict(list)
        keep = set()
        for i, ((bay, a, b), cost, var) in enumerate(options):
            if vals[i] > 1e-6 or (bay, a, b) in old:
                keep.add(i)
            else:
                candidate_indices[a, b].append((var.reduced_cost(), rng.random(), i))
        for kind, zeros in candidate_indices.items():
            keep.update(i for _, __, i in sorted(zeros)[: max(4, len(types[kind]))])
        for i in sorted(keep):
            (v, a, b), cost, _ = options[i]
            bit = model.new_bool_var("")
            choices[v, a, b] = bit
            by_type[a, b].append(bit)
            for p in range(a, b):
                by_leg[v, p].append(bit)
            amount.append(cost * bit)
            model.add_hint(bit, int((v, a, b) in old))
        for k, ids in by_type.items():
            model.add(sum(ids) == len(types[k]))
        for ids in by_leg.values():
            if len(ids) > 1:
                model.add_at_most_one(ids)
        model.minimize(sum(amount))
        budget = deadline - time.monotonic() - 0.07
        if budget < 0.04:
            return None, dict(record, status="round_time")
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = seed
        solver.parameters.max_time_in_seconds = budget
        status = solver.solve(model)
        record["status"] = solver.status_name(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, record
        chosen = [k for k, v in choices.items() if solver.value(v)]
    placed = [[] for _ in sheets]
    for v, a, b in sorted(chosen):
        placed[v].append((a, b, types[a, b].pop()))
    assert not any(types.values())
    route = ship.decode(placed)
    assert route
    return (route, placed), record


def repair(raw, answer, end, seed):
    if raw["N"] > 180 or raw["P"] > 30:
        return []
    try:
        sheets = calendars(raw, answer["solution"])
    except ValueError:
        return []
    rng = random.Random(seed)
    ship = Geometry(raw)
    if not ship.decode(sheets):
        return []
    history = []
    for i in range(12):
        now = time.monotonic()
        if now > end - 0.27:
            break
        for adjacency in ship.graph:
            rng.shuffle(adjacency)
        move, info = optimize(
            ship, sheets, rng, min(end, now + max(0.65, min(3.2, (end - now) * 0.46))), seed + i
        )
        before = answer["cost"] - raw["LB"]
        if move and move[0]["objective"] < before:
            route, sheets = move
            answer.update(cost=route["objective"] + raw["LB"], solution=route["solution"])
        history.append(dict(**info, before=before, after=answer["cost"] - raw["LB"]))
    return history
