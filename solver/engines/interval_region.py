"""저장한 항해의 한 구역에서 운송 구간의 분할 시점과 적재 위치를 함께 고친다."""

import time
from collections import defaultdict

from voyage_graph import corridor, graph_data, total_cost


class GurobiRegion:
    """Gurobi 모형을 만들고 닫는 얇은 껍데기.

    gurobipy에 딸린 무료 라이선스로 돈다. 변수와 제약이 각각 2,000개를 넘으면 풀 수 없다.
    """

    def __init__(self):
        import gurobipy as gp

        self.gp = gp
        self.environment = gp.Env(empty=True)
        self.environment.setParam("OutputFlag", 0)
        self.environment.start()
        self.model = gp.Model(env=self.environment)

    def new_bool_var(self, name):
        return self.model.addVar(vtype=self.gp.GRB.BINARY, name=name)

    def add_hint(self, variable, value):
        variable.Start = value

    def add(self, expression):
        if isinstance(expression, bool):
            if not expression:
                raise ValueError("고정한 경계 조건이 모순됨")
            return
        self.model.addConstr(expression)

    def minimize(self, expression):
        self.model.setObjective(expression, self.gp.GRB.MINIMIZE)

    def close(self):
        self.model.dispose()
        self.environment.dispose()


def shore_plan(raw, solution):
    """출항 배치는 보존하되 모든 이동을 최단경로 하역·적재로 다시 구성한다.

    내부 이동이 두 번의 출입으로 바뀌므로 비용이 늘 수 있다. 변환 비용을 따로
    측정해야 하며, 변환 전의 좋은 계획을 최종 반환 후보에서 버리면 안 된다.
    """
    _, order, parents = graph_data(raw)
    before = [-1] * raw["N"]
    answer = {}
    for p in range(raw["P"]):
        after = before[:]
        for path, k in solution.get(p, solution.get(str(p), [])):
            if path[0]:
                after[path[0]] = -1
            if path[-1]:
                after[path[-1]] = k
        stays = [before[n] >= 0 and before[n] == after[n] for n in range(raw["N"])]
        terminals = {n for n in range(1, raw["N"]) if before[n] != after[n]}
        opened = corridor(raw, parents, order, stays, terminals)
        paths = {0: [0]}
        for n in order[1:]:
            if n in opened:
                parent = next(u for u in parents[n] if u in paths)
                paths[n] = paths[parent] + [n]
        routes = [(paths[n][::-1], before[n]) for n in order[1:] if n in opened and before[n] >= 0]
        routes += [
            (paths[n], after[n]) for n in reversed(order[1:]) if n in opened and after[n] >= 0
        ]
        answer[p] = routes
        before = after
    return answer


def interval_state(raw, solution):
    starts, x, z, reach = {}, set(), defaultdict(int), {}
    for p in range(raw["P"]):
        reach[p] = {0}
        for path, k in solution.get(p, solution.get(str(p), [])):
            reach[p].update(path)
            if path[0]:
                a = starts.pop(path[0])
                if a >= p or path[-1] != 0:
                    raise ValueError("항구 안 중복 이동 또는 내부 이동이 포함됨")
                x.add((a, p, path[0]))
                destination = raw["K"][k][0][1]
                if p < destination:
                    z[a, p, destination] += 1
            else:
                starts[path[-1]] = p
    if starts:
        raise ValueError("마지막 항구 이후 남은 차량")
    _, order, parents = graph_data(raw)
    for p in range(raw["P"]):
        occupied = {n for a, b, n in x if a < p < b}
        for n in order[1:]:
            if n not in occupied and any(u in reach[p] for u in parents[n]):
                reach[p].add(n)
    return x, z, reach


def reconstruct(raw, selected, split_values, order, parents):
    demand = defaultdict(list)
    for k, ((a, b), quantity) in enumerate(raw["K"]):
        demand[a, b].extend([k] * quantity)
    for a, b, c in sorted(split_values, key=lambda key: key[2] - key[0], reverse=True):
        for _ in range(split_values[a, b, c]):
            k = demand[a, c].pop()
            demand[a, b].append(k)
            demand[b, c].append(k)
    occupied = [-1] * raw["N"]
    answer = {}
    for p in range(raw["P"]):
        stay = {n for a, b, n in selected if a < p < b}
        paths = {0: [0]}
        for n in order[1:]:
            available = [u for u in parents[n] if u in paths]
            if n not in stay and available:
                paths[n] = paths[available[0]] + [n]
        leaves = {n for a, b, n in selected if b == p}
        loads = {n: b for a, b, n in selected if a == p}
        routes = []
        for n in order[1:]:
            if n in leaves:
                routes.append((paths[n][::-1], occupied[n]))
                occupied[n] = -1
        for n in reversed(order[1:]):
            if n in loads:
                k = demand[p, loads[n]].pop()
                routes.append((paths[n], k))
                occupied[n] = k
        answer[p] = routes
    return answer


def improve_intervals(raw, solution, region, seconds, seed):
    started = time.perf_counter()
    old_cost = total_cost(raw, solution)
    distance, order, parents = graph_data(raw)
    initial_x, initial_z, initial_r = interval_state(raw, solution)
    pairs = [(a, b) for a in range(raw["P"] - 1) for b in range(a + 1, raw["P"])]
    splits = [(a, b, c) for a, c in pairs for b in range(a + 1, c)]
    model = GurobiRegion()
    grb = model.model
    x = {
        (a, b, n): model.new_bool_var(f"x{a}_{b}_{n}")
        if n in region
        else int((a, b, n) in initial_x)
        for a, b in pairs
        for n in range(1, raw["N"])
    }
    z = {key: grb.addVar(lb=0, ub=raw["N"] - 1, vtype=model.gp.GRB.INTEGER) for key in splits}
    r = {
        (p, n): model.new_bool_var(f"r{p}_{n}") if n in region and n else int(n in initial_r[p])
        for p in range(1, raw["P"] - 1)
        for n in range(raw["N"])
    }
    quantities = defaultdict(int)
    for (a, b), q in raw["K"]:
        quantities[a, b] += q
    for a, b in pairs:
        model.add(
            sum(x[a, b, n] for n in range(1, raw["N"]))
            + sum(z[a, q, b] for q in range(a + 1, b))
            - sum(z[q, a, b] for q in range(a))
            - sum(z[a, b, q] for q in range(b + 1, raw["P"]))
            == quantities[a, b]
        )
    for p in range(1, raw["P"] - 1):
        for n in range(1, raw["N"]):
            model.add(sum(x[a, p, n] for a in range(p)) <= r[p, n])
            model.add(sum(x[p, b, n] for b in range(p + 1, raw["P"])) <= r[p, n])
            model.add(
                sum(x[a, b, n] for a in range(p) for b in range(p + 1, raw["P"])) + r[p, n] <= 1
            )
            model.add(r[p, n] <= sum(r[p, u] for u in parents[n]))
    objective = sum(2 * (raw["F"] + distance[n]) * variable for (_, _, n), variable in x.items())
    model.minimize(objective)
    for key, variable in x.items():
        if not isinstance(variable, int):
            model.add_hint(variable, int(key in initial_x))
    for key, variable in z.items():
        model.add_hint(variable, initial_z.get(key, 0))
    for (p, n), variable in r.items():
        if not isinstance(variable, int):
            model.add_hint(variable, int(n in initial_r[p]))
    grb.update()
    result = dict(
        solution=solution,
        total_cost=old_cost,
        variables=grb.NumVars,
        constraints=grb.NumConstrs,
        status="REGION_TOO_LARGE",
    )
    if grb.NumVars <= 2000 and grb.NumConstrs <= 2000:
        grb.Params.Threads = 1
        grb.Params.Seed = seed
        grb.Params.MIPFocus = 1
        grb.Params.TimeLimit = max(0.001, seconds - (time.perf_counter() - started) - 0.12)
        grb.optimize()
        result.update(status=str(grb.Status), branches=grb.NodeCount)
        if grb.SolCount and grb.ObjVal < old_cost - 0.5:
            selected = {
                key
                for key, variable in x.items()
                if (variable if isinstance(variable, int) else variable.X) > 0.5
            }
            counts = {key: int(round(variable.X)) for key, variable in z.items()}
            improved = reconstruct(raw, selected, counts, order, parents)
            cost = total_cost(raw, improved)
            if cost != round(grb.ObjVal):
                raise AssertionError("공동 운송 구간 모형과 경로 비용 불일치")
            result.update(solution=improved, total_cost=cost)
    model.close()
    result["wall_seconds"] = time.perf_counter() - started
    return result
