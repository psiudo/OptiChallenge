"""부두에 내렸다 다시 탄 차량의 앞뒤 체류를 하나로 잇고, 주변 차량의 칸까지 함께 정한다."""

import time
from collections import Counter


def repair(raw, answer, deadline, seed):
    from berth_geometry import Geometry
    from calendar_pool import access_tree
    from chain_select import transport_legs
    from ortools.sat.python import cp_model
    from parent_mix import restore_groups

    legs = transport_legs(raw, answer["solution"])
    if not legs:
        return []
    n, ports = raw["N"], raw["P"]
    demands = raw["K"]
    count = Counter()
    previous = [set() for _ in range(n)]
    port_open = []
    ship = Geometry(raw)
    for a, b, g, v in legs:
        t = (a, b, demands[g][0][1])
        count[t] += 1
        previous[v].add(t)
    for p in range(ports):
        blocked = {v for v, sheet in enumerate(previous) if any(a < p < b for a, b, d in sheet)}
        _, levels = access_tree(ship.graph, blocked)
        port_open.append(levels)
    pairs = []
    for left in count:
        a, p, d = left
        if p == d:
            continue
        for right in count:
            if right[0] == p and right[2] == d:
                pairs.append((count[left], -count[right], left, right))
    if not pairs:
        return []
    pairs.sort()
    records = []
    for i, (_, __, left, right) in enumerate(pairs[:2]):
        remaining = deadline - time.monotonic()
        if remaining < 0.3:
            break
        local_end = time.monotonic() + remaining / (min(2, len(pairs)) - i)
        a, p, d = left
        inserted = (a, right[1], d)
        wanted = count.copy()
        wanted[left] -= 1
        wanted[right] -= 1
        wanted[inserted] += 1
        model = cp_model.CpModel()
        assigned = {t: [] for t, q in wanted.items() if q}
        at = [{} for _ in range(n)]
        price = []
        for v in range(1, n):
            # 합칠 구간은 어느 칸에나 들어갈 수 있다. 주변 칸의 일정도 동시에 풀어 빈자리를 만든다.
            nearby = {v, *ship.graph[v]}
            for u in ship.graph[v]:
                nearby.update(ship.graph[u])
            choices = set.union(*(previous[w] for w in nearby)) | {inserted}
            for t in sorted(choices & assigned.keys()):
                bit = model.new_bool_var("")
                at[v][t] = bit
                assigned[t].append(bit)
                o, b, _ = t
                price.append((2 * raw["F"] + port_open[o][v] + port_open[b][v]) * bit)
                model.add_hint(bit, int(t in previous[v]))
        for t, bits in assigned.items():
            model.add(sum(bits) == wanted[t])
        for port, depth in enumerate(port_open):
            reach = [model.new_constant(1)] + [model.new_bool_var("") for v in range(1, n)]
            for v in range(1, n):
                sailing = [bit for (o, b, dest), bit in at[v].items() if o <= port < b]
                if len(sailing) > 1:
                    model.add_at_most_one(sailing)
                stay = [bit for (o, b, dest), bit in at[v].items() if o < port < b]
                if stay:
                    model.add(sum(stay) + reach[v] <= 1)
                service = [bit for (o, b, dest), bit in at[v].items() if o == port or b == port]
                if service:
                    model.add(sum(service) <= 2 * reach[v])
                parents = [reach[u] for u in ship.graph[v] if depth[u] + 1 == depth[v]]
                model.add_bool_or([reach[v].Not(), *parents])
        model.add(sum(price) < answer["cost"])
        model.minimize(sum(price))
        seconds = local_end - time.monotonic() - 0.10
        if seconds < 0.04:
            continue
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = seconds
        solver.parameters.random_seed = seed + i
        status = solver.solve(model)
        record = dict(left=left, right=right, status=solver.status_name(status))
        records.append(record)
        if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            continue
        chosen = [(*t, v) for v in range(1, n) for t, bit in at[v].items() if solver.value(bit)]
        decoded = restore_groups(raw, chosen)
        sheets = [[] for _ in range(n)]
        for o, b, g, v in decoded:
            sheets[v].append((o, b, g))
        route = ship.decode(sheets)
        assert (
            route
            and route["objective"] + raw["LB"] <= round(solver.objective_value) < answer["cost"]
        )
        record.update(before=answer["cost"], after=route["objective"] + raw["LB"])
        answer.update(cost=record["after"], solution=route["solution"])
        break
    return records
