"""혼잡 항구의 빈칸 연결과 수요별 주차 칸 수를 같은 정수모형으로 정한다."""

import random
import time
from collections import defaultdict

import numpy as np
from official_util import check_feasibility
from passage_assignment import PassageAssignment
from passage_solver import finish
from port_transfers import rearrange
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def choose_waves(raw, space, depths, parents, anchors, trees, end):
    """입구 가까운 칸은 개별 변수로, 먼 칸은 같은 비용의 구간 그래프로 묶는다."""
    size = max(k for p, k in anchors)
    by_signature = defaultdict(list)
    for v in range(1, space.n):
        fees = []
        for (o, d), q in raw["K"]:
            loss = 2 * depths[v]
            if trees:
                loss += sum(raw["F"] // 2 for p in range(o + 1, d) if v in trees[p][0])
                loss += sum(raw["F"] // 5 for p in (o, d) if v not in trees[p][2])
            fees.append(loss)
        by_signature[(v if depths[v] <= size else -1, tuple(fees))].append(v)
    classes = [(fees, bays) for (_, fees), bays in by_signature.items()]
    lower = []
    upper = []
    row_indices = []
    col_indices = []
    values = []
    fees = []
    caps = []

    def variable(cost, cap):
        index = len(fees)
        fees.append(cost)
        caps.append(cap)
        return index

    def constraint(terms, lo, hi):
        index = len(lower)
        lower.append(lo)
        upper.append(hi)
        for col, val in terms:
            row_indices.append(index)
            col_indices.append(col)
            values.append(val)

    x = {}
    free = {}
    by_demand = defaultdict(list)
    for j, (price, bays) in enumerate(classes):
        legs = defaultdict(list)
        for g, ((o, d), q) in enumerate(raw["K"]):
            # 혼잡 항구에서 승·하선할 차량은 빈칸 수보다 깊이 들어갈 수 없다.
            if any(p in (o, d) and depths[bays[0]] > k for p, k in anchors):
                continue
            col = variable(price[g], min(q, len(bays)))
            x[j, g] = col
            by_demand[g].append((col, 1))
            for p in range(o, d):
                legs[p].append((col, 1))
        for terms in legs.values():
            constraint(terms, -np.inf, len(bays))
        for p, k in anchors:
            terms = [
                (x[j, g], 1) for g, ((o, d), _) in enumerate(raw["K"]) if o < p < d and (j, g) in x
            ]
            if depths[bays[0]] <= k:
                assert len(bays) == 1
                col = variable(0, 1)
                free[p, bays[0]] = col
                terms.append((col, 1))
            constraint(terms, len(bays), len(bays))
    for g, (_, q) in enumerate(raw["K"]):
        constraint(by_demand[g], q, q)
    for (p, v), col in free.items():
        if 0 in parents[v]:
            continue
        terms = [(col, 1)] + [(free[p, u], -1) for u in parents[v] if (p, u) in free]
        constraint(terms, -np.inf, 0)
    matrix = coo_matrix((values, (row_indices, col_indices)), shape=(len(lower), len(fees))).tocsc()
    remaining = end - time.monotonic() - 0.12
    if remaining < 0.1:
        return None
    result = milp(
        fees,
        integrality=np.ones(len(fees)),
        bounds=Bounds(0, caps),
        constraints=LinearConstraint(matrix, lower, upper),
        options=dict(time_limit=remaining, mip_rel_gap=0.002),
    )
    if result.x is None:
        return None
    counts = np.rint(result.x).astype(int)
    actual = matrix @ counts
    if (
        np.any(actual < lower)
        or np.any(actual > upper)
        or np.any(counts < 0)
        or np.any(counts > caps)
    ):
        return None
    slots = space.color(classes, {k: counts[col] for k, col in x.items()})
    closed = [0] * space.n
    outside = [0] * space.n
    holes = {}
    for p, k in anchors:
        cells = [v for v in range(1, space.n) if (p, v) in free and counts[free[p, v]]]
        assert len(cells) == k
        holes[p] = cells
        for v in range(1, space.n):
            if v in cells:
                closed[v] |= 1 << p
            else:
                outside[v] |= 1 << p
    return slots, closed, outside, holes


def solve(raw, deadline, seed):
    from original_engine import Ship
    from peak_engine import Ship as LockedShip

    n = raw["N"]
    ports = raw["P"]
    supply = [[o, d, q] for (o, d), q in raw["K"]]
    start = time.monotonic()
    budget = deadline - start
    ship = Ship(n, ports, raw["F"], raw["E"], supply)
    space = PassageAssignment(raw)
    depths = {0: 0}
    order = [0]
    for v in order:
        for u in space.graph[v]:
            if u not in depths:
                depths[u] = depths[v] + 1
                order.append(u)
    parents = [[u for u in space.graph[v] if depths[u] < depths[v]] for v in range(n)]
    candidates = sorted(
        (n - 1 - sum(q for o, d, q in supply if o < p < d), p)
        for p in range(1, ports - 1)
        if any(p in (o, d) for o, d, q in supply)
    )
    anchors = sorted((p, k) for k, p in candidates[:5] if 0 < k <= max(8, min(14, n // 9)))
    init_share = 0.12 if anchors else 0.84
    first = ship.solve(
        max(0.001, start + init_share * budget - time.monotonic()),
        seed,
        len(supply),
        True,
        [],
        [],
        [],
        -1,
        -1,
        False,
    )
    trace = [dict(stage="initial", cost=first["total_cost"])]
    best = first
    trials = first["trials"]
    if anchors:
        locked = LockedShip(n, ports, raw["F"], raw["E"], supply)
        trees = space.passages(first, random.Random(seed), 0)
        picked = None
        for variant in range(3):
            if time.monotonic() >= start + 0.28 * budget - 0.4:
                break
            active = anchors if variant < 2 else sorted(sorted(anchors, key=lambda row: row[1])[:2])
            sample = choose_waves(
                raw,
                space,
                depths,
                parents,
                active,
                trees if variant == 1 else None,
                min(start + 0.28 * budget, time.monotonic() + min(5.0, budget * 0.055)),
            )
            if sample is None:
                continue
            slots, closed, outside, holes = sample
            # 짧은 교환 뒤 비교해야 먼 칸을 같은 거리로 묶었을 때의 임의 색칠을 보정할 수 있다.
            trial = locked.solve(
                min(0.5, budget * 0.004),
                seed + variant,
                len(supply),
                True,
                slots,
                [-2] * n,
                [-1] * n,
                -1,
                -1,
                False,
                closed,
                outside,
            )
            trials += trial["trials"]
            if picked is None or trial["total_cost"] < picked[0]:
                picked = trial["total_cost"], trial["slots"], closed, outside, holes
        cost, slots, closed, outside, holes = picked or (
            first["total_cost"],
            first["slots"],
            [0] * n,
            [0] * n,
            {},
        )
        revised = locked.solve(
            max(0.001, start + 0.86 * budget - time.monotonic()),
            seed + 61,
            len(supply),
            True,
            slots,
            [-2] * n,
            [-1] * n,
            -1,
            -1,
            False,
            closed,
            outside,
        )
        trials += revised["trials"]
        best = min((first, revised), key=lambda r: r["total_cost"])
        trace.append(dict(stage="wave", cost=revised["total_cost"], holes=holes, seed_cost=cost))
    checked = check_feasibility(raw, best["solution"])
    assert checked["feasible"] and checked["obj"] + raw["LB"] == best["total_cost"]
    result = finish(raw, best, seed, deadline, start, trace, trials)
    final = rearrange(raw, result["solution"])
    audit = check_feasibility(raw, final)
    assert audit["feasible"]
    if audit["obj"] + raw["LB"] < result["cost"]:
        result.update(cost=audit["obj"] + raw["LB"], solution=final)
    return result
