"""만선 수요만큼 칸을 남긴 얕은 도면과 전체 도면에서 독립적인 항해를 만든다."""

import json
import sys
import time
from collections import deque
from pathlib import Path


def select_bays(raw, compact):
    """입구로 가는 최단길이 끊기지 않게 거리순으로 칸을 남긴다."""
    size = raw["N"]
    demand = [0] * raw["P"]
    for (origin, destination), count in raw["K"]:
        demand[origin] += count
        demand[destination] -= count
    onboard = peak = 0
    for change in demand:
        onboard += change
        peak = max(peak, onboard)
    spare = size - 1 - peak
    if not compact or spare < 2:
        return list(range(size))
    graph = [[] for _ in range(size)]
    for a, b in raw["E"]:
        graph[a].append(b)
        graph[b].append(a)
    depth = [-1] * size
    depth[0] = 0
    queue = deque([0])
    while queue:
        a = queue.popleft()
        for b in graph[a]:
            if depth[b] < 0:
                depth[b] = depth[a] + 1
                queue.append(b)
    assert min(depth) >= 0
    keep = 1 + peak + spare // 2
    nearest = sorted(range(size), key=lambda v: (depth[v], v))[:keep]
    return sorted(nearest)


def initial_voyage(raw, bays, reverse, seed, seconds):
    from bidirectional import forward_plan, reversed_demand
    from official_util import check_feasibility
    from port_engine import Ship

    case, groups = reversed_demand(raw) if reverse else (raw, None)
    index = {v: i for i, v in enumerate(bays)}
    edges = [[index[a], index[b]] for a, b in raw["E"] if a in index and b in index]
    cargo = [[o, d, q] for (o, d), q in case["K"]]
    ship = Ship(len(bays), case["P"], case["F"], edges, cargo)
    run = ship.solve(seconds, seed, len(cargo), True, [], [], [], -1, -1, False)
    plan = {
        int(p): [([bays[v] for v in road], g) for road, g in moves]
        for p, moves in run["solution"].items()
    }
    if reverse:
        plan = forward_plan(plan, raw["P"], groups)
    check = check_feasibility(raw, plan)
    assert check["feasible"] and check["obj"] + raw["LB"] == run["total_cost"]
    return dict(cost=run["total_cost"], solution=plan, trace=[])


def main():
    import bidirectional
    import discharge

    original = bidirectional.construct
    budget = float(sys.argv[3]) - time.monotonic()
    competitors = []

    def construct(src, dst, deadline, seed, method):
        if dst.name != "main.json":
            return original(src, dst, deadline, seed, method)
        raw = json.loads(src.read_text())
        all_bays = select_bays(raw, False)
        near = select_bays(raw, True)
        # 가장 좋은 초기 해만 후속 조합에 전달한다. 축소 도면으로 승부를 강제하지 않는다.
        incumbent = original(src, dst, deadline - budget * 0.12, seed, method)
        proposals = (
            [(all_bays, True), (near, False)]
            if near != all_bays
            else [(all_bays, True), (all_bays, False)]
        )
        if near != all_bays:
            proposals += [(near, True), (all_bays, False)]
        entrants = [(incumbent, "primary")] if incumbent else []
        for i, (bays, reverse) in enumerate(proposals):
            seconds = (deadline - time.monotonic() - 0.20) / (len(proposals) - i)
            if seconds < 0.12:
                break
            row = initial_voyage(raw, bays, reverse, seed + 373 + i // 2, seconds)
            label = ("reverse" if reverse else "forward") + (
                "_near" if len(bays) < len(all_bays) else "_all"
            )
            competitors.append(
                dict(name=label, bays=len(bays) - 1, cost=row["cost"], seconds=seconds)
            )
            entrants.append((row, label))
        best, winner = min(entrants, key=lambda pair: pair[0]["cost"])
        competitors.append(
            dict(
                name="selection",
                incumbent=incumbent["cost"] if incumbent else None,
                winner=winner,
                cost=best["cost"],
            )
        )
        return best

    bidirectional.construct = construct
    discharge.main()
    dest = Path(sys.argv[2])
    answer = json.loads(dest.read_text())
    answer["trace"].append(dict(stage="deck_selection", candidates=competitors))
    dest.write_text(json.dumps(answer))


if __name__ == "__main__":
    main()
