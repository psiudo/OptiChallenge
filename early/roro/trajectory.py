"""다른 차량의 통행을 보존하면서 한 차량의 연속 두 이동을 합친다.

한 항구 안에서 A→B, B→C로 움직인 차량을 A→C 한 번으로 옮길 수 있는지
확인한다. 이동 시점을 앞당기거나 늦출 때 A와 C가 다른 차량의 길을 막아서는
안 된다. 출항 배치는 그대로이므로 다음 항구의 계획은 바뀌지 않는다.
"""

from collections import defaultdict, deque
from dataclasses import dataclass

from .budget import Deadline
from .problem import EMPTY, GATE, Problem, Solution


@dataclass
class PortTrace:
    """각 이동 직전의 점유 상태와, 같은 실물 차량의 연속 이동 번호."""

    occupied: list[int]
    pairs: list[tuple[int, int]]
    final: list[int]


def trace_port(initial: list[int], routes: list) -> PortTrace:
    """동일 수요의 차량도 칸으로 구별한다. 임시 하역 차량은 수요별로 연결한다."""
    occupancy = list(initial)
    identities = [node if item != EMPTY else -1 for node, item in enumerate(initial)]
    shore = defaultdict(deque)
    last_move = {}
    next_identity = len(initial)
    occupied, pairs = [], []
    bits = sum(1 << node for node, item in enumerate(initial) if item != EMPTY)
    for index, (path, demand) in enumerate(routes):
        occupied.append(bits)
        source, target = path[0], path[-1]
        if source == GATE:
            if shore[demand]:
                identity = shore[demand].popleft()
            else:
                identity, next_identity = next_identity, next_identity + 1
        else:
            identity = identities[source]
            identities[source] = -1
            occupancy[source] = EMPTY
            bits &= ~(1 << source)
        if identity in last_move:
            pairs.append((last_move[identity], index))
        last_move[identity] = index
        if target == GATE:
            shore[demand].append(identity)
        else:
            identities[target] = identity
            occupancy[target] = demand
            bits |= 1 << target
    return PortTrace(occupied, pairs, occupancy)


def direct_path(problem: Problem, source: int, target: int, occupied: int) -> list[int] | None:
    """현재 빈칸만 통과하는 최단 경로. 내부 이동은 제공 검사기의 방향을 따른다."""
    if source == target:
        return []
    internal = source != GATE and target != GATE
    adjacency = (
        problem.move_adjacency
        if internal and problem.internal_edges == "checker"
        else problem.adjacency
    )
    blocked = occupied | (1 if internal else 0)
    if blocked & (1 << target):
        return None
    parents = [-1] * problem.node_count
    parents[source] = source
    queue = [source]
    for node in queue:
        for neighbor in adjacency[node]:
            if parents[neighbor] != -1 or blocked & (1 << neighbor):
                continue
            parents[neighbor] = node
            if neighbor == target:
                path = [target]
                while path[-1] != source:
                    path.append(parents[path[-1]])
                return path[::-1]
            queue.append(neighbor)
    return None


def merge_pair(
    problem: Problem, routes: list, trace: PortTrace, pair: tuple[int, int], deadline: Deadline
) -> tuple[list, dict] | None:
    """두 이동 사이에서 대기와 직접 이동이 모두 가능한 가장 싼 시점을 찾는다."""
    first, second = pair
    first_path, demand = routes[first]
    second_path, _ = routes[second]
    source, middle, target = first_path[0], first_path[-1], second_path[-1]
    source_bit = 0 if source == GATE else 1 << source
    target_bit = 0 if target == GATE else 1 << target
    touched = [sum(1 << node for node in routes[i][0]) for i in range(first + 1, second)]
    suffix = [0] * (len(touched) + 1)
    for i in range(len(touched) - 1, -1, -1):
        suffix[i] = suffix[i + 1] | touched[i]
    old_cost = 2 * problem.fixed_cost + len(first_path) + len(second_path) - 2
    best_cost, best = old_cost, None
    prefix = 0
    # cut는 원래 이동 번호의 직전이다. first와 second의 이동은 제거한다.
    for cut in range(first, second + 1):
        deadline.check()
        offset = max(0, cut - first - 1)
        if not (prefix & source_bit or suffix[offset] & target_bit):
            own_slot = source if cut == first else middle
            occupied = trace.occupied[cut] & ~(1 << own_slot)
            path = direct_path(problem, source, target, occupied)
            if path is not None:
                cost = problem.fixed_cost + len(path) - 1 if path else 0
                if cost < best_cost:
                    best_cost, best = cost, (cut, path)
        if first < cut < second:
            prefix |= touched[cut - first - 1]
    if best is None:
        return None
    cut, path = best
    changed = []
    for index, route in enumerate(routes):
        if index == cut and path:
            changed.append((path, demand))
        if index not in pair:
            changed.append(route)
    return changed, {
        "saving": old_cost - best_cost,
        "first": first,
        "second": second,
        "cut": cut,
        "before": [first_path, second_path],
        "after": path,
        "demand": demand,
    }


def compress_trajectories(
    problem: Problem, solution: Solution, deadline: Deadline | None = None
) -> tuple[Solution, dict]:
    """비용이 줄어드는 수정만 채택한다. 시간이 끝나면 완료한 수정까지 반환한다."""
    deadline = deadline or Deadline()
    result = {int(port): list(routes) for port, routes in solution.items()}
    occupancy = [EMPTY] * problem.node_count
    statistics = {"pairs_checked": 0, "merges": 0, "saving": 0, "examples": []}
    try:
        for port in range(problem.port_count):
            deadline.check()
            initial = list(occupancy)
            while True:
                trace = trace_port(initial, result[port])
                changed = False
                for pair in trace.pairs:
                    deadline.check()
                    statistics["pairs_checked"] += 1
                    merged = merge_pair(problem, result[port], trace, pair, deadline)
                    if merged is None:
                        continue
                    routes, detail = merged
                    result[port] = routes
                    statistics["merges"] += 1
                    statistics["saving"] += detail["saving"]
                    if len(statistics["examples"]) < 8:
                        statistics["examples"].append({"port": port, **detail})
                    changed = True
                    break  # 수정된 통로와 이동 번호를 다시 계산한다.
                if not changed:
                    occupancy = trace.final
                    break
    except TimeoutError:
        pass
    return result, statistics
