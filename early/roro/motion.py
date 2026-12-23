"""다른 차량의 작업 순서를 고정하고, 선택한 차량들의 이동을 함께 다시 찾는다.

상태는 고정 작업을 끝낸 개수, 선택한 차량들의 현재 칸, 연속 주행 중인 차량이다.
선택한 차량의 이동은 고정 작업 사이에 끼워 넣는다. 항구 경계에서는 운송 수요를 검사한다.
여러 항구를 함께 풀면 중간 출항 배치도 바뀔 수 있다. 마지막 출항 시에는 수요별 점유 칸을
원래 계획과 맞춰 나머지 항해에 이어 붙인다.
"""

import heapq
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import permutations

from .problem import Problem, Solution
from .validation import normalize_solution, validate_solution

NOT_LOADED = -1
DELIVERED = -2


@dataclass(frozen=True)
class Move:
    """실물 차량 번호를 붙인 기존 이동. demand는 제출 형식의 수요 번호다."""

    port: int
    vehicle: int
    demand: int
    path: tuple[int, ...]


@dataclass(frozen=True)
class VoyageTrace:
    demands: tuple[int, ...]
    arrivals: tuple[tuple[int, ...], ...]
    departures: tuple[tuple[int, ...], ...]
    moves: tuple[tuple[Move, ...], ...]


def trace_voyage(problem: Problem, solution: Solution) -> VoyageTrace:
    """동일 수요의 차량도 항해 내내 추적한다. 항구 시작 상태에는 새 차량의 도착을 반영한다."""
    validate_solution(problem, solution)
    solution = normalize_solution(problem, solution)
    demands, members = [], defaultdict(list)
    for demand_id, demand in enumerate(problem.demands):
        for _ in range(demand.quantity):
            members[demand_id].append(len(demands))
            demands.append(demand_id)
    locations = [NOT_LOADED] * len(demands)
    waiting, occupancy = defaultdict(deque), {}
    arrivals, departures, moves = [], [], []
    for port in range(problem.port_count):
        for demand_id, demand in enumerate(problem.demands):
            if demand.origin == port:
                waiting[demand_id].extend(members[demand_id])
                for vehicle in members[demand_id]:
                    locations[vehicle] = 0
        arrivals.append(tuple(locations))
        port_moves = []
        for path, demand_id in solution[port]:
            source, target = path[0], path[-1]
            vehicle = waiting[demand_id].popleft() if source == 0 else occupancy.pop(source)
            if demands[vehicle] != demand_id:
                raise ValueError("vehicle identity disagrees with cargo demand")
            if target == 0:
                delivered = problem.demands[demand_id].destination == port
                locations[vehicle] = DELIVERED if delivered else 0
                if not delivered:
                    waiting[demand_id].append(vehicle)
            else:
                occupancy[target] = vehicle
                locations[vehicle] = target
            port_moves.append(Move(port, vehicle, demand_id, tuple(path)))
        departures.append(tuple(locations))
        moves.append(tuple(port_moves))
    return VoyageTrace(tuple(demands), tuple(arrivals), tuple(departures), tuple(moves))


def _paths(problem, source, blocked, internal):
    """다른 차량의 현재 칸을 피하는 최단 경로 트리. 내부 이동은 출입구를 통과하지 않는다."""
    adjacency = (
        problem.move_adjacency
        if internal and problem.internal_edges == "checker"
        else problem.adjacency
    )
    if internal:
        blocked |= 1
    parents, distances = [-1] * problem.node_count, [-1] * problem.node_count
    parents[source], distances[source], queue = source, 0, [source]
    for node in queue:
        for other in adjacency[node]:
            if parents[other] < 0 and not (blocked >> other) & 1:
                parents[other] = node
                distances[other] = distances[node] + 1
                queue.append(other)
    return parents, distances


def _route(parents, source, target):
    path = [target]
    while path[-1] != source:
        path.append(parents[path[-1]])
    return tuple(reversed(path))


def repair_window(
    problem: Problem,
    solution: Solution,
    selected: tuple[int, ...],
    first_port: int,
    last_port: int,
    *,
    seconds: float = 0.5,
    buffer_limit: int | None = 8,
    max_states: int = 30_000,
    trace: VoyageTrace | None = None,
    interchangeable: bool = True,
    routing: str = "paths",
) -> dict:
    """차량 1~4대의 연속된 항구 내 이동을 A*로 다시 찾고, 실제 비용이 줄 때만 반환한다.

    원래 사용했던 칸은 모두 후보에 남긴다. buffer_limit은 추가 대기 칸의 수다.
    None이면 모든 칸을 허용한다. routing="edges"는 대기 칸 제한 없이 간선별로 이동한다.
    시간·상태 수 제한으로 끝났다면 최적성은 주장하지 않는다.
    """
    started = time.perf_counter()
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive and finite")
    if not 0 <= first_port <= last_port < problem.port_count:
        raise ValueError("invalid port window")
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("select distinct vehicles")
    if len(selected) > 4:
        raise ValueError("joint search supports at most four vehicles")
    if buffer_limit is not None and (type(buffer_limit) is not int or buffer_limit < 0):
        raise ValueError("buffer_limit must be a nonnegative integer or None")
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be positive")
    if routing not in {"paths", "edges"}:
        raise ValueError("routing must be 'paths' or 'edges'")
    if routing == "edges" and problem.internal_edges != "undirected":
        raise ValueError("edge search requires the official undirected movement rule")
    checked = validate_solution(problem, solution)
    trace = trace or trace_voyage(problem, solution)
    if any(type(i) is not int or not 0 <= i < len(trace.demands) for i in selected):
        raise ValueError("invalid vehicle index")
    reserve = min(0.05, seconds / 5)
    deadline = started + seconds - reserve
    selected_set = set(selected)
    demands = [problem.demands[trace.demands[i]] for i in selected]
    # 같은 수요의 차량에는 개별 목적지가 없다. 임의로 붙인 차량 번호 때문에
    # 같은 수요끼리 자리를 바꾸는 합법적인 해를 제외하지 않는다.
    groups = defaultdict(list)
    for index, vehicle in enumerate(selected):
        groups[trace.demands[vehicle] if interchangeable else index].append(index)

    def canonical(positions):
        values = list(positions)
        for indices in groups.values():
            for index, slot in zip(indices, sorted(values[i] for i in indices), strict=True):
                values[index] = slot
        return tuple(values)

    start_positions = canonical(tuple(trace.arrivals[first_port][i] for i in selected))
    goal_positions = canonical(tuple(trace.departures[last_port][i] for i in selected))
    if any(d.origin > last_port or d.destination < first_port for d in demands):
        raise ValueError("selected vehicle is outside the port window")

    # 고정 작업 직전·직후의 다른 차량 점유 상태를 정수 비트열로 보관한다.
    fixed = sum(
        1 << slot
        for i, slot in enumerate(trace.arrivals[first_port])
        if i not in selected_set and slot > 0
    )
    masks, events, touched, ports = [fixed], [], [], []
    original_slots, selected_cost = {0}, 0
    for port in range(first_port, last_port + 1):
        for move in trace.moves[port]:
            source, target = move.path[0], move.path[-1]
            if move.vehicle in selected_set:
                selected_cost += problem.fixed_cost + len(move.path) - 1
                original_slots.update((source, target))
                continue
            events.append(move)
            ports.append(port)
            touched.append(sum(1 << node for node in move.path if node > 0))
            if source > 0:
                fixed &= ~(1 << source)
            if target > 0:
                fixed |= 1 << target
            masks.append(fixed)
        events.append(None)  # 항구 경계는 이동이 아니며 비용도 없다.
        ports.append(port)
        touched.append(0)
        masks.append(fixed)
    count = len(events)
    original_slots.update(slot for slot in start_positions + goal_positions if slot >= 0)
    result = {
        "selected": selected,
        "first_port": first_port,
        "last_port": last_port,
        "original_cost": checked.total_cost,
        "selected_move_cost": selected_cost,
        "buffer_limit": buffer_limit,
        "interchangeable": interchangeable,
        "routing": routing,
        "expanded": 0,
        "states": 1,
        "saving": 0,
    }

    costs = {}

    def finish(status):
        result["states"] = max(1, len(costs))
        result.update(status=status, elapsed_seconds=time.perf_counter() - started)
        result["within_budget"] = result["elapsed_seconds"] <= seconds
        return result

    if selected_cost == 0:
        return finish("NO_SELECTED_MOVES")
    if time.perf_counter() >= deadline:
        return finish("TIME_LIMIT")

    # 다른 차량을 무시한 거리는 비용 하한이다. 기다리는 작업에는 비용을 더하지 않는다.
    distance_to_goal = {}
    for goal in set(goal_positions):
        _, distances = _paths(problem, max(0, goal), 0, False)
        distance_to_goal[goal] = distances
    assignments = [
        (tuple(indices), tuple(set(permutations(goal_positions[i] for i in indices))))
        for indices in groups.values()
    ]
    bound_cache = {}

    def lower_bound(positions, active=-1):
        key = positions, active
        if key in bound_cache:
            return bound_cache[key]
        value = 0
        for indices, goals in assignments:
            value += min(
                sum(
                    0
                    if positions[i] == goal or positions[i] < 0
                    else (0 if i == active else problem.fixed_cost)
                    + distance_to_goal[goal][positions[i]]
                    for i, goal in zip(indices, assignment, strict=True)
                )
                for assignment in goals
            )
        bound_cache[key] = value
        return value

    # 추가 대기 칸은 고정 차량이 덜 통과하는 곳부터 고른다. 항상 점유된 칸은 제외한다.
    frequency = [0] * problem.node_count
    for event in events:
        if event is not None:
            for node in set(event.path):
                frequency[node] += 1
    always_occupied = masks[0]
    for mask in masks[1:]:
        always_occupied &= mask
    extras = sorted(
        (node for node in range(1, problem.node_count) if not (always_occupied >> node) & 1),
        key=lambda node: (frequency[node], problem.gate_distances[node], node),
    )
    landing = (
        set(range(problem.node_count))
        if buffer_limit is None
        else original_slots | set(extras[:buffer_limit])
    )
    landing = tuple(sorted(landing))
    start = (0, start_positions, -1)
    costs, previous = {start: 0}, {}
    queue = [(lower_bound(start_positions), 0, 0, start_positions, -1)]
    paths_cache = {}
    found = None

    def push(index, positions, cost, parent, move, active=-1):
        ordered = canonical(positions)
        if active >= 0:
            active = ordered.index(positions[active])
        positions = ordered
        key = index, positions, active
        estimate = cost + lower_bound(positions, active)
        if estimate >= selected_cost or cost >= costs.get(key, math.inf):
            return
        costs[key] = cost
        previous[key] = parent, move
        heapq.heappush(queue, (estimate, cost, -index, positions, active))

    while queue:
        estimate, cost, negative_index, positions, active = heapq.heappop(queue)
        index = -negative_index
        state = index, positions, active
        if cost != costs[state]:
            continue
        if estimate >= selected_cost:
            break
        result["expanded"] += 1
        if time.perf_counter() >= deadline:
            return finish("TIME_LIMIT")
        if len(costs) > max_states:
            result["states"] = len(costs)
            return finish("STATE_LIMIT")
        if index == count:
            found = state
            break
        port, event = ports[index], events[index]
        occupied = sum(1 << slot for slot in positions if slot > 0)
        if event is not None:
            if not occupied & touched[index]:
                push(index + 1, positions, cost, state, event)
        else:
            valid_boundary = all(
                slot == NOT_LOADED
                if demand.origin > port
                else slot == DELIVERED
                if demand.destination <= port
                else slot > 0
                for slot, demand in zip(positions, demands, strict=True)
            )
            if valid_boundary and (port != last_port or positions == goal_positions):
                advanced = tuple(
                    0 if demand.origin == port + 1 else slot
                    for slot, demand in zip(positions, demands, strict=True)
                )
                push(index + 1, advanced, cost, state, None)
        for vehicle_index, source in enumerate(positions):
            if source < 0:
                continue
            blocked = masks[index] | (occupied & ~(1 << source))
            if routing == "edges":
                # 같은 차량의 연속 주행에는 간선 비용만 더한다. 차량 교대·육상 출입·
                # 고정 작업·출항이 주행을 끊으며, 다음 주행에서 고정비를 다시 낸다.
                charge = 1 + (0 if active == vehicle_index else problem.fixed_cost)
                for target in problem.adjacency[source]:
                    if target > 0 and (blocked >> target) & 1:
                        continue
                    demand = demands[vehicle_index]
                    destination = (
                        DELIVERED if target == 0 and demand.destination == port else target
                    )
                    changed = list(positions)
                    changed[vehicle_index] = destination
                    move = Move(
                        port,
                        selected[vehicle_index],
                        trace.demands[selected[vehicle_index]],
                        (source, target),
                    )
                    push(
                        index,
                        tuple(changed),
                        cost + charge,
                        state,
                        move,
                        vehicle_index if target > 0 else -1,
                    )
                continue
            if cost + problem.fixed_cost >= selected_cost:
                continue
            # 적재와 하역은 일반 통로, 내부 이동은 문제에서 지정한 내부 통로를 쓴다.
            for internal in (False,) if source == 0 else (True, False):
                cache_key = blocked, source, internal
                if cache_key not in paths_cache:
                    paths_cache[cache_key] = _paths(problem, source, blocked, internal)
                parents, distances = paths_cache[cache_key]
                targets = landing if source == 0 or internal else (0,)
                for target in targets:
                    if target == source or (internal and target == 0) or distances[target] < 0:
                        continue
                    demand = demands[vehicle_index]
                    destination = (
                        DELIVERED if target == 0 and demand.destination == port else target
                    )
                    changed = list(positions)
                    changed[vehicle_index] = destination
                    route_cost = problem.fixed_cost + distances[target]
                    changed = canonical(tuple(changed))
                    if cost + route_cost + lower_bound(changed) >= selected_cost:
                        continue
                    key = index, changed, -1
                    if cost + route_cost >= costs.get(key, math.inf):
                        continue
                    route = _route(parents, source, target)
                    move = Move(
                        port, selected[vehicle_index], trace.demands[selected[vehicle_index]], route
                    )
                    push(index, changed, cost + route_cost, state, move)
    result["states"] = len(costs)
    if found is None:
        return finish("NO_IMPROVEMENT_IN_NEIGHBORHOOD")
    replacement = {port: [] for port in range(first_port, last_port + 1)}
    chain, cursor = [], found
    while cursor != start:
        cursor, move = previous[cursor]
        if move is not None:
            chain.append(move)
    for move in reversed(chain):
        port_routes = replacement[move.port]
        if routing == "edges" and port_routes:
            path, demand_id = port_routes[-1]
            if demand_id == move.demand and path[-1] == move.path[0] and path[-1] > 0:
                path.extend(move.path[1:])
                continue
        port_routes.append((list(move.path), move.demand))
    candidate = normalize_solution(problem, solution)
    candidate.update(replacement)
    verified = validate_solution(problem, candidate)
    saving = selected_cost - costs[found]
    if checked.total_cost - verified.total_cost != saving:
        raise RuntimeError("search cost and replay cost disagree")
    if time.perf_counter() - started > seconds:
        return finish("VALIDATION_TIME_LIMIT")
    result.update(
        solution=candidate,
        total_cost=verified.total_cost,
        objective=verified.objective,
        saving=saving,
        temporary_unloads=verified.temporary_unloads,
        internal_moves=verified.internal_moves,
        edge_count=verified.edge_count,
    )
    return finish("IMPROVED")
