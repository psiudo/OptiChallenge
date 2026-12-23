"""차량 이동·적재·비용 계산을 수행하는 배열 기반 계산부."""

import heapq

import numpy as np
from numba import njit


@njit(cache=True)
def bfs(adjacency, occupancy, source, blocked):
    """빈칸만 지나가는 최단경로. blocked 칸은 통과하지 않으며 -1은 금지 칸 없음이다."""
    n = len(occupancy)
    distance = np.full(n, -1, np.int64)
    parent = np.full(n, -1, np.int64)
    queue = np.empty(n, np.int64)
    queue[0] = source
    distance[source] = 0
    end = 1
    index = 0
    while index < end:
        u = queue[index]
        index += 1
        for j in range(adjacency.shape[1]):
            v = adjacency[u, j]
            if v < 0:
                break
            if distance[v] < 0 and occupancy[v] < 0 and v != blocked:
                distance[v] = distance[u] + 1
                parent[v] = u
                queue[end] = v
                end += 1
    return distance, parent, queue[:end]


@njit(cache=True)
def weighted_target(adjacency, occupancy, destinations, gate_distance, port, fixed, targets):
    """방해 차량의 재하역 비용을 근사한 가중치로 다익스트라 경로를 구한다."""
    n = len(occupancy)
    distance = np.full(n, 1e20)
    parent = np.full(n, -1, np.int64)
    distance[0] = 0
    queue = [(0.0, 0)]
    while queue:
        value, u = heapq.heappop(queue)
        if value != distance[u]:
            continue
        if targets[u]:
            return u, parent
        for j in range(adjacency.shape[1]):
            v = adjacency[u, j]
            if v < 0:
                break
            extra = 0
            if occupancy[v] >= 0 and destinations[occupancy[v]] != port:
                extra = 2 * fixed + 2 * gate_distance[v]
            candidate = value + 1 + extra
            if candidate < distance[v]:
                distance[v], parent[v] = candidate, u
                heapq.heappush(queue, (candidate, v))
    return -1, parent


@njit(cache=True)
def path_to(parent, target):
    """부모 배열을 거슬러 올라가 출발지부터 목적지까지의 경로를 복원한다."""
    route = np.empty(len(parent), np.int64)
    size = 0
    while target >= 0:
        route[size] = target
        target = parent[target]
        size += 1
    return route[:size][::-1].copy()


@njit(cache=True)
def add_move(records, record, port, item, path, fixed):
    """이동 비용을 반환하고, 필요할 때만 [항구, 수요 ID, 경로...]를 기록한다."""
    if record:
        row = np.empty(len(path) + 2, np.int64)
        row[0], row[1] = port, item
        row[2:] = path
        records.append(row)
    return fixed + len(path) - 1


@njit(cache=True)
def construct(
    adjacency,
    directed,
    gate_distance,
    origins,
    destinations,
    quantities,
    ports,
    fixed,
    modes,
    relocation,
    biases,
    tree_keys,
    record=False,
):
    """한 항해를 끝까지 계산한다.

    adjacency는 양방향 통로, directed는 선택한 규칙에서 허용하는 내부 이동이다.
    checker 모드에서는 입력 간선 방향만, undirected 모드에서는 양방향을 담는다.
    origins·destinations·quantities의 인덱스는 입력 K의 수요 ID와 같다.
    modes·relocation은 항구별 배치 기준과 내부 재배치 허용 여부다.
    biases[항구, 목적지, 칸]은 배치 점수에 더할 선호도이고,
    tree_keys[항구, 칸]은 같은 거리의 통로를 방문할 순서를 정한다.

    반환: 총비용, 이동 기록, 항구별 출항 배치, 직전 적재 위치별 재작업 표시.
    record=False일 때는 속도를 위해 이동 기록을 생략한다. 실패한 후보의 비용은 -1이다.
    """
    n = len(adjacency)
    occupancy = np.full(n, -1, np.int64)
    last_port = np.full(n, -1, np.int64)
    last_slot = np.full(n, -1, np.int64)
    placements = np.full((ports, n), -1, np.int64)
    blame = np.zeros((ports, n))
    records = [np.empty(0, np.int64)]
    cost = 0
    for port in range(ports):
        # 같은 최단거리에서 어느 통로를 쓸지도 탐색한다.
        adj = adjacency.copy()
        for u in range(n):
            count = 0
            while count < adj.shape[1] and adj[u, count] >= 0:
                count += 1
            for a in range(1, count):
                v = adj[u, a]
                b = a - 1
                while b >= 0 and tree_keys[port, adj[u, b]] > tree_keys[port, v]:
                    adj[u, b + 1] = adj[u, b]
                    b -= 1
                adj[u, b + 1] = v
        load = np.empty(3 * n, np.int64)
        load_count = 0
        phase = 0  # 0: 목적지 차량 하역, 1: 새 차량을 실을 빈칸 확보
        while True:
            targets = np.zeros(n, np.bool_)
            if phase == 0:
                for v in range(1, n):
                    if occupancy[v] >= 0 and destinations[occupancy[v]] == port:
                        targets[v] = True
                if not targets.any():
                    phase = 1
                    for item in range(len(origins)):
                        if origins[item] == port:
                            for _ in range(quantities[item]):
                                load[load_count] = item
                                load_count += 1
                    continue
            else:
                distance, parent, reachable = bfs(adj, occupancy, 0, -1)
                if len(reachable) - 1 >= load_count:
                    break
                for v in range(1, n):
                    targets[v] = occupancy[v] < 0 and distance[v] < 0
            target, weighted_parent = weighted_target(
                adj, occupancy, destinations, gate_distance, port, fixed, targets
            )
            if target < 0:
                return -1, records, placements, blame
            path = path_to(weighted_parent, target)
            for at in range(1, len(path)):
                source = path[at]
                item = occupancy[source]
                if item < 0:
                    continue
                due = destinations[item] == port
                moved = False
                if not due and phase == 0 and relocation[port]:
                    internal_distance, internal_parent, choices = bfs(
                        directed, occupancy, source, 0
                    )
                    scores = np.full(n, 1e20)
                    for v in choices:
                        if v != source and not np.any(path == v):
                            scores[v] = internal_distance[v] + 0.15 * gate_distance[v]
                    for _ in range(12):
                        v = np.argmin(scores)
                        if scores[v] >= 1e20:
                            break
                        scores[v] = 1e20
                        occupancy[source], occupancy[v] = -1, item
                        check_distance, _, _ = bfs(adj, occupancy, 0, -1)
                        safe = True
                        for w in path:
                            if w != source and occupancy[w] < 0 and check_distance[w] < 0:
                                safe = False
                        occupancy[source], occupancy[v] = item, -1
                        if safe:
                            move = path_to(internal_parent, v)
                            cost += add_move(records, record, port, item, move, fixed)
                            if last_port[source] >= 0:
                                blame[last_port[source], last_slot[source]] += fixed + len(move) - 1
                            occupancy[source], occupancy[v] = -1, item
                            last_port[v], last_slot[v] = (
                                last_port[source],
                                last_slot[source],
                            )
                            moved = True
                            break
                if moved:
                    continue
                cost += add_move(records, record, port, item, path[: at + 1][::-1], fixed)
                occupancy[source] = -1
                if not due:
                    load[load_count] = item
                    load_count += 1
                    if last_port[source] >= 0:
                        blame[last_port[source], last_slot[source]] += 2 * (fixed + at)
        if load_count == 0:
            placements[port] = occupancy
            continue
        # 빈칸 최단경로 트리에 점유 영역을 연결해 뒤쪽 목적지 차량을 센다.
        tree_parent = parent.copy()
        order = np.empty(n, np.int64)
        seen = distance >= 0
        end = len(reachable)
        order[:end] = reachable
        at = 0
        while at < end:
            u = order[at]
            at += 1
            for v in adj[u]:
                if v < 0:
                    break
                if not seen[v]:
                    seen[v] = True
                    tree_parent[v] = u
                    order[end] = v
                    end += 1
        counts = np.zeros((n, ports), np.int64)
        for at in range(end - 1, 0, -1):
            u = order[at]
            if occupancy[u] >= 0:
                counts[u, destinations[occupancy[u]]] += 1
            counts[tree_parent[u]] += counts[u]
        children = np.zeros(n, np.int64)
        for u in reachable[1:]:
            children[parent[u]] += 1
        leaves = np.zeros(n, np.bool_)
        for u in reachable[1:]:
            leaves[u] = children[u] == 0
        deepest = distance.max()
        # 목적지가 같은 개별 차량은 서로 교환 가능하다.
        items = load[:load_count].copy()
        rank = np.argsort(-destinations[items])
        selected = np.zeros(n, np.bool_)
        mode = modes[port]
        if mode >= 4:
            near = reachable[1:]
            offset = 0
            if mode == 5:
                next_count = np.sum(destinations[items] == port + 1)
                selected[near[:next_count]] = True
                far_count = load_count - next_count
                if far_count:
                    selected[near[-far_count:]] = True
            else:
                if mode == 6:
                    horizon = np.mean(destinations[items] - port)
                    offset = int(
                        round(
                            (len(near) - load_count)
                            * min(1.0, (horizon - 1) / max(1, ports - port - 2))
                        )
                    )
                elif mode == 7:
                    offset = len(near) - load_count
                selected[near[offset : offset + load_count]] = True
        for index in rank:
            item = items[index]
            destination = destinations[item]
            best, best_score = -1, 1e30
            for u in reachable[1:]:
                if occupancy[u] >= 0:
                    continue
                if mode >= 4:
                    if not selected[u]:
                        continue
                    score = -distance[u] * (n + 1.0) - gate_distance[u] - u / (n + 1.0)
                else:
                    if not leaves[u]:
                        continue
                    score = 2.0 * distance[u]
                    if mode == 0:
                        score += 2 * fixed * np.sum(counts[u, :destination])
                    elif mode == 2:
                        score = -2.0 * distance[u]
                    elif mode == 3:
                        horizon = (destination - port) / max(1, ports - port - 1)
                        score = 2 * abs(distance[u] - horizon * deepest)
                    score += fixed * biases[port, destination, u]
                if score < best_score or (score == best_score and u < best):
                    best, best_score = u, score
            if best < 0:
                return -1, records, placements, blame
            cost += add_move(records, record, port, item, path_to(parent, best), fixed)
            occupancy[best] = item
            last_port[best], last_slot[best] = port, best
            leaves[best] = False
            children[parent[best]] -= 1
            if parent[best] > 0 and children[parent[best]] == 0:
                leaves[parent[best]] = True
        placements[port] = occupancy
    return cost, records, placements, blame


def encode(problem):
    def matrix(rows):
        result = np.full((problem.node_count, max(map(len, rows))), -1, np.int64)
        for index, row in enumerate(rows):
            result[index, : len(row)] = row
        return result

    return (
        matrix(problem.adjacency),
        matrix(
            problem.adjacency if problem.internal_edges == "undirected" else problem.move_adjacency
        ),
        np.array(problem.gate_distances, dtype=np.int64),
        np.array([d.origin for d in problem.demands], dtype=np.int64),
        np.array([d.destination for d in problem.demands], dtype=np.int64),
        np.array([d.quantity for d in problem.demands], dtype=np.int64),
        problem.port_count,
        problem.fixed_cost,
    )
