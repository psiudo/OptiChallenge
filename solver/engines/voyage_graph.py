"""배의 통로 그래프에서 최단경로와 열린 통로를 구한다."""

from collections import deque


def graph_data(raw):
    """최단경로 DAG: 출입구에서 한 칸 가까운 모든 이웃을 보존한다."""
    adjacency = [[] for _ in range(raw["N"])]
    for a, b in raw["E"]:
        adjacency[a].append(b)
        adjacency[b].append(a)
    distance = [-1] * raw["N"]
    distance[0] = 0
    queue = deque([0])
    while queue:
        node = queue.popleft()
        for other in adjacency[node]:
            if distance[other] < 0:
                distance[other] = distance[node] + 1
                queue.append(other)
    if min(distance) < 0:
        raise ValueError("출입구와 연결되지 않은 노드")
    order = sorted(range(raw["N"]), key=lambda n: (distance[n], n))
    parents = [[u for u in adjacency[v] if distance[u] + 1 == distance[v]] for v in range(raw["N"])]
    return distance, order, parents


def corridor(raw, parents, order, through, terminals):
    """이미 연 통로를 공유하며 필요한 노드까지 최단경로를 연결한다.

    빈 노드는 무료, 계속 운송할 차량이 있는 노드는 임시 하역·재적재 비용을 낸다.
    이 함수는 가능해를 만드는 근사 절차이며 최적 Steiner tree를 보장하지 않는다.
    """
    opened = {0}
    for target in sorted(terminals, key=lambda n: order.index(n), reverse=True):
        if target in opened:
            continue
        cost = [0] * raw["N"]
        previous = [-1] * raw["N"]
        for node in order[1:]:
            parent = min(parents[node], key=lambda n: (cost[n], n))
            previous[node] = parent
            cost[node] = cost[parent] + (through[node] and node not in opened)
        node = target
        while node not in opened:
            opened.add(node)
            node = previous[node]
    # 선택한 경로 외에도 추가 하역 없이 접근 가능한 빈 노드를 모두 연다.
    for node in order[1:]:
        if not through[node] and any(p in opened for p in parents[node]):
            opened.add(node)
    return opened


def total_cost(raw, solution):
    return sum(raw["F"] + len(path) - 1 for routes in solution.values() for path, _ in routes)
