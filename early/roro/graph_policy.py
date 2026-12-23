"""통로·차량 위치·직접 방해 관계를 읽는 작은 관계 그래프 정책.

칸과 수요를 노드로 두고 통로, 적재 위치, 방해 관계를 별도로 전달한다.
같은 항구·배치의 표현은 재사용한다. 실행에는 학습 라이브러리가 필요 없다.
"""

import heapq
import json
import math
from collections import OrderedDict
from itertools import accumulate
from pathlib import Path

from .improvement import ORDERS, SCOPES, RepairPolicy, action_menu
from .problem import EMPTY, InputError, Problem

WIDTH = 8
NODE_FEATURES = 10


def make_graph(problem: Problem, port: int, occupancy: tuple[int, ...]) -> dict:
    """방해 간선은 최소 방해 경로의 가장 가까운 앞 차량에서 뒤 차량으로 향한다.

    실제 그래프에서 경로를 구하므로 우회로도 고려한다. 다만 이 경로의 방해 관계이지,
    가능한 모든 경로에서 반드시 막는다는 뜻은 아니다. 번호에 의존하는 특징은 쓰지 않는다.
    """
    n, p = problem.node_count, problem.port_count
    features = []
    road, position, blockers = [], [], []
    for node in range(n):
        item = occupancy[node]
        demand = problem.demands[item] if item != EMPTY else None
        features.append(
            [
                1.0,
                0.0,
                float(item != EMPTY),
                float(node == 0),
                problem.gate_distances[node] / max(1, n),
                len(problem.adjacency[node]) / 8,
                (demand.origin - port) / p if demand else 0.0,
                (demand.destination - port) / p if demand else 0.0,
                1 / n if demand else 0.0,
                float(demand is not None and demand.destination == port),
            ]
        )
        road.extend((neighbor, node) for neighbor in problem.adjacency[node])
        if demand:
            position.extend(((node, n + item), (n + item, node)))
    for demand in problem.demands:
        features.append(
            [
                0.0,
                1.0,
                float(demand.origin <= port < demand.destination),
                0.0,
                0.0,
                0.0,
                (demand.origin - port) / p,
                (demand.destination - port) / p,
                demand.quantity / n,
                float(demand.origin == port),
            ]
        )
    distances, parents = [math.inf] * n, [-1] * n
    distances[0] = 0
    queue = [(0, 0)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != distances[node]:
            continue
        for neighbor in problem.adjacency[node]:
            next_cost = cost + 1 + (2 * problem.fixed_cost if occupancy[neighbor] != EMPTY else 0)
            if next_cost < distances[neighbor]:
                distances[neighbor], parents[neighbor] = next_cost, node
                heapq.heappush(queue, (next_cost, neighbor))
    for node in range(1, n):
        if occupancy[node] == EMPTY:
            continue
        ahead = parents[node]
        while ahead > 0 and occupancy[ahead] == EMPTY:
            ahead = parents[ahead]
        if ahead > 0:
            blockers.append((ahead, node))
    return {"features": features, "edges": [road, position, blockers], "slots": n}


def aggregate(values: list[list[float]], edges: list[tuple[int, int]]) -> list[list[float]]:
    """관계별 이웃 평균. 연결이 없는 노드는 0을 받는다."""
    sums = [[0.0] * WIDTH for _ in values]
    counts = [0] * len(values)
    for source, target in edges:
        counts[target] += 1
        for column, value in enumerate(values[source]):
            sums[target][column] += value
    for node, count in enumerate(counts):
        if count:
            sums[node] = [v / count for v in sums[node]]
    return sums


def encode_graph(graph: dict, weights: dict, *, use_blockers: bool = True) -> list[list[float]]:
    """두 번의 관계 메시지 전달. 채널별 계수로 큰 행렬 곱을 피한다."""
    values = [
        [
            math.tanh(sum(a * b for a, b in zip(row, x, strict=True)) + bias)
            for row, bias in zip(weights["input_weight"], weights["input_bias"], strict=True)
        ]
        for x in graph["features"]
    ]
    for layer in range(2):
        messages = [
            aggregate(values, edges if use_blockers or relation != 2 else [])
            for relation, edges in enumerate(graph["edges"])
        ]
        values = [
            [
                math.tanh(
                    weights["bias"][layer][d]
                    + weights["self_weight"][layer][d] * row[d]
                    + sum(
                        weights["relation_weight"][layer][r][d] * messages[r][node][d]
                        for r in range(3)
                    )
                )
                for d in range(WIDTH)
            ]
            for node, row in enumerate(values)
        ]
    return values


def pooled(values: list[list[float]], slots: tuple[int, ...] = ()) -> list[float]:
    """전체 평균·최댓값과 선택 묶음의 평균을 이어 붙인다."""
    mean = [sum(row[d] for row in values) / len(values) for d in range(WIDTH)]
    maximum = [max(row[d] for row in values) for d in range(WIDTH)]
    group = (
        [sum(values[node][d] for node in slots) / len(slots) for d in range(WIDTH)]
        if slots
        else [0.0] * WIDTH
    )
    return mean + maximum + group


def action_context(base, action) -> list[float]:
    problem = base.problem
    incoming = sum(d.quantity for d in problem.demands if d.origin == action.port)
    return [
        action.port / max(1, problem.port_count - 1),
        problem.fixed_cost / 400,
        incoming / problem.node_count,
        len(action.slots) / problem.node_count,
        *[float(action.order == order) for order in ORDERS],
        *[float(action.scope == scope) for scope in SCOPES],
    ]


class CachedChooser:
    """같은 최선해의 후보·확률을 한 번만 계산하고 항구·배치별 그래프 표현도 재사용한다."""

    def __init__(self, strategy: str, policy_path: str | None):
        if strategy != "cached_random" and policy_path is None:
            raise InputError("learned strategy requires policy_path")
        self.strategy = strategy
        self.summary = RepairPolicy.load(policy_path) if strategy == "cached_summary" else None
        self.weights = (
            json.loads(Path(policy_path).read_text(encoding="utf-8"))["weights"]
            if strategy.startswith("graph_")
            else None
        )
        self.last_base = None
        self.actions = []
        self.probabilities = []
        self.cumulative_probabilities = []
        self.embeddings = OrderedDict()
        self.graph_builds = 0

    def choose(self, base, rng, deadline=None):
        if deadline is not None:
            deadline.check()
        if base is not self.last_base:
            self.actions, features = action_menu(base, rng, port_limit=None)
            if self.strategy == "cached_random":
                self.probabilities = [1 / len(self.actions)] * len(self.actions)
            elif self.summary:
                self.probabilities = self.summary.probabilities(features)
            else:
                scores = []
                pools = {}
                head_bases = {}
                for action in self.actions:
                    if deadline is not None:
                        deadline.check()
                    key = (action.port, base.checkpoints[action.port].occupancy)
                    if key not in self.embeddings:
                        graph = make_graph(base.problem, *key)
                        self.embeddings[key] = encode_graph(
                            graph, self.weights, use_blockers=self.strategy != "graph_no_blockers"
                        )
                        self.graph_builds += 1
                    self.embeddings.move_to_end(key)
                    pool_key = (key, action.slots)
                    if pool_key not in pools:
                        pools[pool_key] = pooled(self.embeddings[key], action.slots)
                    head_key = (pool_key, action.scope)
                    if head_key not in head_bases:
                        context = action_context(base, action)
                        vector = pools[pool_key] + context[:4]
                        scope_column = 28 + len(ORDERS) + SCOPES.index(action.scope)
                        head_bases[head_key] = [
                            sum(a * b for a, b in zip(w[:28], vector, strict=True))
                            + b
                            + w[scope_column]
                            for w, b in zip(
                                self.weights["head_weight"], self.weights["head_bias"], strict=True
                            )
                        ]
                    order_column = 28 + ORDERS.index(action.order)
                    hidden = [
                        math.tanh(value + w[order_column])
                        for value, w in zip(
                            head_bases[head_key], self.weights["head_weight"], strict=True
                        )
                    ]
                    scores.append(
                        sum(
                            a * b
                            for a, b in zip(hidden, self.weights["output_weight"], strict=True)
                        )
                        + self.weights["output_bias"]
                    )
                # 코스트 회귀값이 낮은 후보를 우선하되 일부 무작위 탐색을 유지한다.
                floor = min(scores)
                probabilities = [math.exp(max(-50, -(s - floor) / 0.25)) for s in scores]
                total = sum(probabilities)
                self.probabilities = [0.9 * p / total + 0.1 / len(scores) for p in probabilities]
                while len(self.embeddings) > 2 * base.problem.port_count:
                    self.embeddings.popitem(last=False)
            self.cumulative_probabilities = list(accumulate(self.probabilities))
            self.last_base = base
        return self.actions[
            rng.choices(range(len(self.actions)), cum_weights=self.cumulative_probabilities)[0]
        ]
