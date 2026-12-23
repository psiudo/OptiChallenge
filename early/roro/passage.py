"""하역 전에 공통 통로를 선택한다. 경로 생성과 실제 이동은 기존 구성기가 맡는다."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .problem import EMPTY, GATE, InputError

if TYPE_CHECKING:
    from .construction import Constructor


@dataclass(frozen=True)
class PassageAction:
    """frontier는 접근 가능한 방해 차량 한 대, baseline은 기존 하역 경로 전체다."""

    path: tuple[int, ...]
    blockers: tuple[int, ...]
    gain: int
    cost: float
    baseline: bool = False


def components(
    constructor: Constructor, port: int, *, include_due: bool = False
) -> tuple[list[int], list[list[int]]]:
    """빈칸 연결 영역을 번호로 묶는다. include_due이면 하역 대상도 통과시킨다."""
    n = constructor.problem.node_count
    labels = [-1] * n
    groups = []
    for start, item in enumerate(constructor.occupancy):
        if labels[start] >= 0 or not (
            item == EMPTY or include_due and constructor.destinations[item] == port
        ):
            continue
        constructor.deadline.check()
        number = len(groups)
        queue = [start]
        labels[start] = number
        for node in queue:
            for neighbor in constructor.adjacency[node]:
                cargo = constructor.occupancy[neighbor]
                if labels[neighbor] < 0 and (
                    cargo == EMPTY or include_due and constructor.destinations[cargo] == port
                ):
                    labels[neighbor] = number
                    queue.append(neighbor)
        groups.append(queue)
    return labels, groups


def action_menu(
    constructor: Constructor,
    port: int,
    due: set[int],
    distances: list[int],
    parents: list[int],
    reachable: list[int],
) -> list[PassageAction]:
    """한 대를 치워 열리는 하역 영역을 센다. 모든 행동은 현재 실행 가능한 경로다."""
    problem = constructor.problem
    frontier = {}
    for node in reachable:
        for neighbor in constructor.adjacency[node]:
            item = constructor.occupancy[neighbor]
            if item != EMPTY and constructor.destinations[item] != port:
                if neighbor not in frontier or distances[node] < distances[frontier[neighbor]]:
                    frontier[neighbor] = node
    labels, groups = components(constructor, port, include_due=True)
    due_counts = [sum(node in due for node in group) for group in groups]
    actions = []
    for blocker, approach in sorted(frontier.items()):
        adjacent = {labels[v] for v in constructor.adjacency[blocker] if labels[v] >= 0}
        gain = sum(due_counts[c] for c in adjacent)
        path = (*constructor.path_to(parents, approach), blocker)
        actions.append(
            PassageAction(path, (blocker,), gain, 2 * problem.fixed_cost + 2 * (len(path) - 1))
        )
    costs, weighted_parents = constructor.weighted_paths(port, due)
    target = min(due, key=lambda node: (costs[node], node))
    baseline_path = tuple(constructor.path_to(weighted_parents, target))
    blockers = tuple(
        v
        for v in baseline_path
        if constructor.occupancy[v] != EMPTY
        and constructor.destinations[constructor.occupancy[v]] != port
    )
    opened = set(blockers)
    queue, visited = [GATE], {GATE}
    for node in queue:
        for neighbor in constructor.adjacency[node]:
            if neighbor not in visited and (labels[neighbor] >= 0 or neighbor in opened):
                visited.add(neighbor)
                queue.append(neighbor)
    # 내부 재배치가 허용되면 기존 방식의 고정비를 낮게 추정한다. 실제 비용은 항해 후 평가한다.
    multiplier = 1 if constructor.relocations[port] else 2
    cost = sum(multiplier * problem.fixed_cost + 2 * problem.gate_distances[v] for v in blockers)
    actions.append(PassageAction(baseline_path, blockers, len(due & visited), cost, True))
    return actions


def rule_scores(actions: list[PassageAction]) -> list[float]:
    """임시 이동 비용당 함께 열리는 하역 차량 수. 모두 막힌 길에도 작은 탐색값을 둔다."""
    return [math.log((a.gain + 0.1) / max(1, a.cost)) for a in actions]


def graph_state(
    constructor: Constructor, port: int, actions: list[PassageAction], reload_count: int
) -> dict:
    """빈칸 영역·점유 차량·도착 항구를 노드로 묶고 통로/운항 관계를 구별한다.

    빈칸 압축은 연결성을 보존한다. 이동 거리는 원래 그래프의 거리 특징과 실행 경로로 다룬다.
    """
    problem = constructor.problem
    n, p = problem.node_count, problem.port_count
    labels, groups = components(constructor, port)
    features = []
    for group in groups:
        features.append(
            [
                1,
                0,
                0,
                int(GATE in group),
                0,
                len(group) / n,
                0,
                0,
                min(problem.gate_distances[v] for v in group) / n,
                0,
                port / p,
                0,
                problem.fixed_cost / 400,
                0,
            ]
        )
    for node, cargo in enumerate(constructor.occupancy):
        if cargo == EMPTY:
            continue
        demand = problem.demands[cargo]
        labels[node] = len(features)
        features.append(
            [
                0,
                1,
                0,
                0,
                int(demand.destination == port),
                1 / n,
                (demand.destination - port) / p,
                (port - demand.origin) / p,
                problem.gate_distances[node] / n,
                len(problem.adjacency[node]) / 8,
                port / p,
                demand.quantity / n,
                problem.fixed_cost / 400,
                0,
            ]
        )
    port_offset = len(features)
    for destination in range(port, p):
        incoming = sum(d.quantity for d in problem.demands if d.origin == destination)
        departing = sum(d.quantity for d in problem.demands if d.destination == destination)
        features.append(
            [
                0,
                0,
                1,
                0,
                int(destination == port),
                0,
                (destination - port) / p,
                0,
                0,
                0,
                port / p,
                incoming / n,
                problem.fixed_cost / 400,
                departing / n,
            ]
        )
    roads, voyage = set(), set()
    for left, right in problem.edges:
        a, b = labels[left], labels[right]
        if a != b:
            roads.update(((a, b), (b, a)))
    for node, cargo in enumerate(constructor.occupancy):
        if cargo != EMPTY:
            a, b = labels[node], port_offset + constructor.destinations[cargo] - port
            voyage.update(((a, b), (b, a)))
    for destination in range(port, p - 1):
        a = port_offset + destination - port
        voyage.update(((a, a + 1), (a + 1, a)))
    due_count = sum(
        item != EMPTY and constructor.destinations[item] == port for item in constructor.occupancy
    )
    future_load = sum(d.quantity for d in problem.demands if d.origin == port)
    action_features = [
        [
            a.gain / max(1, due_count),
            a.cost / max(1, 2 * problem.fixed_cost + 2 * n),
            len(a.blockers) / n,
            (len(a.path) - 1) / n,
            int(a.baseline),
            int(constructor.relocations[port]),
            reload_count / n,
            future_load / n,
        ]
        for a in actions
    ]
    return {
        "features": features,
        "edges": [sorted(roads), sorted(voyage)],
        "action_nodes": [[labels[v] for v in a.blockers] for a in actions],
        "action_features": action_features,
        "prior": rule_scores(actions),
    }


class PassagePolicy:
    """규칙 또는 학습 정책을 한 번 읽어 여러 초기 후보와 재탐색에서 함께 사용한다."""

    def __init__(
        self,
        mode: str = "rule",
        policy_path: str | None = None,
        *,
        weights=None,
        sample: bool = False,
        collect: bool = False,
    ) -> None:
        self.mode, self.sample, self.collect = mode, sample, collect
        self.records = []
        self.statistics = {
            "decisions": 0,
            "frontier_choices": 0,
            "baseline_choices": 0,
            "shared_choices": 0,
            "selection_seconds": 0.0,
            "graph_nodes": 0,
            "candidate_count": 0,
        }
        self.weights = None
        if mode == "gnn":
            try:
                import numpy as np
            except ImportError as error:
                raise InputError("passage_gnn requires numpy; install the gnn extra") from error
            if weights is None:
                if policy_path is None:
                    raise InputError("passage_gnn requires policy_path")
                weights = json.loads(Path(policy_path).read_text(encoding="utf-8"))["weights"]
            self.weights = {
                key: np.asarray(value, dtype=np.float32) for key, value in weights.items()
            }

    def logits(self, state: dict) -> list[float]:
        """3단계 관계 메시지 전달. 학습된 그래프 표현으로 규칙 점수를 보정한다."""
        import numpy as np

        weights = self.weights
        h = np.tanh(
            np.asarray(state["features"], dtype=np.float32) @ weights["input_weight"].T
            + weights["input_bias"]
        )
        edges = []
        for relation in state["edges"]:
            pair = np.asarray(relation, dtype=np.int64).reshape(-1, 2)
            degree = np.maximum(1, np.bincount(pair[:, 1], minlength=len(h)))[:, None]
            edges.append((pair, degree))
        for layer in range(3):
            updated = h @ weights[f"self_{layer}"].T + weights[f"bias_{layer}"]
            for r, (pair, degree) in enumerate(edges):
                message = np.zeros_like(h)
                np.add.at(message, pair[:, 1], h[pair[:, 0]])
                updated += (message / degree) @ weights[f"relation_{layer}_{r}"].T
            h = np.tanh(updated).astype(np.float32)
        local = np.asarray(
            [
                h[nodes].mean(0) if nodes else np.zeros(h.shape[1])
                for nodes in state["action_nodes"]
            ],
            dtype=np.float32,
        )
        pooled = np.broadcast_to(h.mean(0), local.shape)
        x = np.concatenate(
            (local, pooled, np.asarray(state["action_features"], dtype=np.float32)), axis=1
        )
        hidden = np.tanh(x @ weights["head_weight"].T + weights["head_bias"])
        return (
            hidden @ weights["output_weight"]
            + weights["output_bias"]
            + np.asarray(state["prior"], dtype=np.float32)
        ).tolist()

    def choose(
        self, constructor: Constructor, port: int, actions: list[PassageAction], reload_count: int
    ) -> int:
        state = (
            graph_state(constructor, port, actions, reload_count)
            if self.mode == "gnn" or self.collect
            else None
        )
        scores = self.logits(state) if self.mode == "gnn" else rule_scores(actions)
        if self.sample:
            peak = max(scores)
            probabilities = [math.exp(max(-50, s - peak)) for s in scores]
            selected = constructor.rng.choices(range(len(actions)), weights=probabilities)[0]
        else:
            selected = max(
                range(len(actions)), key=lambda i: (scores[i], int(actions[i].baseline), -i)
            )
        if self.collect:
            self.records.append({"state": state, "action": selected})
        self.statistics["decisions"] += 1
        self.statistics["candidate_count"] += len(actions)
        self.statistics["graph_nodes"] += len(state["features"]) if state else 0
        self.statistics[
            "baseline_choices" if actions[selected].baseline else "frontier_choices"
        ] += 1
        self.statistics["shared_choices"] += actions[selected].gain >= 2
        return selected

    def unload(self, constructor: Constructor, port: int) -> list[int]:
        """바로 내릴 수 있는 차를 처리한 뒤, 막혔을 때만 통로 정책을 부른다."""
        reload_queue = []
        while True:
            constructor.deadline.check()
            due = {
                node
                for node, item in enumerate(constructor.occupancy)
                if item != EMPTY and constructor.destinations[item] == port
            }
            if not due:
                return reload_queue
            distances, parents, reachable = constructor.empty_bfs(GATE)
            accessible = [
                (distances[node] + 1, target, node)
                for node in reachable
                for target in constructor.adjacency[node]
                if target in due
            ]
            if accessible:
                _, target, approach = min(accessible)
                path = constructor.path_to(parents, approach) + [target]
                constructor.clear_path(port, path, reload_queue, allow_internal=False)
                continue
            started = time.perf_counter()
            try:
                actions = action_menu(constructor, port, due, distances, parents, reachable)
                selected = self.choose(constructor, port, actions, len(reload_queue))
            finally:
                self.statistics["selection_seconds"] += time.perf_counter() - started
            action = actions[selected]
            constructor.clear_path(
                port,
                list(action.path),
                reload_queue,
                allow_internal=action.baseline and constructor.relocations[port],
            )
