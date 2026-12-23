"""적재 순서와 차량 묶음의 재배치를 함께 고르는 실험용 정책.

정책은 항구·순서 후보·재배치 묶음을 선택한다. 개별 이동의 경로와 적법성은
기존 구성기가 담당하며, 묶음을 꺼내는 비용도 최종 항해 비용에 포함한다.
학습은 별도 실행하고, 탐색 중에는 저장한 선형 정책만 평가한다.
"""

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .budget import Deadline
from .packing import PackingChoice, PackingConstructor
from .problem import EMPTY, GATE, InputError, Problem

ORDERS = ("late", "early", "volume", "middle", "shuffle")
SCOPES = ("none", "branch", "destination", "batch")
CONTEXT_SIZE = 16
FEATURE_SIZE = CONTEXT_SIZE * (len(ORDERS) + len(SCOPES)) + len(ORDERS) * len(SCOPES)


@dataclass(frozen=True)
class RepairAction:
    """slots는 변경 항구 직전의 칸 번호다. 이미 하역된 칸은 건너뛴다."""

    port: int
    order: str
    scope: str
    slots: tuple[int, ...] = ()


class GroupConstructor(PackingConstructor):
    """선택한 항구에서만 묶음을 꺼내고 적재 순서를 변경한다."""

    def __init__(self, *args, actions=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.actions = dict(actions or {})
        self.removed_count = 0
        self.order_changes = 0

    def unload_due(self, port: int) -> list[int]:
        reload_queue = super().unload_due(port)
        action = self.actions.get(port)
        if action is None:
            return reload_queue
        targets = set(action.slots)
        while True:
            targets = {n for n in targets if self.occupancy[n] != EMPTY}
            if not targets:
                return reload_queue
            self.deadline.check()
            costs, parents = self.weighted_paths(port, targets)
            target = min(targets, key=lambda n: (costs[n], n))
            before = len(reload_queue)
            self.clear_path(port, self.path_to(parents, target), reload_queue, allow_internal=False)
            self.removed_count += len(reload_queue) - before

    def pack_leaves(
        self,
        port: int,
        load: list[int],
        distances: list[int],
        parents: list[int],
        reachable: list[int],
    ) -> None:
        action = self.actions.get(port)
        if action is None:
            return super().pack_leaves(port, load, distances, parents, reachable)
        counts = self.downstream_cargo(parents, reachable)
        children = [0] * self.problem.node_count
        for node in reachable:
            children[parents[node]] += 1
        leaves = {node for node in reachable if children[node] == 0}
        volume = Counter(self.destinations[item] for item in load)
        ordered = sorted(load, key=lambda item: (-self.destinations[item], item))
        if action.order == "early":
            ordered.sort(key=lambda item: (self.destinations[item], item))
        elif action.order == "volume":
            ordered.sort(
                key=lambda item: (
                    -volume[self.destinations[item]],
                    -self.destinations[item],
                    item,
                )
            )
        elif action.order == "middle":
            # 중간 목적지부터 처리하는 후보도 허용해 늦은 순서의 제약을 해제한다.
            middle = (port + self.problem.port_count - 1) / 2
            ordered.sort(key=lambda item: (abs(self.destinations[item] - middle), item))
        elif action.order == "shuffle":
            self.rng.shuffle(ordered)
        if action.scope == "batch":
            # 첫 등장 순서는 유지하면서 같은 목적지 차량을 연속해서 배치한다.
            destination_rank = {}
            for item in ordered:
                destination_rank.setdefault(self.destinations[item], len(destination_rank))
            ordered.sort(key=lambda item: destination_rank[self.destinations[item]])
        branches = [GATE] * self.problem.node_count
        stem = GATE
        while children[stem] == 1:
            stem = next(node for node in reachable if parents[node] == stem)
        for node in reachable:
            branches[node] = node if parents[node] == stem else branches[parents[node]]
        preferred_branch = {}
        reference = sorted(load, key=lambda item: (-self.destinations[item], item))
        self.order_changes += int(
            [self.destinations[i] for i in ordered] != [self.destinations[i] for i in reference]
        )
        # 아래쪽에 이번에 적재한 차량도 반영한다. 순서를 바꾸면 이 정보가 필수다.
        for item in ordered:
            self.deadline.check()
            destination = self.destinations[item]

            def score(node: int, destination: int = destination) -> tuple[float, int]:
                earlier = sum(q for d, q in counts[node].items() if d < destination)
                separate = (
                    action.scope == "batch"
                    and destination in preferred_branch
                    and branches[node] != preferred_branch[destination]
                )
                return (
                    2 * distances[node]
                    + 2 * self.problem.fixed_cost * earlier
                    + 0.5 * self.problem.fixed_cost * separate,
                    node,
                )

            target = min(leaves, key=score)
            leaves.remove(target)
            preferred_branch.setdefault(destination, branches[target])
            self.load_one(port, self.path_to(parents, target), item)
            ancestor = parents[target]
            while ancestor != GATE:
                counts[ancestor][destination] += 1
                ancestor = parents[ancestor]
            parent = parents[target]
            children[parent] -= 1
            if parent != GATE and children[parent] == 0:
                leaves.add(parent)


def ship_branches(problem: Problem) -> list[int]:
    """출입구에서의 BFS 가지. 우회로가 있는 배에서 독립 구역을 보장하지는 않는다."""
    branches = [-1] * problem.node_count
    branches[GATE] = GATE
    queue = [GATE]
    for node in queue:
        for neighbor in problem.adjacency[node]:
            if branches[neighbor] < 0:
                branches[neighbor] = neighbor if node == GATE else branches[node]
                queue.append(neighbor)
    return branches


def action_menu(
    base: PackingConstructor,
    rng: random.Random,
    restriction: str = "joint",
    *,
    port_limit: int | None = 4,
) -> tuple[list[RepairAction], list[list[float]]]:
    """항구별 순서·묶음 후보를 만든다. port_limit=None이면 모든 항구를 포함한다."""
    problem = base.problem
    n, p = problem.node_count, problem.port_count
    branches = ship_branches(problem)
    port_costs = [
        sum(problem.fixed_cost + len(path) - 1 for path, _ in base.routes[t]) for t in range(p)
    ]
    ports = list(range(p - 1))
    if port_limit is not None and len(ports) > port_limit:
        # 비용이 큰 항구 하나와 무작위 세 항구를 함께 넣어 탐색 범위를 유지한다.
        hot = max(ports, key=lambda t: port_costs[t])
        ports = sorted([hot, *rng.sample([t for t in ports if t != hot], port_limit - 1)])
    actions, features = [], []
    for port in ports:
        occupancy = base.checkpoints[port].occupancy
        occupied = [
            v
            for v in range(1, n)
            if occupancy[v] != EMPTY and problem.demands[occupancy[v]].destination > port
        ]
        incoming = [d for d in problem.demands if d.origin == port]
        next_load = sum(d.quantity for d in problem.demands if d.origin == port + 1)
        future_load = sum(d.quantity for d in problem.demands if d.origin > port)
        group_options = [("none", ())]
        if incoming and restriction != "order":
            group_options.append(("batch", ()))
        if occupied and restriction != "order":
            branch_counts = Counter(branches[v] for v in occupied)
            branch = max(branch_counts, key=lambda b: (branch_counts[b], -b))
            destination_counts = Counter(
                problem.demands[occupancy[v]].destination for v in occupied
            )
            destination = max(destination_counts, key=lambda d: (destination_counts[d], d))
            # 큰 묶음의 비용 폭증을 막되, 한 대만 옮기는 연산으로 축소하지 않는다.
            for scope, selected in [
                ("branch", [v for v in occupied if branches[v] == branch]),
                (
                    "destination",
                    [
                        v
                        for v in occupied
                        if problem.demands[occupancy[v]].destination == destination
                    ],
                ),
            ]:
                selected.sort(key=lambda v: (problem.gate_distances[v], v))
                group_options.append((scope, tuple(selected[:12])))
        for scope, slots in group_options:
            context = [
                1.0,
                port / max(1, p - 1),
                n / 400,
                p / 20,
                len(problem.edges) / max(1, 2 * n),
                problem.fixed_cost / 400,
                len(occupied) / n,
                sum(d.quantity for d in incoming) / n,
                len({d.destination for d in incoming}) / p,
                sum(d.quantity * (d.destination - port) for d in incoming) / max(1, n * p),
                next_load / n,
                future_load / max(1, n * p),
                port_costs[port] / max(1, base.total_cost),
                len(slots) / n,
                sum(problem.gate_distances[v] for v in slots) / max(1, n * n),
                sum(problem.demands[occupancy[v]].destination - port for v in slots)
                / max(1, n * p),
            ]
            for order in ORDERS if restriction != "group" else ("late",):
                action = RepairAction(port, order, scope, slots)
                vector = []
                for name in ORDERS:
                    vector.extend(context if order == name else [0.0] * CONTEXT_SIZE)
                for name in SCOPES:
                    vector.extend(context if scope == name else [0.0] * CONTEXT_SIZE)
                vector.extend(float(order == o and scope == s) for o in ORDERS for s in SCOPES)
                actions.append(action)
                features.append(vector)
    return actions, features


def apply_action(
    base: PackingConstructor, action: RepairAction, seed: int, deadline: Deadline
) -> GroupConstructor:
    """기존 후보를 수정하지 않고 이후 항해를 새로 구성한다."""
    actions = dict(getattr(base, "actions", {}))
    # 이후 상태의 칸 번호가 달라질 수 있으므로, 이후 항구의 묶음 지정은 버린다.
    actions = {p: a for p, a in actions.items() if p < action.port}
    actions[action.port] = action
    modes, choices = list(base.modes), list(base.choices)
    modes[action.port] = "leaf_near"
    choices[action.port] = PackingChoice("conflict")
    candidate = GroupConstructor(
        base.problem,
        seed=seed,
        mode=modes,
        relocate=base.relocations,
        choices=choices,
        deadline=deadline,
        actions=actions,
    )
    candidate.run(base, action.port)
    return candidate


class RepairPolicy:
    """선형 softmax 정책. 10초 실행에 Torch 로딩이 필요하지 않다."""

    def __init__(
        self,
        weights: list[float] | None = None,
        temperature: float = 1.0,
        exploration: float = 0.15,
    ) -> None:
        self.weights = list(weights or [0.0] * FEATURE_SIZE)
        if len(self.weights) != FEATURE_SIZE:
            raise InputError("repair policy feature size differs")
        if not all(isinstance(w, (int, float)) and math.isfinite(w) for w in self.weights):
            raise InputError("repair policy weights must be finite numbers")
        if not math.isfinite(temperature) or temperature <= 0 or not 0 <= exploration <= 1:
            raise InputError("invalid policy temperature or exploration")
        self.temperature = temperature
        self.exploration = exploration

    @classmethod
    def load(cls, path: str | Path) -> "RepairPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["weights"], data.get("temperature", 1.0), data.get("exploration", 0.15))

    def probabilities(self, features: list[list[float]]) -> list[float]:
        scores = [
            sum(w * x for w, x in zip(self.weights, row, strict=True)) / self.temperature
            for row in features
        ]
        highest = max(scores)
        values = [math.exp(s - highest) for s in scores]
        total = sum(values)
        return [(1 - self.exploration) * v / total + self.exploration / len(values) for v in values]

    def choose(self, features: list[list[float]], rng: random.Random) -> int:
        return rng.choices(range(len(features)), weights=self.probabilities(features), k=1)[0]
