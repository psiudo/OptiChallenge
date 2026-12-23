"""기존 차량의 하역을 얼마나 방해하는지 고려하여 적재 칸을 선택한다.

빈칸 BFS 트리에서 적재 경로를 얻고, 기존 차량 영역을 붙여 뒤쪽 차량을 센다.
우회로가 있는 그래프에서는 이 수가 실제 방해량과 다를 수 있다.
점수는 후보 생성에만 쓰고, 완성 계획의 실제 비용으로 채택을 결정한다."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .budget import Deadline
from .construction import Constructor
from .problem import EMPTY, GATE, InputError, Problem


@dataclass(frozen=True)
class PackingChoice:
    """항구별 배치 기준. conflict_weight는 방해 벌점 배율, noise는 탐색 잡음 크기다."""

    rule: str = "distance"
    conflict_weight: float = 1.0
    noise: float = 0.0


class PackingConstructor(Constructor):
    """하역·경로 생성은 Constructor를 쓰고, 끝칸의 선택 기준만 바꾼다."""

    def __init__(
        self,
        problem: Problem,
        *,
        seed: int = 0,
        mode: str | list[str] = "deep",
        relocate: bool | list[bool] = False,
        choices: list[PackingChoice] | None = None,
        deadline: Deadline | None = None,
        passage_policy=None,
    ) -> None:
        super().__init__(
            problem,
            seed=seed,
            mode=mode,
            relocate=relocate,
            deadline=deadline,
            passage_policy=passage_policy,
        )
        self.choices = (
            list(choices) if choices is not None else [PackingChoice()] * problem.port_count
        )
        if len(self.choices) != problem.port_count:
            raise InputError("choices must contain one packing decision per port")
        if any(c.rule not in {"distance", "conflict", "affinity", "integer"} for c in self.choices):
            raise InputError("unknown packing rule")
        self.packing_statistics: list[dict] = []

    def downstream_cargo(self, parents: list[int], reachable: list[int]) -> list[Counter[int]]:
        """빈 경로 트리에 점유 영역을 연결하고, 각 칸 아래의 목적지별 차량 수를 합산한다."""
        size = self.problem.node_count
        tree_parent = list(parents)
        order = [GATE, *reachable]
        visited = set(order)
        for node in order:
            self.deadline.check()
            for neighbor in self.adjacency[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    tree_parent[neighbor] = node
                    order.append(neighbor)
        counts = [Counter() for _ in range(size)]
        for node in reversed(order[1:]):
            demand_id = self.occupancy[node]
            if demand_id != EMPTY:
                counts[node][self.destinations[demand_id]] += 1
            counts[tree_parent[node]].update(counts[node])
        return counts

    def try_integer_packing(
        self,
        port: int,
        load: list[int],
        distances: list[int],
        parents: list[int],
        reachable: list[int],
        downstream: list[Counter[int]],
    ) -> bool:
        """정수 배정에 성공하면 적재한다. 실패하면 위치를 바꾸지 않아 규칙 배치를 이어간다."""
        from .assignment import assign_slots

        assignment, statistics = assign_slots(
            self.problem, load, distances, parents, reachable, downstream, self.deadline
        )
        self.packing_statistics.append(statistics)
        if assignment is None:
            return False
        by_destination = defaultdict(list)
        for demand_id in load:
            by_destination[self.destinations[demand_id]].append(demand_id)
        for node in sorted(assignment, key=lambda n: (-distances[n], n)):
            self.deadline.check()
            demand_id = by_destination[assignment[node]].pop()
            self.load_one(port, self.path_to(parents, node), demand_id)
        return True

    def pack_leaves(
        self,
        port: int,
        load: list[int],
        distances: list[int],
        parents: list[int],
        reachable: list[int],
    ) -> None:
        """늦게 내릴 차량부터, 점수가 가장 낮은 빈 경로의 끝칸에 놓는다.

        선택한 끝칸만 후보에서 제거하므로 다른 빈칸의 접근 경로는 유지된다.
        부모 칸의 빈 자식이 모두 채워지면 부모가 새로운 끝칸 후보가 된다."""
        choice = self.choices[port]
        if choice.rule == "distance":
            return super().pack_leaves(port, load, distances, parents, reachable)
        counts = self.downstream_cargo(parents, reachable)
        if choice.rule == "integer" and self.try_integer_packing(
            port, load, distances, parents, reachable, counts
        ):
            return
        children = [0] * self.problem.node_count
        branches = [GATE] * self.problem.node_count
        for node in reachable:
            children[parents[node]] += 1
            branches[node] = node if parents[node] == GATE else branches[parents[node]]
        leaves = {node for node in reachable if children[node] == 0}
        branch_destinations = defaultdict(Counter)
        branch_totals = Counter()
        destinations = {self.destinations[item] for item in load}
        earlier_cargo = {
            (node, destination): sum(n for d, n in counts[node].items() if d < destination)
            for node in reachable
            for destination in destinations
        }
        jitter = {node: self.rng.uniform(-1, 1) for node in reachable}
        for demand_id in sorted(load, key=lambda item: self.destinations[item], reverse=True):
            self.deadline.check()
            destination = self.destinations[demand_id]

            def score(node: int, destination: int = destination) -> tuple[float, int]:
                earlier = earlier_cargo[node, destination]
                same_branch = branch_destinations[branches[node]]
                mixed = branch_totals[branches[node]] - same_branch[destination]
                affinity = mixed if choice.rule == "affinity" else 0
                round_trip_distance = 2 * distances[node]
                rehandling_penalty = choice.conflict_weight * 2 * self.problem.fixed_cost * earlier
                branch_penalty = 0.25 * self.problem.fixed_cost * affinity
                exploration_noise = choice.noise * max(1, self.problem.fixed_cost) * jitter[node]
                estimated_cost = (
                    round_trip_distance + rehandling_penalty + branch_penalty + exploration_noise
                )
                return estimated_cost, node  # 점수가 같으면 칸 번호로 결정한다.

            target = min(leaves, key=score)
            leaves.remove(target)
            self.load_one(port, self.path_to(parents, target), demand_id)
            branch_destinations[branches[target]][destination] += 1
            branch_totals[branches[target]] += 1
            parent = parents[target]
            children[parent] -= 1
            if parent != GATE and children[parent] == 0:
                leaves.add(parent)
