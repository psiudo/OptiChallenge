"""항구 순서대로 하역·통로 확보·적재를 실행해 완성된 이동 계획을 만든다."""

import heapq
import math
import random
from collections import Counter
from dataclasses import dataclass

from .budget import Deadline
from .problem import EMPTY, GATE, InputError, Problem, Solution

MODES = (
    "balanced",  # 다음 항구 차량은 가깝게, 나머지는 멀리
    "deep",
    "near",
    "rank",  # 평균 잔여 운항 길이에 맞는 거리 구간
    "leaf_near",
    "leaf_deep",
    "leaf_horizon",  # 차량의 잔여 운항 길이에 맞는 끝칸
    "leaf_spread",  # 아직 덜 사용한 가지의 끝칸
)


@dataclass(frozen=True)
class Checkpoint:
    """항구 작업 직전의 배치와 누적 비용. 이후 항구를 다시 계산할 때 복원한다."""

    occupancy: tuple[int, ...]
    total_cost: int


class Constructor:
    """후보 하나의 차량 위치·이동 기록·누적 비용을 관리한다.

    occupancy[칸]은 수요 ID이며 EMPTY(-1)는 빈칸이다. routes[항구]에는
    (경로, 수요 ID)를 실행 순서대로 넣는다. checkpoints[항구]는 작업 직전 상태다.
    이미 채택한 후보를 고치지 않고, 새 구성기에서 이후 항구를 다시 계산한다."""

    def __init__(
        self,
        problem: Problem,
        *,
        seed: int = 0,
        mode: str | list[str] = "deep",
        relocate: bool | list[bool] = False,
        deadline: Deadline | None = None,
        passage_policy=None,
    ) -> None:
        self.problem = problem
        self.passage_policy = passage_policy
        self.destinations = tuple(demand.destination for demand in problem.demands)
        self.deadline = deadline or Deadline()
        self.deadline.check()
        self.rng = random.Random(seed)
        self.adjacency = [list(neighbors) for neighbors in problem.adjacency]
        if seed:
            for neighbors in self.adjacency:
                self.rng.shuffle(neighbors)
        self.modes = [mode] * problem.port_count if isinstance(mode, str) else list(mode)
        self.relocations = (
            [relocate] * problem.port_count if isinstance(relocate, bool) else list(relocate)
        )
        if len(self.modes) != problem.port_count or any(m not in MODES for m in self.modes):
            raise InputError("mode must name a supported rule for every port")
        if len(self.relocations) != problem.port_count or any(
            type(r) is not bool for r in self.relocations
        ):
            raise InputError("relocate must be a boolean for every port")
        self.occupancy = [EMPTY] * problem.node_count
        self.routes: Solution = {port: [] for port in range(problem.port_count)}
        self.checkpoints: list[Checkpoint] = []
        self.total_cost = 0

    def empty_bfs(
        self,
        source: int,
        *,
        blocked: set[int] | None = None,
        directed: bool = False,
    ) -> tuple[list[int], list[int], list[int]]:
        """빈칸만 연결해 (거리, 부모, 방문 순서)를 구한다. 도달하지 못한 칸의 거리는 -1."""
        distances = [-1] * self.problem.node_count
        parents = [-1] * self.problem.node_count
        distances[source] = 0
        queue = [source]
        adjacency = (
            self.problem.move_adjacency
            if directed and self.problem.internal_edges == "checker"
            else self.adjacency
        )
        for index, node in enumerate(queue):
            if index % 32 == 0:
                self.deadline.check()
            for neighbor in adjacency[node]:
                if (
                    distances[neighbor] < 0
                    and self.occupancy[neighbor] == EMPTY
                    and (blocked is None or neighbor not in blocked)
                ):
                    distances[neighbor] = distances[node] + 1
                    parents[neighbor] = node
                    queue.append(neighbor)
        return distances, parents, queue

    @staticmethod
    def path_to(parents: list[int], target: int) -> list[int]:
        path = [target]
        while parents[target] >= 0:
            target = parents[target]
            path.append(target)
        path.reverse()
        return path

    def weighted_paths(
        self,
        port: int,
        targets: set[int] | None = None,
    ) -> tuple[list[float], list[int]]:
        """하역·통로 확보에 필요한 비용이 가장 작은 대상까지 다익스트라 탐색한다.

        아직 내릴 차가 아닌 차량에는 임시 하역·재적재의 추정 비용을 더한다.
        첫 대상의 거리가 확정되면 멈추므로, 나머지 대상의 거리는 잠정값일 수 있다.
        비용이 같은 노드는 번호 순으로 처리해 동률 결과를 일정하게 유지한다."""
        distances = [math.inf] * self.problem.node_count
        distances[GATE] = 0
        parents = [-1] * self.problem.node_count
        queue = [(0, GATE)]
        steps = 0
        while queue:
            if steps % 32 == 0:
                self.deadline.check()
            steps += 1
            cost, node = heapq.heappop(queue)
            if cost != distances[node]:
                continue
            if targets is not None and node in targets:
                break
            for neighbor in self.adjacency[node]:
                demand_id = self.occupancy[neighbor]
                penalty = 0
                if demand_id != EMPTY and self.destinations[demand_id] != port:
                    penalty = (
                        2 * self.problem.fixed_cost + 2 * self.problem.gate_distances[neighbor]
                    )
                next_cost = cost + 1 + penalty
                if next_cost < distances[neighbor]:
                    distances[neighbor] = next_cost
                    parents[neighbor] = node
                    heapq.heappush(queue, (next_cost, neighbor))
        return distances, parents

    def record_move(self, port: int, path: list[int], demand_id: int) -> None:
        """이동을 순서대로 기록하고 비용을 더한다. 차량 위치 변경은 호출자가 담당한다."""
        if len(path) < 2 or demand_id < 0:
            raise RuntimeError("constructor produced an empty/invalid route")
        self.routes[port].append((path, demand_id))
        self.total_cost += self.problem.fixed_cost + len(path) - 1

    def move_aside(self, port: int, source: int, avoid: set[int]) -> bool:
        """방해 차량을 배 안으로 옮기되, avoid 경로의 접근성을 유지할 때만 반영한다."""
        demand_id = self.occupancy[source]
        distances, parents, reachable = self.empty_bfs(source, blocked={GATE}, directed=True)
        candidates = [
            node for node in reachable if node != GATE and node != source and node not in avoid
        ]
        candidates.sort(
            key=lambda node: (
                distances[node] + 0.15 * self.problem.gate_distances[node],
                node,
            )
        )
        for target in candidates[:12]:
            self.deadline.check()
            self.occupancy[source], self.occupancy[target] = EMPTY, demand_id
            try:
                gate_reachable = set(self.empty_bfs(GATE)[2])
                safe = all(
                    node == source or self.occupancy[node] != EMPTY or node in gate_reachable
                    for node in avoid
                )
            finally:
                self.occupancy[source], self.occupancy[target] = demand_id, EMPTY
            if safe:
                self.record_move(port, self.path_to(parents, target), demand_id)
                self.occupancy[source], self.occupancy[target] = EMPTY, demand_id
                return True
        return False

    def clear_path(
        self,
        port: int,
        path: list[int],
        reload_queue: list[int],
        *,
        allow_internal: bool,
    ) -> None:
        """출입구 쪽부터 치워서, 기록하는 각 하역 경로가 실행 순간에 비어 있게 한다."""
        for index, node in enumerate(path[1:], 1):
            self.deadline.check()
            demand_id = self.occupancy[node]
            if demand_id == EMPTY:
                continue
            due = self.problem.demands[demand_id].destination == port
            if allow_internal and not due and self.move_aside(port, node, set(path)):
                continue
            self.record_move(port, path[: index + 1][::-1], demand_id)
            self.occupancy[node] = EMPTY
            if not due:
                reload_queue.append(demand_id)

    def pack_leaves(
        self,
        port: int,
        load: list[int],
        distances: list[int],
        parents: list[int],
        reachable: list[int],
    ) -> None:
        """빈 경로 트리의 끝칸부터 채워 다른 빈칸의 접근 경로를 유지한다."""
        child_counts = [0] * self.problem.node_count
        branches = [GATE] * self.problem.node_count
        for node in reachable:
            if parents[node] >= 0:
                child_counts[parents[node]] += 1
            branches[node] = node if parents[node] == GATE else branches[parents[node]]
        leaves = {node for node in reachable if child_counts[node] == 0}
        used_branches = Counter()
        deepest = max(distances[node] for node in reachable)
        mode = self.modes[port]
        for demand_id in sorted(
            load, key=lambda item: self.problem.demands[item].destination, reverse=True
        ):
            self.deadline.check()
            horizon = (self.problem.demands[demand_id].destination - port) / max(
                1, self.problem.port_count - port - 1
            )

            def score(node: int, horizon: float = horizon) -> tuple:
                if mode == "leaf_near":
                    return distances[node], used_branches[branches[node]], node
                if mode == "leaf_deep":
                    return -distances[node], used_branches[branches[node]], node
                if mode == "leaf_horizon":
                    return (
                        abs(distances[node] - horizon * deepest),
                        distances[node],
                        node,
                    )
                return used_branches[branches[node]], distances[node], node

            target = min(leaves, key=score)
            leaves.remove(target)
            self.load_one(port, self.path_to(parents, target), demand_id)
            used_branches[branches[target]] += 1
            parent = parents[target]
            child_counts[parent] -= 1
            if parent != GATE and child_counts[parent] == 0:
                leaves.add(parent)

    def load_one(self, port: int, path: list[int], demand_id: int) -> None:
        if any(self.occupancy[node] != EMPTY for node in path):
            raise RuntimeError("constructor tried to load through an occupied slot")
        self.record_move(port, path, demand_id)
        self.occupancy[path[-1]] = demand_id

    def select_slots(self, port: int, load: list[int], reachable: list[int]) -> list[int]:
        """거리·목적지 기준으로 필요한 칸 수만 고른다. 실제 적재 순서는 나중에 정한다."""
        mode = self.modes[port]
        if mode == "near":
            return reachable[: len(load)]
        if mode == "balanced":
            near_count = sum(self.problem.demands[item].destination == port + 1 for item in load)
            far_count = len(load) - near_count
            return reachable[:near_count] + (reachable[-far_count:] if far_count else [])
        if mode == "rank":
            horizon = sum(self.problem.demands[item].destination - port for item in load) / len(
                load
            )
            offset = round(
                (len(reachable) - len(load))
                * min(1, (horizon - 1) / max(1, self.problem.port_count - port - 2))
            )
            return reachable[offset : offset + len(load)]
        return reachable[-len(load) :]  # deep 모드: 가까운 순서의 목록에서 끝쪽 칸을 선택한다.

    def unload_due(self, port: int) -> list[int]:
        """현재 항구의 차량을 내리고, 다시 실어야 할 임시 하역 차량 목록을 반환한다."""
        if self.passage_policy is not None:
            return self.passage_policy.unload(self, port)
        reload_queue: list[int] = []
        while True:
            self.deadline.check()
            due_slots = [
                node
                for node, item in enumerate(self.occupancy)
                if item != EMPTY and self.problem.demands[item].destination == port
            ]
            if not due_slots:
                return reload_queue
            distances, parents = self.weighted_paths(port, set(due_slots))
            target = min(due_slots, key=lambda node: distances[node])
            self.clear_path(
                port,
                self.path_to(parents, target),
                reload_queue,
                allow_internal=self.relocations[port],
            )

    def open_loading_space(
        self, port: int, load: list[int]
    ) -> tuple[list[int], list[int], list[int]]:
        """적재할 대수만큼 접근 가능한 빈칸을 확보한다.

        통로를 열며 임시 하역한 차량을 load에 추가하므로 호출자의 목록도 바뀐다.
        빈칸 수뿐 아니라 다시 실을 대수도 늘어난다는 점에 유의한다.
        반환값은 BFS 거리, 부모 칸, 출입구를 제외한 접근 가능한 빈칸 목록이다."""
        while True:
            self.deadline.check()
            distances, parents, queue = self.empty_bfs(GATE)
            reachable = queue[1:]
            if len(reachable) >= len(load):
                return distances, parents, reachable
            hidden_empty = [
                node
                for node in range(1, self.problem.node_count)
                if self.occupancy[node] == EMPTY and distances[node] < 0
            ]
            if not hidden_empty:
                raise RuntimeError("capacity/connectivity mismatch during repair")
            weighted, weighted_parents = self.weighted_paths(port, set(hidden_empty))
            target = min(hidden_empty, key=lambda node: weighted[node])
            before = len(load)
            self.clear_path(
                port, self.path_to(weighted_parents, target), load, allow_internal=False
            )
            if len(load) <= before:
                raise RuntimeError("space repair made no progress")

    def pack_by_distance(
        self,
        port: int,
        load: list[int],
        distances: list[int],
        parents: list[int],
        reachable: list[int],
    ) -> None:
        """배치할 칸을 먼저 고른 뒤, 통로를 막지 않도록 깊은 칸부터 적재한다."""
        slots = self.select_slots(port, load, reachable)
        slots.sort(
            key=lambda node: (distances[node], self.problem.gate_distances[node], node),
            reverse=True,
        )

        # 잡음이 0이어도 난수 호출 순서를 유지해야 기존 고정 후보 실험을 재현할 수 있다.
        def loading_order(item: int) -> int:
            self.rng.random()
            return self.problem.demands[item].destination

        load.sort(key=loading_order, reverse=True)
        for target, demand_id in zip(slots, load, strict=True):
            self.deadline.check()
            self.load_one(port, self.path_to(parents, target), demand_id)

    def run(self, prefix: "Constructor | None" = None, start_port: int = 0) -> tuple[Solution, int]:
        """전체 운항을 구성한다. start_port 앞의 항구는 prefix의 계획을 유지한다."""
        if start_port and prefix is None:
            raise InputError("start_port requires a prefix candidate")
        if not 0 <= start_port < self.problem.port_count:
            raise InputError("start_port is outside the port range")
        if prefix is not None and start_port:
            checkpoint = prefix.checkpoints[start_port]
            self.occupancy = list(checkpoint.occupancy)
            self.total_cost = checkpoint.total_cost
            self.routes = {
                port: list(prefix.routes[port]) if port < start_port else []
                for port in range(self.problem.port_count)
            }
            self.checkpoints = list(prefix.checkpoints[:start_port])
        for port in range(start_port, self.problem.port_count):
            self.deadline.check()
            self.checkpoints.append(Checkpoint(tuple(self.occupancy), self.total_cost))
            reload_queue = self.unload_due(port)
            load = reload_queue + [
                item
                for item, demand in enumerate(self.problem.demands)
                if demand.origin == port
                for _ in range(demand.quantity)
            ]
            if not load:
                continue
            distances, parents, reachable = self.open_loading_space(port, load)
            if self.modes[port].startswith("leaf_"):
                self.pack_leaves(port, load, distances, parents, reachable)
            else:
                self.pack_by_distance(port, load, distances, parents, reachable)
        if any(item != EMPTY for item in self.occupancy):
            raise RuntimeError("cargo remains after the final port")
        return self.routes, self.total_cost - self.problem.lower_bound
