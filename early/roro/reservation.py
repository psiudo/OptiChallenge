"""작은 문제의 초기 계획: 목적지별 자리를 예약하고 막히지 않는 순서로 싣는다.

재배치 없이 운송할 수 있는 계획을 빠르게 시도한다. 배정 실패나 시간 초과는
일반 탐색으로 넘긴다. 선박 그림 정보, 외부 프로세스, 임시 파일은 사용하지 않는다.
"""

import heapq
from collections import Counter
from dataclasses import dataclass

from .budget import Deadline
from .problem import EMPTY, GATE, Problem, Solution
from .validation import SolutionError, validate_solution


@dataclass(frozen=True)
class Placement:
    """이번 항구에서 실을 수요 한 대와 그 차량이 차지할 칸."""

    demand_id: int
    slot: int


class ReservationBuilder:
    """차량 위치는 직접 바꾸고, 적재 예약은 복사한 위치에서 먼저 계산한다."""

    def __init__(self, problem: Problem, deadline: Deadline) -> None:
        self.problem = problem
        self.deadline = deadline
        self.occupancy = [EMPTY] * problem.node_count
        self.destinations = [d.destination for d in problem.demands]
        self.slots = sorted(
            range(1, problem.node_count), key=lambda n: (problem.gate_distances[n], n)
        )
        self.rank = {slot: index for index, slot in enumerate(self.slots)}
        # 같은 길이의 경로에서는 입력 간선의 순서를 따른다.
        self.adjacency: list[list[int]] = [[] for _ in range(problem.node_count)]
        for source, target in problem.edges:
            self.adjacency[source].append(target)
            self.adjacency[target].append(source)

    def path(self, source: int, target: int, occupied: set[int]) -> list[int] | None:
        """출발 차량과 목적 칸을 제외한 점유 칸을 피해 최단 경로를 찾는다."""
        self.deadline.check()
        parents = {source: -1}
        queue = [source]
        for node in queue:
            for neighbor in self.adjacency[node]:
                if neighbor in parents or (neighbor in occupied and neighbor != target):
                    continue
                parents[neighbor] = node
                if neighbor == target:
                    route = [target]
                    while route[-1] != source:
                        route.append(parents[route[-1]])
                    return route[::-1]
                queue.append(neighbor)
        return [source] if source == target else None

    def reachable_count(self, occupied: set[int]) -> int:
        """출입구와 연결된 빈칸 수. 한 칸을 채웠을 때 다른 칸도 끊기는지 비교한다."""
        self.deadline.check()
        reached = {GATE}
        queue = [GATE]
        for node in queue:
            for neighbor in self.adjacency[node]:
                if neighbor not in reached and neighbor not in occupied:
                    reached.add(neighbor)
                    queue.append(neighbor)
        return len(reached)

    def remaining_demand(self, port: int) -> Counter[int]:
        """해당 항구 이후 운송 중일 차량에서 이미 배에 있는 차량을 뺀다."""
        quantities: Counter[int] = Counter()
        for demand in self.problem.demands:
            if demand.origin <= port < demand.destination:
                quantities[demand.destination] += demand.quantity
        for demand_id in self.occupancy:
            if demand_id != EMPTY and port < self.destinations[demand_id]:
                quantities[self.destinations[demand_id]] -= 1
        return Counter(
            {destination: max(0, quantity) for destination, quantity in quantities.items()}
        )

    def reservation_labels(
        self, port: int
    ) -> tuple[dict[int, int], list[tuple[list[int], list[int]]]]:
        """현재 칸의 목적지 표식과, 앞으로 세 항구의 허용 목적지 범위를 만든다."""
        occupied = {node for node, cargo in enumerate(self.occupancy) if cargo != EMPTY}
        empties = [
            node for node in self.slots if node not in occupied and self.path(GATE, node, occupied)
        ]
        last_destination = max(self.destinations, default=0)
        bounds = []
        current_labels = []
        for future_port in range(port, min(port + 3, self.problem.port_count)):
            quantities = self.remaining_demand(future_port)
            labels = sorted(quantities.elements())
            padding = len(self.slots) - len(labels)
            lower = ([future_port + 1] * padding + labels)[: len(self.slots)]
            upper = (labels + [last_destination] * padding)[-len(self.slots) :]
            bounds.append((lower, upper))
            if future_port == port:
                current_labels = (labels + [last_destination] * len(empties))[: len(empties)]
        return dict(zip(empties, current_labels, strict=True)), bounds

    def leaves_exits_open(self, slot: int, destination: int, occupancy: list[int]) -> bool:
        """나중에 내릴 차가 남아 있어도 먼저 내릴 각 차량에 출구가 있는지 검사한다."""
        cargo = [(slot, destination)] + [
            (node, self.destinations[item]) for node, item in enumerate(occupancy) if item != EMPTY
        ]
        for source, due_port in cargo:
            blockers = {node for node, due in cargo if node != source and due > due_port}
            if self.path(source, GATE, blockers) is None:
                return False
        return True

    def choose_slot(
        self,
        port: int,
        destination: int,
        occupancy: list[int],
        labels: dict[int, int],
        bounds: list[tuple[list[int], list[int]]],
    ) -> int | None:
        """통로를 보존하는 칸 중 예약 범위에 맞는 첫 칸, 없으면 위반이 가장 작은 칸."""
        occupied = {node for node, cargo in enumerate(occupancy) if cargo != EMPTY}
        accessible = self.reachable_count(occupied)
        fallback = None
        for node in self.slots:
            if node in occupied or labels.get(node, -1) < destination:
                continue
            if not self.leaves_exits_open(node, destination, occupancy):
                continue
            if self.reachable_count(occupied | {node}) < accessible - 1:
                continue
            rank = self.rank[node]
            violation = sum(
                max(lower[rank] - destination, destination - upper[rank], 0)
                for lower, upper in bounds[: destination - port]
            )
            if violation == 0:
                return node
            candidate = (violation, rank, node)
            if fallback is None or candidate < fallback:
                fallback = candidate
        return None if fallback is None else fallback[2]

    def reserve(self, port: int) -> list[Placement] | None:
        """먼 항구에서 내릴 차량의 자리를 잡은 뒤, 다음 항구 차량의 자리를 배정한다."""
        labels, bounds = self.reservation_labels(port)
        reserved = list(self.occupancy)
        placements = []
        # 다음 항구 차량을 제외하고 목적지 번호가 작은 순서로 예약한다.
        # 예약 순서와 실제 적재 순서는 다르며, 적재 순서는 아래에서 별도로 정한다.
        for destination in range(port + 2, self.problem.port_count):
            for demand_id, demand in enumerate(self.problem.demands):
                if demand.origin != port or demand.destination != destination:
                    continue
                for _ in range(demand.quantity):
                    slot = self.choose_slot(port, destination, reserved, labels, bounds)
                    if slot is None:
                        return None
                    placements.append(Placement(demand_id, slot))
                    reserved[slot] = demand_id
        near_cargo = [
            demand_id
            for demand_id, demand in enumerate(self.problem.demands)
            if demand.origin == port and demand.destination == port + 1
            for _ in range(demand.quantity)
        ]
        near_slots = [
            node for node in self.slots if labels.get(node) == port + 1 and reserved[node] == EMPTY
        ]
        if len(near_slots) < len(near_cargo):
            return None
        placements.extend(
            Placement(item, node) for item, node in zip(near_cargo, near_slots, strict=False)
        )
        return placements

    def loading_order(self, placements: list[Placement]) -> list[Placement]:
        """다른 예약 칸의 통로를 막는 칸은 나중에 채우도록 위상 정렬한다."""
        occupied = {node for node, cargo in enumerate(self.occupancy) if cargo != EMPTY}
        successors: list[list[int]] = [[] for _ in placements]
        pending = [0] * len(placements)
        for later, blocking in enumerate(placements):
            for earlier, placement in enumerate(placements):
                if (
                    earlier != later
                    and self.path(GATE, placement.slot, occupied | {blocking.slot}) is None
                ):
                    successors[earlier].append(later)
                    pending[later] += 1
        ready = [(-self.rank[p.slot], i) for i, p in enumerate(placements) if pending[i] == 0]
        heapq.heapify(ready)
        order = []
        while ready:
            _, index = heapq.heappop(ready)
            order.append(index)
            for successor in successors[index]:
                pending[successor] -= 1
                if pending[successor] == 0:
                    heapq.heappush(ready, (-self.rank[placements[successor].slot], successor))
        remaining = sorted(
            set(range(len(placements))) - set(order),
            key=lambda i: -self.rank[placements[i].slot],
        )
        return [placements[index] for index in order + remaining]

    def run(self) -> Solution | None:
        """모든 항구의 계획을 완성한다. 재배치가 필요하면 일반 구성기에 맡긴다."""
        solution: Solution = {port: [] for port in range(self.problem.port_count)}
        for port in range(self.problem.port_count):
            due = {
                node
                for node, item in enumerate(self.occupancy)
                if item != EMPTY and self.destinations[item] == port
            }
            while due:
                occupied = {node for node, item in enumerate(self.occupancy) if item != EMPTY}
                for slot in sorted(due, key=lambda node: (self.problem.gate_distances[node], node)):
                    route = self.path(slot, GATE, occupied)
                    if route is not None:
                        solution[port].append((route, self.occupancy[slot]))
                        self.occupancy[slot] = EMPTY
                        due.remove(slot)
                        break
                else:
                    return None
            if port == self.problem.port_count - 1:
                continue
            placements = self.reserve(port)
            if placements is None:
                return None
            for placement in self.loading_order(placements):
                occupied = {node for node, item in enumerate(self.occupancy) if item != EMPTY}
                route = self.path(GATE, placement.slot, occupied)
                if route is None:
                    return None
                solution[port].append((route, placement.demand_id))
                self.occupancy[placement.slot] = placement.demand_id
        return solution


def reservation_seed(problem: Problem, deadline: Deadline) -> Solution | None:
    """예약 배치에 성공하고 독립 검증을 통과한 계획만 초기 계획으로 반환한다."""
    try:
        solution = ReservationBuilder(problem, deadline).run()
        if solution is not None:
            validate_solution(problem, solution)
        return solution
    except (TimeoutError, SolutionError):
        return None
