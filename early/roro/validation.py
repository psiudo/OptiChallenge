"""탐색 상태를 사용하지 않고 이동을 처음부터 재생해 차량 수·통로·비용을 검사한다."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from .problem import EMPTY, GATE, Problem, Solution


class SolutionError(ValueError):
    """이동 경로나 이동 후 차량 상태가 문제의 조건을 어긴 경우."""


@dataclass(frozen=True)
class ValidationResult:
    """재생으로 센 총비용 C, 평가값 C-LB, 이동 횟수·거리와 재배치 횟수."""

    total_cost: int
    objective: int
    route_count: int
    edge_count: int
    temporary_unloads: int
    internal_moves: int


def normalize_solution(problem: Problem, solution: object) -> Solution:
    """항구·경로·수요 ID의 형식을 검사해 복사한다. JSON의 문자열 항구 번호도 허용한다."""
    if not isinstance(solution, Mapping):
        raise SolutionError("solution must be a port-to-routes object")
    result = {}
    for key, routes in solution.items():
        if type(key) is int:
            port = key
        elif isinstance(key, str) and key.isascii() and key.isdecimal() and str(int(key)) == key:
            port = int(key)
        else:
            raise SolutionError(f"invalid port key: {key!r}")
        if port in result or not 0 <= port < problem.port_count:
            raise SolutionError(f"duplicate or out-of-range port: {port}")
        if not isinstance(routes, (list, tuple)):
            raise SolutionError(f"port {port}: routes must be a list")
        result[port] = []
        for index, route in enumerate(routes):
            location = f"port {port}, route {index}"
            if not isinstance(route, (list, tuple)) or len(route) != 2:
                raise SolutionError(f"{location}: expected [path, demand_id]")
            path, demand_id = route
            if type(demand_id) is not int or not 0 <= demand_id < len(problem.demands):
                raise SolutionError(f"{location}: invalid demand_id")
            if not isinstance(path, (list, tuple)) or len(path) < 2:
                raise SolutionError(f"{location}: path needs at least two nodes")
            if any(type(node) is not int or not 0 <= node < problem.node_count for node in path):
                raise SolutionError(f"{location}: invalid node ID")
            if len(set(path)) != len(path):
                raise SolutionError(f"{location}: path must be simple")
            result[port].append((list(path), demand_id))
    if set(result) != set(range(problem.port_count)):
        raise SolutionError("solution must contain exactly ports 0 through P - 1")
    return result


def validate_solution(problem: Problem | Mapping, solution: object) -> ValidationResult:
    """모든 이동과 출항 시 수요를 검사한다. python -O에서도 잘못된 계획을 거부한다."""
    if not isinstance(problem, Problem):
        problem = Problem.from_mapping(problem)
    solution = normalize_solution(problem, solution)
    occupancy = [EMPTY] * problem.node_count
    directed_edges = set(problem.edges)
    total_cost = route_count = edge_count = temporary_unloads = internal_moves = 0
    for port in range(problem.port_count):
        # shore는 새로 실을 차량과 임시 하역한 차량이다. 출항할 때는 모두 비어야 한다.
        shore = Counter({i: d.quantity for i, d in enumerate(problem.demands) if d.origin == port})
        delivered = Counter()
        for index, (path, demand_id) in enumerate(solution[port]):
            location = f"port {port}, route {index}"
            source, target = path[0], path[-1]
            internal = source != GATE and target != GATE
            for left, right in zip(path, path[1:], strict=False):
                valid = (left, right) in directed_edges
                if not internal or problem.internal_edges == "undirected":
                    valid = valid or (right, left) in directed_edges
                if not valid:
                    raise SolutionError(
                        f"{location}: invalid {'directed ' if internal else ''}edge"
                    )
            demand = problem.demands[demand_id]
            if source == GATE:
                if shore[demand_id] <= 0 or not demand.origin <= port < demand.destination:
                    raise SolutionError(f"{location}: cargo unavailable on shore")
                if any(occupancy[node] != EMPTY for node in path):
                    raise SolutionError(f"{location}: loading path is blocked")
                shore[demand_id] -= 1
                occupancy[target] = demand_id
            else:
                if occupancy[source] != demand_id:
                    raise SolutionError(f"{location}: source holds a different cargo")
                if any(occupancy[node] != EMPTY for node in path[1:]):
                    raise SolutionError(f"{location}: path or destination is blocked")
                occupancy[source] = EMPTY
                if target == GATE:
                    if demand.destination == port:
                        delivered[demand_id] += 1
                    else:
                        shore[demand_id] += 1
                        temporary_unloads += 1
                else:
                    occupancy[target] = demand_id
                    internal_moves += 1
            route_count += 1
            edge_count += len(path) - 1
            total_cost += problem.fixed_cost + len(path) - 1
        if any(shore.values()):
            raise SolutionError(f"port {port}: cargo left on shore")
        onboard = Counter(item for item in occupancy if item != EMPTY)
        # 목적지가 같은 수요도 ID별로 비교해야 다른 차량으로 바꿔 싣는 오류를 잡는다.
        for demand_id, demand in enumerate(problem.demands):
            expected = demand.quantity if demand.origin <= port < demand.destination else 0
            if onboard[demand_id] != expected:
                raise SolutionError(f"port {port}: onboard count differs for demand {demand_id}")
            if demand.destination == port and delivered[demand_id] != demand.quantity:
                raise SolutionError(f"port {port}: delivery count differs for demand {demand_id}")
    return ValidationResult(
        total_cost,
        total_cost - problem.lower_bound,
        route_count,
        edge_count,
        temporary_unloads,
        internal_moves,
    )
