"""대회 JSON을 검증하고, 모든 후보 계획이 공유할 읽기 전용 입력으로 변환한다."""

from collections.abc import Mapping
from dataclasses import dataclass, field

GATE = 0
EMPTY = -1
Solution = dict[int, list[tuple[list[int], int]]]


class InputError(ValueError):
    """입력이나 실행 옵션이 허용한 형식·범위를 벗어난 경우."""


def integer(value: object, name: str, minimum: int = 0) -> int:
    """참·거짓 값과 실수를 정수로 묵시적으로 바꾸지 않고 거부한다."""
    if type(value) is not int or value < minimum:
        raise InputError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class Demand:
    """출발 항구·도착 항구가 같은 차량 묶음. quantity는 그 묶음의 대수다."""

    origin: int
    destination: int
    quantity: int


@dataclass(frozen=True)
class Problem:
    """검증한 선박 구조와 수요. 탐색 중 이 객체의 값은 바꾸지 않는다.

    node_count는 출입구를 포함한 칸 수, port_count는 방문 항구 수이다.
    demands의 인덱스가 이동 기록의 수요 ID이며, 같은 수요의 여러 차량은 ID를 공유한다.
    adjacency는 일반 이동 연결, move_adjacency는 검사기 호환용 내부 이동 연결이다."""

    node_count: int
    port_count: int
    fixed_cost: int
    lower_bound: int
    edges: tuple[tuple[int, int], ...]
    demands: tuple[Demand, ...]
    adjacency: tuple[tuple[int, ...], ...] = field(repr=False)
    move_adjacency: tuple[tuple[int, ...], ...] = field(repr=False)
    gate_distances: tuple[int, ...] = field(repr=False)
    internal_edges: str = "checker"

    @classmethod
    def from_mapping(cls, raw: Mapping, *, internal_edges: str = "checker") -> "Problem":
        if internal_edges not in {"checker", "undirected"}:
            raise InputError("internal_edges must be 'checker' or 'undirected'")
        if not isinstance(raw, Mapping):
            raise InputError("problem must be a JSON object")
        missing = {"N", "P", "E", "K", "F", "LB"} - raw.keys()
        if missing:
            raise InputError(f"missing fields: {', '.join(sorted(missing))}")
        node_count = integer(raw["N"], "N", 2)
        port_count = integer(raw["P"], "P", 2)
        fixed_cost = integer(raw["F"], "F")
        lower_bound = integer(raw["LB"], "LB")
        adjacency = [[] for _ in range(node_count)]
        move_adjacency = [[] for _ in range(node_count)]
        edges = []
        seen = set()
        if not isinstance(raw["E"], (list, tuple)):
            raise InputError("E must be a list of [source, destination] pairs")
        for index, edge in enumerate(raw["E"]):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise InputError(f"E[{index}] must contain two node IDs")
            source = integer(edge[0], f"E[{index}][0]")
            target = integer(edge[1], f"E[{index}][1]")
            if max(source, target) >= node_count or source == target:
                raise InputError(f"E[{index}] has an out-of-range node or self-loop")
            if (source, target) in seen:
                raise InputError(f"E[{index}] repeats a directed edge")
            seen.add((source, target))
            edges.append((source, target))
            adjacency[source].append(target)
            adjacency[target].append(source)
            # 제공 검사기의 내부 이동 방향 처리를 맞춘다. 공식 양방향 모드는 별도 선택한다.
            move_adjacency[source].append(target)
        distances = [-1] * node_count
        distances[GATE] = 0
        queue = [GATE]
        for source in queue:
            for target in adjacency[source]:
                if distances[target] < 0:
                    distances[target] = distances[source] + 1
                    queue.append(target)
        if -1 in distances:
            raise InputError("every node must be reachable from gate 0")

        demands = []
        onboard = [0] * port_count
        if not isinstance(raw["K"], (list, tuple)):
            raise InputError("K must be a list of [[origin, destination], quantity]")
        for index, item in enumerate(raw["K"]):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise InputError(f"K[{index}] must contain OD and quantity")
            od, quantity = item
            if not isinstance(od, (list, tuple)) or len(od) != 2:
                raise InputError(f"K[{index}] OD must contain two port IDs")
            origin = integer(od[0], f"K[{index}] origin")
            destination = integer(od[1], f"K[{index}] destination")
            quantity = integer(quantity, f"K[{index}] quantity", 1)
            if not origin < destination < port_count:
                raise InputError(f"K[{index}] requires 0 <= origin < destination < P")
            demands.append(Demand(origin, destination, quantity))
            for port in range(origin, destination):
                onboard[port] += quantity
        if any(count > node_count - 1 for count in onboard):
            raise InputError("onboard demand exceeds N - 1 slots at some port")
        return cls(
            node_count,
            port_count,
            fixed_cost,
            lower_bound,
            tuple(edges),
            tuple(demands),
            tuple(tuple(sorted(neighbors)) for neighbors in adjacency),
            tuple(tuple(neighbors) for neighbors in move_adjacency),
            tuple(distances),
            internal_edges,
        )
