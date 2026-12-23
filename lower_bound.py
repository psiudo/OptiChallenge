"""배마다 반드시 필요한 작업 횟수와 주행 거리의 하한을 구한다.

    python lower_bound.py --distance

만선으로 출항할 때 입구 옆 칸에 서야 하는 차를 이용해 추가 작업 횟수의 하한을 증명한다.
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "solver" / "engines"))

from problem import GATE, Problem  # noqa: E402


@dataclass(frozen=True)
class GateBound:
    """승·하선 외에 꼭 필요한 작업 수와 그 하한을 증명하는 만선 출항 항구."""

    extra_moves: int
    witness_ports: tuple[int, ...] = ()


def _gate_states(problem: Problem, port: int, gate_bays: int) -> list[tuple[int, ...]]:
    """입구 칸에 놓일 수 있는 수요 ID 조합. 같은 수요의 차량은 구분하지 않는다."""
    demands = problem.demands
    onboard = [i for i, d in enumerate(demands) if d.origin <= port < d.destination]
    last_in = {i for i in onboard if demands[i].origin == port}
    first_out = {i for i in onboard if demands[i].destination == port + 1}

    states = []
    for state in combinations_with_replacement(onboard, gate_bays):
        if any(count > demands[i].quantity for i, count in Counter(state).items()):
            continue
        if last_in and last_in.isdisjoint(state):
            continue
        if first_out and first_out.isdisjoint(state):
            continue
        states.append(state)
    return states


def additional_moves_bound(problem: Problem) -> GateBound:
    """입구 이웃이 한두 칸인 배에서 추가 작업 0·1·2회까지 판별하는 보수적 하한.

    한 대를 선외에 내렸다 다시 실으면 두 작업이다. 따라서 두 번 미만인 해에서는
    각 만선 출항의 마지막 승선 차량과 다음 항구의 첫 하선 차량이 입구 옆에 있어야 한다.
    입구 칸끼리의 위치 차이는 무시해도 필요한 이동만 세므로 하한이 된다.
    """
    gate_bays = len(set(problem.adjacency[GATE]))
    if gate_bays not in (1, 2):
        return GateBound(0)

    loads = [0] * problem.port_count
    for demand in problem.demands:
        for port in range(demand.origin, demand.destination):
            loads[port] += demand.quantity

    choices = {}
    for port, load in enumerate(loads):
        if load == problem.node_count - 1:
            states = _gate_states(problem, port, gate_bays)
            if not states:
                return GateBound(2, (port,))
            choices[port] = states

    strongest = GateBound(0)
    for a, b in combinations(choices, 2):
        pair_bound = 2
        for before in choices[a]:
            for after in choices[b]:
                left = Counter(before) - Counter(after)
                entered = Counter(after) - Counter(before)
                # 여전히 타고 있는 차가 입구를 비웠거나, 이미 타던 차가 입구로 왔다.
                moved_out = sum(q for i, q in left.items() if problem.demands[i].destination > b)
                moved_in = sum(q for i, q in entered.items() if problem.demands[i].origin <= a)
                pair_bound = min(pair_bound, moved_out + moved_in)
                if pair_bound == 0:
                    break
            if pair_bound == 0:
                break
        if pair_bound > strongest.extra_moves:
            strongest = GateBound(pair_bound, (a, b))
        if strongest.extra_moves == 2:
            break
    return strongest


def travel_distance_bound(problem: Problem) -> int:
    """각 차량이 항해 중 도달해야 하는 최대 깊이로부터 총 주행거리 하한을 구한다.

    깊이 r보다 얕은 칸이 k개라면 그 안에서 여행을 마치는 차량은 최대 k대까지
    동시에 실을 수 있다. 차량이 도착할 때마다 k대를 초과하면 가장 늦게 내릴 차를
    제외한다. 더 일찍 내리는 차를 남기면 이후의 적재 기회가 줄지 않으므로,
    이 방법은 얕은 칸만 쓸 수 있는 최대 대수를 센다.

    제외된 차는 적어도 한 번 깊이 r에 닿아야 한다. 차량은 입구에서 출발해
    입구로 돌아오므로, 모든 깊이에서 제외 대수를 더하고 두 배 한다.
    """
    arrivals = [[] for _ in range(problem.port_count)]
    for demand in problem.demands:
        arrivals[demand.origin].append((demand.destination, demand.quantity))

    bays_per_depth = Counter(problem.gate_distances[1:])
    shallow_capacity = 0
    required_distance = 0
    for depth in range(1, max(bays_per_depth) + 1):
        remaining = [0] * problem.port_count
        onboard = 0
        for port, loads in enumerate(arrivals):
            onboard -= remaining[port]
            remaining[port] = 0
            for destination, quantity in loads:
                remaining[destination] += quantity
                onboard += quantity
            excess = max(0, onboard - shallow_capacity)
            required_distance += 2 * excess
            onboard -= excess
            for destination in range(problem.port_count - 1, port, -1):
                if not excess:
                    break
                excluded = min(remaining[destination], excess)
                remaining[destination] -= excluded
                excess -= excluded
        shallow_capacity += bays_per_depth[depth]
    return required_distance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        help="대회 형식의 선박 JSON (생략하면 2025년 본선 10문제)",
    )
    parser.add_argument("--distance", action="store_true", help="항해 전체의 주행거리 하한도 표시")
    args = parser.parse_args()

    def show(label: str, raw: dict) -> None:
        problem = Problem.from_mapping(raw)
        bound = additional_moves_bound(problem)
        mandatory = 2 * sum(d.quantity for d in problem.demands)
        evidence = ", ".join(map(str, bound.witness_ports)) or "없음"
        total = mandatory + bound.extra_moves
        distance = f"  {travel_distance_bound(problem):>8}" if args.distance else ""
        print(
            f"{label:>4}  {mandatory:>6}  {bound.extra_moves:>4}  {total:>6}{distance}  {evidence}"
        )

    distance_title = "  거리하한" if args.distance else ""
    print(f"문제    승하선  추가  작업하한{distance_title}  만선 항구")
    if args.input:
        show(args.input.stem, json.loads(args.input.read_bytes()))
    else:
        for number in range(1, 11):
            name = ("P" if number in (1, 2, 3, 4, 5, 10) else "H") + str(number)
            problem = PROJECT / "contest" / "problems" / f"prob{number}.json"
            show(name, json.loads(problem.read_bytes()))


if __name__ == "__main__":
    main()
