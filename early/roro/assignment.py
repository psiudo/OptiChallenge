"""이번 항구의 빈칸 배정만 CP-SAT로 함께 결정한다.

칸의 표식은 목적지 번호이며 0은 빈칸이다. 빈 경로 트리의 부모 표식이
자식 표식보다 작거나 같아야 앞쪽 통로가 먼저 막히지 않는다.
목적지별 대수는 정확히 맞춘다. 목적함수는 거리·방해 비용의 근사값이며,
전체 운항 비용의 최적성을 보장하는 모형은 아니다."""

import time
from collections import Counter

from .budget import Deadline
from .problem import InputError, Problem


def assign_slots(
    problem: Problem,
    load: list[int],
    distances: list[int],
    parents: list[int],
    reachable: list[int],
    downstream: list[Counter[int]],
    deadline: Deadline,
) -> tuple[dict[int, int] | None, dict]:
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:
        raise InputError(
            'integer strategy requires ortools; run: pip install -e ".[integer]"'
        ) from error

    started = time.monotonic()
    destinations = Counter(problem.demands[item].destination for item in load)
    # 모형 구성에도 시간이 든다. 큰 배정은 정수 변수를 늘리는 대신
    # 기존 차량의 방해를 고려하는 규칙 배치로 돌린다.
    if len(reachable) > 140 or len(destinations) > 8 or deadline.remaining() < 0.12:
        return None, {"status": "skipped_size_or_time", "seconds": 0.0}
    model = cp_model.CpModel()
    labels = {}
    selected = {}
    terms = []
    for node in reachable:
        deadline.check()
        labels[node] = model.new_int_var(0, problem.port_count - 1, f"destination_{node}")
        choices = []
        for destination in destinations:
            variable = model.new_bool_var(f"assign_{node}_{destination}")
            selected[node, destination] = variable
            choices.append(variable)
            earlier = sum(n for d, n in downstream[node].items() if d < destination)
            terms.append(variable * (2 * distances[node] + 2 * problem.fixed_cost * earlier))
        model.add(sum(choices) <= 1)
        model.add(labels[node] == sum(d * selected[node, d] for d in destinations))
        if parents[node] != 0:
            model.add(labels[parents[node]] <= labels[node])
    for destination, count in destinations.items():
        model.add(sum(selected[node, destination] for node in reachable) == count)
    model.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = min(0.10, max(0.001, deadline.remaining() - 0.02))
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    statistics = {
        "status": solver.status_name(status),
        "seconds": time.monotonic() - started,
        "slots": len(reachable),
    }
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, statistics
    statistics.update(objective=solver.objective_value, bound=solver.best_objective_bound)
    return {
        node: solver.value(label) for node, label in labels.items() if solver.value(label)
    }, statistics
