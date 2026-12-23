"""여러 초기 계획을 만들고, 가장 좋은 계획의 뒤쪽 항구를 반복해서 다시 계산한다."""

import math
import random
import time
from dataclasses import asdict

from .budget import Deadline
from .construction import MODES, Checkpoint
from .packing import PackingChoice, PackingConstructor
from .problem import EMPTY, GATE, InputError, Problem, Solution, integer
from .validation import normalize_solution, validate_solution

# 초기 계획을 만들다가 시간이 끝날 수 있으므로 시도 순서도 탐색 결과에 영향을 준다.
# (배치 기준 이름, 배 안에서 다른 칸으로 옮기기 허용 여부)
INITIAL_PLANS = (
    ("leaf_horizon", True),
    ("leaf_near", True),
    ("near", True),
    ("balanced", True),
    ("rank", True),
    ("leaf_deep", True),
    ("leaf_spread", True),
    ("deep", True),
    ("leaf_horizon", False),
    ("leaf_near", False),
    ("near", False),
    ("balanced", False),
    ("rank", False),
    ("leaf_deep", False),
    ("leaf_spread", False),
    ("deep", False),
)
PACKING_CHOICES = (
    PackingChoice(),
    PackingChoice("conflict"),
    PackingChoice("conflict", noise=0.05),
    PackingChoice("conflict", noise=0.2),
    PackingChoice("affinity"),
)
STRATEGIES = (
    "heuristic",
    "passage_rule",
    "passage_gnn",
    "cached_random",
    "cached_summary",
    "graph_policy",
    "graph_no_blockers",
    "integer",
    "budget_only",
    "random_joint",
    "learned_joint",
    "learned_order",
    "learned_group",
)


def restore_candidate(problem: Problem, solution: Solution) -> PackingConstructor:
    """검증한 초기 이동 계획을 재생해 각 항구 직전의 차량 위치와 비용을 복원한다."""
    solution = normalize_solution(problem, solution)
    validate_solution(problem, solution)
    candidate = PackingConstructor(problem, mode="balanced")
    for port in range(problem.port_count):
        candidate.checkpoints.append(Checkpoint(tuple(candidate.occupancy), candidate.total_cost))
        for path, demand_id in solution[port]:
            candidate.record_move(port, path, demand_id)
            if path[0] != GATE:
                candidate.occupancy[path[0]] = EMPTY
            if path[-1] != GATE:
                candidate.occupancy[path[-1]] = demand_id
    return candidate


def rebuild_suffix(
    base: PackingConstructor, rng: random.Random, deadline: Deadline
) -> tuple[PackingConstructor, int]:
    """항구별 결정을 복사해 바꾸고 첫 변경 항구부터 마지막까지 다시 실행한다.

    새 후보가 비싸거나 시간 안에 완성되지 않아도, 기존 계획은 그대로 남아야 한다."""
    problem = base.problem
    start_port = rng.randrange(max(1, problem.port_count - 1))
    modes = list(base.modes)
    relocations = list(base.relocations)
    choices = list(base.choices)
    changed_ports = [start_port]
    if rng.random() < 0.25:
        changed_ports.extend(
            p for p in range(start_port + 1, problem.port_count) if rng.random() < 0.3
        )
    for port in changed_ports:
        relocations[port] = bool(rng.randrange(2))
        if rng.random() < 0.65:
            choices[port] = rng.choice(PACKING_CHOICES)
            modes[port] = "leaf_near"
        else:
            choices[port] = PackingChoice()
            modes[port] = rng.choice(MODES)
    candidate = PackingConstructor(
        problem,
        seed=rng.randrange(1, 2**30),
        mode=modes,
        relocate=relocations,
        choices=choices,
        deadline=deadline,
        passage_policy=base.passage_policy,
    )
    candidate.run(base, start_port)
    return candidate, start_port


def search(
    problem: Problem,
    *,
    deadline: Deadline | None = None,
    seed: int = 0,
    max_trials: int = 100_000,
    initial_solution: Solution | None = None,
    strategy: str = "heuristic",
    policy_path: str | None = None,
    suffix_deadline: Deadline | None = None,
) -> dict:
    """완성한 후보 중 비용이 가장 작은 계획을 반환한다.

    시드와 후보 수를 함께 고정하면 동일한 탐색을 재현할 수 있다.
    시간으로 중단하면 장비·부하에 따라 마지막으로 완성한 후보가 달라질 수 있다."""
    integer(seed, "seed")
    integer(max_trials, "max_trials")
    if strategy not in STRATEGIES:
        raise InputError(f"strategy must be one of {STRATEGIES}")
    if max_trials == 0 and initial_solution is None:
        raise InputError("max_trials=0 requires an initial solution")
    deadline = deadline or Deadline()
    start = time.monotonic()
    rng = random.Random(seed)
    best = restore_candidate(problem, initial_solution) if initial_solution is not None else None
    history = []
    trials = 0
    repair_stats = {
        "attempts": 0,
        "improvements": 0,
        "removed": 0,
        "order_changes": 0,
        "selection_seconds": 0.0,
        "by_action": {},
    }
    policy = None
    chooser = None
    passage = None
    if strategy in {"passage_rule", "passage_gnn"}:
        from .passage import PassagePolicy

        passage = PassagePolicy("gnn" if strategy == "passage_gnn" else "rule", policy_path)
        if best is not None:
            best.passage_policy = passage
    if strategy in {"cached_random", "cached_summary", "graph_policy", "graph_no_blockers"}:
        from .graph_policy import CachedChooser
        from .improvement import apply_action

        chooser = CachedChooser(strategy, policy_path)
    if (
        chooser is None
        and passage is None
        and strategy not in {"heuristic", "integer", "budget_only"}
    ):
        from .improvement import RepairPolicy, action_menu, apply_action

        if strategy.startswith("learned"):
            if policy_path is None:
                raise InputError("learned strategy requires policy_path")
            policy = RepairPolicy.load(policy_path)
        else:
            policy = RepairPolicy()

    def remember(candidate: PackingConstructor, kind: str, **metadata: object) -> None:
        history.append(
            {
                "trial": trials,
                "objective": candidate.total_cost - problem.lower_bound,
                "seconds": time.monotonic() - start,
                "kind": kind,
                **metadata,
            }
        )

    if best is not None:
        remember(best, "validated_initial_solution")
    portfolio = [("leaf_near", True, choice) for choice in PACKING_CHOICES[1:]]
    if strategy == "integer":
        portfolio.insert(0, ("leaf_near", True, PackingChoice("integer")))
    portfolio.extend((mode, relocate, PackingChoice()) for mode, relocate in INITIAL_PLANS)

    try:
        initial_start = time.monotonic()
        for mode, relocate, choice in portfolio:
            if trials >= max_trials:
                break
            candidate = PackingConstructor(
                problem,
                mode=mode,
                relocate=relocate,
                choices=[choice] * problem.port_count,
                deadline=deadline,
                passage_policy=passage,
            )
            candidate.run()
            trials += 1
            if best is None or candidate.total_cost < best.total_cost:
                best = candidate
                remember(best, "construction", rule=choice.rule, mode=mode)
            # 새 정책이 실제로 탐색할 시간을 남긴다. 첫 유효 후보는 반드시 완성한다.
            if (
                strategy
                in {
                    "budget_only",
                    "random_joint",
                    "learned_joint",
                    "learned_order",
                    "learned_group",
                }
                and math.isfinite(deadline.end)
                and time.monotonic() - initial_start >= 2.0
            ):
                break
        # 후속 이동 탐색에 시간을 남겨도 초기 후보 목록과 순서는 줄이지 않는다.
        if suffix_deadline is not None:
            deadline = Deadline(min(deadline.end, suffix_deadline.end))
        while best is not None and trials < max_trials:
            deadline.check()
            if (policy is not None or chooser is not None) and rng.random() < 0.5:
                selection_start = time.monotonic()
                try:
                    if chooser is not None:
                        action = chooser.choose(best, rng, deadline)
                    else:
                        restriction = (
                            strategy.removeprefix("learned_")
                            if strategy.startswith("learned")
                            else "joint"
                        )
                        actions, features = action_menu(best, rng, restriction)
                        action = actions[policy.choose(features, rng)]
                finally:
                    repair_stats["selection_seconds"] += time.monotonic() - selection_start
                repair_stats["attempts"] += 1
                candidate = apply_action(best, action, rng.randrange(1, 2**30), deadline)
                start_port = action.port
                repair_stats["removed"] += candidate.removed_count
                repair_stats["order_changes"] += candidate.order_changes
                label = action.order + "/" + action.scope
                tally = repair_stats["by_action"].setdefault(label, [0, 0, 0])
                tally[0] += 1
                if candidate.total_cost < best.total_cost:
                    repair_stats["improvements"] += 1
                    tally[1] += 1
                    tally[2] += best.total_cost - candidate.total_cost
            else:
                candidate, start_port = rebuild_suffix(best, rng, deadline)
            trials += 1
            if candidate.total_cost < best.total_cost:
                best = candidate
                remember(best, "suffix_repair", start_port=start_port)
    except TimeoutError:
        pass
    if best is None:
        raise TimeoutError("no complete candidate within the supplied time budget")
    return {
        "solution": best.routes,
        "objective": best.total_cost - problem.lower_bound,
        "trials": trials,
        "history": history,
        "search_seconds": time.monotonic() - start,
        "strategy": strategy,
        "packing_statistics": best.packing_statistics,
        "repair_statistics": repair_stats,
        "graph_builds": chooser.graph_builds if chooser is not None else 0,
        "passage_statistics": passage.statistics if passage is not None else {},
        "construction_rules": {
            "modes": best.modes,
            "relocations": best.relocations,
            "choices": [asdict(c) for c in best.choices],
        },
    }
