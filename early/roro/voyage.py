"""학습한 정책으로 항해 전체의 그래프에서 고칠 적재 위치와 수정 연산을 선택한다.

그래프의 노드는 (항구, 선박 칸)이다. 같은 항구의 실제 통로와, 같은 칸의 이전·다음
항구를 서로 다른 관계로 연결한다. 보상은 수정 후 항해를 완성해서 얻은 실제 절감액이다.
"""

import json
import math
import time
from pathlib import Path

import numpy as np

from .problem import Problem
from .validation import validate_solution
from .voyage_kernel import construct, encode

ACTIONS = 6
FEATURES = 12
WIDTH = 16
_KERNEL_READY = False


def prepare_kernel() -> float:
    """입력과 무관한 2칸 예제로 JIT를 준비한다. 평가 문제의 후보는 미리 계산하지 않는다."""
    global _KERNEL_READY
    started = time.perf_counter()
    if not _KERNEL_READY:
        problem = Problem.from_mapping(
            {"N": 2, "P": 2, "E": [[0, 1]], "K": [[[0, 1], 1]], "F": 100, "LB": 0}
        )
        data = encode(problem)
        for record in (False, True):
            construct(
                *data,
                np.zeros(2, np.int64),
                np.ones(2, np.bool_),
                np.zeros((2, 2, 2)),
                np.zeros((2, 2)),
                record,
            )
        _KERNEL_READY = True
    return time.perf_counter() - started


def initial_state(problem, data, deadline=float("inf"), return_count=False):
    """추가 초기 후보 최대 16개 중 가장 싼 완성 배치를 반환한다.

    탐색 상태는 (비용, 배치 기준, 내부 이동 허용, 자리 선호도,
    통로 우선순위, 출항 배치, 재작업 표시) 순서의 튜플이다.
    변경할 배열은 mutate에서 복사하므로 채택하지 않은 후보가 원래 배치를 바꾸지 않는다.
    """
    p, n = problem.port_count, problem.node_count
    biases = np.zeros((p, p, n))
    tree_keys = np.tile(np.arange(n, dtype=float), (p, 1))
    best = None
    count = 0
    for mode in range(8):
        for relocate in (True, False):
            if best is not None and time.monotonic() >= deadline:
                return (best, count) if return_count else best
            modes = np.full(p, mode, np.int64)
            relocation = np.full(p, relocate, np.bool_)
            cost, _, placements, blame = construct(
                *data, modes, relocation, biases, tree_keys, False
            )
            count += 1
            if cost >= 0 and (best is None or cost < best[0]):
                best = (cost, modes, relocation, biases, tree_keys, placements, blame)
    return (best, count) if return_count else best


def mutate(problem, state, action, port, slot, rng):
    """배치 계획의 우선순위만 수정한다. 여기서 실제 차량을 꺼내는 비용은 생기지 않는다."""
    _, modes, relocation, biases, tree_keys, placements, _ = state
    modes, relocation = modes.copy(), relocation.copy()
    biases, tree_keys = biases.copy(), tree_keys.copy()
    p, n = problem.port_count, problem.node_count
    if action == 0:
        modes[port] = rng.integers(8)
        relocation[port] = rng.random() < 0.5
    elif action == 1:
        tree_keys[port] = rng.random(n)
    elif action == 2:
        modes[port] = 0
        biases[port] = rng.uniform(-0.5, 0.5, (p, n))
    else:
        modes[port] = 0
        nodes = {slot}
        frontier = [slot]
        for _ in range(action - 2):
            frontier = [v for u in frontier for v in problem.adjacency[u] if v not in nodes]
            nodes.update(frontier)
        if placements[port, slot] >= 0 and action != 5:
            destinations = [problem.demands[placements[port, slot]].destination]
        else:
            destinations = range(port + 1, p)
        for destination in destinations:
            for node in nodes:
                biases[port, destination, node] += rng.normal(0, 0.5)
    return modes, relocation, biases, tree_keys


def transition(problem, data, state, action, port, slot, rng):
    """우선순위를 바꾸고 항해를 다시 구성한다. 완성할 수 없는 후보는 오류로 처리한다."""
    decision = mutate(problem, state, action, port, slot, rng)
    cost, _, placements, blame = construct(*data, *decision, False)
    if cost < 0:
        raise RuntimeError("repair did not produce a complete voyage")
    return (cost, *decision, placements, blame)


def graph_features(problem, state):
    """한 배치의 비용 원인을 그대로 보여주고, 실제 통로 이웃을 따로 집계한다."""
    _, modes, relocation, _, _, placements, blame = state
    p, n = problem.port_count, problem.node_count
    features = np.zeros((p, n, FEATURES), np.float32)
    occupied = placements >= 0
    ports = np.arange(p)[:, None]
    origins = np.array([d.origin for d in problem.demands] + [-1])
    destinations = np.array([d.destination for d in problem.demands] + [-1])
    new = occupied & (origins[placements] == ports)
    incoming = (
        np.bincount(
            [d.origin for d in problem.demands],
            weights=[d.quantity for d in problem.demands],
            minlength=p,
        )
        / n
    )
    mask = new | (blame > 0)
    features[:, :, 0] = 1
    features[:, :, 1] = occupied
    features[:, :, 2] = new
    features[:, :, 3] = np.where(occupied, (destinations[placements] - ports) / p, 0)
    features[:, :, 4] = np.array(problem.gate_distances) / max(1, max(problem.gate_distances))
    features[:, :, 5] = np.array([len(row) for row in problem.adjacency]) / 6
    features[:, :, 6] = np.minimum(8, blame / max(1, 2 * problem.fixed_cost))
    features[:, :, 7] = ports / p
    features[:, :, 8] = incoming[:, None]
    features[:, :, 9] = np.count_nonzero(occupied, axis=1)[:, None] / n
    features[:, :, 10] = modes[:, None] / 7
    features[:, :, 11] = relocation[:, None]
    features[-1] = 0
    features[:, 0] = 0
    mask[-1] = False
    mask[:, 0] = False
    if not mask.any():
        mask[:-1, 1:] = True
    return features, mask


def graph_matrix(problem):
    """행 정규화한 실제 선박 통로. 칸 번호로 만든 가상 이웃은 사용하지 않는다."""
    from scipy.sparse import csr_matrix

    row, col, values = [], [], []
    for node, neighbors in enumerate(problem.adjacency):
        for other in neighbors:
            row.append(node)
            col.append(other)
            values.append(1 / len(neighbors))
    return csr_matrix(
        (np.array(values, np.float32), (row, col)),
        shape=(problem.node_count, problem.node_count),
    )


def temporal_mean(values):
    """같은 칸의 이전·다음 항구에 각각 0.5를 곱해 더한다. 범위 밖 항구는 0이다."""
    output = np.zeros_like(values)
    output[1:] += 0.5 * values[:-1]
    output[:-1] += 0.5 * values[1:]
    return output


class NumpyPolicy:
    """학습된 두 층 메시지 전달을 NumPy로 실행한다. 채택한 배치가 바뀔 때만 다시 계산한다."""

    def __init__(self, parameters):
        self.parameters = {name: np.array(value, np.float32) for name, value in parameters.items()}

    def logits(self, features, adjacency, no_messages=False):
        values = features
        p, n, _ = values.shape
        for layer in range(2):
            neighbor = (
                adjacency.dot(values.transpose(1, 0, 2).reshape(n, -1))
                .reshape(n, p, -1)
                .transpose(1, 0, 2)
            )
            temporal = temporal_mean(values)
            if no_messages:
                neighbor = np.zeros_like(neighbor)
                temporal = np.zeros_like(temporal)
            joined = np.concatenate([values, neighbor, temporal], axis=-1)
            values = np.maximum(
                0,
                joined @ self.parameters[f"layers.{layer}.weight"].T
                + self.parameters[f"layers.{layer}.bias"],
            )
        return values @ self.parameters["head.weight"].T + self.parameters["head.bias"]


def probabilities(features, mask, logits=None):
    """허용된 (항구, 칸, 연산)의 확률을 한 줄로 펼친다. logits가 없으면 비용 규칙이다."""
    # 비용 원인을 찾는 규칙은 사전 확률로만 쓴다. 학습은 그 규칙을 수정할 수 있다.
    prior = np.log(0.1 + features[:, :, 6])[:, :, None]
    scores = np.broadcast_to(prior, (*mask.shape, ACTIONS)).copy()
    if logits is not None:
        scores += logits
    scores[~mask] = -1e9
    scores -= scores.max()
    probability = np.exp(scores).reshape(-1)
    probability /= probability.sum()
    return probability


def finish(problem, data, best):
    """선택한 계획의 실제 경로를 만들고, 별도 검사기로 비용과 제약을 다시 확인한다."""
    cost, records, _, _ = construct(*data, *best[1:5], True)
    solution = {port: [] for port in range(problem.port_count)}
    for row in records[1:]:
        solution[int(row[0])].append((row[2:].tolist(), int(row[1])))
    checked = validate_solution(problem, solution)
    assert checked.total_cost == cost == best[0]
    return solution, checked


def original_portfolio(problem, deadline):
    """기존 20개 초기 후보의 목록과 순서를 유지한다. 완성한 가장 좋은 계획도 보존한다."""
    from .budget import Deadline
    from .packing import PackingChoice, PackingConstructor
    from .reservation import reservation_seed
    from .search import INITIAL_PLANS, PACKING_CHOICES

    limit = Deadline(deadline)
    best = None
    count = 0
    if problem.node_count <= 64 and problem.port_count <= 6:
        solution = reservation_seed(problem, Deadline(min(deadline, time.monotonic() + 2)))
        if solution is not None:
            checked = validate_solution(problem, solution)
            best = checked.total_cost, solution
    portfolio = [("leaf_near", True, c) for c in PACKING_CHOICES[1:]]
    portfolio.extend((m, r, PackingChoice()) for m, r in INITIAL_PLANS)
    try:
        for mode, relocate, choice in portfolio:
            candidate = PackingConstructor(
                problem,
                mode=mode,
                relocate=relocate,
                choices=[choice] * problem.port_count,
                deadline=limit,
            )
            candidate.run()
            count += 1
            if best is None or candidate.total_cost < best[0]:
                best = candidate.total_cost, candidate.routes
    except TimeoutError:
        pass
    return best, count


def _search(
    raw,
    seconds=10,
    seed=0,
    method="causal",
    parameters=None,
    max_trials=None,
    hybrid=False,
    temperature=0.0,
    internal_edges="checker",
):
    preparation = prepare_kernel()
    started = time.perf_counter()
    problem = Problem.from_mapping(raw, internal_edges=internal_edges)
    data = encode(problem)
    _, n = problem.port_count, problem.node_count
    rng = np.random.default_rng(seed)
    deadline = time.monotonic() + max(0, seconds - (time.perf_counter() - started) - 1.5)
    incumbent, original_count = original_portfolio(problem, deadline) if hybrid else (None, 0)
    if hybrid and (original_count < 20 or time.monotonic() >= deadline):
        if incumbent is None:
            raise TimeoutError("no complete original candidate within the supplied budget")
        solution, checked = incumbent[1], validate_solution(problem, incumbent[1])
        return {
            "solution": solution,
            "cost": checked.total_cost,
            "objective": checked.objective,
            "unloads": checked.temporary_unloads,
            "internal": checked.internal_moves,
            "edges": checked.edge_count,
            "trials": original_count,
            "history": [],
            "attempts": [0] * ACTIONS,
            "improvements": [0] * ACTIONS,
            "graph_calls": 0,
            "selection_seconds": 0.0,
            "original_candidates": original_count,
            "used_new_search": False,
            "uphill_accepted": 0,
            "seconds": time.perf_counter() - started,
            "preparation_seconds": preparation,
        }
    best, initial_count = initial_state(problem, data, deadline, return_count=True)
    current = best
    matrix = graph_matrix(problem)
    policy = NumpyPolicy(parameters) if parameters is not None else None
    history = [[original_count + initial_count, best[0], time.perf_counter() - started]]
    trials, calls, selection_seconds = original_count + initial_count, 0, 0.0
    attempts, gains = [0] * ACTIONS, [0] * ACTIONS
    cached_state, distribution = None, None
    step, uphill_accepted = 0, 0
    while time.perf_counter() - started < seconds - 1.5 and (
        max_trials is None or trials < max_trials
    ):
        # 탐색할 계획과 반환할 최선 계획을 분리한다. 담금질 중 손해를 보더라도 최선값은 잃지 않는다.
        if temperature > 0 and step > 0 and step % 512 == 0:
            current = best
        selection_start = time.perf_counter()
        if cached_state is not current:
            features, mask = graph_features(problem, current)
            logits = policy.logits(features, matrix, method == "no_messages") if policy else None
            distribution = probabilities(features, mask, logits)
            if method == "random":
                distribution = np.repeat(mask.reshape(-1), ACTIONS).astype(float)
                distribution /= distribution.sum()
            cumulative = np.cumsum(distribution, dtype=np.float64)
            cumulative /= cumulative[-1]
            calls += 1
            cached_state = current
        choice = min(
            len(distribution) - 1,
            int(np.searchsorted(cumulative, rng.random(), side="right")),
        )
        location, action = divmod(choice, ACTIONS)
        port, slot = divmod(location, n)
        selection_seconds += time.perf_counter() - selection_start
        candidate = transition(problem, data, current, action, port, slot, rng)
        trials += 1
        attempts[action] += 1
        difference = candidate[0] - current[0]
        if candidate[0] < best[0]:
            gains[action] += best[0] - candidate[0]
            best = candidate
            history.append([trials, best[0], time.perf_counter() - started])
        accept = difference < 0 or (difference == 0 and rng.random() < 0.05)
        if difference > 0 and temperature > 0:
            # 초기 온도는 고정비 F의 배율. 512개 후보 동안 2%까지 식힌 뒤 다시 시작한다.
            current_temperature = max(
                1e-9, temperature * problem.fixed_cost * 0.02 ** ((step % 512) / 511)
            )
            accept = rng.random() < math.exp(-difference / current_temperature)
            uphill_accepted += int(accept)
        if accept:
            current = candidate
            if candidate[0] == best[0]:
                best = candidate
        step += 1
    solution, checked = finish(problem, data, best)
    used_new_search = True
    if incumbent is not None and incumbent[0] < checked.total_cost:
        solution = incumbent[1]
        checked = validate_solution(problem, solution)
        used_new_search = False
    return {
        "solution": solution,
        "cost": checked.total_cost,
        "objective": checked.objective,
        "unloads": checked.temporary_unloads,
        "internal": checked.internal_moves,
        "edges": checked.edge_count,
        "trials": trials,
        "history": history,
        "attempts": attempts,
        "improvements": gains,
        "graph_calls": calls,
        "selection_seconds": selection_seconds,
        "original_candidates": original_count,
        "used_new_search": used_new_search,
        "uphill_accepted": uphill_accepted,
        "seconds": time.perf_counter() - started,
        "preparation_seconds": preparation,
    }


def solve(
    raw: dict,
    *,
    seconds: float = 10,
    seed: int = 0,
    method: str = "annealed_gnn",
    policy_path: str | Path | None = None,
    internal_edges: str = "undirected",
) -> dict:
    """항해 전체의 배치를 고친다. JIT 준비 시간과 문제 풀이 시간을 따로 반환한다.

    method: random(균등 선택), causal(재작업 비용 규칙),
    gnn(학습한 이웃 정보 사용), no_messages(같은 모델의 이웃 집계 제거),
    annealed_gnn(같은 GNN과 초기 온도 0.25F의 담금질).
    기본 휴리스틱의 초기 후보 20개를 먼저 시도하고, 남은 시간에 새 탐색을 수행한다.
    """
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 1.5:
        raise ValueError("seconds must be finite and greater than 1.5")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if method not in ("random", "causal", "gnn", "no_messages", "annealed_gnn"):
        raise ValueError("unknown voyage search method")
    if internal_edges not in ("checker", "undirected"):
        raise ValueError("internal_edges must be checker or undirected")
    preparation = prepare_kernel()
    started = time.perf_counter()
    parameters = None
    if method in ("gnn", "no_messages", "annealed_gnn"):
        path = (
            Path(policy_path)
            if policy_path
            else Path(__file__).resolve().parents[1] / "data/voyage_policy.json"
        )
        parameters = json.loads(path.read_text(encoding="utf-8"))["parameters"]
        shapes = {
            "layers.0.weight": (16, 36),
            "layers.0.bias": (16,),
            "layers.1.weight": (16, 48),
            "layers.1.bias": (16,),
            "head.weight": (6, 16),
            "head.bias": (6,),
        }
        if parameters.keys() != shapes.keys():
            raise ValueError("policy parameter names do not match the voyage model")
        for name, shape in shapes.items():
            value = np.asarray(parameters[name], dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid policy parameter: {name}")
    elapsed = time.perf_counter() - started
    result = _search(
        raw,
        seconds=seconds - elapsed,
        seed=seed,
        method="gnn" if method == "annealed_gnn" else method,
        parameters=parameters,
        hybrid=True,
        temperature=0.25 if method == "annealed_gnn" else 0.0,
        internal_edges=internal_edges,
    )
    result["seconds"] += elapsed
    result["preparation_seconds"] = preparation
    # 기본 해법과 출력 항목 이름을 맞춘다.
    for old, new in (
        ("cost", "total_cost"),
        ("seconds", "elapsed_seconds"),
        ("unloads", "temporary_unloads"),
        ("internal", "internal_moves"),
        ("edges", "edge_count"),
    ):
        result[new] = result.pop(old)
    result["method"] = method
    result["internal_edges"] = internal_edges
    result["within_budget"] = result["elapsed_seconds"] <= seconds
    return result


def main() -> None:
    """문제 JSON을 읽어 이동 경로와 비용을 결과 JSON에 쓴다."""
    import argparse

    parser = argparse.ArgumentParser(description="항해 전체의 배치를 수정하는 탐색")
    parser.add_argument("problem", type=Path)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--method",
        choices=("random", "causal", "gnn", "no_messages", "annealed_gnn"),
        default="annealed_gnn",
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--internal-edges", choices=("checker", "undirected"), default="undirected")
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    args = parser.parse_args()
    try:
        raw = json.loads(args.problem.read_text(encoding="utf-8-sig"))
        result = solve(
            raw,
            seconds=args.seconds,
            seed=args.seed,
            method=args.method,
            policy_path=args.policy,
            internal_edges=args.internal_edges,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    except (OSError, ValueError, TimeoutError) as error:
        parser.exit(2, f"roro.voyage: {error}\n")
    print(
        f"준비 {result['preparation_seconds']:.3f}초 / "
        f"풀이 {result['elapsed_seconds']:.3f}초 / 비용 {result['total_cost']:,}"
    )


if __name__ == "__main__":
    main()
