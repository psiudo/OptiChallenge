"""기존 선택기의 완성 해를 받고 제한 시간 안에서 운송 구간의 칸을 함께 교환한다."""

import json
import subprocess
import sys
import time
from pathlib import Path

from chain_engine import refine


def transport_legs(raw, solution):
    from interval_region import shore_plan

    plan = {int(p): moves for p, moves in solution.items()}
    if any(path[0] and path[-1] for moves in plan.values() for path, _ in moves):
        plan = shore_plan(raw, plan)
    active, legs = {}, []
    for port in range(raw["P"]):
        for path, group in plan[port]:
            if path[0]:
                origin, known_group = active.pop(path[0])
                if origin == port:
                    return []
                assert known_group == group and origin < port
                legs.append((origin, port, group, path[0]))
            else:
                active[path[-1]] = port, group
    assert not active
    return legs


def improve(raw, answer, deadline, seed):
    from official_util import check_feasibility

    previous = answer["cost"]
    legs = transport_legs(raw, answer["solution"])
    remaining = deadline - time.monotonic() - 0.85
    trace = dict(stage="interval_chain", initial=previous, seconds_available=remaining)
    if remaining > 0.1 and legs:
        result = refine(raw["N"], raw["P"], raw["F"], raw["E"], legs, remaining, seed)
        moves = result.pop("moves")
        trace.update(result)
        if moves and result["cost"] < previous:
            plan = dict(enumerate(moves))
            audit = check_feasibility(raw, plan)
            assert audit["feasible"] and audit["obj"] + raw["LB"] == result["cost"]
            answer.update(solution=plan, cost=result["cost"])
    trace["returned"] = answer["cost"]
    answer["trace"].append(trace)
    return answer


def main():
    src, dst, end, seed = sys.argv[1:]
    subprocess.run([sys.executable, "pick_engine.py", src, dst, end, seed], check=True)
    choice = Path("choice.txt").read_text().strip()
    sys.path.insert(0, str(Path("engines", choice).resolve()))
    raw = json.loads(Path(src).read_text())
    answer = improve(raw, json.loads(Path(dst).read_text()), float(end), int(seed))
    Path(dst).write_text(json.dumps(answer))


if __name__ == "__main__":
    main()
