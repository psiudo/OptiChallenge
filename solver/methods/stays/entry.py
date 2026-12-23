"""base_solver를 돌리고, 남은 시간에 같은 항구에서 내리는 차량끼리 칸을 바꾼다."""

import json
import sys
import time
from pathlib import Path


def main():
    from base_solver import main as solve

    end = float(sys.argv[3])
    solve()
    if time.monotonic() > end - 0.7:
        return
    from through_moves import improve

    raw = json.loads(Path(sys.argv[1]).read_text())
    target = Path(sys.argv[2])
    answer = json.loads(target.read_text())
    parent_cost = answer["cost"]
    route, log = improve(raw, answer["solution"], end - 0.58)
    if log:
        sys.path.insert(0, str(Path("engines/replay").resolve()))
        from official_util import check_feasibility

        audit = check_feasibility(raw, route)
        assert audit["feasible"] and audit["obj"] + raw["LB"] < parent_cost
        answer.update(solution=route, cost=audit["obj"] + raw["LB"])
    answer["trace"].append(dict(stage="same_destination", before=parent_cost, changes=log))
    target.write_text(json.dumps(answer))


if __name__ == "__main__":
    main()
