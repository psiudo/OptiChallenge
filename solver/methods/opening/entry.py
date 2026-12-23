"""base_solver가 낸 해에서 막힌 통로를 열고 차량의 칸을 다시 배정한다.

제한 시간 안에 더 싼 항해가 나오면 바꾼다.
"""

import json
import subprocess
import sys
import time
from pathlib import Path


def store(path, data):
    pending = path.with_suffix(".writing")
    pending.write_text(json.dumps(data))
    pending.replace(path)


def repair(src, target, end, seed):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "engines/replay"))
    from official_util import check_feasibility

    raw = json.loads(src.read_text())
    answer = json.loads(target.read_text())
    log = []

    def accept(stage, history):
        if answer["cost"] < state["cost"]:
            audit = check_feasibility(raw, {int(p): r for p, r in answer["solution"].items()})
            if not audit["feasible"] or audit["obj"] + raw["LB"] != answer["cost"]:
                raise ValueError("후보 경로 검산 실패")
            state["cost"] = answer["cost"]
            store(target.with_suffix(".saved"), answer)
        log.append(dict(method=stage, after=answer["cost"], details=history))
        store(target.with_suffix(".audit"), log)

    state = dict(cost=answer["cost"])
    solution = answer["solution"]
    extra = sum(map(len, solution.values())) - 2 * sum(q for _, q in raw["K"])
    if extra > 0:
        from through_moves import improve

        route, changes = improve(raw, solution, min(end - 0.1, time.monotonic() + 0.45))
        if changes:
            answer.update(
                solution=route,
                cost=sum(raw["F"] + len(path) - 1 for rows in route.values() for path, _ in rows),
            )
        accept("선내 이동", changes)
    if end - time.monotonic() > 0.4:
        from open_passage import repair as open_lane

        now = time.monotonic()
        changes = open_lane(raw, answer, now + 0.78 * (end - now), seed)
        accept("차를 옮겨 통로 열기", changes)
    if end - time.monotonic() > 0.15:
        from calendar_matching import repair as match

        changes = match(raw, answer, end, seed)
        accept("통로 고정 배정", changes)


def main():
    src, dst = map(Path, sys.argv[1:3])
    end, seed = float(sys.argv[3]), int(sys.argv[4])
    if sys.argv[5:] == ["tail"]:
        repair(src, dst, end, seed)
        return
    from base_solver import main as incumbent

    incumbent()
    parent = json.loads(dst.read_text())
    remaining = end - time.monotonic()
    log = dict(remaining=remaining, before=parent["cost"], status="no_time")
    if remaining > 0.75:
        inner_end = end - 0.62
        try:
            result = subprocess.run(
                [sys.executable, __file__, str(src), str(dst), str(inner_end), str(seed), "tail"],
                timeout=max(0.02, end - time.monotonic() - 0.36),
                capture_output=True,
                text=True,
            )
            log.update(
                status="returned" if result.returncode == 0 else "error",
                error=result.stderr[-1600:],
            )
        except subprocess.TimeoutExpired:
            log["status"] = "time_limit"
        if dst.with_suffix(".audit").exists():
            log["methods"] = json.loads(dst.with_suffix(".audit").read_text())
        if dst.with_suffix(".saved").exists():
            parent = json.loads(dst.with_suffix(".saved").read_text())
    log.update(after=parent["cost"])
    parent.setdefault("trace", []).append(dict(stage="공식 제한 전 마지막 배정", **log))
    store(dst, parent)


if __name__ == "__main__":
    main()
