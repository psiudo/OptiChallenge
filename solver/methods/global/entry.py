"""base_solver의 시간을 최대 10초 떼어 배 전체 차량의 칸을 다시 배정한다.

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
        if raw["N"] <= 250 and end - time.monotonic() > 0.8:
            from join_stays import repair as join

            before = time.monotonic()
            changes = join(raw, answer, before + 0.65 * (end - before), seed)
            accept("체류 연결", changes)
    if end - time.monotonic() > 0.17:
        from calendar_matching import repair as match
        from corridor_master import repair as master

        boundary = time.monotonic() + 0.80 * (end - time.monotonic())
        changes = master(raw, answer, boundary, seed)
        accept("전 차량 배정", changes)
        if end - time.monotonic() > 0.25:
            changes = match(raw, answer, end, seed)
            accept("통로 고정 배정", changes)


def main():
    src, dst = map(Path, sys.argv[1:3])
    end, seed = float(sys.argv[3]), int(sys.argv[4])
    if sys.argv[5:] == ["tail"]:
        repair(src, dst, end, seed)
        return
    from base_solver import main as incumbent

    hard_limit = end
    # 양방향 초기 탐색에서 전체 예산의 8%를 빼 전 차량 배정에 준다.
    # 개별 항구의 고정비를 줄일 여지도 남아 있으므로 주어진 상한을 함께 쓴다.
    sys.argv[3] = str(end - min(10.0, 0.08 * (end - time.monotonic())))
    incumbent()
    sys.argv[3] = str(hard_limit)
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
