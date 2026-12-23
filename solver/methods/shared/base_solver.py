"""입구 충돌이 있는 항해에서 환적과 항구별 접근 경로를 함께 선택한다."""

import json
import subprocess
import sys
import time
from pathlib import Path

from gate_split import alternatives


def solve_child(src, dst, deadline, seed):
    from joint_model import joint

    raw = json.loads(src.read_text())
    answer = json.loads(dst.read_text())
    info, candidate = joint(raw, answer, seed, deadline)
    info.update(stage="joint_corridors", parent=answer["cost"] - raw["LB"])
    if candidate and candidate["objective"] + raw["LB"] < answer["cost"]:
        answer.update(solution=candidate["solution"], cost=candidate["objective"] + raw["LB"])
    answer.setdefault("trace", []).append(info)
    dst.with_suffix(".candidate").write_text(json.dumps(answer))


def main():
    src, dst = map(Path, sys.argv[1:3])
    deadline, seed = float(sys.argv[3]), int(sys.argv[4])
    if sys.argv[5:] == ["repair"]:
        solve_child(src, dst, deadline, seed)
        return
    if not alternatives(json.loads(src.read_text())):
        import gate_split

        gate_split.main()
        return
    reserve = min(18.0, (deadline - time.monotonic()) * 0.30)
    subprocess.run(
        [sys.executable, "gate_split.py", str(src), str(dst), str(deadline - reserve), str(seed)],
        check=True,
    )
    try:
        subprocess.run(
            [
                sys.executable,
                __file__,
                str(src),
                str(dst),
                str(deadline - 0.30),
                str(seed),
                "repair",
            ],
            timeout=max(0.01, deadline - time.monotonic() - 0.18),
            check=True,
        )
    except subprocess.TimeoutExpired:
        answer = json.loads(dst.read_text())
        answer.setdefault("trace", []).append(
            dict(
                stage="joint_corridors",
                status="DEADLINE",
                parent=answer["cost"] - json.loads(src.read_text())["LB"],
            )
        )
        dst.write_text(json.dumps(answer))
        return
    dst.with_suffix(".candidate").replace(dst)


if __name__ == "__main__":
    main()
