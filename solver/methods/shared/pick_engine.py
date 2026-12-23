"""경로 생성 전에 선박의 크기·통로·운송 수요만 보고 선택한다."""

import json
import os
import sys
from pathlib import Path

from engine_policy import features, predict

if __name__ == "__main__":
    src, dst, end, seed = sys.argv[1:]
    source = Path(src).resolve()
    target = Path(dst).resolve()
    raw = json.loads(source.read_text())
    model = json.loads(Path("engine_policy.json").read_text())
    method = predict(features(raw), model)
    Path("choice.txt").write_text(method)
    os.chdir(Path("engines") / method)
    os.execv(
        sys.executable,
        [sys.executable, "ship_solver.py", str(source), str(target), end, seed, "open"],
    )
