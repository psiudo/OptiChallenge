"""C++로 만든 slot_dp에 항해를 넘겨 칸 배치를 고친다."""

import subprocess
import time


def encode(raw, solution):
    events = [
        (port, demand, path) for port in range(raw["P"]) for path, demand in solution[str(port)]
    ]
    lines = [
        [raw["N"], len(raw["E"]), len(raw["K"]), raw["F"], len(events)],
        *raw["E"],
        [d for (_, d), _ in raw["K"]],
        *[[port, demand, len(path), *path] for port, demand, path in events],
    ]
    return "\n".join(" ".join(map(str, row)) for row in lines)


def improve(raw, plan, seed, deadline):
    """deadline까지 고친 항해를 돌려준다. 남은 시간이 없으면 받은 항해를 그대로 돌려준다."""
    stream = encode(raw, {str(p): r for p, r in plan.items()})
    millis = int((deadline - time.monotonic()) * 1000) - 12
    if millis < 10:
        return plan
    rows = subprocess.check_output(
        ["./slot_dp", "3", str(seed), str(millis)],
        input=stream,
        text=True,
        stderr=subprocess.DEVNULL,
    ).splitlines()
    revised = {p: [] for p in range(raw["P"])}
    for row in rows[1:]:
        p, d, *path = map(int, row.split())
        revised[p].append([path, d])
    return revised
