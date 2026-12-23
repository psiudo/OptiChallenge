"""shared/bidirectional.py와 같되, 두 항해를 차량별 주차 구간 단위로 섞어 다시 조립한다."""

import json
import subprocess
import sys
import time
from pathlib import Path

from calendar_pool import combine
from chain_engine import refine
from chain_select import improve, transport_legs
from engine_policy import features, predict


def reversed_demand(raw):
    last = raw["P"] - 1
    requests = sorted((last - d, last - o, g, n) for g, ((o, d), n) in enumerate(raw["K"]))
    return dict(raw, K=[[[a, b], n] for a, b, g, n in requests]), [g for a, b, g, n in requests]


def forward_plan(solution, ports, groups):
    return {
        ports - 1 - int(port): [[path[::-1], groups[g]] for path, g in reversed(moves)]
        for port, moves in solution.items()
    }


def construct(src, dst, end, seed, method):
    child = subprocess.run(
        [sys.executable, "ship_solver.py", str(src), str(dst), str(end), str(seed), "open"],
        cwd=Path("engines") / method,
    )
    return json.loads(dst.read_text()) if child.returncode == 0 else None


def main():
    src, dst, end, seed = sys.argv[1:]
    start = time.monotonic()
    end, seed = float(end), int(seed)
    budget = end - start
    src, dst = Path(src).resolve(), Path(dst).resolve()
    raw = json.loads(src.read_text())
    primary = predict(features(raw), json.loads(Path("engine_policy.json").read_text()))
    secondary = "detour" if primary != "detour" else "segments"
    sys.path.insert(0, str((Path("engines") / primary).resolve()))
    from official_util import check_feasibility

    mirror, groups = reversed_demand(raw)
    backwards = dst.with_name("reverse_input.json")
    backwards.write_text(json.dumps(mirror))
    short = construct(
        backwards, dst.with_name("short.json"), start + 0.19 * budget, seed + 1009, secondary
    )
    full = construct(src, dst.with_name("main.json"), start + 0.83 * budget, seed, primary)
    parents = []
    if short is not None:
        plan = forward_plan(short["solution"], raw["P"], groups)
        audit = check_feasibility(raw, plan)
        assert audit["feasible"] and audit["obj"] + raw["LB"] == short["cost"]
        short["solution"] = plan
        parents.append(short)
    if full is not None:
        parents.append(full)
    if not parents:
        raise RuntimeError("두 방향 모두 초기 해 생성에 실패했습니다.")
    parents.sort(key=lambda row: row["cost"])
    best = parents[0]
    trace = dict(
        stage="reverse_parent",
        forward_cost=full["cost"] if full else None,
        reverse_cost=short["cost"] if short else None,
        parent_costs=[r["cost"] for r in parents],
    )
    legs = [transport_legs(raw, row["solution"]) for row in parents]
    if all(legs) and time.monotonic() < end - 4:
        from parent_mix import combine as mix

        clean = all(len(s) == sum(q for _, q in raw["K"]) for s in legs) and len(legs) > 1
        trace["pair_operator"] = "stays" if clean else "calendars"
        assembled, status = (mix if clean else combine)(
            raw, legs, end - min(5.0, budget * 0.035), seed
        )
        trace["status"] = status
        if assembled:
            result = refine(raw["N"], raw["P"], raw["F"], raw["E"], assembled, 0.0, seed)
            trace["combined_cost"] = result["cost"]
            if result["moves"] and result["cost"] < best["cost"]:
                plan = dict(enumerate(result["moves"]))
                audit = check_feasibility(raw, plan)
                assert audit["feasible"] and audit["obj"] + raw["LB"] == result["cost"]
                best.update(cost=result["cost"], solution=plan)
    best["trace"].append(trace)
    best = improve(raw, best, end, seed)
    Path("choice.txt").write_text(primary + "+reverse-" + secondary)
    dst.write_text(json.dumps(best))


if __name__ == "__main__":
    main()
