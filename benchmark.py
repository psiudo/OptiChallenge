"""본선 열 문제를 공식 제한 시간으로 풀고, 공개 성적표에 한 팀으로 넣어 다시 채점한다.

    python benchmark.py --seeds 223101 223111 --output benchmark.json

시드 하나가 본선 한 번(열 문제, 제한 시간 합계 1,470초)이다.
문제마다 solve.py를 새 프로세스로 띄우고,
그 프로세스가 시작해서 끝날 때까지의 시간을 제한 시간과 비교한다.
해는 주최 측 검사기(contest/util.py)로 다시 검사한다.
제한 시간을 넘기거나 검사에 떨어지면 공식 규칙대로 그 문제는 -1점이다.
코어 하나만 썼다면 몇 점이었을지도 같은 표로 계산해 함께 남긴다.
"""

import argparse
import contextlib
import hashlib
import io
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from solve import official_checker

PROJECT = Path(__file__).resolve().parent
PROBLEMS = PROJECT / "contest" / "problems"
LIMITS = [60, 180, 240, 90, 120, 240, 120, 120, 60, 240]  # 본선 문제 1~10의 제한 시간(초)


def published(board: Path) -> dict[str, tuple[list, list, str]]:
    """공개 성적표를 읽는다.

    팀 이름 -> (문제별 평가값, 문제별 공개 점수, 본선 순위). 해가 없는 칸의 평가값은 None이다.
    """
    teams = {}
    for line in board.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
        if len(cells) < 23 or not cells[0].isdigit():
            continue
        values = [
            float(cell) if cell.replace(".", "", 1).isdigit() else None for cell in cells[13:23]
        ]
        teams[cells[1]] = (values, [int(cell) for cell in cells[2:12]], cells[0])
    return teams


def standing(teams: dict[str, tuple[list, list, str]], ours: list) -> dict:
    """우리 평가값을 한 팀으로 넣어 채점한다.

    한 문제의 점수는 팀 수에서 더 낮은 평가값을 낸 팀 수를 뺀 값이다.

    해가 없는 칸은 공개 팀이면 공개 점수를 그대로 쓰고, 우리 팀이면 -1점이다.
    """
    size = len(teams) + 1
    table = {name: values for name, (values, _, _) in teams.items()}
    table["ours"] = ours
    totals, points = {}, []
    for name, values in table.items():
        total = 0
        for problem, value in enumerate(values):
            if value is None:
                score = -1 if name == "ours" else teams[name][1][problem]
            else:
                score = size - sum(
                    other[problem] is not None and other[problem] < value
                    for other in table.values()
                )
            total += score
            if name == "ours":
                points.append(score)
        totals[name] = total
    rival = max((name for name in totals if name != "ours"), key=totals.get)
    return dict(
        points=points,
        total=totals["ours"],
        rival=f"본선 {teams[rival][2]}위 팀",
        rival_total=totals[rival],
        rank=1 + sum(total > totals["ours"] for total in totals.values()),
        sole_first=all(total < totals["ours"] for name, total in totals.items() if name != "ours"),
    )


def play(number: int, seed: int, workers: int) -> dict:
    """문제 하나를 풀고 걸린 시간과 검사 결과를 돌려준다."""
    source, limit = PROBLEMS / f"prob{number}.json", LIMITS[number - 1]
    with tempfile.TemporaryDirectory(prefix="benchmark_") as scratch:
        output = Path(scratch) / "answer.json"
        command = [sys.executable, str(PROJECT / "solve.py"), str(source)]
        command += ["--seconds", str(limit), "--seed", str(seed), "--workers", str(workers)]
        started = time.monotonic()
        done = subprocess.run(
            [*command, "--output", str(output)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        wall = time.monotonic() - started
        answer = json.loads(output.read_text()) if done.returncode == 0 else None
    row = dict(problem=number, limit=limit, wall=round(wall, 2), objective=None, searches=[])
    if answer is None:
        return dict(row, error=done.stderr[-600:])
    solution = {int(port): moves for port, moves in answer["solution"].items()}
    with contextlib.redirect_stdout(io.StringIO()):
        verdict = official_checker().check_feasibility(json.loads(source.read_text()), solution)
    if verdict["feasible"] and wall <= limit:
        row["objective"] = verdict["obj"]
    text = json.dumps(answer["solution"], sort_keys=True)
    row["solution_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    row["searches"] = answer["searches"]
    return row


def one_core(teams: dict, rows: list[dict], core: int) -> int:
    """그 코어가 낸 해만 썼을 때의 승점."""
    values = []
    for row in rows:
        found = [item["objective"] for item in row["searches"] if item["core"] == core]
        values.append(min((value for value in found if value is not None), default=None))
    return standing(teams, values)["total"]


def cpu_name() -> str:
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="본선 한 번마다 하나")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("benchmark.json"))
    args = parser.parse_args()

    # 빌드와 첫 실행의 준비 시간이 첫 문제에 섞이지 않게 작은 문제를 한 번 푼다.
    warm = play(9, 0, args.workers)
    if warm["objective"] is None:
        raise SystemExit("준비 실행에서 해를 얻지 못했습니다.\n" + warm.get("error", ""))
    teams = published(PROJECT / "contest" / "scoreboard.md")
    record = dict(cpu=cpu_name(), workers=args.workers, runs={})
    for seed in args.seeds:
        rows = []
        for number in range(1, 11):
            rows.append(play(number, seed, args.workers))
            row = rows[-1]
            shown = " ".join(str(item["objective"]) for item in row["searches"])
            print(
                f"시드 {seed} 문제 {number}: 평가값 {row['objective']}, "
                f"{row['wall']}초/{row['limit']}초, 탐색별 [{shown}]",
                flush=True,
            )
            record["runs"][str(seed)] = dict(problems=rows)
            args.output.write_text(json.dumps(record, ensure_ascii=False, indent=1))
        result = standing(teams, [row["objective"] for row in rows])
        result["one_core_totals"] = [one_core(teams, rows, core) for core in range(args.workers)]
        record["runs"][str(seed)].update(result)
        args.output.write_text(json.dumps(record, ensure_ascii=False, indent=1))
        print(
            f"시드 {seed} 합계 {result['total']}점, {result['rival']} {result['rival_total']}점, "
            f"{result['rank']}위. 문제별 {result['points']}. "
            f"코어 하나씩이면 {result['one_core_totals']}점",
            flush=True,
        )


if __name__ == "__main__":
    main()
