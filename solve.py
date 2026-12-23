"""도면 하나를 빈 배에서부터 풀어 answer.json에 쓴다.

    python solve.py contest/problems/prob9.json --seconds 60

물리 코어마다 프로세스를 하나씩 띄워 같은 도면을 동시에 풀고,
검사를 통과한 해 중 가장 싼 것을 고른다.
프로세스들은 시드와 방법만 다르고 서로 정보를 주고받지 않는다.
하나가 실패하거나 늦어도 나머지에서 고른다.
--seconds는 문제의 제한 시간 전체다. 프로세스를 띄우고, 해를 검사하고, 고르는 시간도 그 안에 든다.

Linux와 g++이 필요하다. 처음 실행할 때 solver/build.py가 탐색기를 빌드한다.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path[:0] = [str(PROJECT / "solver"), str(PROJECT / "solver" / "engines")]

from problem import Problem  # noqa: E402
from validation import validate_solution  # noqa: E402

from build import build  # noqa: E402

METHODS = ("opening", "stays", "global")
# 프로세스 순서대로 맡기는 방법. 프로세스가 더 많으면 처음부터 되풀이한다.
LINEUP = ("opening", "opening", "stays", "global")
# 프로세스를 띄우고 해를 검사하고 고르는 데 남겨 두는 시간(초).
RESERVE = 3
# 프로세스가 자기 마감을 넘겨도 기다려 주는 시간(초).
# 문제의 제한 시간은 프로세스들을 띄운 쪽이 따로 지키므로, 이만큼 늦은 해는 버리지 않고 받는다.
GRACE = 1.5
# 제한 시간이 SHORT_LIMIT초 이하인 문제에서는 코어의 절반이 탐색 시간을
# SHORT_ROUNDS등분해 매번 새 시드로 다시 푼다. 나머지 절반은 끝까지 한 번에 푼다.
# 근거는 EXPERIMENTS.md의 "60초 문제의 시간 배분"에 있다.
SHORT_LIMIT = 60
SHORT_ROUNDS = 3


def physical_cores() -> list[int]:
    """물리 코어마다 논리 CPU 번호 하나. 한 코어의 하이퍼스레드 둘을 나눠 쓰지 않기 위해서다."""
    chosen = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        key = siblings.read_text().strip() if siblings.exists() else str(cpu)
        chosen.setdefault(key, cpu)
    return sorted(chosen.values())


def official_checker():
    """주최 측이 배포한 검사기 contest/util.py를 불러온다."""
    spec = importlib.util.spec_from_file_location("official_util", PROJECT / "contest" / "util.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(raw: dict, solution: dict) -> dict:
    """해를 처음부터 재생해 비용을 구한다.

    주최 측 검사기와 따로 짠 검사기의 결과가 같아야 한다.
    """
    mine = validate_solution(Problem.from_mapping(raw, internal_edges="undirected"), solution)
    routes = {int(port): moves for port, moves in solution.items()}
    with contextlib.redirect_stdout(io.StringIO()):
        official = official_checker().check_feasibility(raw, routes)
    if not official["feasible"] or official["obj"] != mine.objective:
        raise ValueError("두 검사기의 결과가 다르거나 유효하지 않은 해입니다.")
    return dict(cost=mine.total_cost, objective=mine.objective, moves=mine.route_count)


def learned_start_fits(raw: dict) -> bool:
    """학습한 시작 배치를 쓸 선박인지 본다.

    학습에 쓴 선박과 크기가 비슷하고 입구에서 부딪히는 차가 없어야 한다.
    """
    sys.path.append(str(PROJECT / "solver" / "methods" / "shared"))
    from gate_split import alternatives

    return 58 <= raw["N"] <= 116 and 9 <= raw["P"] <= 15 and not alternatives(raw)


def search(source: Path, output: Path, seconds: int, seed: int, method: str) -> None:
    """방법 하나, 시드 하나로 푼다."""
    runtime = build()
    raw = json.loads(source.read_text())
    learned = learned_start_fits(raw)
    # stays와 global의 마무리는 학습한 시작 배치를 쓰는 선박에서만 한다.
    folder = method if learned or method == "opening" else "base"
    threads = dict.fromkeys(("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"), "1")
    core = min(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="run_", dir=runtime.parent) as scratch:
        work = Path(scratch) / "work"
        shutil.copytree(runtime / folder, work, copy_function=os.link)
        shutil.copyfile(source, work / "input.json")
        started = time.monotonic()
        command = ["taskset", "-c", str(core), sys.executable, "entry.py", "input.json"]
        subprocess.run(
            [*command, "answer.json", str(started + seconds), str(seed)],
            cwd=work,
            env=dict(os.environ, LEARNED_START="1" if learned else "0", **threads),
            timeout=seconds + GRACE,
            check=True,
        )
        elapsed = time.monotonic() - started
        solution = json.loads((work / "answer.json").read_text())["solution"]
    answer = dict(check(raw, solution), elapsed=elapsed, method=method, seed=seed)
    output.write_text(json.dumps(dict(answer, solution=solution)))


def solve(source: Path, output: Path, limit: int, seed: int, workers: int) -> None:
    """프로세스 여러 개로 동시에 풀고 가장 싼 해를 고른다.

    k번째 코어의 r번째 탐색은 시드 seed + r * (코어 수) + k를 쓴다.
    """
    started = time.monotonic()
    cores = physical_cores()[:workers]
    if limit <= SHORT_LIMIT:
        rounds = [1 if index < len(cores) // 2 else SHORT_ROUNDS for index in range(len(cores))]
    else:
        rounds = [1] * len(cores)
    last_stop = started + limit - 1.0
    answers, record = [], []

    with tempfile.TemporaryDirectory(prefix="solve_") as scratch:

        def launch(index: int, turn: int) -> dict | None:
            """index번째 코어의 turn번째 탐색을 띄운다. 남은 몫이 1초도 안 되면 띄우지 않는다."""
            slot_end = started + (limit - RESERVE) * (turn + 1) / rounds[index]
            budget = int(slot_end - time.monotonic())
            if budget < 1:
                return None
            job = dict(
                core=index,
                round=turn,
                method=LINEUP[(index + turn) % len(LINEUP)],
                seed=seed + turn * len(cores) + index,
                output=Path(scratch) / f"{index}_{turn}.json",
                log=Path(scratch) / f"{index}_{turn}.log",
            )
            command = ["taskset", "-c", str(cores[index]), sys.executable, str(Path(__file__))]
            command += [str(source), "--output", str(job["output"]), "--seconds", str(budget)]
            command += ["--seed", str(job["seed"]), "--method", job["method"]]
            with open(job["log"], "w") as log:
                job["process"] = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            # 마지막 탐색은 제한 시간 1초 전까지 기다린다.
            # 그 앞의 탐색은 자기 몫이 끝나고 2초 뒤까지 기다린다.
            last = turn == rounds[index] - 1
            job["stop_at"] = last_stop if last else min(last_stop, slot_end + 2.0)
            return job

        def collect(job: dict) -> None:
            """끝났거나 기다려 준 시간이 지난 탐색 하나를 정리해 기록한다."""
            process = job["process"]
            in_time = process.poll() is not None
            if not in_time:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            row = {key: job[key] for key in ("core", "round", "method", "seed")}
            row["finished"] = time.monotonic() - started
            if in_time and process.returncode == 0 and job["output"].is_file():
                answer = json.loads(job["output"].read_text())
                answers.append(answer)
                row.update(objective=answer["objective"], elapsed=answer["elapsed"])
            else:  # 왜 해를 못 냈는지 로그의 끝을 남긴다.
                row.update(objective=None, error=job["log"].read_text(errors="replace")[-600:])
            record.append(row)

        running = [launch(index, 0) for index in range(len(cores))]
        while any(running):
            for index, job in enumerate(running):
                if job is None:
                    continue
                if job["process"].poll() is not None or time.monotonic() >= job["stop_at"]:
                    collect(job)
                    turn = job["round"] + 1
                    running[index] = launch(index, turn) if turn < rounds[index] else None
            time.sleep(0.05)

    if not answers:
        raise SystemExit("모든 프로세스가 해를 내지 못했습니다.\n" + record[-1].get("error", ""))
    best = min(answers, key=lambda answer: answer["cost"])
    record.sort(key=lambda row: (row["core"], row["round"]))
    best.update(limit=limit, elapsed=time.monotonic() - started, searches=record)
    output.write_text(json.dumps(best, ensure_ascii=False))
    shown = ", ".join(f"{row['method']} {row['objective']}" for row in record)
    print(f"평가값 {best['objective']}, {best['elapsed']:.1f}초. 탐색별 값: {shown}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("ship", type=Path, help="대회 형식의 도면 JSON")
    parser.add_argument("--seconds", type=int, required=True, help="문제의 제한 시간(초)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("answer.json"))
    parser.add_argument("--workers", type=int, default=4, help="동시에 푸는 프로세스 수")
    parser.add_argument(
        "--method",
        choices=METHODS,
        help="프로세스 하나로 이 방법만 돌린다. 이때 --seconds는 탐색에 쓰는 시간이다",
    )
    args = parser.parse_args()
    if args.seconds <= 0 or args.workers <= 0:
        parser.error("--seconds와 --workers는 양수여야 합니다.")
    if not args.ship.is_file():
        parser.error("도면 파일을 찾을 수 없습니다.")
    ship, output = args.ship.resolve(), args.output.resolve()
    build()
    if args.method:
        search(ship, output, args.seconds, args.seed, args.method)
    else:
        solve(ship, output, args.seconds, args.seed, args.workers)


if __name__ == "__main__":
    main()
