"""명령행 실행: python -m roro 입력.json --seconds 10 --output 결과.json"""

import argparse
import json
import sys
from pathlib import Path

from .problem import InputError
from .search import STRATEGIES
from .solver import solve
from .validation import SolutionError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path, help="선박 구조와 차량 수요를 담은 JSON 파일")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--seconds", type=float, default=10.0, help="탐색 시간 목표(초), 기본 10초")
    budget.add_argument(
        "--trials", type=int, help="시간 대신 후보 수를 고정하고 예약 초기 배치 생략"
    )
    parser.add_argument("--seed", type=int, default=0, help="탐색 난수 시드, 기본 0")
    parser.add_argument(
        "--output", type=Path, default=Path("result.json"), help="결과 JSON 저장 경로"
    )
    parser.add_argument("--no-reservation-seed", action="store_true", help="예약 초기 배치 생략")
    parser.add_argument(
        "--internal-edges",
        choices=["checker", "undirected"],
        default="checker",
        help="배 안 이동 규칙: 제공 검사기(checker) 또는 양방향(undirected)",
    )
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="heuristic",
        help="휴리스틱·정수 배정·학습 재배치",
    )
    parser.add_argument("--policy", type=Path, help="학습한 재배치 정책 JSON")
    parser.add_argument(
        "--compress-moves", action="store_true", help="완성 계획의 중복 이동 합치기"
    )
    parser.add_argument(
        "--validation-reserve", type=float, help="전체 시간 중 마지막 경로 검증에 남길 시간(초)"
    )
    args = parser.parse_args()
    try:
        raw = json.loads(args.problem.read_text(encoding="utf-8-sig"))
        result = solve(
            raw,
            seconds=None if args.trials is not None else args.seconds,
            max_trials=args.trials if args.trials is not None else 100_000,
            seed=args.seed,
            use_reservation_seed=not args.no_reservation_seed,
            internal_edges=args.internal_edges,
            strategy=args.strategy,
            policy_path=str(args.policy) if args.policy else None,
            validation_reserve=args.validation_reserve,
            compress_moves=args.compress_moves,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    except (
        InputError,
        SolutionError,
        OSError,
        TimeoutError,
        json.JSONDecodeError,
    ) as error:
        print(f"roro: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in {"solution", "history"}}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
