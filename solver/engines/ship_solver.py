"""엔진 하나를 실행한다. 엔진 이름은 이 파일이 놓인 실행 폴더의 이름이다.

어느 엔진을 쓸지는 methods/shared/pick_engine.py가 선박을 보고 고른다.
엔진마다 port_engine의 C++ 소스도 다르다. 그 짝은 solver/build.py에 있다.
"""

from pathlib import Path

import voyage


def main():
    engine = Path(__file__).resolve().parent.name
    if engine in ("reference", "detour", "pricing", "replay", "segments"):
        voyage.run(
            voyage.solve,
            learned=voyage.learned_start(),
            shore=engine == "detour",
            finish=engine if engine in ("pricing", "replay", "segments") else None,
        )
    elif engine in ("matching", "allocation", "transfer"):
        import passage_solver

        passage_solver.USE_ALLOCATION = engine != "matching"
        passage_solver.ALLOW_SPLIT = engine == "transfer"
        voyage.run(passage_solver.solve)
    elif engine in ("peak", "wave", "fleet"):
        module = __import__(f"{engine}_phase")
        voyage.run(module.solve)
    else:
        raise SystemExit(f"모르는 엔진입니다: {engine}")


if __name__ == "__main__":
    main()
