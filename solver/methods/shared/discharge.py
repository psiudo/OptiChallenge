"""입항 배치에서 허용되는 하역 순서를 찾고, 막힌 통로를 다음 항구까지 다시 계산한다."""

import sys
import time

from discharge_engine import replan


def repair(raw, answer, seconds, seed, exchange=True):
    plan = {int(p): moves for p, moves in answer["solution"].items()}
    before = answer["cost"]
    result = replan(
        raw["N"],
        raw["P"],
        raw["F"],
        raw["E"],
        [d for (o, d), _ in raw["K"]],
        [plan[p] for p in range(raw["P"])],
        seed,
        seconds,
        exchange,
    )
    moves = result.pop("moves")
    if result["cost"] < before:
        from official_util import check_feasibility

        candidate = dict(enumerate(moves))
        checked = check_feasibility(raw, candidate)
        assert checked["feasible"] and checked["obj"] + raw["LB"] == result["cost"]
        answer.update(cost=result["cost"], solution=candidate)
    result.update(stage="discharge", initial=before)
    answer["trace"].append(result)
    return answer


def main():
    import bidirectional
    from chain_select import improve as existing

    budget = float(sys.argv[3]) - time.monotonic()

    def finish(raw, answer, deadline, seed):
        reserve = min(3.0, budget * 0.022)
        answer = existing(raw, answer, deadline - reserve, seed)
        left = deadline - time.monotonic() - 0.72
        if left > 0.08:
            return repair(raw, answer, left, seed)
        return answer

    bidirectional.improve = finish
    bidirectional.main()


if __name__ == "__main__":
    main()
