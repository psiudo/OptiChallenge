"""같은 차량 탐색기를 짧게 돌린 뒤, 어느 초기 배치에서 탐색을 계속할지 고른다."""

import json
import time
from pathlib import Path

from initial_calendar import CalendarBuilder

PROBE = 18_000
ACTIONS = ("original", "depth", "passage")


def advance(ship, raw, slots, seed, iterations, seconds=0.0):
    n = raw["N"]
    return ship.solve(
        max(0.001, seconds),
        seed,
        len(raw["K"]),
        True,
        slots or [],
        [-2] * n if slots else [],
        [-1] * n if slots else [],
        -1,
        iterations,
        False,
    )


def observations(raw, ship, seed):
    builder = CalendarBuilder(raw, seed)
    visits = 2 * sum(q for _, q in raw["K"])
    actions = []
    for name, weight in zip(ACTIONS, (None, 0.0, 1.0)):
        slots = builder.make(weight) if weight is not None else []
        if slots is None:
            continue
        first = advance(ship, raw, slots, seed, 0)
        probe = advance(ship, raw, first["slots"], seed, PROBE)
        moves = sum(map(len, probe["solution"].values()))
        geometry = 2 * sum(
            builder.depth[v] * len(calendar) for v, calendar in enumerate(probe["slots"])
        )
        scale = max(1, visits)
        data = [int(name == a) for a in ACTIONS]
        data.extend(
            (
                geometry / scale,
                (probe["total_cost"] - visits * raw["F"]) / scale,
                (first["total_cost"] - probe["total_cost"]) / scale,
                (moves - visits) / scale,
                raw["N"] / 100.0,
                len(raw["E"]) / raw["N"],
            )
        )
        actions.append((name, data, probe))
    return actions


def choose(candidates, model):
    """끝까지 탐색했을 때의 비용이 가장 낮을 것으로 모형이 예측한 배치를 고른다."""

    def prediction(row):
        return sum(
            w * (x - m) / s for w, x, m, s in zip(model["w"], row[1], model["mean"], model["scale"])
        )

    return min(candidates, key=prediction)


def initialize(raw, ship, seed, seconds):
    started = time.monotonic()
    model = json.loads(Path("initial_weights.json").read_text())
    _, _, selected = choose(observations(raw, ship, seed), model)
    result = advance(
        ship, raw, selected["slots"], seed, -1, max(0.001, seconds - (time.monotonic() - started))
    )
    if selected["total_cost"] < result["total_cost"]:
        result = selected
    return result
