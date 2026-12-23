"""만선 때 입구에 서야 할 차량으로 이동 횟수의 하한을 구하고, 피할 수 없는 환적을 배치한다."""

import json
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path


def gate_bound(raw):
    """바깥으로 내렸다 다시 실으면 이미 두 동작이다. 선내 이동만 허용한 경우 2까지 증명한다."""
    gates = sum(u == 0 or v == 0 for u, v in raw["E"])
    if gates not in (1, 2):
        return 0, []
    req = [(o, d, q) for (o, d), q in raw["K"]]
    full = []
    for t in range(raw["P"] - 1):
        live = [g for g, (o, d, q) in enumerate(req) if o <= t < d]
        if sum(req[g][2] for g in live) != raw["N"] - 1:
            continue
        incoming = {g for g in live if req[g][0] == t}
        outgoing = {g for g in live if req[g][1] == t + 1}
        states = []
        for s in combinations_with_replacement(live, gates):
            if gates == 2 and s[0] == s[1] and req[s[0]][2] < 2:
                continue
            if incoming and incoming.isdisjoint(s):
                continue
            if outgoing and outgoing.isdisjoint(s):
                continue
            states.append(s)
        full.append((t, states))
    reasons = []
    for t, states in full:
        if not states:
            reasons.append((t, t, 2))
    for i, (a, before) in enumerate(full):
        for b, after in full[i + 1 :]:
            if not before or not after:
                continue
            best = 2
            for left in before:
                for right in after:
                    # 같은 종류끼리는 두 입구 사이 위치도 자유롭게 짝지어 하한을 완화한다.
                    out = list(left)
                    new = list(right)
                    for g in left:
                        if g in new:
                            new.remove(g)
                            out.remove(g)
                    moves = sum(req[g][1] > b for g in out) + sum(req[g][0] <= a for g in new)
                    best = min(best, moves)
                    if not best:
                        break
                if not best:
                    break
            if best:
                reasons.append((a, b, best))
    return max((r[2] for r in reasons), default=0), reasons


def split(raw, g, p):
    req = []
    labels = []
    for i, ((o, d), q) in enumerate(raw["K"]):
        if i != g or q > 1:
            req.append([[o, d], q - (i == g)])
            labels.append(i)
        if i == g:
            req.extend(([[o, p], 1], [[p, d], 1]))
            labels.extend((g, g))
    return dict(raw, K=req), labels


def alternatives(raw):
    bound, conflicts = gate_bound(raw)
    if not bound:
        return []
    ports = sorted({p for a, b, _ in conflicts for p in (a, a + 1, b, b + 1)})
    candidates = []
    for g, ((o, d), q) in enumerate(raw["K"]):
        for p in ports:
            if not o < p < d:
                continue
            proxy, _ = split(raw, g, p)
            if gate_bound(proxy)[0] == 0:
                candidates.append((g, p))
    return candidates


def unpack(raw, labels, answer):
    from official_util import check_feasibility

    solution = {
        int(p): [(road, labels[g]) for road, g in acts] for p, acts in answer["solution"].items()
    }
    checked = check_feasibility(raw, solution)
    assert checked["feasible"] and checked["obj"] + raw["LB"] == answer["cost"]
    return dict(answer, solution=solution)


def quick(raw, g, p, reverse, seed, seconds):
    from deck_select import initial_voyage

    proxy, labels = split(raw, g, p)
    a = initial_voyage(proxy, list(range(raw["N"])), reverse, seed, seconds)
    return unpack(raw, labels, a)


def main():
    import discharge

    src, dst = map(lambda p: Path(p).resolve(), sys.argv[1:3])
    end, seed = float(sys.argv[3]), int(sys.argv[4])
    start = time.monotonic()
    raw = json.loads(src.read_text())
    options = alternatives(raw)
    # 무작위 3초 후보가 고정비를 회수할 가능성을 먼저 본 뒤 한 조건에 시간을 모은다.
    if not options:
        discharge.main()
        return
    import random
    import subprocess

    sys.path.insert(0, str((Path("engines/detour")).resolve()))
    options = list(options)
    random.Random(seed).shuffle(options)
    trials = []
    until = start + 0.25 * (end - start)
    for j, (g, p) in enumerate(options[:8]):
        dt = (until - time.monotonic() - 0.10) / (min(len(options), 8) - j)
        if dt < 0.12:
            break
        a = quick(raw, g, p, bool(j % 2), seed + 911 + j, dt)
        trials.append((a["cost"], g, p, a))
    if not trials:
        discharge.main()
        return
    cost, g, p, best = min(trials, key=lambda row: row[0])
    proxy, labels = split(raw, g, p)
    proxy_path = dst.with_name("split_input.json")
    proxy_path.write_text(json.dumps(proxy))
    child = subprocess.run(
        [sys.executable, "discharge.py", str(proxy_path), str(dst), str(end - 0.24), str(seed)]
    )
    if child.returncode == 0 and dst.is_file():
        candidate = unpack(raw, labels, json.loads(dst.read_text()))
        if candidate["cost"] < cost:
            best = candidate
    best.setdefault("trace", []).append(
        dict(
            stage="gate_split",
            group=g,
            port=p,
            options=options,
            trials=[list(r[:3]) for r in trials],
        )
    )
    Path("choice.txt").write_text("gate-split")
    dst.write_text(json.dumps(best))


if __name__ == "__main__":
    main()
