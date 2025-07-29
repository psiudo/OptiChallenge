"""
============================================================
 OptiChallenge 제출‑양식
------------------------------------------------------------
• 반환: dict[int port] -> list[moves]
• move : [path_list, k]
         - path_list : [0, …, slot]  (게이트 0 포함 단순 경로)
         - k         : 문제 json 의 차량 인덱스
============================================================
"""

import time
import json
import sys
import util
from collections import deque
import numpy as np
from pprint import pprint


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
GATE_NODE = 0          # 게이트 노드 인덱스
GATE_SAFE_BUFFER = 1   # 게이트 자신만 항상 비워 둔다
DEBUG_MODE = True      # False 로 두면 dbg() 출력 OFF

def dbg(msg: str) -> None:
    if DEBUG_MODE:
        print(msg)

# ------------------------------------------------------------
# GRAPH HELPER
# ------------------------------------------------------------
class SlotGraph:
    """슬롯 그래프와 BFS 기반 유틸리티"""

    def __init__(self, node_count: int, edge_list: list[tuple[int, int]]):
        self.adj: dict[int, list[int]] = {i: [] for i in range(node_count)}
        for u, v in edge_list:
            self.adj[u].append(v)
            self.adj[v].append(u)

        self.depth: list[int] = self._bfs_depths()

    # ---------- 내부 계산 ----------
    def _bfs_depths(self) -> list[int]:
        depth = [None] * len(self.adj)
        depth[GATE_NODE] = 0
        q = deque([GATE_NODE])
        while q:
            cur = q.popleft()
            for nxt in self.adj[cur]:
                if depth[nxt] is None:
                    depth[nxt] = depth[cur] + 1
                    q.append(nxt)
        return depth

    # ---------- 외부 API ----------
    def shortest_clear_path(self, start: int, target: int, occupied: set[int]):
        """occupied 를 피해 start→target 최단 경로. 없으면 None"""
        blocked = occupied - {start}
        prev = {start: None}
        q = deque([start])
        while q:
            cur = q.popleft()
            if cur == target:
                break
            for nxt in self.adj[cur]:
                if nxt not in prev and nxt not in blocked:
                    prev[nxt] = cur
                    q.append(nxt)
        if target not in prev:
            return None
        path, node = [], target
        while node is not None:
            path.append(node)
            node = prev[node]
        return path[::-1]

# ------------------------------------------------------------
# PORT STATE
# ------------------------------------------------------------
class PortState:
    """슬롯 점유 상태 관리"""

    def __init__(self, slot_count: int, destination_list: list[int], depths: list[int]):
        self.assign = np.full(slot_count, -1, dtype=int)  # 슬롯→차량 id, 빈칸 -1
        self.dest = destination_list
        self.depth = depths
        self.current_vehicle: int | None = None

    def move_vehicle(self, src: int | None, tgt: int | None):
        """current_vehicle 를 src→tgt 로 옮기고 상태 반영"""
        if src is not None and self.assign[src] != -1:
            self.assign[src] = -1
        if tgt is not None:
            self.assign[tgt] = self.current_vehicle
        # 게이트는 항상 비어 있어야 한다
        assert self.assign[GATE_NODE] == -1, "게이트가 막혔다"

# ------------------------------------------------------------
# UTILITY
# ------------------------------------------------------------
def gate_reachable_blanks(graph: SlotGraph, assign: np.ndarray) -> set[int]:
    """게이트에서 도달 가능한 빈 슬롯 집합 반환"""
    reach = {GATE_NODE}
    q = deque([GATE_NODE])
    while q:
        cur = q.popleft()
        for nxt in graph.adj[cur]:
            if nxt not in reach and assign[nxt] == -1:
                reach.add(nxt)
                q.append(nxt)
    reach.discard(GATE_NODE)
    return reach

# ------------------------------------------------------------
# UNLOAD
# ------------------------------------------------------------
def unload_current_port(port: int, graph: SlotGraph, state: PortState, moves: list):
    """현재 포트 차량 하역"""
    targets = [(slot, state.assign[slot]) for slot in range(len(state.assign))
               if state.assign[slot] != -1 and state.dest[state.assign[slot]] == port]
    targets.sort(key=lambda x: graph.depth[x[0]])  # 게이트 가까운 순

    for slot, veh in targets:
        occ = set(np.where(state.assign != -1)[0])
        path = graph.shortest_clear_path(slot, GATE_NODE, occ - {slot})
        if path is None:
            dbg(f"[UNLOAD_FAIL] slot={slot} veh={veh} occ={sorted(occ)}")
            raise RuntimeError("하역 경로 없음")
        state.current_vehicle = veh
        state.move_vehicle(slot, None)
        moves.append([path, veh])
        dbg(f"[UNLOAD] veh={veh} path={path}")

# ------------------------------------------------------------
# LOAD
# ------------------------------------------------------------
def load_current_port(port: int, graph: SlotGraph, state: PortState,
                      origins, destinations, quantities, loaded, moves: list):

    next_port = port + 1
    near, far = [], []

    # 1) 출발지가 지금 포트인 차량 분류
    for vid in range(len(origins)):
        if origins[vid] != port:
            continue
        remain = quantities[vid] - loaded[vid]
        if remain <= 0:
            continue
        (near if destinations[vid] == next_port else far).extend([vid] * remain)
        loaded[vid] += remain

    dbg(f"[LOAD] near={near} far={far}")
    depth = graph.depth

    # ---------- 2) far 먼저, 깊은 슬롯 ----------
    far.sort(key=lambda vid: destinations[vid], reverse=True)

    for vid in far:
        tgt = choose_slot(graph, state, vid, destinations, depth)
        if tgt is None:
            raise RuntimeError("far 적재 실패: 빈 슬롯 없음")


        occ = set(np.where(state.assign != -1)[0])
        path = graph.shortest_clear_path(GATE_NODE, tgt, occ)
        if path is None:
            dbg(f"[FAR_FAIL] vid={vid} tgt={tgt} occ={sorted(occ)}")
            raise RuntimeError("far 적재 경로 없음")

        state.current_vehicle = vid
        state.move_vehicle(None, tgt)
        moves.append([path, vid])
        dbg(f"[FAR] veh={vid} path={path}")

    # ---------- 3) near 나중, 얕은 슬롯 ----------
    # 3‑1. 얕은 칸 예약
    reach = gate_reachable_blanks(graph, state.assign)
    pool  = sorted(reach, key=lambda s: depth[s])[:len(near)]   # 얕은 쪽에서 필요한 개수 확보
    if len(pool) < len(near):
        raise RuntimeError("near 적재 실패: 얕은 슬롯 부족")

    # 3‑2. 깊은→얕은 순으로 배치
    pool.sort(key=lambda s: depth[s], reverse=True)             # 깊은 칸부터
    near.sort(key=lambda vid: -destinations[vid])               # 도착지 큰 애부터

    for vid, tgt in zip(near, pool):
        occ  = set(np.where(state.assign != -1)[0])
        path = graph.shortest_clear_path(GATE_NODE, tgt, occ)
        if path is None:
            dbg(f"[NEAR_FAIL] vid={vid} tgt={tgt} occ={sorted(occ)}")
            raise RuntimeError("near 적재 경로 없음")

        state.current_vehicle = vid
        state.move_vehicle(None, tgt)
        moves.append([path, vid])
        dbg(f"[NEAR] veh={vid} path={path}")


# choose_slot 골격 ---------------------------
def choose_slot(graph, state, vid, destinations, depth):
    """
    ▶ 깊이‑불변식 + 경로보호 + 위반비용 적용하여 슬롯 하나 고른다
    반환: tgt_slot
    """
    reach = gate_reachable_blanks(graph, state.assign)
    if not reach:
        return None          # 차후 오류 처리용

    occ = set(np.where(state.assign != -1)[0])

    # 1) 깊이‑불변 경계 (far 기준: 더 얕은 곳 금지)
    depth_min = max(
        (depth[s] for s, v in enumerate(state.assign)
         if v != -1 and destinations[v] <= destinations[vid]),
        default=-1
    )

    # 2) 동적 경로 보호 집합
    protect = set()
    for s, v in enumerate(state.assign):
        if v == -1:
            continue
        path = graph.shortest_clear_path(s, GATE_NODE, occ - {s})
        if path:
            protect.update(path[1:])    # 게이트 제외

    # 3) 후보 분리
    cand_ok = [s for s in reach if s not in protect and depth[s] > depth_min]
    if cand_ok:
        return max(cand_ok, key=lambda s: depth[s])   # 이상적 슬롯 존재

    # 4) 비용 휴리스틱 – 경로 위반은 큰 패널티
    β = len(state.assign) + 1
    def cost(s):
        viol_d = sum(
            1 for t, v in enumerate(state.assign)
            if v != -1 and destinations[v] <= destinations[vid] and depth[s] <= depth[t]
        )
        viol_p = β if s in protect else 0
        return viol_d + viol_p

    return min(reach, key=cost)

# ---------------------------------------------

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def algorithm(problem, time_limit):
    node_count = problem['N']
    edges = problem['E']
    vehicles = problem['K']
    port_count = problem['P']

    graph = SlotGraph(node_count, edges)

    origins, destinations, quantities = zip(*[(od[0], od[1], q) for od, q in vehicles])
    loaded_count = [0] * len(origins)
    state = PortState(node_count, destinations, graph.depth)
    solution = {p: [] for p in range(port_count)}

    for p in range(port_count):
        dbg(f"[PORT] {p} gate_empty={state.assign[GATE_NODE] == -1}")
        if p > 0:
            unload_current_port(p, graph, state, solution[p])
        if p < port_count - 1:
            load_current_port(p, graph, state,
                              origins, destinations, quantities,
                              loaded_count, solution[p])
    return solution


# ------------------------------------------------------------
# CLI ENTRY
# ------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python SHeuristic.py <name> <problem.json> <timelimit>")
        sys.exit(2)

    _, _, file_path, tl = sys.argv
    with open(file_path) as f:
        prob = json.load(f)

    start = time.time()
    sol = algorithm(prob, int(tl))
    elapsed = time.time() - start

    chk = util.check_feasibility(prob, sol)
    chk["time"] = elapsed                      # 원하면 시간도 기록
    print(f"\nfeasible={chk['feasible']} obj={chk.get('obj')} time={elapsed:.2f}s")

    # ----------- results.json 저장(중복 금지) -----------------
    import numbers, json, jsbeautifier

    def np2py(x):
        if isinstance(x, numbers.Integral):
            return int(x)
        if isinstance(x, numbers.Real):
            return float(x)
        return x                                # list / dict 는 재귀

    with open("results.json", "w") as f:
        opts = jsbeautifier.default_options()
        opts.indent_size = 2
        f.write(
            jsbeautifier.beautify(
                json.dumps(chk, default=np2py), opts
            )
        )
    print("results.json 저장 완료")
    # ---------------------------------------------------------
