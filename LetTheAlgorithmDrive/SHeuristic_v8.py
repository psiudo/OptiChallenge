`"""
============================================================
 OptiChallenge 코드
------------------------------------------------------------
• 최종 작성자: User
• 통합 전략:
    1. 미래의 수요까지 보는 스냅샷.
============================================================
"""
import time
import json
import sys
import numpy as np
import networkx as nx
from collections import deque
from collections import Counter
import util  # 대회측 제공한 util.py


################################################################################
# 🌐 전역 설정 / 환경 변수
################################################################################
GATE_NODE = 0
DEBUG_MODE = True

def dbg(msg: str):
    if DEBUG_MODE: print(msg)


    
################################################################################
# 📦 SlotGraph 클래스 - 슬롯 그래프 구조 및 경로 탐색
################################################################################

class SlotGraph:
    def __init__(self, node_count: int, edge_list: list):
        
        # p_data의 N값
        self.node_count = node_count
        
        # 인접 리스트 생성
        self.adj = {i: [] for i in range(node_count)}
        for u, v in edge_list:
            self.adj[u].append(v)
            self.adj[v].append(u)
        
        # GATE_NODE에서 각 슬롯까지 거리(깊이) 계산 
        self.global_depth = self._calculate_global_depths()
        
        # GATE_NODE 제외한 슬롯을 얕은 것부터 깊은 것까지 정렬
        self.order_O = [s for s in range(self.node_count) if s != GATE_NODE]
        self.order_O.sort(key=lambda s: (self.global_depth[s], s))
        self.idx_of = {s: i for i, s in enumerate(self.order_O)}

        dbg("[STRATEGY] Slot serialization complete.")
        dbg(f"  - Shallowest slots (idx 0~5): {[self.order_O[i] for i in range(min(6, len(self.order_O)))]}")
        dbg(f"  - Deepest slots (last 6): {[self.order_O[i] for i in range(len(self.order_O)-1, len(self.order_O)-7, -1)]}")


    def _calculate_global_depths(self):
        depth = [-1] * self.node_count
        depth[GATE_NODE] = 0
        q = deque([GATE_NODE])
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if depth[v] == -1:
                    depth[v] = depth[u] + 1
                    q.append(v)
        return depth

    
    ############################################################################
    # 🔍 get_shortest_path: GATE_NODE → 특정 슬롯까지 경로 탐색
    ############################################################################
    def get_shortest_path(self, start: int, target: int, occupied: set[int]):
        q = deque([start])
        
        # prev: 각 노드에 도달한 직전 노드를 기록 (경로 복원용)
        # 동시에 방문 여부 체크용으로도 활용됨
        prev = {start: None}
        
        # 시작점과 도착점이 동일한 경우 바로 경로 반환
        if start == target:
            return [start]
        
        # BFS 탐색 시작
        while q:
            u = q.popleft()  # 현재 탐색할 노드 u
            for v in self.adj[u]:  # u와 인접한 노드들 순회
                # v는 방문하지 않은 노드여야 하며,
                # 다른 차량이 점유 중인 슬롯(occupied)일 경우 통과 불가
                # 단, start나 target 노드는 예외로 허용
                if v not in prev and v not in (occupied - {start, target}):
                    # 처음 방문하는 노드 v → u를 통해 도달함을 기록
                    prev[v] = u
                    q.append(v)

                    # 도착점에 도달한 경우 경로를 역추적하여 반환
                    if v == target:
                        path = []
                        curr = target
                        # prev를 따라 start까지 거꾸로 추적
                        while curr is not None:
                            path.append(curr)
                            curr = prev[curr]
                        return path[::-1]  # 역순으로 기록됐으므로 뒤집어서 반환

        # 도달 실패 시 None 반환 (경로 없음)
        return None
    
####################################################################################



########################################################################################
#                             🚢 PortState 클래스 정의                          #
# ------------------------------------------------------------------------------ 
# • 목적: 선박의 각 슬롯에 어떤 차량이 있는지 상태를 관리
# • 구성:
#   - self.assign: 슬롯별로 어떤 차량이 탑재되어 있는지 저장 (-1이면 비어있음)
#   - self.dests : 차량 ID → 도착 항구 번호 (하역 판단에 사용)
# • 메소드:
#   - get_occupied(): 현재 점유된 슬롯들의 (번호)인덱스를 set으로 반환
########################################################################################

class PortState:
    def __init__(self, node_count: int, all_dests: list):
        self.assign = np.full(node_count, -1, dtype=int)  # 슬롯 s에 어떤 차량이 할당되었는지
        self.dests = all_dests  # 차량 vid의 도착지 d

    def get_occupied(self) -> set:
        return set(np.where(self.assign != -1)[0])

################################################################################



################################################################################
# 🔗 Union-Find 클래스 (Disjoint Set 자료구조)
################################################################################
class UnionFind:
    """Optimized Union-Find (Disjoint Set) 자료구조.
    - 여러 개의 원소가 어떤 '집합(component)'에 속하는지 관리
    - find(): 원소가 속한 집합의 루트 노드를 찾는다 (경로 압축)
    - union(): 두 집합을 합친다 (크기 기준 병합)
    """

    def __init__(self, n: int):
        # 각 노드를 자기 자신을 부모로 초기화 (초기에는 모두 독립된 집합)
        self.parent = list(range(n))
        
        # 각 루트 노드가 대표하는 집합의 크기
        self.size = [1] * n
        
        # 전체 집합의 개수 (초기에는 n개)
        self.num_components = n

    def find(self, i: int) -> int:
        # i가 루트면 그대로 반환
        if self.parent[i] == i:
            return i
        
        # 경로 압축: 재귀적으로 루트를 찾고, 경로상의 모든 노드의 부모를 루트로 설정
        # → 트리 높이를 줄여서 이후 연산을 빠르게 함
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: int, j: int) -> bool:
        # 각 원소의 루트 노드를 찾음
        root_i = self.find(i)
        root_j = self.find(j)

        # 이미 같은 집합이면 병합 불필요 → False 반환
        if root_i == root_j:
            return False

        # 크기(size)가 더 큰 집합 쪽으로 병합 (Union by Size)
        # → 작은 쪽을 큰 쪽 아래에 붙이면 트리 깊이 증가를 억제함
        if self.size[root_i] < self.size[root_j]:
            root_i, root_j = root_j, root_i  # swap

        # 병합: 작은 집합의 루트를 큰 집합 루트에 연결
        self.parent[root_j] = root_i
        self.size[root_i] += self.size[root_j]

        # 전체 집합 개수 감소
        self.num_components -= 1

        return True
    
    
################################################################################
# 🕳️ check_articulation: 병목 여부 검사 (Union-Find 활용)
################################################################################
def check_articulation(graph: SlotGraph, occupied: set[int], candidate_slot: int) -> bool:
    """
    Union-Find로 후보 슬롯(candidate_slot)이 '치명적인 병목 슬롯'인지 빠르게 판단.
    
    즉, 해당 슬롯을 막으면 GATE_NODE에서 도달 가능한 빈 슬롯 수가 급격히 줄어드는지를 비교한다.
    - BEFORE: candidate_slot이 비어 있다고 가정한 상태에서의 연결성 크기
    - AFTER : candidate_slot이 막혔다고 가정한 상태에서의 연결성 크기
    - 연결 크기 감소폭이 ≥ 2 이면 병목으로 간주
    
    반환값:
        - True  : 이 슬롯은 병목이다 → 사용 금지
        - False : 병목 아님 → 사용 가능
    """

    # 1. 현재 점유되지 않은 모든 슬롯들 집합
    empty_before = {n for n in range(graph.node_count) if n not in occupied}
    if not empty_before: 
        return False  # 모든 슬롯이 점유 중이면 병목 여부 무의미

    # 2. 현재 상태(empty_before)에서 GATE_NODE와 연결된 구성요소 크기 측정
    uf_before = UnionFind(graph.node_count)
    for u in empty_before:
        for v in graph.adj[u]:
            if v in empty_before:
                uf_before.union(u, v)

    # 게이트가 비어 있으면 그쪽은 의미 없음 → size=0
    size_before = (
        uf_before.size[uf_before.find(GATE_NODE)] 
        if GATE_NODE in empty_before else 0
    )

    # 3. candidate_slot을 제거한 상태에서 다시 연결성 평가
    empty_after = empty_before - {candidate_slot}
    if not empty_after:
        return False  # 제거하고 나면 비어있는 슬롯이 없음

    uf_after = UnionFind(graph.node_count)
    for u in empty_after:
        for v in graph.adj[u]:
            if v in empty_after:
                uf_after.union(u, v)

    size_after = (
        uf_after.size[uf_after.find(GATE_NODE)] 
        if GATE_NODE in empty_after else 0
    )

    # 4. 제거 전후 게이트 연결 슬롯 수 차이가 크면 병목으로 간주
    # → 단순히 감소 여부가 아니라 2 이상 차이나야 '치명적'으로 판단 후 True 반환
    return size_after < size_before - 1



################################################################################
# 🧮 build_snapshot_L: 스냅샷 제약 Lp 생성
################################################################################
def build_snapshot_L(p_data: dict, graph: SlotGraph, current_port_idx: int, state: PortState) -> dict:
    origins, destinations, quantities = p_data['origins'], p_data['destinations'], p_data['quantities']
    if not destinations: return {}
    max_destination = max(destinations)

    # 1. alive: 이번 항구 이후 배에 있어야 할 총량
    alive_counts = Counter()
    for o, d, q in zip(origins, destinations, quantities):
        if o <= current_port_idx < d:
            alive_counts[d] += q

    # 2. onboard: 현재 배에 이미 실려있는 차량
    onboard_counts = Counter()
    for vehicle_id in state.assign:
        if vehicle_id != -1:
            destination = state.dests[vehicle_id]
            if current_port_idx < destination:
                onboard_counts[destination] += 1

    # 3. need: '추가로' 실어야 하는 차량
    needed_counts = {dest: max(0, alive_counts[dest] - onboard_counts.get(dest, 0)) for dest in alive_counts}

    # 4. '실제로 도달 가능한 빈 슬롯'에 대해서만 라벨링
    reachable_empty_slots = [s for s in graph.order_O if state.assign[s] == -1 
                             and graph.get_shortest_path(GATE_NODE, s, state.get_occupied())]
    
    labels = []
    if (current_port_idx + 1) in needed_counts:
        labels.extend([current_port_idx + 1] * needed_counts[current_port_idx + 1])
    for dest in range(current_port_idx + 2, max_destination + 1):
        if needed_counts.get(dest, 0) > 0:
            labels.extend([dest] * needed_counts[dest])
    
    if len(labels) < len(reachable_empty_slots):
        labels.extend([max_destination] * (len(reachable_empty_slots) - len(labels)))
    else:
        labels = labels[:len(reachable_empty_slots)]

    return {slot_id: label for slot_id, label in zip(reachable_empty_slots, labels)}




################################################################################
# 🎯 choose_slot: 차량 선적 슬롯 선택 (NEAR vs FAR)
################################################################################
def choose_slot(candidates: list, dest: int, p: int, graph: SlotGraph, occ: set):
    # NEAR 차량: 후보 중 가장 얕은 곳 선택
    if dest == p + 1:
        candidates.sort(key=lambda tpl: tpl[0]) # 얕은 순 정렬
        for shallow_rank_idx, slot_id in candidates:
             path = graph.get_shortest_path(GATE_NODE, slot_id, occ)
             if path:
                 return (shallow_rank_idx, slot_id, path)
        return None

    # MID/FAR 차량: 점수 기반 최적 슬롯 선택
    best_choice = None
    best_score = -float('inf')
    for shallow_rank_idx, slot_id in candidates:
        path = graph.get_shortest_path(GATE_NODE, slot_id, occ)
        if not path: continue
        
        score = graph.global_depth[slot_id] * 10 - (len(path) - 1) * 5
        if score > best_score:
            best_score = score
            best_choice = (shallow_rank_idx, slot_id, path)
    
    return best_choice


################################################################################
# 🚧 execute_port_operations: 항구별 하역·선적 작업 수행
################################################################################
def execute_port_operations(port: int, graph: SlotGraph, state: PortState, p_data: dict, loaded_counts: list):
    moves = []
    p_count, origins, destinations, quantities = p_data['P'], p_data['origins'], p_data['destinations'], p_data['quantities']
    
    # --- [수정] 누락된 하역 작전 복원 ---
    unload_targets = sorted(
        [(i, v) for i, v in enumerate(state.assign) if v != -1 and state.dests[v] == port],
        key=lambda x: graph.global_depth[x[0]]
    )
    if unload_targets:
        dbg(f"[P{port} UNLOAD] Targets: {unload_targets}")
    for slot, vid in unload_targets:
        path = graph.get_shortest_path(slot, GATE_NODE, state.get_occupied())
        if not path:
            raise RuntimeError(f"Unload path error: veh={vid} at slot={slot}")
        moves.append([path, vid])
        state.assign[slot] = -1

    if port >= p_count - 1:
        return moves

    # --- 선적 작전 (기존 교리 유지) ---
    vehicles_to_load = [vid for vid, (o, q) in enumerate(zip(origins, quantities)) if o == port for _ in range(q - loaded_counts[vid])]
    vehicles_to_load.sort(key=lambda v: -destinations[v])
    
    if not vehicles_to_load:
        return moves
    dbg(f"[P{port} LOAD] Targets (FAR->NEAR): {[ (vid, f'dest={destinations[vid]}') for vid in vehicles_to_load]}")

    for vid in vehicles_to_load:
        dest = destinations[vid]
        lifo_map = build_snapshot_L(p_data, graph, port, state)
        current_occupied = state.get_occupied()
        best_choice = None

        relaxation_level = dest
        while relaxation_level >= port + 1:
            label_candidates = [(graph.idx_of.get(s, -1), s) for s, lbl in lifo_map.items() if lbl >= relaxation_level]
            
            final_candidates = []
            if dest == port + 1:
                final_candidates = label_candidates
            else:
                for rank_idx, slot_id in label_candidates:
                    if not check_articulation(graph, current_occupied, slot_id):
                        final_candidates.append((rank_idx, slot_id))

            if final_candidates:
                best_choice = choose_slot(final_candidates, dest, port, graph, current_occupied)
                if best_choice:
                    dbg(f"  - SUCCESS (dest={dest}): Found slot with relaxation_level={relaxation_level}")
                    break
            
            dbg(f"  - INFO (dest={dest}): No slot at relaxation_level={relaxation_level}. Relaxing.")
            relaxation_level -= 1
        
        if not best_choice:
            raise RuntimeError(f"No placeable slot even after relaxation for veh={vid} dest={dest}")

        _, slot, path = best_choice
        moves.append([path, vid])
        state.assign[slot] = vid
        loaded_counts[vid] += 1
            
    return moves




################################################################################
# 🧭 dbg_slots: 현재 슬롯 상태 디버그용 출력
################################################################################
def dbg_slots(port: int, state: PortState):
    if not DEBUG_MODE:
        return
    used = []
    for i, vid in enumerate(state.assign):
        if vid != -1:
            used.append((i, state.dests[vid]))  # 두 번째를 dest로!
    used.sort(key=lambda x: x[0])
    dbg(f"[P{port} STATE] Used Slots ({len(used)}): {used}")




################################################################################
# 🧠 algorithm(): 전체 알고리즘 흐름
################################################################################

def algorithm(problem: dict, time_limit: int):
    p_data = {
        'N': problem['N'], 'E': problem['E'], 'P': problem['P'],
        'origins': [v[0][0] for v in problem['K']],
        'destinations': [v[0][1] for v in problem['K']],
        'quantities': [v[1] for v in problem['K']]
    }
    graph = SlotGraph(p_data['N'], p_data['E'])
    state = PortState(p_data['N'], p_data['destinations'])
    loaded_counts = [0] * len(p_data['quantities'])

    solution = {}
    for p in range(p_data['P']):
        dbg(f"\n======== PORT {p} OPERATION START ========")
        solution[p] = execute_port_operations(
            p, graph, state, p_data, loaded_counts
        )
        dbg_slots(p, state)
        
    return solution



################################################################################
# 🖥️ CLI 진입점 (__main__)
################################################################################
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python myalgorithm.py <name> <problem.json> <timelimit>")
        sys.exit(2)

    _, _, file_path, tl = sys.argv
    with open(file_path) as f:
        prob = json.load(f)

    start = time.time()
    sol = algorithm(prob, int(tl))
    elapsed = time.time() - start

    chk = util.check_feasibility(prob, sol)
    chk["time"] = elapsed
    print(f"\nfeasible={chk['feasible']} obj={chk.get('obj')} time={elapsed:.2f}s")

    import numbers, json, jsbeautifier
    def np2py(x):
        if isinstance(x, numbers.Integral): return int(x)
        if isinstance(x, numbers.Real): return float(x)
        return x

    with open("results.json", "w") as f:
        opts = jsbeautifier.default_options()
        opts.indent_size = 2
        f.write(jsbeautifier.beautify(json.dumps(chk, default=np2py), opts))
    print("results.json 저장 완료")

