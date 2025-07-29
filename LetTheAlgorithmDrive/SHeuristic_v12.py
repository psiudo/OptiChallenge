"""
============================================================
 OptiChallenge 코드 (리팩토링 버전, 버그 수정)
------------------------------------------------------------
• 최종 작성자: SHeuristic
• 통합 전략:
    1. 미래의 수요까지 보는 스냅샷.
• 리팩토링 포인트:
    - 중복 코드 제거 (e.g., precompute_future_snapshots 중복).
    - Dead code 제거 (e.g., UFActive, corridor_ok, find_best_slot_for_reservation_v2).
    - 변수명 강화 (e.g., p_data → problem_data, L_future → future_labels).
    - 함수 분할 (execute_port_operations → unload_vehicles, plan_reservations, execute_loadings).
    - 가독성 강화: 타입 힌트 추가, 주석 정리, 구조화.
    - 알고리즘 로직 유지: 검사 규칙, 예약/실행 순서 등 변경 없음.
• 수정 포인트:
    - execute_port_operations에서 current_labels 생성을 unload_vehicles 이후로 이동.
      (unload 후 빈 슬롯 포함되도록 함)
============================================================
"""
import time
import json
import sys
import numpy as np
from collections import deque, defaultdict
import util  # 대회측 제공한 util.py
import heapq

################################################################################
# 🌐 전역 설정 / 환경 변수
################################################################################
GATE_NODE: int = 0
DEBUG_MODE: bool = True
FUTURE_CHECK_WINDOW: int = 3


def dbg(msg: str) -> None:
    """디버그 메시지 출력 (DEBUG_MODE=True 시)."""
    if DEBUG_MODE:
        print(msg)

################################################################################
# 📦 SlotGraph 클래스 - 슬롯 그래프 구조 및 경로 탐색
################################################################################

class SlotGraph:
    def __init__(self, node_count: int, edge_list: list[tuple[int, int]], problem_data: dict):
        self.node_count: int = node_count
        self.adj: dict[int, list[int]] = {i: [] for i in range(node_count)}
        for u, v in edge_list:
            self.adj[u].append(v)
            self.adj[v].append(u)
        
        self.global_depth: list[int] = self._calculate_global_depths()
        
        self.sorted_slots: list[int] = [s for s in range(self.node_count) if s != GATE_NODE]
        self.sorted_slots.sort(key=lambda s: (self.global_depth[s], s))
        self.slot_index_map: dict[int, int] = {s: i for i, s in enumerate(self.sorted_slots)}

        # 램프 슬롯 및 인접 램프 개수 정보 계산
        self.ramp_nodes: set[int] = {
            node_data['id'] for _, node_data in problem_data['grid_graph']['nodes']
            if node_data.get('type') == 'ramp'
        }
        self.adjacent_ramp_count: list[int] = [0] * node_count
        for i in range(node_count):
            count = sum(1 for neighbor in self.adj[i] if neighbor in self.ramp_nodes)
            self.adjacent_ramp_count[i] = count

        dbg("[STRATEGY] Slot serialization complete.")

    def _calculate_global_depths(self) -> list[int]:
        """GATE_NODE부터 BFS로 각 슬롯의 깊이 계산."""
        depth: list[int] = [-1] * self.node_count
        depth[GATE_NODE] = 0
        q: deque[int] = deque([GATE_NODE])
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if depth[v] == -1:
                    depth[v] = depth[u] + 1
                    q.append(v)
        return depth

    def get_shortest_path(self, start: int, target: int, occupied: set[int]) -> list[int] | None:
        """BFS로 GATE_NODE → target 최단 경로 탐색 (점유 슬롯 피함)."""
        if start == target:
            return [start]
        
        q: deque[int] = deque([start])
        prev: dict[int, int | None] = {start: None}
        
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if v not in prev and v not in (occupied - {start, target}):
                    prev[v] = u
                    q.append(v)
                    if v == target:
                        path: list[int] = []
                        curr = target
                        while curr is not None:
                            path.append(curr)
                            curr = prev[curr]
                        return path[::-1]
        return None

################################################################################
# 🚢 PortState 클래스 - 슬롯 상태 관리
################################################################################

class PortState:
    def __init__(self, node_count: int, destinations: list[int]):
        self.assign: np.ndarray = np.full(node_count, -1, dtype=int)
        self.destinations: list[int] = destinations

    def get_occupied(self) -> set[int]:
        """점유된 슬롯 집합 반환."""
        return set(np.where(self.assign != -1)[0])

    def copy(self) -> 'PortState':
        """깊은 복사본 반환 (임시 상태용)."""
        new_state = PortState(len(self.assign), self.destinations)
        new_state.assign = self.assign.copy()
        return new_state

################################################################################
# 🔗 UnionFind 클래스 - Disjoint Set 자료구조
################################################################################

class UnionFind:
    def __init__(self, n: int):
        self.parent: list[int] = list(range(n))
        self.size: list[int] = [1] * n
        self.num_components: int = n

    def find(self, i: int) -> int:
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: int, j: int) -> bool:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i == root_j:
            return False
        if self.size[root_i] < self.size[root_j]:
            root_i, root_j = root_j, root_i
        self.parent[root_j] = root_i
        self.size[root_i] += self.size[root_j]
        self.num_components -= 1
        return True

################################################################################
# 🛡️ 규칙 검사 함수들
################################################################################

def compute_demand_at_time(
    current_port: int,
    problem_data: dict,
    state: PortState | None = None
) -> dict[int, int]:
    
    """특정 타임(current_port)에서의 미처리 수요 계산 (need[d] = 남은 차량 수)."""
    origins: list[int] = problem_data['origins']
    destinations: list[int] = problem_data['destinations']
    quantities: list[int] = problem_data['quantities']
    
    
    need: defaultdict[int, int] = defaultdict(int)
    for o, d, q in zip(origins, destinations, quantities):
        if o <= current_port < d:
            need[d] += q
    
    
    # precompute_future_labels() 에서 호출할 때, state = None이기에 아래 블록은 실행되지 않는다.
    # build_current_labels() 에서 호출할 때는 state가 넘어오므로 아래 블록이 실행된다.
    if state:
        for slot_id, veh_id in enumerate(state.assign):
            if veh_id != -1 and current_port < state.destinations[veh_id]:
                need[state.destinations[veh_id]] -= 1
    
    return {d: max(0, cnt) for d, cnt in need.items()}


def precompute_future_labels(problem_data: dict, graph: SlotGraph, state: PortState | None = None) -> tuple[int, list[list[int]], list[list[int]]]:
    """미래 각 타임(t=0~P-1)별 라벨 스냅샷 계산 (state 반영 가능)."""
    P: int = problem_data['P']
    destinations: list[int] = problem_data['destinations']
    Dmax: int = max(destinations) if destinations else 0
    order_len: int = len(graph.sorted_slots)

    # 현재 state를 반영해 각 t의 남은 수요를 계산
    future_demands = [compute_demand_at_time(t, problem_data, state) for t in range(P)]

    future_min_labels: list[list[int]] = []
    future_max_labels: list[list[int]] = []

    for t in range(P):
        demand = future_demands[t]
        core: list[int] = []
        for d in range(t + 1, Dmax + 1):
            core.extend([d] * demand.get(d, 0))

        pad = order_len - len(core)
        Dmin = t + 1

        # 앞쪽: 최소 경계(Dmin), 뒤쪽: 최대 경계(Dmax)로 패딩
        min_labels = [Dmin] * max(0, pad) + core
        min_labels = min_labels[:order_len]

        max_labels = core + [Dmax] * max(0, pad)
        max_labels = max_labels[-order_len:]

        future_min_labels.append(min_labels)
        future_max_labels.append(max_labels)

    return Dmax, future_min_labels, future_max_labels



def build_current_labels(
    problem_data: dict,
    graph: SlotGraph,
    current_port: int,
    state: PortState
) -> dict[int, int]:
    """
    현재 시점의 빈 슬롯들에 대해,
    실어야 할 차량들의 도착지를 정해 슬롯에 라벨링한다.
    
    반환: {슬롯 ID: 실어야 할 도착지 포트}
    """

    # 현재 시점에서의 남은 수요 계산 (이미 실린 차량 제외)
    demand: dict[int, int] = compute_demand_at_time(current_port, problem_data, state)

    # 현재 점유된 슬롯 집합
    occupied: set[int] = state.get_occupied()

    # 게이트에서 통로가 연결된 빈 슬롯 리스트
    empties: list[int] = [
        s for s in graph.sorted_slots
        if state.assign[s] == -1 and graph.get_shortest_path(GATE_NODE, s, occupied)
    ]

    labels: list[int] = []

    if demand:
        Dmax: int = max(problem_data['destinations'])  # 가장 먼 도착지

        # 가까운 도착지부터 수요만큼 라벨 리스트에 추가
        for d in range(current_port + 1, Dmax + 1):
            c = demand.get(d, 0)
            if c > 0:
                labels.extend([d] * c)

        # 남은 슬롯이 있다면 Dmax로 패딩
        if len(labels) < len(empties):
            labels.extend([Dmax] * (len(empties) - len(labels)))
        else:
            # 슬롯 수보다 라벨이 많으면 자름
            labels = labels[:len(empties)]

    # 결과: {빈 슬롯 ID: 실을 차량의 도착지 라벨}
    return {s: l for s, l in zip(empties, labels)}


# def _why_reject(slot_idx, current_port, dest_port, future_min, future_max):
#     reasons = []
#     for t in range(current_port, dest_port):
#         low  = future_min[t][slot_idx]
#         high = future_max[t][slot_idx]
#         if not (low <= dest_port <= high):
#             reasons.append((t, low, high))
#     return reasons


def unload_path_guaranteed_for_all(
    graph: SlotGraph,
    state: PortState,
    candidate_slot: int,
    candidate_dest: int
) -> bool:
    """
    [최종본] 후보 차량 배치 후, 모든 관련 차량의 미래 하역 경로가
    '시간 순서에 따른 장애물'을 고려했을 때 보장되는지 검사한다.
    """
    # 1. 검사 대상이 될 모든 차량 리스트를 만든다 (후보 차량 포함).
    all_vehicles = [(candidate_slot, candidate_dest)]
    for s, v_id in enumerate(state.assign):
        if v_id != -1:
            all_vehicles.append((s, state.destinations[v_id]))

    # 2. 각 차량의 관점에서 경로를 개별적으로 검사한다.
    for slot_to_check, dest_to_check in all_vehicles:
        
        # 3. 이 차량(slot_to_check)의 탈출을 막을 '미래의 장애물'을 정의한다.
        # 장애물 = 나를 제외한, 나보다 '나중에' 하역될 모든 차량.
        obstacles = {
            slot for slot, dest in all_vehicles
            if slot != slot_to_check and dest > dest_to_check
        }
        
        # 4. 실제 경로가 존재하는지 확인한다.
        if graph.get_shortest_path(slot_to_check, GATE_NODE, obstacles) is None:
            # 단 한 대라도 경로가 없으면, 이 배치는 실패다.
            return False
            
    # 모든 차량의 미래 경로가 보장되면, 이 배치는 안전하다.
    return True


def is_slot_allowed_by_future_range(
    slot_idx: int,
    current_port: int,
    dest_port: int,
    future_min: list[list[int]],
    future_max: list[list[int]]
) -> bool:
    # NEAR(다음 포트) 차량은 예외
    if dest_port <= current_port + 1:
        return True

    # 먼 미래까지 보지 않고 가까운 W 스텝만 검사
    t_end = min(dest_port, current_port + FUTURE_CHECK_WINDOW)
    
    for t in range(current_port, t_end):
        low = future_min[t][slot_idx]
        high = future_max[t][slot_idx]
        if not (low <= dest_port <= high):
            return False
    return True



def is_articulation_point(
    graph: SlotGraph,
    occupied: set[int],
    candidate_slot: int
) -> bool:
    """후보 슬롯이 병목 지점인지 검사 (연결 컴포넌트 크기 비교)."""
    empty_before: set[int] = {n for n in range(graph.node_count) if n not in occupied}
    if not empty_before:
        return False

    uf_before: UnionFind = UnionFind(graph.node_count)
    for u in empty_before:
        for v in graph.adj[u]:
            if v in empty_before:
                uf_before.union(u, v)
    size_before: int = uf_before.size[uf_before.find(GATE_NODE)] if GATE_NODE in empty_before else 0

    empty_after: set[int] = empty_before - {candidate_slot}
    if not empty_after:
        return False
    
    uf_after: UnionFind = UnionFind(graph.node_count)
    for u in empty_after:
        for v in graph.adj[u]:
            if v in empty_after:
                uf_after.union(u, v)
    size_after: int = uf_after.size[uf_after.find(GATE_NODE)] if GATE_NODE in empty_after else 0
    
    return size_after < size_before - 1

################################################################################
# 📝 find_best_slot_for_reservation: 차량 1대에 대한 최적 예약 슬롯 탐색
################################################################################

def find_best_slot_for_reservation(
    dest_port: int,
    graph: SlotGraph,
    current_state: PortState,
    current_port: int,
    current_labels: dict[int, int],
    future_min_labels: list[list[int]],
    future_max_labels: list[list[int]],
) -> tuple[int, int] | None:
    occupied: set[int] = current_state.get_occupied()

    allowed_slots: set[int] = {slot for slot, label in current_labels.items() if label >= dest_port}
    candidate_slots: list[int] = [
        slot for slot in graph.sorted_slots
        if slot in allowed_slots and current_state.assign[slot] == -1
    ]

    is_near: bool = (dest_port == current_port + 1)
    if is_near:
        for slot_id in candidate_slots:
            if graph.get_shortest_path(GATE_NODE, slot_id, occupied):
                return (graph.slot_index_map[slot_id], slot_id)
        return None

    # 전멸 방지용: 최소 위반 후보 기억 (score, slot_idx, slot_id)
    best_fallback: tuple[int, int, int] | None = None

    # 공통 로직을 두 단계(램프 억제/완화)에서 그대로 사용
    def try_phase(ignore_ramp_rule: bool) -> tuple[int, int] | None:
        nonlocal best_fallback
        for slot_id in candidate_slots:
            
            if not unload_path_guaranteed_for_all(graph, current_state, slot_id, dest_port):
                continue
            if is_articulation_point(graph, occupied, slot_id):
                continue
            if (not ignore_ramp_rule) and (slot_id in graph.ramp_nodes or graph.adjacent_ramp_count[slot_id] >= 2):
                continue

            slot_idx: int = graph.slot_index_map[slot_id]
            ok_future = is_slot_allowed_by_future_range(
                slot_idx, current_port, dest_port, future_min_labels, future_max_labels
            )
            if ok_future:
                return (slot_idx, slot_id)
            else:
                # 위반 점수 계산 (가까운 윈도우만)
                t_end = min(dest_port, current_port + FUTURE_CHECK_WINDOW)
                score = 0
                for t in range(current_port, t_end):
                    low = future_min_labels[t][slot_idx]
                    high = future_max_labels[t][slot_idx]
                    if dest_port < low:
                        score += (low - dest_port)
                    elif dest_port > high:
                        score += (dest_port - high)
                if best_fallback is None or score < best_fallback[0]:
                    best_fallback = (score, slot_idx, slot_id)
        return None

    # # 1) 램프 규칙 준수 : 이거 없애는 게 낫겠다.
    # res = try_phase(ignore_ramp_rule=False)
    # if res:
    #     return res

    # 2) 램프 규칙 해제 단계
    res = try_phase(ignore_ramp_rule=True)
    if res:
        return res

    # 3) 완전 적합이 없으면 최소 위반 후보라도 채택
    if best_fallback is not None:
        _, slot_idx, slot_id = best_fallback
        return (slot_idx, slot_id)

    return None


################################################################################
# 🔀 order_reservations_with_blocking: 예약 순서 최적화 (블로킹 방지)
################################################################################

def order_reservations_with_blocking(
    reservations: list[dict[str, int]],
    graph: SlotGraph,
    state: PortState
) -> list[dict[str, int]]:
    """예약 목록을 블로킹 피하는 순서로 정렬 (위상정렬 + 깊이 우선)."""
    m: int = len(reservations)
    if m <= 1:
        return reservations[:]

    occupied_initial: set[int] = state.get_occupied()
    slot_of: list[int] = [r['slot_id'] for r in reservations]
    depth_of: list[int] = [r['depth_idx'] for r in reservations]

    adj: list[list[int]] = [[] for _ in range(m)]
    indeg: list[int] = [0] * m

    for j in range(m):
        slot_j: int = slot_of[j]
        occupied_j: set[int] = occupied_initial | {slot_j}
        for i in range(m):
            if i == j:
                continue
            slot_i: int = slot_of[i]
            if graph.get_shortest_path(GATE_NODE, slot_i, occupied_j) is None:
                adj[i].append(j)
                indeg[j] += 1

    heap: list[tuple[int, int]] = []
    for i in range(m):
        if indeg[i] == 0:
            heapq.heappush(heap, (-depth_of[i], i))

    ordering_idx: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        ordering_idx.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (-depth_of[v], v))

    if len(ordering_idx) < m:
        left: list[int] = [i for i in range(m) if i not in set(ordering_idx)]
        left.sort(key=lambda i: depth_of[i], reverse=True)
        ordering_idx.extend(left)

    return [reservations[i] for i in ordering_idx]

################################################################################
# 🚧 항구 작업 함수들 (분할: unload, plan, execute)
################################################################################

def plan_reservations(
    current_port: int,
    graph: SlotGraph,
    state: PortState,
    problem_data: dict,
    loaded_counts: list[int],
    current_labels: dict[int, int],
    future_min_labels: list[list[int]],
    future_max_labels: list[list[int]]
) -> list[dict[str, int]]:
    """예약: MID/FAR 먼저 (즉시 temp_state 반영), NEAR 마지막."""
    reservations: list[dict[str, int]] = []
    temp_state: PortState = state.copy()
    origins: list[int] = problem_data['origins']
    destinations: list[int] = problem_data['destinations']
    quantities: list[int] = problem_data['quantities']
    near_dest: int = current_port + 1

    dbg(f"[P{current_port} PLAN] Start reservation phase...")

    # MID/FAR 예약 (먼 목적지부터)
    for dest_port in range(current_port + 2, problem_data['P']):
        veh_ids: list[int] = []
        for i, (o, q) in enumerate(zip(origins, quantities)):
            if o == current_port and destinations[i] == dest_port:
                remaining: int = q - loaded_counts[i]
                if remaining > 0:
                    veh_ids.extend([i] * remaining)

        for veh_id in veh_ids:
            choice: tuple[int, int] | None = find_best_slot_for_reservation(
                dest_port, graph, temp_state, current_port, 
                current_labels, future_min_labels, future_max_labels
            )
            if choice:
                slot_idx, slot_id = choice
                reservations.append({'veh_id': veh_id, 'slot_id': slot_id, 'depth_idx': slot_idx})
                temp_state.assign[slot_id] = veh_id
                dbg(f"  - Reserved slot {slot_id} (idx:{slot_idx}) for vehicle with dest {dest_port}")
            else:
                dbg(f"  - [WARNING] No feasible slot for vehicle with dest {dest_port}. Skipping.")

    # NEAR 예약 (직접 선정, 깊이 역순으로 temp_state 기록)
    near_ids: list[int] = []
    for i, (o, q) in enumerate(zip(origins, quantities)):
        if o == current_port and destinations[i] == near_dest:
            remaining: int = q - loaded_counts[i]
            if remaining > 0:
                near_ids.extend([i] * remaining)

    near_slots: list[int] = [
        s for s, label in current_labels.items()
        if label == near_dest and temp_state.assign[s] == -1
    ]
    near_slots.sort(key=lambda s: graph.slot_index_map[s])

    pairs: list[tuple[int, int]] = list(zip(near_ids, near_slots))
    near_res: list[dict[str, int]] = []
    for veh_id, slot_id in pairs:
        slot_idx: int = graph.slot_index_map[slot_id]
        near_res.append({'veh_id': veh_id, 'slot_id': slot_id, 'depth_idx': slot_idx})

    for r in sorted(near_res, key=lambda r: r['depth_idx'], reverse=True):
        temp_state.assign[r['slot_id']] = r['veh_id']

    for r in near_res:
        dbg(f"  - Reserved slot {r['slot_id']} (idx:{r['depth_idx']}) for vehicle with dest {near_dest}")
    reservations.extend(near_res)

    lack: int = len(near_ids) - len(pairs)
    for _ in range(lack):
        dbg(f"  - [WARNING] No feasible slot for vehicle with dest {near_dest}. Skipping.")

    return reservations


def unload_vehicles(
    current_port: int,
    graph: SlotGraph,
    state: PortState
) -> list[list]:
    """
    [수정된 로직]
    하역 대상 목록을 만들고, '실제로 나갈 수 있는 놈' 중에서
    가장 얕은 놈을 골라 빼내는 과정을 반복한다.
    """
    moves: list[list] = []
    
    # 1. 이번 포트에서 하역해야 할 모든 차량을 '할 일 목록'으로 만든다.
    #    {slot_id: veh_id} 형태의 딕셔너리로 관리하면 편하다.
    targets_to_unload: dict[int, int] = {
        s: v for s, v in enumerate(state.assign)
        if v != -1 and state.destinations[v] == current_port
    }

    if targets_to_unload:
        dbg(f"[P{current_port} UNLOAD] Targets: {[f'v{v}@s{s}' for s, v in targets_to_unload.items()]}")

    # 2. '할 일 목록'이 빌 때까지 계속 하역을 시도한다.
    while targets_to_unload:
        
        # 3. '할 일 목록'에 있는 놈들 중 '지금 당장' 나갈 수 있는 놈들을 찾는다.
        movable_now: list[tuple[int, int, int]] = []
        occupied = state.get_occupied()
        
        for slot_id, veh_id in targets_to_unload.items():
            if graph.get_shortest_path(slot_id, GATE_NODE, occupied) is not None:
                # (깊이, 슬롯 ID, 차량 ID) 형태로 저장
                movable_now.append((graph.global_depth[slot_id], slot_id, veh_id))
        
        # 4. 만약 지금 당장 나갈 수 있는 놈이 한 차량도 없다면 데드락.
        if not movable_now:
            # 이 경우는 알고리즘이 이전에 배치를 잘못해서 생긴 복구 불가능한 상황.
            raise RuntimeError(f"Unload Deadlock: No vehicle can move at port {current_port}. Targets left: {targets_to_unload}")

        # 5. 나갈 수 있는 놈들 중에서 가장 얕은 놈(깊이 값이 가장 작은 놈)을 고른다.
        movable_now.sort()
        _depth, best_slot, best_veh = movable_now[0]
        
        # 6. 선택된 놈을 실제로 하역시키고, 상태를 업데이트한다.
        path = graph.get_shortest_path(best_slot, GATE_NODE, state.get_occupied())
        moves.append([path, best_veh])
        state.assign[best_slot] = -1
        
        # 7. '할 일 목록'에서 제거한다.
        del targets_to_unload[best_slot]
        
    return moves

def execute_loadings(
    current_port: int,
    graph: SlotGraph,
    state: PortState,
    reservations: list[dict[str, int]],
    problem_data: dict,
    loaded_counts: list[int]
) -> list[list]:
    """선적: 예약된 차량들 (깊이 우선 순서)."""
    moves: list[list] = []
    destinations: list[int] = problem_data['destinations']

    dbg(f"[P{current_port} EXECUTE] Start loading phase...")
    ordered_res: list[dict[str, int]] = order_reservations_with_blocking(reservations, graph, state)

    for r in ordered_res:
        veh_id: int = r['veh_id']
        slot_id: int = r['slot_id']
        path: list[int] | None = graph.get_shortest_path(GATE_NODE, slot_id, state.get_occupied())
        if not path:
            raise RuntimeError(f"Execution path error: veh with dest={destinations[veh_id]} to slot={slot_id}")
        moves.append([path, veh_id])
        state.assign[slot_id] = veh_id
        loaded_counts[veh_id] += 1
        dbg(f"  - Moved vehicle with dest {destinations[veh_id]} to slot {slot_id}")

    return moves

def execute_port_operations(
    current_port: int,
    graph: SlotGraph,
    state: PortState,
    problem_data: dict,
    loaded_counts: list[int],
) -> list[list]:
    """한 항구의 전체 작업: 하역 → (미래라벨 재계산) → 예약 → 선적."""
    unload_moves: list[list] = unload_vehicles(current_port, graph, state)
    if current_port >= problem_data['P'] - 1:
        return unload_moves

    # ★ 하역 후 현재 state 반영하여 미래라벨 재계산
    _, future_min_labels, future_max_labels = precompute_future_labels(problem_data, graph, state)

    current_labels: dict[int, int] = build_current_labels(problem_data, graph, current_port, state)
    reservations: list[dict[str, int]] = plan_reservations(
        current_port, graph, state, problem_data, loaded_counts,
        current_labels, future_min_labels, future_max_labels
    )
    load_moves: list[list] = execute_loadings(
        current_port, graph, state, reservations, problem_data, loaded_counts
    )
    return unload_moves + load_moves


################################################################################
# 🧠 algorithm(): 전체 알고리즘 흐름
################################################################################

def algorithm(problem: dict, time_limit: int) -> dict[int, list[list]]:
    """전체 알고리즘: 초기화 후 각 항구 작업 수행."""
    problem_data: dict = {
        'N': problem['N'],
        'E': problem['E'],
        'P': problem['P'],
        'origins': [v[0][0] for v in problem['K']],
        'destinations': [v[0][1] for v in problem['K']],
        'quantities': [v[1] for v in problem['K']]
    }
    graph: SlotGraph = SlotGraph(problem_data['N'], problem_data['E'], problem)
    state: PortState = PortState(problem_data['N'], problem_data['destinations'])
    loaded_counts: list[int] = [0] * len(problem_data['quantities'])

    solution: dict[int, list[list]] = {}
    for current_port in range(problem_data['P']):
        dbg(f"\n======== PORT {current_port} OPERATION START ========")
        solution[current_port] = execute_port_operations(
            current_port, graph, state, problem_data, loaded_counts
        )
        used_slots: list[tuple[int, int]] = sorted(
            [(s, state.destinations[v]) for s, v in enumerate(state.assign) if v != -1]
        )
        dbg(f"[P{current_port} STATE] Used Slots ({len(used_slots)}): {used_slots}")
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