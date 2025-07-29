"""
============================================================
 OptiChallenge 코드 (리팩토링 버전, 버그 수정)
------------------------------------------------------------
• 최종 작성자: SHeuristic (원본), Grok (리팩토링 및 수정)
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
FUTURE_CHECK_WINDOW: int = 2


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


def precompute_future_labels(problem_data: dict, graph: SlotGraph) -> tuple[int, list[list[int]]]:
    """미래 각 타임(t=0~P-1)별 라벨 스냅샷 계산."""
    P: int = problem_data['P']
    destinations: list[int] = problem_data['destinations']
    Dmax: int = max(destinations) if destinations else 0
    order_len: int = len(graph.sorted_slots)

    # 각 시점 t에서의 수요(d → 수요량)를 리스트로 저장
    future_demands = [compute_demand_at_time(t, problem_data) for t in range(P)]
    
    future_min_labels = []  # 시간별 슬롯마다 허용할 최소 도착지 리스트
    future_max_labels = []  # 시간별 슬롯마다 허용할 최대 도착지 리스트
    for t in range(P):
        demand = future_demands[t]
        core = []
        # d > t 인 미래 도착지 수요만 core에 모은다
        for d in range(t+1, Dmax+1):
            core.extend([d] * demand.get(d, 0))

        # 최소 라벨 (가장 얕게 쓰면 안 되는 경계)
        Dmin = t+1
        # order_len 개수 맞추기
        pad = order_len - len(core)
        # 앞에 Dmin, 뒤에 Dmax 로 각각 패딩
        min_labels = [Dmin] * max(0, pad) + core
        min_labels = min_labels[:order_len]

        max_labels = core + [Dmax] * max(0, pad)
        max_labels = max_labels[-order_len:]  # core가 너무 길면 뒤에서 자름

        future_min_labels.append(min_labels)
        future_max_labels.append(max_labels)
        
    # future_min_labels[t][i] = t시점에 슬롯 i에서 실어야 할 최소 도착지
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

    for t in range(current_port, dest_port):
        low = future_min[t][slot_idx]
        high = future_max[t][slot_idx]
        # dest_port 가 [low, high] 구간에 들어와야만 허용
        if not (low <= dest_port <= high):
            return False

    return True

# def _why_reject(slot_idx, current_port, dest_port, future_min, future_max):
#     reasons = []
#     for t in range(current_port, dest_port):
#         low  = future_min[t][slot_idx]
#         high = future_max[t][slot_idx]
#         if not (low <= dest_port <= high):
#             reasons.append((t, low, high))
#     return reasons

def corridor_ok_for_dest(
    graph: SlotGraph,
    state: PortState,
    slot_id: int,
    dest_port: int
) -> bool:
    """게이트 → 슬롯 경로에 dest_port > d 차량이 없는지 검사."""
    blocked: set[int] = {
        i for i, veh_id in enumerate(state.assign)
        if veh_id != -1 and state.destinations[veh_id] > dest_port
    }
    return graph.get_shortest_path(GATE_NODE, slot_id, blocked) is not None


def preserves_lower_dest_connectivity(
    graph: SlotGraph,
    state: PortState,
    candidate_slot: int,
    candidate_dest: int
) -> bool:
    """후보 배치 후 낮은 목적지 차량들의 연결성 보존 검사 (Union-Find 사용)."""
    blocked: set[int] = {
        i for i, veh_id in enumerate(state.assign)
        if veh_id != -1 and state.destinations[veh_id] > candidate_dest
    }
    blocked.add(candidate_slot)

    uf: UnionFind = UnionFind(graph.node_count)
    active: list[bool] = [i not in blocked for i in range(graph.node_count)]
    for u in range(graph.node_count):
        if not active[u]:
            continue
        for v in graph.adj[u]:
            if active[v]:
                uf.union(u, v)

    if not active[GATE_NODE]:
        return False

    gate_root: int = uf.find(GATE_NODE)
    for slot_id, veh_id in enumerate(state.assign):
        if veh_id == -1:
            continue
        if state.destinations[veh_id] < candidate_dest:
            ok: bool = False
            for n in graph.adj[slot_id]:
                if active[n] and uf.find(n) == gate_root:
                    ok = True
                    break
            if not ok:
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
    """차량(목적지 dest_port)에 최적 슬롯 예약 (규칙 준수)."""
    occupied: set[int] = current_state.get_occupied()

    allowed_slots: set[int] = {s for s, lbl in current_labels.items() if lbl >= dest_port}
    candidate_slots: list[int] = [
        s for s in graph.sorted_slots
        if s in allowed_slots and current_state.assign[s] == -1
    ]

    is_near: bool = (dest_port == current_port + 1)
    if is_near:
        for slot_id in candidate_slots:
            if graph.get_shortest_path(GATE_NODE, slot_id, occupied):
                return (graph.slot_index_map[slot_id], slot_id)
        return None

    # MID/FAR: 램프 규칙 준수 단계
    for slot_id in candidate_slots:
        if not corridor_ok_for_dest(graph, current_state, slot_id, dest_port):
            continue
        if not preserves_lower_dest_connectivity(graph, current_state, slot_id, dest_port):
            continue
        slot_idx: int = graph.slot_index_map[slot_id]
        if not is_slot_allowed_by_future_range(slot_idx, current_port, dest_port, future_min_labels, future_max_labels):
            # dbg(f"[REJECT-FUTURE] dest={dest_port} slot={slot_id} idx={slot_idx} reasons={_why_reject(slot_idx, current_port, dest_port, future_min_labels, future_max_labels)}")
            continue
        if is_articulation_point(graph, occupied, slot_id):
            continue
        if slot_id in graph.ramp_nodes or graph.adjacent_ramp_count[slot_id] >= 2:
            continue
        return (slot_idx, slot_id)

    # MID/FAR: 램프 규칙 해제 단계
    for slot_id in candidate_slots:
        if not corridor_ok_for_dest(graph, current_state, slot_id, dest_port):
            continue
        if not preserves_lower_dest_connectivity(graph, current_state, slot_id, dest_port):
            continue
        slot_idx: int = graph.slot_index_map[slot_id]
        if not is_slot_allowed_by_future_range(
                slot_idx, current_port, dest_port,
                future_min_labels, future_max_labels):
            continue
        if is_articulation_point(graph, occupied, slot_id):
            continue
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

def unload_vehicles(
    current_port: int,
    graph: SlotGraph,
    state: PortState
) -> list[list]:
    """하역: 도착지 == current_port 차량들 (얕은 → 깊은 순)."""
    moves: list[list] = []
    unload_targets: list[tuple[int, int, int]] = sorted(
        [(graph.global_depth[s], s, v) for s, v in enumerate(state.assign) if v != -1 and state.destinations[v] == current_port]
    )
    if unload_targets:
        dbg(f"[P{current_port} UNLOAD] Targets: {[f'v{v}@s{s}' for _, s, v in unload_targets]}")
    for _, slot_id, veh_id in unload_targets:
        path: list[int] | None = graph.get_shortest_path(slot_id, GATE_NODE, state.get_occupied())
        if not path:
            raise RuntimeError(f"Unload path error: veh={veh_id} at slot={slot_id}")
        moves.append([path, veh_id])
        state.assign[slot_id] = -1
    return moves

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
        s for s, lbl in current_labels.items()
        if lbl == near_dest and temp_state.assign[s] == -1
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
    future_min_labels: list[list[int]],
    future_max_labels: list[list[int]]
) -> list[list]:
    """한 항구의 전체 작업: 하역 → 예약 → 선적."""
    unload_moves: list[list] = unload_vehicles(current_port, graph, state)
    if current_port >= problem_data['P'] - 1:
        return unload_moves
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
    
    Dmax, future_min_labels, future_max_labels = precompute_future_labels(problem_data, graph)


    solution: dict[int, list[list]] = {}
    for current_port in range(problem_data['P']):
        dbg(f"\n======== PORT {current_port} OPERATION START ========")
        solution[current_port] = execute_port_operations(
            current_port, graph, state, problem_data, loaded_counts,
            future_min_labels, future_max_labels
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