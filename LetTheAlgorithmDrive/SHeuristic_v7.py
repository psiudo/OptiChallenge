"""
============================================================
 OptiChallenge 코드
------------------------------------------------------------
• 최종 작성자: User
• 통합 전략:
    1. 견고한 층 및 영역 분할 (Robust Floor & Zone Decomposition)
    2. 유연한 다층 LIFO (Flexible Multi-Floor LIFO)
    3. 전술적 Near 차량 처리 (Tactical Near-Vehicle Handling)
============================================================
"""
import time
import json
import sys
import numpy as np
import networkx as nx
from collections import deque
from heapq import heappush, heappop  # 파일 상단 import 추가
import util  # 대회측 util.py 가정


# --- 전역 설정 ---
GATE_NODE = 0
DEBUG_MODE = True

def dbg(msg: str):
    if DEBUG_MODE: print(msg)

# --- 그래프 분석 클래스 ---

class UnionFind:
    """Optimized Union-Find (Disjoint Set) data structure."""
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n
        self.num_components = n

    def find(self, i: int) -> int:
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])  # Path compression
        return self.parent[i]

    def union(self, i: int, j: int) -> bool:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            # Union by size
            if self.size[root_i] < self.size[root_j]:
                root_i, root_j = root_j, root_i
            self.parent[root_j] = root_i
            self.size[root_i] += self.size[root_j]
            self.num_components -= 1
            return True
        return False
    
    
    
class SlotGraph:
    def __init__(self, node_count: int, edge_list: list, grid_graph: dict):
        self.node_count = node_count
        self.adj = {i: [] for i in range(node_count)}
        for u, v in edge_list:
            self.adj[u].append(v)
            self.adj[v].append(u)
        
        self.global_depth = self._calculate_global_depths()
        self.floor_map, self.floor_gates, self.ramps = self._identify_floors(grid_graph)
        self.local_depths_map = {fid: self._calculate_local_depths(fid) for fid in self.floor_gates}
        self.zone_map = self._identify_zones_shortest()
        self._build_zone_structures()  
        self._debug_print_zones()
        # [추가] 얕은→깊은 순서로 슬롯을 일렬화 (게이트 제외)
        self.order_O = [s for s in range(self.node_count) if s != GATE_NODE]
        self.order_O.sort(key=lambda s: (self.global_depth[s], s))
        # 역참조용 딕셔너리: {슬롯 ID: 1차원 인덱스}
        self.idx_of = {s: i for i, s in enumerate(self.order_O)}
        
    
    def _identify_floors(self, grid_graph: dict):
        G = nx.Graph(self.adj)
        if not grid_graph or 'edges' not in grid_graph:
            self.coords = {}
            return {n: 0 for n in range(self.node_count)}, {0: []}, []

        # 좌표 저장
        self.coords = {}
        node_coord_to_id = {}
        for n in grid_graph.get('nodes', []):
            coord = n[0]          # 예: [x, y] 또는 [x, y, z]
            nid = n[1]['id']
            x = coord[0]
            y = coord[1] if len(coord) > 1 else 0
            self.coords[nid] = (x, y)
            node_coord_to_id[tuple(coord)] = nid   # 원래 키 형태 유지


        if not node_coord_to_id:
            return {n: 0 for n in range(self.node_count)}, {0: []}, []


        ramps = [(node_coord_to_id.get(tuple(e[0])), node_coord_to_id.get(tuple(e[1]))) for e in grid_graph['edges'] if e[2].get('ramp', False)]
        ramps = [r for r in ramps if r[0] is not None and r[1] is not None]
        G.remove_edges_from(ramps)
        components = list(nx.connected_components(G))
        components.sort(key=lambda c: 0 in c, reverse=True)
        
        floor_map, floor_gates = {}, {i: [] for i in range(len(components))}
        for i, comp in enumerate(components):
            for node in comp: floor_map[node] = i
        
        for u, v in ramps:
            if floor_map.get(u) != floor_map.get(v):
                gate_node = u if floor_map.get(u, -1) > floor_map.get(v, -1) else v
                floor_gates[floor_map[gate_node]].append(gate_node)
        
        return floor_map, floor_gates, ramps


    def _identify_zones_shortest(self):
        zone_map = {}
        for f_id in range(len(self.floor_gates)):
            if f_id == 0:
                # 0층: 좌표 이용 좌/우 seed 선택
                floor0_nodes = [n for n in range(self.node_count) if self.floor_map.get(n) == 0]
                seeds = []
                if getattr(self, "coords", None) and floor0_nodes:
                    left_seed = min(floor0_nodes, key=lambda n: self.coords[n][0])
                    right_seed = max(floor0_nodes, key=lambda n: self.coords[n][0])
                    if left_seed == right_seed:
                        seeds = [left_seed]
                    else:
                        seeds = [left_seed, right_seed]
                # 좌표 없거나 실패 시 램프 하단 fallback
                if not seeds:
                    for u, v in self.ramps:
                        if self.floor_map.get(u) == 0 and self.floor_map.get(v) != 0:
                            seeds.append(u)
                        if self.floor_map.get(v) == 0 and self.floor_map.get(u) != 0:
                            seeds.append(v)
                    seeds = sorted(set(seeds)) or [n for n in self.adj[GATE_NODE] if self.floor_map.get(n) == 0]
            else:
                seeds = []
                for gate in self.floor_gates.get(f_id, []):
                    for n in self.adj[gate]:
                        if self.floor_map.get(n) == f_id:
                            seeds.append(n)
                seeds = sorted(set(seeds))
                # gate leaf 제거
                filtered = []
                for s in seeds:
                    neigh = [x for x in self.adj[s] if self.floor_map.get(x) == f_id]
                    if len(neigh) == 1 and neigh[0] in self.floor_gates.get(f_id, []):
                        continue
                    filtered.append(s)
                if filtered:
                    seeds = filtered

            if not seeds:
                continue

            # multi-source BFS (tie-break: seed index)
            dist, owner, pq = {}, {}, []
            for idx, s in enumerate(seeds):
                dist[s] = 0
                owner[s] = (f_id, idx)
                heappush(pq, (0, idx, s))

            while pq:
                d, ridx, u = heappop(pq)
                if dist.get(u) != d:
                    continue
                zone_map[u] = owner[u]
                for v in self.adj[u]:
                    if self.floor_map.get(v) != f_id:
                        continue
                    nd = d + 1
                    if v not in dist or nd < dist[v]:
                        dist[v] = nd
                        owner[v] = owner[u]
                        heappush(pq, (nd, owner[u][1], v))
                    elif nd == dist[v] and owner[u][1] < owner[v][1]:
                        owner[v] = owner[u]

            # size-1 zone merge (층별)
            zones_in_floor = {}
            for node, zid in zone_map.items():
                if zid[0] == f_id:
                    zones_in_floor.setdefault(zid, []).append(node)
            for zid, nodes in list(zones_in_floor.items()):
                if len(nodes) == 1:
                    lone = nodes[0]
                    for nb in self.adj[lone]:
                        if self.floor_map.get(nb) == f_id and nb in zone_map and zone_map[nb] != zid:
                            zone_map[lone] = zone_map[nb]
                            break
        return zone_map

 
    def _build_zone_structures(self):
        """Zone별 Boundary/Interior/Exit/Isolation 계산"""
        self.zone_nodes = {}
        for node, zid in self.zone_map.items():
            self.zone_nodes.setdefault(zid, []).append(node)

        self.zone_boundary = {}
        self.zone_interior = {}
        self.zone_exit_slot = {}
        self.zone_isolation = {}

        for zid, nodes in self.zone_nodes.items():
            f_id = zid[0]
            depths = self.local_depths_map.get(f_id, self.global_depth)

            boundary = set()
            boundary_edges = 0
            for n in nodes:
                for nb in self.adj[n]:
                    if self.zone_map.get(nb) != zid:  # 다른 존/층
                        boundary.add(n)
                        boundary_edges += 1

            interior = [n for n in nodes if n not in boundary]

            # 정렬: 깊은 슬롯부터 (Far 차량이 interior 깊은 곳으로 가게)
            boundary_sorted = sorted(boundary, key=lambda x: depths[x], reverse=True)
            interior_sorted = sorted(interior, key=lambda x: depths[x], reverse=True)

            # exit 슬롯: boundary 중 local_depth 가장 작은(=게이트에 가까운) 것
            if boundary_sorted:
                exit_slot = min(boundary_sorted, key=lambda x: depths[x])
            else:
                # boundary 없으면 전체가 interior → 가장 얕은 것 하나
                exit_slot = min(nodes, key=lambda x: depths[x]) if nodes else None

            self.zone_boundary[zid] = boundary_sorted
            self.zone_interior[zid] = interior_sorted
            self.zone_exit_slot[zid] = exit_slot
            self.zone_isolation[zid] = boundary_edges  # 값 작을수록 고립
            
            

    def _debug_print_zones(self):
        if not DEBUG_MODE:
            return
        lines = ["[ZONE PARTITION]"]
        for zid in sorted(self.zone_nodes.keys()):
            f_id, z_idx = zid
            depths = self.local_depths_map.get(f_id, self.global_depth)

            nodes_sorted = sorted(self.zone_nodes[zid], key=lambda n: depths[n], reverse=True)
            boundary = self.zone_boundary.get(zid, [])
            interior = self.zone_interior.get(zid, [])
            exit_slot = self.zone_exit_slot.get(zid)
            iso = self.zone_isolation.get(zid, 0)

            lines.append(
                f"  Floor {f_id} Zone {z_idx}: nodes={nodes_sorted} "
                f"| boundary={boundary} | interior={interior} "
                f"| exit={exit_slot} | isolation={iso}"
            )
        dbg("\n".join(lines))
    
    def _calculate_global_depths(self):
        depth = [-1] * self.node_count; depth[GATE_NODE] = 0; q = deque([GATE_NODE])
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if depth[v] == -1: depth[v] = depth[u] + 1; q.append(v)
        return depth

    def _calculate_local_depths(self, floor_id: int):
        gates = self.floor_gates.get(floor_id)
        if not gates: return self.global_depth
        local_depth = [-1] * self.node_count; q = deque()
        for g in gates:
            if local_depth[g] == -1: local_depth[g] = 0; q.append(g)
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if self.floor_map.get(v) == floor_id and local_depth[v] == -1:
                    local_depth[v] = local_depth[u] + 1; q.append(v)
        return local_depth

    def get_shortest_path(self, start: int, target: int, occupied: set[int]):
        q = deque([start]); prev = {start: None}
        if start == target: return [start]
        
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if v not in prev and v not in (occupied - {start}):
                    prev[v] = u
                    q.append(v)
                    if v == target:
                        path = []; curr = target
                        while curr is not None: path.append(curr); curr = prev[curr]
                        return path[::-1]
        return None

# --- 전역 계획 및 상태 관리 ---
class FloorManager:
    def __init__(self, num_floors: int, far_demands_by_dest: dict):
        self.upper_floors = sorted([f for f in range(num_floors) if f > 0], reverse=True)
        self.assignment = {}
        far_dests = sorted(far_demands_by_dest.keys(), reverse=True)
        if not self.upper_floors: return
        for i, dest in enumerate(far_dests):
            self.assignment[dest] = self.upper_floors[i % len(self.upper_floors)]
    def get_floor(self, dest: int) -> int:
        return self.assignment.get(dest, 0)



class PortState:
    def __init__(self, node_count: int, all_dests: list):
        self.assign = np.full(node_count, -1, dtype=int)
        self.dests = all_dests
    def get_occupied(self) -> set:
        return set(np.where(self.assign != -1)[0])



# --- 핵심 실행 로직 ---
def dbg_slots(port: int, state: PortState):
    if not DEBUG_MODE: return
    used_slots = sorted([(i, v) for i, v in enumerate(state.assign) if v != -1])
    dbg(f"[P{port} STATE] Used Slots ({len(used_slots)}): {used_slots}")

def gate_reachable_blanks(graph: SlotGraph, occupied: set) -> set:
    q = deque([GATE_NODE]); reachable = {GATE_NODE}
    while q:
        u = q.popleft()
        for v in graph.adj[u]:
            if v not in reachable and v not in occupied:
                reachable.add(v); q.append(v)
    reachable.discard(GATE_NODE)
    return reachable



# [추가]
def build_snapshot_L(problem: dict, graph: SlotGraph, p: int) -> list[int]:
    """항구 p의 LIFO 하드 제약 스냅샷 Lp를 생성합니다."""
    Dmax = 0
    # K 리스트가 비어있을 수 있으므로 예외 처리
    if problem['K']:
        Dmax = max(d for ((o, d), q) in problem['K'])

    alive = {d: 0 for d in range(p + 1, Dmax + 1)}
    for ((o, d), q) in problem['K']:
        if o <= p < d:
            alive[d] += q
            
    L = [0] * len(graph.order_O)
    j = len(L) - 1
    for d in range(Dmax, p, -1):
        for _ in range(alive.get(d, 0)):
            if j < 0: break
            L[j] = d
            j -= 1
    while j >= 0:
        L[j] = Dmax
        j -= 1
    return L



# [추가]
def check_articulation(graph: SlotGraph, occupied: set[int], candidate_slot: int) -> bool:
    """Union-Find로 후보 슬롯이 치명적인 통로인지 빠르게 검사합니다."""
    empty_before = {n for n in range(graph.node_count) if n not in occupied}
    if not empty_before: return False

    uf_before = UnionFind(graph.node_count)
    for u in empty_before:
        for v in graph.adj[u]:
            if v in empty_before:
                uf_before.union(u, v)
    size_before = uf_before.size[uf_before.find(GATE_NODE)] if GATE_NODE in empty_before else 0

    empty_after = empty_before - {candidate_slot}
    if not empty_after: return False

    uf_after = UnionFind(graph.node_count)
    for u in empty_after:
        for v in graph.adj[u]:
            if v in empty_after:
                uf_after.union(u, v)
    size_after = uf_after.size[uf_after.find(GATE_NODE)] if GATE_NODE in empty_after else 0
    
    return size_after < size_before - 1




def select_best_slot(graph: SlotGraph, state: PortState, vid: int, floor_id: int, port: int, port_count: int):
    reachable_blanks = gate_reachable_blanks(graph, state.get_occupied())
    blanks = {n for n in reachable_blanks if graph.floor_map.get(n) == floor_id}
    all_floor_gates = {gate for gates in graph.floor_gates.values() for gate in gates}
    blanks -= all_floor_gates
    if not blanks: return None

    occupied, local_depths = state.get_occupied(), graph.local_depths_map.get(floor_id, graph.global_depth)
    min_safe_depth = max((local_depths[i] for i, ovid in enumerate(state.assign) if ovid != -1 and graph.floor_map.get(i) == floor_id and state.dests[ovid] <= state.dests[vid]), default=-1)
    protected_nodes = {node for i in occupied for path in [graph.get_shortest_path(i, GATE_NODE, occupied - {i})] if path for node in path[1:]}

    ideal_candidates = {s for s in blanks if local_depths[s] > min_safe_depth and s not in protected_nodes}
    if ideal_candidates:
        return max(ideal_candidates, key=lambda s: local_depths[s])

    BETA = graph.node_count * 2
    def calculate_cost(slot: int):
        lifo_viol = sum(1 for i, ovid in enumerate(state.assign) if ovid != -1 and graph.floor_map.get(i) == floor_id and state.dests[ovid] <= state.dests[vid] and local_depths[slot] <= local_depths[i])
        path_viol = BETA if slot in protected_nodes else 0
        return lifo_viol + path_viol

    if not blanks: return None
    return min(blanks, key=calculate_cost)

# [교체] 기존 select... 함수들 모두 삭제하고 아래 함수로 대체
def choose_slot(p: int, dest: int, graph: SlotGraph, state, Lp: list[int]):
    """Lp 제약 하에, 통로 검사와 점수제로 최적의 슬롯을 선택합니다."""
    occ = state.get_occupied()
    
    # 1. Lp 제약에 따라 가능한 후보 슬롯 필터링
    allowed_candidates = []
    for i, s in enumerate(graph.order_O):
        if state.assign[s] == -1 and dest <= Lp[i]:
            allowed_candidates.append((i, s))

    if not allowed_candidates:
        return None

    # 2. NEAR 차량은 가장 얕은 곳부터 빠르게 배치 (통로 검사 포함)
    if dest == p + 1:
        allowed_candidates.sort(key=lambda t: t[0]) # 얕은 순 정렬
        for i, s in allowed_candidates:
            if not check_articulation(graph, occ, s):
                path = graph.get_shortest_path(GATE_NODE, s, occ)
                if path:
                    return (i, s, path)
        return None

    # 3. MID/FAR 차량은 점수제로 최적 슬롯 탐색
    best = None
    best_score = -float('inf')

    for i, s in allowed_candidates:
        if check_articulation(graph, occ, s):
            continue

        path = graph.get_shortest_path(GATE_NODE, s, occ)
        if not path:
            continue

        # 점수: 깊을수록 좋지만, 경로 비용은 나쁘게
        score = graph.global_depth[s] * 10 - (len(path) - 1) * 5
        
        if score > best_score:
            best_score = score
            best = (i, s, path)
    
    return best


def execute_port_operations(port: int, graph: SlotGraph, state: PortState,
                            floor_mgr: FloorManager, p_data: dict,
                            loaded_counts: list, policy: dict):
    moves, (p_count, origins, destinations, quantities) = [], (
        p_data['P'], p_data['origins'], p_data['destinations'], p_data['quantities']
    )

    # 1) 언로드
    unload_targets = sorted(
        [(i, v) for i, v in enumerate(state.assign)
         if v != -1 and state.dests[v] == port],
        key=lambda x: graph.global_depth[x[0]]
    )
    for slot, vid in unload_targets:
        path = graph.get_shortest_path(slot, GATE_NODE, state.get_occupied() - {slot})
        if not path:
            raise RuntimeError(f"Unload path error: veh={vid} at slot={slot}")
        moves.append([path, vid])
        state.assign[slot] = -1
        dbg(f"[P{port} UNLOAD] veh={vid}, path={path}")

    if port >= p_count - 1:
        return moves

    # [교체 시작] 선적 로직
    Lp = build_snapshot_L(p_data, graph, p)
    dbg(f"[P{p}] Snapshot Lp (shallow→deep) = {Lp}")

    # 선적 순서: 목적지가 먼 순서대로 (FAR -> MID -> NEAR)
    vehicles_to_load = [
        vid for vid, (o, q) in enumerate(zip(origins, quantities))
        if o == port for _ in range(q - loaded_counts[vid])
    ]
    vehicles_to_load.sort(key=lambda v: -p_data['destinations'][v])

    for vid in vehicles_to_load:
        dest = p_data['destinations'][vid]
        choice = choose_slot(p, dest, graph, state, Lp)
        
        if not choice:
            raise RuntimeError(f"No feasible slot by snapshot for veh={vid} (dest={dest})")

        i, slot, path = choice
        moves.append([path, vid])
        state.assign[slot] = vid
        loaded_counts[vid] += 1
        dbg(f"[P{p} LOAD] dest={dest} -> idx={i} slot={slot} path_len={len(path)-1}")

    # [교체 끝]
    return moves


def algorithm(problem: dict, time_limit: int):
    p_data = {
        'N': problem['N'], 'E': problem['E'], 'P': problem['P'],
        'grid_graph': problem.get('grid_graph', {}),
        'origins': [v[0][0] for v in problem['K']],
        'destinations': [v[0][1] for v in problem['K']],
        'quantities': [v[1] for v in problem['K']]
    }
    graph = SlotGraph(p_data['N'], p_data['E'], p_data['grid_graph'])

    # 전역 계획: zone priority + 간단 policy
    zone_priority, policy = prepare_global_plan(problem, graph)

    far_demands = {
        d: q for o, d, q in zip(p_data['origins'], p_data['destinations'], p_data['quantities'])
        if d - o > 1
    }
    floor_mgr = FloorManager(len(graph.floor_gates), far_demands)
    state = PortState(p_data['N'], p_data['destinations'])
    loaded_counts = [0] * len(p_data['quantities'])

    solution = {}
    for p in range(p_data['P']):
        dbg(f"\n======== PORT {p} ========")
        solution[p] = execute_port_operations(
            p, graph, state, floor_mgr, p_data, loaded_counts, policy
        )
        dbg_slots(p, state)
    return solution

# --- CLI Entry ---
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