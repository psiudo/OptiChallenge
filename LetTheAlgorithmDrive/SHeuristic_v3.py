"""
============================================================
 OptiChallenge 최종 그랜드 마스터 코드 v5
------------------------------------------------------------
• 최종 작성자: Gemini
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
import util  # 대회측 util.py 가정

# --- 전역 설정 ---
GATE_NODE = 0
DEBUG_MODE = True

def dbg(msg: str):
    if DEBUG_MODE: print(msg)

# --- 그래프 분석 클래스 ---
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
        self.zone_map = self._identify_zones()

    def _identify_floors(self, grid_graph: dict):
        G = nx.Graph(self.adj)
        if not grid_graph or 'edges' not in grid_graph:
            return {n: 0 for n in range(self.node_count)}, {0: []}, []

        node_coord_to_id = {tuple(n[0]): n[1]['id'] for n in grid_graph.get('nodes', [])}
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

    def _identify_zones(self):
        zone_map = {}
        for f_id in range(len(self.floor_gates)):
            branch_roots = []
            if f_id == 0:
                branch_roots = [n for n in self.adj[GATE_NODE] if self.floor_map.get(n) == 0]
            else:
                for gate in self.floor_gates.get(f_id, []):
                    branch_roots.extend([n for n in self.adj[gate] if self.floor_map.get(n) == f_id])
            
            q = deque()
            for zone_idx, root in enumerate(set(branch_roots)):
                zone_id = (f_id, zone_idx)
                if root not in zone_map:
                    zone_map[root] = zone_id
                    q.append(root)

            while q:
                u = q.popleft()
                current_zone = zone_map[u]
                for v in self.adj[u]:
                    if self.floor_map.get(v) == f_id and v not in zone_map:
                        zone_map[v] = current_zone
                        q.append(v)
        return zone_map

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

def execute_port_operations(port: int, graph: SlotGraph, state: PortState, floor_mgr: FloorManager, p_data: dict, loaded_counts: list):
    moves, (p_count, origins, destinations, quantities) = [], (p_data['P'], p_data['origins'], p_data['destinations'], p_data['quantities'])
    
    # 하역
    unload_targets = sorted([(i, v) for i, v in enumerate(state.assign) if v != -1 and state.dests[v] == port], key=lambda x: graph.global_depth[x[0]])
    for slot, vid in unload_targets:
        path = graph.get_shortest_path(slot, GATE_NODE, state.get_occupied() - {slot})
        if not path:
            dbg(f"[P{port} UNLOAD_FAIL] veh={vid} at slot={slot} IS TRAPPED.")
            raise RuntimeError(f"Unload path error: veh={vid} at slot={slot}")
        moves.append([path, vid]); state.assign[slot] = -1
        dbg(f"[P{port} UNLOAD] veh={vid}, path={path}")

    if port >= p_count - 1: return moves

    # 선적
    vehicles_to_load = [vid for vid, (o, q) in enumerate(zip(origins, quantities)) if o == port for _ in range(q - loaded_counts[vid])]
    far_v = sorted([v for v in vehicles_to_load if destinations[v] > port + 1], key=lambda v: -destinations[v])
    near_v = [v for v in vehicles_to_load if destinations[v] == port + 1]
    dbg(f"[P{port} LOAD] Far={far_v}, Near={near_v}")

    # Far 차량 선적
    for vid in far_v:
        target_slot, floor_id = None, floor_mgr.get_floor(destinations[vid])
        target_slot = select_best_slot(graph, state, vid, floor_id, port, p_count)
        if target_slot is None:
            for f_id in floor_mgr.upper_floors:
                if f_id != floor_id:
                    target_slot = select_best_slot(graph, state, vid, f_id, port, p_count)
                    if target_slot: 
                        dbg(f"[P{port} FALLBACK] veh={vid} found slot on floor {f_id}"); break
        if target_slot is None:
            # 최후의 타협: 0층 깊은 곳에 배치
            candidates_0 = gate_reachable_blanks(graph, state.get_occupied())
            candidates_0 = {s for s in candidates_0 if graph.floor_map.get(s, 0) == 0}
            if not candidates_0: 
                raise RuntimeError(f"No slot for FAR veh={vid} on ANY floor")
            target_slot = max(candidates_0, key=lambda s: graph.global_depth[s])
        
        path = graph.get_shortest_path(GATE_NODE, target_slot, state.get_occupied())
        if not path: 
            raise RuntimeError(f"No path for FAR veh={vid} to {target_slot}")
        moves.append([path, vid]); state.assign[target_slot] = vid; loaded_counts[vid] += 1
        dbg(f"[P{port} LOAD-FAR] veh={vid}, dest={destinations[vid]}, path={path}, floor={graph.floor_map.get(target_slot)}")

    # Near 차량 선적
    near_pool = sorted([s for s, v in enumerate(state.assign) if v == -1 and graph.floor_map.get(s, 0) == 0 and s != GATE_NODE], key=lambda s: graph.global_depth[s])[:len(near_v)]
    if len(near_pool) < len(near_v): 
        raise RuntimeError("Not enough slots for NEAR")
    near_pool.sort(key=lambda s: graph.global_depth[s], reverse=True)
    
    for i, vid in enumerate(near_v):
        target_slot = near_pool[i]
        path = graph.get_shortest_path(GATE_NODE, target_slot, state.get_occupied())
        if not path: 
            raise RuntimeError(f"No path for NEAR veh={vid} to {target_slot}")
        moves.append([path, vid]); state.assign[target_slot] = vid; loaded_counts[vid] += 1
        dbg(f"[P{port} LOAD-NEAR] veh={vid}, dest={destinations[vid]}, path={path}")

    return moves

# --- 최상위 실행 함수 ---
def algorithm(problem: dict, time_limit: int):
    p_data = {
        'N': problem['N'], 'E': problem['E'], 'P': problem['P'], 'grid_graph': problem.get('grid_graph', {}),
        'origins': [v[0][0] for v in problem['K']], 'destinations': [v[0][1] for v in problem['K']],
        'quantities': [v[1] for v in problem['K']]
    }
    graph = SlotGraph(p_data['N'], p_data['E'], p_data['grid_graph'])
    far_demands = {d: q for o, d, q in zip(p_data['origins'], p_data['destinations'], p_data['quantities']) if d - o > 1}
    floor_mgr = FloorManager(len(graph.floor_gates), far_demands)
    state = PortState(p_data['N'], p_data['destinations'])
    loaded_counts = [0] * len(p_data['quantities'])

    solution = {}
    for p in range(p_data['P']):
        dbg(f"\n======== PORT {p} ========")
        solution[p] = execute_port_operations(p, graph, state, floor_mgr, p_data, loaded_counts)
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