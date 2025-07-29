"""
============================================================
 OptiChallenge 최후의 코드 v2
------------------------------------------------------------
• 최종 전략: 구조적 분석 + 유연한 비용 모델 + near/far 휴리스틱
============================================================
"""
# --- (모든 import 및 클래스 정의는 이전과 동일) ---
import time
import json
import sys
import numpy as np
import networkx as nx
from collections import deque
import util

GATE_NODE = 0
DEBUG_MODE = True
def dbg(msg: str):
    if DEBUG_MODE: print(msg)

class SlotGraph: # 이전과 동일
    def __init__(self, node_count: int, edge_list: list, grid_graph: dict):
        self.node_count = node_count; self.adj = {i: [] for i in range(node_count)}
        for u, v in edge_list: self.adj[u].append(v); self.adj[v].append(u)
        self.global_depth = self._calculate_global_depths()
        self.floor_map, self.floor_gates, self.ramps = self._identify_floors(grid_graph)
        self.local_depths_map = {fid: self._calculate_local_depths(fid) for fid in self.floor_gates}
        
    def _identify_floors(self, grid_graph: dict):
        G = nx.Graph(self.adj)
        if not grid_graph or 'edges' not in grid_graph: return {n: 0 for n in range(self.node_count)}, {0: []}, []
        node_coord_to_id = {tuple(n[0]): n[1]['id'] for n in grid_graph.get('nodes', [])}
        if not node_coord_to_id: return {n: 0 for n in range(self.node_count)}, {0: []}, []
        ramps = [(node_coord_to_id.get(tuple(e[0])), node_coord_to_id.get(tuple(e[1]))) for e in grid_graph['edges'] if e[2].get('ramp', False)]
        ramps = [r for r in ramps if r[0] is not None and r[1] is not None]; G.remove_edges_from(ramps)
        components = list(nx.connected_components(G)); components.sort(key=lambda c: 0 in c, reverse=True)
        floor_map, floor_gates = {}, {i: [] for i in range(len(components))}
        for i, comp in enumerate(components):
            for node in comp: floor_map[node] = i
        for u, v in ramps:
            if floor_map.get(u) is not None and floor_map.get(u) != floor_map.get(v):
                gate_node = u if floor_map.get(u, -1) > floor_map.get(v, -1) else v
                floor_gates[floor_map.get(gate_node, 0)].append(gate_node)
        return floor_map, floor_gates, ramps
    def _calculate_global_depths(self):
        depth = [-1] * self.node_count; depth[GATE_NODE] = 0; q = deque([GATE_NODE])
        while q:
            u = q.popleft();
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
                    prev[v] = u; q.append(v)
                    if v == target:
                        path = []; curr = target
                        while curr is not None: path.append(curr); curr = prev[curr]
                        return path[::-1]
        return None

class PortState: # 이전과 동일
    def __init__(self, node_count: int, all_dests: list):
        self.assign = np.full(node_count, -1, dtype=int); self.dests = all_dests
    def get_occupied(self) -> set:
        return set(np.where(self.assign != -1)[0])

def gate_reachable_blanks(graph: SlotGraph, occupied: set) -> set: # 이전과 동일
    q = deque([GATE_NODE]); reachable = {GATE_NODE}
    while q:
        u = q.popleft()
        for v in graph.adj[u]:
            if v not in reachable and v not in occupied: reachable.add(v); q.append(v)
    reachable.discard(GATE_NODE)
    return reachable

# ------------------------------------------------------------
# 최종 실행 로직 (near/far 휴리스틱 복원)
# ------------------------------------------------------------
def select_best_slot_for_far(graph: SlotGraph, state: PortState, vid: int, port: int, p_data: dict):
    F = p_data['F']
    # ... (내부 로직은 이전의 select_best_slot_true_cost와 거의 동일)
    occupied = state.get_occupied()
    candidates = gate_reachable_blanks(graph, occupied)
    all_floor_gates = {gate for gates in graph.floor_gates.values() for gate in gates}
    candidates -= all_floor_gates
    if not candidates: return None

    def calculate_true_cost(slot: int):
        floor_id = graph.floor_map.get(slot, 0)
        local_depths = graph.local_depths_map.get(floor_id, graph.global_depth)
        
        floor_violation_cost = 0
        if state.dests[vid] > port + 1 and floor_id == 0:
            return float('inf') # far 차량은 0층을 절대 사용하지 않도록 수정 (네 코드의 성공은 prob1의 특수성)

        lifo_violation_cost = 0
        for other_slot, other_vid in enumerate(state.assign):
            if other_vid != -1 and graph.floor_map.get(other_slot) == floor_id:
                if state.dests[other_vid] < state.dests[vid] and local_depths[other_slot] >= local_depths[slot]:
                    lifo_violation_cost += F
        
        depth_bonus = -local_depths[slot]
        return lifo_violation_cost + depth_bonus

    # 최소 비용 슬롯을 찾되, 비용이 무한대이면(0층 선택 등) None 반환
    best_slot = min(candidates, key=calculate_true_cost)
    if calculate_true_cost(best_slot) == float('inf'):
        return None
    return best_slot

def execute_port_operations(port: int, graph: SlotGraph, state: PortState, p_data: dict, loaded_counts: list):
    moves, (p_count, origins, destinations, quantities) = [], (p_data['P'], p_data['origins'], p_data['destinations'], p_data['quantities'])
    
    unload_targets = sorted([(i, v) for i, v in enumerate(state.assign) if v != -1 and destinations[v] == port], key=lambda x: graph.global_depth[x[0]])
    # execute_port_operations 함수의 unload_targets 루프 수정

    for slot, vid in unload_targets:
        path = graph.get_shortest_path(slot, GATE_NODE, state.get_occupied() - {slot})
        
        # 수정: 실패 시, 에러를 발생시키기 전에 로그를 먼저 남긴다.
        if not path:
            dbg(f"[P{port} UNLOAD_FAIL] veh={vid} at slot={slot} IS TRAPPED.")
            raise RuntimeError(f"Unload path error: veh={vid} at slot={slot}")
            
        moves.append([path, vid]); state.assign[slot] = -1
        dbg(f"[P{port} UNLOAD] veh={vid}, path={path}")
    
    if port >= p_count - 1: return moves

    vehicles_to_load = [vid for vid, (o, q) in enumerate(zip(origins, quantities)) if o == port for _ in range(q - loaded_counts[vid])]
    far_v = sorted([v for v in vehicles_to_load if destinations[v] > port + 1], key=lambda v: -destinations[v])
    near_v = [v for v in vehicles_to_load if destinations[v] == port + 1]
    dbg(f"[P{port} LOAD] Far={far_v}, Near={near_v}")

    # Far 차량 선적 (상층부 우선, 실패 시 1층 타협)
    for vid in far_v:
        target_slot = select_best_slot_for_far(graph, state, vid, port, p_data)
        if target_slot is None: # 상층부에서 자리를 못 찾으면, 1층에라도 시도
             # 1층에 놓는 것은 LIFO 위반 비용을 감수하고서라도 깊은 곳에
            candidates_0 = gate_reachable_blanks(graph, state.get_occupied())
            candidates_0 = {s for s in candidates_0 if graph.floor_map.get(s,0)==0}
            if not candidates_0: raise RuntimeError(f"No slot for FAR veh={vid} on ANY floor")
            target_slot = max(candidates_0, key=lambda s: graph.global_depth[s])

        path = graph.get_shortest_path(GATE_NODE, target_slot, state.get_occupied())
        if not path: raise RuntimeError(f"No path for FAR veh={vid} to {target_slot}")
        moves.append([path, vid]); state.assign[target_slot] = vid; loaded_counts[vid] += 1
        dbg(f"[P{port} LOAD-FAR] veh={vid}, dest={destinations[vid]}, path={path}, floor={graph.floor_map.get(target_slot)}")

    # Near 차량 선적 (네놈의 그 '운빨' 좋던 로직)
    occupied = state.get_occupied()
    near_pool = sorted([s for s in gate_reachable_blanks(graph, occupied) if graph.floor_map.get(s, 0) == 0], key=lambda s: graph.global_depth[s])[:len(near_v)]
    if len(near_pool) < len(near_v): raise RuntimeError("Not enough slots for NEAR")
    near_pool.sort(key=lambda s: graph.global_depth[s], reverse=True)
    
    for i, vid in enumerate(near_v):
        target_slot = near_pool[i]
        path = graph.get_shortest_path(GATE_NODE, target_slot, state.get_occupied())
        if not path: raise RuntimeError(f"No path for NEAR veh={vid} to {target_slot}")
        moves.append([path, vid]); state.assign[target_slot] = vid; loaded_counts[vid] += 1
        dbg(f"[P{port} LOAD-NEAR] veh={vid}, dest={destinations[vid]}, path={path}")
        
    return moves

# ------------------------------------------------------------
# (최상위 algorithm 함수 및 CLI Entry 부분은 이전과 거의 동일)
# ------------------------------------------------------------
def algorithm(problem: dict, time_limit: int):
    p_data = {
        'N': problem['N'], 'E': problem['E'], 'P': problem['P'], 'F': problem['F'],
        'grid_graph': problem.get('grid_graph', {}),
        'origins': [v[0][0] for v in problem['K']], 'destinations': [v[0][1] for v in problem['K']],
        'quantities': [v[1] for v in problem['K']]
    }
    p_data['loaded_counts'] = [0] * len(p_data['quantities'])
    graph = SlotGraph(p_data['N'], p_data['E'], p_data['grid_graph'])
    state = PortState(p_data['N'], p_data['destinations'])
    
    solution = {}
    for p in range(p_data['P']):
        dbg(f"\n======== PORT {p} ========")
        solution[p] = execute_port_operations(p, graph, state, p_data, p_data['loaded_counts'])
        dbg(f"[P{p} STATE] Used: {sorted(state.get_occupied())}")
    return solution

# ------------------------------------------------------------
# CLI ENTRY
# ------------------------------------------------------------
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
        if isinstance(x, numbers.Integral):
            return int(x)
        if isinstance(x, numbers.Real):
            return float(x)
        return x

    with open("results.json", "w") as f:
        opts = jsbeautifier.default_options()
        opts.indent_size = 2
        f.write(
            jsbeautifier.beautify(
                json.dumps(chk, default=np2py), opts
            )
        )
    print("results.json 저장 완료")