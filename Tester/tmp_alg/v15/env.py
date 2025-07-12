# v15/env.py

import torch
import numpy as np 
# ────────────────────────────────────────────────────────────────
# 1)  순수-파이썬 BFS 두 가지  (numba 버전 대체)
# ────────────────────────────────────────────────────────────────
from collections import deque
from typing import List, Optional
from torch_geometric.data import Data


MAX_PORTS_TRAIN = 15  



def bfs_shortest_path(adj_list: List[List[int]],
                      start: int, end: int) -> Optional[List[int]]:
    """장애물 무시, 최단 거리 경로만 찾는 기본 BFS (Gate reset 용)."""
    if start == end:
        return [start]
    q = deque([start])
    parent = {start: None}
    while q:
        cur = q.popleft()
        if cur == end:
            break
        for nxt in adj_list[cur]:
            if nxt not in parent:
                parent[nxt] = cur
                q.append(nxt)
    else:                       # 도착 실패
        return None

    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return path[::-1]


def bfs_clear_path(adj_list: List[List[int]],
                   start: int, end: int,
                   node_status: List[int]) -> Optional[List[int]]:
    """막힌 슬롯(-1 아님)을 피해서 통로를 찾는 BFS (실제 이동 용)."""
    if start == end:
        return [start]
    q = deque([start])
    parent = {start: None}
    while q:
        cur = q.popleft()
        if cur == end:
            break
        for nxt in adj_list[cur]:
            if nxt not in parent and (node_status[nxt] == -1 or nxt == end):
                parent[nxt] = cur
                q.append(nxt)
    else:
        return None

    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return path[::-1]


# ────────────────────────────────────────────────────────────────
# 2)  ShipEnv – 훈련 코드 그대로 복사하되, JIT 호출만 교체
# ────────────────────────────────────────────────────────────────


class ShipEnv:
    """[최종 수정] 모든 논리적 오류를 수정한 최종 환경 클래스"""
    def __init__(self, problem_data: dict, max_num_ports: int):
        self.num_nodes = problem_data.get('N', 1)
        self.num_ports = problem_data.get('P', 1)
        self.fixed_cost = float(problem_data['F'])
        self.max_num_ports = max_num_ports
        

        # ── 그래프 정보 ───────────────────────────────────────
        adj_list = [[] for _ in range(self.num_nodes)]
        edge_list_for_tensor = []
        for u, v in problem_data.get('E', []):
            adj_list[u].append(v)
            adj_list[v].append(u)
            edge_list_for_tensor.extend([[u, v], [v, u]])
        self.adj_list = adj_list
        self.edge_index_tensor = torch.tensor(edge_list_for_tensor, dtype=torch.long).t().contiguous()
        
        

        # ── 차량 정보 ────────────────────────────────────────
        self.cars = []
        car_id_counter = 0
        for demand_idx, (demand, quantity) in enumerate(problem_data.get('K', [])):
            origin, dest = demand
            for _ in range(quantity):
                self.cars.append({'id': car_id_counter, 'demand_id': demand_idx, 'origin': origin, 'dest': dest})
                car_id_counter += 1
        self.total_cars = len(self.cars)
        
        # ── 이상적 깊이(항만 0 기준 최단거리) 선계산 ─────────────
        self.ideal_paths = {}
        self.ideal_depths = {}
        for i in range(1, self.num_nodes):
            path = bfs_shortest_path(self.adj_list, 0, i)
            if path:
                self.ideal_paths[i] = list(path)
                self.ideal_depths[i] = len(path) - 1
                
        # ── 경로 캐시 & dirty-set ─────────────────────────────
        self._path_cache: dict[tuple[int, int], list[int]] = {}
        self._dirty_nodes: set[int] = set()
        
        # ── 기타 에피소드 변수 초기화 ─────────────────────────                
        self.relocations_this_episode = 0
        self.reset()

    def reset(self):
        self.current_port = 0
        self.node_status = np.full(self.num_nodes, -1, dtype=np.int64)
        self.car_locations = {}
        self.cars_on_board = set()
        self.temporarily_unloaded_cars = set()
        self.delivered_cars = set()
        self.relocations_this_episode = 0
        return self._get_state()

    # ------------------------------------------------------------------
    # 상태 불변식 검증: 룰 위반 시 즉시 AssertionError
    # ------------------------------------------------------------------
    def _validate_state(self):
        # 1) 집합 간 중복 금지
        assert not (self.cars_on_board & self.temporarily_unloaded_cars)
        assert not (self.cars_on_board & self.delivered_cars)
        assert not (self.temporarily_unloaded_cars & self.delivered_cars)

        # 2) cars_on_board ↔ car_locations ↔ node_status 일치
        assert set(self.car_locations.keys()) == self.cars_on_board
        for cid, slot in self.car_locations.items():
            assert self.node_status[slot] == cid

        # 3) Gate(노드 0)는 항상 비어 있어야 한다
        assert self.node_status[0] == -1

        # 4) current_port 범위 체크
        assert 0 <= self.current_port < self.num_ports
        


    # -------------------------------------------------------
    #  경로 캐시가 적용된 내부 BFS 호출 함수
    # -------------------------------------------------------
    def _get_or_compute_path(self, start: int, end: int, custom_node_status=None):
        """
        start → end 의 최단 “빈칸 경로”를 캐싱 후 반환.
        노드 점유/해제가 일어나면 해당 슬롯을 dirty-set 에 올려
        경로 캐시를 자동 무효화한다.
        """
        key = (start, end)

        # 캐시 HIT + 경로 내부에 dirty 노드가 없으면 바로 사용
        if key in self._path_cache and not (set(self._path_cache[key]) & self._dirty_nodes):
            return self._path_cache[key]

        # 미스 → BFS 수행
        status = self.node_status if custom_node_status is None else custom_node_status
        p = bfs_clear_path(self.adj_list, start, end, status)
        self._path_cache[key] = list(p) if p else []
 
        return self._path_cache[key] if p else None



    def get_legal_actions(self) -> dict:
        """[수정] RELOCATE_INTERNAL의 유효성을 더 엄격하게 검사합니다."""
        info = { 'types': set(), 'cars_to_load': set(), 'cars_to_unload': set(),
                 'cars_to_relocate': set(), 'cars_to_temp_unload': set(), 'cars_to_reload': set(),
                 'empty_slots': {i for i, s in enumerate(self.node_status) if i > 0 and s == -1} }
        for cid in self.cars_on_board:
            car, slot = self.cars[cid], self.car_locations[cid]
            if self._get_or_compute_path(slot, 0):
                if car['dest'] == self.current_port:
                    info['types'].add('UNLOAD_ONE'); info['cars_to_unload'].add(cid)
                else:
                    info['types'].add('UNLOAD_TEMP'); info['cars_to_temp_unload'].add(cid)
                    # ✅ 재배치(RELOCATE_INTERNAL)는 실제로 가능한 슬롯이 있을 때만 추가
                    for empty_slot in info['empty_slots']:
                         if self._get_or_compute_path(slot, empty_slot):
                             info['types'].add('RELOCATE_INTERNAL')
                             info['cars_to_relocate'].add(cid)
                             break
        waiting = {c['id'] for c in self.cars if c['origin'] == self.current_port and c['id'] not in self.cars_on_board and c['id'] not in self.temporarily_unloaded_cars}

        if waiting:                       # 슬롯 결정은 Worker → ShipEnv에 위임
            info['types'].add('LOAD_ONE')
            info['cars_to_load'] = waiting
        if self.temporarily_unloaded_cars:
            info['types'].add('RELOAD_TEMP')
            info['cars_to_reload'] = set(self.temporarily_unloaded_cars)
            
        return info


    def has_real_blockers(self) -> bool:
        """현재 항구에서 내려야 할 차가 통로에 막혀 있는지 정확히 검사"""
        for cid in self.cars_on_board:
            if self.cars[cid]['dest'] == self.current_port:
                slot = self.car_locations[cid]
                if self._get_or_compute_path(slot, 0) is None:
                    return True
        return False
    
    
    def _get_state(self):
        """[수정] mono_scores 계산 시, 모든 대기 차량의 평균을 고려합니다."""
        N = self.num_nodes
        occupied_slots = [i for i in range(1, N) if self.node_status[i] != -1]
        empty_slots = {i for i in range(1, N) if self.node_status[i] == -1}
        blocking_counts = {i: sum(1 for n in self.ideal_paths.get(i, [])[1:] if self.node_status[n] != -1) for i in occupied_slots}
        
        node_features = np.zeros((N, 6), dtype=np.float32)
        for i in range(1, N):
            if i in occupied_slots:
                cid = self.node_status[i]
                node_features[i] = [1.0, float(self.cars[cid]['dest'] - self.current_port), float(blocking_counts.get(i, 0)), 1.0 if self.cars[cid]['dest'] != self.current_port else 0.0, 0.0, 0.0]

        waiting_cars = [c for c in self.cars if c['origin'] == self.current_port and c['id'] not in self.cars_on_board and c['id'] not in self.temporarily_unloaded_cars]
        if waiting_cars:
            for i in empty_slots:
                avg_violation = 0
                for car_to_load in waiting_cars:
                    violation = 0
                    new_depth = self.ideal_depths.get(i, float('inf'))
                    for oc_id in self.cars_on_board:
                        oc_dest, oc_depth = self.cars[oc_id]['dest'], self.ideal_depths.get(self.car_locations[oc_id], 0)
                        if oc_dest < car_to_load['dest'] and oc_depth > new_depth: violation += (oc_depth - new_depth)
                        if oc_dest > car_to_load['dest'] and oc_depth < new_depth: violation += (new_depth - oc_depth)
                    avg_violation += violation
                node_features[i, 4] = min(1.0, (avg_violation / len(waiting_cars)) / (N / 2)) if waiting_cars else 0.0

        waiting_dest_counts = [0.0] * MAX_PORTS_TRAIN
        if self.max_num_ports < MAX_PORTS_TRAIN:
            waiting_dest_counts[self.max_num_ports:] = [0.0] * (MAX_PORTS_TRAIN - self.max_num_ports)
            
            
        for c in waiting_cars:
            if c['dest'] < MAX_PORTS_TRAIN:
                waiting_dest_counts[c['dest']] += 1.0
                
        global_features = [float(self.current_port) / self.num_ports, float(len(occupied_slots)) / (N-1), float(len(waiting_cars)) / max(1, self.total_cars)] + waiting_dest_counts
        return Data(x=torch.from_numpy(node_features), edge_index=self.edge_index_tensor, global_features=torch.tensor([global_features], dtype=torch.float))

    # -------------------------------------------------------
    #  슬롯 선택 휴리스틱 (아래 “다목적 점수식” 적용 버전)
    # -------------------------------------------------------
    def _find_best_slot_for_car(self, cid):
        dest  = self.cars[cid]['dest']
        empties = [i for i,s in enumerate(self.node_status) if i>0 and s==-1]
        best = -1; best_depth = -1
        for slot in empties:
            if not self._get_or_compute_path(0, slot):
                continue
            depth = self.ideal_depths.get(slot, 0)
            # dest 큰 ↔ depth 큰
            if depth > best_depth:
                best_depth, best = depth, slot
        return best


    # -------------------------------------------------------
    #  step – 슬롯 변동 시 dirty 노드 기록 & 스텝 끝에 clear
    # -------------------------------------------------------
    def step(self, action: tuple[str, int, int]):
        """
        action = (type, cid, slot) , slot == -1 이면 내부에서 무시
        모든 분기에서 slot 변동 시 self._dirty_nodes.update({...})
        """
        act_type, cid, slot = action
        FAILURE_COST = self.fixed_cost * 1.5
        cost, info, done = 0.0, {'result_code': 'SUCCESS'}, False

        if act_type == 'LOAD_ONE':
            path = self._get_or_compute_path(0, slot)
            cond = (slot > 0 and self.node_status[slot] == -1 and
                    cid in {c['id'] for c in self.cars if c['origin'] == self.current_port} and
                    path)
            if not cond:
                cost = FAILURE_COST
            else:
                self.node_status[slot] = cid
                self.car_locations[cid] = slot
                self.cars_on_board.add(cid)
                self.temporarily_unloaded_cars.discard(cid)
                cost = self.fixed_cost + (len(path) - 1)
                self._dirty_nodes.update({slot})

        elif act_type == 'UNLOAD_ONE':
            cond = (cid in self.cars_on_board and
                    self.cars[cid]['dest'] == self.current_port)
            if not cond:
                cost = FAILURE_COST
            else:
                src = self.car_locations[cid]
                path = self._get_or_compute_path(src, 0)
                if not path:
                    cost = FAILURE_COST
                else:
                    self.node_status[src] = -1
                    del self.car_locations[cid]
                    self.cars_on_board.remove(cid)
                    self.delivered_cars.add(cid)
                    cost = self.fixed_cost + (len(path) - 1)
                    self._dirty_nodes.update({src})

        elif act_type == 'RELOCATE_INTERNAL':
            cond = (cid in self.cars_on_board and slot > 0 and
                    self.node_status[slot] == -1)
            if not cond:
                cost = FAILURE_COST
            else:
                src = self.car_locations[cid]
                path = self._get_or_compute_path(src, slot)
                if not path:
                    cost = FAILURE_COST
                else:
                    self.node_status[src]  = -1
                    self.node_status[slot] = cid
                    self.car_locations[cid] = slot
                    cost = self.fixed_cost + (len(path) - 1)
                    self.relocations_this_episode += 1
                    self._dirty_nodes.update({src, slot})

        elif act_type == 'UNLOAD_TEMP':
            cond = (cid in self.cars_on_board and
                    self.cars[cid]['dest'] != self.current_port)
            if not cond:
                cost = FAILURE_COST
            else:
                src = self.car_locations[cid]
                path = self._get_or_compute_path(src, 0)
                if not path:
                    cost = FAILURE_COST
                else:
                    self.node_status[src] = -1
                    del self.car_locations[cid]
                    self.cars_on_board.remove(cid)
                    self.temporarily_unloaded_cars.add(cid)
                    cost = self.fixed_cost + (len(path) - 1)
                    self._dirty_nodes.update({src})

        elif act_type == 'RELOAD_TEMP':
            cond = (cid in self.temporarily_unloaded_cars and slot > 0 and
                    self.node_status[slot] == -1)
            if not cond:
                cost = FAILURE_COST
            else:
                path = self._get_or_compute_path(0, slot)
                if not path:
                    cost = FAILURE_COST
                else:
                    self.node_status[slot] = cid
                    self.car_locations[cid] = slot
                    self.cars_on_board.add(cid)
                    self.temporarily_unloaded_cars.remove(cid)
                    cost = self.fixed_cost + (len(path) - 1)
                    self._dirty_nodes.update({slot})

        else:
            cost = FAILURE_COST
            info['result_code'] = 'FAIL_INVALID_ACTION_TYPE'

        info['cost'] = cost
        # ────────────────────────────────────────────────────
        self._dirty_nodes.clear()          # 스텝 끝 – 캐시 경로 검증 완료
        self._validate_state()             # ← 새로 추가, 상태 검증
        
        
        # step 함수 맨 끝
        stuck = {cid for cid in self.temporarily_unloaded_cars
                if not any(self._get_or_compute_path(0, sl)
                            for sl in range(1, self.num_nodes)
                            if self.node_status[sl] == -1)}
    
        
        return self._get_state(), 0.0, cost, done, info
    


# ────────────────────────────────────────────────────────────────
# 3)  제출 편의를 위한 최소 래퍼 (선택)
# ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json, os, sys
    if len(sys.argv) != 2:
        print("Usage: python env.py <problem.json>")
        sys.exit(0)

    prob_path = sys.argv[1]
    with open(prob_path, "r", encoding="utf-8") as f:
        prob = json.load(f)

    env = ShipEnv(prob, max_num_ports=prob.get("P", 1))
    s0 = env.reset()
    print("Environment initialised. Example state:", s0)
