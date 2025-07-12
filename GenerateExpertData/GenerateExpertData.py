# ==============================================================================
# v14 HRL 에이전트를 위한 최종 전문가 데이터 생성 스크립트 (v2 - 리포트 기능 추가)
#
# - v14 코드와 완벽한 환경(ShipEnv) 호환성 보장
# - 데이터 생성 속도 최적화를 위해 _get_state() 계산 로직 간소화
# - 멀티프로세싱을 활용한 병렬 생성
# - tqdm을 이용한 실시간 진행률 표시 및 최종 성능 리포트 기능 추가
# ==============================================================================

import os
import json
import pickle
import logging
import sys
import random
import time
from collections import defaultdict
import multiprocessing as mp
from itertools import product
from tqdm import tqdm # [개선] 진행률 표시를 위해 tqdm 추가

import torch
import numpy as np
import numba
from numba.typed import List as NumbaList
from torch_geometric.data import Data

# ------------------------------------------------------------------------------
# 섹션 1: 기본 설정 및 로거 (이전과 동일)
# ------------------------------------------------------------------------------
def setup_logger():
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in root_logger.handlers[:]: root_logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)

class Config:
    # ❗️❗️ 사용 전 경로를 수정하세요 ❗️❗️
    PROBLEM_DIR = './Exercise_Problems'
    OUT_DIR = './expert_data'
    NODE_FEATURE_DIM = 6

# ------------------------------------------------------------------------------
# 섹션 2: 경로 탐색 유틸리티 (이전과 동일)
# ------------------------------------------------------------------------------
@numba.jit(nopython=True)
def get_shortest_path(adj_list, start: int, end: int, num_nodes: int):
    if start == end:
        path = NumbaList.empty_list(numba.types.int64); path.append(start)
        return path
    parents = np.full(num_nodes, -1, dtype=np.int64)
    visited = np.zeros(num_nodes, dtype=np.bool_)
    queue = NumbaList.empty_list(numba.types.int64); queue.append(start)
    visited[start], head, path_found = True, 0, False
    while head < len(queue):
        current = queue[head]; head += 1
        if current == end: path_found = True; break
        for neighbor in adj_list[current]:
            if not visited[neighbor]:
                visited[neighbor], parents[neighbor] = True, current
                queue.append(neighbor)
    if not path_found: return None
    path = NumbaList.empty_list(numba.types.int64); curr = end
    while curr != -1: path.append(curr); curr = parents[curr]
    return path[::-1]

@numba.jit(nopython=True)
def find_clear_path_bfs(adj_list, start, end, num_nodes, node_status):
    if start == end:
        path = NumbaList.empty_list(numba.types.int64); path.append(start)
        return path
    parents = np.full(num_nodes, -1, dtype=np.int64)
    visited = np.zeros(num_nodes, dtype=np.bool_)
    queue = NumbaList.empty_list(numba.types.int64); queue.append(start)
    visited[start], head, path_found = True, 0, False
    while head < len(queue):
        current = queue[head]; head += 1
        if current == end: path_found = True; break
        neighbors_shuffled = np.random.permutation(np.asarray(adj_list[current]))
        for neighbor in neighbors_shuffled:
            if not visited[neighbor] and (node_status[neighbor] == -1 or neighbor == end):
                visited[neighbor], parents[neighbor] = True, current
                queue.append(neighbor)
    if not path_found: return None
    path = NumbaList.empty_list(numba.types.int64); curr = end
    while curr != -1: path.append(curr); curr = parents[curr]
    return path[::-1]

# ------------------------------------------------------------------------------
# 섹션 3: ShipEnv 클래스 (이전과 동일)
# ------------------------------------------------------------------------------
# ==============================================================================
# 섹션 3: ShipEnv 클래스 (SyntaxError 수정된 최종 버전)
# ==============================================================================
class ShipEnv:
    """v14 에이전트와 완벽히 호환되는 환경 클래스"""
    def __init__(self, problem_data: dict, max_num_ports: int):
        self.num_nodes = problem_data.get('N', 1)
        self.num_ports = problem_data.get('P', 1)
        self.fixed_cost = float(problem_data['F'])
        self.max_num_ports = max_num_ports

        adj_list = [NumbaList.empty_list(numba.types.int64) for _ in range(self.num_nodes)]
        edge_list_for_tensor = []
        for u, v in problem_data.get('E', []):
            adj_list[u].append(v)
            adj_list[v].append(u)
            edge_list_for_tensor.extend([[u, v], [v, u]])
        self.adj_list = adj_list
        self.edge_index_tensor = torch.tensor(edge_list_for_tensor, dtype=torch.long).t().contiguous()

        self.cars = []
        car_id_counter = 0
        for demand_idx, (demand, quantity) in enumerate(problem_data.get('K', [])):
            origin, dest = demand
            for _ in range(quantity):
                self.cars.append({'id': car_id_counter, 'demand_id': demand_idx, 'origin': origin, 'dest': dest})
                car_id_counter += 1
        self.total_cars = len(self.cars)

        self.ideal_paths = {}
        self.ideal_depths = {}
        for i in range(1, self.num_nodes):
            path = get_shortest_path(self.adj_list, 0, i, self.num_nodes)
            if path:
                self.ideal_paths[i] = list(path)
                self.ideal_depths[i] = len(path) - 1
        self.reset()

    def reset(self):
        self.current_port = 0
        self.node_status = np.full(self.num_nodes, -1, dtype=np.int64)
        self.car_locations = {}
        self.cars_on_board = set()
        self.temporarily_unloaded_cars = set()
        self.delivered_cars = set()
        return self._get_state()

    def _get_or_compute_path(self, start: int, end: int):
        return find_clear_path_bfs(self.adj_list, start, end, self.num_nodes, self.node_status)

    def _get_state(self):
        """🚀 속도 최적화 버전 (이전과 동일) 🚀"""
        node_features = np.zeros((self.num_nodes, Config.NODE_FEATURE_DIM), dtype=np.float32)
        for i in range(1, self.num_nodes):
            car_id = self.node_status[i]
            if car_id != -1:
                car = self.cars[car_id]
                dest_diff = float(car['dest'] - self.current_port)
                is_relocatable = 1.0 if car['dest'] != self.current_port else 0.0
                node_features[i] = [1.0, dest_diff, 0.0, is_relocatable, 0.0, 0.0]

        waiting_cars = [c for c in self.cars if c['origin'] == self.current_port and c['id'] not in self.cars_on_board and c['id'] not in self.temporarily_unloaded_cars]
        waiting_dest_counts = [0.0] * self.max_num_ports
        for c in waiting_cars:
            if c['dest'] < self.max_num_ports:
                waiting_dest_counts[c['dest']] += 1.0
        global_features = [
            float(self.current_port) / self.num_ports,
            float(len(self.cars_on_board)) / max(1, self.num_nodes - 1),
            float(len(waiting_cars)) / max(1, self.total_cars)
        ] + waiting_dest_counts

        return Data(x=torch.from_numpy(node_features),
                    edge_index=self.edge_index_tensor,
                    global_features=torch.tensor([global_features], dtype=torch.float))

    def step(self, action: tuple):
        """[수정] SyntaxError를 해결하기 위해 모든 동작을 한 줄씩 분리"""
        act_type, cid, slot = action

        if act_type == 'LOAD_ONE':
            self.node_status[slot] = cid
            self.car_locations[cid] = slot
            self.cars_on_board.add(cid)
            self.temporarily_unloaded_cars.discard(cid) # discard는 해당 원소가 없어도 에러 발생 안함

        elif act_type == 'UNLOAD_ONE':
            if cid in self.car_locations: # 하역 시 차량이 실제로 있는지 확인
                slot_idx = self.car_locations.pop(cid)
                self.node_status[slot_idx] = -1
                self.cars_on_board.remove(cid)
                self.delivered_cars.add(cid)

        elif act_type == 'UNLOAD_TEMP':
            if cid in self.car_locations:
                slot_idx = self.car_locations.pop(cid)
                self.node_status[slot_idx] = -1
                self.cars_on_board.remove(cid)
                self.temporarily_unloaded_cars.add(cid)

        elif act_type == 'RELOAD_TEMP':
            self.node_status[slot] = cid
            self.car_locations[cid] = slot
            self.cars_on_board.add(cid)
            self.temporarily_unloaded_cars.remove(cid)

        done = len(self.delivered_cars) == self.total_cars
        return self._get_state(), done

    def _find_spot(self, cid_to_load: int) -> int:
        car_dest = self.cars[cid_to_load]['dest']
        best_spot, min_blocks, max_depth = -1, float('inf'), -1
        available_spots = [i for i, s in enumerate(self.node_status) if s == -1 and i > 0]
        random.shuffle(available_spots)
        for spot in available_spots:
            if not self._get_or_compute_path(0, spot):
                continue
            num_blocks = 0
            for other_cid in self.cars_on_board:
                if self.cars[other_cid]['dest'] < car_dest:
                    other_path = self.ideal_paths.get(self.car_locations.get(other_cid))
                    if other_path and spot in other_path:
                        num_blocks += 10
            current_depth = self.ideal_depths.get(spot, 0)
            if num_blocks < min_blocks or (num_blocks == min_blocks and current_depth > max_depth):
                min_blocks, max_depth, best_spot = num_blocks, current_depth, spot
        return best_spot

# ------------------------------------------------------------------------------
# 섹션 4: 전문가 행동 결정 및 데이터 생성 (이전과 동일)
# ------------------------------------------------------------------------------
def run_heuristic_solver(prob_path, out_path, max_ports, max_steps=3000):
    with open(prob_path) as f: prob = json.load(f)
    env = ShipEnv(prob, max_ports)
    state, trajectory, done, step = env.reset(), [], False, 0
    while env.current_port < env.num_ports and not done and step < max_steps:
        acted_in_port = True
        while acted_in_port and not done and step < max_steps:
            acted_in_port, action, current_state = False, None, env._get_state()
            cars_to_unload = [c for c in env.cars if c['id'] in env.cars_on_board and c['dest'] == env.current_port]
            if cars_to_unload:
                for car in sorted(cars_to_unload, key=lambda c: env.ideal_depths.get(env.car_locations.get(c['id'], 0), 0)):
                    if env.car_locations.get(car['id']) is not None and env._get_or_compute_path(env.car_locations[car['id']], 0): action = ('UNLOAD_ONE', car['id'], 0); break
            if not action and cars_to_unload:
                car_to_unload = sorted(cars_to_unload, key=lambda c: env.ideal_depths.get(env.car_locations.get(c['id'], 0), 0))[0]
                if env.car_locations.get(car_to_unload['id']) is not None and env._get_or_compute_path(env.car_locations[car_to_unload['id']], 0) is None:
                    for cid_on_board in env.cars_on_board:
                        if env.cars[cid_on_board]['dest'] != env.current_port: action = ('UNLOAD_TEMP', cid_on_board, 0); break
            if not action and env.temporarily_unloaded_cars:
                for car_id in sorted(list(env.temporarily_unloaded_cars), key=lambda cid: env.cars[cid]['dest'], reverse=True):
                    target_slot = env._find_spot(car_id)
                    if target_slot != -1: action = ('RELOAD_TEMP', car_id, target_slot); break
            if not action:
                cars_to_load = [c for c in env.cars if c['origin'] == env.current_port and c['id'] not in env.cars_on_board and c['id'] not in env.temporarily_unloaded_cars]
                if cars_to_load:
                    for car in sorted(cars_to_load, key=lambda c: c['dest'], reverse=True):
                        target_slot = env._find_spot(car['id'])
                        if target_slot != -1: action = ('LOAD_ONE', car['id'], target_slot); break
            if action:
                trajectory.append((current_state, action)); state, done = env.step(action); step += 1; acted_in_port = True
        if not done: env.current_port += 1
    success = len(env.delivered_cars) == env.total_cars
    meta_info = Data(meta={'delivered': len(env.delivered_cars), 'total': env.total_cars})
    trajectory.append((meta_info, None))
    with open(out_path, 'wb') as f: pickle.dump(trajectory, f)
    # [개선] job 함수에 결과를 반환하기 위해 success, step 등을 리턴
    return success, len(trajectory) - 1, env.total_cars

# ------------------------------------------------------------------------------
# 섹션 5: 메인 실행부 (리포트 기능 추가)
# ------------------------------------------------------------------------------
def _job(args):
    prob_path, max_p, trial, out_dir, seed = args
    random.seed(seed); np.random.seed(seed)
    pid = os.path.basename(prob_path).replace('.json', '')
    out_path = os.path.join(out_dir, f'expert_v14_final_{pid}_T{trial:02d}.pkl')
    try:
        # [개선] run_heuristic_solver로부터 성능 지표를 받음
        success, steps, total_cars = run_heuristic_solver(prob_path, out_path, max_p)
        return (os.path.basename(prob_path), success, steps, total_cars)
    except Exception as e:
        logging.error(f"Error processing {prob_path}: {e}")
        return (os.path.basename(prob_path), False, -1, -1)
def main():
    """메인 실행 함수"""
    setup_logger()
    config = Config()
    
    # --- 생성 파라미터 ---
    N_TRAJ_PER_PROBLEM = 3
    N_WORKERS = max(1, mp.cpu_count() - 2)
    RANDOM_SEED = 42
    # ---------------------

    os.makedirs(config.OUT_DIR, exist_ok=True)
    try:
        problem_files = [os.path.join(config.PROBLEM_DIR, f) for f in sorted(os.listdir(config.PROBLEM_DIR)) if f.endswith('.json')]
        if not problem_files: logging.error(f"❌ No *.json files found in {config.PROBLEM_DIR}"); return
        max_ports = max(json.load(open(p))['P'] for p in problem_files)
    except FileNotFoundError:
        logging.error(f"❌ Problem directory not found: {config.PROBLEM_DIR}\nPlease update the 'PROBLEM_DIR' path in the Config class."); return
    logging.info(f"🛠️  Generating {N_TRAJ_PER_PROBLEM} trajectories for each of {len(problem_files)} problems...")
    logging.info(f"Using {N_WORKERS} worker processes. Output directory: {config.OUT_DIR}")
    jobs = [(p, max_ports, t, config.OUT_DIR, RANDOM_SEED + i) for i, (p, t) in enumerate(product(problem_files, range(N_TRAJ_PER_PROBLEM)))]
    
    results = []
    with mp.Pool(processes=N_WORKERS) as pool:
        for result in tqdm(pool.imap_unordered(_job, jobs), total=len(jobs), desc="Generating Data"):
            if result:
                results.append(result)
    
    # [개선] 문제별 상세 성능을 계산하고 출력하는 리포트
    logging.info("🎉 All expert trajectories generated successfully.")
    print("\n" + "="*80)
    print(" " * 25 + "PERFORMANCE REPORT (by Problem)")
    print("="*80)

    if results:
        # 문제 이름별로 결과 그룹화
        problem_stats = defaultdict(lambda: {'success': 0, 'failure': 0, 'steps': []})
        for prob_name, success, steps, total_cars in results:
            if success:
                problem_stats[prob_name]['success'] += 1
                problem_stats[prob_name]['steps'].append(steps)
            else:
                problem_stats[prob_name]['failure'] += 1

        # 헤더 출력
        print(f"{'Problem':<28} {'Success Rate':<18} {'Avg. Steps':<15} {'Success':<10} {'Failure':<10}")
        print("-"*80)

        # 각 문제별 통계 출력
        total_success = 0
        total_failure = 0
        for prob_name in sorted(problem_stats.keys()):
            stats = problem_stats[prob_name]
            s_count = stats['success']
            f_count = stats['failure']
            total = s_count + f_count
            
            rate = (s_count / total) * 100 if total > 0 else 0
            avg_steps = np.mean(stats['steps']) if stats['steps'] else 0
            
            total_success += s_count
            total_failure += f_count
            
            print(f"{prob_name:<28} {rate:6.2f}%              {avg_steps:<15.2f} {s_count:<10} {f_count:<10}")

        # 전체 통계 출력
        print("-"*80)
        overall_total = total_success + total_failure
        overall_rate = (total_success / overall_total) * 100 if overall_total > 0 else 0
        print(f"Overall Success Rate: {overall_rate:.2f}% ({total_success}/{overall_total})")

    else:
        print("No results to report.")
    print("="*80)

if __name__ == '__main__':
    mp.set_start_method("spawn", force=True)
    main()
