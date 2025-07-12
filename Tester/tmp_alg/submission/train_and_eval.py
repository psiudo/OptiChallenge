########## v15 : HRL 트랜스포머 GNN ##########


# ==============================================================================
# 섹션 1: 설정 및 기본 유틸리티 (기존과 동일)
# ==============================================================================
import json
import torch.optim as optim
import collections
import random
import os
import torch
import logging
from torch_geometric.data import Data
import pickle
from torch_geometric.utils import to_dense_batch
import logging
import sys
from tqdm import tqdm
import torch.nn as nn
import numpy as np
from collections import defaultdict, deque
import multiprocessing as mp
import random
import time, collections, torch
from torch.utils.tensorboard import SummaryWriter
import numba
from numba.core import types
from numba.typed import List
import time, collections
from torch.utils.tensorboard import SummaryWriter
import time, collections
from torch.utils.tensorboard import SummaryWriter
import heapq, numba, numpy as np
from numba.typed import List
from torch_geometric.nn import AttentionalAggregation, global_mean_pool, GlobalAttention
import torch.nn.functional as F
from torch.distributions import Categorical
from torch_geometric.data import Batch
from typing import Optional
import torch
import glob
torch.autograd.set_detect_anomaly(True)

############################### CONFIG ##################################
class Config:
    """학습과 관련된 모든 하이퍼파라미터와 설정을 관리하는 클래스"""

    # --- 경로 설정 ---
    DRIVE_PROJECT_ROOT = 'C:/Users/SSAFY/Desktop/OptiChallenge'
    PROBLEM_DIR  = os.path.join(DRIVE_PROJECT_ROOT, 'Exercise_Problems')
    LOG_DIR      = os.path.join(DRIVE_PROJECT_ROOT, 'v14_logs_refactored')
    MODEL_DIR    = os.path.join(DRIVE_PROJECT_ROOT, 'v14_models_refactored')

    # 💡 새 expert pkl  ‘expert_probX_TYY.pkl’ 형식으로 있다고 가정
    EXPERT_DIR   = os.path.join(DRIVE_PROJECT_ROOT, "expert_data")
    EXPERT_GLOB = "expert_v14_final_prob*.pkl"
    MAX_EXPERT_SAMPLES = 40_000


    # ==================================================================
    # ✅ 모델 가중치 로드 설정 (이 부분을 추가하세요)
    # ==================================================================
    # 특정 스텝의 모델을 불러오려면 아래 숫자를 해당 스텝으로 변경 (예: 600)
    # 처음부터 학습하려면 None 으로 설정하세요.
    LOAD_MODEL_STEP = None

    # 불러올 모델이 저장된 디렉토리 (일반적으로 저장 디렉토리와 동일)
    MODEL_TO_LOAD_DIR = os.path.join(DRIVE_PROJECT_ROOT, 'v14_models_refactored')
    # ==================================================================


    @property
    def EXPERT_DATA_PATHS(self):
        paths = sorted(glob.glob(os.path.join(self.EXPERT_DIR, self.EXPERT_GLOB)))
        if not paths:
            logging.warning(f"[Config] No expert pkl found under {self.EXPERT_DIR}")
        return paths

    ################# --- 학습 제어 --- ####################
    TOTAL_MANAGER_STEPS = 200_000       # Manager 에이전트의 총 학습 스텝
    CURRICULUM_STEPS = 10              # 전문가 정책을 모방하는 커리큘럼 학습 스텝 수
    PRINT_INTERVAL_MANAGER_STEPS = 100   # 학습 중 로그 출력 간격 (Manager 스텝 기준)
    EVAL_INTERVAL_MANAGER_STEPS = 600  # 모델 평가 및 저장 간격 (Manager 스텝 기준)
    EVAL_EPISODES = 10                  # 평가 시 실행할 에피소드 수
    CURRICULUM_TRANSITION_STEP = 20000  # 💡 [추가] 문제 난이도 커리큘럼 전환 시점
    # ALPHA_MOVE_DIST  = 1.0      # 거리 1칸당 변동비
    # BETA_RELOC_COST  = 50.0     # 재배치(route 2개) 고정 패널티
    SHAPING_REWARD_WEIGHT = 30
    FORCED_FAIL_PENALTY = 200.0     # 강제종료 패널티


    FAIL_PENALTY = 150            # 실패 시 매니저 패널티
    EPISODE_SUCCESS_BONUS = 1000.0       # 에피소드 완전 성공 보너스
    EPISODE_FAIL_PENALTY   = 10.0        # 에피소드 실패 차량당 패널티
    max_same_streak = 10            # 에피소드 트래커에 나오는 것

    ################# --- 모방 학습(Worker) --- ####################
    IMITATION_LEARNING_EPOCHS = 0      # Worker 모방 학습 에폭 수
    IMITATION_LR = 1e-4                 # Worker 모방 학습 Learning Rate
    IMITATION_BATCH_SIZE = 512          # Worker 모방 학습 배치 크기


    ################# --- 매니저(Manager agent) 설정 --- ####################
    MANAGER_STATE_DIM = 12              # Manager 상태 벡터의 차원
    MANAGER_ACTION_DIM = 4              # Manager 행동의 가짓수
    MANAGER_LR = 3e-4                   # Manager Learning Rate
    MANAGER_GAMMA = 0.995               # Manager 할인율 (Gamma)
    MANAGER_ENTROPY_COEF = 0.05         # Manager 엔트로피 보너스 계수 (탐험 장려)
    MANAGER_NUM_STEPS_PER_UPDATE = 256  # Manager 업데이트를 위한 데이터 수집 스텝
    MANAGER_GOAL_COOLDOWN = 2          # 실패한 목표 쿨다운 스텝 수
    MAX_EVAL_MANAGER_STEPS = 150        # EVALUATION 시 매니저가 할 수 있는 최대 스텝 수


    # [신규] 보상 체계 하이퍼파라미터
    REPEAT_PENALTY = -1                 # 같은 행동 반복 페널티
    STEP_PENALTY_WEIGHT = 0.005         # Worker 스텝당 시간 페널티 가중치
    NO_PROGRESS_PENALTY = -2.0          # Worker가 진척 없이 종료 시 페널티
    NO_PROGRESS_LIMIT = 50              # Worker 진척 판정 한도
    TIMEOUT_PENALTY = -10.0

    ################# --- Worker 에이전트 설정 --- #################
    WORKER_LR = 3e-4                    # Worker Learning Rate
    WORKER_GAMMA = 0.95                 # Worker 할인율 (Gamma)
    WORKER_ENTROPY_COEF = 0.1          # Worker 엔트로피 보너스 계수
    WORKER_MAX_STEPS_PER_GOAL = 400     # Manager의 목표 하나당 Worker가 수행할 최대 스텝
    WORKER_NUM_STEPS_PER_UPDATE = 256
    WORKER_COST_SCALE = 0.01            # [v13 최종] Worker 보상 계산 시 비용에 곱해줄 축소 계수
    WORKER_ACTION_DIM = 2
    LIFO_SCORE_WEIGHT = 50.0
    NO_PROGRESS_LIMIT = 150

    ################# --- PPO 알고리즘 공통 설정 --- #################
    PPO_UPDATE_EPOCHS = 4               # 한 번의 업데이트 시 에폭 수
    PPO_NUM_MINIBATCHES = 8             # 미니배치 개수
    PPO_CLIP_COEF = 0.2                 # PPO 클리핑 계수
    PPO_GAE_LAMBDA = 0.95               # GAE(Generalized Advantage Estimation) 람다값
    PPO_VALUE_COEF = 1.0                # 가치 함수 손실(Value Loss) 계수
    PPO_MAX_GRAD_NORM = 0.5             # Gradient Clipping 최대 L2 Norm

    ################# --- 네트워크 구조 설정 --- #################
    NODE_FEATURE_DIM = 6                # [is_occupied, dest_diff, blocking_count, is_relocatable]
    GNN_EMBED_DIM = 128                 # GNN의 기본 임베딩 차원
    GOAL_EMBED_DIM = 16                 # 목표 임베딩 벡터 차원
    # Worker의 GNN 출력을 Manager 상태로 사용 (mean_pool + att_pool)
    # MANAGER_STATE_DIM = GNN_EMBED_DIM * 2

# --- 경로 생성 ---
# 학습 로그와 모델 가중치를 저장할 디렉토리를 생성합니다.
os.makedirs(Config.LOG_DIR, exist_ok=True)
os.makedirs(Config.MODEL_DIR, exist_ok=True)


# =========================================
# ⚡ 셀: EpisodeTracker – 충돌 수정본
# =========================================
class EpisodeTracker:
    def __init__(self, h_env, log_dir, max_same_streak=Config.max_same_streak):
        self.env = h_env
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.tb = SummaryWriter(f"{log_dir}/tracker_{ts}")
        self.eps = 0              # 에피소드 번호
        self.t = 0                # 스텝 카운터
        self.buf = collections.defaultdict(list)
        self.max_same_streak = max_same_streak

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *a, **kw):
        self._flush()
        self.eps += 1
        self.t = 0
        return self.env.reset(*a, **kw)

    def step(self, manager_action_idx, *, greedy_worker=False):
        self.t += 1
        s_next, m_rew, done, info = self.env.step(manager_action_idx, self.t, greedy_worker=greedy_worker)

        # ── 추가 통계 수집
        s_env = self.env.ship_env

        # ✅ for_worker 인자 없이 메소드를 호출합니다.
        legal = s_env.get_legal_actions()

        # _find_best_internal_spot 호출을 제거하고, valid는 legal 그대로 사용
        # legal이 이제 dict를 반환하므로, 길이를 재려면 legal['types']를 사용해야 합니다.
        valid = legal.get('types', [])

        self.buf['legal_cnt'].append(len(valid))
        self.buf['valid_cnt'].append(len(valid))
        self.buf['manager_r'].append(m_rew)
        self.buf['worker_r'].append(info.get('worker_total_reward', 0.0))
        self.buf['cost'].append(info.get('cost', 0.0))
        self.buf['same_streak_break'].append(
            1 if info.get('same_action_streak', 0) >= self.max_same_streak else 0
        )

        if done:
            self._flush()
        return s_next, m_rew, done, info

    def _flush(self):
        if not self.buf:
            return
        avg = lambda k: sum(self.buf[k]) / max(1, len(self.buf[k]))
        e = self.eps
        self.tb.add_scalar("Episode/avg_legal_actions", avg('legal_cnt'), e)
        self.tb.add_scalar("Episode/avg_valid_actions", avg('valid_cnt'), e)
        self.tb.add_scalar("Episode/avg_manager_reward", avg('manager_r'), e)
        self.tb.add_scalar("Episode/avg_worker_reward", avg('worker_r'), e)
        self.tb.add_scalar("Episode/avg_cost", avg('cost'), e)
        self.tb.add_scalar("Episode/same_streak_breaks", sum(self.buf['same_streak_break']), e)
        self.tb.flush()
        self.buf.clear()


def setup_logger():
    """
    다른 라이브러리의 로깅 설정을 모두 초기화하고,
    우리가 원하는 설정으로 강제 적용하는 함수.
    """
    # 루트 로거를 가져옵니다.
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO) # 로그 레벨 설정

    # 루트 로거에 연결된 모든 기존 핸들러(Handler)를 제거합니다. (가장 중요)
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # 우리가 원하는 새로운 핸들러를 생성하여 추가합니다.
    handler = logging.StreamHandler(sys.stdout) # 로그를 콘솔에 출력
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)


@numba.jit(nopython=True)
def get_shortest_path(adj_list, start: int, end: int, num_nodes: int):
    """(reset 전용) 장애물 없이, 이상적인 최단 경로를 찾는 기본 BFS"""
    if start == end:
        path = List.empty_list(types.int64)
        path.append(start)
        return path
    
    parents = np.full(num_nodes, -1, dtype=np.int64)
    visited = np.zeros(num_nodes, dtype=np.bool_)
    
    queue = List.empty_list(types.int64)
    queue.append(start)
    visited[start] = True
    head = 0
    path_found = False

    while head < len(queue):
        current = queue[head]
        head += 1
        if current == end:
            path_found = True
            break
        for neighbor in adj_list[current]:
            if not visited[neighbor]:
                visited[neighbor] = True
                parents[neighbor] = current
                queue.append(neighbor)
    
    if not path_found:
        return None
        
    path = List.empty_list(types.int64)
    curr = end
    while curr != -1:
        path.append(curr)
        curr = parents[curr]
    return path[::-1]

@numba.jit(nopython=True)
def find_clear_path_bfs(adj_list, start, end, num_nodes, node_status):
    """[최종 수정] 이웃 노드 탐색 순서에 무작위성을 추가하여 결정론적 함정을 탈출합니다."""
    if start == end:
        path = List.empty_list(types.int64)
        path.append(start)
        return path

    parents = np.full(num_nodes, -1, dtype=np.int64)
    visited = np.zeros(num_nodes, dtype=np.bool_)

    queue = List.empty_list(types.int64)
    queue.append(start)
    visited[start] = True
    head = 0
    path_found = False

    while head < len(queue):
        current = queue[head]
        head += 1
        if current == end:
            path_found = True
            break

        # ✅ [핵심 수정] 이웃 노드 탐색 순서를 매번 무작위로 섞음
        # numba 환경에서는 np.random.permutation을 사용해야 합니다.
        # 이 한 줄이 결정론적 루프를 방지합니다.
        neighbors_shuffled = np.random.permutation(np.asarray(adj_list[current]))

        for neighbor in neighbors_shuffled:
            if not visited[neighbor] and (node_status[neighbor] == -1 or neighbor == end):
                visited[neighbor] = True
                parents[neighbor] = current
                queue.append(neighbor)

    if not path_found:
        return None

    path = List.empty_list(types.int64)
    curr = end
    while curr != -1:
        path.append(curr)
        curr = parents[curr]
    return path[::-1]


class ShipEnv:
    """[최종 수정] 모든 논리적 오류를 수정한 최종 환경 클래스"""
    def __init__(self, problem_data: dict, max_num_ports: int):
        self.num_nodes = problem_data.get('N', 1)
        self.num_ports = problem_data.get('P', 1)
        self.fixed_cost = float(problem_data['F'])
        self.max_num_ports = max_num_ports
        

        # ── 그래프 정보 ───────────────────────────────────────
        adj_list = [List.empty_list(types.int64) for _ in range(self.num_nodes)]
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
            path = get_shortest_path(self.adj_list, 0, i, self.num_nodes)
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
            # 👉  추가: 캐시된 경로 내부 노드가 지금도 비어 있는지 확인
            for n in self._path_cache[key][1:-1]:        # 출발·도착 제외
                if self.node_status[n] != -1:            # 누가 점유했다면
                    break                                # 검증 실패 → 새로 계산
            else:                                        # for-else: 모두 통과
                return self._path_cache[key]

        # 미스 → BFS 수행
        status = self.node_status if custom_node_status is None else custom_node_status
        p = find_clear_path_bfs(self.adj_list, start, end, self.num_nodes, status)
        self._path_cache[key] = list(p) if p else []
        if p is None and logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug(f"[PATH_FAIL] {start}->{end}  dirty={self._dirty_nodes}")        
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

        if logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug(f"[LEGAL] port={self.current_port}  types={info['types']}  "
                        f"unload={info['cars_to_unload']}")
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

        waiting_dest_counts = [0.0] * self.max_num_ports
        for c in waiting_cars:
            if c['dest'] < self.max_num_ports: waiting_dest_counts[c['dest']] += 1.0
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
        
        if info.get('result_code','').startswith('FAIL') and logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug(f"[FAIL] act={act_type} cid={cid} slot={slot} "
                        f"code={info['result_code']}")
        
        return self._get_state(), 0.0, cost, done, info
    
    
    

# --- PPO 알고리즘을 위한 경험 저장소 ---
class PPOStorage:
    """PPO 학습을 위한 롤아웃(rollout) 데이터를 저장하고 관리하는 클래스."""
    def __init__(self, num_steps: int, action_shape: tuple, device: torch.device, state_shape: tuple = None, manager_action_dim: int = None):
        self.num_steps = num_steps
        self.device = device
        self.step = 0
        self.is_graph_data = (state_shape is None)

        # 1. Decision Transformer를 위한 Return-to-Go 버퍼 (기존과 동일)
        self.returns_to_go = torch.zeros(num_steps, device=device)

        # 데이터 저장 버퍼 초기화
        if self.is_graph_data:
            self.obs = [None] * num_steps
        else:
            self.obs = torch.zeros((num_steps,) + state_shape, device=device)

        if isinstance(action_shape, int): action_shape = (action_shape,)
        self.actions = torch.zeros((num_steps,) + action_shape, device=device, dtype=torch.long)
        self.logprobs = torch.zeros(num_steps, device=device)
        self.rewards = torch.zeros(num_steps, device=device)
        self.dones = torch.zeros(num_steps, device=device)
        self.values = torch.zeros(num_steps, device=device)

        if manager_action_dim:
            self.masks = torch.zeros((num_steps, manager_action_dim), device=device)
        else:
            self.masks = None

    def reset(self):
        self.returns_to_go.zero_() # 리셋 시 함께 초기화
        self.step = 0

    def add(self, obs, action, logprob, reward, done, value, mask=None):
        if self.step >= self.num_steps:
            return
        if self.is_graph_data:
            self.obs[self.step] = obs
        else:
            self.obs[self.step].copy_(torch.as_tensor(obs, device=self.device))
        self.actions[self.step]  = action
        self.logprobs[self.step] = logprob
        self.rewards[self.step]  = torch.tensor(reward, dtype=torch.float32, device=self.device)
        self.dones[self.step]    = torch.tensor(done, dtype=torch.float32, device=self.device)
        if isinstance(value, torch.Tensor):
            self.values[self.step] = value.detach()
        else:
            self.values[self.step] = torch.tensor(value, dtype=torch.float32, device=self.device)
        if self.masks is not None and mask is not None:
            self.masks[self.step] = mask.detach()
        self.step += 1

    def is_full(self) -> bool:
        return self.step >= self.num_steps

    def compute_returns_and_advantages(self, last_value: torch.Tensor, gamma: float, gae_lambda: float):
        """
        GAE를 사용해 self.returns 와 self.advantages 를 계산하고,
        추가적으로 Decision Transformer를 위한 Return-to-Go를 계산합니다.
        """
        if isinstance(last_value, torch.Tensor) and last_value.numel() == 1:
            last_value = float(last_value.item())

        T = self.step
        if T == 0:
            return # 버퍼가 비어있으면 계산하지 않음

        rewards = self.rewards[:T]
        dones   = self.dones[:T]
        values  = self.values[:T]

        # GAE 계산 (기존 로직과 동일)
        advantages = torch.zeros(T, device=self.device)
        last_gae = 0.0
        for t in reversed(range(T)):
            non_term = 1.0 - dones[t]
            next_val = last_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_val * non_term - values[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            advantages[t] = last_gae

        # Return 및 Advantage 정규화 (기존 로직과 동일)
        self.returns = advantages + values
        adv_mean = advantages.mean()
        adv_std  = advantages.std(unbiased=False) + 1e-8
        self.advantages = (advantages - adv_mean) / adv_std

        # (✅ 수정) 'Return-to-Go' 계산 시 에피소드 종료(done)를 반영
        self.returns_to_go[T-1] = rewards[T-1]
        for t in reversed(range(T - 1)):
            # 만약 현재 스텝에서 에피소드가 끝났다면(dones[t]==1), 다음 스텝의 가치는 0이 됨
            non_term = 1.0 - dones[t]
            self.returns_to_go[t] = rewards[t] + gamma * self.returns_to_go[t+1] * non_term



# ==============================================================================
# 섹션 3: 계층적 환경 Wrapper (리팩토링 버전)
# ==============================================================================
import torch
import torch.nn as nn
from torch_geometric.data import Batch

class HierarchicalEnvWrapper:
    def __init__(self, problem_data: dict, max_num_ports: int,
                worker_agent, config: Config,
                worker_storage: PPOStorage):
            self.problem_data = problem_data
            self.max_num_ports = max_num_ports
            self.worker_agent = worker_agent
            self.worker_storage = worker_storage
            self.config = config
            self.ship_env = ShipEnv(problem_data, max_num_ports)
            
            # ✅ [수정] Manager가 선택할 4가지 고수준 Goal로 교체해야 합니다.
            self.manager_action_map = {
                0: 'PROCESS_LOADS',
                1: 'PROCESS_UNLOADS',
                2: 'CLEAR_BLOCKING',
                3: 'PROCEED_TO_NEXT_PORT',
            }
            
            
            # ✅ [수정] Goal 실행 결과를 추적하기 위한 변수
            self.last_result_code = 'START'
            self.last_manager_action_idx = None
    
            self.failed_sigs = {}          # type: dict[tuple, int]
    
            # [신규] 총 워커 스텝 추적을 위한 변수
            self.episode_total_worker_steps = 0
            # ============================================================
            # ✅ [디버깅 코드 추가 1/2]
            # 최종 평가 기준(supposedly_loaded_demands)을 미리 계산해둡니다.
            # ============================================================
            self.supposedly_loaded_demands_after_ports = {}
            K = self.problem_data.get('K', [])
            P = self.problem_data.get('P', 0)
            for p in range(P):
                demands_onboard = {}
                for k, ((o, d), r) in enumerate(K):
                    if o <= p < d:
                        demands_onboard[k] = r
                self.supposedly_loaded_demands_after_ports[p] = demands_onboard
            # ============================================================
            self.reset()
            
            


    def reset(self, prob_data=None):
        if prob_data is not None:
            self.problem_data = prob_data
            self.ship_env = ShipEnv(self.problem_data, self.max_num_ports)
        else:
            self.ship_env.reset()

        self.steps_on_port             = 0
        self.last_manager_action_idx   = None
        self.last_result_code          = 'START'
        self.episode_total_worker_steps = 0
        self.no_progress_steps = 0
        self.last_delivered    = 0
        
        # 현재 에피소드 상태의 “실패-시그니처” 계산
        state_bytes = self._get_manager_state().cpu().numpy().tobytes()
        self.cur_sig = (
            self.problem_data.get('name', '?'),
            hash(state_bytes)
        )
        
        self._rebuild_audit_table()
        
        return self._get_manager_state()


    def _rebuild_audit_table(self):
        """
        문제( prob_data )가 바뀔 때마다 ‘각 항구가 떠날 때
        실려 있어야 할 demand_id:수량’ 기준표를 다시 만든다.
        """
        self.supposedly_loaded_demands_after_ports = {}
        K = self.problem_data.get('K', [])
        P = self.problem_data.get('P', 0)
        for p in range(P):                      # 모든 항구 p = 0 … P-1
            table = {}
            for k, ((o, d), qty) in enumerate(K):
                if o <= p < d:                  # 이 구간에 있어야 할 demand
                    table[k] = qty
            self.supposedly_loaded_demands_after_ports[p] = table
            
            
    def _get_manager_state(self):
            """
            Manager가 의사결정을 내리는 데 사용하는 상태 벡터를 생성합니다.
            (✅ 명세에 맞게 상태 벡터에 이전 Goal 선택 및 결과 정보를 추가)
            """
            s = self.ship_env
            total_slots = max(1, s.num_nodes - 1)
            num_manager_goals = len(self.manager_action_map) # 4

            # 1. 기본 상태 벡터 (차량/항만 관련 핵심 정보) - 기존과 동일
            state_vector = [
                s.current_port / s.num_ports,
                sum(1 for n in s.node_status[1:] if n == -1) / total_slots,
                len([c for c in s.cars if c['origin'] == s.current_port and c['id'] not in s.cars_on_board]) / s.total_cars if s.total_cars > 0 else 0.0,
                len([c for c in s.cars if c['id'] in s.cars_on_board and c['dest'] == s.current_port]) / s.total_cars if s.total_cars > 0 else 0.0,
                len(s.temporarily_unloaded_cars) / s.total_cars if s.total_cars > 0 else 0.0,
                np.mean([s.cars[cid]['dest'] - s.current_port for cid in s.cars_on_board]) / s.num_ports if s.cars_on_board else 0.0
            ]

            # 2. 이전 스텝의 Goal 선택 정보 (4차원 One-hot 벡터)
            # 예: last_action이 1('PROCESS_UNLOADS')이면 [0, 1, 0, 0]
            last_goal_one_hot = [0.0] * num_manager_goals
            if hasattr(self, 'last_manager_action_idx') and self.last_manager_action_idx is not None:
                if 0 <= self.last_manager_action_idx < num_manager_goals:
                    last_goal_one_hot[self.last_manager_action_idx] = 1.0

            # 3. 이전 스텝의 Goal 성공 여부 정보 (2차원 벡터)
            # 예: 성공 시 [1, 0], 실패 시 [0, 1]
            was_success = 1.0 if 'SUCCESS' in self.last_result_code else 0.0
            was_fail = 1.0 if 'FAIL' in self.last_result_code else 0.0
            last_goal_success_vec = [was_success, was_fail]

            # 4. 모든 정보를 결합하여 최종 상태 벡터 생성
            # 최종 차원: 6 (기본) + 4 (이전 Goal) + 2 (성공여부) = 12차원
            final_state_vector = state_vector + last_goal_one_hot + last_goal_success_vec

            return torch.tensor(final_state_vector, dtype=torch.float)

    def _is_goal_achieved(self, goal_str: str) -> bool:
        s = self.ship_env

        # Helper: "선적 대상" = 포트 대기 차량 + 임시 하역 차량
        has_cars_to_load_at_port = any(
            c['origin'] == s.current_port and c['id'] not in s.cars_on_board and c['id'] not in s.temporarily_unloaded_cars
            for c in s.cars
        )
        has_cars_to_reload = bool(s.temporarily_unloaded_cars)

        # Helper: 하역 대상
        has_cars_to_unload = any(c['dest'] == s.current_port and c['id'] in s.cars_on_board for c in s.cars)

        # Helper: 블로커
        def has_blockers() -> bool:
            cars_needing_unload = [cid for cid in s.cars_on_board if s.cars[cid]['dest'] == s.current_port]
            for cid in cars_needing_unload:
                if s._get_or_compute_path(s.car_locations[cid], 0) is None:
                    return True
            return False

        if goal_str == 'PROCESS_LOADS':
            # ✅ 포트 대기 차량과 임시 하역 차량이 모두 없어야 목표 달성
            return not has_cars_to_load_at_port and not has_cars_to_reload
        elif goal_str == 'PROCESS_UNLOADS':
            return not has_cars_to_unload
        elif goal_str == 'CLEAR_BLOCKING':
            return not has_blockers()
        elif goal_str == 'PROCEED_TO_NEXT_PORT':
            return False
        
        return False
    
    
    def has_real_blockers(self) -> bool:
        """현재 항구에서 하역 대상 차까지 가는 통로가 막힌 차가 있는가?"""
        cars_to_unload = [
            cid for cid in self.cars_on_board
            if self.cars[cid]['dest'] == self.current_port
        ]
        for cid in cars_to_unload:
            if self._get_or_compute_path(self.car_locations[cid], 0) is None:
                return True
        return False
    
    # [!! 주요 변경 !!] 전략적 보상 함수 (LIFO 점수)
    def get_potential(self):
        """LIFO 배치 품질을 정량화하여 즉각적인 피드백을 제공"""
        s = self.ship_env
        
        potential  = len(s.delivered_cars) * 150.0
        potential -= len(s.temporarily_unloaded_cars) * 50.0

        for cid in s.cars_on_board:
            dest_gap   = s.cars[cid]['dest'] - s.current_port
            slot_depth = s.ideal_depths.get(s.car_locations[cid], 1)
            if dest_gap > 0:
                potential += dest_gap * slot_depth * self.config.LIFO_SCORE_WEIGHT
        return potential


    def step(self, manager_action_idx: int, current_global_step: int, *, greedy_worker: bool = False):
        goal_str = self.manager_action_map[manager_action_idx]
        overall_done = False
        
        # 1. 행동 전 '잠재력' 점수 측정
        potential_before = self.get_potential()

        # 실행 결과 변수 초기화
        worker_steps, total_cost, total_worker_reward = 0, 0.0, 0.0
        worker_action_summary = []
        cooldown_expiry_step = None
        manager_reward = 0.0 

        # --- 목표 실행 ---
        if goal_str == 'PROCEED_TO_NEXT_PORT':
            current_port = self.ship_env.current_port

            # 1) 감사 수행
            audit_fail = False
            if current_port in self.supposedly_loaded_demands_after_ports:
                current_onboard_demands = collections.Counter()
                for cid in self.ship_env.cars_on_board:
                    demand_id = self.ship_env.cars[cid]['demand_id']
                    current_onboard_demands[demand_id] += 1

                supposed = self.supposedly_loaded_demands_after_ports[current_port]
                if dict(current_onboard_demands) != supposed:
                    logging.warning("=" * 80)
                    logging.warning(f"[DEBUG AUDIT FAILED] Port {current_port} | "
                                    f"Goal '{goal_str}' finished, BUT INFEASIBLE STATE DETECTED!")
                    logging.warning(f"  - SUPPOSED TO BE (demand_id: count): {supposed}")
                    logging.warning(f"  - ACTUALLY IS   (demand_id: count): {dict(current_onboard_demands)}")
                    logging.warning("=" * 80)
                    audit_fail = True                # 감사 실패 표시

            # 2) 기본 출항 차단 조건
            blocked_load_unload = (
                any((c['origin'] == current_port) and
                    (c['id'] not in self.ship_env.cars_on_board) and
                    (c['id'] not in self.ship_env.temporarily_unloaded_cars)
                    for c in self.ship_env.cars)
                or
                any((c['dest'] == current_port) and
                    (c['id'] in self.ship_env.cars_on_board)
                    for c in self.ship_env.cars)
                or
                self.ship_env.temporarily_unloaded_cars
            )

            # 3) 최종 출항 가능 여부
            can_go = (not audit_fail) and (not blocked_load_unload)

            manager_reward = 5.0 if can_go else -10.0
            if can_go:
                self.ship_env.current_port += 1


        else: # PROCESS_LOADS, PROCESS_UNLOADS, CLEAR_BLOCKING
            was_achieved_before = self._is_goal_achieved(goal_str)
            if not was_achieved_before:
                # Worker 루프 실행
                target_return = torch.tensor([-self.ship_env.fixed_cost * self.config.WORKER_COST_SCALE], device=self.worker_agent.device, dtype=torch.float)
                for i in range(self.config.WORKER_MAX_STEPS_PER_GOAL):
                    if self._is_goal_achieved(goal_str): break
                    current_state_obj = self.ship_env._get_state()
                    legal_actions_info = self.ship_env.get_legal_actions()
                    if not legal_actions_info['types']: break
                    
                    batch_graph = Batch.from_data_list([current_state_obj]).to(self.worker_agent.device)
                    
                    action_tuple, action_tensor, logp, ent, value = self.worker_agent.get_action_and_value(batch_graph, legal_actions_info, target_return, goal_str=goal_str, greedy=greedy_worker)
                    
                    if action_tuple[0] == "FAIL":
                        break
                    
                    # (type,car)  → slot 찾아 3-튜플 완성
                    if action_tuple[0] in ('LOAD_ONE','RELOAD_TEMP','RELOCATE_INTERNAL'):
                        slot = self.ship_env._find_best_slot_for_car(action_tuple[1])
                        if slot == -1:
                            final_result_code = 'FAIL_NO_VALID_SLOT'
                            break
                        full_action = (action_tuple[0], action_tuple[1], slot)
                    else:
                        full_action = (action_tuple[0], action_tuple[1], -1)

                    _, _, move_cost, step_done, _ = self.ship_env.step(full_action)
                    
                    overall_done = step_done
                    worker_reward = -(move_cost * self.config.WORKER_COST_SCALE)
                    self.worker_storage.add(obs=current_state_obj, action=action_tensor.detach(), logprob=logp.detach(), reward=worker_reward, done=overall_done, value=value.detach())
                    if self.worker_storage.is_full():
                        w_loss = self.worker_agent.update(self.worker_storage, returns_to_go=self.worker_storage.returns_to_go)
                        logging.info(f"[Worker Update] π_loss:{w_loss.get('policy_loss',0):.3f}, V_loss:{w_loss.get('value_loss',0):.3f}, ent:{w_loss.get('entropy',0):.3f}")
                        self.worker_storage.reset()
                    worker_action_summary.append(action_tuple[0])
                    worker_steps += 1
                    total_cost += move_cost
                    total_worker_reward += worker_reward
                    target_return -= worker_reward
                    if overall_done: break
                    
            potential_after = self.get_potential()
            manager_reward = (potential_after - potential_before) - (total_cost * self.config.WORKER_COST_SCALE)

        # --- 최종 결과 판정 및 로그 정보 생성 ---
        goal_done = self._is_goal_achieved(goal_str)

        if goal_str == 'PROCEED_TO_NEXT_PORT':
            final_result_code = 'SUCCESS_PROCEED' if manager_reward > 0 else 'FAIL_PROCEED_BLOCKED'

        elif 'was_achieved_before' in locals() and was_achieved_before:
            final_result_code = 'SUCCESS_NO_OP'
            
        elif worker_steps == 0:
            final_result_code = 'FAIL_NO_ACTION_POSSIBLE'
            manager_reward -= 15.0
            cooldown_expiry_step = self.manager_agent.set_goal_cooldown(manager_action_idx, current_global_step)
            
        elif goal_done:
            final_result_code = 'SUCCESS_GOAL_ACHIEVED'
            
        else:
            final_result_code = 'FAIL_WORKER_TIMEOUT' if worker_steps >= self.config.WORKER_MAX_STEPS_PER_GOAL else 'FAIL_GOAL_UNACHIEVED'
            cooldown_expiry_step = self.manager_agent.set_goal_cooldown(manager_action_idx, current_global_step)
            
            
        delivered_now = len(self.ship_env.delivered_cars)
        self.no_progress_steps = getattr(self, "no_progress_steps", 0)
        self.last_delivered    = getattr(self, "last_delivered", delivered_now)
        if delivered_now > self.last_delivered:
            self.no_progress_steps = 0
            self.last_delivered    = delivered_now
        else:
            self.no_progress_steps += 1

        forced_timeout = (self.no_progress_steps >= self.config.NO_PROGRESS_LIMIT)
        is_episode_finished = delivered_now == self.ship_env.total_cars or forced_timeout
        
        if is_episode_finished:
            overall_done = True
            if forced_timeout:
                manager_reward -= self.config.FORCED_FAIL_PENALTY
                # ── 같은 시그니처 실패 횟수 ↑ ──
                self.failed_sigs[self.cur_sig] = self.failed_sigs.get(self.cur_sig, 0) + 1
                
                
        else:
            manager_reward -= (self.ship_env.total_cars - len(self.ship_env.delivered_cars)) * self.config.EPISODE_FAIL_PENALTY

        self.episode_total_worker_steps += worker_steps
        info = {
            'steps': worker_steps, 'goal': goal_str, 'success': goal_done,
            'cost': total_cost, 'worker_total_reward': total_worker_reward,
            'result_code': final_result_code, 'worker_path': worker_action_summary,
            'cooldown_step': cooldown_expiry_step,
            'potential_change': potential_after - potential_before if 'potential_after' in locals() else 0.0
        }
        if overall_done: info['total_worker_steps_in_episode'] = self.episode_total_worker_steps

        self.last_manager_action_idx = manager_action_idx
        self.last_result_code = info['result_code']
        next_state = self._get_manager_state()

        # ✅ 최종 로그 출력 (Worker Path 포함)
        cooldown_log_str = f"Cooldown@{info['cooldown_step']}" if info.get('cooldown_step') else ""
        worker_path_str = " -> ".join(info.get('worker_path', []))
        if len(worker_path_str) > 60:
            worker_path_str = worker_path_str[:57] + "..."

        logging.info(
            f"[HRL-STEP] Goal: {goal_str:<20s} | Result: {info.get('result_code', 'N/A'):<24s} | "
            f"M_Rew: {manager_reward:8.2f} | Pot_Δ: {info.get('potential_change',0):7.2f} | "
            f"W_Steps: {info.get('steps', 0):3d} | W_Cost: {info.get('cost', 0.0):8.1f} | "
            f"Port: {self.ship_env.current_port:2d} | OnBoard: {len(self.ship_env.cars_on_board):3d} | "
            f"Delivered: {len(self.ship_env.delivered_cars):3d}/{self.ship_env.total_cars:3d} | {cooldown_log_str:<15s} "
            f"Worker Path: [{worker_path_str}]"
        )

        return next_state, manager_reward, overall_done, info





# ==============================================================================
# 섹션 4: 에이전트 및 네트워크
# ==============================================================================
############################ --- 신경망 모델 정의 --- ############################
# WorkerNetwork 클래스 전체

class WorkerNetwork(nn.Module):
    """[v15] 행동 공간 재설계가 적용된 Worker 신경망 (슬롯 예측 기능 제거)"""
    def __init__(self, node_feature_size: int, global_feature_size: int, max_cars: int, num_nodes: int, config: Config):
        super().__init__()
        embed_dim = config.GNN_EMBED_DIM
        self.config = config

        # 1) 입력 프로젝션 및 인코딩
        self.node_input_proj = nn.Linear(node_feature_size, embed_dim)
        self.pos_enc = nn.Embedding(num_nodes, embed_dim)

        # 2) Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 4,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

        # 3) 그래프 풀링
        self.att_pool = AttentionalAggregation(
            gate_nn=nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2), nn.ReLU(), nn.Linear(embed_dim // 2, 1)
            )
        )

        # 4) Return-to-Go 임베딩
        self.return_embedding = nn.Linear(1, embed_dim)

        # 5) MLP
        mlp_input_dim = embed_dim * 3 + global_feature_size
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU()
        )

        # 6) 행동 및 가치 출력 헤드
        self.actor_type_head     = nn.Linear(256, 5)
        self.actor_load_head     = nn.Linear(256, max_cars)
        self.actor_unload_head   = nn.Linear(256, max_cars)
        self.actor_relocate_head = nn.Linear(256, max_cars)
        # [!! 주요 변경 !!] 슬롯 예측을 위한 헤드를 완전히 제거합니다.
        self.critic_head         = nn.Linear(256, 1)


    def forward(self, data, target_return: Optional[torch.Tensor] = None):
        if target_return is None:
            device = data.x.device
            target_return = torch.zeros(data.num_graphs, 1, device=device)
        else:
            device = target_return.device

        x, batch = data.x.to(device), data.batch.to(device)

        # 1) ~ 6) 그래프 임베딩 과정 (기존과 동일)
        h = self.node_input_proj(x)
        h_dense, real_nodes_mask = to_dense_batch(h, batch)
        max_num_nodes = h_dense.size(1)
        pos_idx = torch.arange(max_num_nodes, device=device).unsqueeze(0).expand(h_dense.size(0), -1)
        pos_emb = self.pos_enc(pos_idx)
        h_dense = h_dense + pos_emb
        attn_mask = ~real_nodes_mask
        transformer_out = self.transformer_encoder(h_dense, src_key_padding_mask=attn_mask)
        transformer_out_flat = transformer_out[real_nodes_mask]
        graph_mean = global_mean_pool(transformer_out_flat, batch)
        graph_att  = self.att_pool(transformer_out_flat, batch)
        graph_emb  = torch.cat([graph_mean, graph_att], dim=1)

        # 7) Return-to-Go 임베딩
        if target_return.dim() == 1:
            target_return = target_return.unsqueeze(-1)
        rtg_emb = self.return_embedding(target_return)

        # 8) 최종 결합 및 MLP
        combined = torch.cat([graph_emb, data.global_features.to(device), rtg_emb], dim=1)
        feats = self.mlp(combined)

        # 9) 출력 헤드
        type_logits     = self.actor_type_head(feats)
        load_logits     = self.actor_load_head(feats)
        unload_logits   = self.actor_unload_head(feats)
        relocate_logits = self.actor_relocate_head(feats)
        value           = self.critic_head(feats).squeeze(-1)

        # [!! 주요 변경 !!] 반환 값에서 slot_logits를 제거합니다.
        return type_logits, load_logits, unload_logits, relocate_logits, value


class ManagerNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 4, num_layers: int = 2, nhead: int = 4):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_embed = nn.Embedding(action_dim, 32)

        self.input_proj = nn.Linear(state_dim + 32, 128)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=nhead,
            dim_feedforward=256,
            batch_first=True,
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.actor_head = nn.Linear(128, action_dim)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, state: torch.Tensor, prev_action_idx: torch.LongTensor):
        """
        Args:
            state: [B, state_dim]
            prev_action_idx: [B]
        Returns:
            logits: [B, action_dim]
            value:  [B]
        """
        a_emb = self.action_embed(prev_action_idx)            # [B, 32]
        x = torch.cat([state, a_emb], dim=-1)                 # [B, state_dim + 32]
        x = self.input_proj(x).unsqueeze(1)                   # [B, 1, 128]

        encoded = self.encoder(x)                             # [B, 1, 128]
        h = encoded.squeeze(1)                                # [B, 128]

        logits = self.actor_head(h)                           # [B, action_dim]
        value  = self.critic_head(h).squeeze(-1)              # [B]
        return logits, value




# --- 에이전트 클래스 정의 ---
class ManagerAgent:
    """상위 레벨의 목표를 결정하는 Manager 에이전트 (v13-3단계 최종)"""
    def __init__(self, config: Config, device: torch.device, env_wrapper: HierarchicalEnvWrapper):
        self.config = config
        self.device = device
        self.env_wrapper = env_wrapper
        self.action_map = env_wrapper.manager_action_map
        self.type_to_idx = {v: k for k, v in self.env_wrapper.manager_action_map.items()}
        self.idx_to_type = {v: k for k, v in self.type_to_idx.items()}

        self.network = ManagerNetwork(config.MANAGER_STATE_DIM, config.MANAGER_ACTION_DIM).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=config.MANAGER_LR, eps=1e-5)

        self.goal_cooldown_until = {}

    def set_goal_cooldown(self, goal_idx: int, current_step: int):
        expiry_step = current_step + self.config.MANAGER_GOAL_COOLDOWN
        self.goal_cooldown_until[goal_idx] = expiry_step
        return expiry_step


    # ManagerAgent 클래스 내부
    def _build_action_mask(self, current_step: int) -> torch.Tensor:
        mask = torch.zeros(1, self.config.MANAGER_ACTION_DIM, device=self.device)
        S = self.env_wrapper.ship_env

        # ----- (1) 현재 항구 상태 탐색 -----
        has_cars_to_load_at_port = any(
            c['origin'] == S.current_port and
            c['id'] not in S.cars_on_board and
            c['id'] not in S.temporarily_unloaded_cars
            for c in S.cars
        )
        has_cars_to_reload  = bool(S.temporarily_unloaded_cars)
        has_cars_to_unload  = any(
            c['dest'] == S.current_port and c['id'] in S.cars_on_board
            for c in S.cars
        )
        has_blockers        = S.has_real_blockers()          # ← 새 helper

        # ----- (2) 마스킹 규칙 -----
        # A. LOAD (선적)
        if not (has_cars_to_load_at_port or has_cars_to_reload):
            mask[0, self.type_to_idx['PROCESS_LOADS']] = -1e9

        # B. UNLOAD (하역)
        if not has_cars_to_unload:
            mask[0, self.type_to_idx['PROCESS_UNLOADS']] = -1e9

        # C. CLEAR_BLOCKING
        if not has_blockers:
            mask[0, self.type_to_idx['CLEAR_BLOCKING']] = -1e9

        # D. PROCEED (다음 항구)
        if has_cars_to_unload or has_cars_to_load_at_port or has_cars_to_reload:
            mask[0, self.type_to_idx['PROCEED_TO_NEXT_PORT']] = -1e9

        # E. **추가** — Unload > Load 우선순위
        if has_cars_to_unload:
            mask[0, self.type_to_idx['PROCESS_LOADS']] = -1e9   # ← 이미 B에서 잠겼다면 중복 harmless
            
            
        if has_cars_to_unload and not has_blockers:
            # 하역 길이 열림 → LOAD / PROCEED 잠금
            mask[0, self.type_to_idx['PROCESS_LOADS']]        = -1e9
            mask[0, self.type_to_idx['PROCEED_TO_NEXT_PORT']] = -1e9
        
        # F. 쿨다운
        for g, expiry in list(self.goal_cooldown_until.items()):
            if current_step < expiry:
                mask[0, g] = -1e9
            else:
                del self.goal_cooldown_until[g]

        if logging.getLogger().isEnabledFor(logging.DEBUG):
            L = mask[0, self.type_to_idx['PROCESS_LOADS']] == 0
            U = mask[0, self.type_to_idx['PROCESS_UNLOADS']] == 0
            B = mask[0, self.type_to_idx['CLEAR_BLOCKING']] == 0
            P = mask[0, self.type_to_idx['PROCEED_TO_NEXT_PORT']] == 0
            logging.debug(f"[MASK] step={current_step}  L:{L} U:{U} B:{B} P:{P}")
        return mask




    def get_action_and_value(self, state: torch.Tensor,
                             prev_action_idx: torch.LongTensor,
                             current_step: int,
                             greedy: bool = False):
        self.network.eval()
        with torch.no_grad():
            batch_state = state.unsqueeze(0).to(self.device)
            mask = self._build_action_mask(current_step)[0]          # shape [4]
            logits, value = self.network(batch_state, prev_action_idx)

            # 1) 마스킹 적용
            masked_logits = logits[0].clone()                        # clone 필요
            masked_logits[mask < 0] = -float('inf')
            is_all_masked = torch.isneginf(masked_logits).all()
            
            # 2) greedy 모드
            if greedy:
                chosen = random.randrange(self.config.MANAGER_ACTION_DIM) if is_all_masked \
                         else masked_logits.argmax().item()
                self.network.train()
                return torch.tensor(chosen, device=self.device), None, None, None, mask.unsqueeze(0)

            # 3) sampling 모드
            if is_all_masked:
                logging.warning("All manager actions masked at step %d so random fallback executed",
                                current_step)
                type_idx = torch.tensor(random.randrange(self.config.MANAGER_ACTION_DIM),
                                        device=self.device)
                logp = torch.tensor(0.0, device=self.device)
                ent  = torch.tensor(0.0, device=self.device)
                mask = torch.zeros_like(mask) 
            else:
                dist = Categorical(logits=masked_logits)
                type_idx = dist.sample()
                logp = dist.log_prob(type_idx)
                ent  = dist.entropy()

            action_tensor = type_idx.unsqueeze(0)                    # shape [1]

        self.network.train()
        return action_tensor, logp, ent, value[0], mask.unsqueeze(0)
    
    

    def update(self, storage: PPOStorage) -> dict:
        """저장된 경험 데이터를 사용하여 PPO 업데이트를 수행합니다."""
        # 마지막 상태의 가치 계산
        with torch.no_grad():
            # 마지막 상태는 storage.obs에 저장되어 있지만, 이전 액션이 필요함
            # 이 로직은 간단하게 마지막 obs와 마지막 action을 가져와서 처리해야 함
            last_obs = storage.obs[-1].unsqueeze(0).to(self.device)
            last_prev_action = storage.actions[-2] if storage.step > 1 else torch.zeros(1, dtype=torch.long, device=self.device)

            _, last_value = self.network(last_obs, last_prev_action)


        # GAE와 Return 계산
        storage.compute_returns_and_advantages(last_value, self.config.MANAGER_GAMMA, self.config.PPO_GAE_LAMBDA)

        # 학습을 위한 데이터 준비
        # obs는 PPOStorage에 tensor로 저장되도록 수정되었음을 가정
        b_obs = storage.obs[:storage.step].to(self.device) 
        b_actions = storage.actions.squeeze(-1).to(self.device)
        b_logprobs = storage.logprobs.to(self.device)
        b_returns = storage.returns.to(self.device)
        b_advantages = storage.advantages.to(self.device)
        b_masks = storage.masks.to(self.device)

        # 이전 액션(b_prev_actions) 배치 생성
        b_prev_actions = torch.cat(
            (torch.zeros(1, dtype=torch.long, device=self.device), b_actions[:-1]),
            dim=0
        )

        batch_size = storage.step
        minibatch_size = max(1, batch_size // self.config.PPO_NUM_MINIBATCHES)

        # PPO 업데이트 루프
        for _ in range(self.config.PPO_UPDATE_EPOCHS):
            perm_indices = np.random.permutation(batch_size)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_idx = perm_indices[start:end]

                # 미니배치 데이터 생성
                mb_states = b_obs[mb_idx]
                mb_actions = b_actions[mb_idx]
                mb_logprobs = b_logprobs[mb_idx]
                mb_returns = b_returns[mb_idx]
                mb_advantages = b_advantages[mb_idx]
                mb_masks = b_masks[mb_idx]
                mb_prev_actions = b_prev_actions[mb_idx] # 이전 액션 미니배치

                # 네트워크를 통해 새로운 로그확률, 가치, 엔트로피 계산
                logits, new_values = self.network(mb_states, mb_prev_actions)

                # 저장된 마스크를 적용하여 확률 분포 재계산
                final_logits = logits + mb_masks
                dist = Categorical(logits=final_logits)
                new_logprobs = dist.log_prob(mb_actions)
                entropy = dist.entropy()

                # PPO 손실 계산
                log_ratio = new_logprobs - mb_logprobs
                ratio = log_ratio.exp()

                surr1 = mb_advantages * ratio
                surr2 = mb_advantages * torch.clamp(ratio, 1 - self.config.PPO_CLIP_COEF, 1 + self.config.PPO_CLIP_COEF)

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_values, mb_returns)

                loss = (policy_loss +
                        self.config.PPO_VALUE_COEF * value_loss -
                        self.config.MANAGER_ENTROPY_COEF * entropy.mean())

                # 역전파 및 최적화
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.config.PPO_MAX_GRAD_NORM)
                self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.mean().item()
        }


class WorkerAgent:
    """하위 레벨의 세부 행동을 결정하는 Worker 에이전트."""

    def __init__(
            self,
            node_feature_size: int,
            global_feature_size: int,
            max_cars: int,
            max_nodes: int,
            config: Config,
            device: torch.device
        ):
            super().__init__()
            self.config = config
            self.device = device

            self.network = WorkerNetwork(
                node_feature_size,
                global_feature_size,
                max_cars,
                max_nodes,
                config
            ).to(self.device)

            self.optimizer = optim.Adam(
                self.network.parameters(),
                lr=config.WORKER_LR,
                eps=1e-5
            )

            # 행동 타입 ↔ 인덱스 매핑 (✅ 명세서에 맞게 수정)
            self.type_to_idx = {
                'LOAD_ONE':          0,
                'UNLOAD_ONE':        1,
                'RELOCATE_INTERNAL': 2,
                'UNLOAD_TEMP':       3, # 'TEMP_UNLOAD_ONE'에서 변경
                'RELOAD_TEMP':       4, # 'TEMP_RELOAD_ONE'에서 변경
            }
            self.idx_to_type = {v: k for k, v in self.type_to_idx.items()}

            # --- 에이전트 내부 상태 ---
            self.visit_cnt = collections.defaultdict(int)
            self.cooldown_until = {}
            self._global_step = 0


    def get_action_and_value(self, batch_graph: Batch, legal_info: dict, target_return: torch.Tensor, goal_str: str, greedy: bool = False):
        """
        [v15] 행동 공간 재설계 적용. (슬롯 결정 로직 제거)
        """
        # 1) 네트워크 순전파: 반환 값에서 slot_logits가 사라짐
        type_logits, load_logits, unload_logits, relocate_logits, value = \
            self.network(batch_graph, target_return)

        # 배치=1이므로 첫 번째 요소만 사용
        type_logits     = type_logits[0]
        load_logits     = load_logits[0]
        unload_logits   = unload_logits[0]
        relocate_logits = relocate_logits[0]
        value           = value[0]

        # ── 0) goal → 허용 타입 매핑 ---------------------------------
        goal_allowed = {
            'PROCESS_LOADS':      {'LOAD_ONE', 'RELOAD_TEMP'},
            'PROCESS_UNLOADS':    {'UNLOAD_ONE'},
            #  ↓ ‘UNLOAD_ONE’ 를 같이 넣어 줍니다
            'CLEAR_BLOCKING':     {'RELOCATE_INTERNAL', 'UNLOAD_TEMP', 'UNLOAD_ONE'},
            'PROCEED_TO_NEXT_PORT': set(),
        }

        # ── 1) legal set ∩ goal-allowed 구하기 -----------------------
        legal_types = set(legal_info.get('types', []))   # ← list일 수도 있으므로 set()으로 확정
        allowed_types = legal_types & goal_allowed.get(goal_str, set())

        # ── 2) 마스킹 -----------------------------------------------
        type_mask = torch.full_like(type_logits, -1e9)
        for t in allowed_types:
            type_mask[self.type_to_idx[t]] = 0.0
        masked_type_logits = type_logits + type_mask


        if torch.all(masked_type_logits <= -1e9):
            # [!! 주요 변경 !!] 반환 튜플이 2차원으로 변경됨
            return ("FAIL", -1), torch.tensor([-1, -1], device=self.device), 0.0, 0.0, value

        if greedy:
            type_idx = torch.argmax(masked_type_logits)
            logp = torch.tensor(0.0, device=self.device)
            ent  = torch.tensor(0.0, device=self.device)
        else:
            dist = Categorical(logits=masked_type_logits)
            type_idx = dist.sample()
            logp = dist.log_prob(type_idx)
            ent  = dist.entropy()

        type_str = self.idx_to_type[int(type_idx)]
        
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug(f"[WORKER] goal={goal_str:<18} pick={type_str:<15}  "
                        f"allowed={sorted(allowed_types)}")
        
        # 3) 차량 Sampling (기존과 동일)
        car_logits_map = {
            'LOAD_ONE':          load_logits, 'RELOAD_TEMP':       load_logits,
            'UNLOAD_ONE':        unload_logits, 'UNLOAD_TEMP':       unload_logits,
            'RELOCATE_INTERNAL': relocate_logits,
        }
        cars_to_field_map = {
            'LOAD_ONE':          'cars_to_load', 'RELOAD_TEMP':       'cars_to_reload',
            'UNLOAD_ONE':        'cars_to_unload', 'UNLOAD_TEMP':       'cars_to_temp_unload',
            'RELOCATE_INTERNAL': 'cars_to_relocate',
        }
        
        if type_str not in car_logits_map:
            return ("FAIL", -1), torch.tensor([-1, -1], device=self.device), 0.0, 0.0, value

        car_logits = car_logits_map[type_str]

        car_mask = torch.full_like(car_logits, -1e9)
        for cid in legal_info.get(cars_to_field_map.get(type_str, ''), []):
            if cid < car_mask.size(0):
                car_mask[cid] = 0.0
        masked_car_logits = car_logits + car_mask

        if torch.all(masked_car_logits <= -1e9):
            return ("FAIL", -1), torch.tensor([-1, -1], device=self.device), 0.0, 0.0, value

        if greedy:
            car_idx = torch.argmax(masked_car_logits)
        else:
            car_dist = Categorical(logits=masked_car_logits)
            car_idx  = car_dist.sample()
            logp    += car_dist.log_prob(car_idx)
            ent     += car_dist.entropy()

        # [!! 주요 변경 !!] 4) 슬롯 샘플링 로직 전체 삭제

        # 5) 반환
        # [!! 주요 변경 !!] action_tuple과 action_tensor를 2차원으로 변경
        action_tuple  = (type_str, int(car_idx))
        action_tensor = torch.tensor([int(type_idx), int(car_idx)], device=self.device)

        return action_tuple, action_tensor, logp, ent, value



    def update(self, storage: PPOStorage, goal_embed=None, returns_to_go: torch.Tensor=None) -> dict:
        """
        storage      : PPOStorage 인스턴스
        goal_embed : Decision Transformer 용 임베딩 (사용하지 않음)
        returns_to_go : 각 스텝별 미래 보상 합계(Return-to-Go) Tensor
        """
        self.network.train()

        # 1) 마지막 상태의 target_return 준비
        if returns_to_go is not None:
            last_target_return = returns_to_go[storage.step - 1].unsqueeze(0)
        else:
            last_target_return = torch.zeros(1, device=self.device)

        # 2) 마지막 상태 가치 계산
        with torch.no_grad():
            last_state = storage.obs[storage.step - 1]
            last_batch = Batch.from_data_list([last_state]).to(self.device)
            *_, last_value = self.network(last_batch, last_target_return)

        # 3) GAE 및 Return 계산
        storage.compute_returns_and_advantages(
            last_value,
            self.config.WORKER_GAMMA,
            self.config.PPO_GAE_LAMBDA
        )

        B = storage.step
        if B == 0:
            return {}

        # 4) 학습용 배치 데이터 추출
        obs_list   = storage.obs[:B]
        actions    = storage.actions[:B].to(self.device)
        old_lp     = storage.logprobs[:B].to(self.device)
        returns    = storage.returns[:B].to(self.device)
        advantages = storage.advantages[:B].to(self.device)
        # Decision Transformer를 위한 returns_to_go 배치
        rtgs = returns_to_go[:B].to(self.device) if returns_to_go is not None else None

        policy_loss = value_loss = None
        mb_size = max(1, B // self.config.PPO_NUM_MINIBATCHES)

        # 5) PPO 업데이트 루프
        for _ in range(self.config.PPO_UPDATE_EPOCHS):
            idxs = np.random.permutation(B)
            for start in range(0, B, mb_size):
                mb_idx = idxs[start:start+mb_size]
                mb_states     = [obs_list[i] for i in mb_idx]
                mb_actions    = actions[mb_idx]
                mb_old_lp     = old_lp[mb_idx]
                mb_returns    = returns[mb_idx]
                mb_advantages = advantages[mb_idx]
                mb_rtgs       = rtgs[mb_idx] if rtgs is not None else None

                # 6) 재평가
                new_lp, new_ent, new_val = self.evaluate_actions(
                    mb_states, mb_actions, mb_rtgs
                )

                # 7) surrogate loss
                ratio = (new_lp - mb_old_lp).exp()
                s1 = mb_advantages * ratio
                s2 = mb_advantages * torch.clamp(
                    ratio,
                    1 - self.config.PPO_CLIP_COEF,
                    1 + self.config.PPO_CLIP_COEF
                )
                policy_loss = -torch.min(s1, s2).mean()
                value_loss  = F.mse_loss(new_val, mb_returns)

                loss = (
                    policy_loss
                    + self.config.PPO_VALUE_COEF * value_loss
                    - self.config.WORKER_ENTROPY_COEF * new_ent.mean()
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.config.PPO_MAX_GRAD_NORM
                )
                self.optimizer.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss":  value_loss.item(),
            "entropy":     new_ent.mean().item()
        }



    @staticmethod
    def _traj_success(traj):
        meta = getattr(traj[-1][0], "meta", {})
        return meta.get("delivered", -1) == meta.get("total", -2)

    @staticmethod
    def _load_one(path):
        with open(path, "rb") as f:
            t = pickle.load(f)
        if WorkerAgent._traj_success(t):
            return t
        logging.info(f"  · drop FAILED traj  → {os.path.basename(path)}")
        return []


    # ==============================================================================
    # 🔴 WorkerAgent 클래스 내부의 pretrain_with_imitation 함수를 아래 코드로 교체하세요.
    # ==============================================================================
    def pretrain_with_imitation(
        self,
        expert_data_paths: list[str],
        epochs: int,
        lr: float,
        batch_size: int,
        # [DT] 시퀀스 모델링을 위한 컨텍스트 길이 추가
        context_len: int = 20,
        # [DT] 각 스텝에 부여할 가상 보상
        step_reward: float = 1.0
    ):
        """
        [DT, 수정됨] Decision Transformer 방식으로 전문가 궤적을 사전 학습합니다.
        (실패한 궤적을 필터링하는 기능이 활성화되었습니다.)
        """
        logging.info("[Phase 1] Starting Imitation Learning for Worker (Decision Transformer)...")

        # --- 1. 데이터 재가공: (상태, 행동) -> (RTG, 상태, 행동) 시퀀스 변환 ---
        all_trajectories = []
        
        # [수정] 모든 경로를 순회하며 _load_one 함수로 성공한 데이터만 불러옵니다.
        for path in expert_data_paths:
            try:
                # ✅ _load_one 함수를 사용하여 성공한 궤적(traj)만 가져옵니다.
                # 실패한 경우, _load_one 함수가 로그를 찍고 빈 리스트([])를 반환합니다.
                traj = self._load_one(path)
                
                # 궤적이 비어있으면 (실패했으면) 건너뜁니다.
                if not traj:
                    continue

                # 유효한 행동만 필터링 (마지막 메타 정보 제외)
                valid_traj = [(s, a) for s, a in traj if a and a[0] in self.type_to_idx]
                if not valid_traj: continue

                states, actions = zip(*valid_traj)

                # '미래 보상 합계(Return-to-Go)' 계산
                traj_len = len(states)
                rewards = [step_reward] * traj_len
                returns_to_go = [0] * traj_len
                returns_to_go[traj_len - 1] = rewards[traj_len - 1]
                for t in reversed(range(traj_len - 1)):
                    returns_to_go[t] = rewards[t] + self.config.WORKER_GAMMA * returns_to_go[t+1]

                all_trajectories.append({
                    'states': states,
                    'actions': actions,
                    'rtgs': returns_to_go
                })
            except Exception as e:
                logging.error(f"  · Failed to process {path}: {e}")

        if not all_trajectories:
            logging.warning("  · No usable expert trajectories → skip.")
            return
        
        # ✅ 이제 성공한 궤적의 수만 정확하게 출력됩니다.
        logging.info(f"  · Successfully processed {len(all_trajectories)} expert trajectories.")

        # --- 2. 시퀀스 데이터 기반 학습 루프 (이하 동일) ---
        optim_ = optim.Adam(self.network.parameters(), lr=lr)
        self.network.train()

        for epoch in range(epochs):
            total_loss, nb = 0.0, 0

            # 미니배치 단위로 '시퀀스 덩어리'를 샘플링하여 학습
            for i in range(batch_size):
                # 궤도를 무작위로 선택
                traj = random.choice(all_trajectories)
                traj_len = len(traj['states'])

                # 궤도 내에서 시작점을 무작위로 선택
                start_idx = random.randint(0, max(0, traj_len - 1))
                end_idx = min(start_idx + context_len, traj_len)

                # 시퀀스 데이터 추출
                s_seq = traj['states'][start_idx:end_idx]
                a_seq = traj['actions'][start_idx:end_idx]
                rtg_seq = traj['rtgs'][start_idx:end_idx]

                if not s_seq: continue

                # 데이터를 PyG Batch 객체로 변환
                g = Batch.from_data_list(list(s_seq)).to(self.device)

                # 타겟 텐서 생성
                a_types = torch.tensor([self.type_to_idx[a[0]] for a in a_seq], device=self.device, dtype=torch.long)
                a_cars  = torch.tensor([a[1] for a in a_seq], device=self.device, dtype=torch.long)
                # 전문가 데이터에 slot 정보가 없으므로, 이 부분은 학습하지 않음 (이전과 동일)

                target_returns = torch.tensor(rtg_seq, dtype=torch.float32, device=self.device)

                with torch.set_grad_enabled(True):
                    # 네트워크에 (상태 시퀀스, 목표 보상 시퀀스) 전달
                    t_logit, l_logit, u_logit, r_logit, _ = self.network(g, target_returns)

                    # 손실 계산 (타입, 차량 예측만)
                    loss_type = F.cross_entropy(t_logit, a_types)

                    loss_load   = F.cross_entropy(l_logit, a_cars, reduction="none")
                    loss_unload = F.cross_entropy(u_logit, a_cars, reduction="none")
                    loss_reloc  = F.cross_entropy(r_logit, a_cars, reduction="none")

                    m_load   = (a_types == self.type_to_idx['LOAD_ONE'])
                    m_unload = (a_types == self.type_to_idx['UNLOAD_ONE'])
                    m_reloc  = (a_types == self.type_to_idx['RELOCATE_INTERNAL'])

                    loss_car = torch.tensor(0.0, device=self.device)
                    if m_load.any():   loss_car += loss_load[m_load].mean()
                    if m_unload.any(): loss_car += loss_unload[m_unload].mean()
                    if m_reloc.any():  loss_car += loss_reloc[m_reloc].mean()

                    loss = loss_type + loss_car

                    optim_.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.network.parameters(), self.config.PPO_MAX_GRAD_NORM)
                    optim_.step()

                    total_loss += loss.item()
                    nb += 1

            if nb > 0:
                logging.info(f"    Epoch {epoch+1:4d}/{epochs}  avg-loss {total_loss/nb:.4f}")

        logging.info("[Phase 1] Imitation Learning Finished.")

    def evaluate_actions(
        self,
        states: list[Data],
        actions: torch.Tensor,
        target_returns: torch.Tensor
    ) -> tuple:
        """
        [v15] 주어진 상태와 2차원 행동(type, car)에 대한 log-prob, entropy, value를 계산합니다.
        """
        # 1) 배치 생성
        batch = Batch.from_data_list(states).to(self.device)

        # 2) 네트워크 순전파: slot_logits 없음
        type_logits, load_logits, unload_logits, relocate_logits, values = \
            self.network(batch, target_returns)

        # 3) 각 분포 생성: slot_dist 없음
        type_dist     = Categorical(logits=type_logits)
        load_dist     = Categorical(logits=load_logits)
        unload_dist   = Categorical(logits=unload_logits)
        relocate_dist = Categorical(logits=relocate_logits)

        # 4) action unpack  (shape=[B,2]  → (type,car))
        action_types, action_cars = actions[:, 0], actions[:, 1]

        # 5) log-prob 계산: logp_slot 없음
        logp_type = type_dist.log_prob(action_types)

        mask_load    = (action_types == self.type_to_idx['LOAD_ONE']).float()
        mask_unload  = (action_types == self.type_to_idx['UNLOAD_ONE']).float()
        mask_temp_un = (action_types == self.type_to_idx['UNLOAD_TEMP']).float()
        mask_temp_re = (action_types == self.type_to_idx['RELOAD_TEMP']).float()
        mask_reloc   = (action_types == self.type_to_idx['RELOCATE_INTERNAL']).float()

        logp_car = (
            load_dist.log_prob(action_cars)     * (mask_load + mask_temp_re) +
            unload_dist.log_prob(action_cars)   * (mask_unload + mask_temp_un) +
            relocate_dist.log_prob(action_cars) * mask_reloc
        )
        
        # 두 항 합산이 최종 log-prob
        log_probs = logp_type + logp_car
    

        # 6) entropy  ― slot 엔트로피 제거
        ent_type     = type_dist.entropy()
        ent_load     = load_dist.entropy()
        ent_unload   = unload_dist.entropy()
        ent_reloc    = relocate_dist.entropy()

        probs = type_dist.probs
        ent = (
            ent_type
            + probs[:, self.type_to_idx['LOAD_ONE']] * ent_load
            + probs[:, self.type_to_idx['RELOAD_TEMP']] * ent_load # 둘 다 load_logits 사용
            + probs[:, self.type_to_idx['UNLOAD_ONE']] * ent_unload
            + probs[:, self.type_to_idx['UNLOAD_TEMP']] * ent_unload # 둘 다 unload_logits 사용
            + probs[:, self.type_to_idx['RELOCATE_INTERNAL']] * ent_reloc
        )

        return log_probs, ent, values.squeeze(-1)

# ==============================================================================
# 섹션 5: 평가 및 메인 루프 (리팩토링 버전)
# ==============================================================================
import time
from torch.utils.tensorboard import SummaryWriter
import numpy as np

def evaluate_agent(manager_agent: ManagerAgent, worker_agent: WorkerAgent, problems: list[dict], max_num_ports: int, config: Config):
    """
    현재 에이전트의 성능을 평가하고, 다양한 지표를 기록합니다.
    """
    logging.info("=" * 20 + " AGENT EVALUATION START " + "=" * 20)
    manager_agent.network.eval()
    worker_agent.network.eval()

    # Manager 지표
    total_success_count = 0
    total_costs         = []
    total_relocations   = []
    # Worker 지표
    worker_steps_list   = []
    worker_costs_list   = []
    worker_rewards_list = []

    manager_action_counts = collections.defaultdict(int)

    original_env_wrapper = manager_agent.env_wrapper
    MAX_EVAL_MANAGER_STEPS = config.MAX_EVAL_MANAGER_STEPS

    eval_problem_idx = 0
    prob = problems[eval_problem_idx]
    eval_problem_idx = (eval_problem_idx + 1) % len(problems)
    # 1) 평가용 storage 생성
    eval_worker_storage = PPOStorage(
        num_steps        = config.WORKER_NUM_STEPS_PER_UPDATE,
        action_shape     = (2,),
        device           = worker_agent.device,
        state_shape      = None,
        manager_action_dim=None
    )
    # 2) wrapper 생성 시 storage 주입
    h_env = HierarchicalEnvWrapper(
        prob,
        max_num_ports,
        worker_agent,
        config,
        worker_storage=eval_worker_storage    # ← 평가용 storage 주입
    )
    h_env.manager_agent = manager_agent   # ← 이 줄을 추가: wrapper에 manager_agent 속성 연결

    manager_agent.env_wrapper = h_env

    for episode_num in range(config.EVAL_EPISODES):
        if episode_num > 0:
            prob = problems[eval_problem_idx]
            eval_problem_idx = (eval_problem_idx + 1) % len(problems)
            manager_state = h_env.reset(prob_data=prob)
        else:
            manager_state = h_env._get_manager_state()

        # prev_action_idx 초기화
        manager_agent.prev_action_idx = torch.zeros(1, dtype=torch.long, device=manager_agent.device)

        overall_done = False
        episode_cost = 0.0
        current_episode_steps = 0

        while not overall_done:
            if current_episode_steps >= MAX_EVAL_MANAGER_STEPS:
                logging.warning(f"\nEval Episode [{episode_num+1}] reached max steps limit. Breaking loop.")
                break

            with torch.no_grad():
                # [v13-3단계 호환성 수정] legal_actions 인자 제거, current_step 추가
                manager_action_idx, _, _, _, _ = manager_agent.get_action_and_value(
                    state=manager_state.to(manager_agent.device),
                    prev_action_idx=manager_agent.prev_action_idx,
                    current_step=current_episode_steps, # 현재 스텝 전달
                    greedy=True
                )

            # ------------------ ① 텐서를 파이썬 int 로 변환 ------------------
            manager_action_idx = int(manager_action_idx.item())   # ← 핵심 한 줄

            # 항상 텐서 형태를 기대하는 prev_action_idx 에는 다시 Tensor 로 넣어준다
            manager_agent.prev_action_idx = torch.tensor([manager_action_idx],
                                                         dtype=torch.long,
                                                         device=manager_agent.device)

            # ------------------ ② 이후 로직은 int 키 사용 --------------------
            manager_action_counts[h_env.manager_action_map[manager_action_idx]] += 1
            current_goal_str = h_env.manager_action_map[manager_action_idx]
            
            print(f"\r  Eval Ep[{episode_num+1}/{config.EVAL_EPISODES}] Step[{current_episode_steps+1}]: Trying Goal -> {current_goal_str.ljust(25)}", end="")

            manager_state, _, overall_done, info = h_env.step(
                manager_action_idx, current_episode_steps, greedy_worker=True
            )
            episode_cost += info.get('cost', 0.0)
            current_episode_steps += 1

        print()

        if len(h_env.ship_env.delivered_cars) == h_env.ship_env.total_cars:
            total_success_count += 1

        # 에피소드가 끝난 뒤
        episode_worker_steps   = info.get('total_worker_steps_in_episode', current_episode_steps)
        episode_worker_reward  = info.get('worker_total_reward', 0.0)

        total_costs.append(episode_cost)
        total_relocations.append(h_env.ship_env.relocations_this_episode)
        # Worker 통계 기록
        worker_steps_list.append(episode_worker_steps)
        worker_costs_list.append(episode_cost)
        worker_rewards_list.append(episode_worker_reward)
        logging.info(f"  Eval Episode [{episode_num+1}/{config.EVAL_EPISODES}] Finished. Success: {len(h_env.ship_env.delivered_cars) == h_env.ship_env.total_cars}")

    # 평가가 끝나면 원래 환경으로 복원
    manager_agent.env_wrapper = original_env_wrapper
    manager_agent.network.train()
    worker_agent.network.train()

    # 최종 결과 계산 및 로깅
    success_rate = total_success_count / config.EVAL_EPISODES
    avg_cost = np.mean(total_costs) if total_costs else 0.0
    avg_relocations = np.mean(total_relocations) if total_relocations else 0.0

    logging.info("-" * 54)
    logging.info(f"[EVAL RESULT] Success Rate: {success_rate*100:.1f}%")
    logging.info(f"[EVAL RESULT] Average Cost: {avg_cost:.2f}")
    logging.info(f"[EVAL RESULT] Average Relocations: {avg_relocations:.2f}")

    # ── 추가: Worker 지표 계산·로깅 ───────────────
    avg_w_steps  = np.mean(worker_steps_list)
    avg_w_cost   = np.mean(worker_costs_list)
    avg_w_reward= np.mean(worker_rewards_list)

    logging.info(f"[EVAL RESULT] Avg Worker Steps:  {avg_w_steps:.1f}")
    logging.info(f"[EVAL RESULT] Avg Worker Cost:   {avg_w_cost:.2f}")
    logging.info(f"[EVAL RESULT] Avg Worker Reward: {avg_w_reward:.2f}")


    total_actions = sum(manager_action_counts.values())
    if total_actions > 0:
        logging.info("[EVAL RESULT] Manager Action Distribution:")
        for action_idx in sorted(h_env.manager_action_map.keys()):
            count = manager_action_counts.get(h_env.manager_action_map[action_idx], 0)
            action_str = h_env.manager_action_map[action_idx]
            percentage = (count / total_actions) * 100
            logging.info(f"  - {action_str:<25s}: {count} times ({percentage:.1f}%)")

    logging.info("=" * 22 + " EVALUATION END " + "=" * 22 + "\n")

    return {
        "success_rate": success_rate,
        "avg_cost": avg_cost,
        "avg_relocations": avg_relocations
    }



#################################################### main ####################################################
if __name__ == '__main__':
    mp.set_start_method("spawn", force=True) # 멀티 프로세스
    # --- 1. 초기 설정 및 환경 구성 ---
    setup_logger()
    config = Config()
    writer = SummaryWriter(log_dir=config.LOG_DIR)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    assert torch.cuda.is_available(), "CUDA가 활성화되어 있지 않습니다!"
    print("✅ CUDA 활성화 확인")

    # --- [수정] 커리큘럼 로직을 위한 문제 목록 재구성 ---
    all_problem_files = sorted([os.path.join(config.PROBLEM_DIR, f) for f in os.listdir(config.PROBLEM_DIR) if f.endswith('.json')])
    easy_problem_names = ['prob1.json', 'prob2.json', 'prob3.json', 'prob4.json', 'prob5.json', 'prob6.json'] # 쉬운 문제 파일 이름
    easy_problem_files = [f for f in all_problem_files if os.path.basename(f) in easy_problem_names]

    all_problems = []
    for f in all_problem_files:
        if os.path.exists(f):
            prob = json.load(open(f))
            prob['name'] = os.path.basename(f) # 파일 이름을 'name'으로 추가
            all_problems.append(prob)

    easy_problems = []
    for f in easy_problem_files:
        if os.path.exists(f):
            prob = json.load(open(f))
            prob['name'] = os.path.basename(f) # 파일 이름을 'name'으로 추가
            easy_problems.append(prob)

    if not all_problems:
        logging.error(f"No problem files found in {config.PROBLEM_DIR}. Exiting.")
        exit()

    # [수정] 요청하신 커리큘럼 큐 생성 (쉬운 문제 5번씩 반복)
    curriculum_queue = []
    easy_problem_repeats = 5  # 쉬운 문제를 5번씩 반복
    for prob_data in easy_problems:
        curriculum_queue.extend([prob_data] * easy_problem_repeats)
    logging.info(f"💡 Curriculum Initialized: {len(easy_problems)} easy problems, {easy_problem_repeats} times each. Total {len(curriculum_queue)} episodes.")
    # ---

    max_cars = max(sum(q for _, q in p.get('K', [])) for p in all_problems)
    max_num_ports = max(p.get('P', 1) for p in all_problems)
    max_nodes = max(p.get('N', 1) for p in all_problems)
    node_feature_size = 6
    global_feature_size = 3 + max_num_ports

    # --- 2. 에이전트 및 환경 초기화 ---
    worker_agent = WorkerAgent(node_feature_size, global_feature_size, max_cars, max_nodes, config, device)

    # ✏️ Worker 전용 PPOStorage 생성
    worker_storage = PPOStorage(
    num_steps=config.WORKER_NUM_STEPS_PER_UPDATE,  # 예: 1024
    action_shape=(2,),          # (type_idx, car_idx, slot_idx)
    device=device,
    state_shape=None,           # graph-data 모드
    manager_action_dim=None
    )

    # [수정] 커리큘럼 큐의 첫 번째 문제로 시작
    current_prob = curriculum_queue.pop(0)
    h_env_raw = HierarchicalEnvWrapper(
        current_prob,
        max_num_ports,
        worker_agent,
        config,
        worker_storage=worker_storage       # ← 학습용 storage 주입
    )
    # EnvWrapper가 worker_storage를 알도록 연결
    h_env_raw.worker_storage = worker_storage

    h_env = EpisodeTracker(h_env_raw, log_dir=config.LOG_DIR)

    manager_agent = ManagerAgent(config, device, h_env)
    h_env_raw.manager_agent = manager_agent

    manager_agent.prev_action_idx = torch.zeros(1, dtype=torch.long, device=device)

    # ==================================================================
    # ✅ 모델 가중치 로드 및 모방 학습 로직 (이 부분을 수정/대체하세요)
    # ==================================================================
    # --- 3. 모델 로드 또는 Worker 사전 훈련 ---
    if config.LOAD_MODEL_STEP is not None:
        logging.info(f"\n[Phase 1] Loading pretrained models from step {config.LOAD_MODEL_STEP}...")
        try:
            worker_path = os.path.join(config.MODEL_TO_LOAD_DIR, f"worker_model_step_{config.LOAD_MODEL_STEP}.pth")
            manager_path = os.path.join(config.MODEL_TO_LOAD_DIR, f"manager_model_step_{config.LOAD_MODEL_STEP}.pth")

            # map_location을 사용하여 현재 device에 맞게 모델을 로드합니다.
            worker_agent.network.load_state_dict(torch.load(worker_path, map_location=device))
            manager_agent.network.load_state_dict(torch.load(manager_path, map_location=device))

            logging.info(f"  -> Successfully loaded Worker model from: {os.path.basename(worker_path)}")
            logging.info(f"  -> Successfully loaded Manager model from: {os.path.basename(manager_path)}")
            logging.info("  -> Skipping imitation learning as models are loaded.")

        except FileNotFoundError:
            logging.error(f"  -> Models for step {config.LOAD_MODEL_STEP} not found in '{config.MODEL_TO_LOAD_DIR}'.")
            logging.error("  -> Starting training from scratch.")
        except Exception as e:
            logging.error(f"  -> An error occurred while loading models: {e}. Starting training from scratch.")
    else:
        # --- Worker 사전 훈련 (모방 학습) ---
        logging.info("\n[Phase 1] Starting Imitation Learning for Worker...")
        worker_agent.pretrain_with_imitation(
            config.EXPERT_DATA_PATHS, config.IMITATION_LEARNING_EPOCHS, config.IMITATION_LR, config.IMITATION_BATCH_SIZE
        )
        logging.info("[Phase 1] Imitation Learning Finished.\n")
    # ==================================================================

    # --- 4. 계층적 강화학습 메인 루프 ---
    logging.info("\n[Phase 2] Starting Hierarchical Reinforcement Learning...")

    manager_state = h_env._get_manager_state() # 이미 첫 문제로 리셋됨
    manager_storage = PPOStorage(config.MANAGER_NUM_STEPS_PER_UPDATE, (1,), device,
                                state_shape=(config.MANAGER_STATE_DIM,),
                                manager_action_dim=config.MANAGER_ACTION_DIM)

    episode_rewards, episode_costs, episode_manager_steps = 0, 0, 0
    start_time = time.time()

    interval_rewards, interval_goals = 0.0, defaultdict(int)
    interval_successes, interval_costs = 0, 0.0
    interval_worker_rewards, interval_worker_steps = 0.0, 0

    for manager_step in range(1, config.TOTAL_MANAGER_STEPS + 1):
        is_curriculum_phase = manager_step < config.CURRICULUM_STEPS
        if is_curriculum_phase:
            manager_action_idx = random.choice([0, 1, 3])
            manager_action_tensor = torch.tensor([manager_action_idx], device=device)
            m_log_prob = m_value = m_mask = torch.tensor(0.0)
            manager_agent.prev_action_idx = manager_action_tensor.clone()
        else:
            prev_idx = manager_agent.prev_action_idx
            with torch.no_grad():
                manager_action_tensor, m_log_prob, _, m_value, m_mask = manager_agent.get_action_and_value(
                    state=manager_state,
                    prev_action_idx=prev_idx,
                    current_step=manager_step,
                    greedy=False
                )
            manager_action_idx = manager_action_tensor.item()
            manager_agent.prev_action_idx = manager_action_tensor.clone()

        next_manager_state, manager_reward, overall_done, worker_info = h_env.step(manager_action_idx)

        if not worker_info.get('success', True):
            manager_agent.set_goal_cooldown(manager_action_idx, manager_step)

        episode_rewards += manager_reward
        episode_costs += worker_info.get('cost', 0.0)
        episode_manager_steps += 1
        interval_rewards += manager_reward
        interval_goals[worker_info.get('goal', 'N/A')] += 1
        if worker_info.get('success', False): interval_successes += 1
        interval_costs += worker_info.get('cost', 0.0)
        interval_worker_rewards += worker_info.get('worker_total_reward', 0.0)
        interval_worker_steps += worker_info.get('steps', 0)

        if not is_curriculum_phase:
            manager_storage.add(manager_state, manager_action_tensor, m_log_prob, manager_reward, overall_done, m_value, m_mask)

        manager_state = next_manager_state

        if overall_done:
            h_env.no_progress_steps = 0
            h_env.last_delivered    = 0
            s = h_env.ship_env
            success_ratio = len(s.delivered_cars) / s.total_cars if s.total_cars > 0 else 0

            # [신규] 에피소드 총 워커 스텝 가져오기
            total_worker_steps = worker_info.get('total_worker_steps_in_episode', episode_manager_steps)

            # [수정] 최종 에피소드 로그
            prob_name = h_env.problem_data.get('name', 'N/A') # problem_data에서 이름 가져오기

            logging.info(
                f"[EPISODE-DONE] Problem: {prob_name:<10s} | " # <-- 이 부분 추가
                f"[EPISODE-DONE] M-Step: {manager_step} | Success: {success_ratio*100:.1f}% | "
                f"Total Cost: {episode_costs:.1f} | M-Length: {episode_manager_steps} | W-Length: {total_worker_steps}"
            )
            writer.add_scalar("Episode/TotalReward", episode_rewards, manager_step)
            writer.add_scalar("Episode/TotalCost", episode_costs, manager_step)
            writer.add_scalar("Episode/SuccessRatio", success_ratio, manager_step)
            writer.add_scalar("Episode/ManagerLength", episode_manager_steps, manager_step)
            writer.add_scalar("Episode/WorkerLength", total_worker_steps, manager_step) # [신규] 텐서보드 로깅

            # --- [수정] 새로운 커리큘럼 로직 적용 ---
            if curriculum_queue: # 큐에 문제가 남아있으면 순서대로 진행
                current_prob = curriculum_queue.pop(0)
                logging.info(f"Next in curriculum queue. Remaining: {len(curriculum_queue)}")
            else: # 큐가 비었으면 전체 문제에서 랜덤 선택
                if curriculum_queue is not None:
                    logging.info("="*20 + " CURRICULUM FINISHED, SWITCHING TO RANDOM PROBLEMS " + "="*20)
                    curriculum_queue = None # 한 번만 출력되도록 None으로 설정
                current_prob = random.choice(all_problems)

            manager_state = h_env.reset(prob_data=current_prob)
            # ---

            manager_agent.prev_action_idx.zero_()
            episode_rewards, episode_costs, episode_manager_steps = 0, 0, 0

        if not is_curriculum_phase and manager_storage.is_full():
            loss_info = manager_agent.update(manager_storage)
            if loss_info:
                writer.add_scalar("Train/Manager_PolicyLoss", loss_info["policy_loss"], manager_step)
                writer.add_scalar("Train/Manager_ValueLoss", loss_info["value_loss"], manager_step)
                writer.add_scalar("Train/Manager_Entropy", loss_info["entropy"], manager_step)
            manager_storage.reset()

        if manager_step % config.PRINT_INTERVAL_MANAGER_STEPS == 0:
            elapsed_time = time.time() - start_time
            sps = config.PRINT_INTERVAL_MANAGER_STEPS / elapsed_time if elapsed_time > 0 else 0
            avg_reward = interval_rewards / config.PRINT_INTERVAL_MANAGER_STEPS
            success_rate = (interval_successes / max(1, config.PRINT_INTERVAL_MANAGER_STEPS)) * 100
            avg_cost = interval_costs / config.PRINT_INTERVAL_MANAGER_STEPS
            avg_worker_rew = (interval_worker_rewards / interval_worker_steps) if interval_worker_steps > 0 else 0
            goal_dist = ", ".join(f"{k.split('_')[-1]}:{v}" for k, v in sorted(interval_goals.items()))

            if manager_step <= config.CURRICULUM_STEPS:
                logging.info(f"[TRAIN-STATS] M-Step {manager_step:6d} | ★ Initializing... ★ | SPS: {sps:.2f}")
            else:
                logging.info(
                    f"[TRAIN-STATS] M-Step {manager_step:6d} | Avg M-Rew: {avg_reward:7.2f} | "
                    f"W-Rew/Step: {avg_worker_rew:6.3f} | Goal-Success: {success_rate:3.0f}% | "
                    f"Avg Cost: {avg_cost:8.1f} | Goals: [{goal_dist}] | SPS: {sps:.2f}"
                )
            interval_rewards, interval_worker_rewards, interval_worker_steps = 0.0, 0.0, 0
            interval_goals.clear()
            interval_successes, interval_costs, start_time = 0, 0.0, time.time()
        if manager_step > 0 and manager_step % config.EVAL_INTERVAL_MANAGER_STEPS == 0:
            eval_results = evaluate_agent(manager_agent, worker_agent, all_problems, max_num_ports, config)
            writer.add_scalar("Eval/SuccessRate", eval_results["success_rate"] * 100.0, manager_step)
            writer.add_scalar("Eval/AvgCost", eval_results["avg_cost"], manager_step)
            writer.add_scalar("Eval/AvgRelocations", eval_results["avg_relocations"], manager_step)

            torch.save(worker_agent.network.state_dict(), os.path.join(config.MODEL_DIR, f"worker_model_step_{manager_step}.pth"))
            torch.save(manager_agent.network.state_dict(), os.path.join(config.MODEL_DIR, f"manager_model_step_{manager_step}.pth"))

    writer.close()
    logging.info("--- V14 Refactored Training Completed ---")