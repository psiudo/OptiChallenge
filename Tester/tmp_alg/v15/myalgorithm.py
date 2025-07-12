# v15/myalgorithm.py
"""
myalgorithm.py ─ 제출 진입점
──────────────────────────
・ evaluator 가 `Algorithm()` 을 인스턴스화한 뒤
  `Algorithm.predict(problem_dict)` 을 한 번 호출한다고 가정
・ 필수 디렉터리 구조
      myalgorithm.py
      env.py
      networks.py
      weights/
          manager.pth
          worker.pth
"""

import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
# 내부 모듈
from env import ShipEnv
from networks import ManagerNetwork, WorkerNetwork

# ────────────────────────────────────────────────
# 하이퍼 파라미터(추론 시 고정값)
# ────────────────────────────────────────────────
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GNN_EMBED_DIM  = 128          # 학습 때 쓰신 값과 동일하게
MAX_MANAGER_STEPS = 150       # 안전 장치
MAX_NODES_TRAIN = 363        # ↔ pos_enc.rows
MAX_CARS_TRAIN  = 812        # ↔ actor_*_head.rows
MAX_PORTS_TRAIN = 15         #
GNN_EMBED_DIM   = 128        # 동일

class Algorithm:
    """평가 서버가 불러가는 최소 인터페이스"""

    def __init__(self):
        # ── 1) 네트워크 구조 생성 ────────────────────
        # ➊ WorkerNetwork 에 필요한 상수는 문제에 따라 달라
        #    predict() 호출 때 초기화한다 (lazy-init).
        self.manager_net = ManagerNetwork(
            state_dim = 12,
            action_dim = 4
        ).to(DEVICE)
        self.worker_net = None      # 문제 열릴 때 생성

        # ── 2) 가중치 로드 ───────────────────────────
        w_dir = Path(__file__).parent / "weights"
        self.manager_net.load_state_dict(
            torch.load(w_dir / "manager.pth", map_location=DEVICE)
        )
        # Worker 는 lazy-init 후 load

        self.manager_net.eval()

    # ────────────────────────────────────────────
    # private helper: Manager 추론
    # ────────────────────────────────────────────
    def _manager_act(self, state_vec, prev_action_idx):
        with torch.no_grad():
            logits, _ = self.manager_net(
                state_vec.unsqueeze(0).to(DEVICE),
                prev_action_idx.to(DEVICE)
            )
            probs = F.softmax(logits, dim=-1)
            action_idx = torch.argmax(probs, dim=-1).item()
        return action_idx

    # ────────────────────────────────────────────
    # private helper: Worker 추론
    #  • 학습 코드의 get_action_and_value() 로직 중
    #    “가장 확률 높은 합법 행동” 부분만 그대로 옮기면 됨.
    #    복잡한 PPO/entropy 계산은 불필요.
    # ────────────────────────────────────────────
    # ─────────────────────────────────────────
    def _worker_act(self, env, state_graph, legal_info, rtg):
        self.worker_net.eval()
        with torch.no_grad():
            # before  ─ AttributeError: Data에 batch 없음
            # t_log, l_log, u_log, r_log, _ = self.worker_net(
            #         state_graph.to(DEVICE), rtg.to(DEVICE))

            # after  ─ Batch로 감싸서 전달
            batch_graph = Batch.from_data_list([state_graph]).to(DEVICE)
            t_log, l_log, u_log, r_log, _ = self.worker_net(
                    batch_graph, rtg.to(DEVICE)
            )
            t_log, l_log, u_log, r_log = [x[0] for x in (t_log, l_log, u_log, r_log)]

        # --- 타입 선택 ---
        type_to_idx = {'LOAD_ONE':0,'UNLOAD_ONE':1,'RELOCATE_INTERNAL':2,'UNLOAD_TEMP':3,'RELOAD_TEMP':4}
        idx_to_type = {v:k for k,v in type_to_idx.items()}
        mask = torch.full_like(t_log, -1e9)
        for t in legal_info['types']:
            mask[type_to_idx[t]] = 0.0
        type_idx = torch.argmax(t_log + mask).item()
        type_str = idx_to_type[type_idx]

        # --- 차량 선택 ---
        if type_str in ('LOAD_ONE','RELOAD_TEMP'):
            car_logits = l_log
            car_pool   = legal_info['cars_to_load'] if type_str=='LOAD_ONE' else legal_info['cars_to_reload']
        elif type_str in ('UNLOAD_ONE','UNLOAD_TEMP'):
            car_logits = u_log
            car_pool   = legal_info['cars_to_unload'] if type_str=='UNLOAD_ONE' else legal_info['cars_to_temp_unload']
        else:  # RELOCATE_INTERNAL
            car_logits = r_log
            car_pool   = legal_info['cars_to_relocate']

        car_mask = torch.full_like(car_logits, -1e9)
        for cid in car_pool:
            if cid < car_mask.numel():
                car_mask[cid] = 0.0
        car_idx = torch.argmax(car_logits + car_mask).item()

        # --- 슬롯 선택 ---
        slot = -1
        if type_str in ('LOAD_ONE','RELOAD_TEMP','RELOCATE_INTERNAL'):
            slot = env._find_best_slot_for_car(car_idx)

        return type_str, car_idx, slot



    # ────────────────────────────────────────────
    # public: evaluator 가 호출
    #   • problem_dict : load된 JSON 그대로 전달된다고 가정
    #   • return 값은 자유형식 → 여기선 ShipEnv 내부 action log 리스트
    # ────────────────────────────────────────────
    def predict(self, problem_dict):
        # ── (1) 환경 준비 ───────────────────────────
        env = ShipEnv(problem_dict, max_num_ports=problem_dict["P"])
        if self.worker_net is None:          # 첫 문제면 초기화
            self.worker_net = WorkerNetwork(
                node_feature_size=6,
                global_feature_size = 3 + MAX_PORTS_TRAIN,   # ← 고정
                max_cars  = MAX_CARS_TRAIN,
                num_nodes = MAX_NODES_TRAIN,
                gnn_embed_dim = GNN_EMBED_DIM
            ).to(DEVICE)
            w_dir = Path(__file__).parent / "weights"
            self.worker_net.load_state_dict(
                torch.load(w_dir / "worker.pth", map_location=DEVICE)
            )
            self.worker_net.eval()

        # ── (2) 초기 상태 세팅 ───────────────────────
        manager_prev_action = torch.zeros(1, dtype=torch.long, device=DEVICE)
        manager_state_vec   = self._extract_manager_state(env)

        action_log = []
        for m_step in range(MAX_MANAGER_STEPS):
            # Manager 고수준 목표 선택
            m_act_idx = self._manager_act(manager_state_vec, manager_prev_action)
            m_goal_str = ["PROCESS_LOADS","PROCESS_UNLOADS",
                          "CLEAR_BLOCKING","PROCEED_TO_NEXT_PORT"][m_act_idx]

            # Worker 루프
            worker_loop_steps = 0
            while True:
                legal = env.get_legal_actions()
                if not legal["types"]: break

                # ── ❷ 현재 ShipEnv 상태 Data 객체 얻기
                s_graph = env._get_state()   # 내부 util 그대로 사용

                # ── ❸ Worker 행동 선택 (위 helper 사용)
                w_type, w_cid, w_slot = self._worker_act(
                        env,                         # ✨ 첫 인자로 env 전달
                        s_graph,
                        legal,
                        rtg=torch.tensor([0.0], device=DEVICE)
                )

                # ShipEnv 에 실제 적용
                next_state, _, move_cost, _, _ = env.step((w_type, w_cid, w_slot))
                print(f"[ACT] type={w_type}, cid={w_cid}, slot={w_slot}")
                worker_loop_steps += 1

                if env.has_real_blockers() is False and m_goal_str != "CLEAR_BLOCKING":
                    break
                if worker_loop_steps >= 400:     # 안전 탈출
                    break

            # high-level 목표 후처리
            if m_goal_str == "PROCEED_TO_NEXT_PORT":
                env.current_port += 1

            # 로그
            action_log.append((m_goal_str, worker_loop_steps))

            # 종료 조건
            if len(env.delivered_cars) == env.total_cars:
                break

            manager_prev_action = torch.tensor([m_act_idx], dtype=torch.long, device=DEVICE)
            manager_state_vec   = self._extract_manager_state(env)
            import json
            with open("results.json", "w", encoding="utf-8") as f:
                json.dump(action_log, f, indent=2)
                
        return action_log

    # ────────────────────────────────────────────
    # util: 학습 코드의 _get_manager_state() 로직
    #       (Config 의존 부분 제거 후 그대로)
    # ────────────────────────────────────────────
    def _extract_manager_state(self, s_env):
        """
        ShipEnv 인스턴스를 받아 12-D 벡터 반환
        (학습-코드 _get_manager_state() 내용과 동일)
        """
        total_slots = max(1, s_env.num_nodes - 1)
        state_vector = [
            s_env.current_port / s_env.num_ports,
            sum(1 for n in s_env.node_status[1:] if n == -1) / total_slots,
            len([c for c in s_env.cars if c['origin'] == s_env.current_port and c['id'] not in s_env.cars_on_board]) / s_env.total_cars if s_env.total_cars else 0.0,
            len([c for c in s_env.cars_on_board if s_env.cars[c]['dest'] == s_env.current_port]) / s_env.total_cars if s_env.total_cars else 0.0,
            len(s_env.temporarily_unloaded_cars) / s_env.total_cars if s_env.total_cars else 0.0,
            (sum(s_env.cars[c]['dest'] - s_env.current_port for c in s_env.cars_on_board)/len(s_env.cars_on_board)/s_env.num_ports) if s_env.cars_on_board else 0.0
        ] + [0,0,0,0] + [1,0]   # 이전 goal/성공여부 ⇒ 추론에선 dummy

        return torch.tensor(state_vector, dtype=torch.float32)


def algorithm():
    """
    평가 스크립트가 기대하는 엔트리-포인트.
    내부에서 우리가 실제로 쓰는 Algorithm 클래스를
    인스턴스화해서 돌려주기만 하면 됩니다.
    """
    return Algorithm()

    
    
# ── 외부에서 직접 실행용 디버그 ──────────────────────────
if __name__ == "__main__":
    import sys, json, os
    if len(sys.argv) != 2:
        print("Usage: python myalgorithm.py <problem.json>")
        sys.exit(0)

    # ① 문제 불러오기
    prob_path = sys.argv[1]
    with open(prob_path, "r", encoding="utf-8") as f:
        prob = json.load(f)

    # ② 알고리즘 실행
    algo = Algorithm()
    action_log = algo.predict(prob)

    # ③ 규격에 맞게 results.json 저장
    result = {"actions": action_log}
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("[INFO] results.json written →", os.path.abspath("results.json"))
