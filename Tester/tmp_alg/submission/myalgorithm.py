# ======================================================================
#  myalgorithm.py    ―  채점기는 오직 이 파일을 import 후  solve(prob_dict) 호출
# ======================================================================
import os, sys, json, math, random, warnings, argparse
import torch, numpy as np
import time    
import logging, sys
logging.basicConfig(stream=sys.stderr, level=logging.ERROR)   # ← 필요하면 WARNING·INFO 조정
import sys, os
from util import check_feasibility

sys.stdout = open(os.devnull, 'w')  # 이후 print는 콘솔에 표시되지 않음


# ──────────────────────────────────────────────────────────────────────
#  1)  필수 전역 설정  (RNG · Device) 
# ──────────────────────────────────────────────────────────────────────
torch.set_grad_enabled(False)
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(42);  np.random.seed(42);  torch.manual_seed(42)

# ──────────────────────────────────────────────────────────────────────
#  2)  위치 상수 :  가중치 두 개만 있으면 된다
# ──────────────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(__file__)
_W_PTH       = os.path.join(_THIS_DIR, "weights", "worker.pth")
_M_PTH       = os.path.join(_THIS_DIR, "weights", "manager.pth")

# ──────────────────────────────────────────────────────────────────────
#  3)  학습 코드 import   (train_and_eval.py 는 같은 폴더일 것)
#      – import 시 side-effect(훈련) 가 일어나지 않도록
#        train_and_eval 의 __main__ 가드 안에만 학습 루프가 있어야 함.
# ──────────────────────────────────────────────────────────────────────
# ──  import 뒤에 바로  ───────────────────────────────────────────────
import train_and_eval as te   # 이미 하실 겁니다

# ── ShipEnv.step 에 로깅 래퍼 씌우기 ────────────────────────────────
if not hasattr(te.ShipEnv, "_patched_for_solution_log"):        # 중복 Patch 방지
    _orig_step = te.ShipEnv.step                                # 원본 백업

    def _step_with_log(self, full_action):
        """
        full_action = (act_type:str, car_id:int, slot:int)
        필요한 정보만 추려 self._solution_log[port] 에 [route_nodes, demand_id] 저장
        """
        act_type, cid, slot = full_action

        # 로그 딕셔너리 준비 (항구별 key)
        if not hasattr(self, "_solution_log"):
            self._solution_log = {str(p): [] for p in range(self.num_ports)}

        # 이동 경로 계산
        if act_type in ("LOAD_ONE", "RELOAD_TEMP"):
            route = self._get_or_compute_path(0, slot) or [0, slot]
        elif act_type in ("UNLOAD_ONE", "UNLOAD_TEMP"):
            src   = self.car_locations.get(cid, -1)
            route = self._get_or_compute_path(src, 0) or [src, 0]
        elif act_type == "RELOCATE_INTERNAL":
            src   = self.car_locations.get(cid, -1)
            route = self._get_or_compute_path(src, slot) or [src, slot]
        else:                       # 경로 의미 없는 타입
            route = []

        demand_id = self.cars[cid]["demand_id"] if 0 <= cid < len(self.cars) else -1
        self._solution_log[str(self.current_port)].append([route, demand_id])

        return _orig_step(self, full_action)   # 원본 그대로 실행

    te.ShipEnv.step = _step_with_log
    te.ShipEnv._patched_for_solution_log = True



# ──────────────────────────────────────────────────────────────────────
#  4)  DummyStorage  :  Wrapper가 storage 없다고 터지지 않게
# ──────────────────────────────────────────────────────────────────────
class _NoStorage:
    def add   (self, *a, **kw):  pass
    def is_full(self) -> bool:   return False
    def reset (self):            pass

# ──────────────────────────────────────────────────────────────────────
#  5)  가중치 shape → 네트워크 meta 자동 역-추출
# ──────────────────────────────────────────────────────────────────────
def _extract_meta_from_worker_state(state: dict) -> dict:
    """
    WorkerNetwork state_dict 에서
      · max_nodes           : pos_enc.weight.shape[0]
      · embed_dim           : pos_enc.weight.shape[1]
      · max_cars            : actor_load_head.weight.shape[0]
      · mlp_in              : mlp.0.weight.shape[1]
      · global_feature_size : mlp_in - embed_dim*3
      · max_num_ports       : global_feature_size - 3
    를 계산해 반환
    """
    pos_w   = state["pos_enc.weight"]             # [N, d]
    act_w   = state["actor_load_head.weight"]     # [C, 256]
    mlp_w   = state["mlp.0.weight"]               # [512, 3d + g]

    max_nodes = pos_w.shape[0]
    embed_dim = pos_w.shape[1]
    max_cars  = act_w.shape[0]
    mlp_in    = mlp_w.shape[1]
    global_feat = mlp_in - embed_dim * 3
    max_ports  = global_feat - 3                 # (global = 3+P)

    return dict(
        max_nodes=max_nodes,
        embed_dim=embed_dim,
        max_cars=max_cars,
        global_feature_size=global_feat,
        max_num_ports=max_ports
    )


# ──────────────────────────────────────────────────────────────────────
#  6)  에이전트 & 환경 빌더  (훈련과 동일 구조 재현)
# ──────────────────────────────────────────────────────────────────────
def _build_agents_and_env(prob: dict):
    # ① 가중치 로드 & meta 역-추출
    wk_state = torch.load(_W_PTH, map_location=_DEVICE)
    meta     = _extract_meta_from_worker_state(wk_state)

    # ② Config 인스턴스 (학습 때와 동일 값/속성 사용)
    _cfg = te.Config()

    # ③ WorkerAgent
    worker = te.WorkerAgent(
        node_feature_size   = 6,
        global_feature_size = meta["global_feature_size"],
        max_cars            = meta["max_cars"],
        max_nodes           = meta["max_nodes"],
        config              = _cfg,
        device              = _DEVICE,
    )
    worker.network.load_state_dict(wk_state, strict=True)
    worker.network.eval()

    # ④ Wrapper (storage 는 Dummy)
    wrapper = te.HierarchicalEnvWrapper(
        prob,
        max_num_ports = meta["max_num_ports"],
        worker_agent  = worker,
        config        = _cfg,
        worker_storage= _NoStorage(),
    )

    # ⑤ ManagerAgent
    manager = te.ManagerAgent(_cfg, _DEVICE, wrapper)
    manager.network.load_state_dict(torch.load(_M_PTH, map_location=_DEVICE), strict=True)
    manager.network.eval()

    wrapper.manager_agent   = manager
    manager.prev_action_idx = torch.zeros(1, dtype=torch.long, device=_DEVICE)

    return manager, wrapper


# ──────────────────────────────────────────────────────────────────────
#  7)  채점기가 호출하는 solve()
# ──────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────
#  7)  채점기가 호출하는 solve()
# ──────────────────────────────────────────────────────────────────────
def solve(prob: dict) -> dict:
    mgr, env = _build_agents_and_env(prob)
    state = env._get_manager_state()
    TOTAL_MGR_STEPS = 100
    t0 = time.perf_counter()   
    total_cost, done = 0.0, False
    for t in range(TOTAL_MGR_STEPS):
        with torch.no_grad():
            act_idx, *_ = mgr.get_action_and_value(
                state.to(_DEVICE),
                mgr.prev_action_idx,
                current_step=t,
                greedy=True
            )
        act_idx = int(act_idx.item())
        mgr.prev_action_idx[:] = act_idx
        state, _, done, info = env.step(act_idx, t, greedy_worker=True)
        total_cost += info.get("cost", 0.0)
        if done:
            break

    # ───── 결과 정리 ─────
    ship = env.ship_env
    internal = getattr(ship, "_solution_log", {})   # ← 이름 맞추기
    
    def _safe_unpack(item):
        a, b = item
        if isinstance(a, (list, tuple)):
            return list(a), b
        if isinstance(b, (list, tuple)):
            return list(b), a
        raise TypeError("route 정보가 없음")

    solution = {int(p): [_safe_unpack(x) for x in lst] for p, lst in internal.items()}
    
    # 객관적 타당성 검증
    checked = check_feasibility(prob, solution)
    obj           = checked.get("obj", math.inf)
    feasible      = checked["feasible"]
    infeasibility = checked["infeasibility"]

    result = {
        "obj":           obj,
        "feasible":      feasible,
        "infeasibility": infeasibility,
        "solution":      solution,
        "time":              time.perf_counter() - t0,
        "timelimit_exception": False,
        "exception":          None,
    }
    return result

def algorithm(prob):
    """
    Tester가 import 해서 호출하는 래퍼.
    • prob이 dict  → 그대로 solve(prob)
    • prob이 str   → JSON 파일 경로로 간주해 읽은 뒤 solve
    """
    if isinstance(prob, (str, os.PathLike)):
        with open(prob, "r") as f:
            prob = json.load(f)
    return solve(prob)
# ──────────────────────────────────────────────────────────────────────
#  8)  터미널 직접 실행용 (파일 하나 주면 돌려보고 json 출력)
# ──────────────────────────────────────────────────────────────────────
# 맨 아래 부분
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prob_name")          # dummy (test_prob 등)
    parser.add_argument("prob_json")          # 실제 JSON 경로
    parser.add_argument("timeout", nargs="?", default=None)
    parser.add_argument("--result_json", default="results.json", help="결과 저장 경로")  # 기본값 설정
    args = parser.parse_args()

    with open(args.prob_json, "r") as f:
        prob = json.load(f)

    result = solve(prob)
    print(json.dumps(result, indent=2))

    # 🔥 반드시 저장
    with open(args.result_json, "w") as f:
        json.dump(result, f, indent=2)
