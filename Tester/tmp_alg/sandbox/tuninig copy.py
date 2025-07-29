import itertools
import json
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.optim as optim

# myalgorithm.py에서 algorithm, util 임포트
from myalgorithm import algorithm, util  # myalgorithm.py 파일명 가정

# prob1/2 로드 (경로 조정)
with open('prob1.json') as f:
    prob1 = json.load(f)
with open('prob2.json') as f:
    prob2 = json.load(f)
probs = [prob1, prob2]
tl = 300  # 타임리밋 예시

# params 그리드
params_grid = {'lifo_weight': [2, 3, 4], 'cluster_weight': [1, 2], 'label_weight': [0.05, 0.1, 0.2]}

best_params = None
best_corr = -1
all_data_X = []  # [[lifo_sum, cluster_sum, label_sum], ...] for MLP
all_data_y = []  # [obj, ...]

for combo in itertools.product(*params_grid.values()):
    lifo_w, cluster_w, label_w = combo
    # NOTE: myalgorithm.py에서 total_score 가중치 동적으로 설정 (전역 변수나 algorithm 인자로 전달 필요 - 실제 코드에서 구현)
    # 여기서는 가정: algorithm 실행 시 params 전달 (myalgorithm 수정 필요)

    heuristics = []
    objs = []
    subscores = []  # 가정: algorithm에서 반환 추가 [lifo_total, cluster_total, label_total]
    for prob in probs:
        for _ in range(5):  # 데이터 생성
            sol, heuristic = algorithm(prob, tl)
            feas = util.check_feasibility(prob, sol)
            if feas['feasible']:
                obj = feas['obj']
                objs.append(obj)
                heuristics.append(heuristic)
                # subscores.append(algorithm_subscores)  # myalgorithm에서 subscore 반환 추가 필요
    if len(heuristics) > 5:
        corr = spearmanr(heuristics, objs).correlation
        if corr > best_corr:
            best_corr = corr
            best_params = combo

# MLP 학습 (subscores 데이터 가정)
if all_data_X:
    X = torch.tensor(all_data_X, dtype=torch.float32)
    y = torch.tensor(all_data_y, dtype=torch.float32).unsqueeze(1)
    model = nn.Sequential(nn.Linear(3, 10), nn.ReLU(), nn.Linear(10, 1))
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    for epoch in range(100):
        pred = model(X)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # 모델 저장: torch.save(model.state_dict(), 'mlp_model.pth')
    print("MLP 학습 완료 - 로드해 사용")

print(f"Best Params: {best_params}, Spearman Corr: {best_corr}")