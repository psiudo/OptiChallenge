import itertools
import json
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.optim as optim

from myalgorithm import algorithm
import util  # util.check_feasibility

# 문제 파일 로드 (같은 폴더에 prob1.json, prob2.json)
with open('prob1.json') as f:
    prob1 = json.load(f)
with open('prob2.json') as f:
    prob2 = json.load(f)
probs = [prob1, prob2]

# 시간 제한
tl = 300

# 튜닝할 하이퍼파라미터 그리드
params_grid = {
    'lifo_weight':   [0.1, 0.5, 1.0, 2.0, 3.0],
    'cluster_weight':[0.5, 1.0, 2.0, 4.0],
    'label_weight':  [0.01, 0.05, 0.1, 0.2]
}

best_combo = None
best_corr  = -1.0

# MLP 학습용 데이터 수집
all_X = []  # [[lifo_sum, cluster_sum, future_sum], ...]
all_y = []  # [obj, ...]

# 그리드 탐색
for lifo_w, cluster_w, label_w in itertools.product(
        params_grid['lifo_weight'],
        params_grid['cluster_weight'],
        params_grid['label_weight']
    ):
    heuristics = []
    objs       = []
    subscores  = []

    for prob in probs:
        # 각 문제마다 5회 반복
        for _ in range(5):
            sol, heuristic, ss = algorithm(prob, tl, lifo_w, cluster_w, label_w)
            feas = util.check_feasibility(prob, sol)
            if not feas['feasible']:
                continue
            obj_val = feas['obj']
            heuristics.append(heuristic)
            objs.append(obj_val)
            subscores.extend(ss)

    # 결과 요약 출력
    if not objs:
        print(f"[lifo={lifo_w:.2f} cluster={cluster_w:.2f} label={label_w:.2f}] -> No feasible runs")
        continue

    avg_obj = sum(objs) / len(objs)
    avg_h   = sum(heuristics) / len(heuristics) if heuristics else float('nan')

    corr = float('nan')
    if len(objs) >= 2 and len(objs) == len(heuristics):
        corr = spearmanr(heuristics, objs).correlation
        if corr > best_corr:
            best_corr  = corr
            best_combo = (lifo_w, cluster_w, label_w)

    print(
        f"[lifo={lifo_w:.2f} cluster={cluster_w:.2f} label={label_w:.2f}]  "
        f"avg_obj={avg_obj:.2f}, avg_h={avg_h:.2f},  spearman={corr:.3f}"
    )

    # MLP 학습 데이터 축적
    all_X.extend(subscores)
    all_y.extend(objs)

print(f"\n>> Best combo by Spearman: {best_combo}, corr={best_corr:.3f}\n")

# 간단한 MLP로 obj 예측 모델 학습
if all_X:
    X = torch.tensor(all_X, dtype=torch.float32)
    y = torch.tensor(all_y, dtype=torch.float32).unsqueeze(1)

    model = nn.Sequential(
        nn.Linear(3, 16),
        nn.ReLU(),
        nn.Linear(16, 1)
    )

    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn   = nn.MSELoss()

    for epoch in range(100):
        preds = model(X)
        loss  = loss_fn(preds, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), 'mlp_model.pth')
    print("Trained MLP saved to mlp_model.pth")
