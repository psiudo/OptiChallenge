# 📁 프로젝트 디렉토리 구조

이 레포지토리는 OptiChallenge 문제 해결을 위한 알고리즘 개발용입니다.  
아래는 기본 디렉토리 구조와 각 디렉토리에 **필요한 파일 구성 요건**입니다.

```
.
├── Baseline/
│   └── myalgorithm.py             # Baseline 알고리즘 예시
│
├── Exercise_Problems/
│   ├── prob1.json
│   ├── ...
│   └── prob10.json                # 연습용 문제 파일들 (10개)
│
├── GenerateExpertData         
│   └── GenerateExpertData.py    # 전문가 데이터 생성 스크립트 : 사용안함
│
│
│
├── LetTheAlgorithmDrive/
│   ├── GNN_Transformer_RL.py     # 강화학습 기반 알고리즘
│   ├── SHeuristic.py             # 휴리스틱 전략 1
│   └── YHeuristic.py             # 휴리스틱 전략 2
│
├── Tester/
│   ├── alg_tester.ipynb          # 제출 테스트 GUI (Jupyter)
│   ├── util.py                   # 시각화/검증기 유틸
│   ├── visual_util.py            # 시각화/검증기 유틸
│   ├── tmp_alg/
│   │   │ 
│   │   ├── A/                  # 현재 실험중인 알고리즘 버전 디렉토리
│   │   │   ├── myalgorithm.py
│   │   │   ├── weights/
│   │   │   ├── results.json
│   │   │   └── ...
│   │   │ 
│   │   │ 
│   │   ├── B/                  # 현재 실험중인 알고리즘 버전 디렉토리
│   │   │   ├── myalgorithm.py
│   │   │   ├── weights/
│   │   │   ├── results.json
│   │   │   └── ...
│   │   │ 
│   │   │ 
│   │   └── submission/           # 최종 제출용 알고리즘 디렉토리
│   │       ├── myalgorithm.py
│   │       ├── weights/
│   │       ├── util.py
│   │       └── results.json
│   │   
│   └── tmp_prob/                 # 테스트용 문제 복사본들
│       ├── prob1.json
│       └── ...
│
├── Prompting/
│   └── HowToPrompting.md  # Prompting 디렉토리에 대한 소개 
│   └── OptiChallenge.pdf  # pdf 목록
│   └── OptiChallenge.md   # md 파일
│
│
├── .gitignore
├── README.md
└── ogc2025_env_20250506.yml      # 가상환경 정의 YAML
```

---

## 📌 필수 구성 요소 체크리스트

- `myalgorithm.py`: 모든 알고리즘 디렉토리에 필수 (최종 제출은 `tmp_alg/submission/` 기준)
- `weights/`: 학습된 모델 가중치 포함 (`manager.pth`, `worker.pth` 등)
- `results.json`: 제출 평가 결과 출력
- `ogc2025_env_20250506.yml`: 환경 재현용 Conda YAML
- `exercise_problems/`: 문제 파일 10개 필수 (prob1 ~ prob10)