"""
pseudo code
"""
prob = input(prob)
# 시간 축에 대한 논의
demand_interval in prob[K[0]] :
    all_demaind_interval have each color[0] # 하나의 수요에 두 개의 색상 할당 1번 색은 모두 다른다. 2번 색은 도착지 같으면 같다. 그외는 graph_interval
    if demand_interval_i[1] == demand_interval_j[1] :
        color[1] => samecolor_assign
    else :
        color[1].graph_interval_coloring()

        
# 영역 논리
Graph = input(prob[graph])
cluster = len(color)
sorted(color[0][demand_interval[1]]; ascending) # 첫번째 컬러로 일단은
if demand_interval[1] is more large :
    assign_demand_score high;
    
min(num of cluster) = color[1]
Graph.cluster.GNN_Transformer or Graph.cluster.Heuristic # 휴리스틱이든 딥러닝이든 그래프를 나눠야 한다.

if demand_interval[1] - demand_interval[0] is small : 
    assingn_near_cluster

if demand_interval[1] - demand_interval[0] :
    assign_입구주변에_할당 # 왜냐면 바로 내릴꺼니까 다음 항구에
    
if demand_interval[1] is small :
    assign_near_cluster
else :
    assign_distant_cluster

# 클러스터를 할당한다고 해도. 너무 먼곳에 박으면 안된다. 최대한 가깝게 배정 (그러니까 재배치 임시하역 안하는 선에서 가장 가까이 배치)
"""
부 알고리즘 구상**

- **가. 도착번호 기반 영역 분할**  
  - 도착번호가 **낮은 차량은 가까운 영역**에,  
  - 도착번호가 **높은 차량은 먼 영역**에 배치하는 것이 기본 전략이다.  

- **나. LIFO 영역 재활용 논리**  
  - 예컨대, **도착번호가 가장 높은 차량들이 어떤 영역에 선적되었다면**, 그 영역은 이후에 다른 차량을 위해 **다시 사용할 수 있다.**  
  - 이는 단일 스택 구조에서의 **LIFO 원리**를 응용한 것으로, 영역을 유연하게 순환적으로 쓸 수 있음을 시사한다.  

---

**스토리텔링 시뮬레이션: 3번 항구에 도착한 상황**

> 이제 다음과 같은 상황을 생각해보자.  
> 예를 들어 6번 포트가 마지막 포트고, 지금 막 3번 포트에 도착한 상황이다.  
> 
> 이 시점에서 이제 남은 차량들은 전부 4, 5, 6번이 도착지인 애들뿐이다.  
> 그렇다면 어떻게 해야 할까?
>
> 일단 기본 전략대로라면 5번 도착 차량은 5번 영역에, 6번 도착 차량은 6번 영역에 쌓아야겠지.  
> 하지만 지금은 **포트 수는 정해져 있고**, **남은 차량이 많지 않다.**
>
> 그렇다면 더 유연하게 생각해볼 수 있다.  
> 기존에 1, 2, 3번 도착지 차량이 쓰던 공간이 지금은 비었을 테니,  
> 그 공간들을 새롭게 **6번 도착지 차량들 저장소로 재활용**하는 거다.
>
> 예를 들어 6번 차량들을 1번 영역, 2번 영역에 다 넣고,  
> 5번 도착 차량들도 거기 섞어서 넣는다.  
> 심지어, 6번 차량 아래에 5번 차량을 넣어도 괜찮다.  
> 왜냐면,
> - 4번 항구에서 하역할 차량들 다 내리면 4번 영역이 다시 비고,  
> - 이후 5번 도착 차량들만 입구 근처 선적되면  
> - 마지막에 6번 항구에서 6번 차량만 싹 내리면 된다.
>
> 즉, 나중 구간에서는 **정형화된 영역 유지가 오히려 손해일 수 있다.**  
> 
> 예를 들어 통로가 행이 3, 열이 10이면,  
> **2행 10열 통로 전부**를 **단일 목적지 차량들(예: 6번 도착지)**로 차지하게 만드는 것도 가능하다.  
> 
> 이처럼 정형적이지 않은 배치도 전략적으로 쓸 수 있다.  
> 결국 중요한 건,
> - 하역 경로를 방해하지 않는 것,  
> - 하역 순서를 뒤섞지 않는 것  
> 이 두 가지뿐이다.
"""

""" 
이런 뭔가 수식적으로 논하기 어려운 걸 어떻게 할까 Groubi? 아님 수식으로 돌파 아님 RL ?? 
아님 이전에 한 것처럼 휴리스틱(뭐 헝가리안 이런거?)
작은 규모에서는 Gurobi로 완전최적해 큰 문제에서는 연산시간의 문제상 RL 가능할 것 같아.
"""

while (목적항까지) :
    unload_all # 먼저 내릴 애들 다 내리고
    arange # 항구에 대기중인 차량을 매 항구 갈때마다 위의 알고리즘들로 최적으로 배치하고
    next_port # 다음 항구로 진행

"""
every step, we have to record the what car where to go.
    because we have to submit it for matching the templates.
"""
