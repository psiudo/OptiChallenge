// 두 칸의 운송 일정을 교환한 뒤, 항구마다 실제로 열리는 길로 다시 채점한다.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace py = pybind11;
using Clock = std::chrono::steady_clock;
struct Leg { int from, to, group, bay; };
using Legs = std::vector<Leg>;
using Move = std::pair<std::vector<int>, int>;
using Plan = std::vector<std::vector<Move>>;
constexpr int impossible = std::numeric_limits<int>::max() / 4;

bool overlap(const Leg& a, const Leg& b) {
    return std::max(a.from,b.from) < std::min(a.to,b.to);
}

class Voyage {
public:
    int ports, fixed;
    std::vector<std::vector<int>> graph;
    std::vector<int> depth;

    Voyage(int n,int ports,int fixed,const std::vector<std::array<int,2>>& edges):
        ports(ports),fixed(fixed),graph(n),depth(n,-1) {
        for (auto [u,v]:edges) {graph[u].push_back(v);graph[v].push_back(u);}
        std::vector<int> q{0};depth[0]=0;
        for (size_t i=0;i<q.size();++i) for (int v:graph[q[i]]) if (depth[v]<0) {
            depth[v]=depth[q[i]]+1;q.push_back(v);
        }
    }

    int floor(const Legs& legs) const {
        int value=0;
        for (const Leg& l:legs) value+=2*(fixed+depth[l.bay]);
        return value;
    }

    // 계속 타고 갈 차만 길을 막는다. 하역은 얕은 순서, 선적은 깊은 순서로 실행한다.
    int price(const Legs& legs,int ceiling,Plan* output=nullptr) const {
        int cost=2*fixed*int(legs.size());
        const int n=graph.size();
        std::vector<int> distance(n),parent(n),queue(n);
        std::vector<unsigned char> blocked(n);
        if (output) output->assign(ports,{});
        for (int p=0;p<ports;++p) {
            std::fill(blocked.begin(),blocked.end(),0);
            for (const Leg& l:legs) if (l.from<p && p<l.to) blocked[l.bay]=1;
            std::fill(distance.begin(),distance.end(),-1);
            int head=0,tail=1;distance[0]=0;queue[0]=0;
            while (head<tail) {
                int u=queue[head++];
                for (int v:graph[u]) if (!blocked[v] && distance[v]<0) {
                    distance[v]=distance[u]+1;parent[v]=u;queue[tail++]=v;
                }
            }
            std::vector<std::pair<int,int>> sequence;
            for (int i=0;i<int(legs.size());++i) {
                const Leg& l=legs[i];
                if (l.from!=p && l.to!=p) continue;
                int d=distance[l.bay];
                if (d<0) return impossible;
                cost+=d;
                if (output) sequence.emplace_back(l.to==p?d:2*n-d,i);
            }
            if (cost>ceiling) return impossible;
            if (!output) continue;
            std::sort(sequence.begin(),sequence.end());
            for (auto [order,i]:sequence) {
                const Leg& l=legs[i];
                std::vector<int> path{l.bay};
                while (path.back()!=0) path.push_back(parent[path.back()]);
                if (l.from==p) std::reverse(path.begin(),path.end());
                (*output)[p].emplace_back(std::move(path),l.group);
            }
        }
        return cost;
    }
};

using Bays = std::vector<std::vector<int>>;
Bays index_bays(const Legs& legs,int n) {
    Bays bays(n);
    for (int i=0;i<int(legs.size());++i) bays[legs[i].bay].push_back(i);
    return bays;
}

// 한 구간만 바꾸면 시간이 겹치는 차가 생긴다. 두 색의 겹침 연결성분 전체를 옮긴다.
bool swap_component(Legs& legs,const Bays& bays,int first,int target) {
    int source=legs[first].bay;
    if (source==target) return false;
    std::vector<int> component{first};
    for (size_t j=0;j<component.size();++j) {
        const Leg& l=legs[component[j]];
        for (int other:bays[l.bay==source?target:source]) {
            if (overlap(l,legs[other]) &&
                std::find(component.begin(),component.end(),other)==component.end()) component.push_back(other);
        }
    }
    for (int i:component) legs[i].bay=legs[i].bay==source?target:source;
    return true;
}

// 부두에서 만나는 같은 수요의 두 구간을 잇고, 합친 칸과 시간이 겹치는 차량을 빈칸에 재배치한다.
bool join_at_quay(Legs& legs,const Bays& bays,int a,int b,int target,std::mt19937& rng) {
    Leg joined{legs[a].from,legs[b].to,legs[a].group,target};
    std::vector<int> displaced;
    for (int i:bays[target]) if (i!=a && i!=b && overlap(joined,legs[i])) displaced.push_back(i);
    if (displaced.size()>4) return false;
    std::vector<int> options{legs[a].bay,legs[b].bay};
    int n=bays.size();
    for (int j=0;j<20;++j) options.push_back(1+rng()%(n-1));
    legs[a]=joined;legs[b].bay=0;
    for (int i:displaced) legs[i].bay=0;
    for (int i:displaced) {
        for (int v:options) {
            if (v==target) continue;
            bool clear=true;
            for (const Leg& l:legs) if (l.bay==v && overlap(l,legs[i])) {clear=false;break;}
            if (clear) {legs[i].bay=v;break;}
        }
        if (!legs[i].bay) return false;
    }
    legs.erase(legs.begin()+b);
    return true;
}

py::dict refine(int n,int ports,int fixed,const std::vector<std::array<int,2>>& edges,
                const std::vector<std::array<int,4>>& input,double seconds,unsigned seed) {
    const auto start=Clock::now();
    Voyage ship(n,ports,fixed,edges);
    Legs current;
    for (auto [a,b,g,v]:input) current.push_back({a,b,g,v});
    int current_cost=ship.price(current,impossible);
    int best=current_cost;Legs champion=current;
    std::mt19937 rng(seed);
    Bays bays;std::vector<std::pair<int,int>> joins;
    auto rebuild=[&](){
        bays=index_bays(current,n);joins.clear();
        for (int a=0;a<int(current.size());++a) for (int b=a+1;b<int(current.size());++b) {
            if (current[a].group!=current[b].group) continue;
            if (current[a].to==current[b].from) joins.emplace_back(a,b);
            if (current[b].to==current[a].from) joins.emplace_back(b,a);
        }
    };
    rebuild();
    int trials=0,verified=0,gains=0,joined=0;
    while (!current.empty() && current_cost<impossible) {
        if (trials%32==0 && std::chrono::duration<double>(Clock::now()-start).count()>=seconds) break;
        ++trials;Legs candidate=current;
        int a=rng()%current.size(),v=1+rng()%(n-1);
        if (!joins.empty() && rng()%4==0) {
            auto [left,right]=joins[rng()%joins.size()];
            switch (rng()%4) {case 0:v=current[left].bay;break;case 1:v=current[right].bay;break;}
            if (!join_at_quay(candidate,bays,left,right,v,rng)) continue;
        } else {
            if (!swap_component(candidate,bays,a,v)) continue;
        }
        // 소폭 오르막은 허용하되, 실제 길을 찾기 전에도 불가능한 후보는 깊이 하한으로 거른다.
        int tolerance=(rng()%64==0)?2:0;
        int ceiling=std::min(best+6,current_cost+tolerance);
        if (ship.floor(candidate)>ceiling) continue;
        ++verified;
        int cost=ship.price(candidate,ceiling);
        if (cost>ceiling || (cost==current_cost && rng()%5!=0)) continue;
        bool removed=candidate.size()<current.size();
        current=std::move(candidate);current_cost=cost;
        if (removed) rebuild(); else bays=index_bays(current,n);
        if (cost<best) {best=cost;champion=current;++gains;if (removed) ++joined;}
    }
    Plan moves;
    if (best<impossible) ship.price(champion,impossible,&moves);
    py::dict out;out["cost"]=best;out["moves"]=moves;out["trials"]=trials;
    out["verified"]=verified;out["gains"]=gains;out["joins_on_improvement"]=joined;return out;
}

PYBIND11_MODULE(chain_engine,m) {m.def("refine",&refine);}
