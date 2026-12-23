// 같은 항구에서 비울 칸을 먼저 정하면 통로 선택과 차량 작업 순서를 함께 복원할 수 있다.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
using Clock = std::chrono::steady_clock;
using List = std::vector<int>;
using Deck = List;
using Move = std::pair<List, int>;
using Port = std::vector<Move>;
using Voyage = std::vector<Port>;
using States = std::vector<Deck>;
constexpr int INF = 100000000;

struct Visit {
    List parent, distance, order;
};

struct Exchange {
    int start, end, x, y, bound;
    unsigned tie;
};

class Discharge {
    std::vector<List> graph;
    int fee, n, ports;
    List destination, depth;
    std::mt19937 rng;
    Clock::time_point end_time;
    bool expired() const { return Clock::now() >= end_time; }

    Visit tree(const List& stay) const {
        Visit t{List(n,-1), List(n,INF), {0}};
        t.parent[0]=0; t.distance[0]=0;
        for (size_t k=0; k<t.order.size(); ++k) {
            int u=t.order[k];
            for (int v:graph[u]) if (t.parent[v]<0 && !stay[v]) {
                t.parent[v]=u; t.distance[v]=t.distance[u]+1; t.order.push_back(v);
            }
        }
        return t;
    }

    int price(const Port& actions) const {
        int total=0;
        for (const auto& move:actions) total+=fee+int(move.first.size())-1;
        return total;
    }

    // 남아 있을 차만 장애물이다. 입구부터 깊이가 증가하는 순서로 내리고 역순으로 싣는다.
    int arrange(const Deck& before,const Deck& after,const List& lift,Port* actions=nullptr) const {
        List stay(n);
        for (int v=1;v<n;++v) stay[v]=before[v]>=0 && before[v]==after[v] && !lift[v];
        auto t=tree(stay);
        int total=0;
        for (int v=1;v<n;++v) if (!stay[v] && (before[v]>=0 || after[v]>=0)) {
            if (t.parent[v]<0) return INF;
            total+=((before[v]>=0)+(after[v]>=0))*(fee+t.distance[v]);
        }
        if (!actions) return total;
        actions->clear();
        auto move=[&](int v,bool unload) {
            if (stay[v] || (unload?before[v]:after[v])<0) return;
            List road{v};
            while (road.back()) road.push_back(t.parent[road.back()]);
            if (!unload) std::reverse(road.begin(),road.end());
            actions->emplace_back(std::move(road), unload?before[v]:after[v]);
        };
        for (int v:t.order) if(v) move(v,true);
        for (auto i=t.order.rbegin();i!=t.order.rend();++i) if(*i) move(*i,false);
        return total;
    }

    // 경로가 없는 작업 칸을 잇는다. 지나가는 차량을 잠시 내렸다 다시 싣는 고정비도 반영한다.
    List open_routes(const Deck& before,const Deck& after,bool far_first) const {
        List lift(n),stay(n),service;
        for(int v=1;v<n;++v) {
            stay[v]=before[v]>=0 && before[v]==after[v];
            if(before[v]!=after[v]) service.push_back(v);
        }
        std::stable_sort(service.begin(),service.end(),[&](int a,int b){
            return far_first?depth[a]>depth[b]:depth[a]<depth[b];
        });
        for(int target:service) {
            if(expired()) break;
            if(tree(stay).parent[target]>=0) continue;
            List distance(n,INF),parent(n,-1);
            using Item=std::pair<int,int>;
            std::priority_queue<Item,std::vector<Item>,std::greater<Item>> queue;
            distance[0]=0; queue.emplace(0,0);
            while(!queue.empty()){
                auto [d,u]=queue.top();queue.pop();
                if(d!=distance[u]) continue;
                if(u==target) break;
                for(int v:graph[u]){
                    int next=d+1+(stay[v]?2*(fee+depth[v]):0);
                    if(next<distance[v]){
                        distance[v]=next;parent[v]=u;queue.emplace(next,v);
                    }
                }
            }
            for(int v=target;v>0;v=parent[v]) if(stay[v]){lift[v]=1;stay[v]=0;}
        }
        return lift;
    }

    int empty_cost(const Deck& a,const Deck& b) const {
        int cost=0;
        for(int v=1;v<n;++v) if(a[v]!=b[v]) cost+=((a[v]>=0)+(b[v]>=0))*(fee+depth[v]);
        return cost;
    }

    // q번 입항 배치와 r번 출항 배치를 고정한다. q에서 내릴 차는 원래 칸에서 먼저 내린다.
    // 두 칸을 바꾸는 것은 q부터 r 직전까지의 출항 스냅숏뿐이다.
    bool free_to_change(const States& states,int p,int v) const {
        int g=states[p][v];return g<0 || destination[g]==p;
    }

    std::vector<Exchange> windows(const States& states,const List& costs) {
        std::vector<List> starts(ports+1,List(n));
        List slack(ports+1);
        for(int p=0;p<ports;++p) {
            for(int v=1;v<n;++v)
                starts[p+1][v]=starts[p][v]+(states[p+1][v]>=0 && states[p][v]!=states[p+1][v]);
            slack[p+1]=slack[p]+costs[p]-empty_cost(states[p],states[p+1]);
        }
        std::vector<Exchange> candidates;
        for(int q=1;q+1<ports;++q) for(int r=q+1;r<ports;++r) {
            List eligible;
            for(int v=1;v<n;++v)
                if(free_to_change(states,q,v) && free_to_change(states,r,v)) eligible.push_back(v);
            for(size_t i=0;i<eligible.size();++i) for(size_t j=0;j<i;++j) {
                int x=eligible[i],y=eligible[j];
                int nx=starts[r][x]-starts[q][x], ny=starts[r][y]-starts[q][y];
                if(!nx && !ny) continue;
                int bound=2*(depth[y]-depth[x])*(nx-ny) - (slack[r+1]-slack[q]);
                if(bound<0) candidates.push_back({q,r,x,y,bound,static_cast<unsigned>(rng())});
            }
            if(expired()) return {};
        }
        std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){
            return std::tie(a.bound,a.tie)<std::tie(b.bound,b.tie);
        });
        return candidates;
    }

    void swap_window(States& states,const Exchange& e) const {
        for(int i=e.start+1;i<=e.end;++i) std::swap(states[i][e.x],states[i][e.y]);
    }

public:
    Discharge(int nodes,int p,int f,const std::vector<std::pair<int,int>>& edges,
              const List& dest,int seed,double seconds): graph(nodes),fee(f),n(nodes),ports(p),
              destination(dest),rng(seed),end_time(Clock::now()+std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(seconds))) {
        for(auto [a,b]:edges){graph[a].push_back(b);graph[b].push_back(a);}
        depth=tree(List(n)).distance;
    }

    py::dict run(Voyage plan,bool allow_exchange) {
        States states(ports+1,Deck(n,-1));
        List costs(ports),incumbent(ports),zero(n);
        py::list port_log, edits;
        int original_moves=0;
        for(int p=0;p<ports;++p) {
            auto& before=states[p];auto& after=states[p+1];after=before;
            List touched(n);
            for(auto& [path,g]:plan[p]) {
                int a=path.front(),b=path.back();
                if(a) {after[a]=-1;touched[a]=1;}
                if(b) after[b]=g;
            }
            original_moves+=plan[p].size();
            incumbent[p]=costs[p]=price(plan[p]);
            List source_lift(n);
            for(int v=1;v<n;++v) source_lift[v]=(before[v]>=0 && before[v]==after[v] && touched[v]);
            int direct=arrange(before,after,zero);
            List best_lift;
            bool found=false;
            auto consider=[&](const List& lift){
                int c=arrange(before,after,lift);
                if(c<costs[p]){costs[p]=c;best_lift=lift;found=true;}
            };
            consider(zero);
            if(direct==INF || std::accumulate(source_lift.begin(),source_lift.end(),0)>0) {
                consider(source_lift);
                if(!expired()) for(bool far:{false,true}) {
                    auto opened=open_routes(before,after,far);
                    consider(opened);
                    for(int v=1;v<n && !expired();++v) if(opened[v]){
                        opened[v]=0;
                        if(arrange(before,after,opened)==INF) opened[v]=1;
                    }
                    consider(opened);
                }
            }
            if(found) arrange(before,after,best_lift,&plan[p]);
            py::dict log;
            log["port"]=p;log["old"]=incumbent[p];log["fixed"]=costs[p];
            log["no_lift_cost"]=direct==INF?-1:direct;log["empty"]=empty_cost(before,after);
            port_log.append(log);
        }

        int vehicles=0;
        for(int p=0;p<ports;++p)for(int v=1;v<n;++v) {
            int g=states[p+1][v];if(g>=0 && g!=states[p][v]) ++vehicles;
        }
        // 일정 교환은 임시 하역 없는 직접 운송에서만 빈 칸의 경계를 보장한다.
        bool clean=true;
        for(int p=0;p<ports;++p) for(int v=1;v<n;++v) {
            int g=states[p][v];if(g>=0 && states[p+1][v]!=g && destination[g]!=p) clean=false;
        }
        int tested=0;
        if(clean && original_moves==2*vehicles && allow_exchange){
            while(!expired()){
                auto candidates=windows(states,costs);
                bool improved=false;
                for(const auto& e:candidates){
                    if(expired()) break;
                    ++tested;swap_window(states,e);
                    int delta=0;
                    for(int p=e.start;p<=e.end;++p){
                        int next=arrange(states[p],states[p+1],zero);
                        if(next==INF){delta=INF;break;}
                        delta+=next-costs[p];
                    }
                    if(delta<0) {
                        for(int p=e.start;p<=e.end;++p)
                            costs[p]=arrange(states[p],states[p+1],zero,&plan[p]);
                        edits.append(py::make_tuple(e.start,e.end,e.x,e.y,-delta));
                        improved=true;break;
                    }
                    swap_window(states,e);
                }
                if(!improved)break;
            }
        }
        py::dict out;
        out["moves"]=plan;out["cost"]=std::accumulate(costs.begin(),costs.end(),0);
        int fixed=0;for(auto e:port_log) fixed+=py::cast<int>(e.cast<py::dict>()["fixed"]);
        out["fixed_cost"]=fixed;out["ports"]=port_log;out["exchanges"]=edits;out["tested"]=tested;
        return out;
    }
};

PYBIND11_MODULE(discharge_engine, m) {
    m.def("replan",[](int n,int ports,int fee,const std::vector<std::pair<int,int>>& edges,
                      const List& dest,const Voyage& plan,int seed,double seconds,bool exchange){
        return Discharge(n,ports,fee,edges,dest,seed,seconds).run(plan,exchange);
    });
}
