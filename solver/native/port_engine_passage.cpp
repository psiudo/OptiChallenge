// 차량의 전체 운송 구간을 하나의 구간으로 보고 두 자리의 구간 묶음을 교환한다.
// 겹치는 구간의 연결 성분을 통째로 바꾸므로 모든 항구의 자리 충돌을 함께 피한다.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Clock = std::chrono::steady_clock;
struct Cargo { int origin, destination, group; };
struct PortState {
    long long extra_cost = 0;
    std::vector<char> opened;
    std::vector<int> through, arriving, leaving;
};

class Calendar {
public:
    int nodes, ports, fixed;
    std::vector<std::vector<int>> graph, parents, children;
    std::vector<int> distance, order;
    std::vector<Cargo> cargo;
    Calendar(int n, int p, int f, const std::vector<std::vector<int>>& edges,
             const std::vector<std::vector<int>>& demands)
        : nodes(n), ports(p), fixed(f), graph(n), parents(n), children(n), distance(n,-1) {
        for (auto e:edges) {graph[e[0]].push_back(e[1]); graph[e[1]].push_back(e[0]);}
        order.push_back(0); distance[0]=0;
        for(size_t i=0;i<order.size();++i) for(int v:graph[order[i]]) if(distance[v]<0) {
            distance[v]=distance[order[i]]+1; order.push_back(v);
        }
        if(int(order.size())!=n) throw std::runtime_error("Disconnected graph");
        for(int v=1;v<n;++v) for(int u:graph[v]) if(distance[u]+1==distance[v]) {
            parents[v].push_back(u); children[u].push_back(v);
        }
        for(size_t k=0;k<demands.size();++k) for(int j=0;j<demands[k][2];++j)
            cargo.push_back({demands[k][0],demands[k][1],int(k)});
    }

    PortState evaluate_port(const std::vector<std::vector<int>>& slots, int port) const {
        PortState s;
        s.opened.assign(nodes,0); s.opened[0]=1;
        s.through.assign(nodes,-1); s.arriving.assign(nodes,-1); s.leaving.assign(nodes,-1);
        for(int n=1;n<nodes;++n) for(int id:slots[n]) {
            auto c=cargo[id];
            if(c.origin<port && port<c.destination) s.through[n]=c.group;
            if(c.origin==port) s.arriving[n]=c.group;
            if(c.destination==port) s.leaving[n]=c.group;
        }
        std::vector<int> cost(nodes), previous(nodes,-1);
        for(int n:order) if(n) {
            int parent=parents[n][0];
            for(int u:parents[n]) if(cost[u]<cost[parent]) parent=u;
            previous[n]=parent;
            cost[n]=cost[parent]+(s.through[n]>=0 ? 2*(fixed+distance[n]):0);
        }
        // 경로를 하나 열 때마다 공유하는 구간의 추가 비용을 0으로 갱신한다.
        for(auto it=order.rbegin();it!=order.rend();++it) {
            int terminal=*it;
            if(s.arriving[terminal]<0 && s.leaving[terminal]<0) continue;
            std::queue<int> changed;
            for(int n=terminal;!s.opened[n];n=previous[n]) {
                s.opened[n]=1;
                if(s.through[n]>=0) s.extra_cost+=2*(fixed+distance[n]);
                cost[n]=0; changed.push(n);
            }
            while(!changed.empty()) {
                int u=changed.front(); changed.pop();
                for(int v:children[u]) {
                    int next=cost[u]+(!s.opened[v] && s.through[v]>=0 ? 2*(fixed+distance[v]):0);
                    if(next<cost[v]) {cost[v]=next; previous[v]=u; changed.push(v);}
                }
            }
        }
        for(int n:order) if(n && s.through[n]<0)
            for(int u:parents[n]) if(s.opened[u]) {s.opened[n]=1;break;}
        return s;
    }

    long long base_cost(const std::vector<std::vector<int>>& slots) const {
        long long value=0;
        for(int n=1;n<nodes;++n) value+=2LL*(fixed+distance[n])*slots[n].size();
        return value;
    }

    using PortMask = std::uint64_t;
    struct BayUse { PortMask through = 0, service = 0, twice = 0; };

    BayUse bay_use(const std::vector<int>& vehicles) const {
        BayUse use;
        for (int id : vehicles) {
            const auto c = cargo[id];
            const PortMask load = PortMask(1) << c.origin;
            const PortMask unload = PortMask(1) << c.destination;
            use.twice |= use.service & (load | unload);
            use.service |= load | unload;
            use.through |= (unload - 1) & ~(load | (load - 1));
        }
        return use;
    }

    // 열려 있는 최단 경로가 모든 작업 칸에 닿는 항구는 추가 이동 비용이 정확히 0이다.
    PortMask blocked_ports(const std::vector<BayUse>& use, PortMask changed,
                           std::vector<PortMask>& reachable) const {
        reachable[0] = changed;
        PortMask blocked = 0;
        for (int v : order) if (v) {
            PortMask incoming = 0;
            for (int u : parents[v]) incoming |= reachable[u];
            reachable[v] = incoming & ~use[v].through;
            blocked |= use[v].service & ~reachable[v];
        }
        return blocked & changed;
    }

    // 비용만 평가할 때 수요 ID와 실제 경로를 만들 필요가 없다.
    long long score_port(const std::vector<BayUse>& use, PortMask port,
                         std::vector<int>& cost, std::vector<int>& parent,
                         std::vector<unsigned char>& open, std::vector<int>& queue) const {
        std::fill(open.begin(), open.end(), 0);
        open[0] = 1;
        cost[0] = 0;
        for (int v : order) if (v) {
            int u = parents[v][0];
            for (int other : parents[v]) if (cost[other] < cost[u]) u = other;
            parent[v] = u;
            cost[v] = cost[u] + ((use[v].through & port) ? 2 * (fixed + distance[v]) : 0);
        }
        long long extra = 0;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            if (!(use[*it].service & port) || open[*it]) continue;
            queue.clear();
            for (int v = *it; !open[v]; v = parent[v]) {
                open[v] = 1;
                if (use[v].through & port) extra += 2 * (fixed + distance[v]);
                cost[v] = 0;
                queue.push_back(v);
            }
            for (size_t i = 0; i < queue.size(); ++i) {
                const int u = queue[i];
                for (int v : children[u]) {
                    const int next = cost[u] + ((!open[v] && (use[v].through & port)) ? 2 * (fixed + distance[v]) : 0);
                    if (next < cost[v]) {
                        cost[v] = next;
                        parent[v] = u;
                        queue.push_back(v);
                    }
                }
            }
        }
        return extra;
    }

    // 통과 차량을 그대로 둔 채 선내 모든 간선으로 최단 우회로를 찾는다.
    // 두 번 작업하는 칸(하역 뒤 승선)은 우회 거리도 두 번 낸다.
    long long detour(const std::vector<BayUse>& use, PortMask port, long long ceiling,
                     std::vector<int>& length, std::vector<int>& parent, std::vector<int>& visits) const {
        std::fill(length.begin(), length.end(), -1);
        length[0] = 0;
        visits.clear();
        visits.push_back(0);
        for (size_t i=0; i<visits.size(); ++i) {
            int v=visits[i];
            for (int u:graph[v]) if (length[u]<0 && !(use[u].through & port)) {
                length[u]=length[v]+1;
                parent[u]=v;
                visits.push_back(u);
            }
        }
        long long extra=0;
        for (int v:order) if (use[v].service & port) {
            if (length[v]<0) return ceiling;
            extra+=(length[v]-distance[v])*(1+bool(use[v].twice & port));
            if (extra>=ceiling) return ceiling;
        }
        return extra;
    }

    py::dict solve(double seconds, int seed, int group_count, bool components,
                   const std::vector<std::vector<int>>& supplied, const std::vector<int>& marker,
                   const std::vector<int>& witness_parent, int target, int iterations,
                   bool flexible) const {
        auto started=Clock::now();
        std::mt19937 rng(seed);
        std::vector<std::vector<int>> slots(nodes),best_slots;
        std::vector<int> sequence(cargo.size()),release(nodes);
        std::iota(sequence.begin(),sequence.end(),0);
        std::stable_sort(sequence.begin(),sequence.end(),[&](int a,int b){
            if(cargo[a].origin!=cargo[b].origin) return cargo[a].origin<cargo[b].origin;
            return cargo[a].destination>cargo[b].destination;
        });
        for(int id:sequence) {
            int selected=-1;
            for(int n:order) if(n && release[n]<=cargo[id].origin) {selected=n;break;}
            if(selected<0) throw std::runtime_error("Capacity exceeded");
            slots[selected].push_back(id);release[selected]=cargo[id].destination;
        }
        std::vector<long long> port_cost(ports),best_port_cost;
        long long current=base_cost(slots);
        for(int p=0;p<ports;++p) {port_cost[p]=evaluate_port(slots,p).extra_cost;current+=port_cost[p];}
        // 한 항구의 적재 차량을 먼저 묶고, 가까운 자리 집합 안에서 늦게 내릴 차를 깊게 둔다.
        std::vector<std::vector<int>> batch_slots(nodes);
        std::fill(release.begin(),release.end(),0);
        for(int p=0;p<ports;++p) {
            std::vector<int> incoming,available;
            for(int id:sequence) if(cargo[id].origin==p) incoming.push_back(id);
            for(int n:order) if(n && release[n]<=p) available.push_back(n);
            if(available.size()<incoming.size()) throw std::runtime_error("Capacity exceeded");
            available.resize(incoming.size());
            for(size_t j=0;j<incoming.size();++j) {
                int id=incoming[j],n=available[available.size()-1-j];
                batch_slots[n].push_back(id);release[n]=cargo[id].destination;
            }
        }
        long long batch_cost=base_cost(batch_slots);
        std::vector<long long> batch_port_cost(ports);
        for(int p=0;p<ports;++p) {batch_port_cost[p]=evaluate_port(batch_slots,p).extra_cost;batch_cost+=batch_port_cost[p];}
        if(batch_cost<current) {slots=batch_slots;current=batch_cost;port_cost=batch_port_cost;}
        // marker: -2 = 자유 칸, -1 = 통과 차를 금지한 통로, 나머지는 하역할 수요 ID.
        auto compatible=[&](int bay,const std::vector<int>& ids){
            if(marker.empty() || marker[bay]==-2)return true;
            bool found=marker[bay]==-1;
            for(int id:ids){
                auto c=cargo[id];
                if(c.origin<target && target<c.destination)return false;
                if(c.destination==target && c.group==marker[bay])found=true;
            }
            return found;
        };
        if(!supplied.empty()){
            if(int(supplied.size())!=nodes || int(marker.size())!=nodes ||
               int(witness_parent.size())!=nodes)throw std::invalid_argument("layout dimensions");
            slots=supplied;std::vector<int> counts(cargo.size());
            if(!slots[0].empty())throw std::invalid_argument("occupied gate");
            for(int v=1;v<nodes;++v){
                std::vector<bool> used(ports);
                for(int id:slots[v]){
                    if(id<0 || id>=int(cargo.size()) || ++counts[id]!=1)throw std::invalid_argument("cargo id");
                    for(int p=cargo[id].origin;p<cargo[id].destination;++p){
                        if(used[p])throw std::invalid_argument("overlap");
                        used[p]=true;
                    }
                }
                if(!compatible(v,slots[v]))throw std::invalid_argument("blocked witness");
                if(marker[v]!=-2 && std::find(parents[v].begin(),parents[v].end(),witness_parent[v])==parents[v].end())
                    throw std::invalid_argument("witness parent");
            }
            if(std::find(counts.begin(),counts.end(),0)!=counts.end())throw std::invalid_argument("missing cargo");
            current=base_cost(slots);
            for(int p=0;p<ports;++p){port_cost[p]=evaluate_port(slots,p).extra_cost;current+=port_cost[p];}
        }
        // 표식 차량의 신원은 유지한다. 유연한 모드에서는 칸과 출구 경로를 같이 갱신한다.
        std::vector<char> marked(cargo.size(),0);
        if(flexible)for(int v=1;v<nodes;++v)if(marker[v]>=0)
            for(int id:slots[v])if(cargo[id].group==marker[v])marked[id]=1;
        auto signature=[&](const std::vector<int>& ids){
            int state=-1;
            for(int id:ids){
                auto c=cargo[id];
                if(c.origin<target && target<c.destination)return -2;
                if(marked[id])state=c.group;
            }
            return state;
        };
        std::vector<int> state(nodes,-1);
        if(flexible)for(int v=1;v<nodes;++v)state[v]=signature(slots[v]);
        auto exits=[&](std::vector<int>& parent){
            parent.assign(nodes,-1);parent[0]=0;
            for(int v:order)if(v && state[v]!=-2){
                for(int u:parents[v])if(parent[u]>=0){parent[v]=u;break;}
                if(state[v]>=0 && parent[v]<0)return false;
            }
            return true;
        };
        long long best=current,initial=current;
        best_slots=slots;best_port_cost=port_cost;
        int trials=0,accepted=0,improvements=0,last_restart=0;
        if (ports > 64) throw std::invalid_argument("This port-mask experiment supports at most 64 ports");
        std::vector<BayUse> use(nodes);
        auto refresh = [&]() { for (int v = 1; v < nodes; ++v) use[v] = bay_use(slots[v]); };
        refresh();
        std::vector<int> detour_length(nodes), detour_parent(nodes), visits;
        // 초기 해와 이후 해는 동일한 비용 함수로 비교한다.
        current=base_cost(slots);
        for(int p=0;p<ports;++p) {
            if(port_cost[p]) port_cost[p]=detour(use,PortMask(1)<<p,port_cost[p],detour_length,detour_parent,visits);
            current+=port_cost[p];
        }
        best=initial=current;
        best_port_cost=port_cost;
        std::vector<PortMask> reachable(nodes);
        std::vector<int> path_cost(nodes), path_parent(nodes), queue;
        std::vector<unsigned char> open(nodes);
        queue.reserve(nodes);
        std::uniform_real_distribution<double> uniform(0,1);
        auto fraction=[&](){return iterations>=0 ? double(trials)/std::max(1,iterations) :
            std::chrono::duration<double>(Clock::now()-started).count()/std::max(0.001,seconds);};
        while(fraction()<1 && iterations!=0) {
            ++trials;
            int a=1+rng()%(nodes-1),b=1+rng()%(nodes-1);
            if(uniform(rng)<0.55 && !graph[a].empty()) b=graph[a][rng()%graph[a].size()];
            if(!b || a==b || (slots[a].empty() && slots[b].empty())) continue;
            auto old_a=slots[a],old_b=slots[b];
            std::vector<int> left,right;
            if(!components || rng()%5==0) {left=old_b;right=old_a;}
            else {
                std::vector<int> all=old_a;all.insert(all.end(),old_b.begin(),old_b.end());
                std::vector<char> chosen(all.size());chosen[rng()%all.size()]=1;
                bool changed=true;
                while(changed) {
                    changed=false;
                    for(size_t i=0;i<all.size();++i) if(chosen[i])
                        for(size_t j=0;j<all.size();++j) if(!chosen[j]) {
                            auto x=cargo[all[i]],y=cargo[all[j]];
                            if(x.origin<y.destination && y.origin<x.destination) {
                                chosen[j]=1;changed=true;
                            }
                        }
                }
                for(size_t i=0;i<all.size();++i)
                    ((i<old_a.size())!=bool(chosen[i]) ? left:right).push_back(all[i]);
            }
            int previous_a=state[a],previous_b=state[b];
            if(flexible){
                state[a]=signature(left);state[b]=signature(right);
                if(state[a]!=previous_a || state[b]!=previous_b){
                    std::vector<int> parent;
                    if(!exits(parent)){state[a]=previous_a;state[b]=previous_b;continue;}
                }
            } else if(!compatible(a,left) || !compatible(b,right))continue;
            slots[a]=left;slots[b]=right;
            long long candidate=current + 2LL*(distance[a]-distance[b])*(int(left.size())-int(old_a.size()));
            std::vector<long long> next_cost=port_cost;
            const auto before_a = use[a], before_b = use[b];
            use[a] = bay_use(left);
            use[b] = bay_use(right);
            PortMask changed = (before_a.through ^ use[a].through) | (before_b.through ^ use[b].through)
                             | (before_a.service ^ use[a].service) | (before_b.service ^ use[b].service)
                             | (before_a.twice ^ use[a].twice) | (before_b.twice ^ use[b].twice);
            const PortMask blocked = changed ? blocked_ports(use, changed, reachable) : 0;
            while (changed) {
                const int p = __builtin_ctzll(changed);
                const PortMask bit = PortMask(1) << p;
                next_cost[p] = (blocked & bit) ? score_port(use, bit, path_cost, path_parent, open, queue) : 0;
                if (next_cost[p]) next_cost[p]=detour(use,bit,next_cost[p],detour_length,detour_parent,visits);
                candidate += next_cost[p] - port_cost[p];
                changed &= changed - 1;
            }
            double phase=std::fmod(fraction()*6.0,1.0);
            // 거리 2~6의 교환이 의미 있는 후반에는 고정비 규모의 재가열을 줄인다.
            double progress=fraction();
            double peak=std::max(5.0,1.25*fixed*std::pow(0.045,progress));
            double temperature=std::max(0.55,peak*std::pow(0.009,phase));
            if(candidate<=current || uniform(rng)<std::exp(double(current-candidate)/temperature)) {
                current=candidate;port_cost=next_cost;++accepted;
                if(current<best) {best=current;best_slots=slots;best_port_cost=port_cost;++improvements;}
            } else {slots[a]=old_a;slots[b]=old_b;state[a]=previous_a;state[b]=previous_b;use[a]=before_a;use[b]=before_b;}
            int restart=int(fraction()*6.0);
            if(restart>last_restart) {
                slots=best_slots;port_cost=best_port_cost;current=best;last_restart=restart;
                refresh();
                if(flexible)for(int v=1;v<nodes;++v)state[v]=signature(slots[v]);
            }
        }
        auto final_marker=marker,final_parent=witness_parent;
        if(flexible){
            for(int v=1;v<nodes;++v)state[v]=signature(best_slots[v]);
            if(!exits(final_parent))throw std::logic_error("lost discharge witness");
            final_marker.assign(nodes,-2);
            for(int v=1;v<nodes;++v)if(state[v]>=0){
                final_marker[v]=state[v];
                for(int u=final_parent[v];u>0;u=final_parent[u])
                    if(final_marker[u]==-2)final_marker[u]=-1;
            }
        }
        for(int v=1;v<nodes;++v) use[v]=bay_use(best_slots[v]);
        py::dict solution;
        for(int p=0;p<ports;++p) {
            auto s=evaluate_port(best_slots,p);
            if(s.extra_cost>0 && detour(use,PortMask(1)<<p,s.extra_cost,detour_length,detour_parent,visits)<s.extra_cost) {
                py::list moves;
                std::vector<std::vector<int>> paths(nodes);
                paths[0]={0};
                for(int v:visits) if(v) {
                    paths[v]=paths[detour_parent[v]]; paths[v].push_back(v);
                    if(s.leaving[v]>=0) {
                        auto path=paths[v];std::reverse(path.begin(),path.end());
                        moves.append(py::make_tuple(path,s.leaving[v]));
                    }
                }
                for(auto it=visits.rbegin();it!=visits.rend();++it)
                    if(s.arriving[*it]>=0) moves.append(py::make_tuple(paths[*it],s.arriving[*it]));
                solution[py::int_(p)]=moves;
                continue;
            }
            std::vector<std::vector<int>> paths(nodes);paths[0]={0};
            for(int n:order) if(n && s.opened[n]) {
                int prev=-1;for(int u:parents[n]) if(s.opened[u]) {prev=u;break;}
                if(p==target && !final_marker.empty() && final_marker[n]!=-2)prev=final_parent[n];
                if(prev<0) throw std::runtime_error("Disconnected corridor");
                paths[n]=paths[prev];paths[n].push_back(n);
            }
            py::list moves;
            for(int n:order) if(n) {
                int group=s.leaving[n]>=0?s.leaving[n]:(s.opened[n]?s.through[n]:-1);
                if(group>=0) {auto path=paths[n];std::reverse(path.begin(),path.end());moves.append(py::make_tuple(path,group));}
            }
            for(auto it=order.rbegin();it!=order.rend();++it) if(*it) {
                int n=*it,group=s.arriving[n]>=0?s.arriving[n]:(s.opened[n]?s.through[n]:-1);
                if(group>=0) moves.append(py::make_tuple(paths[n],group));
            }
            solution[py::int_(p)]=moves;
        }
        std::vector<std::vector<int>> layout(group_count);
        for(int n=1;n<nodes;++n) for(int id:best_slots[n]) layout[cargo[id].group].push_back(n);
        py::dict result;result["solution"]=solution;result["total_cost"]=best;result["initial_cost"]=initial;
        result["layout"]=layout;result["trials"]=trials;result["accepted"]=accepted;result["improvements"]=improvements;
        result["slots"]=best_slots;result["marker"]=final_marker;result["parent"]=final_parent;return result;
    }
};

PYBIND11_MODULE(port_engine,module) {
    py::class_<Calendar>(module,"Ship",py::module_local()).def(py::init<int,int,int,const std::vector<std::vector<int>>&,
        const std::vector<std::vector<int>>&>()).def("solve",&Calendar::solve);
}
