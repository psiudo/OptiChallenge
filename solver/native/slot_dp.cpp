// 항해의 작업 순서는 유지하고, 선택한 주차 칸의 점유와 한 번의 임시 하역을 다시 결정한다.
#include <algorithm>
#include <chrono>
#include <deque>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <tuple>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
using Slots = vector<int>;
struct Move { int port, demand; Slots path; };
using Plan = vector<Move>;
struct Window { int left, right, unload, reload, demand; Slots cells; };
struct Record { int cost, parent, demand; Slots path; };
struct Search {
    vector<Slots> graph, before;
    Slots destination;
    int fixed, mode, evaluated=0, shortened=0;
    mt19937 rng;
    Clock::time_point deadline;

    Slots path(const Slots& occ, int a, int b) const {
        if (a==b || (b && occ[b]>=0)) return {};
        Slots parent(graph.size(),-1), queue{a};
        parent[a]=a;
        for (size_t i=0;i<queue.size() && parent[b]<0;++i)
            for (int v:graph[queue[i]]) {
                if (parent[v]>=0 || (v && occ[v]>=0) || (!v && a && b)) continue;
                parent[v]=queue[i]; queue.push_back(v);
            }
        if (parent[b]<0) return {};
        Slots p{b};
        while(p.back()!=a) p.push_back(parent[p.back()]);
        reverse(p.begin(),p.end()); return p;
    }
    int cost(const Move& m) const {return fixed+int(m.path.size())-1;}
    void trace(const Plan& plan) {
        Slots occ(graph.size(),-1); before.clear();
        for(const auto& m:plan) {
            before.push_back(occ);
            if(m.path.front()) occ[m.path.front()]=-1;
            if(m.path.back()) occ[m.path.back()]=m.demand;
        }
        before.push_back(occ);
    }
    vector<Window> windows(const Plan& plan) {
        vector<Window> out;
        map<pair<int,int>,deque<int>> waiting;
        for(int i=0;i<int(plan.size());++i) {
            const auto& m=plan[i];
            int a=m.path.front(), b=m.path.back(), first=i;
            auto& q=waiting[{m.port,m.demand}];
            if(a && !b && destination[m.demand]!=m.port){q.push_back(i);continue;}
            bool shore=!a && !q.empty();
            if(shore){first=q.front();q.pop_front();a=plan[first].path.front();}
            if(!a || !b) continue;
            set<int> extras;
            for(int cell:{a,b}) for(int v:graph[cell]) if(v && v!=a && v!=b) extras.insert(v);
            for(int k=first;k<=i;++k) for(int v:plan[k].path)
                if(v && v!=a && v!=b) extras.insert(v);
            // 먼 대체 칸도 일부 넣어 현재 경로에 붙어 있는 차량만 보는 편향을 줄인다.
            Slots far;
            for(int v=1;v<int(graph.size());++v) if(v!=a && v!=b && !extras.count(v)) far.push_back(v);
            shuffle(far.begin(),far.end(),rng);
            for(int k=0;k<min(12,int(far.size()));++k) extras.insert(far[k]);
            extras.insert(-1);
            for(int extra:extras) {
                Slots cells{a}; if(b!=a) cells.push_back(b);
                if(extra>=0) cells.push_back(extra);
                sort(cells.begin(),cells.end());
                auto empty_at=[&](int t){return all_of(cells.begin(),cells.end(),[&](int v){return before[t][v]<0;});};
                int l=first,r=i+1;
                while(l>0 && !empty_at(l)) --l;
                while(r<int(plan.size()) && !empty_at(r)) ++r;
                out.push_back({l,r,shore?first:-1,shore?i:-1,m.demand,cells});
            }
        }
        shuffle(out.begin(),out.end(),rng);
        return out;
    }
    // 출입구에서 먼 칸이 자주 비고 가까운 칸이 오래 점유되면 두 칸의
    // 차량을 항구에 걸쳐 교환할 여지가 있다. 통로의 이웃 칸도 함께 풀어 본다.
    vector<Window> distance_windows(const Plan& plan) {
        int n=graph.size();
        Slots depth(n,-1), queue{0}, uses(n);
        depth[0]=0;
        for(size_t i=0;i<queue.size();++i) for(int v:graph[queue[i]])
            if(depth[v]<0){depth[v]=depth[queue[i]]+1;queue.push_back(v);}
        for(const auto& m:plan) if(!m.path.front() || !m.path.back())
            ++uses[max(m.path.front(),m.path.back())];
        vector<tuple<int,int,int>> pairs;
        for(int a=1;a<n;++a) for(int b=1;b<n;++b) if(depth[a]>depth[b] && uses[a]) {
            int bias=(depth[a]-depth[b])*(uses[a]-uses[b]);
            pairs.emplace_back(4*bias+int(rng()%31),a,b);
        }
        sort(pairs.rbegin(),pairs.rend());
        vector<Slots> sets;
        for(int k=0;k<int(pairs.size());++k) {
            if(k>=160 && rng()%100!=0) continue;
            auto [score,a,b]=pairs[k]; sets.push_back({a,b});
            int neighbor=graph[b][rng()%graph[b].size()];
            if(neighbor && neighbor!=a) sets.push_back({a,b,neighbor});
        }
        for(int a=1;a<n;++a) for(int b:graph[a]) if(a<b) sets.push_back({a,b});
        shuffle(sets.begin(),sets.end(),rng);
        vector<Window> result;
        for(auto cells:sets) {
            if(Clock::now()>=deadline) break;
            sort(cells.begin(),cells.end());
            int start=-1;
            for(int i=0;i<int(plan.size());++i) {
                if(start<0) {
                    if(!binary_search(cells.begin(),cells.end(),plan[i].path.back())) continue;
                    start=i;
                }
                bool empty=all_of(cells.begin(),cells.end(),[&](int v){return before[i+1][v]<0;});
                if(empty){result.push_back({start,i+1,-1,-1,-1,cells});start=-1;}
            }
        }
        shuffle(result.begin(),result.end(),rng);
        return result;
    }
    int improve(Plan& plan,const Window& w) {
        // 상태는 선택한 실제 칸과 하나의 가상 부두 칸에 놓인 수요 ID다.
        auto original=[&](int t) {
            Slots s;
            for(int v:w.cells) s.push_back(before[t][v]);
            s.push_back(w.unload>=0 && w.unload<t && t<=w.reload?w.demand:-1);
            return s;
        };
        vector<Slots> prev{original(w.left)};
        vector<Record> layer{{0,-1,-1,{}}};
        vector<vector<Record>> history;
        int old_cost=0;
        for(int i=w.left;i<w.right;++i) {
            if((i-w.left)%8==0 && Clock::now()>=deadline) return 0;
            const auto& m=plan[i]; old_cost+=cost(m);
            auto base=original(i+1), next=base;
            sort(next.begin(),next.end());
            vector<Slots> states;
            do {
                if((next.back()!=-1 && next.back()!=base.back()) ||
                   (mode==1 && next.back()!=base.back()) || (i+1==w.right && next!=base)) continue;
                states.push_back(next);
            }while(next_permutation(next.begin(),next.end()));
            vector<Record> next_layer(states.size(),{1000000000,-1,-1,{}});
            int a=m.path.front(), b=m.path.back();
            bool ext_a=a && !binary_search(w.cells.begin(),w.cells.end(),a);
            bool ext_b=b && !binary_search(w.cells.begin(),w.cells.end(),b);
            for(int p=0;p<int(prev.size());++p) {
                if(layer[p].parent<0 && i>w.left) continue;
                Slots occ=before[i];
                for(int j=0;j<int(w.cells.size());++j) occ[w.cells[j]]=prev[p][j];
                for(int n=0;n<int(states.size());++n) {
                    int src=ext_a?a:0, dst=ext_b?b:0;
                    int take=ext_a?m.demand:-1, put=ext_b?m.demand:-1;
                    bool ok=true;
                    for(int j=0;j<int(w.cells.size());++j) {
                        int x=prev[p][j],y=states[n][j];
                        if(x==y) continue;
                        if(x>=0){if(src || y>=0){ok=false;break;}src=w.cells[j];take=x;}
                        if(y>=0){if(dst){ok=false;break;}dst=w.cells[j];put=y;}
                    }
                    if(!ok || (src && dst && take!=put)) continue;
                    if(mode==1 && ((!src)!=(!a) || (!dst)!=(!b))) continue;
                    Slots route;
                    if(src || dst) {
                        route=path(occ,src,dst);
                        if(route.empty()) continue;
                    }
                    int c=layer[p].cost+(route.empty()?0:fixed+int(route.size())-1);
                    if(c<next_layer[n].cost) next_layer[n]={c,p,max(take,put),move(route)};
                }
            }
            history.push_back(next_layer); layer=move(next_layer); prev=move(states);
        }
        ++evaluated;
        if(layer[0].cost>=old_cost) return 0;
        Plan patch; int state=0;
        for(int t=w.right-1;t>=w.left;--t) {
            const auto& r=history[t-w.left][state];
            if(!r.path.empty()) patch.push_back({plan[t].port,r.demand,r.path});
            state=r.parent;
        }
        reverse(patch.begin(),patch.end());
        plan.erase(plan.begin()+w.left,plan.begin()+w.right);
        plan.insert(plan.begin()+w.left,patch.begin(),patch.end());
        return old_cost-layer[0].cost;
    }
    void run(Plan& plan) {
        trace(plan);
        for(int i=0;i<int(plan.size());++i) {
            auto& m=plan[i]; auto shortest=path(before[i],m.path.front(),m.path.back());
            if(!shortest.empty() && shortest.size()<m.path.size()){shortened+=m.path.size()-shortest.size();m.path=move(shortest);}
        }
        if(!mode) return;
        while(Clock::now()<deadline) {
            trace(plan); auto choices=windows(plan); bool changed=false;
            for(auto& w:choices) {
                if(Clock::now()>=deadline) return;
                if(improve(plan,w)>0){changed=true;break;}
            }
            if(!changed && mode>=3) {
                auto distances=distance_windows(plan);
                for(auto& w:distances) {
                    if(Clock::now()>=deadline) return;
                    if(improve(plan,w)>0){changed=true;break;}
                }
            }
            if(!changed) break;
        }
    }
};
int main(int argc,char** argv) {
    Search s; int n,e,k,count;
    s.mode=stoi(argv[1]);s.rng.seed(stoul(argv[2]));
    s.deadline=Clock::now()+chrono::milliseconds(stoi(argv[3]));
    cin>>n>>e>>k>>s.fixed>>count; s.graph.resize(n);
    for(int i=0,a,b;i<e;++i){cin>>a>>b;s.graph[a].push_back(b);s.graph[b].push_back(a);}
    s.destination.resize(k);for(auto& d:s.destination)cin>>d;
    Plan plan(count);
    for(auto& m:plan){int l;cin>>m.port>>m.demand>>l;m.path.resize(l);for(auto& v:m.path)cin>>v;}
    s.run(plan);
    cout<<s.evaluated<<" "<<s.shortened<<"\n";
    for(const auto& m:plan){cout<<m.port<<" "<<m.demand;for(int v:m.path)cout<<" "<<v;cout<<"\n";}
}
