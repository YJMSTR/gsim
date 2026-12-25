// Offline optimization only. Timings decide *where*, never whether to execute.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
using Times = std::array<int,2>;
struct Node {
    int original;
    bool pinned;
    uint64_t credits;
    Times service;
    std::vector<int> parents;
};
struct Score {
    Times peak{};
    int penalty = 0;
};
constexpr int domain = 8;
int cost(int a,int b) {return a==b ? 0 : a/domain==b/domain ? 80 : 175;}

struct Schedule {
    std::vector<Node> nodes;
    std::vector<int> lane, order;
    std::vector<Times> bank, earliest, finish, back;
    std::vector<int> tail, endOrder;

    explicit Schedule(int n, int w) : nodes(n), lane(n), order(n), bank(w),
        earliest(n), finish(n), back(n), tail(w), endOrder(w) {}

    int remote() const {
        int edges=0;
        for(int t:order) for(int p:nodes[t].parents) edges+=lane[t]!=lane[p];
        return edges;
    }
    // Preserve a linear extension of the original queues and every RTL edge.
    // Filtering this order onto each worker makes every trial acyclic.
    template<bool Record>
    Score score(std::vector<int> &pressure) {
        std::fill(tail.begin(),tail.end(),-1);
        for(int t:order){
            const Node &v=nodes[t]; const int w=lane[t], prev=tail[w];
            Times at=prev<0 ? bank[w] : finish[prev];
            Times pred{prev,prev};
            for(int a=0;a<2;++a) if(earliest[t][a]>at[a]){
                at[a]=earliest[t][a]; if constexpr(Record)pred[a]=-1;
            }
            for(int p:v.parents){
                const int wait=cost(lane[p],w);
                for(int a=0;a<2;++a) if(finish[p][a]+wait>at[a]){
                    at[a]=finish[p][a]+wait; if constexpr(Record)pred[a]=p;
                }
            }
            for(int a=0;a<2;++a)finish[t][a]=at[a]+v.service[a]+(w!=v.original?60:0);
            if constexpr(Record)back[t]=pred;
            tail[w]=t;
        }
        Score result;
        for(int a=0;a<2;++a){
            std::iota(endOrder.begin(),endOrder.end(),0);
            auto time=[&](int w){return tail[w]<0 ? bank[w][a] : finish[tail[w]][a];};
            std::partial_sort(endOrder.begin(),endOrder.begin()+4,endOrder.end(),[&](int u,int v){
                return time(u)!=time(v) ? time(u)>time(v) : u<v;
            });
            result.peak[a]=time(endOrder[0]);
            result.penalty+=8*result.peak[a];
            for(int j=0;j<4;++j){
                int w=endOrder[j]; result.penalty+=time(w);
                if constexpr(Record)for(int t=tail[w];t>=0;t=back[t][a])
                    pressure[t]+=(4-j)*nodes[t].service[a];
            }
        }
        return result;
    }

    void optimize(){
        int initial=remote(), edges=initial, n=nodes.size();
        std::vector<int> pressure(n), candidates;
        std::vector<std::vector<int>> adj(n);
        for(int t:order)for(int p:nodes[t].parents){adj[t].push_back(p);adj[p].push_back(t);}
        for(int step=0;step<=n/24;++step){
            std::fill(pressure.begin(),pressure.end(),0);
            Score start=score<true>(pressure);
            std::cout<<step<<' '<<start.peak[0]<<' '<<start.peak[1]<<' '<<edges<<' '<<start.penalty<<'\n';
            if(step==n/24)break;
            candidates.clear();
            for(int t:order)if(pressure[t]&&!nodes[t].pinned&&lane[t]==nodes[t].original)candidates.push_back(t);
            auto cmp=[&](int u,int v){return pressure[u]!=pressure[v] ? pressure[u]>pressure[v] : u<v;};
            const auto count=std::min<size_t>(32,candidates.size());
            std::partial_sort(candidates.begin(),candidates.begin()+count,candidates.end(),cmp);
            int best=0,task=-1,target=-1,delta=0;
            for(size_t j=0;j<count;++j){
                const int t=candidates[j],old=lane[t],base=old/domain*domain;
                for(int w=base;w<base+domain;++w)if(w!=old){
                    int extra=0;
                    for(int p:adj[t])extra+=(lane[p]!=w)-(lane[p]!=old);
                    if(edges+extra>initial+initial/100)continue;
                    lane[t]=w; Score now=score<false>(pressure);lane[t]=old;
                    if(now.peak[0]>start.peak[0] || now.peak[1]>start.peak[1])continue;
                    const int improvement=start.penalty-now.penalty-20*std::max(extra,0);
                    if(improvement>best){best=improvement;task=t;target=w;delta=extra;}
                }
            }
            if(task<0)break;
            lane[task]=target;edges+=delta;
        }
        assert(edges==remote());
        std::cout<<"owner";
        for(int w:lane)std::cout<<' '<<w;
        std::cout<<'\n';
    }
};
}

int main(){
    int n,w;std::cin>>n>>w;assert(n>0 && w>0 && w<=64 && w%domain==0);
    Schedule s(n,w);
    for(auto &v:s.bank)std::cin>>v[0]>>v[1];
    std::vector<bool> seen(n);
    for(int &t:s.order){
        std::cin>>t;assert(t>=0&&t<n&&!seen[t]);auto &v=s.nodes[t];int count;
        std::cin>>v.original>>v.pinned>>v.credits>>v.service[0]>>v.service[1]>>count;
        assert(v.original>=0&&v.original<w&&count>=0&&v.service[0]>0&&v.service[1]>0);
        s.lane[t]=v.original;v.parents.resize(count);
        for(int &p:v.parents){std::cin>>p;assert(p>=0&&p<n&&seen[p]);}
        for(uint64_t m=v.credits;m;m&=m-1){
            int b=__builtin_ctzll(m);assert(b<w);
            for(int a=0;a<2;++a)s.earliest[t][a]=std::max(s.earliest[t][a],s.bank[b][a]);
        }
        assert(std::cin);seen[t]=true;
    }
    s.optimize();
}
