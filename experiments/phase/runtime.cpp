#include "SimTop.h"
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <immintrin.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using Model=SSimTop;
using Byte=unsigned char;
using U=uint64_t;
using Fn=void(Model::*)();
using Body=void(*)(Model*);
using Check=int(*)(Model*);
struct Op {U local; unsigned first,last; uint16_t id,slot; U state;};
struct Row {unsigned base,first,last; U mask;};
struct Edge {unsigned off;uint16_t target;Byte expected,pad;};
static_assert(sizeof(Edge)==8);
#include "schedule.inc"
#include "selected.inc"
#include "spindle.h"
#include "transfers.inc"
static_assert(W==Model::kMtWorkerCount && N==Model::kMtBubbleTaskCount);
extern "C" {
extern const Byte ph_expected[];
extern const Edge ph_edges[];
void __real__ZN7SSimTop4stepEv(Model*);
void __real__ZN7SSimTop7mtStartEv(Model*);
}
#ifdef IND_AUDIT
void trace_begin(Model*);
void trace_end(Model*);
void trace_close();
#endif

namespace {
enum Mode { Warm, Serial, Native, Phase };
Mode mode=Warm;
U first,span,beginStamp,endStamp;
cpu_set_t allowed;
unsigned cpu[W];
bool probe;
inline void require(bool ok){if(!ok) std::abort();}
inline U now(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return U(t.tv_sec)*1000000000+t.tv_nsec;}
Spindle team;
#ifdef IND_AUDIT
std::atomic<U> assisted{},transfers{};
#endif
extern "C" void spindle_group(void* model,unsigned site){
#ifdef SPINDLE_PARALLEL
    team.run(model,groups,site,parts[site]);
#else
    for(unsigned i=0;i<parts[site];++i)groups[site][i](model);
#endif
#ifdef IND_AUDIT
    inspect_group(model,site);
    transfers.fetch_add(1,std::memory_order_relaxed);
#endif
}
struct alignas(64) Ticket {std::atomic<U> gen{0};};
Ticket published[Slots],finished[W];
// Any number of ordered predecessors may reject the same consumer. No clear
// races: only the current epoch can be written before the next full join.
std::atomic<U> reject[N]{};
struct alignas(64) Stats {
    U dense=0,fast=0,miss=0,local=0,tiles=0,faults=0,bank=0,checks=0,issue=0,spin=0,active=0;
};
Stats counters[W];
struct TaskStats { U runs=0,fast=0,ns=0,check=0; } taskStats[N];
inline Byte* bytes(Model* d){return reinterpret_cast<Byte*>(d);}
#ifdef IND_AUDIT
struct Need {unsigned id,from,to;};
std::vector<Need> assumptions[N];
std::vector<Byte> reference;
void initAudit(){
    FILE* f=fopen(getenv("PH_NEED"),"rb");require(f);
    Need entry;
    while(fread(&entry,sizeof(entry),1,f)){
        require(entry.id<N && entry.from<entry.to && entry.to<=sizeof(Model));
        assumptions[entry.id].push_back(entry);
    }
    require(feof(f)&&!fclose(f));
    f=fopen(getenv("PH_PATTERN"),"rb");require(f);
    require(!fseek(f,0,SEEK_END));auto size=ftell(f)/2;rewind(f);
    reference.resize(size);require(fread(reference.data(),1,size,f)==size_t(size)&&!fclose(f));
}
inline void validate(Model* d,unsigned t){
    for(auto &r:assumptions[t]){
        require(r.to<=reference.size());
        if(memcmp(bytes(d)+r.from,reference.data()+r.from,r.to-r.from)){
            fprintf(stderr,"phase invalid certificate at cycle %lu task %u offset %u:%u\n",d->cycles,t,r.from,r.to);abort();
        }
    }
}
#endif

[[gnu::cold,gnu::noinline]] void invalidate(const Byte* base,unsigned a,unsigned b,U gen){
    for(;a<b;++a){
        auto &e=ph_edges[a];
        if(base[e.off]!=e.expected) reject[e.target].store(gen,std::memory_order_relaxed);
    }
}
inline void deferred(Model* d,unsigned t){
    if(diagnostic[t]&&!mtDeferredEvents.empty()){
        auto &out=d->mtDeferredEventsByWorker[logical[t]];
        for(auto &e:mtDeferredEvents)out.push_back(std::move(e));
        mtDeferredEvents.clear();
    }
}

template<bool Profile>void execute(Model* d,unsigned w,U gen){
    auto &stats=counters[w]; U started=0,updated=0;
    if constexpr(Profile)started=now();
    (d->*update[w])();
    if constexpr(Profile){updated=now();stats.bank+=updated-started;}
    for(unsigned i=qbegin[w];i<qbegin[w+1];++i){
        const auto &r=qrows[i];
        auto value=_mm512_loadu_si512(bytes(d)+r.base);
        auto expect=_mm512_load_si512(ph_expected+size_t(i)*64);
        if(__builtin_expect(_mm512_mask_cmpneq_epi8_mask(r.mask,value,expect)!=0,0)){
            invalidate(bytes(d),r.first,r.last,gen);
            if constexpr(Profile)++stats.faults;
        }
    }
    if constexpr(Profile){stats.tiles+=qbegin[w+1]-qbegin[w];stats.checks+=now()-updated;}
    published[w].gen.store(gen,std::memory_order_release);
    U acquired=U{1}<<w,done=0;
    auto ready=[&](const Op &op){
        for(unsigned i=op.first;i<op.last;++i)if(published[joins[i]].gen.load(std::memory_order_acquire)!=gen)return false;
        for(U m=op.state&~acquired;m;m&=m-1){
            if(published[__builtin_ctzll(m)].gen.load(std::memory_order_acquire)!=gen)return false;
            acquired|=m&-m;
        }
        return true;
    };
    auto call=[&](const Op& op){
        unsigned t=op.id; U start=0,checked=0;
        if constexpr(Profile)start=now();
        auto run=body[t];bool ok=run&&reject[t].load(std::memory_order_relaxed)!=gen;
        if(ok&&guard[t]&&!guard[t](d)){
            ok=false;
            if constexpr(Profile)++stats.local;
        }
        if constexpr(Profile){checked=now();stats.checks+=checked-start;taskStats[t].check+=checked-start;}
        if(ok){
#ifdef IND_AUDIT
            validate(d,t);
#endif
            run(d);
        }else{
            (d->*original[t])();
            if(run && spill[t]!=spill[t+1])invalidate(bytes(d),spill[t],spill[t+1],gen);
        }
        deferred(d,t);
        if constexpr(Profile){
            U elapsed=now()-checked; stats.issue+=elapsed;stats.fast+=ok;stats.dense+=!run;stats.miss+=run&&!ok;
            taskStats[t].runs++;taskStats[t].fast+=ok;taskStats[t].ns+=elapsed;
        }
        if(op.slot)published[op.slot].gen.store(gen,std::memory_order_release);
    };
    for(unsigned head=lane[w];head<lane[w+1];){
        const auto &op=plan[head];
        if(!ready(op)){
            bool issued=false;
            for(U m=~done&65535;m;m&=m-1){
                unsigned delta=1+__builtin_ctzll(m);
                if(head+delta>=lane[w+1])break;
                const auto &next=plan[head+delta];
                if(!(next.local&(~(done<<1)<<(64-delta)))&&ready(next)){
                    call(next);done|=m&-m;issued=true;break;
                }
            }
            if(issued)continue;
            U wait=0;if constexpr(Profile)wait=now();
#ifdef SPINDLE_PARALLEL
            // Never claim from a busy lane or before the normal ready scan.
            // Helpers only perform bounded, synchronous leaf operations.
            while(!ready(op)){
                if(team.assist(d,groups)){
#ifdef IND_AUDIT
                    assisted.fetch_add(1,std::memory_order_relaxed);
#endif
                }else{
                    for(unsigned spin=0;spin<8;++spin){_mm_pause();if(ready(op))break;}
                }
            }
#else
            do{_mm_pause();}while(!ready(op));
#endif
            if constexpr(Profile)stats.spin+=now()-wait;
        }
        call(op);unsigned retired=1+__builtin_ctzll(~done);head+=retired;done>>=retired;
    }
    require(mtDeferredEvents.empty());
    if constexpr(Profile)stats.active+=now()-started;
    finished[w].gen.store(gen,std::memory_order_release);
}
void pin(unsigned w){
    cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu[w],&mask);
    require(!sched_setaffinity(0,sizeof(mask),&mask)&&sched_getcpu()==int(cpu[w]));
}
void worker(Model* d,unsigned w){
    pin(w);U last=0;d->mtReadyWorkers.fetch_add(1,std::memory_order_release);
    for(;;){
        U gen=d->mtGeneration.load(std::memory_order_acquire);
        if(d->mtStop.load(std::memory_order_acquire))return;
        if(gen==last){_mm_pause();continue;}
        if(probe)execute<true>(d,w,gen);else execute<false>(d,w,gen);
        last=gen;
    }
}
void begin(Model* d){
    require(!d->mtBubbleProfile&&!d->reset&&!d->mtAnyAsyncResetAsserted());
    if(mode==Native){__real__ZN7SSimTop7mtStartEv(d);require(sched_getcpu()==int(cpu[0]));}
    if(mode==Phase){
        for(unsigned w=1;w<W;++w)d->mtThreads.emplace_back(worker,d,w);
        pin(0);while(d->mtReadyWorkers.load(std::memory_order_acquire)!=int(W)-1)_mm_pause();
    }
#ifdef IND_AUDIT
    if(mode==Phase)initAudit();
    trace_begin(d);
#endif
    beginStamp=now();
}
void forkAtRest(Model* d){
    // The stock team performs reset and warmup. Join it before fork; reset only
    // scheduler bookkeeping, never Q/D, memory, callbacks or reference state.
    d->mtStopWorkers();
    require(!sched_setaffinity(0,sizeof(allowed),&allowed));
    d->mtStop=false;d->mtReadyWorkers=0;d->mtGeneration=0;
    for(auto &slot:d->mtReadyTokens)slot.value=0;
    for(auto &slot:d->mtDoneFlags)slot.parity=0;
    DIR *dir=opendir("/proc/self/task");require(dir);unsigned threads=0;
    while(auto *entry=readdir(dir))threads+=entry->d_name[0]!='.';
    closedir(dir);require(threads==1 && d->mtThreads.empty());
    int fd=std::stoi(getenv("STV_CONTROL"));FILE* in=fdopen(dup(fd),"r");require(in);
    fflush(nullptr);dprintf(fd,"ready %lu\n",d->cycles);
    char dest[4096],arm[32];unsigned n,k,sample;
    while(fscanf(in,"%4095s %31s %u %u %u",dest,arm,&n,&k,&sample)==5){
        U issued=now();pid_t pid=fork();require(pid>=0);
        if(pid){int rc;require(waitpid(pid,&rc,0)==pid);dprintf(fd,"done %d %d %lu %lu\n",pid,rc,issued,now());continue;}
        fclose(in);close(fd);require(!chdir(dest));require(freopen("emu.log","wx",stdout));require(dup2(1,2)==2);
        require(n==W && !k);probe=sample;
        if(!strcmp(arm,"serial"))mode=Serial;
        else if(!strcmp(arm,"flow"))mode=Native;
        else if(!strcmp(arm,"phase"))mode=Phase;
        else std::abort();
        begin(d);return;
    }
    _exit(0);
}
}

extern "C" void __wrap__ZN7SSimTop7mtStartEv(Model* d){
    require(!sched_getaffinity(0,sizeof(allowed),&allowed)&&CPU_COUNT(&allowed)==W);
    unsigned n=0;for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&allowed))cpu[n++]=i;
    __real__ZN7SSimTop7mtStartEv(d);
}
extern "C" void __wrap__ZN7SSimTop4stepEv(Model* d){
    if(mode==Warm || mode==Native){__real__ZN7SSimTop4stepEv(d);}
    else{
        if(mode==Serial){
            for(auto f:update)(d->*f)();
            for(unsigned t:topo){(d->*original[t])();deferred(d,t);}
        }else{
            U gen=d->mtGeneration.fetch_add(1,std::memory_order_release)+1;
            if(probe)execute<true>(d,0,gen);else execute<false>(d,0,gen);
            for(unsigned w=1;w<W;w++)while(finished[w].gen.load(std::memory_order_acquire)!=gen)_mm_pause();
        }
        require(!d->mtAnyAsyncResetAsserted());
        for(auto &sink:d->mtDeferredEventsByWorker)if(!sink.empty())require(!mtFlushDeferredEvents(sink));
        ++d->cycles;
    }
#ifdef IND_AUDIT
    if(mode!=Warm)trace_end(d);
#endif
}
void stv_enter(Model*& d){
    if(!span){first=std::stoull(getenv("STV_WARM"));span=std::stoull(getenv("STV_SPAN"));}
    if(mode==Warm&&d->cycles==first)forkAtRest(d);
    if(mode!=Warm&&d->cycles==first+span)endStamp=now();
}
void stv_release(Model* d){
    require(mode!=Warm&&endStamp>beginStamp);
    d->mtStopWorkers();
#ifdef IND_AUDIT
    trace_close();
    if(mode==Phase)fprintf(stderr,"spindle groups %lu assisted %lu\n",transfers.load(),assisted.load());
#endif
    FILE* f=fopen("stats.tsv","wx");require(f);
    fprintf(f,"time %lu %lu %lu %lu\n",beginStamp,endStamp,d->cycles,span);
    for(unsigned w=0;w<W;++w){
        auto s=counters[w];
        fprintf(f,"worker %u %lu 0 %lu 0 %lu 0 %lu %lu %lu %lu 0 0 %lu %lu %lu 0 0 %lu\n",w,s.dense,s.fast+s.miss,s.fast,s.local,s.faults,s.tiles,s.bank,s.spin,s.checks,s.issue,s.active);
    }
    require(!fclose(f));
    if(probe){
        f=fopen("tasks.tsv","wx");require(f);
        for(unsigned t=0;t<N;++t){auto r=taskStats[t];fprintf(f,"%u %lu %lu %lu %lu\n",t,r.runs,r.fast,r.ns,r.check);}
        require(!fclose(f));
    }
    delete d;
}
