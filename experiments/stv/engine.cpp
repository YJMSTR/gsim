#include "SimTop.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using Model=SSimTop;
using Byte=unsigned char;
using U=uint64_t;
using Fn=void(Model::*)();
struct Span {unsigned live,producer,slot,n,key,delay;};
struct Region {int index;unsigned start,outputs,end,key,size;};
struct Dep {uint16_t worker,ticket;};
struct Node {uint16_t task;uint8_t horizon,mask,publish,fused,count;Dep wait[3];};
struct Lane {const Node* items; unsigned count;};
#include "plan.inc"
static_assert(ModelSize==sizeof(Model));
static_assert(Width==Model::kMtWorkerCount && Tasks==Model::kMtBubbleTaskCount);
static_assert(std::atomic<U>::is_always_lock_free);
extern "C" void old_start(Model*);
extern "C" void old_step(Model*);
void trace_begin();
void trace_reset();
void trace_end(Model*);
void trace_close();

namespace {
struct alignas(64) Ticket {std::atomic<U> v{0};};
struct alignas(64) Stats {
  U forecast[3]{},reuse=0,reject=0,fused=0,chained=0,main=0;
};
struct Image {
  U tag[Zones];
  Byte input[Keys];
  Byte result[Payload];
};
struct alignas(64) Fabric {
  Ticket state[4],progress[4],done[4];
  Image planes[2][3];
  Stats stats[4];
};
struct Context {
  Model *top[2]{};
  Fabric *bus=nullptr;
  const Lane *lanes=nullptr;
  unsigned workers=1,window=1,slot=0;
  U base=0,span=0,begin=0,stop=0;
  bool running=false,stock=false,diagnostic=false;
  std::unique_ptr<Model> scratch[4];
} engine;
inline U stamp(){timespec ts{};clock_gettime(CLOCK_MONOTONIC,&ts);return U(ts.tv_sec)*1000000000+ts.tv_nsec;}
inline void wait(const Ticket& t,U goal){while(t.v.load(std::memory_order_acquire)<goal)__builtin_ia32_pause();}
inline void publish(Ticket& t,U value){t.v.store(value,std::memory_order_release);}
inline Byte *ptr(Model &d){return reinterpret_cast<Byte*>(&d);}
inline void check(bool q){if(!q)std::abort();}

// No host-visible writes are allowed from a future version. All inputs
// (including every potentially held destination) are packed before execution.
// Same-time inputs forward a private result. Delayed inputs read a completed D
// at horizon one, or its earlier producer's private version at horizon two.
void forwardOne(Model& d,Model& tmp,unsigned instance,U gen,const Node& node,Stats& stats){
  unsigned t=node.task,h=node.horizon;
  auto &r=regions[t];auto &planes=engine.bus->planes[instance];
  auto &next=planes[(gen+h)%engine.window];auto &prior=planes[(gen+h-1)%engine.window];
  if(next.tag[r.index]==gen+h)return; // issued two steps ahead last time
  auto *base=ptr(d);auto *local=ptr(tmp);
  for(unsigned i=r.start;i<r.end;++i){
    auto &s=ranges[i];
    const Byte* src=s.delay==0 ? next.result+s.slot : h==1 ? base+s.producer : prior.result+s.slot;
    std::memcpy(next.input+s.key,src,s.n);
    std::memcpy(local+s.live,src,s.n);
  }
  (tmp.*jobs[t])();
  check(mtDeferredEvents.empty());
  for(unsigned i=r.outputs;i<r.end;++i){auto &s=ranges[i];std::memcpy(next.result+s.slot,local+s.live,s.n);}
  next.tag[r.index]=gen+h;
  ++stats.forecast[h];
  stats.chained+=r.start<r.outputs && ranges[r.start].delay==0;
}

// Validate at the original dependency-ready point, before writing *anything*.
// A synchronous reset, change in any upstream input, or mismatching old value
// cancels this use. Descendants have their own independent guards.
bool retire(Model& d,unsigned instance,unsigned task,U gen,Stats &stats){
  auto &r=regions[task];if(engine.window==1 || r.index<0)return false;
  const Image &version=engine.bus->planes[instance][gen%engine.window];
  if(version.tag[r.index]!=gen)return false;
  auto *data=ptr(d);
  for(unsigned i=r.start;i<r.end;++i){
    const auto &s=ranges[i];
    if(std::memcmp(data+s.live,version.input+s.key,s.n)){++stats.reject;return false;}
  }
  for(unsigned i=r.outputs;i<r.end;++i){const auto &s=ranges[i];std::memcpy(data+s.live,version.result+s.slot,s.n);}
  ++stats.reuse;return true;
}

inline void invoke(Model &d,unsigned task){
  (d.*jobs[task])();
  if(!mtDeferredEvents.empty()){
    auto &dest=d.mtDeferredEventsByWorker[owners[task]];
    for(auto &ev:mtDeferredEvents)dest.push_back(std::move(ev));
    mtDeferredEvents.clear();
  }
}
void complete(Model& d){
  check(!d.mtAnyAsyncResetAsserted()); // checked against actual frozen emitter
  bool fail=false;
  for(auto &v:d.mtDeferredEventsByWorker)if(!v.empty())fail|=mtFlushDeferredEvents(v);
  check(!fail);++d.cycles;
}

void execute(const Node& item,unsigned id,U gen,Stats& stats){
  Model &d=*engine.top[0];
  if(item.horizon)forwardOne(d,*engine.scratch[id],0,gen,item,stats);
  else {
    if(!retire(d,0,item.task,gen,stats))invoke(d,item.task);
    ++stats.main;
  }
}

void work(unsigned id,U gen){
  Fabric& f=*engine.bus;
  Model &d=*engine.top[0];
  for(unsigned b=id;b<Width;b+=engine.workers)(d.*updates[b])();
  publish(f.state[id],gen);
  for(unsigned j=0;j<engine.workers;++j)if(j!=id)wait(f.state[j],gen);
  Stats& stats=f.stats[id];auto lane=engine.lanes[id];auto epoch=gen<<32;
  for(unsigned i=0;i<lane.count;){
    auto &head=lane.items[i];
    for(unsigned j=0;j<head.count;++j)wait(f.progress[head.wait[j].worker],epoch+head.wait[j].ticket);
    // A maximal same-worker producer/consumer chain, including temporal
    // edges. No intervening enqueue, readiness check, or publication.
    execute(head,id,gen,stats);++i;
    while(i<lane.count && lane.items[i].fused){
      execute(lane.items[i++],id,gen,stats);++stats.fused;
    }
    if(lane.items[i-1].publish)publish(f.progress[id],epoch+i);
  }
  publish(f.done[id],gen);
}

void service(Model *model,unsigned id){
  U seen=0;model->mtReadyWorkers.fetch_add(1,std::memory_order_release);
  for(;;){
    auto gen=model->mtGeneration.load(std::memory_order_acquire);
    if(model->mtStop.load(std::memory_order_acquire))return;
    if(gen==seen){__builtin_ia32_pause();continue;}
    work(id,gen);seen=gen;
  }
}

void start(Model *&d){
  check(!d->mtBubbleProfile && !d->reset && !d->mtGeneration.load());
  if(engine.stock){
    check(setenv("GSIM_PHYSICAL","4",1)==0);old_start(d);return;
  }
  engine.bus=new Fabric{};
  engine.top[0]=d;
  engine.lanes=schedule(engine.workers,engine.window,false);
  for(unsigned k=0;k<engine.workers;++k)if(engine.window>1)engine.scratch[k]=std::make_unique<Model>();
  for(unsigned k=1;k<engine.workers;++k)d->mtThreads.emplace_back(service,d,k);
  while(unsigned(d->mtReadyWorkers.load(std::memory_order_acquire))+1<engine.workers)__builtin_ia32_pause();
}

// A one-thread, quiescent pre-window checkpoint. The parent never runs
// another guest tick. Each child resumes the same private NEMU and RAM image.
// All model worker threads and all future-version buffers are created *after*
// fork, and no guest socket or device from another workload is inherited.
void checkpoint(Model *&d){
  DIR *dir=opendir("/proc/self/task");check(dir);unsigned count=0;
  while(auto *e=readdir(dir))count+=e->d_name[0]!='.';
  closedir(dir);check(count==1 && d->mtThreads.empty());
  int fd=atoi(getenv("STV_CONTROL"));FILE *in=fdopen(dup(fd),"r");check(in);
  fflush(nullptr);dprintf(fd,"ready %lu\n",d->cycles);
  char folder[4096],mode[24];unsigned window,n,instance,audit;
  while(fscanf(in,"%4095s %23s %u %u %u %u",folder,mode,&window,&n,&instance,&audit)==6){
    const U issued=stamp();pid_t pid=fork();check(pid>=0);
    if(pid){
      int status=0;check(waitpid(pid,&status,0)==pid);
      dprintf(fd,"done %d %d %lu %lu\n",pid,status,issued,stamp());continue;
    }
    fclose(in);close(fd);check(chdir(folder)==0);
    check(freopen("emu.log","wx",stdout));check(dup2(1,2)==2);
    engine.running=true;engine.stock=!strcmp(mode,"stock");engine.diagnostic=audit;
    engine.workers=n;engine.window=window;engine.slot=instance;
    if(audit)trace_begin();
    start(d);engine.begin=stamp();return;
  }
  _exit(0);
}
}

void stv_enter(Model *&d){
  if(!engine.span){engine.base=std::stoull(getenv("STV_WARM"));engine.span=std::stoull(getenv("STV_SPAN"));}
  if(!engine.running && d->cycles==engine.base)checkpoint(d);
  if(engine.running && d->cycles==engine.base+engine.span)engine.stop=stamp();
}
void stv_release(Model *d){
  if(engine.diagnostic)trace_close();
  check(engine.running && engine.stop>engine.begin);
  FILE *file=fopen("stats.tsv","wx");check(file);
  fprintf(file,"time %lu %lu %lu %lu\n",engine.begin,engine.stop,d->cycles,engine.span);
  if(engine.bus){
    for(unsigned k=0;k<engine.workers;++k){const auto &s=engine.bus->stats[k];
      fprintf(file,"worker %u %lu %lu %lu %lu %lu %lu %lu\n",k,s.main,s.forecast[1],s.forecast[2],s.chained,s.fused,s.reuse,s.reject);
    }
  }
  check(!fclose(file));delete d;delete engine.bus;
}
extern "C" void __wrap__ZN7SSimTop7mtStartEv(Model*){}
extern "C" void __wrap__ZN7SSimTop6stepMtEv(Model *d){
  if(!engine.running){
    // Exact original graph, one host thread during reset/warm-up.
    for(auto op:updates)(d->*op)();
    for(auto t:warm)invoke(*d,t);
    complete(*d);return;
  }
  if(engine.diagnostic)trace_reset();
  if(engine.stock)old_step(d);
  else {
    U gen=d->mtGeneration.fetch_add(1,std::memory_order_release)+1;
    work(0,gen);
    for(unsigned k=1;k<engine.workers;++k)wait(engine.bus->done[k],gen);
    complete(*d);
  }
  if(engine.diagnostic)trace_end(d);
}
