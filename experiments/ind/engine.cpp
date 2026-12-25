#include "SimTop.h"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using Model=SSimTop;
using U=uint64_t;
using Fn=void(Model::*)();
struct Op { U local, state; unsigned first, stop; uint16_t task, slot; uint8_t mask; };
extern "C" void __real__ZN7SSimTop7mtStartEv(Model*);
extern "C" void __real__ZN7SSimTop4stepEv(Model*);
struct Lane { const Op* ops; const uint16_t* deps; unsigned current, size; };
#include "jobs.inc"
#include "plan.inc"
#include "topology.inc"
#include "event.inc"
#include "forward.inc"
static_assert(B==Model::kMtWorkerCount && N==Model::kMtBubbleTaskCount);
static_assert(std::atomic<U>::is_always_lock_free);
#ifdef IND_AUDIT
void trace_begin(Model*);
void trace_end(Model*);
void trace_close();
#endif

namespace {
using Byte=unsigned char;
struct alignas(64) Ticket {std::atomic<U> value{0};};
struct alignas(64) Stats {
  U ran=0,paired=0,tested=0,clean=0,skipped=0,saved=0,checks=0,hits=0;
  U issued=0,computed=0,overlap=0,blocked=0,spin=0,detection=0,task=0,waits=0,join=0,active=0;
};
struct alignas(64) Locality {
  U blocked[4]{}, spin[4]{};
  int cpu = -1;
};
struct Bus {Ticket pub[Capacity],done[W],retired[W]; Stats stats[W]; Locality locality[W];};
enum Mode { Flow, Dense, Detect, Sparse, Tail, Slack, Joint, Serial };
struct Session {
  U first=0,span=0,begin=0,end=0;
  unsigned workers=0,local=0,offset=0,instance=0;
  int cores[W]{};
  Mode mode=Dense;
  Model *top[2]{};
  const Lane* lanes=nullptr;
  Bus* bus=nullptr;
  const int *source=nullptr;
  const unsigned *group=nullptr;
  bool child=false,probe=false,permute=false,frontier=false;
} run;
inline void require(bool ok){if(!ok)std::abort();}
inline U stamp(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return U(t.tv_sec)*1000000000+t.tv_nsec;}
inline void post(Ticket& t,U g){t.value.store(g,std::memory_order_release);}
inline bool ready(const Ticket& t,U g){return t.value.load(std::memory_order_acquire)>=g;}
inline void wait(const Ticket& t,U g){while(!ready(t,g))__builtin_ia32_pause();}
inline Byte* bytes(Model* d){return reinterpret_cast<Byte*>(d);}

// All external/gated effects are process local. TLS diagnostics are flushed in
// logical worker order, regardless of how the physical team is folded.
inline void invoke(Model* d,unsigned t){
  (d->*jobs[t])();
  if(diagnostic[t] && !mtDeferredEvents.empty()){
    auto &sink=d->mtDeferredEventsByWorker[logical[t]];
    for(auto &e:mtDeferredEvents)sink.push_back(std::move(e));
    mtDeferredEvents.clear();
  }
}
void joined(Model* d){
  require(!d->mtAnyAsyncResetAsserted());
  for(auto& list:d->mtDeferredEventsByWorker)if(!list.empty())require(!mtFlushDeferredEvents(list));
  ++d->cycles;
}

// A mode is selected once per worker-step; timed loops have no clock reads.
template<Mode M,bool Profile>
void issue(unsigned w,U gen){
  auto &bus=*run.bus;auto &s=bus.stats[w];Model* d=run.top[run.instance];
  U start=0;if constexpr(Profile)start=stamp();
  for(unsigned b=w-run.offset;b<B;b+=run.local)(d->*updates[b])();
  post(bus.pub[w],gen);
  const auto& lane=run.lanes[w];
  constexpr bool temporal=M==Tail || M==Slack;
  U acquired=U{1}<<w;
  U completed=0;
  unsigned missingSlot=0;
  auto available=[&](const Op& op){
    for(unsigned i=op.first;i<op.stop;i++)if(!ready(bus.pub[lane.deps[i]],gen)){
      if constexpr(Profile)missingSlot=lane.deps[i];
      return false;
    }
    for(U m=op.state & ~acquired;m;m&=m-1){
      if(!ready(bus.pub[__builtin_ctzll(m)],gen)){
        if constexpr(Profile)missingSlot=__builtin_ctzll(m);
        return false;
      }
      acquired|=m & -m;
    }
    return true;
  };
  auto other_current=[&](){
    for(unsigned j=0;j<run.workers;++j)if(j!=w&&!ready(bus.retired[j],gen))return true;
    return false;
  };
  auto execute=[&](unsigned i){
    const Op& op=lane.ops[i];const unsigned t=op.task;
    if constexpr(temporal){
      if(!op.mask){
        bool made=forward::issue(d,t);
        if constexpr(Profile){++s.issued;s.computed+=made;s.overlap+=made&&other_current();}
        return; // purely private sink, no T output or outgoing edge
      }
    }
    bool omit=false;
    if constexpr(M==Detect||M==Sparse){
      if(canSkip[t]){
        U begin=0;if constexpr(Profile)begin=stamp();
        bool clean=eventguard::skip(d,t);
        if constexpr(Profile){++s.tested;s.clean+=clean;s.detection+=stamp()-begin;}
        omit=M==Sparse&&clean;
        if constexpr(Profile){s.skipped+=omit;s.saved+=omit?estimate[t]:0;}
      }
    }
    if constexpr(temporal){
      if(canForward[t]){
        omit=forward::hit(d,t);
        if constexpr(Profile){++s.checks;s.hits+=omit;}
      }
    }
    if(!omit){
      U begin=0;if constexpr(Profile)begin=stamp();
      if constexpr(M==Joint){
        if(op.mask==3){
          (run.top[0]->*jobs[t])();(run.top[1]->*jobs[t])();
          if constexpr(Profile)++s.paired;
        }else{require(op.mask==1u<<run.instance);invoke(d,t);}
      }else invoke(d,t);
      if constexpr(Profile){s.task+=stamp()-begin;s.ran+=__builtin_popcount(op.mask);}
    }
    // Even a clean task is released exactly once, with all original predecessors.
    if(op.slot)post(bus.pub[op.slot],gen);
  };
  bool retired=false;
  for(unsigned head=0;head<lane.size;){
    if constexpr(temporal){
      if(head>=lane.current&&!retired){post(bus.retired[w],gen);retired=true;}
      if constexpr(M==Slack){if(retired&&!other_current())break;}
    }
    const auto& op=lane.ops[head];
    if(!available(op)){
      // Attribute the interval to the first head miss, not the last failed scan.
      const unsigned firstMiss=missingSlot;
      U pending=~completed&65535u;
      bool found=false;
      while(pending){
        unsigned delta=__builtin_ctzll(pending)+1;
        if(head+delta>=lane.size)break;
        const auto& next=lane.ops[head+delta];
        U missing=~(completed<<1)<<(64-delta);
        if(!(next.local & missing)&&available(next)){
          execute(head+delta);completed|=pending&-pending;found=true;break;
        }
        pending&=pending-1;
      }
      if(found)continue;
      // A slack-only forecast may not extend the cycle by waiting for data.
      if constexpr(M==Slack){if(retired)break;}
      U begin=0;if constexpr(Profile){++s.blocked;begin=stamp();}
      do {__builtin_ia32_pause();}while(!available(op));
      if constexpr(Profile){
        U elapsed=stamp()-begin;s.spin+=elapsed;
        unsigned bin=(firstMiss<W ? 2 : 0)+(run.group[run.source[firstMiss]]!=run.group[w]);
        ++bus.locality[w].blocked[bin];
        bus.locality[w].spin[bin]+=elapsed;
      }
    }
    execute(head);
    unsigned advance=1+__builtin_ctzll(~completed);
    completed>>=advance;head+=advance;
  }
  if constexpr(temporal){if(!retired)post(bus.retired[w],gen);}
  require(mtDeferredEvents.empty());
  if constexpr(Profile){s.active+=stamp()-start;++s.waits;}
  post(bus.done[w],gen);
}

template<bool Profile>void work(unsigned w,U gen){
  switch(run.mode){
    case Dense:issue<Dense,Profile>(w,gen);break;
    case Detect:issue<Detect,Profile>(w,gen);break;
    case Sparse:issue<Sparse,Profile>(w,gen);break;
    case Tail:issue<Tail,Profile>(w,gen);break;
    case Slack:issue<Slack,Profile>(w,gen);break;
    case Joint:issue<Joint,Profile>(w,gen);break;
    default:std::abort();
  }
}
void pin(unsigned w){
  cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(run.cores[w],&mask);
  require(!sched_setaffinity(0,sizeof(mask),&mask) && sched_getcpu()==run.cores[w]);
  run.bus->locality[w+run.offset].cpu=sched_getcpu();
}
void worker(Model* d,unsigned id){
  pin(id-run.offset);
  U seen=0;d->mtReadyWorkers.fetch_add(1,std::memory_order_release);
  for(;;){
    auto next=d->mtGeneration.load(std::memory_order_acquire);
    if(d->mtStop.load(std::memory_order_acquire))return;
    if(next==seen){__builtin_ia32_pause();continue;}
    if(run.probe)work<true>(id,next);else work<false>(id,next);
    seen=next;
  }
}

// Two processes, one fused graph. Both map two DUTs, but use only their own
// heap pointers and threads. Host RAM, devices, NEMU and callbacks stay private.
constexpr size_t offset=(sizeof(Bus)+alignof(Model)-1)&~(alignof(Model)-1);
constexpr size_t total=offset+2*sizeof(Model);
void attach(Model*& d){
  int fd=std::stoi(getenv("STV_SHARED")),sock=std::stoi(getenv("STV_MEET"));char b=1;
  auto send_ready=[&]{require(send(sock,&b,1,MSG_NOSIGNAL)==1);};
  auto receive=[&]{require(recv(sock,&b,1,0)==1&&b==1);};
  if(!run.instance)require(ftruncate(fd,total)==0);else receive();
  void *arena=mmap(nullptr,total,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
  require(arena!=MAP_FAILED);close(fd);run.bus=static_cast<Bus*>(arena);
  if(!run.instance){new(run.bus) Bus{};send_ready();}
  for(unsigned j=0;j<2;++j)run.top[j]=reinterpret_cast<Model*>(static_cast<Byte*>(arena)+offset+j*sizeof(Model));
  auto copy=new(run.top[run.instance]) Model;
  auto start=reinterpret_cast<Byte*>(&d->mtRegisterSrcW0)-bytes(d);
  auto end=reinterpret_cast<Byte*>(&d->_var_end)-bytes(d);
  std::memcpy(bytes(copy)+start,bytes(d)+start,end-start);
  copy->cycles=d->cycles;copy->LOG_START=d->LOG_START;copy->LOG_END=d->LOG_END;
  delete d;d=copy;send_ready();receive();close(sock);
}
void start(Model*& d){
  require(!d->reset&&!d->mtGeneration.load()&&!d->mtBubbleProfile);
  cpu_set_t allowed;require(!sched_getaffinity(0,sizeof(allowed),&allowed));
  require(CPU_COUNT(&allowed)==W && run.instance<2);
  unsigned lo=run.instance*(W/2);
  for(int cpu:admitted)require(CPU_ISSET(cpu,&allowed));
  bool dual=run.mode==Joint;
  const unsigned *mapping=dual?jointMap:normalMap;
  for(unsigned j=0;j<W;++j){
    unsigned logical=(j+lo)%W;
    run.cores[j]=admitted[run.permute?mapping[logical]:logical];
  }
  if(run.mode==Joint){require(run.workers==W);run.local=W/2;run.offset=lo;attach(d);run.lanes=joint;}
  else{
    require(!lo||run.workers==W/2);run.instance=0;run.bus=new Bus{};run.top[0]=d;run.local=run.workers;
    run.lanes=run.workers==W/2?half:run.mode==Tail||run.mode==Slack?timed:normal;
  }
  // Only the worker-to-CPU bijection and the choice of immutable tables
  // change. Instance ownership and the virtual update/diagnostic IDs do not.
  require((run.mode!=Flow && run.workers==W)||(!run.permute&&!run.frontier&&!run.probe));
  if(run.workers==W && run.mode!=Flow && run.mode!=Serial){
    auto select=[&](const Lane* optimized,const int* original,const int* replacement,const unsigned* group){
      if(run.frontier)run.lanes=optimized;
      run.source=run.frontier?replacement:original;
      run.group=group;
    };
    if(dual){
      if(run.permute)select(jointAt1,jointSource,jointAt1Source,jointAt1Group);
      else select(jointAt0,jointSource,jointAt0Source,jointAt0Group);
    }else if(run.mode==Tail||run.mode==Slack){
      if(run.permute)select(timedAt1,timedSource,timedAt1Source,timedAt1Group);
      else select(timedAt0,timedSource,timedAt0Source,timedAt0Group);
    }else{
      if(run.permute)select(normalAt1,normalSource,normalAt1Source,normalAt1Group);
      else select(normalAt0,normalSource,normalAt0Source,normalAt0Group);
    }
  }
  if(run.mode==Flow){
    __real__ZN7SSimTop7mtStartEv(d);
    require(sched_getcpu()==run.cores[0]);
    return;
  }
  if(run.mode!=Serial){
    for(unsigned j=1;j<run.local;++j)d->mtThreads.emplace_back(worker,d,run.offset+j);
    pin(0);
    while(unsigned(d->mtReadyWorkers.load(std::memory_order_acquire))+1<run.local)__builtin_ia32_pause();
  }
}
void resume(Model*& d){
  DIR* dir=opendir("/proc/self/task");require(dir);unsigned threads=0;
  while(auto e=readdir(dir))threads+=e->d_name[0]!='.';
  closedir(dir);require(threads==1 && d->mtThreads.empty());
  int fd=std::stoi(getenv("STV_CONTROL"));FILE* in=fdopen(dup(fd),"r");require(in);
  fflush(nullptr);dprintf(fd,"ready %lu\n",d->cycles);
  char path[4096],mode[24];unsigned n,k,profile,place,policy;
  while(fscanf(in,"%4095s %23s %u %u %u %u %u",path,mode,&n,&k,&profile,&place,&policy)==7){
    U issued=stamp();pid_t pid=fork();require(pid>=0);
    if(pid){int rc;require(waitpid(pid,&rc,0)==pid);dprintf(fd,"done %d %d %lu %lu\n",pid,rc,issued,stamp());continue;}
    fclose(in);close(fd);require(chdir(path)==0);require(freopen("emu.log","wx",stdout));require(dup2(1,2)==2);
    run.child=true;run.workers=n;run.instance=k;run.probe=profile;
    require(place<2&&policy<2);
    run.permute=place;run.frontier=policy;
    require(n==W||(n==W/2&&!strcmp(mode,"dense")));
    if(!strcmp(mode,"flow"))run.mode=Flow;
    else if(!strcmp(mode,"dense"))run.mode=Dense;
    else if(!strcmp(mode,"detect"))run.mode=Detect;
    else if(!strcmp(mode,"sparse"))run.mode=Sparse;
    else if(!strcmp(mode,"tail"))run.mode=Tail;
    else if(!strcmp(mode,"slack"))run.mode=Slack;
    else if(!strcmp(mode,"joint"))run.mode=Joint;
    else if(!strcmp(mode,"serial"))run.mode=Serial;
    else std::abort();
    start(d);
#ifdef IND_AUDIT
    trace_begin(d);
#endif
    run.begin=stamp();return;
  }
  _exit(0);
}
}

void stv_enter(Model*& d){
  if(!run.span){run.first=std::stoull(getenv("STV_WARM"));run.span=std::stoull(getenv("STV_SPAN"));}
  if(!run.child&&d->cycles==run.first)resume(d);
  if(run.child&&d->cycles==run.first+run.span)run.end=stamp();
}
void stv_release(Model* d){
  require(run.child&&run.end>run.begin);d->mtStopWorkers();
#ifdef IND_AUDIT
  trace_close();
#endif
  FILE* f=fopen("stats.tsv","wx");require(f);
  fprintf(f,"time %lu %lu %lu %lu\n",run.begin,run.end,d->cycles,run.span);
  for(unsigned k=run.offset;k<run.offset+run.local;++k){
    const auto &s=run.bus->stats[k];
    fprintf(f,"worker %u %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu\n",k,
            s.ran,s.paired,s.tested,s.clean,s.skipped,s.saved,s.checks,s.hits,s.issued,s.computed,s.overlap,s.blocked,
            s.spin,s.detection,s.task,s.waits,s.join,s.active);
  }
  require(!fclose(f));
  if(run.mode!=Flow&&run.mode!=Serial){
    FILE *out=fopen("locality.tsv","wx");require(out);
    for(unsigned k=run.offset;k<run.offset+run.local;++k){
      const auto &loc=run.bus->locality[k];
      fprintf(out,"%u %d",k,loc.cpu);
      for(unsigned j=0;j<4;++j)fprintf(out," %lu %lu",loc.blocked[j],loc.spin[j]);
      fputc('\n',out);
    }
    require(!fclose(out));
  }
  if(run.mode==Joint){d->~SSimTop();require(munmap(run.bus,total)==0);}else{delete d;delete run.bus;}
}
extern "C" void __wrap__ZN7SSimTop7mtStartEv(Model* d){
  // Only the quiescent, single-thread state is forkable. Start the actual team
  // after the parent's private DUT/NEMU image has been cloned.
  require(!d->mtGeneration.load()&&d->mtThreads.empty());
}
// step() and stepMt() can reside in the same generated translation unit.
 // Only the simulator-to-step boundary is invariant under unit splitting.
extern "C" void __wrap__ZN7SSimTop4stepEv(Model* d){
  require(d->mtEnabled);
  if(!d->cycles)d->mtSettleInitialResets();
  if(run.child&&run.mode==Flow){
    __real__ZN7SSimTop4stepEv(d);
#ifdef IND_AUDIT
    trace_end(d);
#endif
    return;
  }
  if(!run.child||run.mode==Serial){
    for(auto fn:updates)(d->*fn)();
    for(unsigned t:warm)invoke(d,t);
  }else{
    U gen=d->mtGeneration.fetch_add(1,std::memory_order_release)+1;
    if(run.probe)work<true>(run.offset,gen);else work<false>(run.offset,gen);
    U begin=run.probe?stamp():0;
    for(unsigned i=0;i<run.workers;++i)if(i!=run.offset)wait(run.bus->done[i],gen);
    if(run.probe)run.bus->stats[run.offset].join+=stamp()-begin;
  }
  joined(d);
#ifdef IND_AUDIT
  if(run.child)trace_end(d);
#endif
}
