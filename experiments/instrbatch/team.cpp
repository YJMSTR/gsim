// Resource adapter for a single sealed GSIM-MT instance. The original
// task methods, logical state banks, token DAG and event order are retained.
#include "SimTop.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <utility>
#include <vector>
#include "schedule.inc"

namespace {
using U=uint64_t;
struct alignas(64) Counter {std::atomic<U> value{0};};
struct Team {
  unsigned width=0;
  SSimTop* model=nullptr;
  Counter state[4], progress[4], done[4], run;
  U inFlight=0, advances=0, overlapped=0;
  bool early=false, body=false;
  U ahead=0, pureTasks=0;
  Counter prefixDone[4];
  const Plan* plan=nullptr;
} team;
inline void pause_cpu(){__builtin_ia32_pause();}
inline void wait_for(const Counter& c,U goal){while(c.value.load(std::memory_order_acquire)<goal) pause_cpu();}

void worker(SSimTop &d,unsigned id,U gen) {
  const auto epoch=gen<<32;
  const auto& lane=team.plan[id];
  unsigned first=0;
  if(id || !team.early || !team.body) {
    for(unsigned i=id;i<SSimTop::kMtWorkerCount;i+=team.width) (d.*updates[i])();
  }
  if(id) {
    team.state[id].value.store(gen,std::memory_order_release);
    if(team.early && team.body){
      for(unsigned k=0;k<team.width;k++)if(k!=id){
        while(team.state[k].value.load(std::memory_order_acquire)<gen){
          if(d.mtStop.load(std::memory_order_acquire))return;
          pause_cpu();
        }
      }
      for(;first<lane.prefix;++first){
        const auto &item=lane.items[first];
        (d.*item.fn)();
        if(!mtDeferredEvents.empty())std::abort();
        if(item.publish)team.progress[id].value.store(epoch+first+1,std::memory_order_release);
        team.prefixDone[id].value.store(epoch+first+1,std::memory_order_release);
      }
    }
    while(team.run.value.load(std::memory_order_acquire)!=gen) {
      if(d.mtStop.load(std::memory_order_acquire))return;
      pause_cpu();
    }
  } else {
    for(unsigned k=1;k<team.width;k++)wait_for(team.state[k],gen);
    team.run.value.store(gen,std::memory_order_release);
  }
  for(unsigned j=first;j<lane.count;++j){
    const auto& item=lane.items[j];
    for(unsigned k=0;k<item.waits;++k) {
      const auto &dep=item.wait[k];
      wait_for(team.progress[dep.worker],epoch+dep.ticket);
    }
    (d.*item.fn)();
    if(!mtDeferredEvents.empty()) {
      auto &dest=d.mtDeferredEventsByWorker[item.logical];
      for(auto &event:mtDeferredEvents)dest.push_back(std::move(event));
      mtDeferredEvents.clear();
    }
    if(item.publish)team.progress[id].value.store(epoch+j+1,std::memory_order_release);
  }
  if(id)team.done[id].value.store(gen,std::memory_order_release);
}

void launch(SSimTop &d){
  team.inFlight=d.mtGeneration.fetch_add(1,std::memory_order_release)+1;
}
}

extern "C" void __wrap__ZN7SSimTop7mtStartEv(SSimTop *d){
  const char *s=std::getenv("GSIM_PHYSICAL");
  if(!s || s[0]<'1' || s[0]>'4' || s[1] || team.model || d->mtBubbleProfile)std::abort();
  team.width=s[0]-'0';team.plan=plans[team.width-1];team.model=d;
  const char *advance=std::getenv("GSIM_EARLY_BODY");
  team.body=advance && !std::strcmp(advance,"1");
  for(unsigned i=1;i<team.width;i++)d->mtThreads.emplace_back([d,i]{
    U seen=0;
    d->mtReadyWorkers.fetch_add(1,std::memory_order_release);
    for(;;){
      U g=d->mtGeneration.load(std::memory_order_acquire);
      if(d->mtStop.load(std::memory_order_acquire))return;
      if(g==seen){pause_cpu();continue;}
      worker(*d,i,g);seen=g;
    }
  });
  while(unsigned(d->mtReadyWorkers.load(std::memory_order_acquire))+1<team.width)pause_cpu();
  std::fprintf(stderr,"[mt] logical=%d physical=%u\n",SSimTop::kMtWorkerCount,team.width);
}

// In body mode the caller updates bank stripe 0 before entering the
// reference. Helpers may only evaluate the certified closed prefixes;
// the next step releases the remaining graph, including every host port.
extern "C" void km_advance_state(){
  if(team.width<2)return;
  if(team.inFlight)std::abort();
  team.early=true;++team.advances;launch(*team.model);
  if(team.body){
    for(unsigned i=0;i<SSimTop::kMtWorkerCount;i+=team.width)(team.model->*updates[i])();
    team.state[0].value.store(team.inFlight,std::memory_order_release);
  }
}
extern "C" void km_reference_complete(){
  if(!team.inFlight || !team.body)return;
  U count=0;
  for(unsigned i=1;i<team.width;++i){
    U cursor=team.prefixDone[i].value.load(std::memory_order_acquire);
    if((cursor>>32)==team.inFlight)count+=uint32_t(cursor);
  }
  team.ahead+=count!=0;
  team.pureTasks+=count;
}
extern "C" void km_activity(){
  std::fprintf(stderr,"[ahead] windows=%lu pure_tasks=%lu\n",team.ahead,team.pureTasks);
  std::fprintf(stderr,"[mt] initiated=%lu helper_state_ready_before_next_step=%lu\n",team.advances,team.overlapped);
}
extern "C" void __wrap__ZN7SSimTop6stepMtEv(SSimTop *ptr){
  auto &d=*ptr;
  if(!team.inFlight)launch(d);
  const auto gen=team.inFlight;
  if(team.early){
    for(unsigned i=1;i<team.width;++i)if(team.state[i].value.load(std::memory_order_acquire)==gen){++team.overlapped;break;}
  }
  worker(d,0,gen);
  for(unsigned i=1;i<team.width;i++)wait_for(team.done[i],gen);
  team.early=false;
  team.inFlight=0;
  if(d.mtAnyAsyncResetAsserted()) {
    for(auto &q:d.mtDeferredEventsByWorker)q.clear();
    d.mtApplyAsyncResets();d.mtReplayAfterAsyncReset();d.mtDeferredEventsByWorker[0]=mtTakeDeferredEvents();
  }
  bool failed=false;
  for(auto &q:d.mtDeferredEventsByWorker)if(!q.empty())failed|=mtFlushDeferredEvents(q);
  if(failed)std::abort();
  ++d.cycles;
}
