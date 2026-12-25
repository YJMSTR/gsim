#include "SimTop.h"
#include "trace_runtime.h"
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
using U=uint64_t;
namespace {
FILE *state,*events,*ordered,*diff;
pthread_t host;
U step;
void put(FILE* f,const void* p,size_t n){if(fwrite(p,n,1,f)!=1)abort();}
}
struct Slot {U commits,fused,exceptions,interrupts,traps;};
static Slot actual{};
static void emit(unsigned, unsigned core, unsigned, const U*, unsigned, Slot value){
  if(core>=NUM_CORES)abort();
  // These callbacks are serialized by the wrapped outer call. A callback
  // counts as a commit only if the DPI enable was asserted.
  actual.commits+=value.commits;actual.fused+=value.fused;
  actual.exceptions+=value.exceptions;actual.interrupts+=value.interrupts;
  actual.traps+=value.traps;
}
#include "calls.inc"
void trace_begin(SSimTop* d){
  FlowEventSummary warm{};flow_trace_snapshot(warm);
  state=fopen("state.bin","wbx");events=fopen("events.bin","wbx");ordered=fopen("ordered.bin","wbx");diff=fopen("nstep.bin","wbx");
  if(!state||!events||!ordered||!diff)abort();
  step=d->cycles;host=pthread_self();
  actual={};
}
void trace_end(SSimTop* d){
  if(++step!=d->cycles)abort();
  auto a=reinterpret_cast<unsigned char*>(&d->mtRegisterSrcW0);
  auto b=reinterpret_cast<unsigned char*>(&d->_var_start);
  auto c=reinterpret_cast<unsigned char*>(&d->_var_end);
  // All storage, including both register images, pending RAM writes, memory
  // arrays and internal wires. No future-version data lives inside these spans.
  FlowDigest frame[]={XXH3_128bits(a,b-a),XXH3_128bits(b,c-b)};
  put(state,frame,sizeof(frame));
  FlowEventSummary e{};flow_trace_snapshot(e);put(ordered,&e,sizeof(e));
  U totals[7]={step,actual.commits,actual.fused,actual.exceptions,actual.interrupts,actual.traps,e.ordered.a};
  actual={};
  put(events,totals,sizeof(totals));
  for(const auto& k:e.kinds){U words[3]={k.ordered.a,k.ordered.b,k.count};put(events,words,sizeof(words));}
}
void trace_close(){if(fclose(state)||fclose(events)||fclose(ordered)||fclose(diff))abort();}
extern "C" int __real__Z14difftest_nstepib(int,bool);
extern "C" int __wrap__Z14difftest_nstepib(int n,bool enable){
  int status=__real__Z14difftest_nstepib(n,enable);
  if(diff){
    if(n<0||!enable||!pthread_equal(host,pthread_self()))abort();
    U words[]={step,U(n),enable,U(status)};put(diff,words,sizeof(words));
  }
  return status;
}
