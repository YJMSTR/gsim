// Observation at the real consumer boundary, not a replacement for NEMU.
#include <cstdio>
#include <cstdlib>
#include "difftest-state.h"
static_assert(NUM_CORES==1 && CONFIG_DIFFTEST_ZONESIZE==1 && CONFIG_DIFFTEST_BUFLEN==1);
extern "C" int forward(int,bool) asm("__real__Z14difftest_nstepib");
extern "C" int observe(int,bool) asm("__wrap__Z14difftest_nstepib");
struct Capture {
  FILE* out=std::fopen("frames.bin","wb");
  unsigned long calls[2]{};
  ~Capture() {
    if (std::fclose(out)) std::abort();
    std::fprintf(stderr,"SNAP bytes=%zu zero=%lu one=%lu\n",sizeof(DiffTestState),calls[0],calls[1]);
  }
};
extern "C" int observe(int step,bool enable) {
  static Capture c;
  if (!enable || unsigned(step)>1 || !c.out) std::abort();
  ++c.calls[step];
  auto *frame=diffstate_buffer[0]->get(0,0);
  if (std::fputc(step,c.out)==EOF || std::fwrite(frame,sizeof(*frame),1,c.out)!=1) std::abort();
  return forward(step,enable);
}
