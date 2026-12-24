#include "SimTop.h"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <sched.h>

#ifdef SCHEDULE_TRACE
#include "observe.inc"
#endif
#include "columns.inc"

namespace {
using Word = uint64_t;
using Fn = void (SSimTop::*)();
constexpr unsigned lanes = SSimTop::kMtWorkerCount;
struct Span { unsigned offset, size; };
struct Op {
  Fn fn;
  Word state;
  unsigned offset;
  unsigned short local, waits, task;
  unsigned char logical;
  bool publish;
};
struct Plan {
  const Op *ops;
  const unsigned short *waits;
  unsigned begin[lanes + 1];
};
#include "schedule.inc"

struct alignas(64) Counter { std::atomic<Word> value{0}; };
struct Team {
  const Plan *plan = nullptr;
  unsigned width = 0;
  bool distribute = false;
  Counter state[lanes], done[lanes], ready[tasks];
} team;

inline void wait(const Counter &flag, Word gen) {
  while (flag.value.load(std::memory_order_acquire) != gen) __builtin_ia32_pause();
}

// Folded plans flush in logical lane order, not physical thread order. The
// planner pins each diagnostic stream to one worker and chains its entries.
inline void collect(SSimTop &d, unsigned logical) {
  if (mtDeferredEvents.empty()) return;
  auto &q = d.mtDeferredEventsByWorker[logical];
  q.insert(q.end(), std::make_move_iterator(mtDeferredEvents.begin()),
           std::make_move_iterator(mtDeferredEvents.end()));
  mtDeferredEvents.clear();
}

void worker(SSimTop &d, unsigned id, Word gen) {
  const auto &p = *team.plan;
  const auto width = team.width;
  for (unsigned b = id; b < lanes; b += width) {
    (d.*updates[b])();
    if (width != lanes) collect(d, b);
  }
  team.state[id].value.store(gen, std::memory_order_release);
  Word missing = (UINT64_MAX >> (64-width)) ^ (Word{1} << id);
  auto acquire = [&](Word mask) {
    mask &= missing;
    missing ^= mask;
    while (mask) {
      wait(team.state[__builtin_ctzll(mask)], gen);
      mask &= mask - 1;
    }
  };
  bool pending = team.distribute;
  auto slack = [&] {
    acquire(missing);
    for (unsigned b = id; b < lanes; b += width) columns[b](&d);
    pending = false;
  };
  auto ready = [&](const Op &op) {
    for (unsigned j = 0; j < op.waits; ++j)
      if (team.ready[p.waits[op.offset+j]].value.load(std::memory_order_acquire) != gen) return false;
    return true;
  };
  auto execute = [&](unsigned at) {
    const Op &op = p.ops[at];
    if (missing) acquire(op.state);
    if (team.distribute && shortRoot[op.task]) shortRoot[op.task](&d);
    else (d.*op.fn)();
    if (width != lanes) collect(d, op.logical);
    if (op.publish) team.ready[at].value.store(gen, std::memory_order_release);
  };
  // Bit i of done refers to head+i. The low search bits of local represent
  // the previous search positions; positions strictly before head are done.
  static_assert(search <= 16);
  unsigned head = p.begin[id], end = p.begin[id+1], done = 0;
  while (head < end) {
    const auto &first = p.ops[head];
    if (!ready(first)) {
      unsigned choices = (~done & ~1u) & ((1u << std::min(search + 1, end-head)) - 1);
      while (choices) {
        const unsigned delta = __builtin_ctz(choices);
        const auto &op = p.ops[head+delta];
        if (!(op.local & (~done << (search-delta))) && ready(op)) {
          execute(head + delta);
          done |= 1u << delta;
          break;
        }
        choices &= choices - 1;
      }
      if (choices) continue;
      if (pending) { slack(); continue; }
      for (unsigned j = 0; j < first.waits; ++j) wait(team.ready[p.waits[first.offset+j]], gen);
    }
    execute(head);
    const unsigned advance = __builtin_ctz(~(done | 1u));
    head += advance;
    done >>= advance;
  }
  if (pending) slack();
  if (width == lanes && !mtDeferredEvents.empty()) d.mtDeferredEventsByWorker[id] = mtTakeDeferredEvents();
  if (id) team.done[id].value.store(gen, std::memory_order_release);
}

#ifdef SCHEDULE_TRACE
void trace(SSimTop &d) {
  const auto *base = reinterpret_cast<const unsigned char *>(&d);
  static FILE *records = std::fopen("trace.bin", "wbx");
  if (!records) std::abort();
  joined();
  Digest regs[lanes];
  for (unsigned i = 0; i < lanes; ++i)
    regs[i] = XXH3_128bits(base + destinations[i].offset, destinations[i].size);
  Word staged = 0;
  for (auto s : staging) {
    auto h = XXH3_128bits(base + s.offset, s.size);
    staged = mix(mix(staged, h.a), h.b);
  }
  Word fields[] = {d.cycles, commits, fused, exceptions, interrupts, traps, order, staged};
  if (std::fwrite(fields, sizeof fields, 1, records) != 1 ||
      std::fwrite(events, sizeof events, 1, records) != 1 ||
      std::fwrite(regs, sizeof regs, 1, records) != 1) std::abort();
}
#endif
} // namespace

extern "C" void __real__ZN7SSimTop7mtStartEv(SSimTop *);
extern "C" void __real__ZN7SSimTop6stepMtEv(SSimTop *);
extern "C" void __wrap__ZN7SSimTop7mtStartEv(SSimTop *d) {
#ifdef SCHEDULE_TRACE
  if (std::getenv("GSIM_CONTROL")) return __real__ZN7SSimTop7mtStartEv(d);
#endif
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) || team.plan || d->mtBubbleProfile) std::abort();
  team.width = CPU_COUNT(&cpus);
  team.plan = choose(team.width);
  if (!team.plan) {
    std::fprintf(stderr, "No schedule built for %u physical workers\n", team.width);
    std::abort();
  }
  std::fprintf(stderr, "[schedule] workers=%u logical_lanes=%u\n", team.width, lanes);
  d->mtThreads.reserve(team.width - 1);
  for (unsigned id = 1; id < team.width; ++id) d->mtThreads.emplace_back([d, id] {
    d->mtPinWorker(id);
    Word seen = 0;
    d->mtReadyWorkers.fetch_add(1, std::memory_order_release);
    for (;;) {
      const Word gen = d->mtGeneration.load(std::memory_order_acquire);
      if (d->mtStop.load(std::memory_order_acquire)) return;
      if (gen == seen) { __builtin_ia32_pause(); continue; }
      worker(*d, id, gen);
      seen = gen;
    }
  });
  d->mtPinWorker(0);
  while (d->mtReadyWorkers.load(std::memory_order_acquire) != team.width - 1) __builtin_ia32_pause();
}

extern "C" void __wrap__ZN7SSimTop6stepMtEv(SSimTop *d) {
#ifdef SCHEDULE_TRACE
  ++step; commits = fused = exceptions = interrupts = traps = order = 0;
  std::memset(events, 0, sizeof events);
  if (!team.plan) {
    __real__ZN7SSimTop6stepMtEv(d);
    trace(*d);
    return;
  }
#endif
  team.distribute = !reset(*d);
  const Word gen = d->mtGeneration.fetch_add(1, std::memory_order_release) + 1;
  worker(*d, 0, gen);
  for (unsigned i = 1; i < team.width; ++i) wait(team.done[i], gen);
  bool failed = false;
  for (auto &q : d->mtDeferredEventsByWorker) if (!q.empty()) failed |= mtFlushDeferredEvents(q);
  if (failed) std::abort();
  ++d->cycles;
#ifdef SCHEDULE_TRACE
  trace(*d);
#endif
}
