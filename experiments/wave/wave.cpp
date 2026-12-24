#include "SimTop.h"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>

#ifdef WAVE_TRACE
#include "observe.inc"
#endif
#include "columns.inc"
#include "forward.inc"

namespace {
using Word = uint64_t;
using Fn = void (SSimTop::*)();
struct Span { unsigned bank, begin, end; };
struct Bank { unsigned src, dst, bytes; };
using Wait = unsigned short;
struct Task {
  Fn call;
  unsigned short id;
  bool future;
};
struct Op {
  unsigned offset;
  unsigned short count;
  bool publish;
  Task first;
  void (*forward)(SSimTop *);
};
struct Plan {
  const Op *ops;
  const Wait *waits;
  unsigned begin[SSimTop::kMtWorkerCount + 1];
  unsigned tail[SSimTop::kMtWorkerCount];
};
#include "schedule.inc"
#include "state_deps.inc"
static_assert(width == SSimTop::kMtWorkerCount);
struct alignas(64) Counter { std::atomic<Word> value{0}; };
struct Team {
  SSimTop *model = nullptr;
  const Plan *plan = nullptr;
  Counter state[width], done[width], run;
  // Each publisher owns a line for one generation. Advancing past a
  // consumer must not keep invalidating that consumer's cache line.
  Counter ready[sizeof(cold_ops)/sizeof(Op)];
  bool transferMoved = false, sawReset = false, skipUpdate = false, split = false;
  bool lookahead = false, distribute = false, live = false;
  unsigned window = 0, search = 12;
  bool partial = false, rolling = false, closed = false, preissue = false;
  Word launched = 0;
  Word inflight = 0, steps = 0, ahead = 0, overlapped = 0;
#ifdef WAVE_TRACE
  struct alignas(64) Range { Word first, last; } times[width];
  // Trace-only witnesses, sampled before returning from NEMU to the host.
  Counter frontGeneration[width], frontCompleted[width];
  Word interleaved = 0, coveredDrains = 0;
#endif
} team;
#ifdef WAVE_TRACE
thread_local Team::Range measured;
#endif

inline void wait(const Counter &flag, Word goal) {
  while (flag.value.load(std::memory_order_acquire) < goal) __builtin_ia32_pause();
}

#include "issue.inc"

void worker(SSimTop &d, unsigned id, Word gen) {
  const Plan &plan = *team.plan;
  // Prime evaluates only the pure T prefix, after the full T update. Its
  // matching steady wave must not apply memory or register updates twice.
  if (!team.skipUpdate) {
    if (!id && team.partial) {
      // Workers waiting only on remote banks need not pay the host lane's
      // state latency. All readers of its state acquire state[0] separately.
      team.run.value.store(gen, std::memory_order_release);
    }
    (d.*updates[id])();
    // Src(T) consumed Dst(T-1). Install this bank's saved T writes only
    // now, before workers may read Dst(T) in a T+1 codelet.
    if (team.transferMoved && apply[id]) apply[id](&d);
    team.state[id].value.store(gen, std::memory_order_release);
    if (!id && !team.partial) {
      for (unsigned i = 1; i < width; ++i) wait(team.state[i], gen);
      team.run.value.store(gen, std::memory_order_release);
    }
  }
#ifdef WAVE_TRACE
  measured = {};
#endif
  constexpr Word all = (Word(1)<<width)-1;
  Word missing = team.partial && !team.skipUpdate ? all ^ (Word(1)<<id) : 0;
  auto acquire = [&](Word mask) {
    mask &= missing;
    missing ^= mask;
    while (mask) {
      wait(team.state[__builtin_ctzll(mask)],gen);
      mask &= mask-1;
    }
  };
  auto needs = &plan==&steady ? steady_state : &plan==&prime ? prime_state : cold_state;
  bool pending = team.distribute && team.live && &plan != &prime;
  auto slack = [&] {
    if (!pending) return false;
    pending = false;
    acquire(all);
    columns[id](&d);
    return true;
  };
  auto run = [&](const Op &op) {
    if (missing) acquire(needs[&op-plan.ops]);
#ifdef WAVE_TRACE
    if (!op.first.future) measured.last = __builtin_ia32_rdtsc();
#endif
    if (op.forward) op.forward(&d);
    else if (team.distribute && team.live && shortRoot[op.first.id]) shortRoot[op.first.id](&d);
    else (d.*op.first.call)();
#ifdef WAVE_TRACE
    if (op.forward && !measured.first) measured.first = __builtin_ia32_rdtsc();
#endif
  };
  const bool split = team.split && id && &plan == &steady;
  auto release = [&] {
#ifdef WAVE_TRACE
    team.times[id] = measured;
#endif
    if (!mtDeferredEvents.empty()) d.mtDeferredEventsByWorker[id] = mtTakeDeferredEvents();
    if (id) team.done[id].value.store(gen, std::memory_order_release);
  };
  auto waitForHost = [&] {
    if (!id || team.skipUpdate) return true;
    while (team.run.value.load(std::memory_order_acquire) < gen) {
      if (d.mtStop.load(std::memory_order_acquire)) return false;
      __builtin_ia32_pause();
    }
    return true;
  };
  if (team.lookahead) {
    issue(plan,id,gen,split,run,release,slack,waitForHost);
  } else {
    if (!waitForHost()) return;
    slack();
    unsigned cursor = plan.begin[id];
    auto execute = [&](unsigned end) {
      for (; cursor < end; ++cursor) {
        const auto &op = plan.ops[cursor];
        for (unsigned j = 0; j < op.count; ++j)
          wait(team.ready[plan.waits[op.offset+j]],gen);
        run(op);
        if (op.publish) team.ready[cursor].value.store(gen, std::memory_order_release);
      }
    };
    execute(split ? plan.tail[id] : plan.begin[id+1]);
    release();
    execute(plan.begin[id+1]);
  }
  if (split && !mtDeferredEvents.empty()) std::abort();
}

void launch(SSimTop &d, const Plan &plan, bool skipUpdate) {
  team.plan = &plan;
  team.skipUpdate = skipUpdate;
  team.inflight = d.mtGeneration.fetch_add(1, std::memory_order_release) + 1;
}

void join(SSimTop &d) {
  worker(d, 0, team.inflight);
  for (unsigned i = 1; i < width; ++i) wait(team.done[i], team.inflight);
  team.inflight = 0;
}

#ifdef WAVE_TRACE
// T+1 writes are private, so Dst is the intact architectural T image.
void trace(SSimTop &d) {
  auto *base = reinterpret_cast<unsigned char *>(&d);
  static FILE *records = std::fopen("trace.bin", "wbx");
  if (!records) std::abort();
  joined();
  Digest stateHash[width];
  for (unsigned i = 0; i < width; ++i) {
    auto &b = banks[i];
    auto *data = base + b.dst;
    stateHash[i] = XXH3_128bits(data, b.bytes);
  }
  Word staged = 0;
  for (auto s : staging) {
    auto h = XXH3_128bits(base + s.begin, s.end - s.begin);
    staged = mix(mix(staged, h.a), h.b);
  }
  Word fields[] = {d.cycles, commits, fused, exceptions, interrupts, traps, order, staged};
  if (std::fwrite(fields, sizeof fields, 1, records) != 1 || std::fwrite(events, sizeof events, 1, records) != 1 ||
      std::fwrite(stateHash, sizeof stateHash, 1, records) != 1) std::abort();
  if (team.transferMoved) {
    Word first = UINT64_MAX, last = 0;
    for (auto &r : team.times) {
      if (r.first) first = std::min(first, r.first);
      last = std::max(last, r.last);
    }
    team.interleaved += first < last;
  }
}
#endif
} // namespace

extern "C" void __real__ZN7SSimTop7mtStartEv(SSimTop *);
extern "C" void __real__ZN7SSimTop6stepMtEv(SSimTop *);
extern "C" void __wrap__ZN7SSimTop7mtStartEv(SSimTop *d) {
  const char *w = std::getenv("GSIM_WAVE");
  if (!w || w[0] < '0' || w[0] > '2' || w[1] || team.model || d->mtBubbleProfile) std::abort();
  team.model = d;
  team.window = w[0] - '0';
  if (!team.window) return __real__ZN7SSimTop7mtStartEv(d);
  const char *state = std::getenv("GSIM_STATE");
  team.partial = state && !std::strcmp(state,"1");
  const char *rolling = std::getenv("GSIM_ROLL");
  team.rolling = rolling && !std::strcmp(rolling,"1");
  if (const char *n = std::getenv("GSIM_SEARCH"))
    team.search = std::min<unsigned>(128,std::strtoul(n,nullptr,10));
  const char *issue = std::getenv("GSIM_ISSUE");
  team.lookahead = issue && !std::strcmp(issue, "1");
  const char *stripes = std::getenv("GSIM_COLUMNS");
  team.distribute = stripes && !std::strcmp(stripes, "1");
  const char *batch = std::getenv("GSIM_DIFF_BATCH");
  const char *n = std::getenv("DIFFTEST_N");
  team.split = batch && !std::strcmp(batch, "1") && n && std::strtoull(n, nullptr, 10) > 1;
  const char *preissue = std::getenv("GSIM_PREISSUE");
  team.preissue = team.window == 2 && team.split && team.partial && team.lookahead &&
                  team.rolling && preissue && !std::strcmp(preissue, "1");
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) || CPU_COUNT(&cpus) != width) std::abort();
  d->mtThreads.reserve(width-1);
  for (unsigned id = 1; id < width; ++id) d->mtThreads.emplace_back([d, id] {
    d->mtPinWorker(id);
    Word seen = 0;
    d->mtReadyWorkers.fetch_add(1, std::memory_order_release);
    for (;;) {
      auto gen = d->mtGeneration.load(std::memory_order_acquire);
      if (d->mtStop.load(std::memory_order_acquire)) return;
      if (gen == seen) { __builtin_ia32_pause(); continue; }
      worker(*d, id, gen);
      seen = gen;
    }
  });
  d->mtPinWorker(0);
  while (d->mtReadyWorkers.load(std::memory_order_acquire) != width - 1) __builtin_ia32_pause();
}

extern "C" void __wrap__ZN7SSimTop6stepMtEv(SSimTop *d) {
#ifdef WAVE_TRACE
  ++step; commits = fused = exceptions = interrupts = traps = order = 0;
  std::memset(events, 0, sizeof events);
#endif
  if (!team.window) {
    __real__ZN7SSimTop6stepMtEv(d);
  } else {
    const bool reset = resetting(*d);
    if (reset && team.live) {
      std::fprintf(stderr, "reset re-entry after retiming is not supported\n");
      std::abort();
    }
    team.sawReset |= reset;
    if (team.sawReset && !reset && !team.live) {
      if (team.inflight) std::abort();
      team.live = true;
    }
    const bool open = team.window == 2 && team.live;
    if (open && !team.transferMoved) {
      if (team.inflight) std::abort();
      launch(*d, prime, false);
      join(*d);
      seedCarry(d);
      launch(*d, steady, true);
    } else if (!team.inflight) {
      launch(*d, open ? steady : cold, false);
    }
    join(*d);
    team.transferMoved = open;
    team.steps += open;
    bool failed = false;
    for (auto &q : d->mtDeferredEventsByWorker) if (!q.empty()) failed |= mtFlushDeferredEvents(q);
    if (failed) std::abort();
    ++d->cycles;
  }
#ifdef WAVE_TRACE
  trace(*d);
#endif
  // State banks and the proven host-independent cone may run while the
  // host consumes the immutable packet. Devices, DPI and host port accesses
  // stay behind team.run. Do not launch after the final display-dump frame.
  if (team.rolling && team.transferMoved && team.split && !team.closed) {
    launch(*d,steady,false);
    ++team.launched;
  }
}

// Drain overlap is idempotent when the rolling cut already launched the
// workers. No DPI producer can run before the next host release.
extern "C" void km_advance_state() {
  if (!team.window) std::abort();
  if (!team.live || (team.window == 2 && !team.transferMoved)) return;
  if (!team.inflight) launch(*team.model, team.transferMoved ? steady : cold, false);
  ++team.ahead;
}
extern "C" void km_reference_complete() {
  if (!team.inflight) return;
#ifdef WAVE_TRACE
  if (team.preissue) {
    for (unsigned id = 1; id < width; ++id) {
      if (team.frontGeneration[id].value.load(std::memory_order_acquire) == team.inflight) {
        ++team.coveredDrains;
        break;
      }
    }
  }
#endif
  for (unsigned id = 1; id < width; ++id) {
    if (team.state[id].value.load(std::memory_order_acquire) == team.inflight) {
      ++team.overlapped;
      break;
    }
  }
}
extern "C" void km_activity() {
  team.closed = true;
  std::fprintf(stderr, "[schedule] issue=%u columns=%u partial=%u launched=%lu preissue=%u front_ops=%u\n",
               unsigned(team.lookahead),unsigned(team.distribute),unsigned(team.partial),team.launched,
               unsigned(team.preissue), team.preissue ? frontCount : 0);
  unsigned outside = 0;
  if (team.split) for (unsigned i = 1; i < width; ++i) outside += steady.begin[i+1] - steady.tail[i];
  std::fprintf(stderr, "[wave] width=%u window=%u steps=%lu advanced=%lu fused_pairs=%lu drains_started=%lu overlapped=%lu outside_join=%lu\n",
      width, team.window, team.steps, team.steps * advanced, team.steps * fusedPairs, team.ahead, team.overlapped,
      outside * team.steps);
#ifdef WAVE_TRACE
  Word frontWork = 0;
  for (auto &c : team.frontCompleted) frontWork += c.value.load(std::memory_order_acquire);
  std::fprintf(stderr, "[trace] interleaved=%lu record_bytes=%zu before_host=%lu covered_drains=%lu\n",
               team.interleaved, 8 * sizeof(Word) + sizeof events + width * sizeof(Digest),
               frontWork, team.coveredDrains);
#endif
}
