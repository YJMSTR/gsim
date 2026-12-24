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

namespace {
using Word = uint64_t;
using Fn = void (SSimTop::*)();
struct Span { unsigned bank, begin, end; };
struct Bank { unsigned src, dst, bytes; };
struct Wait { unsigned short lane, ticket; };
struct Task {
  Fn call;
  unsigned short offset, count;
  bool future;
};
struct Op {
  unsigned offset;
  unsigned short count;
  bool publish;
  Task first;
  void (*pair)(SSimTop *);
};
struct Plan {
  const Op *ops;
  const Wait *waits;
  unsigned begin[SSimTop::kMtWorkerCount + 1];
  unsigned tail[SSimTop::kMtWorkerCount];
};
#include "schedule.inc"
static_assert(width == SSimTop::kMtWorkerCount);
struct alignas(64) Counter { std::atomic<Word> value{0}; };
struct Team {
  SSimTop *model = nullptr;
  const Plan *plan = nullptr;
  Counter state[width], progress[width], done[width], run;
  bool transferMoved = false, sawReset = false, skipUpdate = false, split = false;
  unsigned window = 0;
  Word inflight = 0, steps = 0, ahead = 0, overlapped = 0;
#ifdef WAVE_TRACE
  struct alignas(64) Range { Word first, last; } times[width];
  Word interleaved = 0;
#endif
} team;
#ifdef WAVE_TRACE
thread_local Team::Range measured;
#endif

inline void wait(const Counter &flag, Word goal) {
  while (flag.value.load(std::memory_order_acquire) < goal) __builtin_ia32_pause();
}

inline void transfer(void *src, const void *dst, unsigned bytes, const Span &span) {
  unsigned end = std::min(bytes, span.end);
  if (span.begin < end)
    SSimTop::mtConeCommitBlock(static_cast<unsigned char *>(src) + span.begin,
        static_cast<const unsigned char *>(dst) + span.begin, end - span.begin, nullptr, 0, 0);
}

inline void handoff(SSimTop &d, const Task &task) {
  auto *base = reinterpret_cast<unsigned char *>(&d);
  for (unsigned j = 0; j < task.count; ++j) {
    const auto &s = shifted[task.offset + j];
    const auto &b = banks[s.bank];
    transfer(base + b.src, base + b.dst, b.bytes, s);
  }
}

inline void invoke(SSimTop &d, const Task &task) {
  if (task.future && task.count) handoff(d, task);
#ifdef WAVE_TRACE
  if (!task.future) measured.last = __builtin_ia32_rdtsc();
#endif
  (d.*task.call)();
#ifdef WAVE_TRACE
  if (task.future && !measured.first) measured.first = __builtin_ia32_rdtsc();
#endif
  if (!task.future && task.count) handoff(d, task);
}

void worker(SSimTop &d, unsigned id, Word gen) {
  const Plan &plan = *team.plan;
  // Prime evaluates only the pure T prefix, after the full T update. Its
  // matching steady wave must not apply memory or register updates twice.
  if (!team.skipUpdate) {
    (d.*updates[id])();
    if (id) {
      team.state[id].value.store(gen, std::memory_order_release);
      while (team.run.value.load(std::memory_order_acquire) < gen) {
        if (d.mtStop.load(std::memory_order_acquire)) return;
        __builtin_ia32_pause();
      }
    } else {
      for (unsigned i = 1; i < width; ++i) wait(team.state[i], gen);
      team.run.value.store(gen, std::memory_order_release);
    }
  }
#ifdef WAVE_TRACE
  measured = {};
#endif
  const Word epoch = gen << 16;
  unsigned cursor = plan.begin[id];
  auto execute = [&](unsigned end) {
    for (; cursor < end; ++cursor) {
      const auto &op = plan.ops[cursor];
      for (unsigned j = 0; j < op.count; ++j) {
        const auto &dep = plan.waits[op.offset + j];
        wait(team.progress[dep.lane], epoch + dep.ticket);
      }
      if (op.pair) {
#ifdef WAVE_TRACE
        measured.last = __builtin_ia32_rdtsc();
#endif
        op.pair(&d);
#ifdef WAVE_TRACE
        if (!measured.first) measured.first = __builtin_ia32_rdtsc();
#endif
      } else {
        invoke(d, op.first);
      }
      if (op.publish) team.progress[id].value.store(epoch + cursor - plan.begin[id] + 1, std::memory_order_release);
    }
  };
  const bool split = team.split && id && &plan == &steady;
  execute(split ? plan.tail[id] : plan.begin[id+1]);
#ifdef WAVE_TRACE
  team.times[id] = measured;
#endif
  if (!mtDeferredEvents.empty()) d.mtDeferredEventsByWorker[id] = mtTakeDeferredEvents();
  if (id) team.done[id].value.store(gen, std::memory_order_release);
  if (split) {
    // The host may consume T now. Only private, terminal T+1 work remains.
    // The next state's barrier also joins these tails before any consumer.
    execute(plan.begin[id+1]);
    if (!mtDeferredEvents.empty()) std::abort();
  }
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
// At a mixed cut, advanced Src already contains the completed T destination.
// Canonicalize in a scratch buffer only; never mutate live state for tracing.
void trace(SSimTop &d) {
  auto *base = reinterpret_cast<unsigned char *>(&d);
  static std::vector<unsigned char> scratch(sizeof(SSimTop::MtRegisterBlockW0));
  static FILE *records = std::fopen("trace.bin", "wbx");
  if (!records) std::abort();
  joined();
  Digest stateHash[width];
  for (unsigned i = 0; i < width; ++i) {
    auto &b = banks[i];
    auto *data = base + b.dst;
    if (team.transferMoved) {
      scratch.resize(b.bytes);
      std::memcpy(scratch.data(), base + b.src, b.bytes);
      for (unsigned j = bounds[i]; j < bounds[i+1]; ++j) {
        auto &s = remaining[j];
        if (s.begin < b.bytes) std::memcpy(scratch.data() + s.begin, data + s.begin, std::min(s.end, b.bytes) - s.begin);
      }
      data = scratch.data();
    }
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

// The four original translation units keep reset and all RAM stores. Only
// register spans already handed off in the preceding wave are excluded.
void wave_transfer(unsigned i, void *src, const void *dst, unsigned bytes) {
  if (!team.transferMoved) return SSimTop::mtConeCommitBlock(src, dst, bytes, nullptr, 0, 0);
  for (unsigned j = bounds[i]; j < bounds[i+1]; ++j) transfer(src, dst, bytes, remaining[j]);
}

extern "C" void __real__ZN7SSimTop7mtStartEv(SSimTop *);
extern "C" void __real__ZN7SSimTop6stepMtEv(SSimTop *);
extern "C" void __wrap__ZN7SSimTop7mtStartEv(SSimTop *d) {
  const char *w = std::getenv("GSIM_WAVE");
  if (!w || w[0] < '0' || w[0] > '2' || w[1] || team.model || d->mtBubbleProfile) std::abort();
  team.model = d;
  team.window = w[0] - '0';
  if (!team.window) return __real__ZN7SSimTop7mtStartEv(d);
  const char *batch = std::getenv("GSIM_DIFF_BATCH");
  const char *n = std::getenv("DIFFTEST_N");
  team.split = batch && !std::strcmp(batch, "1") && n && std::strtoull(n, nullptr, 10) > 1;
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
    if (reset && team.transferMoved) {
      std::fprintf(stderr, "reset re-entry after retiming is not supported\n");
      std::abort();
    }
    team.sawReset |= reset;
    const bool open = team.window == 2 && team.sawReset && !reset;
    if (open && !team.transferMoved) {
      if (team.inflight) std::abort();
      launch(*d, prime, false);
      join(*d);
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
}

// This hook is reached only at a queue drain. Workers can start the next
// state update while NEMU consumes immutable packets. No host call or DPI
// producer can execute until the next step releases the state barrier.
extern "C" void km_advance_state() {
  if (!team.window || team.inflight) std::abort();
  if (team.window == 2 && !team.transferMoved) return;
  launch(*team.model, team.transferMoved ? steady : cold, false);
  ++team.ahead;
}
extern "C" void km_reference_complete() {
  if (!team.inflight) return;
  for (unsigned id = 1; id < width; ++id) {
    if (team.state[id].value.load(std::memory_order_acquire) == team.inflight) {
      ++team.overlapped;
      break;
    }
  }
}
extern "C" void km_activity() {
  unsigned outside = 0;
  if (team.split) for (unsigned i = 1; i < width; ++i) outside += steady.begin[i+1] - steady.tail[i];
  std::fprintf(stderr, "[wave] width=%u window=%u steps=%lu advanced=%lu fused_pairs=%lu drains_started=%lu overlapped=%lu outside_join=%lu\n",
      width, team.window, team.steps, team.steps * advanced, team.steps * fusedPairs, team.ahead, team.overlapped,
      outside * team.steps);
#ifdef WAVE_TRACE
  std::fprintf(stderr, "[trace] interleaved=%lu record_bytes=%zu\n", team.interleaved,
      8 * sizeof(Word) + sizeof events + width * sizeof(Digest));
#endif
}
