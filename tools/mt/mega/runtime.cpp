// One host receiver, one model and one persistent team per process.
#include <atomic>
#include <cstdint>
#include <cstring>

extern "C" {
extern unsigned char __gsim_mt_cg_root_0[] __asm__("diffstate_buffer");
extern unsigned char __gsim_mt_cg_table_0[] __asm__("_ZTV10DPICBuffer");
extern unsigned char __gsim_mt_cg_target_0[] __asm__("_ZN10DPICBuffer3getEii");
}

// The certified order assumes the single-slot DPICBuffer implementation.
// Check the receiver and its actual get() slot only after host construction.
static bool receiversReady() {
  const void* rootTable = nullptr;
  std::memcpy(&rootTable, &__gsim_mt_cg_root_0, sizeof(rootTable));
  if (rootTable == nullptr) return false;
  const void* receiver = nullptr;
  std::memcpy(&receiver, rootTable, sizeof(receiver));
  if (receiver == nullptr) return false;
  const void* vptr = nullptr;
  std::memcpy(&vptr, receiver, sizeof(vptr));
  const std::uintptr_t expectedVptr = reinterpret_cast<std::uintptr_t>(&__gsim_mt_cg_table_0) + 16ULL;
  if (reinterpret_cast<std::uintptr_t>(vptr) != expectedVptr) return false;
  const void* slotFn = nullptr;
  std::memcpy(&slotFn, static_cast<const char*>(vptr) + 16ULL, sizeof(slotFn));
  return slotFn == static_cast<const void*>(&__gsim_mt_cg_target_0);
}

static_assert(std::atomic<bool>::is_always_lock_free);
static std::atomic<bool> receiverLive{false};
extern "C" void startSharedHost() asm("__real__Z21diffstate_buffer_initv");
extern "C" void endSharedHost() asm("__real__Z21diffstate_buffer_freev");
extern "C" void observeStart() asm("__wrap__Z21diffstate_buffer_initv");
extern "C" void observeEnd() asm("__wrap__Z21diffstate_buffer_freev");
extern "C" void observeStart() {
  receiverLive.store(false, std::memory_order_release);
  startSharedHost();
  receiverLive.store(receiversReady(), std::memory_order_release);
}
extern "C" void observeEnd() {
  receiverLive.store(false, std::memory_order_release);
  endSharedHost();
}

#include "portfolio.h"
#include "native_index.inc"
#include "../model.h"
#include "deferred_order.h"
#include "rotating_epoch.h"
#include <iterator>
#include "slices.cpp.inc"

// These hooks are part of the generated task ABI. The release never asks a
// task to invoke the shadow checker.
extern "C" {
extern const Byte pulse_audit = 0;
void pulse_check(const Word* entry, void (*compute)(Word*), unsigned words) {
  alignas(64) Word copy[64];
  if (!pulse_audit || words > std::size(copy) || entry[0] != 1) std::abort();
  std::memcpy(copy, entry, words * sizeof(Word));
  compute(copy);
  if (std::memcmp(copy, entry, words * sizeof(Word))) std::abort();
}

void mtCheckPredicate(unsigned site, unsigned before, unsigned after) {
  if (before != after) {
    std::fprintf(stderr, "predicate mismatch at site %u\n", site);
    std::abort();
  }
}
}

namespace {
using Body = void (*)(Model*);
using Guard = int (*)(Model*);
constexpr unsigned tasks = std::size(original);
constexpr unsigned workers = std::size(update);
struct Key { Word mask; unsigned base; };
struct Feedback { Word mask; unsigned key; };
struct Row { Word mask; unsigned base, first, end; };

#include "guards.inc"
#include "policy.inc"
#include "keycode.inc"
#ifndef __AVX512BW__
#error Compiled probes require AVX512BW zero-filled private snapshots
#endif
static_assert(std::size(keyChecks) == tasks && sizeof(Line) == 64);
static_assert([] {
  for (unsigned t = 0; t < tasks; ++t) {
    if (bool(keyChecks[t]) != (bodies[t] && cacheBegin[t] < cacheBegin[t + 1])) return false;
  }
  return true;
}());
#include "bulk.inc"
#include "secondary.inc"
static_assert(std::size(seedGuards) == tasks && std::size(seedBodies) == tasks);

struct LaneOp {
  Word local, states;
  unsigned first;
  unsigned short count, task, signal;
};
#include "order.inc"

struct Execution : Model::MtExtension {
  // Keep the portfolio slots in the reference layout even when every
  // eligible secondary implementation is probed unconditionally.
  alignas(64) Portfolio attempts[hotCount]{};
  void evaluate(Model* model, unsigned t, Body body) {
    if (seedGuards[t]) {
      auto& attempt = attempts[hotIndex[t]];
      if (PORTFOLIO_ALWAYS || attempt.probe()) {
        const bool ok = seedGuards[t](model);
        if (!PORTFOLIO_ALWAYS) attempt.observe(ok);
        if (ok) {
          seedBodies[t](model);
          return;
        }
      }
    }
    body(model);
  }

  alignas(64) bool valid[hotCount]{};
  alignas(64) RotatingEpoch reuse[hotCount]{};
  std::vector<Line> cache{cacheBegin[tasks]};
  #include "banks.inc"
  bool useCertified = false;
  #include "wave.h"

  Execution() {
    for (unsigned t = 0; t < tasks; ++t) reuse[hotIndex[t]].stagger(t);
  }
  ~Execution() override {
#ifdef CROSS_AUDIT
    reportWave();
#endif
  }

  bool matches(const Byte* data, unsigned t) const {
    const int match = keyChecks[t](data, cache[cacheBegin[t]].bytes);
    return match;
  }

  // A post-store key is a valid input witness only when every byte read
  // and written by this evaluation has kept its original value. A task
  // that emitted an event must run again even on identical input bytes.
  void fill(Model* model, const Byte* data, unsigned t, Body body) {
    valid[hotIndex[t]] = false;
    for (unsigned j = feedbackBegin[t]; j < feedbackBegin[t + 1]; ++j) {
      auto [mask, key] = feedback[j];
      cache[key].save(data + keys[key].base, mask);
    }
    const auto events = deferred[t] ? mtDeferredEvents.size() : 0;
    evaluate(model, t, body);
    if (deferred[t] && mtDeferredEvents.size() != events) return;
    for (unsigned j = feedbackBegin[t]; j < feedbackBegin[t + 1]; ++j) {
      auto [mask, key] = feedback[j];
      if (cache[key].differences(data + keys[key].base, mask)) return;
    }
    for (unsigned j = cacheBegin[t]; j < cacheBegin[t + 1]; ++j)
      cache[j].save(data + keys[j].base, keys[j].mask);
    valid[hotIndex[t]] = true;
  }

  void dispatch(Model* model, const Byte* data, unsigned t, Word gen) {
    if (runSlices(model, t, gen)) return;
    Body body = bodies[t];
    if (!body) {
      if (bulkBodies[t]) {
        bulkBodies[t](model);
        return;
      }
      if (rawForks[t]) rawForks[t](model);
      else (model->*original[t])();
      return;
    }
    if (cacheBegin[t] == cacheBegin[t + 1]) {
      evaluate(model, t, body);
    } else if (!reuse[hotIndex[t]].probe()) {
      valid[hotIndex[t]] = false;
      evaluate(model, t, body);
    } else if (valid[hotIndex[t]] && matches(data, t)) {
      reuse[hotIndex[t]].observe(true);
    } else {
      reuse[hotIndex[t]].observe(false);
      fill(model, data, t, body);
    }
  }
};
}  // namespace

void Model::mtInstallExtension() { mtExtension = new Execution; }

extern "C" void native_online(Model* model, unsigned t) {
  if (!model->mtExtension) std::abort();
  auto* ext = static_cast<Execution*>(model->mtExtension);
  const auto* data = reinterpret_cast<const Byte*>(model);
  const Word gen = model->mtGeneration.load(std::memory_order_relaxed);
  ext->dispatch(model, data, t, gen);
}

// Keep constructor, initializer, pinning, destructor and stop protocol in
// the generated model. The host is lane zero, not a 49th worker.
extern "C" void waveStart(Model*) asm("__wrap__ZN7SSimTop7mtStartEv");
extern "C" void waveStep(Model*) asm("__wrap__ZN7SSimTop6stepMtEv");
extern "C" void waveDestroy(Model*) asm("__wrap__ZN7SSimTopD1Ev");
extern "C" void destroyModel(Model*) asm("__real__ZN7SSimTopD1Ev");
extern "C" void waveStart(Model* m) {
  if (m->mtBubbleProfile || m->mtExtension) std::abort();
  m->mtInstallExtension();
  auto* execution = static_cast<Execution*>(m->mtExtension);
  m->mtThreads.reserve(workers - 1);
  for (unsigned w = 1; w < workers; ++w)
    m->mtThreads.emplace_back([execution, m, w] { execution->worker(m, w); });
  m->mtPinWorker(0);
  while (m->mtReadyWorkers.load(std::memory_order_acquire) != workers - 1) _mm_pause();
}
extern "C" void waveStep(Model* m) {
  static_cast<Execution*>(m->mtExtension)->step(m);
}
extern "C" void waveDestroy(Model* m) {
  // Drain the last effect-free region before destroying extension storage.
  m->mtStopWorkers();
  destroyModel(m);
}
