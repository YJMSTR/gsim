#include "model.h"

#include <chrono>
#include <iterator>

#include "slices.cpp.inc"

extern "C" {
#ifdef GSIM_MT_CHECK
extern const Byte pulse_audit = 1;
#else
extern const Byte pulse_audit = 0;
#endif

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

struct Operation {
  Word local, state;
  unsigned first, end, task, signal;
};
struct Key { Word mask; unsigned base; };
struct Feedback { Word mask; unsigned key; };
struct Row { Word mask; unsigned base, first, end; };
struct Subscriber { Word mask; unsigned task, reserved; };
struct Spill { unsigned offset, task; Byte value; };
static_assert(sizeof(Subscriber) == 16 && sizeof(Spill) == 12);
extern "C" const Line mt_expected[];
extern "C" const Subscriber mt_targets[];
extern "C" const Spill mt_spill[];

#include "schedule.inc"
#include "guards.inc"
#include "policy.inc"

#ifdef GSIM_MT_CHECK
extern "C" const Byte mt_values[];
extern "C" const unsigned mt_needs[];

struct Counts {
  Word residual = 0, rejected = 0, reused = 0;
};
#endif

#ifdef GSIM_MT_MEASURE
using Clock = std::chrono::steady_clock;
struct alignas(64) Cost {
  Word calls = 0, ns = 0;
  void add(Clock::time_point start) {
    ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    ++calls;
  }
};

template<size_t N>
void report(const char* file, const Cost (&cost)[N]) {
  auto path = std::string(std::getenv("GSIM_PROFILE_DIR")) + '/' + file;
  FILE* out = std::fopen(path.c_str(), "wx");
  if (!out) std::abort();
  for (unsigned i = 0; i < N; ++i) {
    std::fprintf(out, "%u,%llu,%llu\n", i, static_cast<unsigned long long>(cost[i].calls),
                 static_cast<unsigned long long>(cost[i].ns));
  }
  if (std::fclose(out)) std::abort();
}
#endif

struct alignas(64) Ticket { std::atomic<Word> value{0}; };

struct Execution : Model::MtExtension {
  Ticket published[slotCount];
  std::atomic<Word> rejected[tasks]{};
  bool valid[tasks]{};
  std::vector<Line> cache{cacheBegin[tasks]};
#ifdef GSIM_MT_MEASURE
  Cost bank[workers], service[tasks];
  bool trial = std::getenv("GSIM_MT_DENSE_TRIAL") != nullptr;
#endif
#ifdef GSIM_MT_CHECK
  Counts checks[tasks];
#endif

  Execution() {
    execute = [](Model* d, int w) { static_cast<Execution*>(d->mtExtension)->work(d, w); };
  }

  ~Execution() override {
#ifdef GSIM_MT_MEASURE
    report("banks.csv", bank);
    report("tasks.csv", service);
#endif
#ifdef GSIM_MT_CHECK
    Counts total;
    for (const auto& c : checks) {
      total.residual += c.residual;
      total.rejected += c.rejected;
      total.reused += c.reused;
    }
    std::fprintf(stderr, "[gsim-mt] residual=%llu rejected=%llu reused=%llu\n",
                 static_cast<unsigned long long>(total.residual),
                 static_cast<unsigned long long>(total.rejected),
                 static_cast<unsigned long long>(total.reused));
#endif
  }

  // Compare only the producer's certified bytes, once per line. In the zero
  // partition the expected operand is a constant, not a second memory stream.
  template<bool Zero>
  void notify(const Byte* data, unsigned first, unsigned end, Word gen) {
    static constexpr Line zero{};
    for (unsigned i = first; i < end; ++i) {
      const Row& row = rows[i];
      const Line& expected = Zero ? zero : mt_expected[i];
      Word diff = expected.differences(data + row.base, row.mask);
#ifdef GSIM_MT_CHECK
      Word scalar = 0;
      for (Word bits = row.mask; bits; bits &= bits - 1) {
        unsigned bit = __builtin_ctzll(bits);
        if (data[row.base + bit] != mt_expected[i].bytes[bit]) scalar |= bits & -bits;
      }
      if (scalar != diff) std::abort();
#endif
      if (!diff) continue;
      for (unsigned j = row.first; j < row.end; ++j) {
        const Subscriber& sub = mt_targets[j];
        if (diff & sub.mask) rejected[sub.task].store(gen, std::memory_order_relaxed);
      }
    }
  }

  // Each subscriber acquires this state ticket or an intermediate task
  // that already acquired it. A rejection never has to be cleared: every
  // publisher that can reject this consumer precedes its issue in the DAG.
  void commit(Model* model, const Byte* data, unsigned w, Word gen) {
    (model->*update[w])();
    notify<true>(data, qBegin[w], qSplit[w], gen);
    notify<false>(data, qSplit[w], qBegin[w + 1], gen);
    published[w].value.store(gen, std::memory_order_release);
  }

  bool matches(const Byte* data, unsigned t) const {
    for (unsigned i = cacheBegin[t]; i < cacheBegin[t + 1]; ++i) {
      if (cache[i].differences(data + keys[i].base, keys[i].mask)) return false;
    }
    return true;
  }

  void fill(Model* model, const Byte* data, unsigned t, Body body) {
    // A post-store key is a valid input witness only when every byte that
    // was both read and written is unchanged across this actual evaluation.
    valid[t] = false;
    for (unsigned j = feedbackBegin[t]; j < feedbackBegin[t + 1]; ++j) {
      auto [mask, key] = feedback[j];
      cache[key].save(data + keys[key].base, mask);
    }
    const auto events = deferred[t] ? mtDeferredEvents.size() : 0;
    body(model);
    if (deferred[t] && mtDeferredEvents.size() != events) return;
    for (unsigned j = feedbackBegin[t]; j < feedbackBegin[t + 1]; ++j) {
      auto [mask, key] = feedback[j];
      if (cache[key].differences(data + keys[key].base, mask)) return;
    }
    for (unsigned j = cacheBegin[t]; j < cacheBegin[t + 1]; ++j)
      cache[j].save(data + keys[j].base, keys[j].mask);
    valid[t] = true;
  }

  void dispatch(Model* model, const Byte* data, unsigned t, Word gen) {
    if (runSlices(model, t, gen)) return;
    Body body = bodies[t];
#ifdef GSIM_MT_MEASURE
    if (trial && eligible[t]) body = nullptr;
#endif
    if (!body) {
      (model->*original[t])();
      return;
    }
    if (rejected[t].load(std::memory_order_relaxed) == gen || (guards[t] && !guards[t](model))) {
      (model->*original[t])();
      // A dense fallback is not a constant-store certificate. Check the
      // actual values before publishing its dependent tasks.
      if (cacheBegin[t] != cacheBegin[t + 1]) valid[t] = false;
      notify<false>(data, spillRows[t], spillRows[t + 1], gen);
      for (unsigned j = spill[t]; j < spill[t + 1]; ++j) {
        const Spill& s = mt_spill[j];
        if (data[s.offset] != s.value) rejected[s.task].store(gen, std::memory_order_relaxed);
      }
#ifdef GSIM_MT_CHECK
      ++checks[t].rejected;
#endif
      return;
    }
#ifdef GSIM_MT_CHECK
    ++checks[t].residual;
    for (unsigned j = needBegin[t]; j < needBegin[t + 1]; ++j) {
      const unsigned* r = mt_needs + 3 * j;
      if (r[0] != t || std::memcmp(data + r[1], mt_values + r[1], r[2] - r[1])) {
        std::fprintf(stderr, "invalid specialization: task %u, generation %llu\n", t,
                     static_cast<unsigned long long>(gen));
        std::abort();
      }
    }
#endif
    if (cacheBegin[t] == cacheBegin[t + 1]) {
      body(model);
    } else if (valid[t] && matches(data, t)) {
#ifdef GSIM_MT_CHECK
      ++checks[t].reused;
      const auto events = mtDeferredEvents.size();
      (model->*original[t])();
      if (!matches(data, t) || mtDeferredEvents.size() != events) std::abort();
#endif
    } else {
      fill(model, data, t, body);
    }
  }

  void issue(Model* model, const Byte* data, const Operation& op, Word gen) {
#ifdef GSIM_MT_MEASURE
    auto start = Clock::now();
#endif
    dispatch(model, data, op.task, gen);
#ifdef GSIM_MT_MEASURE
    service[op.task].add(start);
#endif
    if (op.signal) published[op.signal].value.store(gen, std::memory_order_release);
  }

  const Ticket* missing(const Operation& op, Word gen, Word& acquired) const {
    for (unsigned j = op.first; j < op.end; ++j) {
      const Ticket* p = &published[joins[j]];
      if (p->value.load(std::memory_order_acquire) != gen) return p;
    }
    for (Word bits = op.state & ~acquired; bits; bits &= bits - 1) {
      const Ticket* p = &published[__builtin_ctzll(bits)];
      if (p->value.load(std::memory_order_acquire) != gen) return p;
      acquired |= bits & -bits;
    }
    return nullptr;
  }

  void work(Model* model, unsigned w) {
    const auto* bytes = reinterpret_cast<const Byte*>(model);
    const Word gen = model->mtGeneration.load(std::memory_order_relaxed);
#ifdef GSIM_MT_MEASURE
    auto start = Clock::now();
#endif
    commit(model, bytes, w, gen);
#ifdef GSIM_MT_MEASURE
    bank[w].add(start);
#endif
    Word done = 0, acquired = Word{1} << w;
    unsigned head = lane[w], end = lane[w + 1];
    while (head < end) {
      const Ticket* blocked = missing(queue[head], gen, acquired);
      if (!blocked) {
        issue(model, bytes, queue[head], gen);
        while (done & 1) {
          ++head;
          done >>= 1;
        }
        ++head;
        done >>= 1;
        continue;
      }
      // Bit zero of done denotes head + 1. No earlier position can be
      // unfinished, so all local edges beyond the window are satisfied.
      for (Word pending = window & ~done; pending; pending &= pending - 1) {
        unsigned delta = 1 + __builtin_ctzll(pending);
        if (delta >= end - head) break;
        const Operation& next = queue[head + delta];
        if (next.local & (~(done << 1) << (64 - delta))) continue;
        if (missing(next, gen, acquired)) continue;
        issue(model, bytes, next, gen);
        done |= pending & -pending;
        blocked = nullptr;
        break;
      }
      if (blocked) {
        for (int i = 0; i < 8 && blocked->value.load(std::memory_order_relaxed) != gen; ++i)
          _mm_pause();
      }
    }
  }
};

}  // namespace

void Model::mtInstallExtension() { mtExtension = new Execution; }
