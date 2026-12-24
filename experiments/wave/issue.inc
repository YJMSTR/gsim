struct IssueOp {
  Word local[2];
  unsigned wait;
  unsigned short count;
  bool publish;
};
struct alignas(64) IssueToken { std::atomic<Word> value{0}; };
struct IssueSchedule {
  const IssueOp *ops;
  const unsigned *waits;
  IssueToken *tokens;
};
#include "issue_plan.inc"

// Remote publications carry the full generation, even at plan changes.
template<class Run, class Release, class Slack, class HostGate>
void issue(const Plan &plan, unsigned id, Word gen, bool split, Run run, Release release, Slack slack,
           HostGate waitForHost) {
  const IssueSchedule &schedule = issue_schedule_for(plan);
  const unsigned base = plan.begin[id];
  const unsigned count = (split ? plan.tail[id] : plan.begin[id+1]) - base;
  const IssueOp *ops = schedule.ops + base;
  const Op *work = plan.ops + base;
  IssueToken *tokens = schedule.tokens;
  const unsigned *waits = schedule.waits;
  Word done[2] = {};

  auto remoteReady = [&](const IssueOp &op) {
    for (unsigned j = 0; j < op.count; ++j) {
      const IssueToken &token = tokens[waits[op.wait + j]];
      if (token.value.load(std::memory_order_acquire) != gen) return false;
    }
    return true;
  };
  auto ready = [&](unsigned at) {
    const IssueOp &op = ops[at];
    if ((op.local[0] & ~done[0]) | (op.local[1] & ~done[1])) return false;
    return remoteReady(op);
  };
  auto execute = [&](unsigned at) {
    run(work[at]);
    const IssueOp &op = ops[at];
    if (op.publish) tokens[base + at].value.store(gen, std::memory_order_release);
    done[at >> 6] |= Word{1} << (at & 63);
  };
  auto finished = [&](unsigned at) {
    return (done[at >> 6] >> (at & 63)) & 1;
  };

  // At a rolling entry the caller may still be consuming the previous
  // cycle. Only run independent pure operations. Never block on a bank:
  // a terminal host can stop the team without launching another step.
  if (split && team.preissue && !team.skipUpdate && team.run.value.load(std::memory_order_acquire) < gen) {
    Word candidates[] = {front[id][0], front[id][1]};
    auto banksReady = [&](Word mask) {
      if (mask & 1) return false;
      while (mask) {
        if (team.state[__builtin_ctzll(mask)].value.load(std::memory_order_acquire) < gen) return false;
        mask &= mask - 1;
      }
      return true;
    };
    bool progress;
    do {
      progress = false;
      for (unsigned k = 0; k < 2; ++k) {
        for (Word bits = candidates[k]; bits; bits &= bits-1) {
          if (team.run.value.load(std::memory_order_acquire) >= gen) goto host;
          unsigned bit = __builtin_ctzll(bits), at = 64*k + bit;
          if (!ready(at) || !banksReady(steady_state[base + at])) continue;
          execute(at);
          candidates[k] &= ~(Word{1} << bit);
          progress = true;
#ifdef WAVE_TRACE
          if (team.run.value.load(std::memory_order_acquire) < gen) {
            team.frontCompleted[id].value.fetch_add(1, std::memory_order_relaxed);
            team.frontGeneration[id].value.store(gen, std::memory_order_release);
          }
#endif
        }
      }
    } while (progress);
  }
host:
  if (!waitForHost()) return;

  unsigned head = 0;
  while (head < count) {
    while (head < count && finished(head)) ++head;
    if (head == count) break;
    if (remoteReady(ops[head])) {
      execute(head);
      continue;
    }

    // Bypass completed runs without repeatedly walking the same holes.
    bool progressed = false;
    unsigned end = std::min(count,head+1+team.search);
    for (unsigned at = head+1; at < end;) {
      unsigned k = at>>6;
      Word pending = (~done[k]) & (~Word(0) << (at&63));
      if (!pending) {
        at = (k+1)<<6;
        continue;
      }
      at = (k<<6) + __builtin_ctzll(pending);
      if (at>=end) break;
      if (ready(at)) {
        execute(at);
        progressed = true;
        break;
      }
      ++at;
    }
    if (progressed || slack()) continue;

    // No independent local work is ready. Wait only for the head's remote
    // predecessors; all of its local predecessors are already complete.
    const IssueOp &blocked = ops[head];
    for (unsigned j = 0; j < blocked.count; ++j) {
      const IssueToken &token = tokens[waits[blocked.wait + j]];
      while (token.value.load(std::memory_order_acquire) != gen)
        __builtin_ia32_pause();
    }
  }
  slack();
  release();
  for (unsigned at = count; at < plan.begin[id+1]-base; ++at) {
    while (!ready(at)) __builtin_ia32_pause();
    execute(at);
  }
}
