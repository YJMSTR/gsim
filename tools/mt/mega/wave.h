// Included inside Execution. Lane zero stays on the host thread.
static_assert(workers==48 && laneWindow==16 && certified::laneWindow==16);
#include "cut.inc"
#ifdef CROSS_AUDIT
#include "layout.inc"
#endif

// Keep both adjacent generations on one line per single-writer signal. A
// publisher cannot get to g+2 until the host has acquired all g completions.
struct alignas(64) Epoch { std::atomic<Word> tag[2]{}; };
Epoch tickets[laneSlots > certified::laneSlots ? laneSlots : certified::laneSlots];
struct alignas(64) Frontier { std::atomic<Word> stamp{0}; };
Frontier progress[workers];
static constexpr Word all=65535;
static constexpr Word complete(Word g) { return (g<<16)|all; }

#ifdef CROSS_AUDIT
// Aggregate diagnostic only. Never used by dispatch or by the planner.
struct alignas(64) Interval { Word stateStart, stateEnd, firstStart, firstEnd, lastEnd, roots; };
Interval times[2][workers]{};
Word frames=0, lastEnd=0, uStart=0, uEnd=0, tStart=0, tEnd=0, roots=0;
static Word now() { _mm_lfence(); Word x=__rdtsc(); _mm_lfence(); return x; }
void collect(Word g) {
  Word end=0;
  bool us=false,ue=false,ts=false,te=false;
  for (const auto& a:times[g&1]) {
    end=std::max(end,a.lastEnd);
    us|=a.stateStart<lastEnd; ue|=a.stateEnd<lastEnd;
    ts|=a.roots && a.firstStart<lastEnd; te|=a.roots && a.firstEnd<lastEnd;
    roots+=a.roots;
  }
  if(lastEnd) {++frames; uStart+=us; uEnd+=ue; tStart+=ts; tEnd+=te;}
  lastEnd=end;
}
void reportWave() {
  std::fprintf(stderr,"CROSS frames=%lu update_start=%lu update_end=%lu task_start=%lu task_end=%lu early_roots=%lu\n",
    frames,uStart,uEnd,tStart,tEnd,roots);
}
#endif

void state(Model* m,unsigned w,Word g) {
#ifdef CROSS_AUDIT
  auto& a=times[g&1][w]; a.roots=0; a.stateStart=now();
#endif
  (m->*update[w])();
#ifdef CROSS_AUDIT
  a.stateEnd=now();
#endif
  tickets[w].tag[g&1].store(g,std::memory_order_release);
}

// Every word is a generation and a bitmap of *actual* retired operations in
// the last 16. No early word is visible before the entire prefix has retired.
// Ignoring only certified-disjoint bits also handles lookahead holes.
void advance(Model* m,unsigned w,Word g) {
  const Word required=complete(g-1);
  const auto* d=reinterpret_cast<const Byte*>(m)+dstOffset[w];
  unsigned offset=0;
  for (unsigned k=0;k<workers;++k) {
    const auto& credit=progress[k].stamp;
    const Word skip=ignore[w][k];
    while ((credit.load(std::memory_order_acquire)|skip)<required) {
      if (offset<dstBytes[w]) {
        __builtin_prefetch(d+offset,0,3);
        offset+=64;
      }
      _mm_pause();
    }
  }
  state(m,w,g);
}

// Until the host admits g, issue only certified side-effect-free roots. No
// callbacks, no port access, no events and no input speculation. The local
// mask is consumed exactly once by the ordinary lookahead executor below.
Word ahead(Model* m,unsigned w,Word g) {
  const auto* data=reinterpret_cast<const Byte*>(m);
  Word issued=0, acquired=0;
  const unsigned first=rootBegin[w],end=rootBegin[w+1];
  unsigned left=end-first;
  while (left && m->mtGeneration.load(std::memory_order_acquire)<g) {
    bool wait=true;
    for (unsigned i=first;i<end;++i) {
      const auto& r=rootOps[i];
      const Word bit=Word{1}<<r.delta;
      if (issued&bit) continue;
      Word missing=r.banks&~acquired;
      for (;missing;missing&=missing-1) {
        if (tickets[__builtin_ctzll(missing)].tag[g&1].load(std::memory_order_acquire)!=g) break;
        acquired|=missing&-missing;
      }
      if (missing) continue;
      // A wire-only tail can have no update successor. Acquire that exact
      // previous-generation bit directly instead of inventing a bank edge.
      unsigned j=r.first;
      for (;j<r.end;++j) {
        const auto& c=tailCredits[j];
        if ((progress[c.lane].stamp.load(std::memory_order_acquire)|c.skip)<complete(g-1)) break;
      }
      if (j!=r.end) continue;
#ifdef CROSS_AUDIT
      auto& a=times[g&1][w];
      if (!issued) a.firstStart=now();
#endif
      dispatch(m,data,r.task,g);
#ifdef CROSS_AUDIT
      if (!issued) a.firstEnd=now();
      ++a.roots;
#endif
      const auto& op=certified::laneOps[certified::laneStarts[w]+r.delta];
      if (op.signal) tickets[op.signal].tag[g&1].store(g,std::memory_order_release);
      issued|=bit;
      --left;
      wait=false;
      break;
    }
    if (wait) _mm_pause();
  }
  return issued;
}

void finish(Model* m,unsigned w,Word gen,bool cert,Word issued) {
  const auto* starts=cert ? certified::laneStarts : laneStarts;
  const auto* ops=cert ? certified::laneOps : laneOps;
  const auto* joins=cert ? certified::laneJoins : laneJoins;
  const auto* data=reinterpret_cast<const Byte*>(m);
  DeferredOrder<MtDeferredEvent> log(mtDeferredEvents);
  Word acquired=Word{1}<<w;
  auto missing=[&](const LaneOp& op)->const std::atomic<Word>* {
    for (unsigned j=op.first;j<op.first+op.count;++j) {
      const auto& e=tickets[joins[j]].tag[gen&1];
      if (e.load(std::memory_order_acquire)!=gen) return &e;
    }
    for (Word bits=op.states&~acquired;bits;bits&=bits-1) {
      const auto& e=tickets[__builtin_ctzll(bits)].tag[gen&1];
      if (e.load(std::memory_order_acquire)!=gen) return &e;
      acquired|=bits&-bits;
    }
    return nullptr;
  };
  auto issue=[&](unsigned index) {
    const auto& op=ops[index];
    dispatch(m,data,op.task,gen);
    log.capture(index);
    if (op.signal) tickets[op.signal].tag[gen&1].store(gen,std::memory_order_release);
  };
  constexpr Word window=(Word{1}<<laneWindow)-1;
  const unsigned prefix=__builtin_ctzll(~issued);
  Word done=issued>>(prefix+1);
  unsigned mark=cert ? 16 : 0;
  for (unsigned head=starts[w]+prefix,end=starts[w+1];head<end;) {
    if (const auto* blocked=missing(ops[head])) {
      for (Word candidates=window&~done;candidates;candidates&=candidates-1) {
        unsigned delta=1+__builtin_ctzll(candidates);
        if (head+delta>=end) break;
        const auto& op=ops[head+delta];
        if (op.local & (~(done<<1)<<(64-delta))) continue;
        if (missing(op)) continue;
        issue(head+delta);
        done|=candidates&-candidates;
        blocked=nullptr;
        break;
      }
      if (blocked) {
        for (unsigned retry=0;retry<8;++retry) {
          _mm_pause();
          if (blocked->load(std::memory_order_relaxed)==gen) break;
        }
        continue;
      }
    } else {
      issue(head);
      const unsigned retired=1+__builtin_ctzll(~done);
      head+=retired;
      done>>=retired;
    }
    const unsigned left=end-head;
    if (left && left<=16 && mark) {
      const unsigned count=left-__builtin_popcountll(done);
      if (count<=mark) {
        const Word pending=(((Word{1}<<left)-1)&~(done<<1))<<(16-left);
        progress[w].stamp.store(complete(gen)^pending,std::memory_order_release);
        mark=count/2;
      }
    }
  }
#ifdef CROSS_AUDIT
  times[gen&1][w].lastEnd=now();
#endif
  log.finish();
  m->mtDeferredEventsByWorker[w]=mtTakeDeferredEvents();
  progress[w].stamp.store(complete(gen),std::memory_order_release);
}

void worker(Model* m,unsigned w) {
  m->mtPinWorker(w);
  m->mtReadyWorkers.fetch_add(1,std::memory_order_release);
  bool prepared=false;
  for (Word gen=1;;++gen) {
    Word issued=0;
    if (prepared) {
      advance(m,w,gen);
      issued=ahead(m,w,gen);
    }
    while (m->mtGeneration.load(std::memory_order_acquire)<gen) _mm_pause();
    if (m->mtStop.load(std::memory_order_acquire)) return;
    const bool cert=useCertified;
    if (!prepared) state(m,w,gen);
    finish(m,w,gen,cert,issued);
    prepared=cert;
  }
}

void step(Model* m) {
  if (!m->cycles) m->mtSettleInitialResets();
  const Word gen=m->mtGeneration.load(std::memory_order_relaxed)+1;
  // In this emulator all reset calls precede receiver construction. Do not
  // accept a receiver transition or a reset into an already advanced frame.
  const bool prepared=useCertified;
  const bool cert=receiverLive.load(std::memory_order_acquire) && !m->reset;
  if ((prepared && !cert) || gen>=(Word{1}<<48)) std::abort();
  useCertified=cert;
  m->mtGeneration.store(gen,std::memory_order_release);
  if (!prepared) state(m,0,gen);
  finish(m,0,gen,cert,0);
  if (cert) advance(m,0,gen+1);
  for (unsigned w=1;w<workers;++w)
    while (progress[w].stamp.load(std::memory_order_acquire)!=complete(gen)) _mm_pause();
#ifdef CROSS_AUDIT
  if (cert) collect(gen);
#endif
  // Only generation gen can have executed DiffExt, RAM, UART or assertions.
  // The original one-slot DPICBuffer is frozen until the next host release.
  bool failed=false;
  for (auto& queue:m->mtDeferredEventsByWorker) failed|=mtFlushDeferredEvents(queue);
  if (failed) { assert(!"deferred RTL assertion failure"); std::abort(); }
  ++m->cycles;
}
