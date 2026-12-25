  const auto *ops = ::flowOps + ::flowBegin[worker];
  const unsigned count = ::flowBegin[worker + 1] - ::flowBegin[worker];
  uint64_t complete = 0;
  uint64_t acquired = uint64_t{1} << worker;
  auto ready = [&](const ::FlowOp& op) {
    for (unsigned i = op.start; i != op.stop; ++i)
      if (mtReadyTokens[::flowDeps[i]].value.load(std::memory_order_acquire) != parity) return false;
    for (uint64_t missing = op.state & ~acquired; missing; missing &= missing - 1) {
      if (mtReadyTokens[__builtin_ctzll(missing)].value.load(std::memory_order_acquire) != parity) return false;
      acquired |= missing & -missing;
    }
    return true;
  };
  auto run = [&](const ::FlowOp& op) {
    MTBP_TICK(worker, mtBpLookahead);
    op.fn(this);
    if (op.id < kMtBubbleTaskCount) MTBP_TASK_ID(worker, op.id);
    if (op.slot) mtReadyTokens[op.slot].value.store(parity, std::memory_order_release);
  };
  for (unsigned head = 0; head < count;) {
    const ::FlowOp& op = ops[head];
    if (!ready(op)) {
      // Bit d-1 means position head+d retired. The prefix before head is
      // complete by construction, so distant local deps need no mask bits.
      uint64_t pending = ~complete & ::flowWindow;
      bool found = false;
      while (pending) {
        unsigned delta = __builtin_ctzll(pending) + 1;
        if (head + delta >= count) break;
        const ::FlowOp& next = ops[head + delta];
        uint64_t missing = ~(complete << 1) << (64 - delta);
        if (!(next.local & missing) && ready(next)) {
          run(next);
          complete |= pending & -pending;
          found = true;
          break;
        }
        pending &= pending - 1;
      }
      if (found) continue;
      MTBP_TICK(worker, mtBpLookahead);
      for (unsigned i = op.start; i != op.stop; ++i)
        while (mtReadyTokens[::flowDeps[i]].value.load(std::memory_order_acquire) != parity)
          __builtin_ia32_pause();
      for (uint64_t bits = op.state & ~acquired; bits; bits &= bits - 1)
        while (mtReadyTokens[__builtin_ctzll(bits)].value.load(std::memory_order_acquire) != parity)
          __builtin_ia32_pause();
      acquired |= op.state;
      MTBP_TICK(worker, mtBpSpinReady);
    }
    run(op);
    // At bit 63 there is always a zero (the scan distance is at most 63).
    unsigned step = 1 + __builtin_ctzll(~complete);
    complete = step == 64 ? 0 : complete >> step;
    head += step;
  }
