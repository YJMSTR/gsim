#include "MtGuardedExec.h"
#include <cstdint>
#include <cstdio>

int main() {
  SMtGuardedExec dut;
  for (unsigned cycle = 0; cycle < 512; ++cycle) {
    dut.set_clock(cycle & 1);
    dut.set_reset(cycle < 4 || cycle % 67 == 0);
    dut.set_async_reset(cycle < 2 || cycle % 47 == 0);
    dut.set_enable(cycle % 5 != 0);
    dut.set_select(cycle % 7 < 3);
    dut.set_index((cycle * 3 + 1) & 3);
    dut.set_a(cycle * 17 + 3);
    dut.set_b(cycle * 29 + 5);
    dut.step();
    std::printf("C %u %u %u %u %u %u %u %u %u %u %u %u %u\n", cycle,
                dut.get_guarded(), dut.get_opposite(), dut.get_shared(),
                dut.get_guarded_shared(), dut.get_nested(), dut.get_fanout0(),
                dut.get_fanout1(), dut.get_array_value(), dut.get_state_value(),
                dut.get_reset_state_value(), dut.get_async_state_value(),
                dut.get_memory_value());
  }
  return 0;
}
