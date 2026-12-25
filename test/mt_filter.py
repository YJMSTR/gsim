"""Generate a time-division multiplexed FIR bank and its deterministic driver."""
from pathlib import Path


def generate(directory: Path, channels=16, taps=96):
    """Accept one sample per step. All channel outputs are continuously visible."""
    if channels < 2 or taps < 2 or taps > 256:
        raise ValueError('expected at least two channels and 2..256 taps')
    bits = (channels - 1).bit_length()
    lines = ['FIRRTL version 3.3.0', 'circuit FilterBank :', '  module FilterBank :',
             '    input clock : Clock', '    input reset : UInt<1>',
             f'    input channel : UInt<{bits}>', '    input sample : UInt<16>']
    for i in range(taps):
        lines.append(f'    input coeff{i} : UInt<16>')
    for c in range(channels):
        lines.append(f'    output result{c} : UInt<40>')
    for c in range(channels):
        for i in range(taps):
            lines.append(f'    regreset q{c}_{i} : UInt<16>, clock, reset, UInt<16>(0)')
        lines.append(f'    when eq(channel, UInt<{bits}>({c})) :')
        for i in range(taps):
            source = f'q{c}_{i-1}' if i else 'sample'
            lines.append(f'      connect q{c}_{i}, {source}')
        level = [f'mul(q{c}_{i}, coeff{i})' for i in range(taps)]
        while len(level) > 1:
            pairs = []
            for i in range(0, len(level) - 1, 2):
                name = f'sum{c}_{len(level)}_{i}'
                lines.append(f'    node {name} = add({level[i]}, {level[i+1]})')
                pairs.append(name)
            level = pairs + ([level[-1]] if len(level) % 2 else [])
        lines.append(f'    connect result{c}, pad({level[0]}, 40)')
    fir = directory / 'filter.fir'
    fir.write_text('\n'.join(lines) + '\n')
    host = directory / 'filter.cpp'
    with host.open('w') as out:
        print('''#include "FilterBank.h"
#include <cstdint>
#include <cstdio>

int main(int argc, char**) {
  SFilterBank dut;
  uint64_t hash = 1469598103934665603ULL;
  uint32_t random = 17;
  for (unsigned step = 0; step < 100000; ++step) {
    random = random * 1664525u + 1013904223u;
    dut.set_clock(step & 1);
    dut.set_reset(step < 3 || step == 75000);
    dut.set_sample(random >> 16);
    if (step == 0 || step == 50000) {
      unsigned scale = step ? 17 : 1;''', file=out)
        for i in range(taps):
            print(f'      dut.set_coeff{i}((scale * {(i + 7) * (taps - i)}) & 65535);', file=out)
        print('    }', file=out)
        print(f'    dut.set_channel(step % {channels});\n    dut.step();', file=out)
        for c in range(channels):
            print(f'    hash = (hash ^ dut.get_result{c}()) * 1099511628211ULL;', file=out)
        print('''    if (argc > 1) std::printf("%u %016llx\\n", step, (unsigned long long)hash);
  }
  std::printf("%016llx\\n", (unsigned long long)hash);
}''', file=out)
    return fir, host
