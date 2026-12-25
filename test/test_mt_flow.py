"""Verify flow.py rescheduled ready models against strict and local oracles.

Run after `make build-gsim`: python3 test/test_mt_flow.py
Set GSIM_BIN=/path/to/gsim to override build/gsim/gsim.

Every case generates a normal 4-worker ready model with lookahead 12, runs the
standard `flow.py MODEL OUTPUT --cluster 2` CLI, compiles the transformed
output and compares runtime traces/signatures. Correctness is checked by
differential execution and a Python cycle oracle, never by source text checks.
"""
import os
from pathlib import Path
import re
import sys
import tempfile
from unittest import mock
import unittest

ROOT = Path(__file__).resolve().parents[1]
FLOW = ROOT / 'scripts' / 'flow' / 'flow.py'
GSIM = Path(os.environ.get('GSIM_BIN') or ROOT / 'build/gsim/gsim').resolve()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_mt_state_tasks as mt  # noqa: E402

mt.GSIM = GSIM

FLOW_CHAIN_TOP = 'FlowRenamedChains'
FLOW_CHAIN_DEPTH = 17
MASK64 = (1 << 64) - 1

# Renamed chains plus extra host writes between steps: only the last input
# values written before step() may be observed by the model.
FLOW_CHAIN_HARNESS = r'''
#include "FlowRenamedChains.h"
#include <cstdint>
#include <cstdio>

int main() {
  SFlowRenamedChains dut;
  uint64_t data = 0x6a09e667f3bcc909ULL;
  for (unsigned cycle = 0; cycle < 192; ++cycle) {
    data ^= data >> 12;
    data ^= data << 25;
    data ^= data >> 27;
    bool reset = cycle < 5 || cycle == 67 || cycle == 68 || cycle == 131;
    bool enable = cycle % 7 != 0 && cycle % 11 != 3;
    uint64_t input = data ^ (static_cast<uint64_t>(cycle) *
                             0x9e3779b97f4a7c15ULL);
    dut.set_clock(cycle & 1);
    dut.set_reset(reset);
    dut.set_enable(!enable);
    dut.set_data(~input);
    dut.set_data(input);
    dut.set_enable(enable);
    dut.step();
    std::printf("%u %llu %llu %llu %llu %llu %llu\n", cycle,
                static_cast<unsigned long long>(dut.get_value0()),
                static_cast<unsigned long long>(dut.get_value1()),
                static_cast<unsigned long long>(dut.get_value2()),
                static_cast<unsigned long long>(dut.get_value3()),
                static_cast<unsigned long long>(dut.get_value4()),
                static_cast<unsigned long long>(dut.get_value5()));
  }
}
'''


def renamed_chain_design(depth=FLOW_CHAIN_DEPTH):
    text = mt.chain_design(depth).replace(mt.CHAIN_TOP, FLOW_CHAIN_TOP)
    return re.sub(r'\bq(\d+)_(\d+)\b', r'renamed_reg_\1_\2', text)


def chain_oracle_trace(depth=FLOW_CHAIN_DEPTH):
    widths = mt.CHAIN_WIDTHS
    masks = [(1 << w) - 1 for w in widths]
    initial = [[((c + 3) * (s + 5) + 17) & masks[c] for s in range(depth)]
               for c in range(len(widths))]
    pending = initial
    data = 0x6a09e667f3bcc909
    lines = []
    for cycle in range(192):
        data ^= data >> 12
        data ^= (data << 25) & MASK64
        data ^= data >> 27
        data &= MASK64
        reset = cycle < 5 or cycle in (67, 68, 131)
        enable = cycle % 7 != 0 and cycle % 11 != 3
        input_data = data ^ ((cycle * 0x9e3779b97f4a7c15) & MASK64)
        # step() commits last tick's D (or reset values), exposes Q at
        # the pins, and calculates the D that the *next* step will commit.
        state = initial if reset else pending
        pending = state
        if enable:
            updated = [row[:] for row in state]
            for c in range(len(widths)):
                mask = masks[c]
                prev = input_data & mask
                for s in range(depth):
                    reg = state[c][depth - 1] if s == 0 else state[c][s - 1]
                    inc = (s * 3 + c + 1) & mask
                    value = ((prev ^ reg) + inc) & mask
                    updated[c][s] = value
                    prev = value
            pending = updated
        outputs = [str(state[c][depth - 1]) for c in range(len(widths))]
        lines.append(' '.join([str(cycle), *outputs]))
    return '\n'.join(lines) + '\n'


class MtFlowTest(unittest.TestCase):
    def setUp(self):
        self.helper = mt.StateTasksTest('test_lookahead_trace_equivalence')

    def clean_env(self, root):
        home = root / 'home'
        tmp = root / 'tmp'
        home.mkdir(exist_ok=True)
        tmp.mkdir(exist_ok=True)
        return {
            'PATH': os.environ.get('PATH', os.defpath),
            'HOME': str(home),
            'TMPDIR': str(tmp),
            'LANG': 'C',
            'LC_ALL': 'C',
        }

    def generate(self, out, design, root, scheduler='ready', lookahead=12,
                 extra=(), source=None):
        out.mkdir(parents=True, exist_ok=True)
        with mock.patch.dict(os.environ, self.clean_env(root), clear=True):
            return self.helper.generate(
                out, design, 4, scheduler=scheduler, lookahead=lookahead,
                extra=extra, source=source)

    def flow(self, model, out, root, *options):
        self.assertFalse(out.exists())
        mt.run([sys.executable, '-B', FLOW, model, out, '--cluster', '2', *options],
               self.clean_env(root))
        return out

    def test_clear_priority_preserves_wide_fallback_and_aliases(self):
        # The third arm is not a Boolean: `!clear & value` would lose bits.
        header = b'''struct Example {
struct Bank { uint8_t flag; } mtWorkerStateW0{};
uint32_t _var_start;
uint32_t data; // width = 32
uint32_t out[1];
uint32_t _var_end;
'''
        method = b'''void step(uint8_t x, uint8_t y, uint32_t z) {
  uint8_t clear{};
  uint8_t& flag = mtWorkerStateW0.flag;
  clear = x;
  flag = y;
  data = z;
  if (clear) {
    out[0] = 0x0;
  } else {
    if (flag) {
      out[0] = 0x80000005;
    } else {
      out[0] = data;
    }
  }
}
'''
        driver = b'''};
int main() {
  Example dut{};
  for (unsigned i = 0; i < 512; ++i) {
    unsigned x = (i & 1) * 128, y = (i & 2) * 67, z = i * 0xd1f3469u;
    dut.step(x, y, z);
    if (dut.out[0] != (x ? 0 : y ? 0x80000005u : z)) return 1;
  }
}
'''
        with mock.patch.object(sys, 'path', [str(FLOW.parent), *sys.path]):
            from selects import Selects
        with tempfile.TemporaryDirectory(prefix='mt-flow-select-') as directory:
            root = Path(directory)
            env = self.clean_env(root)
            folder = Selects(header)
            source = root / 'select.cpp'
            source.write_bytes(b'#include <cstdint>\n' + header + folder.lower(method) + driver)
            self.assertEqual(folder.count, 1)
            mt.run(['clang++', '-std=c++17', '-O2', source, '-o', root / 'select'], env)
            mt.run([root / 'select'], env)

    def test_forwarding_with_resets_and_reinitialization(self):
        # One D fanout feeds several lanes. A reset at the next step changes
        # Q after prediction, so failing to revalidate even one operand is
        # observable after the reset is released.
        circuit = '''FIRRTL version 3.3.0
circuit QueueMix :
  module QueueMix :
    input clock : Clock
    input reset : UInt<1>
    input data : UInt<32>
    output value : UInt<32>
'''
        for i in range(16):
            circuit += f'    regreset r{i} : UInt<32>, clock, reset, UInt<32>({i+1})\n'
        for i in range(16):
            circuit += f'    node f{i} = bits(mul(r{i}, UInt<32>({2*i+3})), 31, 0)\n'
        for i in range(16):
            circuit += f'    node m{i} = xor(f{i}, f{(i+1)%16})\n'
        for i in range(16):
            circuit += f'    connect r{i}, xor(bits(add(m{i}, m{(i+3)%16}), 31, 0), data)\n'
        circuit += '    connect value, r0\n'
        harness = r'''
#include "QueueMix.h"
#include <cstdio>
int main() {
  SQueueMix dut;
  for (unsigned i = 0; i < 180; ++i) {
    if (i == 64) dut.init();
    dut.set_reset(i % 31 == 0);
    dut.set_data((i % 11) * 0xabcdbu);
    dut.step();
    std::printf("%u\n", dut.get_value());
  }
}
'''
        expected = []
        state = [0] * 16
        for i in range(180):
            if i == 64:
                state = [0] * 16
            if i % 31 == 0:
                state = list(range(1, 17))
            expected.append(str(state[0]))
            f = [(v * (2*j+3)) & 0xffffffff for j, v in enumerate(state)]
            m = [v ^ f[(j+1) % 16] for j, v in enumerate(f)]
            state = [((v + m[(j+3) % 16]) & 0xffffffff) ^ (i % 11 * 0xabcdb)
                     for j, v in enumerate(m)]
        with tempfile.TemporaryDirectory(prefix='mt-flow-forward-') as directory:
            root = Path(directory)
            source = root / 'queue.fir'
            source.write_text(circuit)
            env, _ = self.generate(root / 'native', 'queue', root, source=source,
                                   extra=('--mt-target-tasks=256',))
            out = self.flow(root / 'native', root / 'flow', root, '--carry', '1',
                            '--stream', '--prefetch', '1')
            (out / 'driver.cpp').write_text(harness)
            exe = out / 'driver'
            mt.run(['clang++', '-std=c++17', '-O1', '-DGSIM_MT_CARRY_DIAG',
                    '-I' + str(out), *sorted(out.glob('*.cpp')), '-pthread', '-o', exe], env)
            result = mt.run([exe], env)
            self.assertEqual(result.stdout.splitlines(), expected)
            counts = dict(re.findall(r'(\w+)=(\d+)', result.stderr))
            self.assertGreater(int(counts['hits']), 0)
            self.assertGreater(int(counts['misses']), 0)

    def test_ordered_host_calls_across_translation_units(self):
        # Independent wires, one shared host state. Any permutation, duplicate
        # or missing call changes the values that attach to the output pins.
        with tempfile.TemporaryDirectory(prefix='mt-flow-calls-') as directory:
            root = Path(directory)
            source = root / 'taps.fir'
            source.write_text('''FIRRTL version 3.3.0
circuit Taps :
  extmodule Observe :
    input x : UInt<8>
    output y : UInt<8>
    defname = Observe
  module Taps :
    input clock : Clock
    input data : UInt<8>
    output value : UInt<64>
''' + ''.join(f'''    inst ob{i} of Observe
    connect ob{i}.x, xor(data, UInt<8>({i}))
''' for i in range(8)) + '''    node a = cat(cat(ob0.y, ob1.y), cat(ob2.y, ob3.y))
    node b = cat(cat(ob4.y, ob5.y), cat(ob6.y, ob7.y))
    connect value, cat(a, b)
''')
            harness = r'''
#include "Taps.h"
#include <cstdio>
static unsigned calls;
void Observe(uint8_t x, uint8_t& y) { y = (x * 17) ^ (++calls); }
int main() {
  STaps dut;
  for (unsigned i = 0; i < 160; ++i) {
    dut.set_data((i * 97) & 255);
    dut.step();
    std::printf("%u %llu\n", calls, (unsigned long long)dut.get_value());
  }
}
'''
            native = root / 'native'
            env, _ = self.generate(native, 'taps', root, source=source,
                                   extra=('--cpp-max-size-KB=4',))
            other = self.flow(native, root / 'flow', root, '--window', '1', '--no-pack',
                              '--calls', 'runs', '--stream', '--prefetch', '63')
            expected = self.helper.trace(native, 'taps', env, harness=harness)
            self.assertEqual(int(expected.splitlines()[-1].split()[0]), 160 * 8)
            self.assertEqual(self.helper.trace(other, 'taps', env, harness=harness), expected)

    def test_memory_commit_flow_matches_strict(self):
        with tempfile.TemporaryDirectory(prefix='mt-flow-memory-') as directory:
            root = Path(directory)
            env, _ = self.generate(root / 'strict', 'mt-memory-commit', root,
                                   scheduler='heft', lookahead=0)
            expected = self.helper.simulate(root / 'strict',
                                            'mt-memory-commit', env)
            _, members = self.generate(root / 'ready', 'mt-memory-commit', root)
            self.assertTrue(any(r['node_type'] == 'memory' and
                                r['role'] == 'member' for r in members))
            flow_dir = self.flow(root / 'ready', root / 'flow', root)
            actual = self.helper.simulate(flow_dir, 'mt-memory-commit', env)
            self.assertTrue(expected)
            self.assertEqual(actual, expected)

    def test_sparse_register_reset_flow_matches_strict(self):
        with tempfile.TemporaryDirectory(prefix='mt-flow-sparse-') as directory:
            root = Path(directory)
            extra = ('--mt-sparse-register-min-bytes=1',
                     '--mt-sparse-register-max-writes=8')
            env, _ = self.generate(root / 'strict', 'mt-sparse-register-reset',
                                   root, scheduler='heft', lookahead=0,
                                   extra=extra)
            expected = self.helper.simulate(root / 'strict',
                                            'mt-sparse-register-reset', env)
            self.generate(root / 'ready', 'mt-sparse-register-reset', root,
                          extra=extra)
            flow_dir = self.flow(root / 'ready', root / 'flow', root)
            actual = self.helper.simulate(flow_dir,
                                          'mt-sparse-register-reset', env)
            self.assertTrue(expected)
            self.assertEqual(actual, expected)

    def test_renamed_chains_and_host_input_changes_match_oracle(self):
        with tempfile.TemporaryDirectory(prefix='mt-flow-chains-') as directory:
            root = Path(directory)
            source = root / 'renamed-chains.fir'
            source.write_text(renamed_chain_design())
            env, _ = self.generate(
                root / 'ready', 'renamed-chains', root, source=source,
                extra=('--mt-target-tasks=128', '--cpp-max-size-KB=24'))
            flow_dir = self.flow(root / 'ready', root / 'flow', root,
                                 '--window', '63', '--carry', '1', '--stream', '--prefetch', '5', '--selects')
            trace = self.helper.trace(flow_dir, 'renamed-chains', env,
                                      harness=FLOW_CHAIN_HARNESS)
            expected = chain_oracle_trace()
            self.assertGreater(len(set(trace.splitlines())), 100)
            self.assertEqual(trace, expected)

    def test_async_reset_and_host_input_changes_match_strict(self):
        with tempfile.TemporaryDirectory(prefix='mt-flow-async-') as directory:
            root = Path(directory)
            env, _ = self.generate(root / 'strict', 'mt-state-tasks', root,
                                   scheduler='heft', lookahead=0)
            baseline = self.helper.trace(root / 'strict', 'mt-state-tasks', env)
            self.assertEqual(len(baseline.splitlines()), 256)
            self.generate(root / 'ready', 'mt-state-tasks', root)
            flow_dir = self.flow(root / 'ready', root / 'flow', root, '--carry', '1')
            trace = self.helper.trace(flow_dir, 'mt-state-tasks', env)
            self.assertEqual(trace, baseline)
            for line in trace.splitlines():
                fields = line.split()
                cycle, value_async = int(fields[0]), int(fields[3])
                if mt.async_reset_at(cycle):
                    self.assertEqual(value_async, 0x56,
                                     f'cycle {cycle}: async reset value lost')


if __name__ == '__main__':
    unittest.main()
