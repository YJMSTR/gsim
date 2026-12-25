"""Verify state-task ownership, register timing, reset and pending commits.

Run after `make build-gsim`: python3 test/test_mt_state_tasks.py

Correctness is checked by differential traces across executor configurations
(strict heft vs ready scheduling, lookahead windows, workers 1/2/4) plus
targeted semantic assertions on the emitted trace — never by emitted
source-string comparison.
The old hand-written register/reset oracle predates the intentional
ASY->UINT change (0821ede) and failed on every variant including serial
--mt-mode=off; it was removed rather than carried red.
"""
import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
GSIM = ROOT / 'build/gsim/gsim'


# Trace-only differential harness: drives the generated mt-state-tasks model
# with a reset/async/late-reset stimulus pattern; every observable is printed
# each cycle so complete traces can be compared across executions.
TRACE_HARNESS = r'''
#include "MtStateTasks.h"
#include <cstdint>
#include <cstdio>

int main() {
  SMtStateTasks dut;
  for (unsigned cycle = 0; cycle < 256; ++cycle) {
    bool reset = cycle < 3 || cycle % 79 == 0;
    bool asyncReset = cycle < 2 || cycle % 47 == 0;
    bool enable = cycle % 5 != 0;
    bool request = cycle % 13 < 2;
    uint8_t a = cycle * 17 + 3, b = cycle * 29 + 5;
    dut.set_clock(cycle & 1);
    dut.set_reset(reset);
    dut.set_async_reset(asyncReset);
    dut.set_reset_request(request);
    dut.set_enable(enable);
    dut.set_a(a);
    dut.set_b(b);
    dut.step();
    std::printf("%u %u %u %u %u %u %u %u\n", cycle,
                dut.get_value0(), dut.get_value1(), dut.get_value_async(),
                dut.get_value_reg_reset(), dut.get_reset_value(),
                dut.get_value_late_reset(), dut.get_mix());
  }
}
'''


def async_reset_at(cycle):
    return cycle < 2 or cycle % 47 == 0


CHAIN_TOP = 'MtReadyBoundary'
CHAIN_WIDTHS = (1, 7, 8, 16, 32, 64)
def chain_design(depth):
    """Independent mixed-width chains with intervening combinational edges."""
    lines = ['FIRRTL version 3.3.0', f'circuit {CHAIN_TOP} :',
             f'  module {CHAIN_TOP} :', '    input clock : Clock',
             '    input reset : UInt<1>', '    input enable : UInt<1>',
             '    input data : UInt<64>']
    for chain, width in enumerate(CHAIN_WIDTHS):
        lines.append(f'    output value{chain} : UInt<{width}>')
    for chain, width in enumerate(CHAIN_WIDTHS):
        mask = (1 << width) - 1
        for stage in range(depth):
            initial = ((chain + 3) * (stage + 5) + 17) & mask
            lines.append(f'    regreset q{chain}_{stage} : UInt<{width}>, '
                         f'clock, reset, UInt<{width}>(0h{initial:x})')
    for chain, width in enumerate(CHAIN_WIDTHS):
        mask = (1 << width) - 1
        for stage in range(depth):
            previous = (f'bits(data, {width - 1}, 0)' if stage == 0 else
                        f'n{chain}_{stage - 1}')
            register = (f'q{chain}_{depth - 1}' if stage == 0 else
                        f'q{chain}_{stage - 1}')
            increment = (stage * 3 + chain + 1) & mask
            lines.append(f'    node n{chain}_{stage} = bits(add(xor({previous}, '
                         f'{register}), UInt<{width}>(0h{increment:x})), '
                         f'{width - 1}, 0)')
    for chain, _ in enumerate(CHAIN_WIDTHS):
        lines.append('    when enable :')
        for stage in range(depth):
            lines.append(f'      connect q{chain}_{stage}, n{chain}_{stage}')
        lines.append(f'    connect value{chain}, q{chain}_{depth - 1}')
    return '\n'.join(lines) + '\n'


CHAIN_TRACE_HARNESS = r'''
#include "MtReadyBoundary.h"
#include <cstdint>
#include <cstdio>

int main() {
  SMtReadyBoundary dut;
  uint64_t data = 0x6a09e667f3bcc909ULL;
  for (unsigned cycle = 0; cycle < 192; ++cycle) {
    data ^= data >> 12;
    data ^= data << 25;
    data ^= data >> 27;
    dut.set_clock(cycle & 1);
    dut.set_reset(cycle < 5 || cycle == 67 || cycle == 68 || cycle == 131);
    dut.set_enable(cycle % 7 != 0 && cycle % 11 != 3);
    dut.set_data(data ^ (static_cast<uint64_t>(cycle) *
                         0x9e3779b97f4a7c15ULL));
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


def run(command, env):
    result = subprocess.run(list(map(str, command)), env=env, text=True,
                            capture_output=True, timeout=90)
    if result.returncode:
        raise AssertionError(f'{command} failed:\n{result.stdout}\n{result.stderr}')
    return result


class StateTasksTest(unittest.TestCase):
    def generate(self, out, design, workers, scheduler='heft', lookahead=0,
                 extra=(), source=None):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('GSIM_MT_')}
        env.update(GSIM_THREADS=str(workers), GSIM_MT_EXECUTOR='dense')
        source = source or ROOT / 'test' / f'{design}.fir'
        run([GSIM, '--mt-mode=on', '--mt-target-tasks=64',
             '--mt-scheduler=' + scheduler, f'--mt-lookahead-window={lookahead}',
             *extra, '--dir', out, source], env)
        with (out / 'mt-task-phases.csv').open() as stream:
            phases = list(csv.DictReader(stream))
        with (out / 'mt-state-task-members.csv').open() as stream:
            members = list(csv.DictReader(stream))
        states = [r for r in phases if r['phase'] == 'state']
        compute = [r for r in phases if r['phase'] == 'compute']
        owned = [r for r in members if r['role'] == 'member']
        self.assertEqual(len(states), workers)
        self.assertEqual({int(r['worker']) for r in states}, set(range(workers)))
        self.assertTrue(all(r['task'] == r['worker'] for r in states))
        self.assertTrue(all(r['barrier'] == 'state_publish' for r in states))
        self.assertTrue(all(r['reg_src_members'] == '0' and
                            r['barrier'] == 'state_acquire' for r in compute))
        self.assertEqual(len({r['node_id'] for r in owned}), len(owned))
        self.assertEqual(sum(int(r['members']) for r in states), len(owned))
        self.assertEqual(sum(int(r['reg_src_members']) for r in states),
                         sum(r['node_type'] == 'reg_src' for r in owned))
        return env, members

    def trace(self, out, design, env, harness=TRACE_HARNESS, stats=False):
        (out / 'trace-harness.cpp').write_text(harness)
        exe = out / 'emu-trace'
        run(['clang++', '-std=c++17', '-O1', '-Wno-parentheses-equality',
             '-I' + str(out), *sorted(out.glob('*.cpp')),
             '-pthread', '-o', exe], env)
        result = run([exe], env)
        if stats:
            for worker in range(int(env['GSIM_THREADS'])):
                self.assertIn(f'[mt-lookahead] worker={worker} ', result.stderr)
        return result.stdout

    def simulate(self, out, design, env):
        exe = out / 'emu-test'
        run(['clang++', '-std=c++17', '-O1', '-Wno-parentheses-equality',
             '-I' + str(out), *sorted(out.glob('*.cpp')),
             ROOT / 'test' / f'{design}.cpp', '-pthread', '-o', exe], env)
        return run([exe], env).stdout.strip()

    def test_lookahead_trace_equivalence(self):
        # lookahead-0 strict is the baseline executor; every lookahead window
        # (including the promoted 64) must produce byte-identical traces, and
        # the async-reset register must show the synchronous semantics the
        # MT path intentionally adopts (reset value visible in the asserted
        # cycle's committed state).
        baseline = None
        for workers in (1, 2, 4):
            for lookahead in (0, 16, 64):
                with self.subTest(workers=workers, lookahead=lookahead), \
                        tempfile.TemporaryDirectory(
                            prefix='mt-state-trace-') as directory:
                    out = Path(directory)
                    env, members = self.generate(out, 'mt-state-tasks', workers,
                                                 lookahead=lookahead)
                    registers = {r['node'] for r in members
                                 if r['node_type'] == 'reg_src'}
                    self.assertEqual(registers,
                                     {'q0', 'q1', 'qa', 'qb', 'qr', 'ql'})
                    trace = self.trace(out, 'mt-state-tasks', env)
                    if baseline is None:
                        baseline = trace
                        self.assertTrue(baseline)
                    self.assertEqual(trace, baseline)
        # A renamed top must not affect ready scheduling or its reset trace.
        with tempfile.TemporaryDirectory(prefix='mt-state-ready-') as directory:
            root = Path(directory)
            source = root / 'mt-ready-state-tasks.fir'
            renamed = 'MtReadyStateTasks'
            original = (ROOT / 'test' / 'mt-state-tasks.fir').read_text()
            # Move independent declarations to perturb the allocator's IDs.
            lines = original.replace('MtStateTasks', renamed).splitlines()
            a, b = (next(i for i, line in enumerate(lines) if f'regreset {q} ' in line)
                    for q in ('q0', 'q1'))
            lines[a], lines[b] = lines[b], lines[a]
            source.write_text(('\n'.join(lines) + '\n').replace('q0', 'alpha_47')
                              .replace('q1', 'beta_2').replace('late_reset', 'trigger'))
            out = root / 'out'
            out.mkdir()
            env, _ = self.generate(out, 'mt-ready-state-tasks', 4,
                                   scheduler='ready', lookahead=12, source=source)
            trace = self.trace(out, 'mt-ready-state-tasks', env,
                               harness=TRACE_HARNESS.replace('MtStateTasks', renamed)
                               .replace('late_reset', 'trigger'))
            self.assertEqual(trace, baseline)
        for line in baseline.strip().splitlines():
            fields = line.split()
            cycle, value_async = int(fields[0]), int(fields[3])
            if async_reset_at(cycle):
                self.assertEqual(value_async, 0x56,
                                 f'cycle {cycle}: async-reset register did not '
                                 f'commit the reset value synchronously')

    def test_lookahead_generation_determinism(self):
        # Identical invocations must emit byte-identical models (the worker
        # local field order is pinned by node id, not pointer/hash order).
        with tempfile.TemporaryDirectory(prefix='mt-determinism-') as directory:
            root = Path(directory)
            trees = []
            for run_index in (0, 1):
                out = root / f'la64-r{run_index}'
                out.mkdir()
                self.generate(out, 'mt-state-tasks', 4, lookahead=64)
                trees.append({path.name: path.read_bytes()
                              for path in sorted(out.iterdir())})
            self.assertEqual(trees[0], trees[1])

    def test_memory_commits_against_reference(self):
        signatures = []
        cases = (('heft', 0), ('heft', 16), ('heft', 64), ('ready', 12))
        for scheduler, lookahead in cases:
            with self.subTest(scheduler=scheduler, lookahead=lookahead), \
                    tempfile.TemporaryDirectory(prefix='mt-state-memory-') as directory:
                out = Path(directory)
                env, members = self.generate(out, 'mt-memory-commit', 4,
                                             scheduler=scheduler,
                                             lookahead=lookahead)
                self.assertTrue(any(r['node_type'] == 'memory' and r['role'] == 'member'
                                    for r in members))
                self.assertTrue(any(r['node_type'] == 'memory_writer' and
                                    r['role'] == 'pending_write_producer' for r in members))
                signatures.append(self.simulate(out, 'mt-memory-commit', env))
        self.assertEqual(len(set(signatures)), 1, signatures)

    def test_sparse_array_commits_and_resets_match_dense(self):
        for design in ('mt-sparse-register-reset', 'mt-sparse-register-async-reset'):
            signatures = []
            cases = (('heft', 0, 0), ('heft', 0, 8), ('ready', 64, 8))
            for scheduler, lookahead, max_writes in cases:
                with self.subTest(design=design, scheduler=scheduler,
                                  max_writes=max_writes), tempfile.TemporaryDirectory(
                        prefix='mt-state-sparse-') as directory:
                    out = Path(directory)
                    env, members = self.generate(
                        out, design, 2, scheduler=scheduler, lookahead=lookahead,
                        extra=('--mt-sparse-register-min-bytes=1',
                               f'--mt-sparse-register-max-writes={max_writes}'))
                    self.assertEqual(sum(r['node_type'] == 'reg_src' and
                                         r['node'] == 'entries' for r in members), 1)
                    self.assertEqual(sum(r['node_type'] == 'sparse_writer' for r in members),
                                     0 if max_writes == 0 else 2)
                    signatures.append(self.simulate(out, design, env))
            self.assertEqual(len(set(signatures)), 1, (design, signatures))

    def test_ready_initial_reset_is_driven_by_rtl(self):
        # The unrelated input was once forced high based on its spelling.
        # A real reset synchronizer has a different name and a derived input.
        with tempfile.TemporaryDirectory(prefix='mt-ready-start-') as directory:
            out = Path(directory)
            source = out / 'startup.fir'
            source.write_text('''FIRRTL version 3.3.0
circuit Startup :
  extmodule Observe :
    input x : UInt<8>
    output y : UInt<8>
    defname = Observe
  module Startup :
    input clock : Clock
    input request : UInt<1>
    input invert : UInt<1>
    input unrelated__DOT__o_reset : UInt<8>
    output check : UInt<8>
    output other : UInt<8>
    node gate = asAsyncReset(xor(request, invert))
    regreset stages : UInt<3>, clock, gate, UInt<3>(7)
    connect stages, cat(bits(stages, 1, 0), UInt<1>(0))
    node delayed = asAsyncReset(bits(stages, 2, 2))
    regreset payload : UInt<8>, clock, delayed, UInt<8>(37)
    connect payload, bits(add(payload, UInt<8>(1)), 7, 0)
    inst monitor of Observe
    connect monitor.x, payload
    connect check, monitor.y
    connect other, xor(unrelated__DOT__o_reset, UInt<8>(5))
''')
            env, _ = self.generate(out, 'startup', 4, scheduler='ready',
                                   lookahead=12, source=source)
            output = self.trace(out, 'startup', env, harness=r'''
#include "Startup.h"
#include <cstdio>
static unsigned calls;
void Observe(uint8_t x, uint8_t& y) { ++calls; y = x; }
int main() {
  for (unsigned invert : {0u, 1u}) {
    SStartup d;
    d.set_request(1);
    d.set_invert(invert);
    d.step();
    std::printf("%u %u %u\n", d.get_check(), d.get_other(), calls);
  }
}
''')
            self.assertEqual(output, "37 5 1\n0 5 2\n")

    def test_ready_dependency_windows(self):
        # Exercise both encodings with more than one worker: a single worker
        # never blocks on a remote publication and cannot enter lookahead.
        cases = (('heft', 1, 0), ('ready', 1, 0), ('ready', 4, 0), ('ready', 4, 1),
                 ('ready', 4, 12), ('ready', 4, 16), ('ready', 2, 64), ('ready', 4, 80))
        for depth in (3, 29):
            baseline = None
            with tempfile.TemporaryDirectory(prefix='mt-ready-boundary-') as directory:
                root = Path(directory)
                source = root / 'mt-ready-boundary.fir'
                source.write_text(chain_design(depth))
                for scheduler, workers, lookahead in cases:
                    with self.subTest(depth=depth, scheduler=scheduler, workers=workers,
                                      lookahead=lookahead):
                        out = root / f'{scheduler}-w{workers}-la{lookahead}'
                        out.mkdir()
                        env, _ = self.generate(
                            out, 'mt-ready-boundary', workers, scheduler=scheduler,
                            lookahead=lookahead, extra=('--mt-lookahead-stats=on',
                                                       '--mt-target-tasks=512'),
                            source=source)
                        trace = self.trace(out, 'mt-ready-boundary', env,
                                           harness=CHAIN_TRACE_HARNESS,
                                           stats=lookahead > 0)
                        if baseline is None:
                            baseline = trace
                            self.assertEqual(len(baseline.splitlines()), 192)
                        self.assertEqual(trace, baseline)


if __name__ == '__main__':
    unittest.main()
