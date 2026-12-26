"""Run generated guarded and unmodified task bodies against the same stimuli."""
import csv
import ctypes
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import unittest

from test_mt_state_tasks import GSIM, ROOT, TRACE_HARNESS, chain_design, CHAIN_TRACE_HARNESS


class ScheduleTest(unittest.TestCase):
    def test_wide_scalar_list(self):
        schedule = runpy.run_path(str(ROOT / 'tools/mt/schedule.py'))['Schedule']
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            names = ' '.join(f'net_{i}' for i in range(20000))
            (model / 'mt-schedule.csv').write_text(
                'task,worker,fixed,state,parents,scalars\n'
                '1,1,0,2,0,shared last\n'
                f'0,0,0,1,,{names} shared\n')
            limit = csv.field_size_limit()
            graph = schedule(model, 2)
            self.assertEqual(csv.field_size_limit(), limit)
            self.assertEqual(graph.scalars['net_19999'], 0)
            self.assertEqual(graph.scalars['last'], 1)
            self.assertEqual(graph.scalars['shared'], -1)
            self.assertEqual(graph.edges[1], [0])


class TransferTest(unittest.TestCase):
    def test_unsigned_literals_and_copy(self):
        emit = runpy.run_path(str(ROOT / 'tools/mt/transfer.py'))['emit']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            src = path / 'moves.cpp'
            emit({0: [(8, 8, 1, 1 << 63), (16, 8, 1, (1 << 64) - 1),
                       (24, 8, 0, 0)]}, src)
            subprocess.run(['clang++-23', '-std=c++17', '-O2', '-DGSIM_MT_CHECK',
                            '-shared', '-fPIC', src, '-o', path / 'moves.so'], check=True)
            move = ctypes.CDLL(str(path / 'moves.so')).spindle_group
            move.argtypes = (ctypes.c_void_p, ctypes.c_uint)
            move.restype = None
            data = (ctypes.c_ubyte * 33)(*range(33))
            move(data, 0)
            self.assertEqual(bytes(data), bytes(range(8)) + b'\0' * 7 + b'\x80' +
                             b'\xff' * 8 + bytes(range(8)) + b'\x20')

    def test_invalid_ranges(self):
        batches = runpy.run_path(str(ROOT / 'tools/mt/transfer.py'))['batches']
        for moves in ([(0, 8, 1, 1 << 64)], [(0, 4, 1, 1 << 32)], [(0, 8, 1, -1)],
                      [(0, 8, 0, 1 << 63)], [(-1, 1, 1, 0)], [(0, 8, 1, 0), (7, 2, 0, 16)]):
            with self.subTest(moves=moves), self.assertRaises(ValueError):
                batches(moves)


class SpecializationTest(unittest.TestCase):
    def compare(self, directory, fir, driver, start, samples, window):
        env = dict(os.environ, GSIM_THREADS='4', GSIM_MT_EXECUTOR='dense', GSIM_MT_CONE_ACTIVITY='1')
        model = directory / 'model'
        model.mkdir()
        host = directory / 'host.cpp'
        host.write_text(driver)
        pair = directory / 'pair'
        subprocess.run([GSIM, '--mt-mode=on', '--mt-scheduler=ready', '--mt-target-tasks=32',
                        f'--mt-lookahead-window={window}', '--dir', model, fir], check=True, env=env)
        subprocess.run([sys.executable, ROOT / 'tools/mt/build.py', '--model', model, '--out', pair,
                        '--window', str(window), '--check', '--start', str(start), '--samples', str(samples),
                        '--', host], check=True, env=env)
        reference = subprocess.check_output([pair / 'native'], env=env)
        candidate = subprocess.run([pair / 'optimized'], capture_output=True, env=env, check=True)
        self.assertEqual(candidate.stdout.splitlines(), reference.splitlines())
        for j in range(4):
            self.assertEqual((pair / f'cost0-{j}/stdout').read_bytes(), reference)
        return candidate.stderr.decode()

    def test_late_and_asynchronous_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.compare(Path(tmp), ROOT / 'test/mt-state-tasks.fir', TRACE_HARNESS, 4, 32, 1)

    def test_unseen_enable_and_data_after_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            fir = path / 'boundary.fir'
            fir.write_text(chain_design(32))
            # Both enable and the top input are constant during sampling, then
            # change together. A stale certificate would freeze the outputs.
            driver = CHAIN_TRACE_HARNESS.replace('dut.set_enable(', 'dut.set_enable(cycle >= 32 && ')
            driver = driver.replace('dut.set_data(', 'dut.set_data(cycle < 32 ? 0 : ')
            result = self.compare(path, fir, driver, 8, 16, 64)
            counts = re.search(r'residual=(\d+) rejected=(\d+)', result)
            self.assertIsNotNone(counts, result)
            self.assertGreater(int(counts[1]), 0)
            self.assertGreater(int(counts[2]), 0)


class ResidualTest(unittest.TestCase):
    def reduce(self, tasks, values):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        prediction, mask = bytearray(256), bytearray(256)
        for i, byte in values.items():
            prediction[i], mask[i] = byte, 255
        (path / 'prediction').write_bytes(prediction + mask)
        ir = '\n'.join(f'define void @_ZN4Task7mtTask{t}Ev(ptr %p) {{\n{body}\nret void\n}}'
                       for t, body in tasks.items())
        subprocess.run(['llvm-as-23', '-o', 'input.bc'], cwd=path, input=ir, text=True, check=True)
        subprocess.run([ROOT / 'build/gsim/mt/reduce', 'prediction', 'input.bc', 'out'],
                       cwd=path, check=True)
        subprocess.run(['clang++-23', '-O2', '-shared', '-fPIC', 'input.bc', 'out.bc',
                        '-o', 'test.so'], cwd=path, check=True)
        lib = ctypes.CDLL(str(path / 'test.so'))

        def compare(t, data):
            original = (ctypes.c_ubyte * 256)()
            for i, value in (values | data).items():
                original[i] = value
            fitted = type(original).from_buffer_copy(original)
            for name, buf in [(f'_ZN4Task7mtTask{t}Ev', original), (f'phase_body_{t}', fitted)]:
                fn = getattr(lib, name)
                fn.restype = None
                fn(buf)
            self.assertEqual(bytes(original), bytes(fitted))

        return compare, [row.split() for row in (path / 'out.map').read_text().splitlines()]

    def test_projected_guards(self):
        # A known branch and zero mask remove two assumptions. The live
        # divisor, indexed store address and branch condition are still needed.
        body = '''
          %flag = load i8, ptr %p
          %cond = icmp ne i8 %flag, 0
          br i1 %cond, label %live, label %other
        other:
          %a = getelementptr i8, ptr %p, i64 1
          %dead = load i8, ptr %a
          %out = getelementptr i8, ptr %p, i64 64
          store i8 %dead, ptr %out
          br label %done
        live:
          %b = getelementptr i8, ptr %p, i64 2
          %unused = load i8, ptr %b
          %c = getelementptr i8, ptr %p, i64 3
          %mask = load i8, ptr %c
          %bits = and i8 %unused, %mask
          %d = getelementptr i8, ptr %p, i64 4
          %divisor = load i8, ptr %d
          %q = udiv i8 77, %divisor
          %value = add i8 %q, %bits
          %e = getelementptr i8, ptr %p, i64 5
          %idx = load i8, ptr %e
          %ext = zext i8 %idx to i64
          %offset = and i64 %ext, 7
          %base = getelementptr i8, ptr %p, i64 64
          %dst = getelementptr i8, ptr %base, i64 %offset
          store i8 %value, ptr %dst
          br label %done
        done:'''
        compare, rows = self.reduce({1: body}, {0: 1, 1: 99, 2: 47, 3: 0, 4: 3, 5: 6})
        guarded = {i for kind, _, *fields in rows if kind == 'R'
                   for i in range(*map(int, fields))}
        self.assertEqual(guarded, {0, 3, 4, 5})
        for value in (0, 1, 127, 255):
            compare(1, {1: value, 2: 255 - value, 64: 0xff})

    def test_enabled_stores(self):
        def body(feedback):
            # Compute the data together, before the enable ladder. Local
            # single-edge sinking already handles adjacent load/store pairs.
            header, code = ['%bias = load i8, ptr %p'], []
            for i in range(40):
                src = 192 if feedback and i == 9 else 96 + i
                header.append(f'''
                  %input{i} = getelementptr i8, ptr %p, i64 {src}
                  %x{i} = load i8, ptr %input{i}
                  %sum{i} = add i8 %x{i}, %bias''')
                code.append(f'''
                  %enable{i} = getelementptr i8, ptr %p, i64 {i + 1}
                  %flag{i} = load i8, ptr %enable{i}
                  %test{i} = icmp ne i8 %flag{i}, 0
                  br i1 %test{i}, label %write{i}, label %end{i}
                write{i}:
                  %dst{i} = getelementptr i8, ptr %p, i64 {192 + i // 2}
                  store i8 %sum{i}, ptr %dst{i}
                  br label %end{i}
                end{i}:''')
            return '\n'.join(header + code)

        compare, rows = self.reduce({1: body(False), 2: body(True)}, {0: 17})
        self.assertEqual({int(row[1]) for row in rows if row[0] == 'L'}, {1})
        for flags in ([0], [1], [0, 255], [128, 0], [1, 1, 0]):
            for t in (1, 2):
                state = {i: (i * 31) & 255 for i in range(1, 256)}
                state.update({i + 1: flags[i % len(flags)] for i in range(40)})
                compare(t, state)


if __name__ == '__main__':
    unittest.main()
