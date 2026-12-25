"""Run generated guarded and unmodified task bodies against the same stimuli."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from test_mt_state_tasks import GSIM, ROOT, TRACE_HARNESS, chain_design, CHAIN_TRACE_HARNESS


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


if __name__ == '__main__':
    unittest.main()
