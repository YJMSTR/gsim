"""Compare whole-process timings on deterministic, fixed-length simulator runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from build import FRONTEND, BACKEND

ROOT = Path(__file__).resolve().parents[2]


def example(out, jobs, env, filter_bank, baseline):
    out.mkdir(parents=True)
    model = out / 'model'
    model.mkdir()
    if filter_bank:
        sys.path.insert(0, str(ROOT / 'test'))
        from mt_filter import generate
        fir, host = generate(out)
        training = ['--start', '2048', '--samples', '512']
    else:
        fir, host = ROOT / 'test/mt-memory-commit.fir', ROOT / 'test/mt-memory-commit.cpp'
        training = []
    options = ['--mt-mode=on', '--mt-lookahead-window=16', '--mt-target-tasks=64']
    generator = ROOT / 'build/gsim/gsim'
    subprocess.run([generator, *options, '--mt-scheduler=ready', '--dir', model, fir],
                   env=env, check=True, stdout=sys.stderr)
    pair = out / 'pair'
    subprocess.run([sys.executable, ROOT / 'tools/mt/build.py', '--model', model,
                    '--out', pair, '-j', str(jobs), *training, '--', host],
                   env=env, check=True, stdout=sys.stderr)
    # The scheduler itself is part of the change. Measure it separately from
    # specialization; the native member of a fitted pair already uses ready.
    heft = out / 'heft'
    heft.mkdir()
    subprocess.run([baseline or generator, *options, '--mt-scheduler=heft', '--dir', heft, fir],
                   env=env, check=True, stdout=sys.stderr)
    cc = ['clang++-23', '-std=c++17', '-march=native', '-pthread', '-fbracket-depth=2048',
          '-Wno-parentheses-equality', '-I', heft]
    objects = []
    for src in sorted(heft.glob('*.cpp')):
        bc = src.with_suffix('.bc')
        obj = src.with_suffix('.o')
        subprocess.run([*cc, *FRONTEND, src, '-o', bc], check=True)
        subprocess.run([cc[0], '-march=native', *BACKEND, '-c', bc, '-o', obj], check=True)
        objects.append(obj)
    subprocess.run([*cc, '-O3', *objects, host, '-o', pair / 'heft'], check=True)
    if filter_bank:
        reference = subprocess.check_output([pair / 'heft', 'trace'], env=env)
        for mode in ('native', 'optimized'):
            actual = subprocess.check_output([pair / mode, 'trace'], env=env)
            if actual != reference:
                for i, (a, b) in enumerate(zip(reference.splitlines(), actual.splitlines())):
                    if a != b:
                        raise ValueError(f'{mode}: first differing output at step {i}: {a!r} vs {b!r}')
                raise ValueError(f'{mode}: trace length changed')
    return pair


def measure(directory, arguments, cycles, repeats, env):
    plan = json.loads((directory / 'plan.json').read_text())
    if plan['check']:
        raise ValueError('use a build without --check for timing')
    if sorted(os.sched_getaffinity(0))[:plan['workers']] != plan['cpus']:
        raise ValueError('use the same CPU allocation as during calibration')
    env['GSIM_THREADS'] = str(plan['workers'])
    rows = []
    expected = None

    def sample(mode):
        nonlocal expected
        start = time.monotonic_ns()
        result = subprocess.run([directory / mode, *arguments], stdout=subprocess.PIPE,
                                env=env, check=True)
        elapsed = (time.monotonic_ns() - start) * 1e-9
        if not result.stdout:
            raise ValueError('the driver must print a deterministic trace or checksum')
        if expected is None:
            expected = result.stdout
        if result.stdout != expected:
            raise ValueError('driver output changed; discarded timings')
        return elapsed

    # Compare all outputs before accepting timings. Each sample includes
    # initialization and teardown of a fresh process.
    modes = ['native', 'optimized']
    if (directory / 'heft').is_file():
        modes.insert(0, 'heft')
    for mode in modes:
        sample(mode)
    aa = {}
    for mode in modes:
        a, b = sample(mode), sample(mode)
        aa[mode] = abs(a / b - 1)
    for repeat in range(repeats):
        order = modes if repeat % 2 == 0 else reversed(modes)
        rows.append({mode: sample(mode) for mode in order})
    speedup = {f'{b}_over_{a}': median(row[a] / row[b] for row in rows)
               for i, a in enumerate(modes) for b in modes[i+1:]}
    report = dict(cycles=cycles, workers=plan['workers'], cpus=plan['cpus'],
                  output_sha256=hashlib.sha256(expected).hexdigest(), aa=aa, seconds=rows,
                  build_seconds=plan['build_seconds'], paired_speedup=speedup,
                  khz={key: cycles / median(row[key] for row in rows) / 1000 for key in aa})
    if len(expected) <= 128:
        report['output'] = expected.decode(errors='replace').strip()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--example', type=Path, help='build the included 10000-step example in a new directory')
    source.add_argument('--filter', type=Path, help='build the 100000-step multichannel FIR example')
    source.add_argument('--pair', type=Path, help='existing build.py output with deterministic stdout')
    parser.add_argument('--workers', type=int, default=4, help='workers for a new example')
    parser.add_argument('--baseline-gsim', type=Path, help='optional separately built HEFT generator')
    parser.add_argument('-j', '--jobs', type=int, default=2)
    parser.add_argument('--cycles', type=int, help='actual steps per invocation, required for --pair')
    parser.add_argument('--repeats', type=int, default=4, help='even number of alternating pairs')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error('use an even number of pairs, at least two')
    env = dict(os.environ, GSIM_MT_EXECUTOR='dense', GSIM_MT_CONE_ACTIVITY='1',
               GSIM_DIFF_BATCH='0', DIFFTEST_N='1', GSIM_THREADS=str(args.workers))
    for key in ('GSIM_PROFILE_DIR', 'GSIM_MT_BUBBLE_PROFILE', 'GSIM_MT_DENSE_TRIAL'):
        env.pop(key, None)
    if args.example or args.filter:
        if args.cycles or args.args or not 2 <= args.workers <= 64:
            parser.error('the examples require 2..64 workers and take no extra arguments or cycle count')
        pair = example(args.example or args.filter, args.jobs, env, bool(args.filter), args.baseline_gsim)
        args.cycles = 100000 if args.filter else 10000
    else:
        if args.baseline_gsim:
            parser.error('--baseline-gsim requires --example or --filter')
        if not args.cycles or args.cycles <= 0:
            parser.error('specify --cycles for a fixed-length driver')
        pair = args.pair
    arguments = args.args[1:] if args.args[:1] == ['--'] else args.args
    print(json.dumps(measure(pair, arguments, args.cycles, args.repeats, env), indent=2))


if __name__ == '__main__':
    main()
