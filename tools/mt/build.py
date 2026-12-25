"""Build native and guarded simulators from one generated model and host."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from guards import Guards
from schedule import Schedule, read_times, table
import slices
import transfer

HERE = Path(__file__).resolve().parent
BIN = HERE.parents[1] / 'build' / 'gsim'
FRONTEND = ['-O1', '-fno-vectorize', '-fno-slp-vectorize', '-fno-unroll-loops',
            '-fdiscard-value-names', '-emit-llvm', '-c']
BACKEND = ['-O3', '-ffunction-sections']


def run(args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def prediction(samples, root):
    layouts = [(p / 'layout.txt').read_bytes() for p in samples]
    if any(layout != layouts[0] for layout in layouts):
        raise ValueError('model layout changed between runs')
    (root / 'layout.txt').write_bytes(layouts[0])
    size = int(layouts[0].splitlines()[0].split()[2])
    ones = zeros = 0
    for path in samples:
        data = (path / 'observed.bin').read_bytes()
        if len(data) != 2 * size:
            raise ValueError(f'truncated profile: {path}')
        ones |= int.from_bytes(data[:size], 'little')
        zeros |= int.from_bytes(data[size:], 'little')
    stable = ones ^ zeros
    with (root / 'prediction').open('wb') as out:
        out.write((ones & stable).to_bytes(size, 'little'))
        out.write(stable.to_bytes(size, 'little'))


def topology(width):
    cpus = sorted(os.sched_getaffinity(0))[:width]
    if len(cpus) != width:
        raise ValueError(f'need at least {width} allowed CPUs')
    groups = {}
    labels = []
    for cpu in cpus:
        path = Path(f'/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list')
        cache = path.read_text().strip() if path.exists() else str(cpu)
        labels.append(groups.setdefault(cache, len(groups)))
    return cpus, labels


class Build:
    def __init__(self, args):
        self.args = args
        self.root = root = args.out.resolve()
        self.model = args.model.resolve()
        headers = list(self.model.glob('*.h'))
        if len(headers) != 1 or not (self.model / 'mt-schedule.csv').is_file():
            raise ValueError('generate into a fresh directory with ready, window 1..64 and 2..64 workers')
        self.header = headers[0]
        self.name = 'S' + self.header.stem
        with (self.model / 'mt-task-phases.csv').open() as stream:
            self.width = sum(row['phase'] == 'state' for row in csv.DictReader(stream))
        self.graph = Schedule(self.model, self.width)
        self.cpus, self.domains = topology(self.width)
        self.sources = sorted(self.model.glob('*.cpp'))
        self.units = list(range(len(self.sources)))
        self.workloads = [shlex.split(s) for s in args.train or ['']]
        self.samples = [root / f'profile{i}' for i in range(len(self.workloads))]
        self.tools = args.bin.resolve()
        self.cc = [args.cxx, '-std=c++17', '-march=native', '-pthread', '-fbracket-depth=2048',
                   '-Wno-parentheses-equality', '-I', self.model, '-I', root, *args.cxxflag]
        self.check = ['-DGSIM_MT_CHECK'] if args.check else []
        self.env = dict(os.environ, GSIM_MT_EXECUTOR='dense', GSIM_THREADS=str(self.width),
                        GSIM_DIFF_BATCH='0', DIFFTEST_N='1', GSIM_MT_BUBBLE_PROFILE='0')
        self.env.pop('GSIM_MT_DENSE_TRIAL', None)
        self.original = [root / f'raw{i}.o' for i in self.units]
        self.extra = []
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        with (root / 'model.inc').open('w') as out:
            print(f'#include "{self.header.name}"\nusing Model = {self.name};', file=out)
            print('using Member = void (Model::*)();', file=out)
            table(out, 'Member', 'original', (f'&Model::mtTask{i}' for i in range(len(self.graph.order))))
            table(out, 'Member', 'update', (f'&Model::mtUpdateStateW{w}' for w in range(self.width)))
        with (root / 'banks.inc').open('w') as out:
            for w in range(self.width):
                print(f'bank(model->mtRegisterSrcW{w}, model->mtRegisterDstW{w});', file=out)

    def parallel(self, fn, items):
        with ThreadPoolExecutor(self.args.jobs) as pool:
            return list(pool.map(fn, items))

    def compile(self, src, output, flags=()):
        command = [self.args.cxx, '-march=native'] if src.suffix == '.bc' else self.cc
        run([*command, *BACKEND, *flags, '-c', src, '-o', output])
        return output

    def raw(self, i):
        bc = self.root / f'raw{i}.bc'
        run([*self.cc, *FRONTEND, '-DGSIM_MT_SPECIALIZE', self.sources[i], '-o', bc])
        self.compile(bc, self.original[i])

    def link(self, name, inputs):
        run([*self.cc, '-O3', *inputs, *self.original, *self.args.host, '-o', self.root / name])

    def launch(self, name, index, directory, **settings):
        directory.mkdir()
        env = dict(self.env, GSIM_PROFILE_DIR=str(directory), **settings)
        with (directory / 'stdout').open('wb') as log:
            run([self.root / name, *self.workloads[index]], env=env, stdout=log)

    def train(self):
        self.parallel(self.raw, self.units)
        root = self.root
        # Native and accelerated binaries share the exact same generated
        # objects, layout, host callbacks and compiler options.
        with (root / 'records.txt').open('wb') as records:
            run([*self.cc, '-O3', '-Xclang', '-fdump-record-layouts', '-c', HERE / 'profile.cpp',
                 '-o', root / 'profile.o'], stdout=records)
        self.link('native', [root / 'profile.o'])
        for i, path in enumerate(self.samples):
            self.launch('native', i, path, GSIM_SAMPLE_START=str(self.args.start),
                        GSIM_SAMPLE_COUNT=str(self.args.samples), GSIM_MT_BUBBLE_PROFILE='1',
                        GSIM_MT_BUBBLE_TASKTIMES=str(path / 'native.csv'),
                        GSIM_MT_BUBBLE_OUT=str(path / 'native.json'))
        prediction(self.samples, root)

    def transform(self, i):
        root = self.root
        stem = root / f'unit{i}'
        raw = root / f'raw{i}.bc'
        run([self.tools / 'mt/reduce', root / 'prediction', raw, stem])
        current = stem.with_suffix('.bc')
        if not current.exists():
            return stem, raw, None, None
        run([self.tools / 'mt/values', current, root / f'values{i}'])
        (root / f'values{i}.cuts').rename(stem.with_suffix('.cuts'))
        if (root / f'values{i}.bc').exists():
            current = root / f'values{i}.bc'
        run([self.tools / 'mt/transfer', root / 'layout.txt', current, root / f'move{i}'])
        if (root / f'move{i}.bc').exists():
            current = root / f'move{i}.bc'
        else:
            lowered = root / f'lowered{i}.bc'
            observer = ['--check=mtCheckPredicate'] if self.args.check else []
            run([self.tools / 'mt-predicates', current, '-o', lowered, *observer])
            current = lowered
        obj = self.compile(current, stem.with_suffix('.o'))
        return stem, raw, obj, root / f'move{i}.moves'

    def specialize(self):
        root = self.root
        guards = Guards(self.graph, self.name, root, self.samples)
        moves = defaultdict(list)
        self.bodies = []
        for stem, raw, obj, rows in self.parallel(self.transform, self.units):
            guards.collect(stem, raw)
            if obj:
                self.bodies.append(obj)
                for row in rows.read_text().splitlines():
                    t, *move = map(int, row.split())
                    moves[t].append(tuple(move))
        if moves:
            transfer.emit(moves, root / 'transfers.cpp')
            self.bodies.append(self.compile(root / 'transfers.cpp', root / 'transfers.o', self.check))
        macros = subprocess.check_output([*self.cc, '-E', '-dM', '-x', 'c++', '/dev/null'])
        wide = guards.wide if b'__AVX512BW__' in macros else {}
        with (root / 'jobs.txt').open('w') as out:
            for t, (path, a, size) in sorted(wide.items()):
                print(path.name, t, a, size, guards.end, file=out)
        run([self.tools / 'mt/slices', 'jobs.txt', 'chunks.txt', 'chunks.bc', '128'], cwd=root)
        sliced = slices.emit(root, {t: (a, n) for t, (_, a, n) in wide.items()})
        if sliced:
            self.extra.append(self.compile(root / 'chunks.bc', root / 'chunks.o'))
        guards.emit(sliced)
        guards.policy(set())
        for name in ['guards', 'tables']:
            run([self.args.cxx, *self.check, '-c', name + '.S', '-o', name + '.o'], cwd=root)
            self.extra.append(root / (name + '.o'))
        self.guards = guards

    def runtime(self, name, lanes, flags):
        root = self.root
        self.graph.emit(root / 'schedule.inc', lanes, self.args.window)
        obj = self.compile(HERE / 'runtime.cpp', root / (name + '.o'), flags)
        # Put residual code in issue order. No symbols or task IDs change.
        inputs = [obj, *self.extra]
        if self.bodies:
            with (root / 'order.ld').open('w') as out:
                print('SECTIONS { .text : {', file=out)
                for lane in lanes:
                    for t in lane:
                        print(f'*(.text.phase_body_{t})', file=out)
                print('*(.text .text.*) } }', file=out)
            run(['ld', '-r', '-T', root / 'order.ld', '-o', root / 'packed.o', *self.bodies])
            inputs.append(root / 'packed.o')
        self.link(name, inputs)

    def fit(self):
        lanes = self.graph.place(self.samples, self.domains)
        self.runtime('probe', lanes, ['-DGSIM_MT_MEASURE', *self.check])
        profiles = []
        dense = self.guards.trials.copy()
        for i in range(len(self.samples)):
            # Compare the same graph and placement in both orders. Keep the
            # original body only when both pairs win on every workload.
            times = []
            for j, fallback in enumerate((False, True, True, False)):
                path = self.root / f'cost{i}-{j}'
                self.launch('probe', i, path, **({'GSIM_MT_DENSE_TRIAL': '1'} if fallback else {}))
                times.append(read_times(path / 'tasks.csv', len(self.graph.order)))
                if j == 0:
                    profiles.append(path)
            for fast, old in [(times[0], times[1]), (times[3], times[2])]:
                dense = {t for t in dense if old[t] * 5 <= fast[t] * 4 and fast[t] - old[t] >= 20}
        self.guards.policy(dense)
        placed = self.graph.rebalance(self.tools / 'mt/placement', lanes, self.domains, profiles)
        self.runtime('optimized', placed, self.check)
        return dict(workers=self.width, cpus=self.cpus, domains=self.domains, lanes=placed,
                    originals=sorted(dense), specialized=len(self.guards.fast - dense),
                    window=self.args.window, check=self.args.check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='generated ready model directory')
    parser.add_argument('--out', type=Path, required=True, help='new private build directory')
    parser.add_argument('--bin', type=Path, default=BIN, help='directory containing mt-predicates and mt/')
    parser.add_argument('--cxx', default='clang++-23')
    parser.add_argument('--cxxflag', action='append', default=[])
    parser.add_argument('-j', '--jobs', type=int, default=2)
    parser.add_argument('--window', type=int, default=16)
    parser.add_argument('--start', type=int, default=0, help='first sampled step, zero based')
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--train', action='append', help='one set of driver arguments; repeat for other runs')
    parser.add_argument('--check', action='store_true', help='recheck guards, skipped work and rewritten comparisons')
    parser.add_argument('host', nargs=argparse.REMAINDER, help='-- driver.cpp [objects and link flags]')
    args = parser.parse_args()
    if args.host[:1] == ['--']:
        args.host.pop(0)
    if not args.host or args.jobs < 1 or not 1 <= args.window <= 64 or args.samples < 2 or args.start < 0:
        parser.error('provide a host, positive job count, window 1..64 and at least two samples')
    if not (args.bin / 'mt/placement').is_file():
        parser.error('run make build-mt-tools first')
    start = time.monotonic()
    b = Build(args)
    b.train()
    b.specialize()
    report = b.fit()
    report['build_seconds'] = round(time.monotonic() - start, 3)
    (b.root / 'plan.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Built', b.root / 'native', 'and', b.root / 'optimized', 'in', report['build_seconds'], 's')


if __name__ == '__main__':
    main()
