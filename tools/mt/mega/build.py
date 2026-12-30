#!/usr/bin/env python3
"""Build the fixed-width Mega backend from a matching external model bundle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

import cut
import units


HERE = Path(__file__).resolve().parent
MANIFEST = '84248b02d75a1255ed2e6e54d4efa9ee646d3d01c1d08ab7c4fd3e47133b331c'
CUT = '6093b9b92118574275507f5c6cbf38fe54f7801e56f76f05ac42871b0bbad364'
RUNTIME = 'a8123c76b4fd613ac9456ada50eef437642fa3d53474daac678ec3dee0a7f57c'
RELEASE = '9195f0fa245f32b3b8b492e3b6e7309a9269fa734b2cc6c342aea91c5159407f'
OBSERVER = '3797b4e654c0560a0fcc69d8e3968c563bb5cd652a0ee6e11820e83861245bc5'


def verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1 << 20), b''):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f'{path}: expected SHA-256 {expected}, got {actual}')


def emit_banks(layout: Path, target: Path) -> None:
    # The banks are offsets in this model, not properties of the scheduler.
    rows = [line.split() for line in layout.read_text('ascii').splitlines()[1:]]
    if len(rows) != cut.WORKERS or any(len(row) != 4 or row[0] != 'bank' for row in rows):
        raise ValueError('expected one register bank per lane')
    with target.open('x', encoding='ascii') as dst:
        for name, column in [('dstOffset', 2), ('dstBytes', 3)]:
            values = ','.join(str(int(row[column])) for row in rows)
            print(f'static constexpr unsigned {name}[] = {{{values}}};', file=dst)


def link_inputs(inputs: Path, out: Path, jobs: int, rebuild: bool) -> list[list[Path]]:
    # The model contains C++ includes, LLVM modules and a linker script. Pin
    # the manifest before interpreting any paths, and never replay shell text.
    index = inputs / 'manifest.json'
    verify(index, MANIFEST)
    plan = json.loads(index.read_bytes())
    hashes = plan['files']
    paths = {}

    def checked(name: str) -> Path:
        path = inputs / name
        verify(path, hashes[name])
        return path

    for name in hashes:
        if not name.startswith(('objects/', 'bitcode/')):
            paths[name] = checked(name)

    pending = []
    for unit in plan['units']:
        name = unit['name']
        key = f'objects/{name}.o'
        if not rebuild and (inputs / key).exists():
            paths[key] = checked(key)
        else:
            checked(f'bitcode/{name}.bc')
            pending.append(unit)

    if pending:
        units.build_plugins(out)

        def compile_one(unit):
            obj = units.compile_unit(inputs, out, unit)
            key = f"objects/{unit['name']}.o"
            verify(obj, hashes[key])
            return key, obj

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            paths.update(pool.map(compile_one, pending))

    print(f"Task units: {len(pending)} compiled, {len(plan['units']) - len(pending)} cached")
    return [[paths[name] for name in group] for group in plan['link']]


def build(inputs: Path, out: Path, jobs: int, rebuild: bool, observer: bool) -> None:
    prefix, primary, secondary, forks = link_inputs(inputs, out, jobs, rebuild)
    include = inputs / 'include'
    cut.emit(inputs, out / 'cut.inc')
    verify(out / 'cut.inc', CUT)
    emit_banks(include / 'layout.txt', out / 'banks.inc')

    env = dict(PATH=os.environ['PATH'], LC_ALL='C', TMPDIR=str(out), HOME=str(out))
    flags = ['clang++-23', '-std=c++17', '-march=native', '-pthread',
             '-fbracket-depth=2048', '-Wno-parentheses-equality', '-O3']

    def run(*args):
        subprocess.run([*flags, *args], cwd=HERE, env=env, check=True)

    runtime = out / 'runtime.o'
    run('-I', out, '-I', include, '-ffunction-sections', '-DGSIM_MT_UNTRAINED',
        '-DGSIM_MT_ROTATING', '-DPORTFOLIO_ALWAYS=1', '-DEDGE_JOURNAL=1',
        '-DHOST_FORCE_PINNED=0', '-c', 'runtime.cpp', '-o', runtime)
    verify(runtime, RUNTIME)

    # The first primary input is the section-order script. Preserve both
    # the host library boundary and the section order of the two portfolios.
    link = [runtime, *prefix, '-Xlinker', '-T', '-Xlinker', *primary, '-lz', '-lzstd', '-ldl',
            *secondary, '-Wl,--wrap=_Z21diffstate_buffer_initv', '-Wl,--wrap=_Z21diffstate_buffer_freev',
            *forks, '-Wl,--wrap=_ZN7SSimTop7mtStartEv', '-Wl,--wrap=_ZN7SSimTop6stepMtEv',
            '-Wl,--wrap=_ZN7SSimTopD1Ev']

    def publish(name, expected, *extra):
        temporary = out / (name + '.partial')
        run(*link, *extra, '-o', temporary)
        verify(temporary, expected)
        temporary.rename(out / name)
        print(f'{expected}  {out / name}')

    publish('mega', RELEASE)
    if observer:
        capture = out / 'snapshot.o'
        run('-I', include, '-c', 'snapshot.cpp', '-o', capture)
        publish('observer', OBSERVER, capture, '-Wl,--wrap=_Z14difftest_nstepib')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inputs', type=Path, help='external directory with the pinned manifest.json')
    mode.add_argument('--plugins-only', action='store_true', help='build the LLVM passes without a processor model')
    parser.add_argument('--out', type=Path, required=True, help='new directory to create')
    parser.add_argument('--observer', action='store_true', help='also link the forwarding DiffTest frame recorder')
    parser.add_argument('--rebuild', action='store_true', help='ignore cached task objects and compile all task units')
    parser.add_argument('-j', type=int, default=1, help='concurrent bitcode compilations')
    args = parser.parse_args()
    if args.j < 1 or args.j > len(os.sched_getaffinity(0)):
        parser.error('-j must be positive and fit the available CPU set')
    if args.plugins_only and (args.rebuild or args.observer):
        parser.error('--rebuild and --observer require --inputs')
    out = args.out.resolve()
    out.mkdir(parents=True)
    if args.plugins_only:
        units.build_plugins(out)
    else:
        build(args.inputs.resolve(strict=True), out, args.j, args.rebuild, args.observer)


if __name__ == '__main__':
    main()
