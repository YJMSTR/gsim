"""Build the scheduler and a separate observation binary from a sealed model."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import time

from model import checked, digest, load
from plan import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='frozen.json from the GSIM-MT model archive')
    parser.add_argument('out', type=Path, help='new build directory')
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 16, 32, 48])
    args = parser.parse_args()
    if not __debug__:
        parser.error('model and schedule assertions must be enabled')
    src = Path(__file__).resolve().parent
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    a = json.loads(args.manifest.read_text())
    header = checked(a['header'])
    columns, info = build(a, out, sorted(set(args.threads)))
    api = a['helpers']
    events = load(api['events.json'])
    shutil.copyfile(checked(api['calls.inc']), out / 'calls.inc')
    observer = checked(api['observe.inc']).read_text().split('static void adjust(')[0]
    (out / 'observe.inc').write_text(f'#define EVENT_KINDS {len(events)}\n' + observer)
    objects = [checked(dict(path=p, sha256=a['object_hashes'][p])) for p in a['objects']]
    assert len(set(objects)) == len(objects) and {'emu.o', 'difftest.o'} <= {p.name for p in objects}
    # Generated SimTop.h is self-contained; no replacement DiffTest headers,
    # runtime objects, or local paths from the original driver are required.
    flags = ['clang++-23', '-std=c++17', '-pthread', '-I' + str(out), '-I' + str(header.parent),
             *(v for v in a['compile'] if not v.startswith(('-I', '-DNOOP_HOME=')))]

    def run(name, cmd):
        argv = list(map(str, cmd))
        log = out / (name + '.log')
        with log.open('xb') as f:
            p = subprocess.run(argv, cwd=out, stdout=f, stderr=subprocess.STDOUT)
        with (out / 'commands.jsonl').open('a') as f:
            print(json.dumps(dict(cmd=argv, rc=p.returncode)), file=f)
        if p.returncode:
            raise RuntimeError(log.read_text()[:2000])

    def compile_unit(name):
        extra = {'check': ['-DSCHEDULE_TRACE'], 'columns': ['-ffunction-sections'], 'schedule': []}
        source = columns if name == 'columns' else src / 'team.cpp'
        run(name, [*flags, *extra[name], '-c', source, '-o', name + '.o'])

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(compile_unit, ['check', 'columns', 'schedule']))
    if info['columns']:
        run('isolate', ['llvm-objcopy-23', '--localize-symbols=local-columns', 'columns.o'])
    wrappers = ['-Wl,--wrap=_ZN7SSimTop7mtStartEv', '-Wl,--wrap=_ZN7SSimTop6stepMtEv']
    for name in ['schedule', 'check']:
        extra = ['-Wl,--wrap=' + c for c in events] if name == 'check' else []
        run('link-' + name, ['clang++-23', '-pthread', *wrappers, *extra, name + '.o', 'columns.o',
                            *objects, *a['link'], out / name])
    result = dict(seconds=time.monotonic() - started, manifest=digest(args.manifest), events=events,
                  record_bytes=64 + 24 * len(events) + 16 * info['lanes'],
                  sha={n: digest(out / n) for n in ['schedule', 'check', 'schedule.inc', 'plan.json']})
    (out / 'build.json').write_text(json.dumps(result, indent=2))
    print(out, info, round(result['seconds'], 2), 's')


if __name__ == '__main__':
    main()
