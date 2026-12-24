"""Relink the frozen model with cross-cycle codelets and a retimed schedule."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

from plan import build, checked, load

src = Path(__file__).resolve().parent
root = src.parents[2]
dt = root / 'difftest'
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
t0 = time.monotonic()
a = json.loads((root/'evidence/frozen.json').read_text())
checked(a['header'])
sources = build(a, out, float(sys.argv[2]) if len(sys.argv) > 2 else 0.85,
                int(sys.argv[3]) if len(sys.argv) > 3 else 1700)
cs = dt / 'src/test/csrc'
sources.update(wave=src/'wave.cpp', check=src/'wave.cpp', emu=cs/'emu/emu.cpp', difftest=cs/'difftest/difftest.cpp')
api = a['helpers']
calls = load(api['events.json'])
shutil.copyfile(checked(api['calls.inc']), out/'calls.inc')
observer = checked(api['observe.inc']).read_text().split('static void adjust(')[0]
(out/'observe.inc').write_text(f'#define EVENT_KINDS {len(calls)}\n' + observer)
flags = ['clang++-23','-std=c++17','-pthread','-DKMH_INSTR_BATCH','-I'+str(out),
         *[x.replace('@DT', str(dt)) for x in a['compile']]]


def run(name, cmd):
    start = time.monotonic()
    log = out/(name+'.log')
    with log.open('xb') as f:
        p = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, cwd=out)
    with (out/'commands.jsonl').open('a') as f:
        print(json.dumps(dict(cmd=list(map(str, cmd)),rc=p.returncode,seconds=time.monotonic()-start)),file=f)
    if p.returncode:
        print(log.read_text()[:1600], flush=True)
        raise RuntimeError(name)


def compile_unit(item):
    name, file = item
    extra = ['-DWAVE_TRACE'] if name == 'check' else []
    obj = out/(name+'.o')
    if name in ('pairs','columns'):
        extra += ['-ffunction-sections']
    run(name, [*flags, *extra, '-c', file, '-o', obj])
    if name == 'columns':
        run('isolate-columns', ['llvm-objcopy-23','--localize-symbols='+str(out/'local-columns'),obj])
    if name == 'pairs':
        run('isolate', ['llvm-objcopy-23','--localize-symbols='+str(out/'localize'),obj])
        # Check that both task calls disappeared from each emitted pair.
        code = subprocess.check_output(['llvm-objdump-23','-dr',obj],text=True)
        parts = [p for p in code.split('Disassembly of section ') if p.startswith('.text.pair')]
        assert len(parts) == json.loads((out/'plan.json').read_text())['fused']
        assert not any('mtTask' in part for part in parts)
        (out/'codelets.json').write_text(json.dumps([p.split(':',1)[0] for p in parts]))


with ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_unit, sources.items()))
objects = []
for path in map(Path, a['objects']):
    if path.stem in sources:
        objects.append(out/path.name)
    else:
        checked(dict(path=str(path), sha256=a['object_hashes'][str(path)]))
        objects.append(path)
assert len(objects) == len(set(objects))
ld = ['clang++-23','-pthread','-Wl,--wrap=_ZN7SSimTop7mtStartEv','-Wl,--wrap=_ZN7SSimTop6stepMtEv',out/'pairs.o']
for kind in ('check','wave'):
    wraps = ['-Wl,--wrap='+c for c in calls] if kind == 'check' else []
    run('link-'+kind, [*ld, *wraps, out/(kind+'.o'), out/'columns.o', *objects, *a['link'], out/kind])
result = dict(seconds=time.monotonic()-t0, changed=list(sources), events=calls,
              sha={k:hashlib.sha256((out/k).read_bytes()).hexdigest() for k in ['check','wave','schedule.inc']})
(out/'build.json').write_text(json.dumps(result,indent=2))
print('built', out, round(result['seconds'],2), flush=True)
