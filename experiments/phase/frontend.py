"""Build an analyzable copy of each native translation unit, without changing the baseline."""
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, subprocess, time
from pathlib import Path

P, X, E, OUT = (Path(os.environ[k]) for k in ('P','X','EVID','OUT'))
width = int(os.environ['WIDTH'])
base = Path(os.environ['BASE'])/'gsim-compile'
original,common,binary={16:('wideSource/16','commonW1/16','flow16'),32:('scSource32','scCommon32','flow32'),48:('wideSource/48','commonW1/48','sched48')}[width]
model = base/'model'
commands = base/'wide-link-commands'

def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1<<20), b''): h.update(block)
    return h.hexdigest()
def run(tag, argv):
    start = time.monotonic()
    log = OUT/(tag+'.log')
    with log.open('xb') as stream:
        proc = subprocess.run(argv, cwd=OUT, stdout=stream, stderr=subprocess.STDOUT)
    if proc.returncode:
        print(log.read_text()[:2000],flush=True)
        raise RuntimeError((tag,proc.returncode))
    return round(time.monotonic()-start,3)

def compile_ir():
    meta = read(model/'flow.json')
    assert meta['stats']['width']==width
    expected = read(P/'evidence'/original/'extraction.json')
    assert expected['width']==width
    source = sorted(Path(o) for o in read(commands/'emu.json') if o.endswith('.o') and Path(o).parent==model)
    header, = model.glob('*.h')
    assert sha(header)==expected['dense_header'] and sha(model/'flow.json')==expected['profile']
    assert sha(base/'emu')==sha(P.parent/'kmh-flow/repro/bin'/binary)
    def args(obj):
        cmd = read(commands/(obj.name+'.json'))
        assert cmd[-3:]==['-c','-o',str(obj)] and cmd[1]==str(obj.with_suffix('.cpp'))
        return [cmd[0],*[v for v in cmd[2:-3] if v not in ('-gline-tables-only','-O3')],
                '-O1','-fno-slp-vectorize','-fno-vectorize','-fno-unroll-loops','-fdiscard-value-names']
    flags = args(source[0])
    assert all(args(obj)==flags for obj in source)
    pch = str(OUT/'dut.pch')
    elapsed = run('header', [*flags,'-x','c++-header',str(header),'-o',pch])
    print('PCH',elapsed,'sources',len(source),flush=True)
    def unit(obj):
        cpp = obj.with_suffix('.cpp'); bc = OUT/(obj.stem+'.bc')
        stamp = run(obj.stem, [*flags,'-include-pch',pch,'-emit-llvm','-c',str(cpp),'-o',str(bc)])
        return dict(name=obj.stem,source=sha(cpp),ir=sha(bc),bytes=bc.stat().st_size,seconds=stamp)
    with ThreadPoolExecutor(min(width,10)) as pool:
        rows=[]
        for r in pool.map(unit,source):
            rows.append(r)
            if len(rows)%100==0: print('translated',len(rows),flush=True)
    data = dict(width=width,model=expected['model'],count=expected['tasks'],profile=expected['profile'],flags=flags,units=rows)
    (E/'ir.json').write_text(json.dumps(data,indent=1))
    print('IR bytes',sum(r['bytes'] for r in rows),flush=True)

if __name__=='__main__': compile_ir()
