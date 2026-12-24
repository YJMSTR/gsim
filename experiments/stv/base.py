from pathlib import Path
from collections import Counter, defaultdict
import hashlib, json, os, re, subprocess as sp, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(os.environ['XB_HOME']); OUT=Path(os.environ['XB_EVIDENCE']); SRC=Path(__file__).parent.resolve()
DT=ROOT/'difftest'; GS=ROOT/'gsim'

def load(p):return json.loads(Path(p).read_bytes())
def save(p,data):
    with Path(p).open('x') as f:json.dump(data,f,indent=1)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for line in iter(lambda:f.read(1<<20),b''):h.update(line)
    return h.hexdigest()

def verified(rec):
    p=Path(rec['path']); assert sha(p)==rec['sha256'],str(p);return p

def run(key,argv,cwd=OUT,env=None):
    cmd=[str(s)for s in argv];log=OUT/(key+'.log');start=time.monotonic()
    with log.open('xb')as f:q=sp.run(cmd,cwd=cwd,env=os.environ|(env or {}),stdout=f,stderr=sp.STDOUT)
    dur=time.monotonic()-start
    with (OUT/'commands.jsonl').open('a')as f:print(json.dumps(dict(key=key,cmd=cmd,env=env,cwd=str(cwd),seconds=dur,rc=q.returncode)),file=f)
    if q.returncode:print(log.read_text(errors='replace')[-1800:]);q.check_returncode()
    return dur

A=load(ROOT/'evidence/frozen.json');GRAPH=load(verified(A['graph']));N=len(GRAPH['owner']);LANES=len(GRAPH['lanes'])
ORDER=sorted(range(N),key=lambda k:(GRAPH['depth'][k],k))
EFFECT=load(verified(A['effect']));EXTERNAL=set(EFFECT['external']); DIAGNOSTIC=set(EFFECT['diagnostics'])
MODELDIR=Path(A['header']['path']).parent

if __name__=='__main__':
    assert load(verified(A['ir_link']))['text']['A']==load(A['ir_link']['path'])['text']['B']
    for rec in (A['ctrl'],A['layout'],A['objects_map'],A['header'],A['origin'],A['nemu'],*A['apps'].values(),*A['helpers'].values()):verified(rec)
    for path,h in A['object_hashes'].items():assert sha(path)==h,path
    items=load(verified(A['rows']))['items'];print('A48 sealed inputs',len(items),len(A['objects']),flush=True)
    args=sp.check_output(['llvm-config-23','--cxxflags','--ldflags','--libs','bitreader','analysis','core'],text=True).split()
    run('compiler',['clang++-23',*args,'-std=c++20','-O2',SRC/'lower.cpp','-o',OUT/'lower'])
    paths=[str(verified(v['ir']))for v in items.values()];output=OUT/'units';output.mkdir()
    def lower(i):
        ls=OUT/f'part{i}.txt';ls.write_text('\n'.join(paths[i::4])+'\n')
        run('scan'+str(i),[OUT/'lower',ls,output])
    with ThreadPoolExecutor(4)as pool:list(pool.map(lower,range(4)))
    ids={};stats=Counter()
    for i in range(4):
        for line in (OUT/f'scan{i}.log').read_text().splitlines():
            t,why=line.split();t=int(t);assert t not in ids;ids[t]=why;stats[why]+=1
    assert set(ids)==set(ORDER);print(stats,flush=True);save(OUT/'summary.json',stats)
