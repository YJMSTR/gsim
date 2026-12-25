"""Recompile only the host-facing changed TUs. Preserve all sealed model objects."""
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

P,X,OUT,E,BASE=map(lambda k:Path(os.environ[k]),('P','X','OUT','EVID','BASE'))
SRC=Path(__file__).parent.resolve();DT=P/'trees/window';INPUT=P/'inputs';MODEL=BASE/'gsim-compile/model';REC=MODEL.parent/'wide-link-commands'
def load(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(key,argv):
    argv=list(map(str,argv));before=time.monotonic();log=E/(key+'.log')
    with log.open('xb') as f:q=subprocess.run(argv,cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
    seconds=time.monotonic()-before
    (E/(key+'.cmd.json')).write_text(json.dumps(dict(argv=argv,rc=q.returncode,seconds=seconds,cwd=str(OUT)),indent=1))
    if q.returncode:print(log.read_text(errors='replace')[:1800]);raise RuntimeError(key)
    print(key,round(seconds,3),flush=True)

def compile_one(job):
    name,source,orig,extra=job
    rec=load(REC/(orig+'.o.json')); root=str(Path(rec[1]).parents[4]);assert Path(root).name=='difftest'
    argv=[v.replace(root,str(DT))for v in rec];argv[1]=str(source);argv[argv.index('-o')+1]=str(OUT/(name+'.o'))
    argv+=['-std=c++17','-pthread','-DGSIM_STV','-DKMH_INSTR_BATCH','-I'+str(INPUT),*extra]
    run(name,argv)

def common():
    start=time.monotonic();host=DT/'src/test/csrc';jobs=[(unit,host/unit/(unit+'.cpp'),unit,[])for unit in ('gsim','difftest','emu')]
    sys.path.insert(0,str(P.parent/'kmh-flow/evidence/trace'))
    import emit
    trace=OUT/'trace'
    emit.emit(MODEL,trace)
    manifest=load(trace/'manifest.json')
    assert manifest['worker_count']==int(os.environ['WIDTH'])
    assert manifest['events']==load(INPUT/'manifest.json')['events']
    (E/'manifest.json').write_bytes((trace/'manifest.json').read_bytes())
    jobs.extend([('audit',SRC/'audit.cpp','gsim',['-iquote',str(trace)]),('events',trace/'events.cpp','gsim',[])])
    with ThreadPoolExecutor(3)as pool:list(pool.map(compile_one,jobs))
    (E/'common.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,objects={k:sha(OUT/(k+'.o')) for k,*_ in jobs}),indent=1))

def build(hoststage,planstage,original):
    start=time.monotonic();host=X/hoststage;plan=X/planstage
    for k,h in load(P/'evidence'/hoststage/'common.json')['objects'].items():assert sha(host/(k+'.o'))==h
    flags=['-I'+str(plan)];jobs=[('native',SRC/'engine.cpp','gsim',flags),('checked',SRC/'engine.cpp','gsim',flags+['-DIND_AUDIT'])]
    with ThreadPoolExecutor(2)as pool:list(pool.map(compile_one,jobs))
    ld=load(REC/'emu.json'); original_hashes=load(P/'evidence'/original/'objects.json');repl=set()
    for i,arg in enumerate(ld):
        path=Path(arg)
        if path.suffix!='.o':continue
        assert sha(path)==original_hashes[arg]
        if path.stem in ('emu','difftest','gsim'):ld[i]=str(host/path.name);repl.add(path.stem)
    assert len(repl)==3
    manifest=load(P/'evidence'/hoststage/'manifest.json');assert Path(manifest['model_dir'])==MODEL
    wrappers=manifest['wrap_symbols']+load(INPUT/'events.json')+['_Z14difftest_nstepib']
    common=['-pthread','-Wl,--wrap=_ZN7SSimTop7mtStartEv','-Wl,--wrap=_ZN7SSimTop4stepEv']
    for key in ('checked','native'):
        audit=[host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+x for x in wrappers]]if key=='checked'else []
        exe=OUT/key;ld[ld.index('-o')+1]=str(exe)
        run(key+'-link',[ld[0],*common,OUT/(key+'.o'),*audit,*ld[1:]])
    result=dict(seconds=time.monotonic()-start,common=hoststage,plan=planstage,original=original,
                preserved=len(original_hashes)-len(repl),events=[e['name']for e in manifest['events']],
                models={key:sha(OUT/key)for key in ('native','checked')},size={key:(OUT/key).stat().st_size for key in ('native','checked')})
    (E/'built.json').write_text(json.dumps(result,indent=1));print(result)

if __name__=='__main__':
    if sys.argv[1]=='common':common()
    else:build(*sys.argv[1:])
