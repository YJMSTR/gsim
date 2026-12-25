"""Offline candidate construction; all inferred constants are assumptions, not facts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json, os, shlex, subprocess, sys
from pathlib import Path
from frontend import P, X, E, OUT, width, model, read, run, sha
src=Path(__file__).resolve().parent

def prior(name):
    d=P/'evidence'/name
    p=read(d/'post.json'); assert not (p['rc'] or p['reason'] or p['swap'] or p['events']['oom'])
    return d

def compiler(name):
    flags=shlex.split(subprocess.check_output(['llvm-config-23','--cxxflags','--ldflags','--libs','irreader','passes','core'],text=True))
    return run('compile-'+name,['clang++-23',src/(name+'.cpp'),'-o',OUT/name,'-O2',*flags])

def profile(train):
    ev=prior(train)
    ones=zeros=0
    spec=read(P/'protocol.json')
    second=read(ev/'calibration.json')['early']
    first=read(prior(second)/'calibration.json')['early']
    layout=(ev/'layout.txt').read_bytes()
    assert len({first,second,train})==3
    end=int(layout.splitlines()[0].split()[2]); summary=[]
    for factor,stage in ((1,first),(2,second),(8,train)):
        assert layout==(prior(stage)/'layout.txt').read_bytes()
        for name in spec['apps']:
            desc=read(prior(stage)/(name+'.json')); assert desc['width']==width
            assert int(desc['argv'][-1])+spec['drain']==factor*spec['warm']
            assert int(desc['stats'][1])==end and int(desc['stats'][2])==8192
            expected_stop=spec['reset']+factor*spec['warm']
            assert int(desc['env']['PH_STOP'])==expected_stop and int(desc['env']['PH_FIRST'])==expected_stop-8192
            bits=X/stage/name/'changes.bin'
            assert sha(bits)==desc['changes'] and bits.stat().st_size==2*end
            with bits.open('rb')as f:
                ones |= int.from_bytes(f.read(end),'little'); zeros |= int.from_bytes(f.read(end),'little')
        summary.append(dict(stage=stage,stable_bits=(ones^zeros).bit_count(),observed=(ones|zeros).bit_count()))
    assert all(a['observed']==b['observed'] and a['stable_bits']>=b['stable_bits']
               for a,b in zip(summary,summary[1:]))
    (E/'intersection.json').write_text(json.dumps(summary,indent=1))
    print('assumptions',summary,flush=True)
    # Unobserved arrays have neither a zero nor a one; neither is a candidate.
    mask=ones^zeros
    with (OUT/'prediction').open('xb')as f:
        f.write((ones&mask).to_bytes(end,'little'));f.write(mask.to_bytes(end,'little'))
    return sha(OUT/'prediction')

def fold(ir,train,cache_stage=None):
    raw=read(prior(ir)/'ir.json'); meta=read(model/'flow.json')
    assert raw['width']==width and raw['profile']==sha(model/'flow.json')
    print('compiler',compiler('reduce'),flush=True)
    signature=profile(train)
    workers=min(10,width)
    # Optional cache of separately verified units. Its manifest binds the input
    # digest, assumptions and both outputs. No stage timings are imported.
    cache=read(prior(cache_stage)/'units.json') if cache_stage else {}
    if cache: assert cache['prediction']==signature and cache['source']==sha(src/'reduce.cpp')
    units=sorted(raw['units'],key=lambda u:(u['name'] in cache.get('units',{}),-u['seconds']))
    def translate(i):
        queue=OUT/('queue'+str(i))
        with queue.open('x') as f:
            for u in units[i::workers]:
                name=u['name']; bc=X/ir/(name+'.bc')
                assert sha(bc)==u['ir']
                if cache and name in cache['units']:
                    unit=cache['units'][name];assert unit['ir']==u['ir']
                    for ext in ('.bc','.map'):
                        path=X/cache['stage']/(name+ext)
                        assert sha(path)==unit[ext]
                        (OUT/path.name).symlink_to(path)
                else:
                    print(bc,OUT/name,file=f)
        return run('reduce'+str(i),[OUT/'reduce',OUT/'prediction',queue])
    with ThreadPoolExecutor(workers)as pool: times=list(pool.map(translate,range(workers)))
    reasons=Counter();weight=Counter(); stats=Counter();seen=set();bodies={}
    for u in raw['units']:
        name=u['name']; path=OUT/(name+'.bc')
        if path.is_file():bodies[name]=sha(path)
        with (OUT/(name+'.map')).open()as f:
            for line in f:
                if line[0] not in 'TA':continue
                what,ts,*parts=line.split(); t=int(ts)
                if what=='T':
                    assert t not in seen;seen.add(t); reason=parts.pop()
                    reasons[reason]+=1;weight[reason]+=meta['work'][t]
                    before,loads,writes,removed=map(int,parts)
                    stats.update(dict(before=before,loads=loads,writes=writes,removed=removed))
                    if reason!='ok':stats['original']+=before
                else:
                    after,reads,outs,sure,constants=map(int,parts)
                    stats.update(dict(residual=after,reads=reads,outs=outs,sure=sure,constants=constants))
    assert seen==set(range(raw['count']))
    doc=dict(width=width,ir=ir,training=train,prediction=signature,counts=reasons,work=weight,stats=stats,workers=times,
             cache=cache_stage,reused=len(cache.get('units',{})))
    print(doc,flush=True)
    (E/'fold.json').write_text(json.dumps(dict(doc,bodies=bodies),indent=1))

if __name__=='__main__':fold(*sys.argv[1:])
