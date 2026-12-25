"""Build a dispatch-compatible overlay on one verified Phase image."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,shlex,subprocess,sys
src=Path(__file__).resolve().parent
from frontend import E,OUT,P,X,read,run,sha,width
from host import sources,link
from fold import prior

def transform(image):
    base=read(prior(image)/'built.json');red=base['reduce'];fold=read(prior(red)/'fold.json')
    assert base['width']==width==fold['width'] and sha(X/red/'prediction')==base['pattern']
    for arm,h in base['images'].items():assert sha(X/image/arm)==h
    stage=base['overlay']
    parent=read(prior(stage)/'cuts.json')
    inputs=parent['files']
    units=list(inputs)
    assert set(units)==set(fold['bodies'])
    flags=shlex.split(subprocess.check_output(['llvm-config-23','--cxxflags','--ldflags','--libs','irreader','passes','core'],text=True))
    print('pass',run('compile',['clang++-23',src/'pulse.cpp','-O2','-o','pulse',*flags]),flush=True)
    pool_size=min(8,width)
    def convert(i):
        queue=OUT/f'queue{i}'
        with queue.open('x') as out:
            for unit in units[i::pool_size]:
                path=X/stage/(unit+'.bc');assert sha(path)==inputs[unit]
                print(path,OUT/unit,file=out)
        return run('worker'+str(i),[OUT/'pulse',queue])
    with ThreadPoolExecutor(pool_size) as pool:times=list(pool.map(convert,range(pool_size)))
    cuts=[];files={};size=work=0
    for name in units:
        rows=(OUT/(name+'.cuts')).read_text().splitlines();bc=OUT/(name+'.bc')
        if not rows:bc.symlink_to(X/stage/bc.name)
        files[name]=sha(bc)
        for row in rows:
            tag,*rest=row.split();n,ni,no,a,b,k=map(int,rest);size+=(1+a+b)*k*8;work+=n
            cuts.append((name,tag,n,ni,no,a,b,k))
    assert len(cuts)>0
    print('cuts',len(cuts),'IR',work,'table',size,'seconds',times)
    (E/'cuts.json').write_text(json.dumps(dict(image=image,compiled=base,cuts=cuts,bytes=size,ir=work,files=files,upstream=stage),indent=1))

def emit(stage,reference):
    doc=read(prior(stage)/'cuts.json');base=doc['compiled'];plan=base['plan'];out=X/plan
    assert base['width']==width and base==read(prior(doc['image'])/'built.json')
    assert read(prior(plan)/'witness.json')['check']['ok'] and sha(out/'all.bin')==base['needs']
    obs,host,ld,kept=sources();assert kept==base['kept']
    ir=read(prior(base['reduce'])/'fold.json')['ir'];target,=[f for f in read(prior(ir)/'ir.json')['flags'] if f.startswith('-march=')]
    flags=['clang++-23',target,'-O3','-c']
    parent=read(prior(doc['upstream'])/'cuts.json')
    reuse={r['unit']:r for r in read(prior(doc['image'])/'objects.json')}
    origin=X/parent['image']
    echo=read(prior(reference+'Build')/'built.json')
    assert read(prior(reference+'Gate')/'passed.json')['compiled']==echo
    assert read(prior(reference+'Audit')/'frame-audit.json')['ok']
    cfg=echo['echo'];overlay=X/(reference+'Build')
    tiles=read(prior(cfg['stage'])/'tiles.json');assert tiles['base']==base and tiles['build']==doc['image']
    assert cfg['packed']==sha(X/doc['image']/'packed.o') and cfg['source']==sha(overlay/'echo.S')
    wrappers=['-Wl,--wrap=phase_body_'+k for k,r in tiles['tasks'].items() if r['score']>=cfg['threshold']]
    assert len(wrappers)==cfg['count'] and base['layout']=='lane'
    def build(name):
        bc=X/stage/(name+'.bc');obj=OUT/(name+'.o');assert sha(bc)==doc['files'][name]
        if name in reuse and doc['files'][name]==parent['files'][name]:
            path=X/doc['image']/obj.name
            assert sha(path)==reuse[name]['digest']
            obj.symlink_to(path)
            return dict(reuse[name],time=0,reused=True)
        dt=run(name,[*flags,'-ffunction-sections',bc,'-o',obj]);return dict(unit=name,time=dt,size=obj.stat().st_size,digest=sha(obj))
    with ThreadPoolExecutor(min(8,width))as pool:objects=list(pool.map(build,doc['files']))
    print('units',len(objects),'bytes',sum(r['size'] for r in objects),flush=True)
    (E/'objects.json').write_text(json.dumps(objects,indent=1))
    # Reuse the identical linker script, guard and Echo qualification set.
    previous=X/doc['image']
    paths=[OUT/(r['unit']+'.o')for r in objects]
    run('order',['ld','-r','-T',previous/'order.ld','-o','packed.o',previous/'check.o',*paths])
    common=['-Wl,--wrap=_ZN7SSimTop4stepEv','-Wl,--wrap=_ZN7SSimTop7mtStartEv',out/'tables.o',OUT/'packed.o',*wrappers]
    check=obs['wrap_symbols']+read(P/'inputs/events.json')+['_Z14difftest_nstepib']
    observer=[overlay/'echo-audit.o',host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+s for s in check]]
    images={}
    for arm in ('native','checked'):
        verifier=OUT/(arm+'-verify.o');audit=arm=='checked'
        run('verify-'+arm,[*flags,src/'verify.cpp',*(['-DIND_AUDIT'] if audit else []),'-o',verifier])
        images[arm]=link(arm,ld,[origin/(arm+'.o'),verifier,overlay/(arm+'-echo.o'),*common,*(observer if audit else [])])
    identity=dict(echo,images=images,sizes={k:(OUT/k).stat().st_size for k in images},arc=stage,parent=reference,
                  echo=dict(cfg,packed=sha(OUT/'packed.o')),
                  reused=sum(bool(r.get('reused')) for r in objects))
    print(identity);(E/'built.json').write_text(json.dumps(identity,indent=1))

if __name__=='__main__':
    if len(sys.argv)==2:transform(sys.argv[1])
    else:emit(*sys.argv[1:])
