"""Re-link certified native models to a from-reset driver, not a warm checkpoint."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from frontend import X,OUT,E,P,read,sha,width
from fold import prior
from host import sources,src,build


def compile_images(reference,labels):
    obs,host,ld,kept=sources()
    assert len(set(labels))==len(labels) and len(labels)>=2
    audit=P/'trees/laskip/experiments/phase/las_audit.cpp'
    control=read(prior(reference+'Build')/'stride.json')
    assert control['width']==width and control['runtime']==sha(src/'runtime.cpp') and control['observer']==sha(audit)
    frozen=labels[0]
    assert frozen==control['labels'][0] and set(labels[1:]).isdisjoint(control['labels'])
    recipes={frozen:control['recipes'][frozen]};images={frozen:control['images'][frozen]}
    for tag,h in images[frozen].items():assert sha(X/(reference+'Build')/(frozen+'-'+tag))==h
    lines={};drivers={};flags={};originals={}
    # Validate every input against the same native model, width and plan
    # as the authorized short screen. Replay the original linker argument order.
    for label in labels[1:]:
        directory=prior(label+'Build');meta=read(directory/'built.json')
        assert read(prior(label+'Gate')/'passed.json')['compiled']==meta
        assert read(prior(label+'Audit')/'frame-audit.json')['ok']
        assert meta['width']==width and meta['kept']==kept and meta['events']==len(obs['events'])
        check=read(prior(meta['plan'])/'witness.json')['check'];assert check['ok'] and check['physical_lanes']==width
        assert sha(X/meta['plan']/'all.bin')==meta['needs'] and sha(X/meta['reduce']/'prediction')==meta['pattern']
        original=meta
        if 'mosaic' in meta:original=read(prior(meta['mosaic']['source'])/'built.json')
        plan=meta['plan'];includes=[X/plan]
        if original['plan']!=plan:includes.append(X/original['plan'])
        if plan not in drivers:
            drivers[plan]='driver'+str(len(drivers));flags[plan]=['-I'+str(p)for p in includes]
        recipes[label]=meta;images[label]={}
        for arm in ('checked','native'):
            exe=X/(label+'Build')/arm;assert sha(exe)==meta['images'][arm]
            cmd=read(directory/(arm+'-link.cmd.json'));args=cmd['argv']
            assert not cmd['rc'] and args[:2]==[ld[0],'-pthread'] and Path(args[2]).name==arm+'.o'
            assert args[args.index('-o')+1]==str(exe)
            for obj in ld:
                if obj.endswith('.o'):assert obj in args
            if 'echo' in meta:
                packed,=[n for n in args if n.endswith('/packed.o')];assert sha(Path(packed))==meta['echo']['packed']
            args[2]=str(OUT/(drivers[plan]+arm+'.o'))
            if arm=='checked':args[args.index(str(host/'audit.o'))]=str(OUT/'observer.o')
            else:assert not any(a.endswith(('/audit.o','/events.o','/echo-audit.o')) for a in args)
            args[args.index('-o')+1]=str(OUT/(label+'-'+arm))
            lines[label,arm]=args
            for obj in args:
                if obj.endswith('.o') and Path(obj).parent!=OUT and obj not in originals:originals[obj]=sha(Path(obj))
    jobs=[('observer',audit,'gsim',['-iquote',str(host/'trace')])]
    for plan,driver in drivers.items():
        for arm in ('checked','native'):
            opts=flags[plan]+(['-DIND_AUDIT'] if arm=='checked' else [])
            jobs.append((driver+arm,src/'runtime.cpp','gsim',opts))
    with ThreadPoolExecutor(4)as pool:list(pool.map(build.compile_one,jobs))
    for (label,arm),args in lines.items():
        name=label+'-'+arm;build.run(name+'-link',args);images[label][arm]=sha(OUT/name)
    result=dict(width=width,labels=labels,recipes=recipes,images=images,inputs=originals,reference=reference,
                observer=sha(audit),runtime=sha(src/'runtime.cpp'))
    (E/'stride.json').write_text(json.dumps(result,indent=1))
    print('linked',width,labels,flush=True)

if __name__=='__main__':compile_images(sys.argv[1],sys.argv[2:])
