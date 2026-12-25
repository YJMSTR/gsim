"""Build a dispatch-compatible overlay on one verified Phase image."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,os,re,shlex,subprocess,sys
src=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ['P'])/'trees/phase/experiments/phase'))
from frontend import E,OUT,P,X,read,run,sha,width
from host import sources,link
from fold import prior

def transform(image):
    base=read(prior(image)/'built.json');red=base['reduce'];fold=read(prior(red)/'fold.json')
    assert base['width']==width==fold['width'] and sha(X/red/'prediction')==base['pattern']
    for arm,h in base['images'].items():assert sha(X/image/arm)==h
    units=list(fold['bodies'])
    flags=shlex.split(subprocess.check_output(['llvm-config-23','--cxxflags','--ldflags','--libs','irreader','passes','core'],text=True))
    print('pass',run('compile',['clang++-23',src/'pulse.cpp','-O2','-o','pulse',*flags]),flush=True)
    pool_size=min(8,width)
    def convert(i):
        queue=OUT/f'queue{i}'
        with queue.open('x') as out:
            for unit in units[i::pool_size]:
                path=X/red/(unit+'.bc');assert sha(path)==fold['bodies'][unit]
                print(path,OUT/unit,file=out)
        return run('worker'+str(i),[OUT/'pulse',queue])
    with ThreadPoolExecutor(pool_size) as pool:times=list(pool.map(convert,range(pool_size)))
    cuts=[];files={};size=work=0
    for name in units:
        rows=(OUT/(name+'.cuts')).read_text().splitlines();bc=OUT/(name+'.bc')
        if not rows:bc.symlink_to(X/red/bc.name)
        files[name]=sha(bc)
        for row in rows:
            tag,*rest=row.split();n,ni,no,a,b,k=map(int,rest);size+=(1+a+b)*k*8;work+=n
            cuts.append((name,tag,n,ni,no,a,b,k))
    assert len(cuts)>0
    print('cuts',len(cuts),'IR',work,'table',size,'seconds',times)
    (E/'cuts.json').write_text(json.dumps(dict(image=image,compiled=base,cuts=cuts,bytes=size,ir=work,files=files),indent=1))

def emit(stage,order):
    doc=read(prior(stage)/'cuts.json');base=doc['compiled'];origin=X/doc['image'];plan=base['plan'];out=X/plan
    assert base['width']==width and base==read(prior(doc['image'])/'built.json')
    assert read(prior(plan)/'witness.json')['check']['ok'] and sha(out/'all.bin')==base['needs']
    obs,host,ld,kept=sources();assert kept==base['kept']
    ir=read(prior(base['reduce'])/'fold.json')['ir'];target,=[f for f in read(prior(ir)/'ir.json')['flags'] if f.startswith('-march=')]
    flags=['clang++-23',target,'-O3','-c']
    def build(name):
        bc=X/stage/(name+'.bc');obj=OUT/(name+'.o');assert sha(bc)==doc['files'][name]
        dt=run(name,[*flags,'-ffunction-sections',bc,'-o',obj]);return dict(unit=name,time=dt,size=obj.stat().st_size,digest=sha(obj))
    with ThreadPoolExecutor(min(8,width))as pool:objects=list(pool.map(build,doc['files']))
    print('units',len(objects),'bytes',sum(r['size'] for r in objects),flush=True)
    (E/'objects.json').write_text(json.dumps(objects,indent=1))
    paths=[OUT/(r['unit']+'.o')for r in objects];guard=out/'guards.o'
    assert order in ('lane','flat')
    if order=='lane':
        lanes=read(prior(plan)/'dispatch.json')['lanes']
        guard=OUT/'check.o'
        asm=(out/'guard.S').read_text()
        asm=re.sub(r'^\.p2align 4\n\.globl (phase_check_\d+)$',r'.section .text.\1,"ax",@progbits\n\g<0>',asm,flags=re.M)
        assert asm.count('.section .text.')==read(prior(plan)/'guard.json')['counts']['checked_tasks']
        (OUT/'check.S').write_text(asm);run('guards',['clang-23','-c','check.S','-o',guard])
        with (OUT/'order.ld').open('x') as f:
            print('SECTIONS { .text.pulse : {',file=f)
            for lane in lanes:
                for t,mask in lane:
                    assert mask==1
                    print(f'*(.text.phase_check_{t}) *(.text.phase_body_{t})',file=f)
            print('} }',file=f)
        run('order',['ld','-r','-T','order.ld','-o','packed.o',guard,*paths]);paths=[OUT/'packed.o']
    else:paths.insert(0,guard)
    common=['-Wl,--wrap=_ZN7SSimTop4stepEv','-Wl,--wrap=_ZN7SSimTop7mtStartEv',out/'tables.o',*paths]
    check=obs['wrap_symbols']+read(P/'inputs/events.json')+['_Z14difftest_nstepib']
    observer=[host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+s for s in check]]
    images={}
    for arm in ('native','checked'):
        verifier=OUT/(arm+'-verify.o');audit=arm=='checked'
        run('verify-'+arm,[*flags,src/'verify.cpp',*(['-DIND_AUDIT'] if audit else []),'-o',verifier])
        images[arm]=link(arm,ld,[origin/(arm+'.o'),verifier,*common,*(observer if audit else [])])
    identity=dict(base,images=images,sizes={k:(OUT/k).stat().st_size for k in images},overlay=stage,layout=order)
    print(identity);(E/'built.json').write_text(json.dumps(identity,indent=1))

if __name__=='__main__':
    if len(sys.argv)==2:transform(sys.argv[1])
    else:emit(*sys.argv[1:])
