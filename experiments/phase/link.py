from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from frontend import X,P,E,OUT,width,read,sha
from host import build,src,sources,link
from fold import prior

def program(plan,backend):
    data=read(prior(plan)/'guard.json');code=read(prior(backend)/'code.json')
    assert data['width']==width and code['stage']==data['reduce']
    reduction=code['stage'];fold=read(prior(reduction)/'fold.json')
    assert read(prior(plan)/'witness.json')['check']['ok']
    obs,host,ld,kept=sources();out=X/plan
    objects=[]
    for row in code['units']:
        obj=X/backend/(row['name']+'.o');assert sha(obj)==row['sha256'];objects.append(obj)
    assert [r['name'] for r in code['units']]==list(fold['bodies'])
    args=['-I'+str(out)]
    def compile_one(tag):
        build.compile_one((tag,src/'runtime.cpp','gsim',args+(['-DIND_AUDIT'] if tag=='checked' else [])))
    with ThreadPoolExecutor(2)as pool:list(pool.map(compile_one,['native','checked']))
    common=['-Wl,--wrap=_ZN7SSimTop4stepEv','-Wl,--wrap=_ZN7SSimTop7mtStartEv',out/'guards.o',out/'tables.o',*objects]
    check=obs['wrap_symbols']+read(P/'inputs/events.json')+['_Z14difftest_nstepib']
    observer=[host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+s for s in check]]
    images={}
    for arm in ('native','checked'):
        images[arm]=link(arm,ld,[OUT/(arm+'.o'),*common,*(observer if arm=='checked' else [])])
    identity=dict(plan=plan,backend=backend,reduce=reduction,width=width,images=images,
                  training=fold['training'],kept=kept,events=len(obs['events']),tasks=len(data['tasks']),
                  sizes={k:(OUT/k).stat().st_size for k in images},needs=sha(out/'all.bin'),pattern=fold['prediction'])
    print(identity);(E/'built.json').write_text(json.dumps(identity,indent=1))

if __name__=='__main__':program(*sys.argv[1:])
