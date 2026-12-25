"""Factor the state publication and guard policy on a fixed, proven schedule."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from frontend import P,E,X,OUT,width,read,sha
from fold import prior
from host import src,build,sources
sys.path.insert(0,str(P/'STRIDE'))
from check_events import verify_gate


def certified(label):
    root=prior(label+'Image');meta=read(root/'built.json')
    assert read(prior(label+'Gate')/'passed.json')['compiled']==meta and read(prior(label+'Audit')/'frame-audit.json')['ok']
    assert read(prior(label+'Gate'+label)/'pass.json')['audit']['ok'] and meta['width']==width
    for tag,h in meta['images'].items():assert sha(X/root.name/tag)==h
    return meta


def image(base,commit,policy):
    meta=certified(base);wave=certified(commit);choice=certified(policy) if policy!='-' else None
    assert read(prior(base+'Image')/'witness.json')['check']['ok'] and wave['cambium']['variant']=='wave'
    assert read(prior(base+'Build')/'stride.json')['recipes'][base]==meta
    plan=meta['fender']['plan'];queue=wave['cambium']['queue'];state=read(prior(queue)/'state.json')
    for arm in (wave,choice) if choice else (wave,):
        assert arm['plan']==plan and all(arm[k]==meta[k] for k in ('needs','pattern','reduce','relay','echo','events','tasks'))
    assert sha(X/plan/'all.bin')==meta['needs']==sha(X/meta['plan']/'all.bin')
    for name,h in state['files'].items():assert sha(X/queue/name)==h
    includes=[X/meta['plan'],X/plan,X/meta['weft']['queue'],X/queue]
    if choice:
        cfg=choice['braid'];assert cfg['mode']=='select' and choice['weft']==meta['weft']
        assert cfg['dense']==read(prior(policy+'Image')/'decision.json')['accepted']
        assert sha(X/(policy+'Image')/'policy.inc')==cfg['policy']
        includes.append(X/(policy+'Image'))
        driver=P/'trees/braid/experiments/phase/runtime.cpp';assert sha(driver)==cfg['driver']
    else:
        driver=src/'runtime.cpp';assert sha(driver)==meta['weft']['driver']
    # All drivers use the exact same ABI and update site; leave serial,
    # warm reset and dense control paths untouched, including their symbols.
    text=driver.read_text();anchor='#include "weft.inc"';site='(d->*update[w])();'
    assert text.count(anchor)==text.count(site)==1
    impl=OUT/'driver.cpp'
    impl.write_text(text.replace(anchor,anchor+'\n#include "cambium.inc"').replace(site,'bank_step[w](d);'))
    obs,host,ld,kept=sources();assert kept==meta['kept']
    def compile_one(tag):
        flags=['-I'+str(d) for d in includes]+(['-DIND_AUDIT'] if tag=='checked' else [])
        build.compile_one((tag,impl,'gsim',flags))
    with ThreadPoolExecutor(2) as pool:list(pool.map(compile_one,meta['images']))
    images={};objects={}
    for tag,h in meta['images'].items():
        parent=prior(base+'Image');cmd=read(parent/(tag+'-link.cmd.json'));args=cmd['argv']
        assert not cmd['rc'] and args[args.index('-o')+1]==str(X/parent.name/tag)
        prev=str(X/parent.name/(tag+'.o'));assert args.count(prev)==1
        pos=args.index(prev);new=str(OUT/(tag+'.o'))
        bank=str(X/(commit+'Image')/(tag+'-bank.o'));banks=str(X/queue/'banks.o')
        original=read(prior(commit+'Image')/(tag+'-link.cmd.json'))['argv'];assert original[3:5]==[banks,bank]
        args[pos:pos+1]=[new,banks,bank];args[args.index('-o')+1]=str(OUT/tag)
        for o in args:
            if o.endswith('.o') and o not in objects:objects[o]=sha(Path(o))
        build.run(tag+'-link',args);images[tag]=sha(OUT/tag)
    data=dict(meta,loom=dict(base=base,commit=commit,policy=policy,driver=sha(impl)),images=images,
              sizes={k:(OUT/k).stat().st_size for k in images},cambium=wave['cambium'])
    if choice:data['braid']=choice['braid']
    (E/'objects.json').write_text(json.dumps(objects));(E/'built.json').write_text(json.dumps(data,indent=1))
    print('LOOM',data['loom'],images)


def gate(label,key):
    item=read(prior(label+'Image')/'built.json');cfg=item['loom'];short=key==label+'Gate'
    def rows(stage):
        if short:
            return {d['case']:d['rows'][0] for d in map(json.loads,(prior(stage)/'gate.jsonl').read_text().splitlines()) if d['arm']=='phase'}
        a=prior(stage);rec=read(a/'pass.json');verify_gate(a,rec['spec'],rec['reference'],width,rec['arm'],read(prior(rec['spec']['build'])/'stride.json')['recipes'])
        return {'coremark':json.loads((a/'runs.jsonl').read_text())['row']}
    def control(a):return rows(a+'Gate' if short else a+'Gate'+a)
    current=rows(key);old=control(cfg['base']);banks=control(cfg['commit'])
    pick=control(cfg['policy']) if cfg['policy']!='-' else old
    assert current.keys()==old.keys()==banks.keys()==pick.keys() and len(current)==(2 if short else 1)
    output={}
    for case,row in current.items():
        target=P/row['folder'];before=P/old[case]['folder'];policy=P/pick[case]['folder']
        assert row['endpoint']==old[case]['endpoint'] and row['endpoint']['checks']==row['endpoint']['packets']>0
        for stream in ('state.bin','ordered.bin','nstep.bin','weft.tsv','iq.tsv'):
            assert sha(target/stream)==sha(before/stream),(case,stream)
        assert sha(target/'banks.tsv')==sha(P/banks[case]['folder']/'banks.tsv')
        assert sha(target/'reuse.tsv')==sha(policy/'reuse.tsv')
        output[case]={n:sha(target/n) for n in ('state.bin','ordered.bin','nstep.bin','iq.tsv','weft.tsv','banks.tsv','reuse.tsv')}
    (E/'equal.json').write_text(json.dumps(output,indent=1));print('EQUAL',key,list(output))


def league(source,first,last):
    doc=read(prior(source+'Build')/'stride.json');r,_,_,base=doc['labels'];assert base==source and E.name==last+'Build'
    images={r:doc['images'][r],base:doc['images'][base]};recipes={r:doc['recipes'][r],base:doc['recipes'][base]}
    for name in (first,last):
        folder=prior(name+'Image');meta=read(folder/'built.json');cfg=meta['loom']
        assert cfg['base']==base and (cfg['policy']=='-')==(name==first)
        assert read(prior(name+'Gate')/'passed.json')['compiled']==meta and read(prior(name+'Check')/'equal.json')
        assert read(prior(name+'Audit')/'frame-audit.json')['ok'] and read(prior(name+'Shadow')/'echo.json')
        images[name]=meta['images'];recipes[name]=meta
        for o,h in read(folder/'objects.json').items():assert sha(Path(o))==h and doc['inputs'].setdefault(o,h)==h
    assert recipes[first]['cambium']==recipes[last]['cambium']
    for arm in (base,first,last):
        for tag,h in images[arm].items():
            path=X/(arm+'Image')/tag;assert sha(path)==h;(OUT/(arm+'-'+tag)).symlink_to(path)
    doc.update(images=images,recipes=recipes,labels=list(images),loom=source)
    (E/'stride.json').write_text(json.dumps(doc,indent=1));print('LOOM',doc['labels'])


if __name__=='__main__':{'image':image,'gate':gate,'league':league}[sys.argv[1]](*sys.argv[2:])
