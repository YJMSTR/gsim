"""Recompile only the original state functions, substituting the bank copy site."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,mmap,re,sys
from frontend import E,OUT,X,P,model,commands,width,read,sha
from fold import prior
from host import build,src,sources
sys.path.insert(0,str(P/'trees/engine/scripts/flow'))
from graph import body_end


def generate(label):
    base=read(prior(label+'Build')/'built.json');fold=read(prior(base['reduce'])/'fold.json')
    ir=read(prior(fold['ir'])/'ir.json');cls=ir['model'];assert width==base['width']==ir['width']
    banks=[tuple(map(int,x.split()[1:])) for x in (prior(base['training'])/'layout.txt').read_text().splitlines() if x.startswith('bank ')]
    assert len(banks)==width and all(q+n<=d and n>0 for q,d,n in banks)
    obs,_,_,_=sources();assert len(obs['banks'])==width
    marker=re.compile(rb'^void '+re.escape(cls.encode())+rb'::(mtUpdateStateW(\d+)(?:_c\d+)?)\(\) \{\n',re.M)
    sources_by_worker=[[] for _ in banks];mapping={};copies=[0]*width;kinds=[None]*width;hashes={};flags=None
    for unit in ir['units']:
        name=unit['name'];cpp=model/(name+'.cpp')
        with cpp.open('rb') as stream,mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as data:
            if data.find(b'::mtUpdateStateW')<0:continue
            assert sha(cpp)==unit['source'];hashes[name]=unit['source']
            cmd=read(commands/(name+'.o.json'));assert cmd[1]==str(cpp) and cmd[-3:-1]==['-c','-o']
            argv=[cmd[0],*cmd[2:-3],'-I'+str(model)];assert flags is None or flags==argv;flags=argv
            for m in marker.finditer(data):
                key=m[1].decode();w=int(m[2])
                # Unindented braces can also close an inner memory-write loop.
                stop=data.find(b'\nvoid ',m.end())
                block=data[m.start():None if stop<0 else stop]
                end=body_end(block,m.end()-m.start()-1)
                text=block[:end+2].decode()
                sym=f'_ZN{len(cls)}{cls}{len(key)}{key}Ev';assert sym not in mapping
                mapping[sym]='cambium_'+key
                q=obs['banks'][w]['src_name'];d=obs['banks'][w]['name']
                # Existing cone-commit calls are equivalent only when all dirty
                # tracking is inactive. Never remove a real bitmap publication.
                forms={'memcpy':f'memcpy(&{q}, &{d}, sizeof({q}));',
                       'cone':f'mtConeCommitBlock(&{q}, &{d}, (unsigned)sizeof({q}), nullptr, 0u, 0);'}
                for kind,old in forms.items():
                    if old in text:
                        copies[w]+=text.count(old);kinds[w]=kind
                        text=text.replace(old,f'commit_bank(&{q}, &{d}, sizeof({q}), {w});')
                sources_by_worker[w].append(text)
    assert copies==[1]*width,copies
    symbols=set(mapping.values());roots=[f'cambium_mtUpdateStateW{w}' for w in range(width)]
    assert set(roots)<=symbols
    with (OUT/'cambium.inc').open('x') as output:
        for root in roots:print(f'extern "C" void {root}(Model*);',file=output)
        print('constexpr Body bank_step[W]={'+','.join(roots)+'};',file=output)
    (OUT/'symbols').write_text(''.join(f'{a} {b}\n' for a,b in mapping.items()))
    header=model/(cls[1:]+'.h');assert header.name=='SimTop.h'
    def compile_unit(i):
        text=''.join(x+'\n' for group in sources_by_worker[i::nfiles] for x in group)
        unit=OUT/f'state{i}.cpp'
        unit.write_text('#include "SimTop.h"\nextern "C" void commit_bank(void*,const void*,size_t,unsigned);\n'+text)
        build.run('state'+str(i),[*flags,'-c',unit,'-o',OUT/f'state{i}.o'])
        return sha(unit)
    nfiles=min(width,6)
    with ThreadPoolExecutor(nfiles) as pool:units=list(pool.map(compile_unit,range(nfiles)))
    build.run('join',['ld','-r','-o','raw.o',*[f'state{i}.o' for i in range(nfiles)]])
    build.run('private',['objcopy','--redefine-syms=symbols','raw.o','banks.o'])
    target,=[x for x in flags if x.startswith('-march=')]
    evidence=dict(label=label,base=base,banks=banks,target=target,source=hashes,units=units,copies=copies,kinds=kinds,
                  files={k:sha(OUT/k) for k in ('cambium.inc','banks.o','symbols')},kernel=sha(src/'commit_bank.cpp'))
    (E/'state.json').write_text(json.dumps(evidence,indent=1))
    print('BANKS',width,len(mapping),sum(n for q,d,n in banks),len(hashes))


def image(queue,group,variant):
    assert variant in ('bulk','wave')
    data=read(prior(queue)/'state.json');base=data['base'];label=data['label'];frozen=prior(group+'Build');origin=X/frozen.name
    cert=read(frozen/'stride.json');assert cert['width']==width and cert['recipes'][label]==base
    proof=read(prior(group+'Gate'+label)/'pass.json');assert proof['spec']['images']==cert['images'] and proof['audit']['ok']
    assert sha(src/'commit_bank.cpp')==data['kernel'] and sha(X/base['plan']/'all.bin')==base['needs']
    assert cert['observer']==sha(P/'trees/laskip/experiments/phase/las_audit.cpp')
    assert sha(X/base['reduce']/'prediction')==base['pattern'] and read(prior(base['plan'])/'witness.json')['check']['ok']
    for obj,h in cert['inputs'].items():assert sha(Path(obj))==h
    for name,h in data['files'].items():assert sha(X/queue/name)==h
    _,_,ld,kept=sources();assert kept==base['kept']
    def compile_one(tag):
        debug=['-DIND_AUDIT'] if tag=='checked' else []
        build.compile_one((tag,src/'runtime.cpp','gsim',['-I'+str(X/base['plan']),'-I'+str(X/queue),*debug]))
        opts=['-DBULK'] if variant=='bulk' else []
        build.run('copy-'+tag,['clang++-23',data['target'],'-O3','-c',src/'commit_bank.cpp',*debug,*opts,
                               '-DBANKS='+str(width),'-o',tag+'-bank.o'])
    with ThreadPoolExecutor(2) as pool:list(pool.map(compile_one,('native','checked')))
    images={}
    for tag,digest in cert['images'][label].items():
        name=label+'-'+tag;exe=origin/name;assert sha(exe)==digest
        cmd=read(frozen/(name+'-link.cmd.json'));args=cmd['argv']
        assert not cmd['rc'] and args[:2]==[ld[0],'-pthread'] and Path(args[2]).parent==origin
        assert args[args.index('-o')+1]==str(exe)
        args[2:3]=[str(OUT/(tag+'.o')),str(X/queue/'banks.o'),str(OUT/(tag+'-bank.o'))]
        args[args.index('-o')+1]=str(OUT/tag)
        build.run(tag+'-link',args);images[tag]=sha(OUT/tag)
    cfg=dict(variant=variant,queue=queue,control=group,driver=sha(src/'runtime.cpp'))
    meta=dict(base,images=images,sizes={tag:(OUT/tag).stat().st_size for tag in images},cambium=cfg)
    (E/'built.json').write_text(json.dumps(meta,indent=1));print('CAMBIUM',variant,images)


def review(label,gate):
    data=read(prior(label+'Image')/'built.json');cfg=data['cambium'];rows=[];short=gate==label+'Gate'
    plan=read(prior(cfg['queue'])/'state.json');parent=plan['label'];result={}
    if short:
        assert read(prior(label+'Audit')/'frame-audit.json')['ok']
        assert read(prior(label+'Shadow')/'echo.json')==read(prior(parent+'Shadow')/'echo.json')
        rows=[r['rows'][0] for r in map(json.loads,(prior(gate)/'gate.jsonl').read_text().splitlines()) if r['arm']=='phase']
    else:
        assert read(prior(gate)/'pass.json')['audit']['ok']
        rows=[json.loads((prior(gate)/'runs.jsonl').read_text())['row']]
        prev=json.loads((prior(cfg['control']+'Gate'+parent)/'runs.jsonl').read_text())['row']
        assert (P/prev['folder']/'reuse.tsv').read_bytes()==(P/rows[0]['folder']/'reuse.tsv').read_bytes()
    assert len(rows)==(2 if short else 1)
    for row in rows:
        records=(P/row['folder']/'banks.tsv').read_text().splitlines();assert len(records)==width
        changed=total=clean=0
        for i,(line,(q,d,n)) in enumerate(zip(records,plan['banks'],strict=True)):
            w,cycles,bytes_,stored,skips=map(int,line.split())
            assert w==i and cycles==(1028 if short else 100004) and bytes_==cycles*n and 0<=stored<=bytes_
            if cfg['variant']=='bulk':assert stored==bytes_ and not skips
            else:assert skips*256<=bytes_-stored
            changed+=stored;total+=bytes_;clean+=skips
        result[row['folder']]=dict(stored=changed,bytes=total,clean_groups=clean)
        print('SAVED',gate,row['folder'],1-changed/total,'bytes',total-changed)
    (E/'copies.json').write_text(json.dumps(result,indent=1))


def league(group,bulk,wave):
    ctrl=prior(group+'Build');sealed=read(ctrl/'stride.json');r,s=sealed['labels'];assert sealed['width']==width
    assert E.name==wave+'Build' and sealed['observer']==sha(P/'trees/laskip/experiments/phase/las_audit.cpp')
    for tag,h in sealed['images'][s].items():
        path=X/ctrl.name/(s+'-'+tag);assert sha(path)==h
        (OUT/path.name).symlink_to(path)
    for tag,mode in ((bulk,'bulk'),(wave,'wave')):
        root=prior(tag+'Image');meta=read(root/'built.json');assert read(prior(tag+'Check')/'copies.json')
        assert meta==read(prior(tag+'Gate')/'passed.json')['compiled']
        cfg=meta['cambium'];assert cfg['control']==group and cfg['variant']==mode and cfg['driver']==sha(src/'runtime.cpp')
        assert read(prior(cfg['queue'])/'state.json')['base']==sealed['recipes'][s]
        for arm,h in meta['images'].items():
            path=X/root.name/arm;assert sha(path)==h
            (OUT/(tag+'-'+arm)).symlink_to(path)
        sealed['recipes'][tag]=meta;sealed['images'][tag]=meta['images'];sealed['labels'].append(tag)
    assert sealed['recipes'][bulk]['cambium']['queue']==sealed['recipes'][wave]['cambium']['queue']
    sealed['cambium']=sha(src/'runtime.cpp');(E/'stride.json').write_text(json.dumps(sealed,indent=1))
    print('CAMBIUM comparison',sealed['labels'])


if __name__=='__main__':{'generate':generate,'image':image,'review':review,'league':league}[sys.argv[1]](*sys.argv[2:])
