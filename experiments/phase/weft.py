"""Rebuild wide pure values in blocks, keeping the unmodified ABI at each join."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from frontend import P,X,E,OUT,read,sha,width,run
from fold import prior,compiler
from host import sources,src,build


def dispatch(tasks):
    out=[];arms=[]
    for t,(offset,n) in tasks.items():
        out.append(f'extern "C" void stripe_{t}(Byte*,U);')
        arms.append(f'''case {t}:{{
    auto *p=reinterpret_cast<Byte*>(d);
    stripe_{t}(p,gen);
#ifdef IND_AUDIT
    Byte temp[{n}]; memcpy(temp,p+{offset},{n});
    (d->*original[{t}])();
    if(memcmp(temp,p+{offset},{n})){{
        fprintf(stderr,"stripe mismatch task {t} gen %lu\\n",gen);abort();
    }}
#endif
    return true;
}}''')
    out.append('static inline bool run_weft(Model* d,unsigned t,U gen){switch(t){')
    out.extend(arms);out.append('default:return false;}}')
    (OUT/'weft.inc').write_text('\n'.join(out)+'\n')


def wrapper(tasks,blocks):
    code=['''#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using U=uint64_t;
using B=unsigned char;
#ifdef IND_AUDIT
struct alignas(64) Stats {U calls,checks,dirty,cold;};
static Stats stats['''+str(len(tasks))+'''];
#endif''']
    emit=code.append
    proof={}
    for index,(t,(offset,n)) in enumerate(tasks.items()):
        rows=blocks[t];assert 1<=len(rows)<=64
        # Line masks are decomposed by *subscriber*, not by contiguous
        # address range. A shared byte can invalidate multiple stripes.
        lines=defaultdict(lambda:defaultdict(int));cursor=0;ops=0
        for k,(start,length,ir,fields) in enumerate(rows):
            assert start==cursor and 0<length<=n-start;cursor+=length;ops+=ir
            emit(f'extern "C" void weft_{t}_{start}(const B*,B*);')
            for a,size in fields:
                assert size>0 and (a+size<=offset or a>=offset+n)
                for j in range(a,a+size):lines[j&~63][k]|=1<<(j&63)
        assert cursor==n and lines
        # This is worker-local state; a different instance, a different worker
        # or any break in the same-instance generation forces a full rebuild.
        emit(f'''extern "C" void stripe_{t}(B *m,U gen){{
    constexpr U all={(1<<len(rows))-1}ULL;
    U dirty=all; bool first=true;
    B *out=m+{offset};
#ifndef WEFT_EAGER
    struct alignas(64) Cache{{const B *owner; U gen; alignas(64) __m512i key[{len(lines)}];alignas(64) B payload[{n}];}};
    static thread_local Cache c;
    out=c.payload;
    first=c.owner!=m || !gen || c.gen+1!=gen;
    dirty=first?all:0;
    c.gen=gen;c.owner=m;''')
        for i,(base,masks) in enumerate(sorted(lines.items())):
            union=0;permask=defaultdict(int)
            for k,mask in masks.items():union|=mask;permask[mask]|=1<<k
            emit(f'''    {{auto v=_mm512_maskz_loadu_epi8({union}ULL,m+{base});
     U delta=_mm512_cmpneq_epi8_mask(v,c.key[{i}]);
     if(delta){{c.key[{i}]=v;''')
            for mask,sub in permask.items():
                if mask==union:emit(f'        dirty|={sub}ULL;')
                else:emit(f'        if(delta&{mask}ULL)dirty|={sub}ULL;')
            emit('     }}')
        emit('#endif')
        for k,(start,*_) in enumerate(rows):emit(f'    if(dirty&{1<<k}ULL)weft_{t}_{start}(m,out);')
        emit(f'''#ifndef WEFT_EAGER
    memcpy(m+{offset},out,{n});
#endif
#ifdef IND_AUDIT
    auto &s=stats[{index}];++s.calls;s.checks+={len(rows)};s.dirty+=__builtin_popcountll(dirty);s.cold+=first;
#endif
}}''')
        proof[t]=dict(dest=offset,bytes=n,lines=len(lines),groups=len(rows),ir=ops)
    emit('''#ifdef IND_AUDIT
__attribute__((destructor)) static void report(){
    if(!stats[0].calls)return;
    FILE *p=fopen("weft.tsv","wx");if(!p)abort();''')
    for i,t in enumerate(tasks):
        emit(f'    {{const auto &s=stats[{i}];if(fprintf(p,"{t} %lu %lu %lu %lu\\n",s.calls,s.checks,s.dirty,s.cold)<0)abort();}}')
    emit('    if(fclose(p))abort();\n}\n#endif')
    (OUT/'stripe.cpp').write_text('\n'.join(code)+'\n');return proof


def generate(parent,chunk):
    # The residual footprint is a cheap candidate selector only. The actual
    # pass checks the original pre-folding function, not a sampled access map.
    meta=read(prior(parent+'Build')/'built.json');tiles=read(prior(meta['echo']['stage'])/'tiles.json')
    fold=read(prior(meta['reduce'])/'fold.json');ir=read(prior(fold['ir'])/'ir.json')
    assert ir['width']==meta['width']==width
    inputdir=X/fold['ir'];hashes={r['name']:r['ir'] for r in ir['units']}
    limit=int((prior(meta['training'])/'layout.txt').read_text().splitlines()[0].split()[2]);tasks={}
    with (OUT/'jobs').open('x') as job:
        for name,h in read(prior(tiles['mapping'])/'index.json').items():
            path=X/tiles['mapping']/name;assert sha(path)==h and name.startswith('fold-')
            for line in path.read_text().splitlines():
                first,stores=line.split('|');t,n,ind,eff,bad=map(int,first.split(maxsplit=5)[:5])
                if n<1024 or ind or eff or bad or len(stores.split())!=1:continue
                dest,size=map(int,stores.strip().split(':'))
                if size<512 or size>4096 or size%8:continue
                unit=path.stem.removeprefix('fold-');raw=inputdir/(unit+'.bc')
                assert sha(raw)==hashes[unit] and t not in tasks
                print(raw,t,dest,size,limit,file=job);tasks[t]=(dest,size)
    assert tasks
    print('compile',compiler('weft'),flush=True)
    print('split',run('slice',[OUT/'weft','jobs',E/'chunks','splits.bc',chunk]),flush=True)
    blocks=defaultdict(list)
    for row in (E/'chunks').read_text().splitlines():
        if row.startswith('reject '):continue
        t,start,size,ircount,*ptrs=row.split()
        blocks[int(t)].append((int(start),int(size),int(ircount),[tuple(map(int,p.split(':'))) for p in ptrs]))
    assert blocks, 'no pure single-store candidate'
    selected={t:tasks[t] for t in sorted(blocks)};dispatch(selected);proof=wrapper(selected,blocks)
    target,=[f for f in ir['flags'] if f.startswith('-march=')]
    print('slices',proof,run('object',['clang++-23',target,'-O3','-c','splits.bc','-o','splits.o']))
    files=['splits.o','stripe.cpp','weft.inc']
    (E/'lanes.json').write_text(json.dumps(dict(parent=parent,base=meta,chunk=chunk,target=target,tasks=proof,
        files={p:sha(OUT/p) for p in files},source=sha(src/'weft.cpp')),indent=1))


def assemble(queue,base,mode):
    assert mode in ('eager','delta');q=read(prior(queue)/'lanes.json');meta=q['base'];label=q['parent']
    ctrl=prior(base+'Build');sealed=read(ctrl/'stride.json');folder=X/ctrl.name
    assert sealed['width']==width and sealed['recipes'][label]==meta
    gate=read(prior(base+'Gate'+label)/'pass.json');assert gate['audit']['ok'] and gate['spec']['images']==sealed['images']
    assert sha(P/'trees/laskip/experiments/phase/las_audit.cpp')==sealed['observer']
    assert sha(X/meta['plan']/'all.bin')==meta['needs'] and sha(X/meta['reduce']/'prediction')==meta['pattern']
    for f,h in q['files'].items():assert sha(X/queue/f)==h
    for obj,h in sealed['inputs'].items():assert sha(Path(obj))==h
    obs,host,ld,kept=sources();assert kept==meta['kept']
    def compile_one(tag):
        audit=['-DIND_AUDIT'] if tag=='checked' else []
        opts=['-I'+str(X/meta['plan']),'-I'+str(X/queue),*audit]
        build.compile_one((tag,src/'runtime.cpp','gsim',opts))
        opts=['-DWEFT_EAGER'] if mode=='eager' else []
        run(tag+'-kernel',['clang++-23','-O3',q['target'],*audit,*opts,'-c',X/queue/'stripe.cpp','-o',tag+'-kernel.o'])
    with ThreadPoolExecutor(2) as pool:list(pool.map(compile_one,('native','checked')))
    images={}
    for tag,digest in sealed['images'][label].items():
        name=label+'-'+tag;exe=folder/name;assert sha(exe)==digest
        cmd=read(ctrl/(name+'-link.cmd.json'));args=cmd['argv']
        assert not cmd['rc'] and args[:2]==[ld[0],'-pthread'] and Path(args[2]).parent==folder
        assert args[args.index('-o')+1]==str(exe)
        args[2:3]=[str(OUT/(tag+'.o')),str(X/queue/'splits.o'),str(OUT/(tag+'-kernel.o'))]
        args[args.index('-o')+1]=str(OUT/tag)
        build.run(tag+'-link',args);images[tag]=sha(OUT/tag)
    wf=dict(mode=mode,queue=queue,base=base,driver=sha(src/'runtime.cpp'),tasks=q['tasks'])
    meta=dict(meta,images=images,sizes={k:(OUT/k).stat().st_size for k in images},weft=wf)
    print('WEFT',mode,images);(E/'built.json').write_text(json.dumps(meta,indent=1))


def league(base,eager,delta):
    control=prior(base+'Build');sealed=read(control/'stride.json');r,s=sealed['labels'];assert sealed['width']==width
    assert E.name==delta+'Build' and sealed['observer']==sha(P/'trees/laskip/experiments/phase/las_audit.cpp')
    for tag,h in sealed['images'][s].items():
        path=X/control.name/(s+'-'+tag);assert sha(path)==h
        (OUT/path.name).symlink_to(path)
    for tag,mode in ((eager,'eager'),(delta,'delta')):
        root=prior(tag+'Image');meta=read(root/'built.json')
        assert meta==read(prior(tag+'Gate')/'passed.json')['compiled'] and read(prior(tag+'Audit')/'frame-audit.json')['ok']
        wf=meta['weft'];assert wf['base']==base and wf['mode']==mode and wf['driver']==sha(src/'runtime.cpp')
        assert read(prior(wf['queue'])/'lanes.json')['base']==sealed['recipes'][s]
        for k,h in meta['images'].items():
            path=X/root.name/k;assert sha(path)==h
            (OUT/(tag+'-'+k)).symlink_to(path)
        sealed['recipes'][tag]=meta;sealed['images'][tag]=meta['images'];sealed['labels'].append(tag)
    assert sealed['recipes'][eager]['weft']['queue']==sealed['recipes'][delta]['weft']['queue']
    sealed['weft']=sha(src/'runtime.cpp');(E/'stride.json').write_text(json.dumps(sealed,indent=1))
    print('WEFT comparison',sealed['labels'])


def audit(label,parent,stage):
    meta=read(prior(label+'Image')/'built.json');cfg=meta['weft'];short=stage==label+'Gate';records={}
    if short:
        rows=[r['rows'][0] for r in map(json.loads,(prior(stage)/'gate.jsonl').read_text().splitlines()) if r['arm']=='phase']
        orig=[r['rows'][0] for r in map(json.loads,(prior(parent+'Gate')/'gate.jsonl').read_text().splitlines()) if r['arm']=='phase']
    else:
        rows=[json.loads((prior(stage)/'runs.jsonl').read_text())['row']]
        orig=[json.loads((prior(cfg['base']+'Gate'+parent)/'runs.jsonl').read_text())['row']]
    protocol=read(P/'protocol.json')
    assert len(rows)==(len(protocol['apps']) if short else 1)
    for row,other in zip(rows,orig,strict=True):
        path=P/row['folder'];before=P/other['folder']
        begin=protocol['warm'] if short else 0
        frames=row['endpoint']['cycles']-begin+protocol['drain']
        assert row['endpoint']==other['endpoint'] and frames==(1028 if short else 100004)
        stats={}
        for line in (path/'weft.tsv').read_text().splitlines():
            t,*nums=line.split();calls,checks,dirty,cold=map(int,nums);item=cfg['tasks'][t]
            assert t not in stats and calls==frames and checks==frames*item['groups']
            assert 0<cold<=calls and cold*item['groups']<=dirty<=checks
            if cfg['mode']=='eager':assert dirty==checks and cold==calls
            else:assert cold==1
            stats[t]=dict(calls=calls,blocks=checks,changed=dirty,reused=checks-dirty)
        assert stats.keys()==cfg['tasks'].keys()
        def hits(folder):return dict(x.split()for x in (folder/'reuse.tsv').read_text().splitlines())
        old=hits(before);new=hits(path)
        assert new=={t:v for t,v in old.items() if t not in stats}
        records[row['folder']]=stats;print('STRIPE',stage,row['folder'],stats)
    (E/'exact.json').write_text(json.dumps(records,indent=1))


if __name__=='__main__':
    {'generate':generate,'assemble':assemble,'league':league,'audit':audit}[sys.argv[1]](*sys.argv[2:])
