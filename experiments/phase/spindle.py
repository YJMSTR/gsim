"""Build a synchronous Q→D transfer overlay on a sealed Echo image."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json,sys
from frontend import P,X,OUT,E,width,sha,read,run
from fold import prior,compiler
from host import src,sources,build,link


def partition(items):
    # A line touched by two pieces would cause needless ownership traffic.
    # Never split a field which happens to straddle lines either.
    units=[];end=-1
    for dst,n,literal,arg in sorted(items):
        assert dst>=end and n in (1,2,4,8)
        if not units or dst//64!=(end-1)//64:units.append([])
        end=dst+n;units[-1].append((dst,n,literal,arg))
    def weight(line):return sum(1 if lit else 4 for _,_,lit,_ in line)
    limit=min(16,len(units),max(2,(sum(map(weight,units))+399)//400))
    target=(sum(map(weight,units))+limit-1)//limit
    parts=[[]];load=0
    for line in units:
        if load>=target and len(parts)<limit:parts.append([]);load=0
        parts[-1].extend(line);load+=weight(line)
    assert 1<=len(parts)<=16 and sum(map(len,parts))==len(items)
    return parts


def pieces(sets,total):
    with (OUT/'transfers.inc').open('x')as h,(OUT/'transfers.cpp').open('x')as c:
        print('#include <stdint.h>\n#include <cstring>',file=c)
        print('static_assert(alignof(Model)>=64);',file=h)
        names=['nullptr']*total;sizes=[0]*total;checks=[]
        for site,items in sorted(sets.items()):
            pieces=partition(items);names[site]=f'block{site}';sizes[site]=len(pieces);entries=[]
            for j,part in enumerate(pieces):
                leaf=f'sp_move_{site}_{j}';entries.append(leaf)
                sig=f'extern "C" void {leaf}(void* model)'
                print(sig+';',file=h);print(sig+'{ auto *p=static_cast<unsigned char*>(model);',file=c)
                for dst,n,lit,arg in part:
                    source='&k' if lit else f'p+{arg}'
                    value=f'constexpr uint{n*8}_t k={arg}ULL;' if lit else ''
                    print('{'+value+f'std::memcpy(p+{dst},{source},{n});'+'}',file=c)
                    checks.append((site,dst,n,lit,arg))
                print('}',file=c)
            print('static constexpr Piece '+names[site]+'[]={'+','.join(entries)+'};',file=h)
        print('static constexpr const Piece* groups[N]={'+','.join(names)+'};',file=h)
        print('static constexpr unsigned char parts[N]={'+','.join(map(str,sizes))+'};',file=h)
        print('''#ifdef IND_AUDIT
static void inspect_group(void* model,unsigned site){
    struct Item { unsigned site,dst,n,literal;uint64_t source; };
    static const Item list[]={''',file=h)
        for t,dst,n,lit,arg in checks:print(f'{{{t},{dst},{n},{lit},{arg}ULL}},',file=h)
        print('''};
    auto *p=static_cast<const unsigned char*>(model);
    for(auto &a:list)if(a.site==site){
        auto *src=a.literal ? reinterpret_cast<const unsigned char*>(&a.source) : p+a.source;
        if(std::memcmp(p+a.dst,src,a.n)){
            std::fprintf(stderr,"transfer mismatch site=%u dst=%u\\n",site,a.dst);std::abort();
        }
    }
}
#endif''',file=h)
    return {k:dict(pieces=sizes[k],stores=len(rows),loads=sum(not r[2] for r in rows),bytes=sum(r[1] for r in rows)) for k,rows in sets.items()}


def lower(label):
    echo=read(prior(label+'Gate')/'passed.json')['compiled'];assert echo==read(prior(label+'Build')/'built.json')
    assert read(prior(label+'Audit')/'frame-audit.json')['ok'] and echo['width']==width
    cfg=echo['echo'];tiles=read(prior(cfg['stage'])/'tiles.json');base=tiles['build']
    assert read(prior(base)/'built.json')==tiles['base'] and sha(X/base/'packed.o')==cfg['packed']
    step=echo['overlay'];body=read(prior(step)/'cuts.json')['files'];layout=prior(echo['training'])/'layout.txt'
    assert sum(s.startswith('bank ')for s in layout.read_text().splitlines())==width
    prefix=read(prior(echo['reduce'])/'fold.json')['ir']
    target,=[item for item in read(prior(prefix)/'ir.json')['flags'] if item.startswith('-march=')]
    print('pass',compiler('burst'),flush=True)
    with (OUT/'queue').open('x')as f:
        for unit,digest in body.items():
            bc=X/step/(unit+'.bc');assert sha(bc)==digest;print(bc,OUT/unit,file=f)
    run('select',[OUT/'burst',layout,OUT/'queue']);sets=defaultdict(list);objects=[];changed=[]
    for row in read(prior(base)/'objects.json'):
        unit=row['unit'];file=OUT/(unit+'.burst');obj=X/base/(unit+'.o')
        assert sha(obj)==row['digest']
        if file.stat().st_size:
            for line in file.read_text().splitlines():
                t,dst,n,lit,arg=map(int,line.split());assert lit in (0,1) and 0<=t<echo['tasks']
                sets[t].append((dst,n,lit,arg))
            obj=OUT/obj.name;changed.append(unit)
            run(unit,['clang++-23',target,'-O3','-ffunction-sections','-c',OUT/(unit+'.bc'),'-o',obj])
        objects.append(obj)
    assert sets and len(objects)==len(body)
    stats=pieces(sets,echo['tasks']);print('groups',stats,flush=True)
    run('leaf',['clang++-23',target,'-O3','-std=c++17','-c','transfers.cpp','-o','transfers.o'])
    run('order',['ld','-r','-T',X/base/'order.ld','-o','packed.o',X/base/'check.o',*objects,OUT/'transfers.o'])
    digest={k:sha(OUT/k) for k in ('transfers.inc','packed.o','burst')}
    (E/'selection.json').write_text(json.dumps(dict(source=label,base=base,echo=echo,stats=stats,changed=changed,hashes=digest)))


def assemble(stage,mode):
    assert mode in ('solo','help')
    doc=read(prior(stage)/'selection.json');base=doc['echo'];root=X/stage;plan=X/base['plan']
    for k,digest in doc['hashes'].items():assert sha(root/k)==digest
    assert read(prior(doc['source']+'Gate')/'passed.json')['compiled']==base and base['width']==width
    assert read(prior(base['plan'])/'witness.json')['check']['ok'] and sha(plan/'all.bin')==base['needs']
    obs,host,ld,kept=sources();assert kept==base['kept']
    def make(tag):
        options=['-I'+str(root),'-I'+str(plan)]
        if mode=='help':options.append('-DSPINDLE_PARALLEL')
        if tag=='checked':options.append('-DIND_AUDIT')
        build.compile_one((tag,src/'runtime.cpp','gsim',options))
    with ThreadPoolExecutor(2)as pool:list(pool.map(make,('native','checked')))
    overlay=X/(doc['source']+'Build');cfg=base['echo'];assert sha(overlay/'echo.S')==cfg['source']
    tiles=read(prior(cfg['stage'])/'tiles.json')
    wrappers=['-Wl,--wrap=phase_body_'+k for k,r in tiles['tasks'].items() if r['score']>=cfg['threshold']]
    assert len(wrappers)==cfg['count']
    common=['-Wl,--wrap=_ZN7SSimTop4stepEv','-Wl,--wrap=_ZN7SSimTop7mtStartEv',plan/'tables.o',root/'packed.o',*wrappers]
    checks=obs['wrap_symbols']+read(P/'inputs/events.json')+['_Z14difftest_nstepib']
    audit=[overlay/'echo-audit.o',host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+s for s in checks]]
    images={}
    for arm in ('native','checked'):
        images[arm]=link(arm,ld,[OUT/(arm+'.o'),X/doc['base']/(arm+'-verify.o'),overlay/(arm+'-echo.o'),*common,*(audit if arm=='checked' else [])])
    meta=dict(base,images=images,sizes={k:(OUT/k).stat().st_size for k in images},spindle=dict(stage=stage,mode=mode),echo=dict(cfg,packed=doc['hashes']['packed.o']))
    (E/'built.json').write_text(json.dumps(meta))

if __name__=='__main__':
    if len(sys.argv)==2:lower(sys.argv[1])
    else:assemble(*sys.argv[1:])
