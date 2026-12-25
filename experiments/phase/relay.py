"""Specialize disjoint Q-to-D groups without moving any synchronization."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from frontend import P,E,X,OUT,width,read,run,sha
from fold import prior
from host import sources,link


def batches(moves):
    # Do not cross a hole or tear an unaligned field. A chunk may span two
    # cache lines only if a single original field already did so.
    out=[];end=-1
    for dst,n,const,arg in sorted(moves):
        assert dst>=end and n in (1,2,4,8) and const in (0,1)
        if not out or dst!=end or out[-1][0][0]//64!=(dst+n-1)//64:
            out.append([])
        out[-1].append((dst,n,const,arg));end=dst+n
    return out


def emit(rows,where):
    stats=Counter()
    with where.open('x') as c:
        def put(s):print(s,file=c)
        put('''#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <atomic>
using B=unsigned char;
#ifdef IND_AUDIT
static std::atomic<unsigned long> calls{},bytes{},same{};
__attribute__((destructor)) static void result(){
    if(calls.load()) std::fprintf(stderr,"relay calls %lu bytes %lu same %lu\\n",calls.load(),bytes.load(),same.load());
}
#endif
template<unsigned N> static inline __attribute__((always_inline)) void commit(B* d,const B* x){
#ifdef RELAY_COMPARE
    if(__builtin_expect(!std::memcmp(d,x,N),1)){
#ifdef IND_AUDIT
        same.fetch_add(N,std::memory_order_relaxed);
#endif
        return;
    }
#endif
    std::memcpy(d,x,N);
}
extern "C" void spindle_group(void* model,unsigned site){
    auto* p=static_cast<B*>(model);
#ifdef IND_AUDIT
    calls.fetch_add(1,std::memory_order_relaxed);
#endif
    switch(site){''')
        for t,moves in sorted(rows.items()):
            put(f'case {t}:{{')
            for batch in batches(moves):
                start=batch[0][0];length=sum(n for _,n,_,_ in batch)
                assert batch[-1][0]+batch[-1][1]==start+length and length<=64
                literal=bytearray(length);runs=[]
                for dst,n,k,src in batch:
                    pos=dst-start
                    if k:literal[pos:pos+n]=src.to_bytes(n,'little')
                    elif runs and pos==runs[-1][0]+runs[-1][2] and src==runs[-1][1]+runs[-1][2]:runs[-1][2]+=n
                    else:runs.append([pos,src,n])
                stats['chunks']+=1;stats['bytes']+=length;stats['writes']+=len(batch)
                put('{')
                if len(runs)==1 and runs[0][2]==length:
                    value=f'p+{runs[0][1]}';stats['linear']+=length
                else:
                    storage='static constexpr ' if not runs else ''
                    put(f'alignas(64) {storage}B x[{length}]={{'+','.join(map(str,literal))+'};')
                    for off,src,n in runs:put(f'std::memcpy(x+{off},p+{src},{n});')
                    value='x';stats['gather' if runs else 'literal']+=length
                put(f'commit<{length}>(p+{start},{value});'+'}')
            put('#ifdef IND_AUDIT')
            put('static const struct {unsigned d,n,k;uint64_t v;} items[]={')
            for dst,n,k,v in moves:put(f'{{{dst},{n},{k},{v}ULL}},')
            put('''};
    for(auto &a:items){
        const B *s=a.k?reinterpret_cast<const B*>(&a.v):p+a.v;
        if(std::memcmp(p+a.d,s,a.n)){
            std::fprintf(stderr,"relay mismatch site=%u dst=%u\\n",site,a.d);std::abort();
        }
    }''')
            put(f'bytes.fetch_add({sum(n for _,n,_,_ in moves)},std::memory_order_relaxed);')
            put('#endif\nreturn;}')
        put('default:std::abort();}}')
    return dict(stats)


def program(pick,mode):
    assert mode in ('pack','compare')
    doc=read(prior(pick)/'selection.json');img=doc['source']+'Build';base=doc['echo'];root=X/pick
    assert base['width']==width and base==read(prior(img)/'built.json')==read(prior(doc['source']+'Gate')/'passed.json')['compiled']
    assert read(prior(doc['source']+'Audit')/'frame-audit.json')['ok']
    plan=X/base['plan'];assert read(prior(base['plan'])/'witness.json')['check']['ok'] and sha(plan/'all.bin')==base['needs']
    for file,h in doc['hashes'].items():assert sha(root/file)==h
    rows=defaultdict(list);input_hashes={}
    for unit in doc['changed']:
        file=root/(unit+'.burst');input_hashes[unit]=sha(file)
        for line in file.read_text().splitlines():
            t,*move=map(int,line.split());rows[t].append(move)
    assert {str(t):len(v) for t,v in rows.items()}=={t:v['stores']for t,v in doc['stats'].items()}
    # Match the records against the independent element list compiled by the
    # selector build, not just a count of writes.
    listing=(root/'transfers.inc').read_text().split('static const Item list[]={\n')[1].split('};')[0]
    assert listing==''.join(f'{{{t},{d},{n},{k},{v}ULL}},\n' for t,ms in sorted(rows.items())for d,n,k,v in sorted(ms))
    stats=emit(rows,OUT/'relay.cpp');print('shapes',stats,flush=True)
    cfg=base['echo'];stock=X/img;assert sha(stock/'echo.S')==cfg['source']
    tiles=read(prior(cfg['stage'])/'tiles.json');original=X/doc['base'];overlay=read(prior(base['overlay'])/'cuts.json');driver=X/overlay['image']
    assert tiles['build']==doc['base'] and sha(original/'packed.o')==cfg['packed']
    wraps=['-Wl,--wrap=phase_body_'+t for t,r in tiles['tasks'].items() if r['score']>=cfg['threshold']];assert len(wraps)==cfg['count']
    obs,host,ld,kept=sources();assert kept==base['kept']
    ir=read(prior(base['reduce'])/'fold.json')['ir'];target,=[f for f in read(prior(ir)/'ir.json')['flags'] if f.startswith('-march=')]
    def build(tag):
        flags=(['-DIND_AUDIT']if tag=='checked'else [])+(['-DRELAY_COMPARE']if mode=='compare'else [])
        run('leaf-'+tag,['clang++-23',target,'-std=c++17','-O3',*flags,'-c','relay.cpp','-o',tag+'-leaf.o'])
    with ThreadPoolExecutor(2)as pool:list(pool.map(build,('native','checked')))
    extras=['-Wl,--wrap=_ZN7SSimTop4stepEv','-Wl,--wrap=_ZN7SSimTop7mtStartEv',plan/'tables.o',root/'packed.o',*wraps]
    check=obs['wrap_symbols']+read(P/'inputs/events.json')+['_Z14difftest_nstepib']
    trace=[stock/'echo-audit.o',host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+s for s in check]]
    images={}
    for tag in ('native','checked'):
        objects=[driver/(tag+'.o'),original/(tag+'-verify.o'),stock/(tag+'-echo.o'),OUT/(tag+'-leaf.o')]
        images[tag]=link(tag,ld,[*objects,*extras,*(trace if tag=='checked' else [])])
    info=dict(stage=pick,mode=mode,source=sha(OUT/'relay.cpp'),inputs=input_hashes,stats=stats)
    result=dict(base,images=images,sizes={k:(OUT/k).stat().st_size for k in images},relay=info,echo=dict(cfg,packed=doc['hashes']['packed.o']))
    (E/'built.json').write_text(json.dumps(result))

if __name__=='__main__':program(*sys.argv[1:])
