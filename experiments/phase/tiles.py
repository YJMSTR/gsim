"""Generate workload-neutral candidate sets using only warmup toggle statistics."""
from collections import Counter, defaultdict
import json,sys
from frontend import E,X,OUT,read,sha,width
from fold import prior
from plan import graph_data
from survey import changes,footprint


def expand(pairs):return {j for a,n in pairs for j in range(a,a+n)}

def lines(bs):
    bins=defaultdict(int)
    for j in bs:bins[j&~63]|=1<<(j&63)
    return sorted(bins.items())

def tiles(mapping,training,build):
    origin=read(prior(mapping)/'origin.json');meta=read(prior(build)/'built.json')
    assert meta['width']==width and meta['reduce']==origin['stage']
    assert sha(prior(meta['reduce'])/'fold.json')==origin['digest']
    cut=read(prior(meta['overlay'])/'cuts.json');saved=Counter()
    for _,tag,n,*_ in cut['cuts']:saved[int(tag.split('_')[2])]+=n
    apps=read(prior(training)/'profile.json')['apps']
    samples=[]
    for app,record in apps.items():samples.append((changes(training,app,record),record['count']))
    lo=record['lo'];hi=record['hi']
    g,info,cost,lanes=graph_data();own={t:w for w,lane in enumerate(lanes)for t in lane}
    ops=footprint(mapping)[1];assert len(ops)==read(prior(meta['plan'])/'guard.json')['counts']['fast']
    stats=defaultdict(Counter);tasks={}
    for t,(n,ind,eff,bad,rs,ws)in sorted(ops.items()):
        if ind or eff or bad or t in g.effects:continue
        if not ws or any(a<lo or a+b>hi for a,b in rs+ws):continue
        r,w=expand(rs),expand(ws)
        if r&w:continue
        readset=r|w
        activity=[];heat=Counter()
        for changeset,count in samples:
            total=0
            for off,bits in lines(readset):
                m=0
                while bits:
                    m|=changeset.get(off+(bits&-bits).bit_length()-1,0);bits&=bits-1
                total|=m;heat[off]+=m.bit_count()
            activity.append(total.bit_count()/count)
        masks=sorted(lines(readset),key=lambda row:(-heat[row[0]],row[0]))
        work=n-saved[t];p=sum(activity)/len(activity)
        # Full-byte comparisons only. A scattered masked line needs extra
        # instructions and a cache slot, even if only one byte is watched.
        expense=sum(3 if bits.bit_count()==64 else 5 if bits.bit_count()>8 else 4 for _,bits in masks)
        score=work*(1-p)/(16+expense*(1+p))
        tasks[t]=dict(lane=own[t],ir=n,work=work,r=len(r),w=len(w),masks=masks,activity=activity,score=score)
        for c in (0,0.75,1,1.5,2,3,4,6,8):
            if score<c:continue
            stats[c].update(n=1,ir=n,work=work,words=len(masks),full=sum(b.bit_count()==64 for _,b in masks),eligible_bytes=len(readset))
            for i,z in enumerate(activity):stats[c][f'estimate{i}']+=int(work*(1-z))
    for c,row in sorted(stats.items()):print('threshold',c,dict(row))
    doc=dict(mapping=mapping,training=training,build=build,base=meta,totals=stats,apps=list(apps),tasks=tasks)
    (E/'tiles.json').write_text(json.dumps(doc,separators=(',',':')))
if __name__=='__main__':tiles(*sys.argv[1:])
