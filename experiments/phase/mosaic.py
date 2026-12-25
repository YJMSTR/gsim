"""Schedule a previously gated native image without changing any task body."""
from concurrent.futures import ThreadPoolExecutor
from graphlib import TopologicalSorter
import json,sys
from frontend import P,E,X,OUT,read,sha,width
from fold import prior
from plan import graph_data,schedule,placement
from host import build,link,sources,src


def transfer(a,b):
    return 0 if a==b else 80 if a//8==b//8 else 175


def arrival_model(edges,lanes,cost,home):
    deps=[ps.copy()for ps in edges];owner=[None]*len(cost)
    for w,lane in enumerate(lanes):
        for t in lane:owner[t]=w
        for x,y in zip(lane,lane[1:]):deps[y].add(x)
    end=[0]*len(cost);remote=far=0
    for t in TopologicalSorter(dict(enumerate(deps))).static_order():
        w=owner[t];delay=0
        for p in deps[t]:
            delay=max(delay,end[p]+transfer(w,owner[p]));remote+=w!=owner[p];far+=w//8!=owner[p]//8
        end[t]=delay+cost[t]
    return dict(span=max(end),remote=remote,far=far,moved=sum(a!=b for a,b in zip(home,owner)),
                cross=sum(a//8!=b//8 for a,b in zip(home,owner)))


def mosaic(g,info,lanes,cost,mode):
    assert mode in ('local','domain','free')
    order,edges=placement.reduce_edges(g.parents);users=[[]for _ in order];home=[None]*len(order)
    for w,lane in enumerate(lanes):
        for t in lane:home[t]=w
    for t in order:
        for p in edges[t]:users[p].append(t)
    # Scheduling priority is the weighted path to a sink, not the cost of
    # firing every original dense operation. Only the ranking uses future
    # children's previous lanes. Actual readiness is computed from new lanes.
    bottom=cost.copy();fixed=g.fixed|info[2]
    for t in reversed(order):
        bottom[t]+=max((bottom[u]+transfer(home[t],home[u]) for u in users[t]),default=0)
    placed=[[]for _ in lanes];windows=[[(0,1<<60)]for _ in lanes]
    finish=[0]*len(order);owner=[None]*len(order)
    for t in sorted(order,key=lambda i:-bottom[i]):
        old=home[t];best=None;arrivals={}
        for p in edges[t]:
            a=owner[p];arrivals[a]=max(arrivals.get(a,0),finish[p])
        if mode=='local' or t in fixed:choices=(old,)
        elif mode=='domain':choices=range(old//8*8,old//8*8+8)
        else:choices=range(width)
        for w in choices:
            # A late arrival from a single remote producer can dominate all
            # earlier dependencies. A remote idle lane need not be preferable.
            start=max((end+transfer(a,w)for a,end in arrivals.items()),default=0)
            scatter=0 if w==old else 210+cost[t]//10 if w//8==old//8 else 720+cost[t]//3
            if best and start+cost[t]+scatter>best[0]:continue
            for j,(lo,hi) in enumerate(windows[w]):
                at=max(start,lo);done=at+cost[t]
                if done>hi:continue
                score=(done+scatter,done,w!=old,w,at,j)
                if best is None or score<best:best=score
                break
        _,end,_,w,at,j=best;lo,hi=windows[w][j]
        windows[w][j:j+1]=([(lo,at)] if lo<at else [])+([(end,hi)] if end<hi else [])
        placed[w].append(t);owner[t]=w;finish[t]=end
    for lane in placed:lane.sort(key=finish.__getitem__)
    assert all(owner[t]==home[t] for t in fixed)
    before=arrival_model(edges,lanes,cost,home);after=arrival_model(edges,placed,cost,home)
    assert after['span']==max(finish) and placed!=lanes
    return placed,dict(mode=mode,before=before,after=after,pinned=len(fixed))


def program(calibration,mode):
    prof=read(prior(calibration)/'profile.json');echo=prof['image'];meta=read(prior(echo)/'built.json')
    assert meta['width']==width and meta['images']['native']==prof['digest']==sha(X/echo/'native')
    spec=read(P/'protocol.json');assert prof['stop']==spec['warm']+spec['reset'] and set(prof['apps'])==set(spec['apps'])
    cfg=meta['echo'];tiles=read(prior(cfg['stage'])/'tiles.json');parent=tiles['build'];origin=X/parent
    assert read(prior(parent)/'built.json')==tiles['base'] and cfg['packed']==sha(origin/'packed.o')
    assert cfg['source']==sha(X/echo/'echo.S') and read(prior(echo.removesuffix('Build')+'Gate')/'passed.json')['compiled']==meta
    assert sha(X/meta['reduce']/'prediction')==meta['pattern']
    plan=X/meta['plan'];assert sha(plan/'all.bin')==meta['needs'] and read(prior(meta['plan'])/'witness.json')['check']['ok']
    cost=[(sum(row)+2*max(row))//4 for row in zip(*(v['cost'] for v in prof['apps'].values()),strict=True)]
    g,info,old,lanes=graph_data();assert len(cost)==len(old) and width%8==0 and len(prof['apps'])==2
    reference,depth=mode.split(':');depth=int(depth)
    reference_meta=read(prior(reference+'Build')/'built.json')
    assert read(prior(reference+'Gate')/'passed.json')['compiled']==reference_meta
    assert read(prior(reference+'Audit')/'frame-audit.json')['ok']
    assert reference_meta['mosaic']['source']==echo and reference_meta['mosaic']['calibration']==calibration
    assert reference_meta['mosaic']['mode']=='domain'
    placed,stats=mosaic(g,info,lanes,cost,'domain')
    ref=read(prior(reference_meta['plan'])/'dispatch.json')
    assert ref['lanes']==[[[t,1]for t in lane]for lane in placed]
    # Lower from the complete original graph and check the executable
    # masks/credits. Proving the scoring model alone would not suffice.
    schedule(g,info,cost,placed,retire=depth)
    summary=read(E/'witness.json')['retirement']
    stats['weave']=dict(parent=reference,depth=depth,before=len(ref['waits']),
                        waits=summary['waits'],publish=summary['publish'],credits=summary['credits'])
    print(stats['weave'],flush=True)
    (OUT/'all.bin').symlink_to(plan/'all.bin');(E/'schedule.json').write_text(json.dumps(dict(stats=stats,cost=cost)))
    obs,host,ld,kept=sources();assert kept==meta['kept']
    def compile_one(tag):
        opts=['-I'+str(OUT),'-I'+str(plan)]+(['-DIND_AUDIT'] if tag=='checked' else [])
        build.compile_one((tag,src/'runtime.cpp','gsim',opts))
    with ThreadPoolExecutor(2)as pool:list(pool.map(compile_one,('native','checked')))
    tasks=[t for t,r in tiles['tasks'].items()if r['score']>=cfg['threshold']];assert len(tasks)==cfg['count']
    common=['-Wl,--wrap=_ZN7SSimTop4stepEv','-Wl,--wrap=_ZN7SSimTop7mtStartEv',plan/'tables.o',origin/'packed.o',*['-Wl,--wrap=phase_body_'+t for t in tasks]]
    check=obs['wrap_symbols']+read(P/'inputs/events.json')+['_Z14difftest_nstepib']
    observer=[X/echo/'echo-audit.o',host/'audit.o',host/'events.o','-l:libxxhash.so.0',*['-Wl,--wrap='+s for s in check]]
    images={}
    for tag in ('native','checked'):
        images[tag]=link(tag,ld,[OUT/(tag+'.o'),origin/(tag+'-verify.o'),X/echo/(tag+'-echo.o'),*common,*(observer if tag=='checked' else [])])
    identity=dict(meta,plan=E.name,images=images,sizes={k:(OUT/k).stat().st_size for k in images},mosaic=dict(source=echo,calibration=calibration,**stats))
    (E/'built.json').write_text(json.dumps(identity,indent=1))

if __name__=='__main__':program(*sys.argv[1:])
