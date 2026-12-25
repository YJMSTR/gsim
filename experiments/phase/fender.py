"""Move only tasks on an overloaded tail while preserving a common linear extension."""
from concurrent.futures import ThreadPoolExecutor
from graphlib import TopologicalSorter
from pathlib import Path
import json,sys
from frontend import P,E,X,OUT,width,read,run,sha
from fold import prior
from plan import graph_data,schedule,placement
from host import src,build,sources
sys.path.insert(0,str(P/'STRIDE'))
from check_events import verify_gate


def service(stage,meta,lanes):
    folder=prior(stage);doc=read(folder/'completed.json');spec=read(P/'protocol.json')
    assert doc['compiled']==meta and doc['spec']==spec and doc['jobs']==len(spec['apps'])==2
    profiles={}
    for line in (folder/'probes.jsonl').read_text().splitlines():
        record=json.loads(line);case=record['case'];row,=record['rows'];assert row['endpoint']==doc['refs'][case]['endpoint']
        assert record['phase']=='probe' and record['arm']=='phase' and record['width']==width
        cycles=record['cycles']+spec['drain'];folder=P/row['folder'];assert cycles==1028
        check=[];weight=[];ready=[]
        for line in (folder/'tasks.tsv').read_text().splitlines():
            t,n,fast,body,guard=map(int,line.split());assert t==len(check) and n==cycles and 0<=fast<=n
            check.append(guard);weight.append(round((guard+body)/cycles)+60)
        assert len(check)==meta['tasks']
        for line in (folder/'stats.tsv').read_text().splitlines()[1:]:
            parts=line.split();w=int(parts[1]);assert w==len(ready)
            q=int(parts[15])-sum(check[t] for t in lanes[w]);assert q>=0
            ready.append(round((int(parts[11])+q)/cycles))
        assert len(ready)==width;profiles[case]=(weight,ready)
    assert profiles.keys()==set(spec['apps'])
    return list(profiles.values())


def select(g,info,lanes,profiles):
    _,edges=placement.reduce_edges(g.parents);n=len(edges);fixed=g.fixed|info[2]
    parents=[set(p) for p in edges];home=[None]*n
    for w,lane in enumerate(lanes):
        for t in lane:home[t]=w
        for a,b in zip(lane,lane[1:]):parents[b].add(a)
    # The sorted timestamps are only a tie-break for a linear extension.
    # Positive service makes every explicit edge increase finish time.
    finish=[0]*n
    for t in TopologicalSorter(dict(enumerate(parents))).static_order():
        finish[t]=max((finish[p] for p in parents[t]),default=0)+sum(x[t] for x,_ in profiles)
    order=sorted(range(n),key=finish.__getitem__)
    with (OUT/'weights').open('x') as f:
        print(n,width,file=f)
        for w in range(width):print(*(bank[w] for _,bank in profiles),file=f)
        for t in order:
            print(t,home[t],int(t in fixed),g.state[t],*(x[t] for x,_ in profiles),len(edges[t]),*sorted(edges[t]),file=f)
    run('optimizer',['clang++-23','-std=c++17','-O3',src/'fender.cpp','-o','fender'])
    elapsed=run('model',['bash','-ec','exec ./fender < weights'])
    lines=(OUT/'model.log').read_text().splitlines();key,*owners=lines.pop().split();assert key=='owner'
    owner=list(map(int,owners));assert len(owner)==n and all(0<=v<width for v in owner)
    result=[[] for _ in range(width)]
    for t in order:
        assert owner[t]//8==home[t]//8 and (t not in fixed or owner[t]==home[t])
        result[owner[t]].append(t)
    moves=sum(x!=y for x,y in zip(home,owner,strict=True));assert 0<moves<=n//24
    def remote(where):return sum(where[t]!=where[p] for t,ps in enumerate(edges) for p in ps)
    before,after=remote(home),remote(owner);assert after*100<=before*101
    log=[list(map(int,x.split())) for x in lines]
    assert log[-1][0]==moves and log[0][3]==before and log[-1][3]==after
    assert all(a[1]>=b[1] and a[2]>=b[2] and a[4]>b[4] for a,b in zip(log,log[1:]))
    print('FENDER',log[0],log[-1],elapsed,flush=True)
    (E/'cost.json').write_text(json.dumps(dict(profiles=profiles,log=log,order=order,seconds=elapsed,inputs=sha(OUT/'weights'))))
    return result


def image(parent,probe):
    base=prior(parent+'Image');meta=read(base/'built.json');assert meta['width']==width and width%8==0
    assert read(prior(parent+'Gate')/'passed.json')['compiled']==meta and read(prior(parent+'Exact')/'exact.json')
    assert read(prior(parent+'Gate'+parent)/'pass.json')['audit']['ok'] and meta['weft']['mode']=='delta'
    plan=X/meta['plan'];q=X/meta['weft']['queue'];assert sha(plan/'all.bin')==meta['needs']
    assert sha(src/'runtime.cpp')==meta['weft']['driver'] and sha(q/'weft.inc')==read(prior(q.name)/'lanes.json')['files']['weft.inc']
    g,info,cost,lanes=graph_data();assert lanes==[[t for t,m in row] for row in read(prior(plan.name)/'dispatch.json')['lanes']]
    profiles=service(probe,meta,lanes);new=select(g,info,lanes,profiles);schedule(g,info,cost,new)
    (OUT/'all.bin').symlink_to(plan/'all.bin')
    obs,host,ld,kept=sources();assert kept==meta['kept']
    def driver(tag):
        flags=['-I'+str(p) for p in (OUT,plan,q)]+(['-DIND_AUDIT'] if tag=='checked' else [])
        build.compile_one((tag,src/'runtime.cpp','gsim',flags))
    with ThreadPoolExecutor(2) as pool:list(pool.map(driver,meta['images']))
    images={};objects={}
    for tag,h in meta['images'].items():
        old=X/base.name/tag;assert sha(old)==h
        cmd=read(base/(tag+'-link.cmd.json'));args=cmd['argv']
        assert not cmd['rc'] and args[args.index('-o')+1]==str(old)
        idx,=[i for i,x in enumerate(args) if Path(x).name==tag+'.o']
        assert args[idx]==str(X/(meta['thicket']['parent']+'Image')/(tag+'.o'))
        args[idx]=str(OUT/(tag+'.o'));args[args.index('-o')+1]=str(OUT/tag)
        for o in args:
            if o.endswith('.o') and o not in objects:objects[o]=sha(Path(o))
        build.run(tag+'-link',args);images[tag]=sha(OUT/tag)
    details=dict(parent=parent,plan=meta['plan'],probe=probe,optimizer=sha(src/'fender.cpp'))
    result=dict(meta,plan=E.name,images=images,sizes={k:(OUT/k).stat().st_size for k in images},fender=details)
    (E/'objects.json').write_text(json.dumps(objects));(E/'built.json').write_text(json.dumps(result,indent=1))


def league(base,parent,label):
    old=prior(base+'Build');doc=read(old/'stride.json');r,s,w,t=doc['labels'];assert t==parent
    assert read(prior(base+'Compare')/'post.json')['rc']==0 and doc['width']==width
    image=prior(label+'Image');meta=read(image/'built.json');assert meta['fender']['parent']==parent
    assert read(prior(label+'Gate')/'passed.json')['compiled']==meta and read(prior(label+'Audit')/'frame-audit.json')['ok']
    assert read(prior(label+'Shadow')/'echo.json')==read(prior(parent+'Shadow')/'echo.json')
    assert read(prior(label+'Check')/'exact.json') and read(image/'witness.json')['check']['ok']
    for rec in ('images','recipes'):del doc[rec][s]
    doc['labels']=[r,w,t,label];doc['recipes'][label]=meta;doc['images'][label]=meta['images']
    for a in doc['labels']:
        for tag,h in doc['images'][a].items():
            name=a+'-'+tag;exe=X/image.name/tag if a==label else X/old.name/name
            assert sha(exe)==h;(OUT/name).symlink_to(exe)
    doc['reference']=base;doc['inputs'].update(read(image/'objects.json'))
    (E/'stride.json').write_text(json.dumps(doc,indent=1))


def audit(group):
    doc=read(prior(group+'Build')/'stride.json');parent=doc['reference']
    ref=read(prior(parent+'Gateoriginal')/'pass.json')
    spec=read(prior(group+'Gate'+group)/'pass.json')['spec']
    assert spec['cores']==ref['spec']['cores'] and spec['arms'][:2]==ref['spec']['arms'][:2]
    for a in spec['arms'][2:]:
        key=prior(group+'Gate'+a);verify_gate(key,spec,ref['reference'],width,a,doc['recipes'])
        ctrl=doc['labels'][-2] if a==doc['labels'][-1] else a
        before=prior(parent+'Gate'+ctrl)/('00-'+ctrl);after=key/('00-'+a)
        for name in ('state.bin','ordered.bin','nstep.bin','weft.tsv','iq.tsv','reuse.tsv'):
            if (before/name).exists() or (after/name).exists():assert sha(before/name)==sha(after/name),(a,name)
    print('EQUAL',spec['arms'])


if __name__=='__main__':{'image':image,'league':league,'audit':audit}[sys.argv[1]](*sys.argv[2:])
