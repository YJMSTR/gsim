"""Explain graph edges and writes. Not an authorization to delete edges."""
import json,sys,re,os
from pathlib import Path
from collections import Counter,defaultdict
from frontend import X,OUT,E,width,read,sha,model,run
from fold import prior
from plan import graph_data,placement


def explain(image,ranking):
    g,info,_,lanes=graph_data();readers,writers,opaque,states,ports=info
    meta=read(prior(image+'Gate')/'passed.json')['compiled'];assert meta['width']==width
    path=read(prior(ranking)/'rates.json')['domain/shared']['prefix']['path']
    plan=read(prior(meta['plan'])/'guard.json');assert plan['width']==width
    reduce=meta['reduce'];source=read(prior(reduce)/'fold.json')['ir'];raw=read(prior(source)/'ir.json')
    assert raw['profile']==sha(model/'flow.json')
    order,edges=placement.reduce_edges(g.parents)
    diag=[[] for _ in lanes];
    for t in order:
        if t in g.fixed-g.effects:diag[g.home[t]].append(t)
    locked={(x,y) for row in (diag+[sorted(g.effects)])for x,y in zip(row,row[1:])}
    writes=defaultdict(set);uses=defaultdict(set)
    for name,ids in writers.items():
        for t in ids:writes[t].add(name)
        for t in readers[name]:uses[t].add(name)
    tasks={t:rows for t,*rows in plan['tasks']}
    stats=Counter();rows=[];sinks=[]
    for t in order:
        obs=Counter();ws=writes[t]
        dd={k for k in ws if k.startswith(b'mtRegisterDst')}
        safe={k for k in dd if readers[k]==writers[k]=={t} and k not in ports}
        stats['D']+=len(dd);stats['independent']+=len(safe)
        if dd and dd==ws==safe:sinks.append(t)
        if t not in path:continue
        for k in ws:obs[k.startswith(b'mtRegisterDst')]+=1
        j=path.index(t);prev=path[j-1] if j else None
        common=(uses[t]&writes[prev])|(writes[t]&uses[prev]);edge='locked' if (prev,t) in locked else 'mention' if common else 'other'
        original=(Path(os.environ['ORIG'])/g.sources[t][0]);a,b=g.sources[t][1:]
        with original.open('rb') as f:f.seek(a);code=f.read(b-a)
        calls=Counter(re.findall(rb'(?<![\w$])([a-zA-Z_$][\w$]*)\(',code))
        calls={k.decode():n for k,n in calls.items() if k not in (b'if',b'likely',b'unlikely',b'_BitInt')}
        row=dict(t=t,prev=prev,edge=edge,shared=len(common),parents=len(edges[t]),opaque=t in opaque,task=tasks[t],D=len(dd),sole=len(safe),rest=len(ws-dd),bytes=len(code),calls=calls,src=g.sources[t],sample=code[:450].decode(errors='replace'))
        rows.append(row)
        print(t,edge,len(common),'parents',len(edges[t]),'writes',len(dd),len(safe),len(ws-dd),'IR',tasks[t][2:4],'calls',str(calls)[:100])
    print('fields',stats,'sinks',len(sinks),'chain sinks',set(sinks)&set(path))
    (E/'access.json').write_text(json.dumps(dict(stats=stats,rows=rows,sinks=sinks)))
    # Examine the lowered bank commit and the largest ordered calls in the path.
    units={g.sources[t][0].removesuffix('.cpp') for t in path if t in g.effects}
    units.add(g.controller.removesuffix('.cpp'))
    items={r['name']:r['ir'] for r in raw['units']}
    with (E/'calls.txt').open('x')as out:
        for name in sorted(units):
            bc=X/source/(name+'.bc');assert sha(bc)==items[name]
            dest=OUT/(name+'.ll');run(name,['llvm-dis-23',bc,'-o',dest]);show=False
            for line in dest.open():
                if line.startswith('define '):
                    h=re.search(r'mtTask(\d+)Ev\(',line)
                    show='mtUpdateStateW0Ev(' in line or bool(h and int(h[1]) in g.effects and int(h[1]) in path)
                    limit=30
                if show and limit:print(line.rstrip()[:240],file=out);limit-=1
                if line.startswith('}'):show=False

if __name__=='__main__':explain(*sys.argv[1:])
