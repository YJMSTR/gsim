"""Compile a modulo schedule; all canonical effects retain the reference edges."""
from base import *


def closure(rows):
    layers=[set(ORDER)]
    for _ in range(2):
        current=set()
        for t in ORDER:
            if t not in rows:continue
            assert t not in EXTERNAL|DIAGNOSTIC
            if all(p in (layers[-1] if q else current) for _,_,_,p,q in rows[t]['inputs']):
                current.add(t)
        layers.append(current)
    return layers


def ranges(items):
    # Never widen through a gap. Each tuple maps an entire physical scalar.
    spans=[]
    for (a,b,c),n in sorted(items):
        if spans and all(x+spans[-1][3]==y for x,y in zip(spans[-1][:3],(a,b,c))):
            spans[-1][3]+=n
        else:spans.append([a,b,c,n])
    return spans


def regions(rows,layers,d):
    # For h=1 source is a real D; for h=2 it is that writer's first future
    # version. Same-time links are routed through the new private plane.
    base=0;packed={};table=[];desc={};metrics=Counter()
    for t in sorted(layers[1]):
        for off,n,_ in sorted(rows[t]['outputs']):
            assert off not in packed
            packed[off]=(base,n,t);base+=n
    saved=0
    for index,t in enumerate(sorted(layers[1])):
        inputs=[];outputs=[]
        for off,n,p,u,reg in rows[t]['inputs']:
            if reg and t not in layers[2]:target=0
            else:
                target,w,writer=packed[p];assert (w,writer)==(n,u)
            inputs.append((off,p,target,n,reg))
        for off,n,_ in rows[t]['outputs']:
            dest,w,writer=packed[off];assert (w,writer)==(n,t)
            outputs.append(((off,off,dest),n))
        assert set(p[0] for p in inputs).isdisjoint(a[0]for a,_ in outputs)
        # Independent ordered access lists; never compare a partially
        # updated output. Seeding every result also covers conditional holds.
        start=len(table);pos=saved
        for reg in (0,1):
            items=[((o,p,k),n)for o,p,k,n,r in inputs if reg==r]
            if reg and t not in layers[2]:items=[((o,p,p),n)for (o,p,k),n in items]
            for a,b,c,n in ranges(items):table.append([a,b,c,n,saved,reg]);saved+=n
        middle=len(table)
        for a,b,c,n in ranges(outputs):table.append([a,b,c,n,saved,2]);saved+=n
        desc[t]=[index,start,middle,len(table),pos,saved-pos]
        metrics.update(inputs=len(inputs),outputs=len(outputs),intra=sum(1 for *_,r in inputs if not r),cross=sum(1 for *_,r in inputs if r))
    save(d/'regions.json',dict(index=desc,spans=len(table),packed=base,saved=saved,counts=metrics))
    return table,desc,base,saved


def scheduler(rows,layers,ncpu,window,dual=False):
    # Materialize only edges needed by this horizon. Closure is computed
    # without referring to a benchmark, task number or host address.
    deps=[set()for t in ORDER]
    for u,v,*_ in GRAPH['tokens']+GRAPH['local']+GRAPH['raw']+GRAPH['must']:deps[v].add(u)
    for lane in GRAPH['lanes']:
        for u,v in zip(lane,lane[1:]):deps[v].add(u)
    effects=[t for t in ORDER if set(GRAPH['locks'][t]) & {'non_normal','opaque_call'}]
    for u,v in zip(effects,effects[1:]):deps[v].add(u)
    rank={v:i for i,v in enumerate(ORDER)}
    # Current producer -> immediately pending fanout. Same-rank children
    # follow their producer in program order on the same worker, before its
    # next main-timeline operation. Extra release points keep cross-fanout.
    index={};streams=[[]for _ in range(ncpu)];nodes=[];after=defaultdict(list)
    for h in range(1,window):
        for t in ORDER:
            if t not in layers[h]:continue
            pred={(h-1,t)} # old value if assignment is conditional
            for a,b,c,u,r in rows[t]['inputs']:pred.add((h-r,u))
            anchor=max(rank[x]if i==0 else index[i,x]for i,x in pred)
            index[h,t]=anchor;after[anchor].append((h,t,pred))
    for step,t in enumerate(ORDER):
        nodes.append((0,t,{(0,u) for u in deps[t]}))
        nodes+=after[step]
    route={};where={};required={};tx=set();seen=[[0]*ncpu for _ in streams];folds=0
    for h,t,pred in nodes:
        logical=GRAPH['owner'][t];cpu=logical%ncpu
        mask=3 if dual else 1
        if h:
            anchor=ORDER[index[h,t]]
            cpu=GRAPH['owner'][anchor]%ncpu
        split=dual and not h and t in EXTERNAL|DIAGNOSTIC
        for lane in range(2 if split else 1):
            use=1<<lane if split else mask
            worker=logical%(ncpu//2)+lane*(ncpu//2)if split else cpu
            need={}
            for key in pred:
                for m in (1,2):
                    if not use&m:continue
                    parent=route[key,m];k,pos=where[parent]
                    if k!=worker and pos>seen[worker][k]:
                        seen[worker][k]=pos;need[k]=parent
            idx=len(streams[worker]);item=worker,idx
            where[item]=worker,idx+1
            required[item]=sorted((k,where[p][1])for k,p in need.items());tx.update(need.values())
            for m in (1,2):
                if use&m:route[(h,t),m]=item
            streams[worker].append((t,h,use))
    result=[]
    for core,seq in enumerate(streams):
        stream=[]
        for i,(t,h,mask)in enumerate(seq):
            need=required[core,i]
            fuse=bool(h and stream and not need and (core,i-1)not in tx)
            folds+=fuse
            stream.append((t,h,mask,int((core,i)in tx),int(fuse),need))
        result.append(stream)
    return result,dict(sizes=list(map(len,result)),messages=len(tx),waits=sum(map(len,required.values())),fused=folds,depth=[len(layers[h]) for h in range(window)])


def generate(bind,d,phase):
    rows={int(t):q for t,q in load(bind/'bindings.json').items()}
    layers=closure(rows);table,desc,nb,ns=regions(rows,layers,d)
    summary={};aliases=[]
    with (d/'plan.inc').open('x')as f:
        def put(s):print(s,file=f)
        put('static constexpr int Tasks=%d, Zones=%d, Width=%d, Payload=%d, Keys=%d;'%(N,len(desc),LANES,nb,ns))
        put('static constexpr size_t ModelSize=%d;'%load(bind/'census.json')['arena'])
        put('static constexpr Fn updates[]={'+','.join(f'&SSimTop::mtUpdateStateW{i}' for i in range(LANES))+'};')
        put('static constexpr Fn jobs[]={'+','.join(f'&SSimTop::mtTask{i}' for i in range(N))+'};')
        put('static constexpr uint16_t warm[]={'+','.join(map(str,ORDER))+'};')
        put('static constexpr uint8_t owners[]={'+','.join(map(str,GRAPH['owner']))+'};')
        put('static constexpr Span ranges[]={')
        for x in table:put('{'+','.join(map(str,x))+'},')
        put('};\nstatic constexpr Region regions[]={')
        for t in range(N):put('{'+','.join(map(str,desc.get(t,[-1,0,0,0,0,0])))+'},')
        put('};')
        # A missing entry means no combinational fanin in the private plane.
        # Never infer a same-time edge from a register dependency.
        links=[];offsets=[0]
        for t in sorted(layers[1]):
            incoming={desc[u][0]for _,_,_,u,delayed in rows[t]['inputs']if not delayed}
            links.extend(sorted(incoming));offsets.append(len(links))
        put('static constexpr unsigned fanins[]={'+','.join(map(str,links))+'};')
        put('static constexpr unsigned fanindex[]={'+','.join(map(str,offsets))+'};')
        shapes=[(4,1,False),(4,2,False),(4,3,False),(2,1,False)]
        if phase>=2:shapes.extend([(4,1,True),(4,3,True)])
        for cpu,window,dual in shapes:
            name=f'plan_{cpu}_{window}_{int(dual)}';streams,summary[name]=scheduler(rows,layers,cpu,window,dual)
            for w,stream in enumerate(streams):
                put(f'static constexpr Node {name}_{w}[]={{')
                for t,h,mask,pub,fuse,waits in stream:
                    deps=','.join('{%d,%d}'%x for x in waits)
                    put('{%d,%d,%d,%d,%d,%d,{%s}},'%(t,h,mask,pub,fuse,len(waits),deps))
                put('};')
            put(f'static constexpr Lane {name}[]={{'+','.join('{%s_%d,%d}'%(name,w,len(s))for w,s in enumerate(streams))+'};')
            aliases.append(f'if(n=={cpu} && window=={window} && dual=={int(dual)}) return {name};')
        put('static const Lane* schedule(unsigned n,unsigned window,bool dual){'+''.join(aliases)+'abort();}')
    save(d/'graph.json',dict(shapes=summary,levels=[sorted(z)for z in layers[1:]]));print('schedules',summary,flush=True)
