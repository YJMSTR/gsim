"""Load one admitted graph. All plans use the exact same task implementations."""
from graphlib import TopologicalSorter
import hashlib, json, os, pickle, sys, time
from pathlib import Path

P,X,OUT,E,ORIG=map(lambda k:Path(os.environ[k]),('P','X','OUT','EVID','ORIG'))
for name in ('engine','sparse','temporal','batch','verify'):
    sys.path.append(str(P/'trees'/name/'scripts/flow'))
import graph, placement, event_guard, forward, coissue

def emit(name,kind,rows):
    return 'static const '+kind+' '+name+'[] = {\n'+',\n'.join(map(str,rows))+'\n};\n'

def loaded(path):return json.loads(path.read_text())

def plan(source):
    start=time.monotonic(); raw=(X/source/'graph.pkl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==loaded(P/'evidence'/source/'extraction.json')['inputs']
    g,info,work=pickle.loads(raw);del raw
    header=(ORIG/(g.model[1:]+'.h')).read_bytes(); n=len(work)
    width=int(os.environ['WIDTH']); assert width==g.width and width%2==0
    # Preserve the actual accepted per-core schedule without a second placement.
    meta=loaded(Path(os.environ['BASE'])/'gsim-compile/model/flow.json')
    assert meta['work']==work and len(meta['lanes'])==width
    home=placement.coalesce_calls(g,'runs'); diag=g.fixed-g.effects
    def schedule(w):
        if w==width:
            lanes=meta['lanes'];parents=g.parents;owner=[-1]*n
            for j,lane in enumerate(lanes):
                for t in lane:
                    assert owner[t]==-1
                    owner[t]=j
            assert min(owner)>=0
        else:
            # The two independent processes own equal disjoint CPU sets.
            parents,lanes,owner,_=placement.place(g.parents,[x%w for x in home],work,g.fixed,w,8,3200,195)
        return [[(t,1) for t in lane] for lane in lanes],{(t,1):{(u,1) for u in ps} for t,ps in enumerate(parents)},owner
    single,parents,owner=schedule(width)
    small,local,_=schedule(width//2)
    args=ORIG,g,info,header,work,owner,OUT
    before=time.monotonic();event_guard.generate(*args); event_s=time.monotonic()-before
    before=time.monotonic();forward.generate(*args);forward_s=time.monotonic()-before
    assert len(work)==n==len(g.parents)==len(g.state)
    future=loaded(OUT/'forward.json')['targets'];assert future
    before=time.monotonic();duo,dual_deps,metrics=coissue.synthesize(g,info,work,owner,width);dual_s=time.monotonic()-before
    facts=dict(batch=metrics,sparse_s=event_s,forward_s=forward_s,batch_s=dual_s)
    codes=[f'constexpr unsigned W={width}, N={n}, B={g.width};\n']
    codes+=[emit('jobs','Fn',['&Model::mtTask'+str(t) for t in range(n)]),
            emit('updates','Fn',['&Model::mtUpdateStateW'+str(b) for b in range(g.width)]),
            emit('logical','unsigned',g.home),emit('diagnostic','bool',[int(t in diag) for t in range(n)]),
            emit('warm','unsigned',TopologicalSorter(dict(enumerate(g.parents))).static_order())]
    targets={x['id'] for x in future}; assert not targets & g.fixed
    codes.append(emit('canForward','bool',[int(t in targets) for t in range(n)]))
    # List only the activation bytes; leave all data accesses to the guard.
    ev=loaded(OUT/'event.json');eligible=set(ev['selected']);assert eligible and not eligible & g.fixed
    codes.append(emit('canSkip','bool',[int(t in eligible) for t in range(n)]))
    codes.append(emit('estimate','unsigned',work))
    (OUT/'jobs.inc').write_text(''.join(codes))
    layouts=[]; all_plans={};max_slots=0
    def lower(label,lanes,deps,extra=()):
        nonlocal max_slots
        # Append synthetic nodes on their owner's worker. Their incoming sets
        # reference T only. Do not change placement, even for the slack arm.
        lanes=[l[:] for l in lanes];deps={k:set(v) for k,v in deps.items()}
        for x in extra:
            t=x['id'];a=(t,0); deps[a]={(v,1) for v in x['after']}|{(t,1)};lanes[owner[t]].append(a)
        tags=[item for lane in lanes for item in lane]; idx={u:i for i,u in enumerate(tags)}
        assert len(idx)==len(tags)==len(deps)
        serial=[{idx[v] for v in deps[u]} for u in tags]
        # Simplify shadowed incoming edges only in the authentic DAG, never via
        # issue order. This is essential for the out-of-order local scoreboard.
        topo,edges=placement.reduce_edges(serial);order=[0]*len(tags)
        for rank,i in enumerate(topo):order[i]=rank
        lanes_idx=[[idx[u] for u in lane] for lane in lanes];owners=[w for w,l in enumerate(lanes) for _ in l]
        # Carry all logical state sources assigned to the same physical worker.
        # Shared instances must see both full, private updates before any issue.
        state=[sum({1<<(b%len(lanes)) for b in range(g.width) if g.state[t]&(1<<b)})
               if label!='joint' and mask else (1<<len(lanes))-1 for t,mask in tags]
        ops,waits,slots=placement.lower(edges,lanes_idx,owners,order,state,16)
        assert len(slots)+len(lanes)<65536 and len(waits)<2**32
        max_slots=max(max_slots,len(slots)+len(lanes));rows=[]
        for v,begin,end,out,mask,credits in ops:
            t,k=tags[v];assert v==len(rows)
            rows.append(f'{{{mask}ULL,{credits}ULL,{begin},{end},{t},{out},{k}}}')
        layout=emit(label+'Ops','Op',rows)+emit(label+'Deps','unsigned short',waits or [0]);first=0;rows=[]
        for lane in lanes:
            current=sum(m!=0 for t,m in lane); rows.append(f'{{{label}Ops+{first},{label}Deps,{current},{len(lane)}}}');first+=len(lane)
        layouts.extend([layout,emit(label,'Lane',rows)])
        all_plans[label]=dict(lanes=lanes,waits=waits,ops=ops)
        facts[label]=dict(tasks=len(tags),publish=len(slots),waits=len(waits),lanes=list(map(len,lanes)))
    lower('normal',single,parents); lower('timed',single,parents,future)
    lower('half',small,local);lower('joint',duo,dual_deps)
    (OUT/'plan.inc').write_text(''.join(layouts)+f'constexpr unsigned Slots={max_slots};\n')
    (E/'plans.json').write_text(json.dumps(all_plans,separators=(',',':')))
    for name in ('event','forward'):(E/(name+'.json')).write_bytes((OUT/(name+'.json')).read_bytes())
    facts.update(seconds=time.monotonic()-start,targets=len(targets),selected=len(eligible),total_work=sum(work),selected_work=sum(work[t]for t in eligible))
    (E/'plan.json').write_text(json.dumps(facts,indent=2));print(facts,flush=True)

if __name__=='__main__':plan(sys.argv[1])
