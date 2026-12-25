"""Independently reconstruct executable dependencies from emitted tickets/masks."""
from graphlib import TopologicalSorter
from pathlib import Path
import hashlib, json, os, pickle, sys
P,E,X=map(lambda k:Path(os.environ[k]),('P','EVID','X'))
sys.path[:0]=[str(P/'trees/verify/scripts/flow')]
import graph,witness

def check(g,info,label,raw,targets):
    lanes=[[tuple(x)for x in lane]for lane in raw['lanes']];ops=raw['ops'];waits=raw['waits'];width=len(lanes)
    order=[key for lane in lanes for key in lane];assert len(order)==len(set(order))==len(ops)
    pubs={}
    for i,(_,_,_,slot,_,_)in enumerate(ops):
        if slot:assert slot not in pubs and slot>=width;pubs[slot]=order[i]
    edges={};owners={};credits={};idx=0
    for w,lane in enumerate(lanes):
        for j,item in enumerate(lane):
            t,k=item
            i,a,b,slot,mask,state=ops[idx];assert i==idx and 0<=a<=b<=len(waits);idx+=1
            ps={pubs[x] for x in waits[a:b]}
            while mask:
                dist=65-mask.bit_length();assert 0<dist<=min(j,16)
                ps.add(lane[j-dist]);mask^=1<<(64-dist)
            # Distances 17..33 generate all distances >=17 by transitivity,
            # exactly the retired prefix guaranteed by the lookahead bound.
            ps.update(lane[max(j-33,0):max(j-16,0)])
            edges[item]=ps;owners[item]=w;credits[item]=state|1<<w
            if not k:assert not slot and owners[(t,1)]==w
    topo=list(TopologicalSorter(edges).static_order());ordered={};available={};index={k:i for i,k in enumerate(order)}
    for item in topo:
        t,k=item;bits=0;state=credits[item]
        for p in edges[item]:bits|=ordered[p]|1<<index[p];state|=available[p]
        if k:
            need=sum({1<<(b%width) for b in range(g.width)if (g.state[t]>>b)&1}) if label!='joint'else (1<<width)-1
        else:need=(1<<width)-1
        assert state&need==need,(label,item,state,need)
        ordered[item]=bits;available[item]=state
    matched=0
    for item in order:
        t,k=item
        if k:continue
        expected=next(x['after']for x in targets if x['id']==t)
        for p in expected:
            assert ordered[item]&(1<<index[(p,1)]),('tail',item,p)
            matched+=1
    current=[[x for x in lane if x[1]] for lane in lanes]
    current_deps={x:v for x,v in edges.items() if x[1]};assert all(y[1] for v in current_deps.values() for y in v)
    return dict(check=witness.check(g,info,current,current_deps,targets),taps=matched,slots=len(pubs),state=len(available))

if __name__=='__main__':
    src,stage=sys.argv[1:];root=P/'evidence'/stage
    data=(X/src/'graph.pkl').read_bytes();assert hashlib.sha256(data).hexdigest()==json.loads((P/'evidence'/src/'extraction.json').read_text())['inputs']
    g,info,_=pickle.loads(data);del data
    plans=json.loads((root/'plans.json').read_bytes());taps=json.loads((root/'forward.json').read_bytes())['targets']
    report={}
    for name,raw in plans.items():
        report[name]=check(g,info,name,raw,taps if name=='timed' else []);print('witness',name,report[name]['state'],flush=True)
    (E/'proof.json').write_text(json.dumps(report,indent=1))
