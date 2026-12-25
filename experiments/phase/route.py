"""Offline critical-path estimates from warmup alone. Never a speed sample."""
import json,sys
from graphlib import TopologicalSorter
from frontend import E,X,read,sha,width
from fold import prior
from plan import graph_data,placement
from mosaic import transfer


def rank(parents,owner,work,local=False):
    order=list(TopologicalSorter(dict(enumerate(parents))).static_order());tail=[0]*len(work)
    elapsed=tail.copy();prev=[None]*len(work)
    for t in order:
        start,u=max(((elapsed[u]+(0 if local else transfer(owner[t],owner[u])),u) for u in parents[t]),default=(0,None))
        elapsed[t]=start+work[t];prev[t]=u
    for t in reversed(order):
        for u in parents[t]:tail[u]=max(tail[u],tail[t]+work[t]+(0 if local else transfer(owner[t],owner[u])))
    limit=max(elapsed);sink=elapsed.index(limit);path=[]
    while sink is not None:path.append(sink);sink=prev[sink]
    path.reverse()
    return dict(span=limit,compute=sum(work[t] for t in path),path=path,
                remote=sum(owner[t]!=owner[p] for p,t in zip(path,path[1:])),far=sum(owner[t]//8!=owner[p]//8 for p,t in zip(path,path[1:])),
                near=[i for i in order if elapsed[i]+tail[i]>=limit-1000])


def examine(base):
    image=read(prior(base+'Gate')/'passed.json')['compiled'];assert image['width']==width
    spec=image['mosaic'];folder=prior(image['plan']);assert read(folder/'witness.json')['check']['ok']
    cost=read(folder/'schedule.json')['cost'];profile=read(prior(spec['calibration'])/'profile.json');assert profile['digest']==sha(X/profile['image']/'native')
    g,info,_,original=graph_data();_,reduced=placement.reduce_edges(g.parents)
    current=[[t for t,k in row]for row in read(folder/'dispatch.json')['lanes']]
    output={}
    for name,lanes in [('original',original),('domain',current)]:
        owner={t:w for w,row in enumerate(lanes) for t in row};assert len(owner)==len(g.parents)
        prefix=[s.copy()for s in reduced];fixed=[s.copy()for s in reduced]
        for lane in lanes:
            for i,t in enumerate(lane):
                if i:fixed[t].add(lane[i-1])
                if i>16:prefix[t].update(lane[max(0,i-33):i-16])
        for workload,c in [('shared',cost),*((a,r['cost'])for a,r in profile['apps'].items())]:
            load=[sum(c[i]for i in row)for row in lanes]
            summary=dict(avg=sum(load)//width,peak=max(load),minimum=min(load),load=load,
                         naked=rank(reduced,owner,c,True),dag=rank(reduced,owner,c),
                         prefix=rank(prefix,owner,c),fifo=rank(fixed,owner,c))
            output[name+'/'+workload]=summary
            print(name,workload,'lane avg/peak',summary['avg'],summary['peak'],
                  'naked/dag/prefix/fifo',*[summary[k]['span']for k in ('naked','dag','prefix','fifo')])
            if workload=='shared':
                for k in ('prefix','fifo'):
                    path=summary[k]['path']
                    print(k,'length/remote/far',len(path),summary[k]['remote'],summary[k]['far'],'largest',[(t,c[t],owner[t],'effect'if t in g.effects else 'fixed' if t in g.fixed else 'pure')for t in sorted(path,key=lambda t:-c[t])[:9]])
    (E/'rates.json').write_text(json.dumps(output))

if __name__=='__main__':examine(sys.argv[1])
