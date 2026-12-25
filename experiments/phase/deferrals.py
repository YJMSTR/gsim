"""Unscored, full-span activity on exactly the native images of a completed gate."""
from contextlib import ExitStack
import json,os,socket,sys
from frontend import P,X,E,width,read,sha
from fold import prior
from measure import b


def collect(group,arm):
    folder=prior(group+'Gate'+arm);p=read(folder/'pass.json');spec=p['spec']
    pre=read(E/'pre.json');assert pre['individual_pinning'] and pre['cores']==spec['cores']==sorted(os.sched_getaffinity(0))
    assert p['audit']['ok'] and sha(folder/'runs.jsonl')==p['raw'] and spec['span']==100000
    assert spec['build']==group+'Build' and spec['app']=='coremark'
    build=prior(spec['build']);doc=read(build/'stride.json');meta=doc['recipes'][arm]
    exe=X/build.name/(arm+'-native');assert sha(exe)==spec['images'][arm]['native']
    b.START=spec['reset'];b.SPAN=spec['span'];b.LAST=b.START+b.SPAN+spec['drain']
    b.spec.update(warm=0,span=b.SPAN);assert not b.spec['queue'] and b.spec['variants']['strict']['DIFFTEST_N']==1
    with ExitStack() as scope:
        key=os.memfd_create('profile');scope.callback(os.close,key)
        a,z=socket.socketpair();scope.enter_context(a);scope.enter_context(z)
        c=b.Parent(exe,'strict',spec['app'],key,a.fileno());scope.callback(c.close);c.ready()
        c.prepare('sample','phase',width,0,True);c.send();row=c.finish();b.inspect(row,'strict','phase')
    assert row['endpoint']==p['reference']['endpoint'] and row['worker_ids']==list(range(width))
    counters=row['counts'];ticks=b.SPAN+spec['drain'];assert counters['ran']+counters['tested']==ticks*meta['tasks']
    results=[];total=fast=0;path=P/row['folder']/'tasks.tsv'
    for line in path.read_text().splitlines():
        t,n,k,body,guards=map(int,line.split());assert n==ticks and t==len(results) and 0<=k<=n
        total+=n;fast+=k;results.append((t,body/n,guards/n,k/n))
    assert total==ticks*meta['tasks'] and fast==counters['skipped']
    eligible=counters['tested'];misses=eligible-fast
    summary=dict(arm=arm,eligible=eligible//ticks,misses_per_tick=misses/ticks,miss_rate=misses/eligible,
                 direct_misses=counters['checks']/ticks,q_rows_rejected=counters['hits']/ticks,
                 cpu_us_per_lane={name:counters[key]/ticks/width/1000 for name,key in
                                  [('bank','computed'),('spin','spin'),('checks','detection'),('body','task'),('active','active')]})
    print('DEFERRALS',summary,flush=True)
    b.save(E/'profile.json',dict(summary=summary,row=row,source=sha(path),spec=spec,
        tasks=sorted(results,key=lambda r:r[1]+r[2],reverse=True)))


if __name__=='__main__':
    group,arm,mode=sys.argv[1:];assert mode=='gate';collect(group,arm)
