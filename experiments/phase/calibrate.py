"""Observe pre-window task times of a gated native image, never a scoring frame."""
from contextlib import ExitStack
import os,socket,sys
from frontend import P,E,X,read,sha,width
from fold import prior
from host import sources
import bench as b


def calibrate(stage):
    assert read(E/'pre.json')['individual_pinning'] and len(os.sched_getaffinity(0))==width
    meta=read(prior(stage)/'built.json');gate=stage.removesuffix('Build')+'Gate'
    assert read(prior(gate)/'passed.json')['compiled']==meta and meta['width']==width
    assert read(prior(gate.removesuffix('Gate')+'Audit')/'frame-audit.json')['ok']
    exe=X/stage/'native';assert sha(exe)==meta['images']['native']
    # Parent and inspect share these module-local bounds. Stop at the same
    # cycle as the sealed PH warmup profile, including the four drain clocks.
    clocks=b.SPAN+b.spec['drain'];stop=b.START
    b.spec['warm']-=clocks;b.START-=clocks;b.LAST=stop
    assert b.START==b.spec['warm']+b.spec['reset'] and b.LAST-b.START==clocks
    data={}
    for app in b.APPS:
        with ExitStack()as scope:
            fd=os.memfd_create('calibrate');scope.callback(os.close,fd)
            a,z=socket.socketpair();scope.enter_context(a);scope.enter_context(z)
            c=b.Parent(exe,'strict',app,fd,a.fileno());scope.callback(c.close);c.ready()
            c.prepare('cost','phase',width,0,True);c.send();row=c.finish();b.inspect(row,'strict','phase')
        actual=row['endpoint'];expected=read(prior(meta['training'])/(app+'.json'))['diff']
        assert actual['n']==1 and actual['checks']==actual['packets'] and all(actual[k]==v for k,v in expected.items())
        entries=(P/row['folder']/'tasks.tsv').read_text().splitlines();assert len(entries)==meta['tasks']
        costs=[]
        for i,line in enumerate(entries):
            t,n,fast,body,check=map(int,line.split());assert t==i and n==clocks and 0<=fast<=n
            costs.append(max(1,round((body+check)/n)))
        data[app]=dict(endpoint=actual,cost=costs)
        print(app,actual,'ns per clock sum',sum(costs),'max',max(costs),flush=True)
    b.save(E/'profile.json',dict(image=stage,digest=sha(exe),start=b.START,stop=stop,apps=data))

if __name__=='__main__':calibrate(sys.argv[1])
