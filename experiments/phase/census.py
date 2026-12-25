"""Off-line attribution for instrumented passes only; never a throughput metric."""
from collections import Counter
from pathlib import Path
import json,sys
from frontend import P,E,X,read,width
from fold import prior

def census(stage):
    ev=prior(stage); doc=read(ev/'completed.json')['compiled'];plan=read(prior(doc['plan'])/'guard.json')
    assert doc['width']==width==plan['width']
    status={}; modules={}; reduced={}
    for f in sorted((X/doc['reduce']).glob('*.map')):
        with f.open() as stream:
            for line in stream:
                if line[0]=='T':
                    _,key,*a=line.split();status[int(key)]=a[-1];modules[int(key)]=f.stem
                if line[0]=='A':
                    _,key,*a=line.split();reduced[int(key)]=tuple(map(int,a))
    facts={}
    for s in (ev/'probes.jsonl').read_text().splitlines():
        row=json.loads(s);info=row['rows'][0];stats=info['profile'];name=row['case'];folder=P/info['folder']
        units=[list(map(int,line.split())) for line in (folder/'tasks.tsv').read_text().splitlines()]
        assert len(units)==len(plan['tasks']); full=row['cycles']+4
        weight=Counter();totals=Counter();weights=[0]*width;cpu=[0]*width;tasks=[]
        for (i,c,k,direct,after,loads),(t,runs,fast,elapsed,check) in zip(plan['tasks'],units,strict=True):
            assert i==t and runs==full
            weights[c]+=(after if after else direct);cpu[c]+=elapsed+check
            reason=status[t];label=reason if reason!='ok' else ('miss' if fast==0 else 'mixed' if fast<runs else 'hit')
            weight[label]+=elapsed;totals[label]+=1
            tasks.append(dict(id=t,unit=modules[t],worker=c,ns=round(elapsed/full,1),check=round(check/full,1),
                              runs=runs,fast=fast,kind=label,original=direct,residual=after,assumed=loads,counts=reduced.get(t)))
        assert sum(weight.values())==stats['task_ns']
        tasks.sort(key=lambda t:t['ns']+t['check'],reverse=True)
        for k in ('task_ns','active_ns','spin_ns','bank_ns','guard_ns'):
            stats[k]=round(stats[k]/full/1e3,2)
        d=dict(cumulative_worker_us=stats,classes=totals,compute_us={k:round(v/full/1e3,2)for k,v in weight.items()},
               core_us=[round(k/full/1e3,2) for k in cpu],ir=weights)
        print(name,d);print('top',[(v['id'],v['kind'],v['ns'],v['check']) for v in tasks[:12]])
        facts[name]=dict(**d,tasks=tasks)
    (E/'census.json').write_text(json.dumps(facts,indent=1))

if __name__=='__main__':census(sys.argv[1])
