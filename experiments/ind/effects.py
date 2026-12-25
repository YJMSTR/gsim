"""Report wall effects first. A/A noise is the worse endpoint, not a confidence bound."""
import csv
import json
import os
from pathlib import Path
from statistics import median
import sys

P, E = (Path(os.environ[k]) for k in ('P','EVID'))
sys.path.insert(0,str(P/'trees/engine/experiments/ind'))
from bench import prior, load, APPS, SPAN, spec


def write(name, rows):
    with (E/name).open('x') as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def data(folder, name):
    with (folder/(name+'.jsonl')).open() as f:
        for line in f:
            yield json.loads(line)


def main(gate, measured, repeat):
    gate, measured, repeat = map(prior,(gate,measured,repeat))
    accepted = load(gate/'passed.json')['identity']
    for d in (measured,repeat):
        assert load(d/'completed.json')['identity']==accepted
    checked = list(data(gate,'gate'))
    assert all(r['check']['coverage']['commits']>0 for x in checked for r in x['rows'])
    print('Checked windows',sum(len(x['rows']) for x in checked))
    probes=[]
    for row in data(measured,'probes'):
        entry={k:row[k] for k in ('case','arm','cell')}
        for j,key in enumerate(('same','far','state_same','state_far')):
            entry[key+'_stalls'],entry[key+'_ns']=row['bins'][2*j:2*j+2]
        probes.append(dict(entry,**row['counts']))
    write('probes.csv',probes)
    samples={}
    for d in (measured,repeat):
        for r in data(d,'runs'):
            key=(r['case'],r['arm'],r['cell'])
            index=(r['phase'],r['block'],r['rep'])
            assert index not in samples.setdefault(key,{})
            samples[key][index]=r
    print('Samples',len(samples),'cells',sum(map(len,samples.values())),'runs',len(probes),'probe groups')
    def get(k,field,phase,rep=0):
        return [samples[k][phase,b,rep][field] for b in range(spec[phase])]
    def noise(k,field):
        return max(abs(a/b-1) for a,b in zip(get(k,field,'aa'),get(k,field,'aa',1),strict=True))
    times=[]
    for k in samples:
        case,arm,cell=k
        for phase in ('main','confirm'):
            wall=median(get(k,'wall_ns',phase))
            items=get(k,'items',phase)
            row=dict(case=case,arm=arm,cell=cell,phase=phase,wall_ms=wall/1e6,
                     jobs_s=len(items[0])*1e9/wall,span_ms=median(get(k,'span_ns',phase))/1e6,
                     aa_wall=100*noise(k,'wall_ns'))
            for a in APPS:
                row[a+'_ms']=median(x[a] for x in items)/1e6 if a in items[0] else None
            times.append(row)
    write('times.csv',times)
    effects=[]
    def compare(label,a,b):
        assert a[0]==b[0]
        for field in ('wall_ns','span_ns'):
            aa=max(noise(a,field),noise(b,field))
            row=dict(case=a[0],metric=field,contrast=label,base=a[1]+a[2],candidate=b[1]+b[2],aa_pct=aa*100)
            ok=True
            for phase in ('main','confirm'):
                ratios=[x/y for x,y in zip(get(a,field,phase),get(b,field,phase),strict=True)]
                row[phase]=(median(ratios)-1)*100
                row[phase+'_wins']=sum(r>1 for r in ratios)
                row[phase+'_ratios']=';'.join(format(r,'.9f') for r in ratios)
                ok &= min(ratios)>1 and median([1-1/r for r in ratios])>aa
            row['accept']=ok
            effects.append(row)
            if ok and field=='wall_ns':
                print('Wall clears A/A',label,a,b,round(row['main'],2),round(row['confirm'],2))
    for case in [*APPS,'batch']:
        batch=case=='batch'
        for arm in (['joint'] if batch else ['dense','sparse','tail','slack']):
            for u,v,label in [('00','10','place_off'),('01','11','place_on'),('00','01','policy_sorted'),
                              ('10','11','policy_alt'),('00','11','combined')]:
                compare(label,(case,arm,u),(case,arm,v))
            for c in ('00','10','01','11'):
                compare('original',(case,'seq' if batch else 'flow','00'),(case,arm,c))
                if batch:
                    compare('process',(case,'separate','00'),(case,arm,c))
                elif arm!='dense':
                    compare('same_engine',(case,'dense',c),(case,arm,c))
        if batch:
            compare('process_vs_seq',(case,'seq','00'),(case,'separate','00'))
    write('effects.csv',effects)
    print('Span =',SPAN,'customer clocks. Positive and negative comparisons retained.')


if __name__=='__main__':
    main(*sys.argv[1:])
