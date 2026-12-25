"""Postprocess only complete, uncontented, paired services. Never combine policies."""
from collections import defaultdict
from pathlib import Path
import csv, hashlib, json, os, statistics, sys

P=Path(os.environ['P']);E=Path(os.environ['EVID']);D=P/'evidence'
sys.path.insert(0,str(P/'trees/verify/scripts/flow'))
import stats

def load(path):return json.loads(path.read_bytes())
def lines(path):return [json.loads(x)for x in path.read_text().splitlines()]
def save(fn,obj):
    with (E/fn).open('x')as f:json.dump(obj,f,indent=1);f.write('\n')
def csvout(fn,rows):
    with (E/fn).open('x') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def collect(gate,primary,confirmation):
    meta=[]
    for name in (gate,primary,confirmation):
        r=load(D/name/'post.json');assert r['rc']==0 and not r['reason'] and not r['swap']
        assert r['logsha']==hashlib.sha256((D/name/'output.log').read_bytes()).hexdigest()
        meta.append(load(D/name/('passed.json' if name==gate else 'completed.json')))
    g,m,c=meta;w=g['width'];cfg=g['spec']
    assert [z['phase'] for z in meta]==['gate','main','confirm']
    assert all(all(d[k]==g[k]for k in ('width','build','spec','references'))for d in meta)
    traces=lines(D/gate/'gate.jsonl');assert len(traces)==g['jobs']
    cases=defaultdict(set);trace=[]
    for trial in traces:
        cases[trial['case'],trial['policy']].add(trial['arm'])
        for r in trial['rows']:
            x=r['check'];assert x['ok'] and x['same_diff'] and x['hashes']['reference']==x['hashes']['actual']
            assert x['counts']['reference_nstep_records']==x['counts']['actual_nstep_records']>0
            if trial['arm']=='serial':
                ep=r['endpoint'];v=x['coverage'];trace.append(dict(width=w,policy=trial['policy'],app=r['app'],frames=v['frames'],commits=v['commits'],empty=v['empty'],multi=v['multi'],nstep=x['counts']['actual_nstep_records'],pc=ep['pc'],instructions=ep['instructions'],packets=ep['packets'],checks=ep['checks'],tail=ep['tail'],cycles=ep['cycles']))
    paths=[str(D/s/'runs.jsonl')for s in (primary,confirmation)]
    probes=lines(D/primary/'probes.jsonl');rows=stats.load_rows(paths)
    assert len(rows)+len(probes)==m['jobs']+c['jobs']
    report=stats.analyze(rows,paths);save(f'paired{w}.json',report)
    blocks=defaultdict(dict);effects=[];times=[];counters=[]
    for r in rows:
        assert r['width']==w and r['cycles']==cfg['span']
        assert all(not any(k['counts'].values())for k in r['rows'])
        assert all(g['references'][r['policy']][k['app']]['endpoint']==k['endpoint']for k in r['rows'])
        blocks[r['policy'],r['case'],r['phase'],r['block']][r['arm']]=r
    expected={(pol,a) for pol in cfg['single'] for a in cfg['apps']}|{('strict','batch')}
    assert {(a,b)for a,b,_,_ in blocks}==expected
    median=statistics.median
    for pol,case in sorted(expected):
        batch=case=='batch';arms=cfg['batch'] if batch else cfg['single'][pol];base=arms[0]
        assert cases[case,pol]==(set(arms) if batch else set(arms)|{'serial'})
        groups={}
        for phase in ('aa','main','confirm'):
            groups[phase]=[blocks[pol,case,phase,b]for b in range(cfg[phase])]
            assert all(set(group)==({base,'repeat'} if phase=='aa' else set(arms)) for group in groups[phase])
        assert sum(1 for a,b,_,_ in blocks if (a,b)==(pol,case))==sum(map(len,groups.values()))
        for ph in ('main','confirm'):
            for arm in arms:
                sel=[block[arm]for block in groups[ph]]
                times.append(dict(width=w,policy=pol,case=case,phase=ph,arm=arm,
                    wall_ms=median(r['wall_ns']for r in sel)/1e6,steady_ms=median(r['span_ns']for r in sel)/1e6,
                    jobs_s=median(1e9*len(r['items'])/r['wall_ns']for r in sel),
                    kcycles_s=median(1e6*len(r['items'])*cfg['span']/r['span_ns']for r in sel),
                    **{a+'_ms':median(r['items'][a]for r in sel)/1e6 if a in sel[0]['items'] else ''for a in cfg['apps']}))
        comparisons=[(base,a)for a in arms[1:]]
        if batch:comparisons.append(('separate','joint'))
        else:
            comparisons.extend(('dense',a) for a in arms if a not in (base,'dense'))
            comparisons.append(('tail','slack'))
            if 'detect' in arms:comparisons.append(('detect','sparse'))
        for key in ('wall_ns','span_ns'):
            noise=max(abs(q['repeat'][key]/q[base][key]-1)for q in groups['aa'])
            for ref,arm in comparisons:
                pairs=[[q[ref][key]/q[arm][key] for q in groups[p]]for p in ('main','confirm')]
                gain=[100*(median(r)-1)for r in pairs];wins=sum(x>1 for rs in pairs for x in rs)
                clear=all(min(rs)>1 and median([1-1/x for x in rs])>noise for rs in pairs)
                effects.append(dict(width=w,policy=pol,case=case,metric=key,ref=ref,arm=arm,
                    aa_max_pct=100*noise,main_speedup_pct=gain[0],confirm_speedup_pct=gain[1],wins=wins,
                    pairs=sum(map(len,pairs)),primary_confirmed=(clear and ref==base),all_factors=json.dumps(pairs)))
    for probe in probes:
        t=probe['counts'];steps=cfg['span']+cfg['drain'];assert t['waits']==steps*w
        counters.append(dict(width=w,case=probe['case'],arm=probe['arm'],probe_cycles=steps,**t))
    print('width',w,'checked',sum(len(t['rows'])for t in traces),'samples',len(rows),'probes',len(probes),'confirmed:',[(e['case'],e['policy'],e['metric'],e['arm']) for e in effects if e['primary_confirmed']])
    return trace,times,effects,counters

if __name__=='__main__':
    assert len(sys.argv)>1 and (len(sys.argv)-1)%3==0
    batches=[collect(*sys.argv[i:i+3])for i in range(1,len(sys.argv),3)]
    for name,parts in zip(('checks','times','effects','probes'),zip(*batches)):
        csvout(name+'.csv',[row for part in parts for row in part])
