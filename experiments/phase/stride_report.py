"""Recompute paired gains from cold wall times, never from short windows."""
import csv,json,sys
from collections import defaultdict
from statistics import median
from frontend import P,E,width,read,sha
from fold import prior
from stride_run import sequence


def report(stages):
    records={};reference=None
    for phase,stage in zip(('aa','main','confirm'),stages,strict=True):
        folder=prior(stage);meta=read(folder/'pass.json');spec=meta['spec'];arms=spec['arms'];pre=read(folder/'pre.json')
        assert meta['phase']==phase and meta['arm']=='all' and meta['raw']==sha(folder/'runs.jsonl')
        assert pre['cores']==spec['cores'] and len(pre['cores'])==width and pre['individual_pinning'] and len(pre['locks'])==5
        assert pre['limits']['memory.max']==str(16<<30) and pre['limits']['memory.swap.max']=='0' and not (folder/'pauses.jsonl').exists()
        identity=(spec,meta['reference']);reference=reference or identity;assert identity==reference
        rows=[json.loads(line) for line in (folder/'runs.jsonl').read_text().splitlines()]
        assert len(rows)==meta['jobs']==2*len(arms)
        group=records[phase]=defaultdict(list);prev=0
        for (block,arm),entry in zip(sequence(arms,phase),rows,strict=True):
            assert (entry['phase'],entry['block'],entry['arm'],entry['case'],entry['cycles'])==(phase,block,arm,spec['app'],spec['span'])
            row=entry['row'];assert row['endpoint']==meta['reference']['endpoint'] and row['issued']>prev
            assert row['issued']<=row['begin']<row['end']<=row['finished'] and row['env']['DIFFTEST_N']=='1' and row['env']['GSIM_DIFF_BATCH']=='0'
            assert entry['wall_ns']==row['finished']-row['issued'] and entry['span_ns']==row['end']-row['begin']
            assert row['argv'][-2:]==['-C',str(spec['span'])] and row['worker_ids']==list(range(width))
            prev=row['finished'];group[arm].append(entry)
    rows=[]
    for metric in ('wall_ns','span_ns'):
        def times(phase,arm):return [r[metric] for r in records[phase][arm]]
        def noise(arm):
            a,b=times('aa',arm);return abs(a/b-1)*100
        for arm in arms:
            values={};aa=max(noise('original'),noise(arm));wins=0;clear=True
            for phase in ('main','confirm'):
                xs=times(phase,'original');ys=times(phase,arm);wins+=sum(x>y for x,y in zip(xs,ys))
                clear &= 100*median(1-y/x for x,y in zip(xs,ys))>aa
                values[phase+'_s']=median(ys)/1e9;values[phase+'_khz']=1e6*spec['span']/median(ys)
                values[phase+'_gain_pct']=100*median(x/y-1 for x,y in zip(xs,ys))
            row=dict(width=width,app=spec['app'],cycles=spec['span'],metric=metric,arm=arm,**values,aa_pct=aa,wins=wins,accepted=wins==4 and clear)
            rows.append(row);print('LONG',width,metric,arm,round(row['main_khz'],4),round(row['confirm_khz'],4),round(aa,2),wins,row['accepted'])
    with (E/'summary.csv').open('x')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (E/'evidence.json').write_text(json.dumps(dict(stages=stages,spec=spec,reference=reference[1]),indent=1))

if __name__=='__main__':report(sys.argv[1:])
