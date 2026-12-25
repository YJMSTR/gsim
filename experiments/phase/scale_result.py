"""Assemble a per-width report from complete, admitted, independently repeated cells."""
import csv,json,sys
from frontend import E,P,width,read,sha,binary
from fold import prior


def summarize(tag,*overrides):
    shard=f'{tag}W{width}';echo=f'{tag}E{width}';base=f'{tag}D{width}'
    source=read(prior(f'{tag}Cross{width}')/'cross.json')
    assert source['width']==width and (source['shard'],source['echo'])==(shard,echo)
    cores=source['worker'][echo];assert len(set(cores))==width
    assert len(overrides) in (0,3,4)
    probe_name=overrides[3] if len(overrides)==4 else echo+'Probe'
    overrides=overrides[:3]
    cells=list(zip(overrides or (shard,echo,base),[(None,shard),(None,echo),(shard,echo)],strict=True))
    rows=[];proof={};resources={};cost={}
    def stage(name,pinned=False):
        folder=prior(name);pre=read(folder/'pre.json');post=read(folder/'post.json')
        assert pre['width']==width and len(pre['locks'])==5 and len(set(pre['locks']))==5
        assert pre['limits']['memory.max']==str(16<<30) and pre['limits']['memory.swap.max']=='0'
        if pinned:
            assert pre['individual_pinning'] and pre['cores']==cores and pre['peers']==[v+192 for v in cores]
        assert not post['events']['max'] and not post['swap'] and not post['events']['oom_kill']
        resources[name]=dict(seconds=round(post['seconds'],3),high=post['group_max_sampled'],paused=(folder/'pauses.jsonl').exists())
        return folder
    for key,(left,right) in cells:
        for label in ('Main','Confirm'):
            name=key+label;s=stage(name,True);argv=read(s/'pre.json')['args']
            assert not resources[name]['paused']
            assert argv[-3:]==([left+'Gate',right+'Gate',label.lower()] if left else [right+'Build',right+'Gate',label.lower()])
            raw=s/('direct.jsonl' if left else 'runs.jsonl');proof[name]=sha(raw)
            for line in raw.read_text().splitlines():
                r=json.loads(line);a,=r['rows']
                assert r['width']==width and r['cycles']==1024 and a['worker_ids']==list(range(width))
                assert a['endpoint']==source['cross'][r['case']]['endpoint']
        report=stage(key+'Pairs');assert read(report/'pre.json')['args'][-2:]==[key+'Main',key+'Confirm']
        path=report/('direct.csv' if left else 'pairs.csv');proof[key+'Pairs']=sha(path)
        with path.open()as f:results=list(csv.DictReader(f))
        assert len(results)==4 and {(v['case'],v['metric'])for v in results}=={(a,b) for a in source['cross'] for b in ('span_ns','wall_ns')}
        a,b=('baseline','candidate') if left else ('flow','phase')
        for v in results:
            assert int(v['width'])==width and int(v['cycles'])==1024
            rows.append(dict(width=width,case=v['case'],metric=v['metric'],before=left or binary,after=right,
                        **{f'{k}_{d}_khz':round(float(v[f'{k}_{arm}_khz']),4) for k in ('main','confirm') for d,arm in (('before',a),('after',b))},
                        **{k:round(float(v[k]),3) for k in ('main_gain_pct','confirm_gain_pct','aa_pct')},
                        wins=int(v['main_wins'])+int(v['confirm_wins']),accepted=v['accepted']=='True',
                        minimum_khz=round(float(v[f'min_{b}_khz']),4)))
    for k in ('IR','Host','Train','Activity','Fold','Plan','Code','Base','W','Map','Tiles'):
        name=f'{tag}{k}{width}';stage(name,k in ('Train','Activity'));cost[k]=resources[name]['seconds']
    for name in (shard,echo):
        stage(name+'Gate',True);stage(name+'Audit');stage(name+'Build');cost[name+'Build']=resources[name+'Build']['seconds']
    shadow=read(stage(echo+'Shadow')/'echo.json');probe=stage(probe_name,True)
    assert read(probe/'pre.json')['args'][-3:]==[echo+'Build',echo+'Gate','probe']
    meta=read(prior(echo+'Build')/'built.json');skips={}
    for line in (probe/'probes.jsonl').read_text().splitlines():
        r=json.loads(line);a,=r['rows'];app=r['case'];s=a['profile'];hit=shadow[app]
        assert a['endpoint']==source['cross'][app]['endpoint'] and s['native_tasks']+s['eligible']==meta['tasks']*1028
        skips[app]=dict(dense_per_clock=s['native_tasks']/1028,qualified_per_clock=s['eligible']/1028,
                         fallback_per_clock=round((s['eligible']-s['specialized'])/1028,3),
                         eligible_reuse=meta['echo']['count'],checked_skips=sum(hit['hits'].values()),
                         skip_weight_per_clock=round(hit['work']/1028))
    assert set(skips)==set(source['cross'])
    with (E/'summary.csv').open('x')as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');out.writeheader();out.writerows(rows)
    (E/'evidence.json').write_text(json.dumps(dict(frequency='original',width=width,cores=cores,resources=resources,
              stage_seconds=cost,coverage=skips,inputs=proof,checks=source['counts'],summary=sha(E/'summary.csv')),indent=2))
    print('cost',cost,'coverage',skips);print((E/'summary.csv').read_text())

if __name__=='__main__':summarize(*sys.argv[1:])
