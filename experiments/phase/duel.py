"""Direct comparison between separately gated images. No overlapping samples."""
from contextlib import ExitStack
import csv,json,os,socket,sys
from emit import P,E,X,width,prior,read,sha
import phase_pairs as statistics
import bench as b


def run(left,right,phase):
    assert phase in ('main','confirm') and read(E/'pre.json')['individual_pinning']
    assert len(os.sched_getaffinity(0))==width
    images={};endpoints={};plans={}
    assert left!=right
    for name,gate in [('baseline',left),('candidate',right)]:
        passed=read(prior(gate)/'passed.json');meta=passed['compiled']
        assert passed['spec']==b.spec and meta['width']==width
        audit=read(prior(gate.removesuffix('Gate')+'Audit')/'frame-audit.json')
        assert audit['ok'] and audit['stage']==gate
        build=read(prior(gate)/'pre.json')['args'][-3]
        exe=X/build/'native';assert sha(exe)==meta['images']['native']
        assert meta==read(prior(build)/'built.json')
        assert read(prior(meta['plan'])/'witness.json')['check']['ok']
        images[name]=exe;plans[name]=meta
        for app in b.APPS:
            ep=passed['refs'][app]['endpoint']
            assert ep==endpoints.setdefault(app,ep)
    assert all(plans['baseline'][k]==plans['candidate'][k] for k in ('width','training','pattern','layout','kept','tasks','events'))
    assert plans['baseline']['images']['native']!=plans['candidate']['images']['native']
    with ExitStack()as ctx,(E/'direct.jsonl').open('x')as out:
        fd=os.memfd_create('driver');ctx.callback(os.close,fd)
        a,z=socket.socketpair();ctx.enter_context(a);ctx.enter_context(z)
        clients={};serial=0
        for key,exe in images.items():
            b.E=E/key
            for app in b.APPS:
                parent=b.Parent(exe,'strict',app,fd,a.fileno());ctx.callback(parent.close)
                parent.ready();clients[key,app]=parent
        for group in (('aa','main') if phase=='main' else ('confirm',)):
            for block in range(b.spec[group]):
                swap=bool(block%2)^(group=='confirm')
                for idx,app in enumerate(b.APPS[::-1] if swap else b.APPS):
                    order=list(images)
                    if swap^bool(idx):order.reverse()
                    for key in order:
                        for _ in range(2 if group=='aa' else 1):
                            serial+=1;client=clients[key,app]
                            client.prepare(f'{serial:03}-{group}-{block}', 'phase',width,0,False)
                            start=b.clock();client.send();row=client.finish();wall=b.clock()-start
                            b.inspect(row,'strict',key)
                            assert row['endpoint']==endpoints[app] and row['worker_ids']==list(range(width))
                            rec=dict(phase=group,block=block,case=app,arm=key,width=width,cycles=b.SPAN,
                                     span_ns=row['end']-row['begin'],wall_ns=wall,rows=[row])
                            print(json.dumps(rec,separators=(',',':')),file=out,flush=True)
    b.save(E/'direct.json',dict(plans=plans,refs=endpoints,jobs=serial))


def pair(main,confirm):
    samples=[];tags=[]
    for stage,groups,size in [(main,('aa','main'),32),(confirm,('confirm',),8)]:
        root=prior(stage);summary=read(root/'direct.json');assert summary.pop('jobs')==size
        tags.append(summary);batch=[]
        for line in (root/'direct.jsonl').read_text().splitlines():
            r=json.loads(line)
            # Positional adapter for the pre-registered estimator. The raw data
            # and all reported headings identify the actual two programs.
            r['arm']={'baseline':'flow','candidate':'phase'}[r['arm']]
            assert r['width']==width and r['cycles']==b.SPAN and len(r['rows'])==1
            batch.append(statistics._validate_sample(r,groups,stage))
        assert len(batch)==size;samples.append(batch)
    assert tags[0]==tags[1]
    rows=statistics.analyze_groups(*samples);assert len(rows)==4
    with (E/'direct.csv').open('x')as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow([k.replace('flow_khz','baseline_khz').replace('phase_khz','candidate_khz')for k in statistics.FIELDS])
        for row in rows:
            writer.writerow([row[k]for k in statistics.FIELDS])
            print('candidate vs baseline',row['width'],row['case'],row['metric'],*[round(row[k],2)for k in ('aa_pct','main_gain_pct','confirm_gain_pct')],row['main_wins'],row['confirm_wins'],row['accepted'])

if __name__=='__main__':
    if len(sys.argv)==4:run(*sys.argv[1:])
    else:pair(*sys.argv[1:])
