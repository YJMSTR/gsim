"""Compare two successive calibration horizons with and without grouped validation."""
import csv,itertools,json,sys
from collections import defaultdict
from frontend import P,X,OUT,E,read,sha,width
from fold import prior
sys.path.insert(0,str(P/'STRIDE'))
from replicate import replicate,calc,COLS
from check_events import verify_gate


def grid(old,new):
    controls={};inputs={};recipes={};images={};order=[]
    for group in (old,new):
        stage=group+'Build';src=prior(stage);doc=read(src/'stride.json')
        r,q,s,t=doc['labels'];assert t==group and width==doc['width']
        assert doc['recipes'][t]['quill']['parent']==s
        assert doc['recipes'][t]['plan']==doc['recipes'][s]['plan']
        assert read(prior(t+'Audit')/'frame-audit.json')['ok']
        assert read(prior(t+'Gate')/'passed.json')['compiled']==doc['recipes'][t]
        assert read(prior(t+'Shadow')/'echo.json')==read(prior(s+'Shadow')/'echo.json')
        current=dict(runtime=doc['runtime'],observer=doc['observer'],
                     quill=q,relay=r,base=doc['images'][r])
        if not controls:
            controls=current;order.append(r);images[r]=doc['images'][r];recipes[r]=doc['recipes'][r]
        assert controls==current and recipes[r]==doc['recipes'][r]
        for path,h in doc['inputs'].items():assert inputs.setdefault(path,h)==h
        for name in (s,t):
            assert name not in order;order.append(name)
            images[name]=doc['images'][name];recipes[name]=doc['recipes'][name]
            for tag,h in images[name].items():
                path=X/stage/(name+'-'+tag);assert sha(path)==h
                (OUT/path.name).symlink_to(path)
    reference=doc['reference']
    original=read(prior(old+'Build')/'stride.json')['reference']
    if reference!=original:
        ref=read(prior(reference+'Build')/'stride.json')
        assert ref['reference']==original and ref['width']==width
        assert ref['images'][r]==images[r] and ref['recipes'][r]==recipes[r]
    assert len(order)==5
    assert recipes[order[1]]['plan']!=recipes[order[3]]['plan']
    assert read(prior(recipes[order[3]]['training'])/'calibration.json')['early']==recipes[order[1]]['training']
    report=dict(width=width,labels=order,inputs=inputs,images=images,recipes=recipes,
                controls=[old,new],reference=reference,**controls)
    (E/'stride.json').write_text(json.dumps(report,indent=1));print('GRID',order)


def compare(stage):
    doc=read(prior(stage)/'evidence.json');spec=doc['spec'];ref=doc['reference']
    data=read(prior(spec['build'])/'stride.json');prefix=spec['build'].removesuffix('Build')
    assert data['width']==width and spec['images']==data['images'] and spec['arms']==['original',*data['labels']]
    _,s,t,h,q=data['labels'];hits={};rows=replicate(stage)
    for name in (s,t,h,q):
        folder=prior(prefix+'Gate'+name);out=verify_gate(folder,spec,ref,width,name,data['recipes']);hits[name]=out['hits']
    assert hits[s]==hits[t] and hits[h]==hits[q]
    records=defaultdict(lambda:defaultdict(list))
    for key in doc['stages']:
        for row in map(json.loads,(prior(key)/'runs.jsonl').read_text().splitlines()):
            trial=row['row'];assert trial['endpoint']==ref['endpoint']
            assert not any(trial['counts'].values()) and trial['env']['DIFFTEST_N']=='1'
            records[row['phase']][row['arm']].append(dict(wall_ns=trial['finished']-trial['issued'],span_ns=trial['end']-trial['begin']))
    for a,b in itertools.combinations((s,t,h,q),2):
        for metric in ('wall_ns','span_ns'):
            item=calc(records,spec['span'],a,b,metric)
            rows.append(dict(baseline=a,candidate=b,width=width,metric=metric,**item))
            if metric=='wall_ns':print('GRID',a,b,item)
    with (E/'pairs.csv').open('x',newline='') as f:
        out=csv.DictWriter(f,fieldnames=COLS,lineterminator='\n');out.writeheader();out.writerows(rows)
    print('REPORT',stage,sha(E/'pairs.csv'))


if __name__=='__main__':
    if len(sys.argv)==2:compare(sys.argv[1])
    else:grid(*sys.argv[1:])
