"""Per-layout states must match local serial. Ordered I/O and NEMU are layout-independent."""
import json,sys
from frontend import P,E,X,read,sha,width,original
from fold import prior


def compare(shard,echo):
    cfg=read(P/'protocol.json');length=cfg['span']+cfg['drain'];base=read(prior(shard+'Build')/'built.json')
    assert base['width']==width and base['layout']=='lane'
    assert read(P/'evidence'/original/'extraction.json')['width']==width
    assert read(prior(base['plan'])/'witness.json')['check']['physical_lanes']==width
    hits=read(prior(echo+'Shadow')/'echo.json');assert set(hits)==set(cfg['apps'])
    refs={};frames={};counts={};worker={}
    for name,w in [('ec3a',16),(shard,width),(echo,width)]:
        gate=prior(name+'Gate');doc=read(gate/'passed.json');meta=doc['compiled']
        assert doc['spec']==cfg and meta['width']==w and meta['events']==30
        image=read(gate/'pre.json')['args'][-3];assert meta==read(prior(image)/'built.json')
        for arm,h in meta['images'].items():assert sha(X/image/arm)==h
        if name==echo:
            tiles=read(prior(meta['echo']['stage'])/'tiles.json')
            assert meta['echo']['threshold']==3 and tiles['base']==base
            assert all(meta[k]==base[k] for k in ('pattern','needs','plan','reduce','backend','overlay','tasks','training'))
        audit=read(prior(name+'Audit')/'frame-audit.json');assert audit['ok'] and audit['stage']==name+'Gate'
        mask=read(gate/'pre.json')['cores'];assert len(mask)==w
        worker[name]=mask;counts[name]={};seen=set()
        for line in (gate/'gate.jsonl').read_text().splitlines():
            rec=json.loads(line);app=rec['case'];arm=rec['arm'];key=(app,arm)
            assert rec['width']==w and rec['cycles']==cfg['span'] and key not in seen;seen.add(key)
            row,=rec['rows'];assert row['check']['ok'];d=P/row['folder']
            ep=row['endpoint'];assert ep['n']==1 and ep['checks']==ep['packets']>0
            value=dict(endpoint=ep,**{kind:sha(d/(kind+'.bin')) for kind in ('ordered','events','nstep')})
            ref=refs.setdefault(app,(value,d))
            if ref[0]!=value:
                for kind,size in (('ordered',40*(1+meta['events'])),('events',8*(7+3*meta['events'])),('nstep',32)):
                    if ref[0][kind]==value[kind]:continue
                    a,b=[(q/(kind+'.bin')).read_bytes()for q in (ref[1],d)]
                    idx=next((j for j,(x,y) in enumerate(zip(a,b))if x!=y),min(len(a),len(b)))
                    raise ValueError((app,name,arm,kind,'first different record and byte',divmod(idx,size)))
                raise ValueError((app,name,arm,ep,ref[0]['endpoint']))
            state=sha(d/'state.bin');assert frames.setdefault((app,w),state)==state
            c=audit['groups'][app]['arms'][arm]['counts']
            assert c['frames']==length and c['nstep_k']=={'1':length-1} and c['nstep_records']==length-1
            if arm=='phase':counts[name][app]=[c['frames'],c['nstep_records'],ep['checks']]
        assert seen=={(app,arm) for app in cfg['apps'] for arm in ('serial','flow','phase')}
    assert worker[shard]==worker[echo]
    doc=dict(width=width,reference='ec3a',shard=shard,echo=echo,worker=worker,counts=counts,
             cross={app:x[0] for app,x in refs.items()},states={f'{k[0]}-{k[1]}':v for k,v in frames.items()})
    (E/'cross.json').write_text(json.dumps(doc,indent=2));print('PASS',counts)

if __name__=='__main__':compare(*sys.argv[1:])
