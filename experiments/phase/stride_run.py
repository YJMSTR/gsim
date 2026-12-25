"""Strict full-length trials. Each timed row includes its own exec and exit."""
import json,os,struct,subprocess,sys
from frontend import X,E,OUT,P,width,read,sha
from fold import prior
from host import sources
import bench as b


def start(exe,app,mode,folder,span,oracle):
    if oracle is not None:
        trace=OUT/folder.name;trace.mkdir();folder.symlink_to(trace,target_is_directory=True)
    else:folder.mkdir()
    opt=dict(HOME=str(folder),TMPDIR=str(folder),GSIM_MT_EXECUTOR='dense',GSIM_MT_CPU_AFFINITY='auto',
             GSIM_DIFF_BATCH='0',DIFFTEST_N='1',GSIM_THREADS=str(width),STV_FROM_RESET=mode,
             STV_WARM=str(b.START),STV_SPAN=str(span))
    assert not {'LAS_ORACLE','STV_CONTROL','PH_PATTERN','PH_NEED'}.intersection(os.environ)
    if oracle is not None:opt.update(oracle)
    args=[str(exe),'-i',b.verified(b.src['apps'][app]),'--diff',b.verified(b.src['nemu']),'-b','0','-e','0','-C',str(span)]
    env=os.environ|opt
    with (folder/'emu.log').open('xb') as log:
        begin=b.clock();p=subprocess.Popen(args,cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        rc=p.wait();end=b.clock()
    if rc:raise RuntimeError((folder,rc,(folder/'emu.log').read_text(errors='replace')[-2000:]))
    row=dict(app=app,argv=args,env=opt,folder=str(folder.relative_to(P)),pid=p.pid,issued=begin,finished=end)
    b.inspect(row,'strict',mode)
    assert row['worker_ids']==list(range(width)) and row['endpoint']['checks']==row['endpoint']['packets']>0
    assert all(not v for v in row['counts'].values()) and not (folder/'tasks.tsv').exists()
    if oracle is None:assert not any((folder/key).exists() for key in ('state.bin','ordered.bin','nstep.bin','reuse.tsv'))
    return row


def sequence(arms,phase):
    if phase=='aa':
        for arm in arms:
            for _ in range(2):yield 0,arm
    else:
        assert phase in ('main','confirm')
        for i in range(2):
            for arm in (arms[::-1] if bool(i)^(phase=='confirm') else arms):yield i,arm


def launch(prefix,app,span,which,phase):
    pre=read(E/'pre.json');assert pre['individual_pinning'] and pre['cores']==sorted(os.sched_getaffinity(0)) and len(pre['cores'])==width
    assert app in b.APPS and int(span) in (50000,100000)
    b.START=b.spec['reset'];b.SPAN=int(span);b.LAST=b.START+b.SPAN+b.spec['drain'];b.spec.update(warm=0,span=b.SPAN)
    assert b.spec['drain']==4 and b.spec['variants']['strict']=={'DIFFTEST_N':1} and not b.spec['queue']
    build=prefix+'Build';data=read(prior(build)/'stride.json');labels=data['labels'];assert data['width']==width and 'original' not in labels
    arms=['original',*labels];audit=phase=='gate'
    spec=dict(build=build,app=app,cores=pre['cores'],reset=b.START,drain=b.spec['drain'],span=b.SPAN,images=data['images'],arms=arms)
    frozen=labels[0];base=data['reference']
    def passed(arm):
        old=arm in ('original',frozen)
        directory=prior((base if old else prefix)+'Gate'+arm)
        doc=read(directory/'pass.json');sample=directory/'runs.jsonl'
        assert doc['arm']==arm and doc['phase']=='gate' and doc['raw']==sha(sample)
        if old:
            prev=doc['spec']
            assert prev['build']==base+'Build' and prev['arms'][:2]==['original',frozen]
            assert prev['images'][frozen]==spec['images'][frozen]
            for key in ('app','cores','reset','drain','span'):assert prev[key]==spec[key]
            row=json.loads(sample.read_bytes())['row']
            assert row['argv'][1:5]==['-i',b.verified(b.src['apps'][app]),'--diff',b.verified(b.src['nemu'])]
            assert sha(X/prev['build']/(frozen+'-checked'))==prev['images'][frozen]['checked']
            assert row['env']['STV_FROM_RESET']==('flow' if arm=='original' else 'phase')
            assert row['endpoint']==doc['reference']['endpoint']
        else:assert doc['spec']==spec
        assert doc['audit']['ok'] and doc['audit']['counts']['actual_nstep_records']==b.SPAN+3
        return doc['reference']
    if audit:
        assert which in labels[1:];ref=passed('original');assert passed(frozen)==ref
        order=[(0,which)]
    else:
        assert which=='all';ref=passed('original');assert all(passed(arm)==ref for arm in labels)
        order=list(sequence(arms,phase))
    tag='checked' if audit else 'native';images={}
    for label in labels:
        group=base+'Build' if label==frozen else build
        exe=images[label]=X/group/(label+'-'+tag);assert sha(exe)==data['images'][label][tag]
    with (E/'runs.jsonl').open('x')as stream:
        for i,(block,arm)in enumerate(order):
            label=labels[0] if arm=='original' else arm;meta=data['recipes'][label];oracle=None
            if audit:
                oracle={}
                for key,path,digest in [('PH_PATTERN',X/meta['reduce']/'prediction','pattern'),('PH_NEED',X/meta['plan']/'all.bin','needs')]:
                    assert sha(path)==meta[digest];oracle[key]=str(path)
                if ref:oracle['LAS_ORACLE']=str(P/ref['folder'])
            mode='flow' if arm=='original' else 'phase';folder=E/f'{i:02}-{arm}'
            row=start(images[label],app,mode,folder,b.SPAN,oracle)
            assert ref['endpoint']==row['endpoint'],(row['endpoint'],ref['endpoint'])
            wall=row['finished']-row['issued'];span_ns=row['end']-row['begin'];assert 0<span_ns<wall
            entry=dict(width=width,case=app,phase=phase,block=block,arm=arm,cycles=b.SPAN,wall_ns=wall,span_ns=span_ns,row=row)
            if audit:
                check=b.compare(ref,row,meta['events']);assert check['ok'] and check['coverage']['frames']==b.SPAN+4
                # Reset releases with an enabled nstep(0), then one step per
                # host call. The last drain clock exits without a callback.
                calls=b.SPAN+b.spec['drain']-1
                assert check['coverage']['nstep_actual']=={'0':1,'1':calls-1}
                assert check['counts']['actual_enabled_nstep']==calls
                for i,(tick,n,enabled,_) in enumerate(struct.iter_unpack('<4Q',(folder/'nstep.bin').read_bytes())):
                    assert (tick,n,enabled)==(b.START+1+i,int(i>0),1),(tick,n,enabled)
                if 'covenant' in meta:
                    source=prior(base+'Gate'+frozen)/'runs.jsonl'
                    control=P/json.loads(source.read_bytes())['row']['folder']
                    assert (control/'reuse.tsv').read_bytes()==(folder/'reuse.tsv').read_bytes()
                print('GATE',width,arm,check['counts'],row['endpoint'],flush=True)
            else:print('EXEC',width,phase,block,arm,f'wall {wall/1e9:.6f}s {1e6*b.SPAN/wall:.4f} kHz',flush=True)
            print(json.dumps(entry,separators=(',',':')),file=stream,flush=True)
    result=dict(spec=spec,reference=ref,arm=which,phase=phase,jobs=len(order),raw=sha(E/'runs.jsonl'))
    if audit:result['audit']=check
    b.save(E/'pass.json',result)

if __name__=='__main__':launch(*sys.argv[1:])
