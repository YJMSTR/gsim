"""Single-model phases, under the original shared experiment guard only."""
from contextlib import ExitStack
import json, os, re, socket, subprocess, sys
from frontend import P, X, E, OUT, width, read, sha
sys.path.insert(0,str(P/'trees/engine/experiments/ind'))
import bench as b

def train(stage):
    proof=read(b.prior(stage)/'trainer.json');exe=X/stage/'train'
    assert proof['width']==width and sha(exe)==proof['exe']
    start=b.START-8192
    layout=None
    for name in b.APPS:
        folder=OUT/name;folder.mkdir()
        flags=dict(HOME=folder,TMPDIR=folder,GSIM_THREADS=width,GSIM_MT_CPU_AFFINITY='auto',
                   GSIM_MT_EXECUTOR='dense',DIFFTEST_N=1,GSIM_DIFF_BATCH=0,PH_FIRST=start,PH_STOP=b.START)
        env={k:str(v) for k,v in flags.items()}
        # The driver drains four clocks. These are not included in the profile.
        cmd=[str(exe),'-i',b.verified(b.src['apps'][name]),'--diff',b.verified(b.src['nemu']),'-b','0','-e','0','-C',str(b.spec['warm']-4)]
        log=E/(name+'.log')
        with log.open('xb') as f:
            code=subprocess.run(cmd,cwd=folder,env=os.environ|env,stdout=f,stderr=subprocess.STDOUT).returncode
        text=log.read_text(errors='replace')
        if code:raise RuntimeError((name,code,text[-1200:]))
        assert 'EXCEEDING CYCLE/INSTR LIMIT' in text and not any(x in text for x in ('ABORT','HIT BAD TRAP','mismatch','failed to pin'))
        diff=dict((k,int(v))for k,v in re.findall(r'(\w+)=(\d+)',re.search(r'\[diff\] (.*)',text)[1]))
        assert diff['n']==1 and diff['checks']==diff['packets']>0
        stats=(folder/'stats.txt').read_text().split();print(name,*stats,flush=True)
        assert int(stats[2])==b.START-start
        here=(folder/'layout.txt').read_text(); assert layout is None or layout==here;layout=here
        b.save(E/(name+'.json'),dict(width=width,argv=cmd,env=env,diff=diff,stats=stats,source=proof,changes=sha(folder/'changes.bin')))
    (E/'layout.txt').write_text(layout)

def measure(stage,gate,phase):
    assert phase in ('gate','main','confirm','probe')
    audit=phase=='gate'
    compiled=read(b.prior(stage)/'built.json')
    assert compiled['width']==width
    exe=X/stage/('checked' if audit else 'native')
    assert sha(exe)==compiled['images'][exe.name]
    if audit:
        args={'PH_NEED':(X/compiled['plan']/'all.bin','needs'),
              'PH_PATTERN':(X/compiled['reduce']/'prediction','pattern')}
        for key,(path,digest) in args.items():
            assert sha(path)==compiled[digest]
            os.environ[key]=str(path)
        refs={}
    else:
        passed=read(b.prior(gate)/'passed.json')
        assert passed['compiled']==compiled and passed['spec']==b.spec
        refs=passed['refs']
    pools={}
    serial=0
    def sample(kind,block,name,arm):
        nonlocal serial
        serial+=1
        client=pools[name]
        client.prepare(f'{serial:03}-{kind}-{block}-{arm}',arm,width,0,kind=='probe')
        start=b.clock()
        client.send();row=client.finish()
        wall=b.clock()-start
        b.inspect(row,'strict',arm)
        ep=row['endpoint']
        assert ep['n']==1 and ep['checks']==ep['packets']>0
        if arm=='serial':
            row['worker_ids']=[0]
            refs[name]=dict(folder=row['folder'],endpoint=ep)
        if audit:
            row['check']=b.compare(refs[name],row,compiled['events'])
            assert row['check']['ok'] and row['check']['counts']['actual_nstep_records']==b.SPAN+3
        assert ep==refs[name]['endpoint'],(name,ep,refs[name])
        if kind=='probe':
            c=row.pop('counts')
            assert c['ran']+c['tested']==(b.SPAN+4)*compiled['tasks']
            names='native_tasks unused0 eligible unused1 specialized unused2 direct_miss q_miss tiles bank_ns unused3 unused4 spin_ns guard_ns task_ns unused5 unused6 active_ns'.split()
            row['profile']={key:c[old] for key,old in zip(names,b.COUNTERS,strict=True) if not key.startswith('unused')}
            print(name,row['profile'],flush=True)
        span=row['end']-row['begin']
        record=dict(phase=kind,block=block,case=name,arm=arm,width=width,cycles=b.SPAN,
                    wall_ns=wall,span_ns=span,rows=[row])
        logfile='gate' if audit else 'probes' if kind=='probe' else 'runs'
        with (E/(logfile+'.jsonl')).open('a')as fp:print(json.dumps(record,separators=(',',':')),file=fp)
        print(kind,block,name,arm,'verified' if audit else round(1e6*b.SPAN/span,3),flush=True)
    with ExitStack() as scope:
        fd=os.memfd_create('ind-unused')
        scope.callback(os.close,fd)
        left,right=socket.socketpair();scope.enter_context(left);scope.enter_context(right)
        for name in b.APPS:
            client=pools[name]=b.Parent(exe,'strict',name,fd,left.fileno());scope.callback(client.close)
            client.ready()
        if audit:
            for name in b.APPS:
                for arm in ('serial','flow','phase'):sample(phase,0,name,arm)
        elif phase=='probe':
            for name in b.APPS:sample(phase,0,name,'phase')
        else:
            for kind in (('aa','main') if phase=='main' else ('confirm',)):
                for block in range(b.spec[kind]):
                    flip=bool(block%2)^(kind=='confirm')
                    for i,name in enumerate(b.APPS[::-1] if flip else b.APPS):
                        arms=['flow','phase']
                        if flip^bool(i):arms.reverse()
                        for arm in arms:
                            sample(kind,block,name,arm)
                            if kind=='aa':sample(kind,block,name,arm)
    b.save(E/('passed.json' if audit else 'completed.json'),dict(compiled=compiled,spec=b.spec,refs=refs,jobs=serial))

if __name__=='__main__':
    assert read(E/'pre.json')['individual_pinning'] and len(os.sched_getaffinity(0))==width
    if len(sys.argv)==2:train(sys.argv[1])
    else:measure(*sys.argv[1:])
