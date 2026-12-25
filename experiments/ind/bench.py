"""Private checked images; benchmarks never run a checked/profiling binary."""
from collections import Counter
from contextlib import ExitStack
import hashlib, json, os, re, socket, subprocess, sys, time
from pathlib import Path

P,X,E=map(lambda k:Path(os.environ[k]),('P','X','EVID'))
sys.path.insert(0,str(P/'trees/verify/scripts/flow'))
import frames

def load(path): return json.loads(path.read_bytes())
def save(path,data):
    with path.open('x') as f:json.dump(data,f,indent=1);f.write('\n')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def verified(obj):
    p=Path(obj['path']);assert p.stat().st_size==obj['bytes'] and sha(p)==obj['sha256']
    return str(p)
def prior(stage):
    d=P/'evidence'/stage
    r=load(d/'post.json');assert r['rc']==0 and not r['reason'] and not r['swap']
    return d

W=int(os.environ['WIDTH']);spec=load(P/'protocol.json');src=load(P/'evidence/stv-source.json')
START=spec['warm']+spec['reset'];SPAN=spec['span'];LAST=START+SPAN+spec['drain']
APPS=spec['apps'];clock=time.monotonic_ns
COUNTERS='ran paired tested clean skipped saved checks hits issued computed overlap blocked spin detection task waits join active'.split()

class Parent:
    def __init__(self,exe,policy,name,shared,peer):
        self.name=name;self.policy=policy;self.root=E/policy/name;self.root.mkdir(parents=True)
        self.socket,child=socket.socketpair();self.socket.settimeout(180);self.io=self.socket.makefile('rb')
        params=dict(GSIM_MT_CPU_AFFINITY='auto',GSIM_MT_EXECUTOR='dense',GSIM_THREADS=W,
                    GSIM_DIFF_BATCH=spec['queue'],STV_CONTROL=child.fileno(),STV_SHARED=shared,
                    STV_MEET=peer,STV_WARM=START,STV_SPAN=SPAN,HOME=self.root,TMPDIR=self.root,
                    **spec['variants'][policy])
        env={k:str(v) for k,v in params.items()}
        cmd=[str(exe),'-i',verified(src['apps'][name]),'--diff',verified(src['nemu']),'-b','0','-e','0','-C',str(spec['warm']+SPAN)]
        self.launched=clock()
        with child,(self.root/'warm.log').open('xb') as log:
            self.p=subprocess.Popen(cmd,cwd=self.root,env=os.environ|env,pass_fds=(child.fileno(),shared,peer),
                                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        save(self.root/'launch.json',dict(argv=cmd,env=env,pid=self.p.pid))
    def ready(self):
        line=self.io.readline().decode().split()
        if line!=['ready',str(START)]:
            print((self.root/'warm.log').read_text(errors='replace')[-1600:]);raise RuntimeError((self.root,line))
        print('ready',self.root,round((clock()-self.launched)/1e9,3),flush=True)
    def prepare(self,key,mode,n,slot,probe):
        self.dest=self.root/key;self.dest.mkdir()
        self.message=f'{self.dest} {mode} {n} {slot} {int(probe)}\n'.encode()
    def send(self):self.socket.sendall(self.message)
    def finish(self):
        result=self.io.readline().decode().split()
        if len(result)!=5 or result[0]!='done' or int(result[2]):
            log=self.dest/'emu.log'
            if log.exists():print(log.read_text(errors='replace')[-1500:])
            raise RuntimeError((self.message,result))
        return dict(app=self.name,folder=str(self.dest.relative_to(P)),request=self.message.decode().strip(),
                    pid=int(result[1]),issued=int(result[3]),finished=int(result[4]))
    def close(self):
        self.io.close();self.socket.close()
        if sys.exc_info()[0] is not None:
            self.p.kill()
            self.p.wait()
        elif self.p.wait(timeout=10):
            raise RuntimeError(('parent',self.root,self.p.returncode))

def inspect(row,policy,arm):
    d=P/row['folder'];text=(d/'emu.log').read_text(errors='replace')
    assert 'EXCEEDING CYCLE/INSTR LIMIT' in text and not any(x in text for x in ('ABORT','HIT BAD TRAP','mismatch','failed to pin')),text[-1300:]
    pc=re.search(r'LIMIT at pc = (0x[0-9a-f]+)',text)[1]
    instr,cycles=[int(s.replace(',','')) for s in re.search(r'instrCnt = ([\d,]+), cycleCnt = ([\d,]+)',text).groups()]
    assert cycles==spec['warm']+SPAN
    def fields(tag):
        lines=re.findall(r'\['+tag+r'\] ([^\n]+)',text);assert len(lines)==1,lines
        return {k:int(v)for k,v in re.findall(r'(\w+)=(\d+)',lines[0])}
    diff=fields('diff');assert diff['instructions'] and diff['packets'] and diff['checks']
    assert diff['n']==spec['variants'][policy].get('DIFFTEST_N',0) and not any(fields('batch').values())
    if policy=='strict':assert diff['checks']>=diff['packets']
    if policy=='cycles':
        c=fields('cycle');assert c['period']==spec['variants'][policy]['DIFFTEST_CYCLES'] and c['cycle_boundaries']
        assert c['guest_clocks']==c['window_base']+c['open_clocks'] and c['dut_cycle_last']>=c['dut_cycle_first']
        diff['cycle']=c
    row['endpoint']=dict(diff,instr=instr,pc=pc,cycles=cycles)
    data=(d/'stats.tsv').read_text().splitlines();begin,end,steps,span=map(int,data[0].split()[1:])
    assert (steps,span)==(LAST,SPAN) and row['issued']<=begin<end<=row['finished'],data[0]
    totals=Counter();lanes=[]
    for line in data[1:]:
        kind,k,*values=line.split();assert kind=='worker';lanes.append(int(k))
        totals.update(dict(zip(COUNTERS,map(int,values),strict=True)))
    assert len(set(lanes))==len(lanes)==(W//2 if arm in ('joint','separate') else W)
    row.update(begin=begin,end=end,worker_ids=lanes,counts=dict(totals))

def compare(ref,actual,kinds):
    a,b=[P/r['folder'] for r in (ref,actual)]
    result=frames.compare(a,b,kinds,START,SPAN,same_diff=True)
    assert result['coverage']['commits']>0
    record=40*(1+kinds);left=(a/'ordered.bin').read_bytes();right=(b/'ordered.bin').read_bytes()
    assert len(left)==len(right)==record*(LAST-START)
    if left!=right:
        first=next(i for i,(x,y) in enumerate(zip(left,right)) if x!=y)
        raise RuntimeError(('ordered event',b,START+first//record+1,first%record))
    result['ordered']=hashlib.sha256(right).hexdigest();return result

class Trial:
    def __init__(self,tag,phase,gate=None):
        self.phase=phase;self.audit=phase=='gate';self.refs={};self.count=0
        assert phase in ('gate','main','confirm') and len(os.sched_getaffinity(0))==W
        assert load(E/'pre.json')['individual_pinning']
        self.build=load(prior('build'+tag)/str(W)/'built.json')
        plan_name,plan_width=self.build['plan'].split('/')
        assert plan_name.startswith('plan') and int(plan_width)==W
        proof=load(prior('proof'+plan_name[4:])/str(W)/'proof.json')
        assert all(proof[n]['check']['ok'] for n in ('normal','half','joint','timed'))
        assert proof['normal']['check']['physical_lanes']==W
        self.plan=load((P/'evidence'/self.build['plan'])/'plan.json')
        self.exe=X/('build'+tag)/str(W)/('checked' if self.audit else 'native')
        assert sha(self.exe)==self.build['models'][self.exe.name]
        if not self.audit:
            doc=load(prior(gate)/'passed.json');assert doc['build']==self.build and doc['spec']==spec and doc['width']==W
            self.refs=doc['references']
        self.pools={};self.share={}
    def setup(self,scope):
        # Prewarm unrelated parents on idle CPUs only. All six must be parked
        # in their control reads before issuing even the first measured job.
        for policy in spec['variants']:
            self.pools[policy]={};fd=self.share[policy]=os.memfd_create('ind-dut');scope.callback(os.close,fd)
            with ExitStack() as sockets:
                pair=socket.socketpair()
                for peer in pair:sockets.enter_context(peer)
                for app,peer in zip(APPS,pair,strict=True):
                    p=Parent(self.exe,policy,app,fd,peer.fileno());self.pools[policy][app]=p;scope.callback(p.close)
        for pool in self.pools.values():
            for p in pool.values():p.ready()
    def verify(self,row,mode,policy):
        inspect(row,policy,mode)
        app=row['app'];ref=self.refs.setdefault(policy,{})
        if app not in ref:
            assert self.audit and mode=='serial'
            canonical=self.refs['strict'].get(app,row)
            for key in ('pc','instr','cycles','instructions','packets','fused'):
                assert row['endpoint'][key]==canonical['endpoint'][key],(key,row['endpoint'],canonical['endpoint'])
            ref[app]=dict(folder=row['folder'],endpoint=row['endpoint'])
            row['cross_policy']=compare(canonical,row,len(self.build['events']))
        if self.audit:row['check']=compare(ref[app],row,len(self.build['events']))
        assert row['endpoint']==ref[app]['endpoint'],(row['request'],row['endpoint'],ref[app]['endpoint'])
    def job(self,phase,b,policy,case,arm,apps):
        base='seq' if case=='batch' else 'flow';mode=arm if arm!='repeat' else base
        parallel=mode in ('separate','joint');probe=phase=='probe'
        team=[self.pools[policy][a] for a in apps];self.count+=1
        key=f'{self.count:03d}-{phase}-{b}-{case}-{arm}'
        command={'seq':'flow','separate':'dense'}.get(mode,mode)
        n=W//2 if mode=='separate' else W
        if mode=='joint':os.ftruncate(self.share[policy],0)
        for j,p in enumerate(team):p.prepare(key,command,n,j if parallel else 0,probe)
        rows=[];first=clock()
        for p in team:
            p.send()
            if not parallel:rows.append(p.finish())
        if parallel:rows=[p.finish() for p in team]
        last=clock()
        for r in rows:self.verify(r,mode,policy)
        elapsed=sum(r['end']-r['begin'] for r in rows)
        if parallel:
            assert max(r['begin']for r in rows)<min(r['end']for r in rows)
            elapsed=max(r['end']for r in rows)-min(r['begin']for r in rows)
        items={r['app']:r['finished']-r['issued'] for r in rows}
        entry=dict(phase=phase,block=b,case=case,policy=policy,arm=arm,baseline=base,width=W,
                   wall_ns=last-first,span_ns=elapsed,items=items,cycles=SPAN,rows=rows)
        if probe:
            totals=Counter()
            for r in rows:totals.update(r['counts'])
            entry['counts']=dict(totals);nsteps=LAST-START
            assert totals['ran']+totals['hits']+totals['skipped']==len(rows)*self.plan['batch']['tasks']*nsteps
            if mode in ('detect','sparse'):assert totals['tested']==self.plan['selected']*nsteps
            if mode=='joint':assert totals['paired']==self.plan['batch']['coissued']*nsteps
        filename={'gate':'gate.jsonl','probe':'probes.jsonl'}.get(phase,'runs.jsonl')
        with (E/filename).open('a')as f:f.write(json.dumps(entry,separators=(',',':'))+'\n')
        print(key,policy,'ok',flush=True)
    def run(self):
        with ExitStack() as scope:
            self.setup(scope)
            for policy,arms in spec['single'].items():
                batch=policy=='strict'
                if self.audit:
                    for app in APPS:
                        for arm in ['serial']+arms:self.job('gate',0,policy,app,arm,[app])
                    if batch:
                        for b in range(2):
                            for arm in spec['batch']:self.job('gate',b,policy,'batch',arm,APPS[::-1] if b else APPS)
                    continue
                if self.phase=='main' and batch:
                    for app in APPS:
                        for arm in arms:
                            if arm!='flow':self.job('probe',0,policy,app,arm,[app])
                    for arm in ('separate','joint'):self.job('probe',0,policy,'batch',arm,APPS)
                for phase in (['aa','main'] if self.phase=='main' else ['confirm']):
                    for b in range(spec[phase]):
                        flip=(b%2==1)^(phase=='confirm');apps=APPS[::-1] if flip else APPS
                        for case in apps+(['batch'] if batch else []):
                            choices=spec['batch'] if case=='batch' else arms
                            if phase=='aa':choices=[choices[0],'repeat']
                            k=(b//2)%len(choices);order=choices[k:]+choices[:k]
                            for arm in order[::-1] if flip else order:
                                self.job(phase,b,policy,case,arm,apps if case=='batch' else [case])
        save(E/('passed.json' if self.audit else 'completed.json'),dict(width=W,build=self.build,spec=spec,
             references=self.refs,jobs=self.count,phase=self.phase))
        print('FINISHED',W,self.phase,self.count)

if __name__=='__main__':Trial(*sys.argv[1:]).run()
