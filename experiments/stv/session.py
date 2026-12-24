"""Fresh private children of a checked live DUT/NEMU image. Never restore a queue."""
from base import *
import socket, struct, statistics, contextlib

WARM=16000
SPAN=512
START=WARM+100
class Parent:
    def __init__(self,exe,name,n,share,meet):
        self.name=name;self.root=OUT/name;self.root.mkdir()
        self.sock,child=socket.socketpair();self.sock.settimeout(135);self.io=self.sock.makefile('rb')
        env=dict(GSIM_MT_CPU_AFFINITY='off',GSIM_MT_EXECUTOR='dense',GSIM_THREADS=str(LANES),
                 GSIM_PHYSICAL='4',DIFFTEST_N=str(n),GSIM_OVERLAP='0',GSIM_DIFF_BATCH='0',GSIM_EARLY_BODY='0',
                 STV_WARM=str(START),STV_SPAN=str(SPAN),STV_CONTROL=str(child.fileno()),HOME=str(self.root),TMPDIR=str(self.root))
        env.update(STV_SHARED=str(share),STV_MEET=str(meet))
        cmd=[str(exe),'-i',str(verified(A['apps'][name])),'--diff',str(verified(A['nemu'])),'-b','0','-e','0','-C',str(WARM+SPAN)]
        self.launch=time.monotonic_ns()
        with (self.root/'warm.log').open('xb')as log:
            self.p=sp.Popen(cmd,cwd=self.root,env=os.environ|env,pass_fds=(child.fileno(),share,meet),stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT)
        child.close();save(self.root/'launch.json',dict(argv=cmd,env=env,pid=self.p.pid))
    def ready(self):
        response=self.io.readline().decode().split()
        if response!=['ready',str(START)]:
            print((self.root/'warm.log').read_text(errors='replace')[-1000:]);raise RuntimeError(response)
        print('ready',self.name,START,round((time.monotonic_ns()-self.launch)/1e9,3),flush=True)
    def issue(self,key,mode,window,workers,slot,audit):
        self.dest=self.root/key;self.dest.mkdir()
        self.send=f'{self.dest} {mode} {window} {workers} {slot} {int(audit)}'
        self.sock.sendall((self.send+'\n').encode())
    def finish(self):
        raw=self.io.readline().decode().split()
        if not raw or raw[0]!='done' or int(raw[2]):
            log=self.dest/'emu.log'
            if log.exists():print(log.read_text(errors='replace')[-1460:])
            raise RuntimeError((self.name,self.send,raw))
        return dict(app=self.name,folder=str(self.dest),request=self.send,pid=int(raw[1]),issued=int(raw[3]),finished=int(raw[4]))
    def close(self):
        self.sock.shutdown(socket.SHUT_WR);self.io.close();self.sock.close();self.p.wait(timeout=8)


def verify(row,diagnostic,calllist,n):
    d=Path(row['folder']);text=(d/'emu.log').read_text(errors='replace')
    assert 'EXCEEDING CYCLE/INSTR LIMIT' in text and not any(x in text for x in ('ABORT','HIT BAD TRAP','mismatch')),text[-720:]
    pc=re.search(r'LIMIT at pc = (0x[0-9a-f]+)',text)[1]
    stats=(d/'stats.tsv').read_text().splitlines();begin,end,steps,span=map(int,stats[0].split()[1:]);assert span==SPAN and steps==WARM+SPAN+104,steps
    totals=Counter()
    for line in stats[1:]:
        kind,worker,*values=line.split();assert kind in ('worker','mask')
        keys=('main','forward1','forward2','intra','fused','promoted','rejected','dual','vector') if kind=='worker' else (
            'idle','only0','only1','both','detect_bytes','propagate_edges','changed','skipped','detect_ns','propagate_ns','carry_ns')
        totals.update(dict(zip(keys,map(int,values),strict=True)))
    row.update(counts=dict(totals),model_steps=steps,window_start=begin,window_end=end,elapsed=(end-begin)*1e-9,wall=(row['finished']-row['issued'])*1e-9)
    fields={x:int(re.search(r' '+x+r'=(\d+)',text)[1])for x in ('instructions','packets','checks','fused','tail')}
    assert fields['instructions'] and fields['checks'] and (n!=1 or fields['checks']>=fields['packets'])
    instr,cycles=map(lambda s:int(s.replace(',','')),re.search(r'instrCnt = ([\d,]+), cycleCnt = ([\d,]+)',text).groups())
    assert cycles==WARM+SPAN
    row['endpoint']=dict(fields,pc=pc,instr=instr,cycles=cycles)
    if diagnostic:
        paths=[d/f'{stem}.bin'for stem in ('state','events','nstep')];count=steps-START
        events=struct.Struct('<'+'Q'*(7+3*len(calllist)))
        assert paths[0].stat().st_size==count*32 and paths[1].stat().st_size==count*events.size
        frames=list(events.iter_unpack(paths[1].read_bytes()));assert all(v[0]==START+i+1 for i,v in enumerate(frames))
        diff=list(struct.iter_unpack('<4Q',paths[2].read_bytes()));assert diff and all(enabled for step,k,enabled,rc in diff)
        summary=dict(frames=count,calls=len(diff),commits=sum(q[1]for q in frames),empty=sum(q[1]==0 for q in frames),multi=sum(q[1]>1 for q in frames),max_commit=max(q[1]for q in frames),exceptions=sum(q[3]for q in frames),interrupts=sum(q[4]for q in frames),traps=sum(q[5]for q in frames),nstep=dict(Counter(k for step,k,enabled,rc in diff)),events={s:sum(q[9+3*j]for q in frames)for j,s in enumerate(calllist)})
        assert summary['commits']>0
        row.update(coverage=summary,streams={p.name:sha(p)for p in paths})
    return row


def compare(row,ref,calls):
    if 'streams' in row:
        for key,val in row['streams'].items():
            if ref['streams'][key]!=val:
                a,b=[(Path(z['folder'])/key).read_bytes() for z in (ref,row)]
                width=8*(7+3*len(calls)) if key=='events.bin' else 32
                idx=next((j for j,pair in enumerate(zip(a,b)) if pair[0]!=pair[1]),min(len(a),len(b)))
                raise RuntimeError((key,'first different row',idx//width+1,'app',row['app'],row['request']))
    assert ref['endpoint']==row['endpoint'],(row['endpoint'],ref['endpoint'])


def run_group(parents,key,mode,w,cpu,audit,calls,n,expected):
    rows=[];first=time.monotonic_ns();parallel=mode not in ('base','stock','time')
    shared=mode in ('shared','simd','sparse','detect')
    for idx,p in enumerate(parents):
        p.issue(key,mode,w,cpu,idx if shared else 0,audit)
        if not parallel:rows.append(p.finish())
    if parallel:rows=[p.finish()for p in parents]
    last=time.monotonic_ns()
    for row in rows:
        verify(row,audit,calls,n)
        if row['app'] not in expected:expected[row['app']]=row
        else:compare(row,expected[row['app']],calls)
    counts=sum((Counter(r['counts'])for r in rows),Counter())
    elapsed=sum(r['elapsed']for r in rows)
    if parallel:
        assert max(r['window_start']for r in rows)<min(r['window_end']for r in rows)
        elapsed=(max(r['window_end']for r in rows)-min(r['window_start']for r in rows))*1e-9
    if not mode=='stock':assert counts['main']==len(rows)*N*(SPAN+4)
    if shared:assert counts['dual']==(N-len(EXTERNAL|DIAGNOSTIC))*(SPAN+4)
    if mode in ('simd','sparse','detect'):assert counts['vector']>0
    if mode in ('sparse','detect'):
        masks=sum(counts[x]for x in ('idle','only0','only1','both'))
        assert masks*2==counts['forward1']+counts['forward2']+counts['skipped']
        assert counts['skipped']==(counts['idle']*2+counts['only0']+counts['only1']if mode=='sparse'else 0)
        assert counts['only0']+counts['only1'] and counts['propagate_edges']
    batch=dict(label=key,mode=mode,window=w,elapsed=elapsed,wall=(last-first)*1e-9,rows=rows,counts=dict(counts))
    save(OUT/(key+'.json'),batch)
    print(key,round(batch['elapsed'],5),rows[0]['endpoint'],rows[0]['counts'],flush=True)
    return batch


def experiment(path,kind,n,gate):
    build=load(path/'built.json');audit=kind=='gate';exe=path/('check' if audit else 'native');assert sha(exe)==build['models'][exe.name]
    expected={}
    if not audit:
        previous=load(gate/'passed.json');assert previous['build']==build and previous['n']==n
        expected=previous['reference']
    modes=[('stock',1,4),('base',1,4),('time',2,4),('time',3,4)]
    apps=('coremark',)
    if build['phase']>=2:
        apps=('coremark','microbench')
        modes=[('stock',1,4),('base',1,4),('separate',1,2),('shared',1,4),('simd',1,4)]
    if build['phase']==3:
        modes=[('stock',1,4),('simd',3,4),('detect',3,4),('sparse',3,4)]
    episodes=[]
    with contextlib.ExitStack()as scope:
        parents=[];share=os.memfd_create('stv-rtl');scope.callback(os.close,share)
        peers=socket.socketpair()
        for peer in peers:scope.callback(peer.close)
        for idx,name in enumerate(apps):
            p=Parent(exe,name,n,share,peers[idx].fileno());scope.callback(p.close);parents.append(p)
        for p in parents:p.ready()
        for block in range(1 if audit else 2):
            for j,(mode,w,cpu)in enumerate(modes if not block else reversed(modes)):
                key=f'b{block}-{j}-{mode}{w}'
                os.ftruncate(share,0)
                episodes.append(run_group(parents[::-1] if block else parents,key,mode,w,cpu,audit,build['events'],n,expected))
    document=dict(build=build,n=n,start=START,span=SPAN,reference=expected,episodes=episodes)
    if not audit:
        document['mean']={m+str(w):statistics.mean(z['elapsed']for z in episodes if z['mode']==m and z['window']==w)for m,w,_ in modes}
        print(document['mean'])
    save(OUT/('passed.json' if audit else 'results.json'),document)
if __name__=='__main__':
    experiment(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),Path(sys.argv[4])if len(sys.argv)>4 else None)
