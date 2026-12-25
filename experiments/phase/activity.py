"""Deployment-independent warmup activation survey. Store offsets, not values."""
import os,subprocess,sys,re,json
from frontend import P,E,X,OUT,read,sha,width
from host import src,build,sources,link
import bench as b
assert read(E/'pre.json')['individual_pinning'] and len(os.sched_getaffinity(0))==width
obs,host,ld,kept=sources()
build.compile_one(('activity',src/'activity.cpp','gsim',[]))
code=link('capture',ld,[OUT/'activity.o']);info={}
for app in b.APPS:
    path=OUT/app;path.mkdir();end=b.START;first=end-513
    flags=dict(GSIM_THREADS=width,GSIM_MT_CPU_AFFINITY='auto',GSIM_MT_EXECUTOR='dense',GSIM_DIFF_BATCH=0,DIFFTEST_N=1,HOME=path,TMPDIR=path,ACC_FIRST=first,ACC_LAST=end)
    cmd=[str(OUT/'capture'),'-i',b.verified(b.src['apps'][app]),'--diff',b.verified(b.src['nemu']),'-b','0','-e','0','-C',str(b.spec['warm']-4)]
    log=E/(app+'.log')
    with log.open('xb')as f:subprocess.run(cmd,env=os.environ|{k:str(x)for k,x in flags.items()},cwd=path,stdout=f,stderr=subprocess.STDOUT,check=True)
    text=log.read_text();assert 'EXCEEDING CYCLE/INSTR LIMIT' in text and not any(s in text for s in ('failed to pin','mismatch','HIT BAD TRAP','ABORT'))
    diff={k:int(v)for k,v in re.findall(r'(\w+)=(\d+)',re.search(r'\[diff\] (.*)',text)[1])};assert diff['n']==1 and diff['packets']==diff['checks']>0
    lo,hi,count,changed=map(int,(path/'totals').read_text().split());assert count==512
    print(app,lo,hi,count,changed/count,diff,flush=True)
    info[app]=dict(diff=diff,argv=cmd,first=first,end=end,lo=lo,hi=hi,count=count,changed=changed,sha256=sha(path/'toggle.bin'))
b.save(E/'profile.json',dict(width=width,kept=kept,code=code,apps=info))
