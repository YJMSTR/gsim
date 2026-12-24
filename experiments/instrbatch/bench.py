#!/usr/bin/env python3
"""Run short, equal-work KMHv3 jobs. No model generation or Linux guest."""
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import time

root=Path(os.environ['XB_HOME'])
out=Path(os.environ['XB_EVIDENCE'])
setup=json.loads((root/'evidence/frozen.json').read_text())
exe=Path(sys.argv[1]).resolve()
cycles=int(sys.argv[2]);action=sys.argv[3];reverse=len(sys.argv)>4
apps=['coremark','microbench'];procs={};rows=[]
if reverse:apps.reverse()
if action in ('sample','pipeline','batch','ahead','control'):
    modes=[(apps[0],4,1 if action=='control'else 64,int(action in ('pipeline','batch','ahead')))]
elif action in ('serial','parallel','pool','queue'):
    width={'serial':4,'parallel':2,'pool':1,'queue':4}[action]
    modes=[(a,width,1,0)for a in apps*(2 if action in ('pool','queue') else 1)]
else:raise ValueError(action)
mask=sorted(os.sched_getaffinity(0));assert len(mask)==4
cgroup=Path('/sys/fs/cgroup'+Path('/proc/self/cgroup').read_text().strip().split('::')[1]);memory=cgroup/'memory.current'
sha=hashlib.sha256(exe.read_bytes()).hexdigest();peak=int(memory.read_text());jobs=[]
for app,workers,n,pipe in modes:
    wd=out/(app if len(jobs)<2 else app+'-2');wd.mkdir()
    cmd=[str(exe),'-i',setup['apps'][app]['path'],'--diff',setup['nemu']['path'],'-b','0','-e','0','-C',str(cycles)]
    env=dict(GSIM_THREADS='48',GSIM_PHYSICAL=str(workers),GSIM_MT_EXECUTOR='dense',GSIM_MT_CPU_AFFINITY='off',DIFFTEST_N=str(n),GSIM_OVERLAP=str(pipe),TMPDIR=str(wd),HOME=str(wd),PWD=str(wd))
    env['GSIM_DIFF_BATCH']=str(int(action in ('batch','ahead')))
    env['GSIM_EARLY_BODY']=str(int(action=='ahead'))
    jobs.append(dict(cmd=cmd,app=app,workers=workers,n=n,pipeline=pipe,wd=str(wd),env=env))
(out/'commands.json').write_text(json.dumps(jobs,indent=2))
start=time.monotonic_ns()
with selectors.DefaultSelector() as sel:
    for i,job in enumerate(jobs):
        wd=Path(job['wd'])
        with (wd/'run.log').open('xb')as f:
            t=time.monotonic_ns();p=subprocess.Popen(job['cmd'],cwd=wd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=os.environ|job['env'])
        procs[p.pid]=(p,job,t);sel.register(os.pidfd_open(p.pid),selectors.EVENT_READ,p.pid)
        if action in ('parallel','pool') and i+1<len(jobs):continue
        while procs:
            peak=max(peak,int(memory.read_text()))
            for key,_ in sel.select(.02):
                pid,status,ru=os.wait4(key.data,0);now=time.monotonic_ns();p,j,t=procs.pop(pid);p.returncode=os.waitstatus_to_exitcode(status);sel.unregister(key.fd);os.close(key.fd)
                rows.append(dict(app=j['app'],wd=j['wd'],rc=p.returncode,pid=pid,cpu_s=ru.ru_utime+ru.ru_stime,wall_s=(now-t)*1e-9,launch_ns=t,exit_ns=now,max_rss_kib=ru.ru_maxrss,workers=j['workers'],n=j['n'],pipeline=j['pipeline']))
wall=(now-start)*1e-9
for r in rows:
    text=(Path(r['wd'])/'run.log').read_text(errors='replace');print(r['app'],text[-700:],flush=True)
    assert not r['rc'] and 'Difftest enabled.' in text and 'EXCEEDING CYCLE/INSTR LIMIT' in text and 'ABORT'not in text
    def find(pat):return re.search(pat,text)[1]
    r['pc']=find(r'LIMIT at pc = (0x[0-9a-f]+)');r['host_ms']=int(find(r'Host time spent: ([\d,]+)ms').replace(',',''))
    r['guest_instr']=int(find(r'instrCnt = ([\d,]+)').replace(',',''));r['cycles']=int(find(r'cycleCnt = ([\d,]+)').replace(',',''));assert r['cycles']==cycles
    for k in ('instructions','packets','checks','fused','tail','initiated','helper_state_ready_before_next_step'):
        r[k]=int(find(' '+k+r'=(\d+)'))
    assert r['instructions']>0 and r['checks']>0 and (r['n']!=1 or r['checks']==r['packets'])
    if action=='ahead':
        r['windows']=int(find(r' windows=(\d+)'))
        r['pure_tasks']=int(find(r' pure_tasks=(\d+)'))
    if action in ('batch','ahead'):
        for k in ('dispatches','queued_frames','queued_instructions','max_frames'):
            r[k]=int(find(' '+k+r'=(\d+)'))
        assert r['queued_instructions']>0 and r['max_frames']>1
    r['micro_test']='input *test*' in text
assert len(rows)==len(modes)
if action in ('parallel','pool'):assert max(r['launch_ns'] for r in rows)<min(r['exit_ns']for r in rows)
result=dict(mode=action,binary=sha,mask=mask,order=apps,wall_s=wall,apps_per_s=len(rows)/wall,cycles_per_s=cycles*len(rows)/wall,peak_bytes=peak,jobs=rows)
(out/'result.json').write_text(json.dumps(result,indent=2));print(action,wall,result['apps_per_s'],peak)
