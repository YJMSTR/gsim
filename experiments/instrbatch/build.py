#!/usr/bin/env python3
"""Relink prebuilt KMHv3 GSIM-MT tasks, never run the high-memory front end."""
import concurrent.futures as cf
import hashlib, json, os, subprocess as sp, sys, time
from pathlib import Path

root=Path(os.environ['XB_HOME']);out=Path(os.environ['XB_EVIDENCE']);src=Path(__file__).parent.resolve()
a=json.loads((root/'evidence/frozen.json').read_text());dt=root/'difftest';cs=dt/'src/test/csrc'
graph=Path(a['graph']['path']);assert hashlib.sha256(graph.read_bytes()).hexdigest()==a['graph']['sha256']
g=json.loads(graph.read_text());assert g['controller']==a['ctrl']['sha256']

def emit(f):
    owner=g['owner'];n=len(owner);lanes=g['lanes'];pred=[set()for _ in owner]
    for u,v,*_ in g['tokens']+g['local']+g['raw']+g['must']:pred[v].add(u)
    for row in lanes:
        for u,v in zip(row,row[1:]):pred[v].add(u)
    order=sorted(range(n),key=lambda t:(g['depth'][t],t));rank={v:i for i,v in enumerate(order)}
    # Use one deterministic order for opaque host transactions, never
    # reorder them across the hardware's dependencies.
    effects=[v for v in order if set(g['locks'][v]) & {'non_normal','opaque_call'}]
    for u,v in zip(effects,effects[1:]):pred[v].add(u)
    assert all(rank[u]<rank[v] for v in order for u in pred[v])
    print('using Fn=void (SSimTop::*)();struct Dep{unsigned short worker,ticket;};struct Item{Fn fn;Dep wait[3];unsigned short logical;unsigned char waits,publish;};struct Plan{const Item *items;unsigned count,prefix;};',file=f)
    sizes={}
    print('static const Fn updates[]={'+','.join('&SSimTop::mtUpdateStateW'+str(i)for i in range(len(lanes)))+'};',file=f)
    for w in range(1,5):
        # One logical worker always maps to the same physical worker. Hold
        # its original queue order, including otherwise implicit local edges.
        cpu=[o%w for o in owner];rows=[[]for _ in range(w)];pos=[0]*n;wait=[{}for _ in owner];pub=set();seen=[[0]*w for _ in range(w)]
        for t in order:
            c=cpu[t];rows[c].append(t);pos[t]=len(rows[c]);assert pos[t]<65536
            for v in pred[t]:
                j=cpu[v]
                if j!=c and pos[v]>seen[c][j]:
                    seen[c][j]=pos[v];wait[t][j]=v
            pub.update(wait[t].values())
        for i,row in enumerate(rows):
            # A prefix has no incoming cross-worker edge, host port, call,
            # monitor, or ordered effect. The state barrier still applies.
            prefix=[]
            for t in row:
                if not i or wait[t] or set(g['locks'][t]) & {'port','pin','opaque_call','non_normal'}:break
                prefix.append(t)
            sizes[w,i]=len(prefix)
            print('prefix',w,i,prefix,flush=True)
            print(f'static const Item list{w}_{i}[]={{',file=f)
            for t in row:
                items=','.join('{%d,%d}'%(c,pos[u])for c,u in sorted(wait[t].items()))
                print('{&SSimTop::mtTask%d,{%s},%d,%d,%d},'%(t,items,owner[t],len(wait[t]),t in pub),file=f)
            print('};',file=f)
        print(w,list(map(len,rows)),len(pub),sum(map(len,wait)),flush=True)
    print('static const Plan plans[][4]={',file=f)
    for w in range(1,5):print('{'+','.join('{list%d_%d,unsigned(sizeof(list%d_%d)/sizeof(Item)),%d}'%(w,i,w,i,sizes[w,i])for i in range(w))+'},',file=f)
    print('};',file=f)

def run(name,cmd):
    cmd=list(map(str,cmd));log=out/(name+'.log');t=time.monotonic()
    with log.open('xb')as fp:q=sp.run(cmd,stdout=fp,stderr=sp.STDOUT,cwd=out)
    with (out/'commands.jsonl').open('a')as fp:print(json.dumps(dict(cmd=cmd,rc=q.returncode,s=time.monotonic()-t)),file=fp)
    if q.returncode:print(log.read_text()[-1360:]);q.check_returncode()

flags=['clang++-23','-std=c++17','-pthread','-DKMH_INSTR_BATCH','-I'+str(out),*[x.replace('@DT',str(dt))for x in a['compile']]]
files={'team':src/'team.cpp','difftest':cs/'difftest/difftest.cpp','emu':cs/'emu/emu.cpp'}
if len(sys.argv)>1:
    reuse=Path(sys.argv[1]);files.pop('team');team=reuse/'team.o'
else:
    with (out/'schedule.inc').open('x')as f:emit(f)
    team=out/'team.o'
with cf.ThreadPoolExecutor(3)as pool:
    jobs=[pool.submit(run,n,[*flags,'-c',p,'-o',out/(n+'.o')])for n,p in files.items()]
    for job in jobs:job.result()
objects=[out/Path(p).name if Path(p).name in ('difftest.o','emu.o')else Path(p) for p in a['objects']]
run('link',['clang++-23','-pthread','-Wl,--wrap=_ZN7SSimTop7mtStartEv','-Wl,--wrap=_ZN7SSimTop6stepMtEv',team,*objects,*a['link'],out/'emu'])
print('ready',out/'emu')
