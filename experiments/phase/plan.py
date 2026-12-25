"""Validate assumptions on the state bank, on a certified producer, or at the reader."""
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
import json, pickle, re, struct, sys
from frontend import P, X, OUT, E, model, width, read, run, sha
from fold import prior
sys.path[:0]=[str(P/'trees/engine/scripts/flow'),str(P/'trees/engine/experiments/ind')]
import graph,placement,proof

def fields(g,info):
    # Use the compiler's record layout, not a hand-coded packing model. Only
    # scalar members of the DUT qualify for cross-task certification.
    src=OUT/'layout.cpp'
    src.write_text(f'#include "{g.model[1:]}.h"\nunsigned long n=sizeof({g.model});\n')
    run('layout',['clang++-23','-std=c++17','-march=znver4','-I'+str(model),'-Xclang','-fdump-record-layouts','-fsyntax-only',str(src)])
    active=False; found={}; readers,writers,opaque,state,exposed=info
    marker=b'0 | class '+g.model.encode()
    pat=re.compile(rb'^ *(\d+) \|   (?:u?int(8|16|32|64)_t|(?:unsigned )?_BitInt\((\d+)\)) ([\w$]+)$')
    with (OUT/'layout.log').open('rb')as stream:
        for line in stream:
            if not active:
                active=line.strip()==marker;continue
            if b'[sizeof=' in line:break
            m=pat.match(line)
            if not m:continue
            key=m[4];bits=int(m[2] or m[3])
            if bits%8 or key in exposed or key in state or key not in writers or len(writers[key])!=1:continue
            if not readers[key].isdisjoint(opaque):continue
            found[int(m[1])]=(bits//8,next(iter(writers[key])),readers[key])
    if not active or not found:raise ValueError('missing scalar layout')
    return found

def graph_data():
    from frontend import original as label
    source=X/label/'graph.pkl';identity=read(P/'evidence'/label/'extraction.json')
    assert sha(source)==identity['inputs'] and sha(model/'flow.json')==identity['profile']
    with source.open('rb')as f:g,info,cost=pickle.load(f)
    assert g.width==width and g.model=='SSimTop'
    meta=read(model/'flow.json'); assert cost==meta['work']
    return g,info,cost,meta['lanes']

def emit_table(f,kind,name,items):
    print('static const',kind,name+'[]={',file=f)
    for v in items:print(str(v)+',',file=f)
    print('};',file=f)

def schedule(g,info,cost,lanes,*,retire=None):
    n=len(cost);graph=g.parents
    if retire is not None:
        assert 1<=retire<=16
        graph=[set(row) for row in g.parents]
        # Distances [k+1, 2k+1] generate the entire required prefix by
        # transitivity. Keep the real 16-wide machine: shorter constraints
        # are enforced by its ordinary local masks, not assumed at runtime.
        for lane in lanes:
            for i in range(retire+1,len(lane)):
                graph[lane[i]].update(lane[max(0,i-2*retire-1):i-retire])
    order,edges=placement.reduce_edges(graph)
    closure=[0]*n;credits=g.state.copy();owner=[-1]*n;rank=[0]*n
    for w,lane in enumerate(lanes):
        for t in lane:assert owner[t]<0;owner[t]=w
    assert min(owner)>=0
    for i,t in enumerate(order):
        rank[t]=i
        for p in edges[t]:closure[t]|=closure[p]|1<<p;credits[t]|=credits[p]
    ops,waits,slots=placement.lower(edges,lanes,owner,rank,g.state.copy(),16)
    ordered=[t for lane in lanes for t in lane]
    plan=dict(lanes=[[(t,1) for t in lane] for lane in lanes],waits=waits,
              ops=[(i,*row[1:]) for i,row in enumerate(ops)])
    assert [row[0] for row in ops]==ordered
    report=proof.check(g,info,'normal',plan,[]);assert report['check']['ok']
    if retire is not None:
        # Validate against the *unmodified* DAG above. Independently check
        # the stronger local order used to remove waits and state credits.
        from dataclasses import replace
        extra=proof.check(replace(g,parents=graph),info,'normal',plan,[])
        assert extra['check']['ok']
        report['retirement']=dict(depth=retire,waits=len(waits),publish=len(slots),
                                  credits=sum(row[-1].bit_count() for row in ops),expanded=extra)
    (E/'witness.json').write_text(json.dumps(report,indent=1))
    (E/'dispatch.json').write_text(json.dumps(plan,separators=(',',':')))
    with (OUT/'schedule.inc').open('x')as f:
        print(f'constexpr unsigned W={width}, N={n}, Slots={width+len(slots)};',file=f)
        emit_table(f,'Fn','original',('&Model::mtTask'+str(i)for i in range(n)))
        emit_table(f,'Fn','update',('&Model::mtUpdateStateW'+str(i)for i in range(width)))
        emit_table(f,'unsigned short','topo',order)
        emit_table(f,'unsigned char','logical',g.home)
        emit_table(f,'unsigned char','diagnostic',(int(t in g.fixed-g.effects)for t in range(n)))
        emit_table(f,'unsigned short','joins',waits)
        emit_table(f,'unsigned','lane',[sum(map(len,lanes[:i])) for i in range(width+1)])
        emit_table(f,'Op','plan',('{%dULL,%d,%d,%d,%d,%dULL}'%(mask,a,b,t,s,st) for t,a,b,s,mask,st in ops))
    return closure,credits,owner

def guards(asm,t,direct,pred):
    # Compare exactly the read bytes; never widen a load across a neighbour
    # (neighbours may be written concurrently by a different worker).
    symbol='phase_check_'+str(t)
    print('.p2align 4\n.globl '+symbol+'\n.hidden '+symbol+'\n'+symbol+':',file=asm)
    end=f'.Lbad{t}';count=0
    for a,b in runs(direct):
        while a<b:
            n=next(n for n in (8,4,2,1) if n<=b-a)
            k=int.from_bytes(pred[a:a+n],'little',signed=True)
            if n==8 and not -2**31<=k<2**31:
                print(f'movabsq ${k},%rax\ncmpq %rax,{a}(%rdi)',file=asm)
            else:
                op={8:'q',4:'l',2:'w',1:'b'}[n]
                print(f'cmp{op} ${k},{a}(%rdi)',file=asm)
            print(f'jne {end}',file=asm);count+=1;a+=n
    print(f'movl $1,%eax\nret\n{end}:\nxorl %eax,%eax\nret',file=asm)
    return count

def runs(bs):
    if not bs:return
    xs=sorted(bs);a=b=xs[0]
    for j in xs[1:]:
        if j!=b+1:yield a,b+1;a=j
        b=j
    yield a,b+1

def lower(reduction):
    root=X/reduction; doc=read(prior(reduction)/'fold.json');assert width==doc['width']
    assert sha(root/'prediction')==doc['prediction']
    data=(root/'prediction').read_bytes();limit=len(data)//2;pred=memoryview(data)[:limit];fixed=memoryview(data)[limit:]
    bank={};ports=set();bank_count=0
    for line in (prior(doc['training'])/'layout.txt').read_text().splitlines():
        tag,*xs=line.split();vals=list(map(int,xs))
        if tag=='bank':
            q,d,n=vals;assert 0<=q<=q+n<=d<=limit
            # Only load complete cache lines owned by this Q bank. Edge bytes
            # keep their reader-side checks and never read the adjacent D bank.
            bank.update((j,bank_count) for j in range((q+63)&~63,(q+n)&~63,64))
            bank_count+=1
        if tag=='input':ports.update(range(vals[0],sum(vals)))
    assert bank_count==width
    g,info,cost,lanes=graph_data();n=len(cost)
    closure,credits,owner=schedule(g,info,cost,lanes)
    named=fields(g,info);print('single scalar writers',len(named),flush=True)
    fast=set(); reads=defaultdict(list); stores=Counter(); cert={}; before={};after={}
    for file in sorted(root.glob('*.map')):
        with file.open() as f:
            for line in f:
                tag,num,*xs=line.split();t=int(num)
                if tag=='T':
                    before[t]=int(xs[0]);continue
                if tag=='A':fast.add(t);after[t]=int(xs[0]);continue
                a,b=map(int,xs)
                if tag=='R':reads[t].append((a,b))
                elif tag=='W':stores.update(range(a,b))
                elif tag=='K':cert[a,b]=t
    assert len(fast)==doc['counts']['ok'] and set(reads)<=fast and len(before)==n
    count=Counter(); spill=defaultdict(list); tiles=defaultdict(set); direct=set()
    # Checks at the state producer precede release. A propagated certificate
    # requires the exact scalar, a single write and a proved same-tick path.
    with (OUT/'guard.S').open('x')as asm,(OUT/'all.bin').open('xb')as all_edges:
        print('.text',file=asm)
        for t in sorted(fast):
            local=set()
            for a,b in reads[t]:
                assert 0<=a<b<=limit and all(x==255 for x in fixed[a:b])
                s=cert.get((a,b));wire=named.get(a);tile=a&~63;w=bank.get(tile)
                all_edges.write(struct.pack('<III',t,a,b))
                if w is not None and b<=tile+64 and credits[t]>>w&1:
                    for j in range(a,b):tiles[tile].add((j,t))
                    count['q']+=1
                elif (s is not None and wire and wire[0]==b-a and wire[1]==s and t in wire[2]
                      and closure[t]>>s&1 and a not in ports and all(stores[j]==1 for j in range(a,b))):
                    spill[s].extend((j,t)for j in range(a,b));count['proved']+=1
                else:
                    count['direct']+=1;local.update(range(a,b))
            if local:
                direct.add(t);count['comparisons']+=guards(asm,t,local,pred)
        print('.section .note.GNU-stack,"",@progbits',file=asm)
    qstarts=[0];qrows=[];spillstarts=[];index=0
    with (OUT/'expected.bin').open('xb')as patterns,(OUT/'edges.bin').open('xb')as stream:
        def add(entries):
            nonlocal index
            for off,t in entries:
                stream.write(struct.pack('<IHBB',off,t,pred[off],0));index+=1
        for w in range(width):
            for off in sorted(k for k in tiles if bank[k]==w):
                mask=sum(1<<(j-off)for j in {v for v,_ in tiles[off]})
                patterns.write(pred[off:off+64]);first=index;add(sorted(tiles[off]))
                qrows.append('{%d,%d,%d,%dULL}'%(off,first,index,mask))
            qstarts.append(len(qrows))
        for t in range(n):
            spillstarts.append(index);add(spill[t])
        spillstarts.append(index)
    with (OUT/'selected.inc').open('x')as f:
        for t in sorted(fast):print(f'extern "C" void phase_body_{t}(Model*);',file=f)
        for t in sorted(direct):print(f'extern "C" int phase_check_{t}(Model*);',file=f)
        emit_table(f,'Body','body',('phase_body_'+str(t)if t in fast else 'nullptr' for t in range(n)))
        emit_table(f,'Check','guard',('phase_check_'+str(t)if t in direct else 'nullptr'for t in range(n)))
        emit_table(f,'unsigned','spill',spillstarts)
        emit_table(f,'unsigned','qbegin',qstarts)
        emit_table(f,'Row','qrows',qrows)
    with (OUT/'tables.S').open('x')as f:
        print('.section .rodata',file=f)
        for key in ('expected','edges'):
            print(f'.p2align 6\n.globl ph_{key}\n.hidden ph_{key}\nph_{key}:\n.incbin "{key}.bin"',file=f)
        print('.section .note.GNU-stack,"",@progbits',file=f)
    count.update(tiles=len(qrows),targets=index,checked_tasks=len(direct),fast=len(fast))
    report=dict(width=width,reduce=reduction,counts=count,base_ir=sum(before.values()),
                phase_ir=sum(after.get(t,before[t]) for t in range(n)),
                tasks=[(t,owner[t],cost[t],before[t],after.get(t),len(reads[t])) for t in range(n)])
    print(count,report['base_ir'],report['phase_ir'])
    (E/'guard.json').write_text(json.dumps(report))
    run('guards',['clang-23','-c','guard.S','-o','guards.o'])
    run('tables',['clang-23','-c','tables.S','-o','tables.o'])

if __name__=='__main__':lower(*sys.argv[1:])
