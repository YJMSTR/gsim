"""Scalar field locations in the exact lowered ABI, and actual writer ancestry."""
from base import *

def layout():
    fields={};head=False;prefix=None
    row=re.compile(rb' *(\d+) \| ( *)(.*)\n')
    word=re.compile(rb'uint(8|16|32|64)_t (\w[\w$]*)$')
    bank=re.compile(rb'struct (?:SSimTop::)?\w+ (mt(?:Register(?:Src|Dst)|WorkerState)W\d+)$')
    for line in verified(A['layout']).open('rb'):
        if not head:
            head=line.rstrip().endswith(b'| class SSimTop');continue
        if b'[sizeof='in line:
            size=int(line.split(b'[sizeof=')[1].split(b',')[0]);break
        m=row.fullmatch(line)
        if not m:continue
        addr=int(m[1]);depth=len(m[2]);label=m[3]
        if depth==2:
            k=bank.fullmatch(label);prefix=k[1]+b'.'if k else None
        if depth!=2 and not (depth==4 and prefix):continue
        k=word.fullmatch(label)
        if k:
            name=(prefix if depth==4 else b'')+k[2];assert name not in fields
            fields[name]=addr,int(k[1])//8
    assert head and size and len(fields)>0
    return fields,size


def analyze():
    fields,size=layout();writers={};reads=[[]for _ in ORDER];writes=[[]for _ in ORDER];reasons=defaultdict(set)
    for line in verified(A['objects_map']).open('rb'):
        name,*uses=line.split();dest=[int(v[:-1])for v in uses if v.endswith(b'W')]
        assert len(dest)<=1
        if dest:writers[name]=dest[0]
        for use in uses:
            t=int(use[:-1]); (reads if use[-1:]==b'R' else writes)[t].append(name)
            if name not in fields:reasons[t].add('unmapped')
            if name.startswith(b'__gsim_mt_mem_'):reasons[t].add('staged')
    for t in ORDER:
        if t in EXTERNAL or t in DIAGNOSTIC:reasons[t].add('effects')
        if 'port' in GRAPH['locks'][t] or 'pin' in GRAPH['locks'][t]:reasons[t].add('pinned')
        if not writes[t] or not reads[t]:reasons[t].add('empty')
    a=[set()for _ in ORDER];feeds=[set()for _ in ORDER];bindings={};historical={}
    for t in ORDER:
        if reasons[t]:continue
        for n in reads[t]:
            if n.startswith(b'mtRegisterSrcW'):
                key=n.replace(b'RegisterSrc',b'RegisterDst',1)
                if key not in writers or key not in fields:reasons[t].add('no_previous');continue
                feeds[t].add(writers[key]);historical[n]=key
            elif n in writers:
                u=writers[n];assert GRAPH['depth'][u]<GRAPH['depth'][t];a[t].add(u)
            else:reasons[t].add('input')
    ir=set(int(p.stem)for p in (Path(sys.argv[1])/'units').glob('*.ir'))
    base={t for t in ORDER if not reasons[t]};print('candidates',len(base),'straight',len(ir),'both',len(ir&base))
    variants=[]
    for legal in (base,base&ir,ir):
        eligible=[];levels=[legal]
        for i in range(1,4):
            ready=set()
            for t in ORDER:
                if t in legal and a[t]<=ready and (i==1 or feeds[t]<=levels[-1]):ready.add(t)
            levels.append(ready);eligible.append(dict(level=i,tasks=len(ready),loads=sum(len(reads[x])for x in ready),stores=sum(len(writes[x])for x in ready),parents=sum(bool(a[x])for x in ready),time=sum(bool(feeds[x])for x in ready)))
        print(eligible);variants.append(eligible)
    print('buckets',Counter(z for s in reasons.values()for z in s),'sample',sorted(base&ir)[:9]);print('cell count',len(fields),size)
    rec={}
    for t in sorted(base):
        inputs=[];outputs=[]
        for n in reads[t]:
            r,w=fields[n];q=historical.get(n,n);s,z=fields[q];assert w==z
            inputs.append((r,w,s,writers[q],int(q!=n)))
        for n in writes[t]:
            r,w=fields[n];outputs.append((r,w,int(n.startswith(b'mtRegisterDstW'))))
        rec[t]=dict(inputs=inputs,outputs=outputs,ir=t in ir)
    save(OUT/'bindings.json',rec);save(OUT/'census.json',dict(arena=size,variants=variants,excluded=Counter(z for s in reasons.values()for z in s)))
if __name__=='__main__':analyze()
