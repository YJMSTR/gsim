"""Warmup-only opportunity bounds, not correctness predicates or throughput."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import array,json,sys
from frontend import P,X,E,OUT,width,read,run,sha
from fold import prior,compiler

def capture(ir,red):
    print('compile',compiler('footprint'),flush=True)
    base=read(prior(ir)/'ir.json');fold=read(prior(red)/'fold.json');assert base['width']==width==fold['width']
    assert fold['ir']==ir
    files=[('fold',X/red/(k+'.bc'),h) for k,h in fold['bodies'].items()]
    def work(i):
        with (OUT/f'queue{i}').open('x')as f:
            for tag,bc,h in files[i::10]:
                assert sha(bc)==h;print(bc,OUT/(tag+'-'+bc.stem+'.dat'),file=f)
        return run('part'+str(i),[OUT/'footprint','queue'+str(i)])
    with ThreadPoolExecutor(10)as pool:print(list(pool.map(work,range(10))),flush=True)
    (E/'index.json').write_text(json.dumps({k.name:sha(k)for k in OUT.glob('*.dat')}))
    (E/'origin.json').write_text(json.dumps(dict(stage=red,digest=sha(prior(red)/'fold.json'))))


def changes(stage,app,record):
    path=X/stage/app/'toggle.bin';assert sha(path)==record['sha256']
    v=array.array('I');v.frombytes(path.read_bytes());m=defaultdict(int);i=0
    for cycle in range(record['count']):
        bit=1<<cycle;n=v[i];i+=1
        for off in v[i:i+n]:m[off]|=bit
        i+=n
    assert i==len(v) and i-record['count']==record['changed'];return m

def footprint(stage):
    index=read(prior(stage)/'index.json');raw={};phase={}
    for name,h in index.items():
        path=X/stage/name;assert sha(path)==h
        dest=phase if name.startswith('fold') else raw
        with path.open()as f:
            for line in f:
                first,stores=line.split('|');a=first.split();t,n,ind,eff,bad=map(int,a[:5]);assert t not in dest
                def fields(xs):return [tuple(map(int,x.split(':')))for x in xs]
                dest[t]=(n,ind,eff,bad,fields(a[5:]),fields(stores.split()))
    return raw,phase

if __name__=='__main__':capture(*sys.argv[1:])
