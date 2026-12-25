"""Parallel LLVM backend, same CPU and optimization level as the sealed bodies."""
from concurrent.futures import ThreadPoolExecutor
import json,sys
from frontend import X,E,OUT,read,run,sha,width
from fold import prior

def backend(stage):
    doc=read(prior(stage)/'fold.json'); assert doc['width']==width
    flags=read(prior(doc['ir'])/'ir.json')['flags']
    target,=[x for x in flags if x.startswith('-march=')]
    def compile_one(name):
        path=X/stage/(name+'.bc');assert sha(path)==doc['bodies'][name]
        obj=OUT/(name+'.o')
        dt=run(name,['clang++-23',target,'-O3','-c',str(path),'-o',str(obj)])
        return dict(name=name,sha256=sha(obj),bytes=obj.stat().st_size,seconds=dt)
    with ThreadPoolExecutor(min(10,width))as pool:
        results=[]
        for row in pool.map(compile_one,doc['bodies']):
            results.append(row)
            if len(results)%100==0:print(len(results),flush=True)
    print('bytes',sum(r['bytes'] for r in results),'cpu max',max(r['seconds'] for r in results))
    (E/'code.json').write_text(json.dumps(dict(stage=stage,units=results),indent=1))

if __name__=='__main__':backend(*sys.argv[1:])
