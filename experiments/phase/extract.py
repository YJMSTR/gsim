"""Freeze the original ready graph and the measured Flow cost profile once."""
from pathlib import Path
import hashlib, json, os, pickle, sys, time
p,out,base,orig,ev=map(lambda k:Path(os.environ[k]),('P','OUT','BASE','ORIG','EVID'))
sys.path.insert(0,str(p/'trees/engine/scripts/flow'))
from graph import extract
from resources import scan

def sha(file):
    h=hashlib.sha256()
    with file.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()

start=time.monotonic();m=base/'gsim-compile/model';meta=json.loads((m/'flow.json').read_text());g=extract(orig)
controller=(m/g.controller).read_bytes(); header=(orig/(g.model[1:]+'.h')).read_bytes()
assert b'mtAnyAsyncResetAsserted() {\n  return false;' in controller
assert len(meta['work'])==len(g.home)==meta['stats']['count'] and g.width==meta['stats']['width']
assert g.width==int(os.environ['WIDTH'])
binary,recipe={32:('flow32','flow32'),48:('sched48','sched')}[g.width]
assert sha(base/'gsim-compile/emu')==sha(p.parent/'kmh-flow/repro/bin'/binary)
assert sha(m/'flow.json')==sha(p.parent/'kmh-flow/repro/builds'/(recipe+'.json'))
print('accepted dense profile and executable identities match',meta['stats'],flush=True)
obj=json.loads((base/'gsim-compile/wide-link-commands/emu.json').read_text())
objects={k:sha(Path(k)) for k in obj if k.endswith('.o')};assert len(objects)==len([f for f in obj if f.endswith('.o')]);(ev/'objects.json').write_text(json.dumps(objects,indent=1))
info=scan(orig,g);work=meta['work']
with (out/'graph.pkl').open('xb') as f:pickle.dump((g,info,work),f,protocol=5)
data=dict(seconds=time.monotonic()-start,model=g.model,tasks=len(work),fixed=len(g.fixed),effects=len(g.effects),width=g.width,controller=g.controller,profile=sha(m/'flow.json'),ready_header=sha(orig/(g.model[1:]+'.h')),dense_header=sha(m/(g.model[1:]+'.h')),inputs=sha(out/'graph.pkl'),sealed_objects=len(objects),opaque=len(info[2]),graph_edges=sum(map(len,g.parents)),read_fields=len(info[0]),written_fields=len(info[1]))
(ev/'extraction.json').write_text(json.dumps(data,indent=2));print(data)
