"""Recover independently completed compiler units after alias handling changed.

The only difference in residuals before/after this change is deletion of unused
native aliases. No unit with an alias is eligible for reuse.
"""
from concurrent.futures import ThreadPoolExecutor
import json, subprocess,sys
from frontend import E, X, P, width, read, sha
from fold import prior,src

def recover(stage):
    work=X/stage;source=P/'evidence'/stage
    post=read(source/'post.json'); assert not(post['reason'] or post['swap'] or post['events']['oom'])
    ir,train=read(source/'pre.json')['args'][-2:]
    doc=read(prior(ir)/'ir.json'); assert doc['width']==width
    def check(u):
        name=u['name'];bc=work/(name+'.bc');mapping=work/(name+'.map')
        if not bc.is_file():return None
        subprocess.run(['opt-23','-passes=verify','-disable-output',str(bc)],check=True)
        symbols=subprocess.check_output(['llvm-nm-23','--defined-only','-j',str(bc)]).decode().splitlines()
        bodies={int(s[len('phase_body_'):]) for s in symbols if s.startswith('phase_body_')}
        if any(s.startswith('_ZN') for s in symbols):return None
        with mapping.open() as f: rows={int(line.split()[1]) for line in f if line.startswith('A ')}
        assert rows and rows==bodies
        return name,{'.bc':sha(bc),'.map':sha(mapping),'ir':u['ir']}
    with ThreadPoolExecutor(width)as pool:units=dict(row for row in pool.map(check,doc['units']) if row)
    result=dict(stage=stage,ir=ir,train=train,source=sha(src/'reduce.cpp'),prediction=sha(work/'prediction'),units=units)
    print('verified cache units',len(units),'of',len(doc['units']))
    (E/'units.json').write_text(json.dumps(result,indent=1))

if __name__=='__main__':recover(sys.argv[1])
