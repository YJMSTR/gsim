"""Fault injection on private copies of accepted evidence; no simulator invocation."""
import json,shutil,sys
from frontend import P,X,E,OUT,read
from fold import prior
sys.path.insert(0,str(P/'trees/verify/scripts/flow'))
import phase_pairs as pairs
import phase_frames as frames

def exercise(gate,main,confirm):
    gate_folder=prior(gate)
    trial=OUT/'evidence'/gate
    trial.mkdir(parents=True)
    for key in ('gate.jsonl','post.json'):shutil.copy2(gate_folder/key,trial/key)
    shutil.copy2(P/'protocol.json',OUT/'protocol.json')
    for row in map(json.loads,(trial/'gate.jsonl').read_text().splitlines()):
        dst=OUT/row['rows'][0]['folder'];dst.mkdir(parents=True)
        for name in frames.ALL_FILES:
            shutil.copy2(P/row['rows'][0]['folder']/name,dst/name)
        if row['arm']=='phase':candidate=dst
    assert frames.audit_stage(OUT,gate)['ok']
    failures={}
    for name in frames.ALL_FILES:
        with (candidate/name).open('r+b')as fp:
            offset=fp.seek(125);original=fp.read(1);fp.seek(offset);fp.write(bytes([original[0]^4]));fp.flush()
            try:frames.audit_stage(OUT,gate)
            except frames.AuditError as exc:
                assert exc.context['file']==name and exc.context['offset']==offset
                failures[name]=exc.as_dict()
            else:raise ValueError('corrupted stream accepted')
            fp.seek(offset);fp.write(original)
    a=pairs.load_stage(P,main,('main','aa'));b=pairs.load_stage(P,confirm,('confirm',))
    assert pairs.analyze_groups(a,b)
    for label,mutated in (('duplicate',b+[b[-1]]),('incomplete',b[:-1]),('inconsistent',[*b[:-1],dict(b[-1],endpoints=[{'n':0}])])):
        try:pairs.analyze_groups(a,mutated)
        except ValueError as err:failures[label]=str(err)
        else:raise ValueError('invalid pair accepted')
    (E/'rejected.json').write_text(json.dumps(failures,indent=1));print('strict stream and pairing negative cases',list(failures))

if __name__=='__main__':exercise(*sys.argv[1:])
