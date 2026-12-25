"""Build both binaries through the original object and host integrity gates."""
from pathlib import Path
import os
import sys

root = Path(os.environ['P'])
sys.path.insert(0, str(root / 'trees/engine/experiments/ind'))
import build as original


def main(plan):
    original.SRC = Path(__file__).resolve().parent
    w = os.environ['WIDTH']
    proof = root / 'evidence' / plan
    meta = original.load(proof / 'layout.json')
    for name in meta['layouts']:
        assert original.load(proof/(name+'.proof.json'))['check']['ok']
    assert original.load(proof/'post.json')['rc'] == 0
    inc = original.X / plan / 'topology.inc'
    assert original.sha(inc) == meta['sha256']
    # Relative to the include path used by the W5 build. Do not change the sealed include directory.
    stage = os.environ['OUT'].split('/')[-1]
    original.E = original.E / w
    original.OUT = original.OUT / w
    original.E.mkdir()
    original.OUT.mkdir()
    for f in ('jobs.inc','plan.inc','event.inc','forward.inc'):
        (original.OUT/f).symlink_to(original.X/'planW1'/w/f)
    (original.OUT/'topology.inc').symlink_to(inc)
    original.build('commonW1/'+w, stage+'/'+w, 'wideSource/'+w)
    evidence = original.E / 'topo.json'
    evidence.write_text(original.json.dumps(dict(plan=plan, header=meta['sha256'],
        source=original.sha(original.SRC/'engine.cpp'), compiler=original.sha(original.SRC/'build.py')), indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
