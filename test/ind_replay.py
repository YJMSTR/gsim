"""Guard against treating a missing, foreign or live reset as inactive."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

root = Path(os.environ['P'])
sys.path[:0] = [str(root / 'trees' / t / 'scripts/flow') for t in ('units', 'temporal')]
import event_guard
import forward
import graph
import resources


def check(src):
    g = graph.extract(src)
    assert g.reset_inactive
    marker = f'bool {g.model}::mtAnyAsyncResetAsserted()'.encode()
    definition = marker + b' {\n  return false;\n}'
    host, = [f for f in src.glob('*.cpp') if definition in f.read_bytes()]
    header = (src / (g.model[1:] + '.h')).read_bytes()
    info = resources.scan(src, g)
    work = graph.durations(g, None, 0)
    with TemporaryDirectory() as path:
        tmp = Path(path)
        for file in [*src.glob('*.cpp'), src / 'mt-task-phases.csv']:
            if file != host:
                (tmp / file.name).symlink_to(file)
        (tmp / host.name).write_bytes(host.read_bytes().replace(definition, b''))
        cases = {
            'missing': b'',
            'live': definition.replace(b'return false;', b'return true;'),
            'foreign': definition.replace(marker, b'bool Other::mtAnyAsyncResetAsserted()'),
            'duplicate': definition + b'\n' + definition,
            'conditional': definition.replace(b'return false;', b'if (reset) return true;\n  return false;'),
            'isolated': definition,
        }
        for key, body in cases.items():
            (tmp / 'reset.cpp').write_bytes(body + b'\n')
            trial = graph.extract(tmp)
            assert trial.reset_inactive == (key == 'isolated'), key
            assert trial.parents == g.parents and trial.state == g.state
            args = (tmp, trial, info, header, work, trial.home)
            ev = event_guard.generate(*args, tmp / 'event')
            fw = forward.generate(*args, tmp / 'forward')['stats']
            for stat in (ev, fw):
                if key == 'isolated':
                    assert not stat.get('disabled'), (key, stat)
                else:
                    assert stat['count'] == 0 and stat['disabled'] == 'async or unknown replay', key
    return dict(model=g.model, width=g.width, split=host.name != g.controller, cases=list(cases))


rows = []
for stage in sys.argv[1:]:
    native = sorted((Path(os.environ['X']) / stage / 'blind').glob('*/native'))
    assert native, stage
    rows.extend(check(src) for src in native)
assert {r['split'] for r in rows} == {True, False}
assert {r['width'] for r in rows} == {16, 48}
(Path(os.environ['EVID']) / 'replay.json').write_text(json.dumps(rows, indent=2) + '\n')
print('PASS', sum(len(r['cases']) for r in rows), 'reset cases across', len(rows), 'generated graphs')
