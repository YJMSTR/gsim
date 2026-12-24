"""One sealed model per process. Check every run before accepting timing."""
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import time
from plan import checked

root = Path(__file__).resolve().parents[3]
a = json.loads((root/'evidence/frozen.json').read_text())
build, out = [Path(p).resolve() for p in sys.argv[1:3]]
cycles, mode, app = int(sys.argv[3]), sys.argv[4], sys.argv[5]
out.mkdir(parents=True, exist_ok=False)
cpus = sorted(os.sched_getaffinity(0))
plan = json.loads((build/'plan.json').read_text())
assert len(cpus) == plan['width']
info = json.loads((build/'build.json').read_text())
exes = {k:checked(dict(path=build/k,sha256=info['sha'][k])) for k in ['wave','check']}
exes['origin'] = checked(a['origin'])
image, nemu = checked(a['apps'][app]), checked(a['nemu'])
group = Path('/sys/fs/cgroup'+Path('/proc/self/cgroup').read_text().split('::')[-1].strip())
assert int((group/'memory.max').read_text()) <= 16*1024**3 and int((group/'memory.swap.max').read_text()) == 0
rows = []
controls = {}
if mode == 'paired':
    for label, option, name in [('S', '--schedule', 'schedule'), ('P', '--previous', 'wave')]:
        if option not in sys.argv[7:]:
            continue
        folder = Path(sys.argv[sys.argv.index(option) + 1]).resolve()
        meta = json.loads((folder/'build.json').read_text())
        controls[label] = dict(path=str(folder/name), sha256=meta['sha'][name])
        exes[label] = checked(controls[label])
memory = group/'memory.current'
sampled_peak = int(memory.read_text())


def execute(tag, kind, w, n, batch=False, overlap=False, issue=True, columns=True, partial=True, roll=True, search=12,
            preissue=True):
    global sampled_peak
    wd = out / tag
    wd.mkdir()
    args = [str(exes[kind]),'-i',str(image),'--diff',str(nemu),'-b','0','-e','0','-C',str(cycles)]
    env = dict(GSIM_THREADS=str(len(cpus)),GSIM_MT_EXECUTOR='dense',GSIM_MT_CPU_AFFINITY='auto',
               GSIM_WAVE=str(w),GSIM_OVERLAP=str(int(overlap)),GSIM_DIFF_BATCH=str(int(batch)),
               GSIM_ISSUE=str(int(issue)), GSIM_COLUMNS=str(int(columns)),
               GSIM_STATE=str(int(partial)), GSIM_ROLL=str(int(roll)), GSIM_SEARCH=str(search),
               TMPDIR=str(wd),HOME=str(wd),PWD=str(wd))
    active = kind in ('wave', 'check') and w == 2 and batch and issue and partial and roll and preissue
    if kind == 'S':
        env = {k:v for k,v in env.items() if k in ('GSIM_THREADS','GSIM_MT_EXECUTOR','GSIM_MT_CPU_AFFINITY',
                                                    'TMPDIR','HOME','PWD')}
    elif kind in ('wave', 'check'):
        env['GSIM_PREISSUE'] = str(int(active))
    if n is not None:
        env['DIFFTEST_N'] = str(n)
    system = {k:v for k,v in os.environ.items() if not k.startswith(('GSIM_', 'DIFFTEST_'))}
    (wd/'command.json').write_text(json.dumps(dict(argv=args,env=env,cpus=cpus),indent=2))
    with (wd/'emu.log').open('xb') as log:
        start = time.monotonic()
        p = subprocess.Popen(args,cwd=wd,env=system|env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        fd = os.pidfd_open(p.pid)
        while not select.select([fd], [], [], 0.025)[0]:
            sampled_peak = max(sampled_peak, int(memory.read_text()))
        os.close(fd)
        _, status, usage = os.wait4(p.pid,0)
        wall = time.monotonic()-start
        p.returncode = os.waitstatus_to_exitcode(status)
    text = (wd/'emu.log').read_text(errors='replace')
    if isinstance(n, str):
        assert p.returncode == 2 and 'requires a positive instruction count' in text, (tag, text[-500:])
        print('rejected',repr(n),flush=True)
        return
    bad = re.search(r'ABORT|Assertion failed|Refill test failed|different at pc|mismatch|failed to pin|ERROR|reset re-entry',text,re.I)
    if p.returncode or bad or 'Difftest enabled.' not in text or 'EXCEEDING CYCLE/INSTR LIMIT' not in text:
        print(text[max(0,bad.start()-100):bad.end()+200] if bad else text[-800:],flush=True)
        raise RuntimeError((tag,p.returncode))
    def find(pattern):
        return re.search(pattern,text)[1]
    def number(pattern):
        return int(find(pattern).replace(',',''))
    row = dict(tag=tag,app=app,rc=p.returncode,wall_s=wall,cpu_s=usage.ru_utime+usage.ru_stime,
               rss_kib=usage.ru_maxrss,host_ms=number(r'Host time spent: ([\d,]+)ms'),
               pc=find(r'LIMIT at pc = (0x[0-9a-f]+)'),guest=number(r'instrCnt = ([\d,]+)'),
               cycles=number(r'cycleCnt = ([\d,]+)'),hz=cycles/wall)
    assert row['cycles'] == cycles and row['guest'] > 0
    if kind == 'S':
        assert number(r'\[schedule\] workers=(\d+)') == len(cpus)
    if kind not in ('origin','S'):
        for k in ('n','instructions','packets','checks','fused','tail','queued_frames','queued_instructions','dispatches',
                  'max_frames','window','steps','advanced','fused_pairs','drains_started','overlapped','outside_join'):
            row[k] = number(r' '+k+r'=(\d+)')
        row['launched'] = number(r' launched=(\d+)')
        assert bool(row['launched']) == (w == 2 and batch and roll)
        for key,value in [('issue',issue),('columns',columns),('partial',partial)]:
            row[key] = number(' '+key+r'=(\d+)')
            assert row[key] == int(value and w > 0)
        assert row['window'] == w and row['n'] == (n or 1) and row['checks'] > 0
        if row['n'] == 1:
            assert row['checks'] == row['packets'] and not row['tail']
        if row['n'] >= 64:
            assert row['checks'] == row['instructions']//n + row['tail']
        if batch:
            assert row['queued_instructions'] > 0 and row['max_frames'] > 1
        if w == 2:
            assert row['steps'] and row['advanced'] == plan['advance']*row['steps']
            assert row['fused_pairs'] == plan['fused']*row['steps']
            if batch:
                assert row['outside_join'] > 0
        if kind != 'P':
            row['preissue'] = number(r' preissue=(\d+)')
            row['front_ops'] = number(r' front_ops=(\d+)')
            assert row['preissue'] == int(active)
            assert row['front_ops'] == (plan['front_ops'] if active else 0)
        if kind == 'check':
            row['before_host'] = number(r' before_host=(\d+)')
            row['covered_drains'] = number(r' covered_drains=(\d+)')
            assert row['covered_drains'] <= row['drains_started']
            assert not active or (row['before_host'] > 0 and row['covered_drains'] > 0)
            row['record_bytes'] = number(r' record_bytes=(\d+)')
            row['interleaved'] = number(r' interleaved=(\d+)')
            assert w != 2 or row['interleaved'] > 0
    (wd/'result.json').write_text(json.dumps(row,indent=2))
    print(tag, json.dumps(row), flush=True)
    for other in rows:
        for k in ('pc','guest','cycles','instructions','packets','fused'):
            if k in row and k in other:
                assert row[k] == other[k], (tag,k,row[k],other[k])
    rows.append(row)
    return row


def compare(reference, candidate):
    size = reference['record_bytes']
    assert size == candidate['record_bytes']
    with (out/reference['tag']/'trace.bin').open('rb') as x, (out/candidate['tag']/'trace.bin').open('rb') as y:
        steps = 0
        while True:
            a, b = x.read(size), y.read(size)
            if not a and not b:
                break
            steps += 1
            if len(a) != size or len(b) != size or a != b:
                byte = next((i for i,(u,v) in enumerate(zip(a,b)) if u != v),min(len(a),len(b)))
                raise ValueError(('first divergence',steps,byte,'of',size))
    assert steps >= cycles
    print('identical frames',steps,reference['tag'],candidate['tag'],flush=True)
    candidate['equal_frames'] = steps


if mode == 'gate':
    control = execute('control','check',0,None)
    for tag, w, n, queued in [('serial-cut',1,1,False), ('wave',2,1,False), ('window',2,64,True)]:
        compare(control,execute(tag,'check',w,n,queued,queued))
elif mode == 'edge':
    for i, bad in enumerate(['0','-1','', '7x','18446744073709551616']):
        execute('invalid'+str(i),'wave',2,bad)
    base = execute('n1','wave',2,1)
    for n in [2,64,base['instructions'],base['instructions']+1]:
        execute('n'+str(n),'wave',2,n,True,True)
    assert rows[-2]['checks'] == 1 and rows[-2]['tail'] == 0
    assert rows[-1]['checks'] == rows[-1]['tail'] == 1
elif mode == 'sample':
    execute('original','origin',0,None)
    execute('static','wave',1,1)
    execute('batch','wave',1,64,True,True)
    execute('fused','wave',2,64,True,True)
elif mode == 'search':
    execute('original','origin',0,None)
    for n in (4,12,24,48,64,0):
        execute('k'+str(n),'wave',2,64,True,True,search=n)
elif mode == 'paired':
    arms = {'A':('origin',0,None), 'B':('wave',2,64,True,True),
            'S':('S',0,None), 'P':('P',2,64,True,True),
            'R':('wave',2,64,True,True,True,True,True,True,12,False),
            'C':('wave',1,64,True,True), 'D':('wave',2,1,False,False),
            'U':('wave',2,64,True,True,False), 'V':('wave',1,64,True,True,False),
            'E':('wave',2,64,True,True,True,False), 'F':('wave',1,64,True,True,True,False),
            'G':('wave',2,64,True,True,True,True,False,True),
            'H':('wave',2,64,True,True,True,True,True,False),
            'I':('wave',2,64,True,True,True,True,False,False)}
    for i, label in enumerate(sys.argv[6]):
        execute(f'{i:02d}-{label}',*arms[label])
elif mode == 'time':
    cases = [('original','origin',0,None,False,False), ('native','wave',0,1,False,False),
             ('compare-only','wave',0,64,False,False),
             ('static','wave',1,1,False,False), ('wave','wave',2,1,False,False),
             ('batch','wave',1,64,True,True), ('fused','wave',2,64,True,True)]
    for job in cases[::-1] if 'reverse' in sys.argv[6:] else cases:
        execute(*job)
else:
    raise ValueError(mode)
summary = dict(build=str(build),cpus=cpus,cycles=cycles,mode=mode,rows=rows,sampled_peak_bytes=sampled_peak,
               controls=controls)
(out/'results.json').write_text(json.dumps(summary,indent=2))
