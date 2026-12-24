"""Run one width at a time, including process startup and the unmodified reference."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from model import checked, digest


def read(path):
    return json.loads(path.read_text())


def endpoint(text, cycles):
    def field(pattern):
        match = re.search(pattern, text)
        if not match:
            raise ValueError((pattern, text[-700:]))
        return match[1].replace(',', '')

    bad = re.search(r'ABORT|Assertion failed|Refill test failed|different at pc|mismatch|failed to pin|ERROR', text, re.I)
    if bad or 'Difftest enabled.' not in text or 'EXCEEDING CYCLE/INSTR LIMIT' not in text:
        raise ValueError(text[-700:])
    result = dict(pc=field(r'LIMIT at pc = (0x[0-9a-fA-F]+)'), guest=int(field(r'instrCnt = ([\d,]+)')),
                  cycles=int(field(r'cycleCnt = ([\d,]+)')), host_ms=int(field(r'Host time spent: ([\d,]+)ms')))
    if result['cycles'] != cycles or result['guest'] <= 0:
        raise ValueError(result)
    return result


def compare(reference, path, size, cycles):
    frames = 0
    with reference.open('rb') as a, path.open('rb') as b:
        while True:
            x, y = a.read(size), b.read(size)
            if not x and not y:
                break
            frames += 1
            if x != y or len(x) != size:
                raise ValueError(f'first differing or truncated frame {frames}')
    if frames < cycles:
        raise ValueError(f'only {frames} frames')
    return dict(frames=frames, trace_sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('build', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('order', help='S: schedule, A: sealed baseline, V: Verilator; or gate for traces')
    parser.add_argument('--cycles', type=int, default=100000)
    parser.add_argument('--app', default='coremark')
    parser.add_argument('--verilator', type=Path, help='thread-indexed JSON: path, sha256, version, threads')
    parser.add_argument('--reference', type=Path, help='existing full-width control trace for a folded gate')
    args = parser.parse_args()
    a = read(args.manifest)
    build = args.build.resolve()
    info = read(build / 'build.json')
    if info['manifest'] != digest(args.manifest):
        parser.error('build and input manifest differ')
    plan = read(checked(dict(path=build / 'plan.json', sha256=info['sha']['plan.json'])))
    cpus = sorted(os.sched_getaffinity(0))
    width = len(cpus)
    if width not in {p['threads'] for p in plan['plans']}:
        parser.error(f'no plan for affinity {cpus}')
    gate = args.order == 'gate'
    ref = args.reference
    order = ('T' if ref else 'RT') if gate else args.order
    if not order or (not gate and set(order) - set('ASV')) or ('V' in order and not args.verilator):
        parser.error('expected gate or a timing sequence using available A/S/V binaries')
    if width != plan['lanes'] and set(order) & set('AR'):
        parser.error('use --reference for a folded gate; the native control requires all lanes')
    image, nemu = checked(a['apps'][args.app]), checked(a['nemu'])
    binaries = {'A': a['origin']}
    for kind, name in [('T', 'check'), ('R', 'check'), ('S', 'schedule')]:
        binaries[kind] = dict(path=str(build / name), sha256=info['sha'][name])
    if 'V' in order:
        v = read(args.verilator)[str(width)]
        if v['threads'] != width or v['version'] not in ('5.052', '5.054'):
            parser.error('wrong Verilator thread count or version')
        binaries['V'] = v
    paths = {kind: checked(binaries[kind]).resolve() for kind in set(order)}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    inherited = {k: v for k, v in os.environ.items() if not k.startswith(('GSIM_', 'DIFFTEST_', 'VERILATOR_'))}
    for i, kind in enumerate(order):
        tag = f'{i:02d}-{kind}'
        wd = out / tag
        wd.mkdir()
        argv = [str(paths[kind]), '-i', str(image.resolve()), '--diff', str(nemu.resolve()),
                '-b', '0', '-e', '0', '-C', str(args.cycles)]
        env = dict(HOME=str(wd), TMPDIR=str(wd), PWD=str(wd))
        if kind != 'V':
            # The sealed initializer validates logical lanes. CPU affinity
            # determines the physical team created by the link-time wrapper.
            env.update(GSIM_THREADS=str(plan['lanes']), GSIM_MT_EXECUTOR='dense', GSIM_MT_CPU_AFFINITY='auto')
        if kind == 'R':
            env['GSIM_CONTROL'] = '1'
        (wd / 'command.json').write_text(json.dumps(dict(argv=argv, env=env, cpus=cpus), indent=2))
        log = wd / 'emu.log'
        with log.open('xb') as f:
            start = time.monotonic()
            proc = subprocess.Popen(argv, cwd=wd, env=inherited | env, stdin=subprocess.DEVNULL,
                                    stdout=f, stderr=subprocess.STDOUT)
            _, status, usage = os.wait4(proc.pid, 0)
            wall = time.monotonic() - start
            proc.returncode = os.waitstatus_to_exitcode(status)
        text = log.read_text(errors='replace')
        if proc.returncode:
            raise RuntimeError((tag, proc.returncode, text[-800:]))
        if kind in ('S', 'T') and f'[schedule] workers={width} logical_lanes={plan["lanes"]}' not in text:
            raise RuntimeError('scheduler did not start')
        row = dict(tag=tag, kind=kind, rc=proc.returncode, wall_s=wall, cpu_s=usage.ru_utime + usage.ru_stime,
                   rss_kib=usage.ru_maxrss, sha256=binaries[kind]['sha256'], **endpoint(text, args.cycles))
        if kind == 'V':
            row['version'] = binaries[kind]['version']
        if kind == 'R':
            ref = wd / 'trace.bin'
        if kind == 'T':
            row.update(compare(ref, wd / 'trace.bin', info['record_bytes'], args.cycles))
        (wd / 'result.json').write_text(json.dumps(row, indent=2))
        print(out.name, tag, round(wall, 4), row['guest'], row['pc'], row.get('frames', ''), flush=True)
        if rows and any(rows[0][k] != row[k] for k in ('cycles', 'guest', 'pc')):
            raise ValueError(('unequal work', rows[0], row))
        rows.append(row)
    result = dict(app=args.app, cycles=args.cycles, threads=width, cpus=cpus, rows=rows)
    (out / 'results.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
