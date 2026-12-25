#!/usr/bin/env python3
"""Re-schedule a dense GSIM ready model into a separate build directory."""
import argparse
import itertools
import json
from pathlib import Path
import shutil

from graph import extract, durations
from layout import pack
from placement import coalesce_calls, place, lower, reduce_edges
from resources import scan
from stream import prefetch, task_slots, write_unit

HERE = Path(__file__).resolve().parent


def tables(model, lanes, window, ops, deps, entries):
    def array(name, values):
        return 'static const unsigned ' + name + '[] = {' + (','.join(map(str, values)) or '0') + '};\n'
    def thunk(t):
        if t in entries:
            return entries[t]
        return f'[]({model}* d){{ d->mtTask{t}(); }}'
    return ('struct FlowOp { void (*fn)(' + model + '*); uint64_t local, state; '
            'uint32_t start, stop, slot, id; };\n' +
            'static const FlowOp flowOps[] = {\n' + ''.join(
                f'  {{{thunk(t)}, {local}ULL, {state}ULL, {begin}, {end}, {slot}, {t}}},\n'
                for t, begin, end, slot, local, state in ops) + '};\n' +
            array('flowDeps', deps) + array('flowBegin', itertools.accumulate(map(len, lanes), initial=0)) +
            f'static constexpr uint64_t flowWindow = {(1 << window)-1}ULL;\n')


def transform(args):
    src, out = args.model.resolve(), args.output.resolve()
    if out.exists() or args.output.is_symlink():
        raise ValueError('output must be new')
    if (src / 'flow.json').exists():
        raise ValueError('use the original ready output, not a previous flow run')
    if (min(args.move, args.latency, args.overhead, args.carry) < 0 or args.cluster < 1
            or not 1 <= args.window <= 63 or not 0 <= args.prefetch <= 63):
        raise ValueError('invalid placement, scan or prefetch parameters')
    g = extract(src)
    info = scan(src, g) if not args.no_pack or args.carry else None
    work = durations(g, args.profile, args.overhead)
    header = src / (g.model[1:] + '.h')
    new_header = header.read_bytes()
    selects = None
    if args.selects:
        from selects import Selects
        selects = Selects(new_header)
    home = coalesce_calls(g, args.calls)
    parents, lanes, owner, end = place(g.parents, home, work, g.fixed, g.width,
                                        args.cluster, args.move, args.latency)
    extra, entries, temporal, snapshots = '', {}, {}, ''
    if args.carry:
        from carry import prepare
        extra, entries, temporal, snapshots = prepare(src, g, work, info, args.carry, new_header, owner)
        if entries:
            # Forwarding must not re-rank the entire T graph. Append sinks
            # to the lane that actually evaluates the root, so its snapshot
            # remains local. Lookahead can fill earlier holes once all of
            # the T readers and next-state writers have released their data.
            _, parents = reduce_edges(g.parents)
            for t in temporal['roots']:
                tail = len(owner)
                w = owner[t]
                ready = max(end[u] for u in parents[tail])
                end.append(max(ready, end[lanes[w][-1]]) + work[tail])
                lanes[w].append(tail)
                owner.append(w)
    ops, waits, slots = lower(parents, lanes, owner, end, g.state[:], args.window)
    # Keep the class layout fixed when re-scheduling the same model with
    # different profile data. No extra token needed for an unpublished task.
    capacity = max(g.capacity, len(g.sources) + g.width)
    # Synthetic sinks never publish.
    if len(slots) + g.width > capacity:
        raise ValueError('insufficient publication slots')
    declaration = f' mtReadyTokens[{g.capacity}];'.encode()
    if new_header.count(declaration) != 1:
        raise ValueError('unexpected ready-token storage')
    new_header = new_header.replace(declaration, f' mtReadyTokens[{capacity}];'.encode())
    aligned = 0
    if not args.no_pack:
        new_header, aligned = pack(new_header, g.home, info)
    if snapshots:
        marker = b'uint32_t _var_end;\n'
        if new_header.count(marker) != 1:
            raise ValueError('missing zero-initialization sentinel for snapshots')
        snapshots = '#ifdef RANDOMIZE_INIT\n#error "Carry requires zero initialization"\n#endif\n' + snapshots
        new_header = new_header.replace(marker, snapshots.encode() + marker)
    code = (src / g.controller).read_text()
    entry = code.index('\nvoid ' + g.model + '::mtRunWorker(') + 1
    begin = code.index('\n', code.index('mtReadyTokens[worker].value.store(', entry)) + 1
    stop = code.index('\n}', begin)
    issue = (HERE / 'issue.inc').read_text()
    if args.prefetch:
        addresses, hint = prefetch(g.model, lanes, entries, args.prefetch)
        extra += addresses
        issue = issue.replace('    op.fn(this);', hint + '    op.fn(this);')
    output = (code[:entry] + extra + '\n' + tables(g.model, lanes, args.window, ops, waits, entries) +
              code[entry:begin] + issue + code[stop:])
    streams = task_slots(g, lanes if args.stream else ()) if args.stream or selects else {}
    out.mkdir(parents=True)
    for file in src.iterdir():
        if file == header:
            (out / file.name).write_bytes(new_header)
        elif file.name in streams:
            data = output.encode() if file.name == g.controller else file.read_bytes()
            write_unit(src, out / file.name, data, streams[file.name], selects)
        elif file.name == g.controller:
            (out / file.name).write_text(output)
        elif file.suffix in ('.h', '.cpp', '.csv') or file.name == g.model[1:] + '_sigs.txt':
            shutil.copyfile(file, out / file.name)
    stats = dict(width=g.width, count=len(owner), pinned=len(g.fixed), effects=len(g.effects),
                 moved=sum(a != b for a, b in zip(g.home, owner)), span=max(end),
                 remote=len(waits), publishers=len(slots), critical_lane=max(map(len, lanes)),
                 controller=g.controller, window=args.window, aligned=aligned, temporal=temporal,
                 stream=args.stream, prefetch=args.prefetch, selects=selects.count if selects else 0)
    (out / 'flow.json').write_text(json.dumps(dict(stats=stats, lanes=lanes, work=work), indent=1))
    print(json.dumps(stats))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--profile', type=Path, help='GSIM_MT_BUBBLE_TASKTIMES from this exact model')
    parser.add_argument('--move', type=int, default=3200, help='cost of changing cache clusters, ns')
    parser.add_argument('--latency', type=int, default=195, help='estimated remote release latency, ns')
    parser.add_argument('--overhead', type=int, default=80, help='dispatch overhead per task, ns')
    parser.add_argument('--calls', choices=['keep', 'runs'], default='keep',
                        help='runs: co-locate serialized callbacks that are safe to migrate')
    parser.add_argument('--cluster', type=int, default=1, help='consecutive workers sharing a cache')
    parser.add_argument('--window', type=int, default=16, help='number of younger positions to scan (1..63)')
    parser.add_argument('--carry', type=int, default=0, help='minimum cost for cross-cycle forwarding (0: off)')
    parser.add_argument('--no-pack', action='store_true', help='keep the native field order')
    parser.add_argument('--stream', action='store_true', help='emit whole tasks in the new worker order')
    parser.add_argument('--selects', action='store_true', help='mask clear-priority array writes over scalar wires')
    parser.add_argument('--prefetch', type=int, default=0, metavar='DISTANCE',
                        help='hint code DISTANCE tasks ahead (x86-64 ELF only, 1..63; 0: off)')
    return parser.parse_args()


if __name__ == '__main__':
    transform(arguments())
