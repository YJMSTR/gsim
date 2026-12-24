"""Retiming for a sealed, double-buffered GSIM-MT model. No task text rewriting."""
from array import array
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re
import statistics
import zipfile


def checked(item):
    path = Path(item['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError(path)
    return path


def load(item):
    return json.loads(checked(item).read_text())


def layout(path):
    # Clang's record dump includes nested records. Use only direct children
    # of the source bank, assigning inter-field padding to the preceding field.
    fields, bases, sizes = {}, {}, {}
    bank = previous = None
    staging = []
    active = None
    header = re.compile(rb'  struct SSimTop::MtRegisterBlockW(\d+) mtRegister(Src|Dst)W\d+$')
    with path.open('rb') as f:
        for line in f:
            if b' | ' not in line:
                continue
            off, desc = line.rstrip().split(b' | ', 1)
            if desc.startswith(b'  ') and not desc.startswith(b'   '):
                if b' __gsim_mt_mem_write_' in desc:
                    if active is None:
                        active = int(off)
                elif active is not None:
                    staging.append((0, active, int(off)))
                    active = None
            if desc.startswith(b'  struct SSimTop::MtRegisterBlockW'):
                m = header.fullmatch(desc)
                if not m:
                    raise ValueError(desc)
                b = int(m[1])
                if m[2] == b'Src':
                    bases[b] = int(off)
                    bank = b
                else:
                    assert bank == b and previous
                    sizes[b] = int(off) - bases[b]
                    fields[previous][2] = sizes[b]
                    bank = previous = None
            elif bank is not None and desc.startswith(b'    ') and not desc.startswith(b'     '):
                key = str(bank).encode() + b'.' + desc.rsplit(None, 1)[1]
                start = int(off) - bases[bank]
                if previous:
                    fields[previous][2] = start
                assert key not in fields
                fields[key] = [bank, start, None]
                previous = key
    assert sizes and all(0 <= a < z <= sizes[b] for b, a, z in fields.values())
    assert staging and active is None
    return fields, sizes, staging


def update_sources(a, out, width):
    # Keep the generated reset and memory statements in situ, including
    # writes before the register transfer. Redirect only that transfer.
    model = checked(a['ctrl']).parent
    assert 'bool SSimTop::mtAnyAsyncResetAsserted() {\n  return false;' in checked(a['ctrl']).read_text()
    reset, banks, sources = set(), set(), {}
    before = after = 0
    call = re.compile(rb'^  mtConeCommitBlock\(&mtRegisterSrcW(\d+), &mtRegisterDstW\1, \(unsigned\)sizeof\(mtRegisterSrcW\1\), nullptr, 0u, 0\);$', re.M)

    def replace(m):
        b = int(m[1])
        assert b not in banks
        banks.add(b)
        return f'  wave_transfer({b}, &mtRegisterSrcW{b}, &mtRegisterDstW{b}, sizeof(mtRegisterSrcW{b}));'.encode()

    for obj in a['objects']:
        src = Path(obj).with_suffix('.cpp')
        if src.parent != model or not src.stem.startswith('SimTop'):
            continue
        with src.open('rb') as f:
            data = f.read()
        if b'  mtConeCommitBlock(' not in data:
            continue
        for body in data.split(b'void SSimTop::mtUpdateStateW')[1:]:
            body = body.split(b'\nvoid SSimTop::', 1)[0]
            start, end = body.split(b'  mtConeCommitBlock(')
            before += start.count(b'_valid) {') + start.count(b'_valid[')
            after += end.count(b'_valid) {') + end.count(b'_valid[')
            reset.update(re.findall(rb'if \(unlikely\(([\w$]+)\)\)', body))
        target = out / src.name
        target.write_bytes(b'extern void wave_transfer(unsigned,void*,const void*,unsigned);\n' + call.sub(replace, data))
        sources[src.stem] = target
        if len(banks) == width:
            break
    assert banks == set(range(width)) and reset
    print('register transfers', len(banks), 'RAM guards before/after', before, after, flush=True)
    return sources, reset


def intervals(tiles, limits, size):
    result = []
    for b, idx in sorted(tiles):
        start = idx * size
        end = min(start + size, limits[b])
        if result and result[-1][:2] == (b, start):
            result[-1] = b, end, result[-1][2]
        else:
            result.append((b, end, start))
    return [(b, start, end) for b, end, start in result]


def timings(a, count):
    # Frozen training data only determines priorities, never legal edges.
    train = a['profiles']['train']
    path = checked(dict(path=train['file'], sha256=train['sha']))
    with zipfile.ZipFile(path) as z:
        for key in ['body', 'finish']:
            with z.open(key+'.npy') as f:
                assert f.read(8) == b'\x93NUMPY\x01\x00'
                header = f.read(int.from_bytes(f.read(2), 'little'))
                assert b"'<i8'" in header and b"'fortran_order': False" in header
                values, m = array('q', f.read()), train['n']
                assert len(values) == m * count
                yield [statistics.median(values[i:i+m]) for i in range(0,len(values),m)]


def codelets(a, out, groups, spans):
    # The two original member bodies and their state handoff are in one
    # optimizer invocation. Do not translate field names, operators or RAM.
    pairs = [g for g in groups if len(g) == 2]
    wanted = {v for pair in pairs for v in pair}
    sources = load(a['rows'])['items']
    found = {}
    marker = re.compile(rb'void SSimTop::mtTask(\d+)\(\) \{')
    for item in sources.values():
        data = Path(item['source']['path']).read_bytes()
        for m in marker.finditer(data):
            t = int(m[1])
            if t in wanted:
                if hashlib.sha256(data).hexdigest() != item['source']['sha256']:
                    raise ValueError(item['source'])
                end = data.find(b'\nvoid SSimTop::', m.end())
                body = data[m.start():end if end >= 0 else None].rstrip()
                assert body.endswith(b'}')
                found[t] = body
        if len(found) == len(wanted):
            break
    assert found.keys() == wanted
    with (out/'pairs.cpp').open('wb') as f:
        f.write(b'#include "SimTop.h"\n#include <algorithm>\n')
        for t in sorted(wanted):
            f.write(found[t] + b'\n')
        for x,y in pairs:
            f.write(f'extern "C" void pair{x}(SSimTop *d){{\n'.encode())
            f.write(f'[[clang::always_inline]] d->mtTask{x}();\n'.encode())
            for b,s,z in spans.get(x,[]) + spans.get(y,[]):
                f.write((f'[[clang::always_inline]] SSimTop::mtConeCommitBlock('
                         f'(unsigned char*)&d->mtRegisterSrcW{b}+{s},'
                         f'(const unsigned char*)&d->mtRegisterDstW{b}+{s},'
                         f'std::min<size_t>({z},sizeof(d->mtRegisterSrcW{b}))-{s},nullptr,0,0);\n').encode())
            f.write(f'[[clang::always_inline]] d->mtTask{y}();\n}}\n'.encode())
    # Only the pair entry points are public. The unmodified cold path is
    # still resolved against the sealed task objects.
    (out/'localize').write_text(''.join(f'_ZN7SSimTop{len(str(t))+6}mtTask{t}Ev\n' for t in sorted(wanted)))


def build(a, out, tile, horizon):
    g, effects = load(a['graph']), load(a['effect'])
    assert g['controller'] == a['ctrl']['sha256']
    owner, lanes = g['owner'], g['lanes']
    n, width = len(owner), len(lanes)
    sources, reset = update_sources(a, out, width)
    fields, limits, staged_ranges = layout(checked(a['layout']))
    assert len(limits) == width and tile % 64 == 0 and tile > 0
    order = sorted(range(n), key=lambda t: (g['depth'][t], t))
    rank = {v: k for k, v in enumerate(order)}
    pred, anti = [set() for _ in owner], [set() for _ in owner]
    for u, v, *_ in g['tokens'] + g['must'] + g['local'] + g['raw']:
        pred[v].add(u)
    blocked = set(effects['external']) | set(effects['diagnostics'])
    blocks = defaultdict(set)
    staging = set()
    writers_by_field, reads_by_task = {}, [[] for _ in order]
    with checked(a['objects_map']).open('rb') as fp:
        for line in fp:
            name, *uses = line.split()
            writers = {int(x[:-1]) for x in uses if x[-1:] == b'W'}
            readers = {int(x[:-1]) for x in uses if x[-1:] == b'R'}
            assert len(writers) <= 1
            if name.startswith((b'mtRegisterSrcW', b'mtRegisterDstW')):
                assert not (writers if name.startswith(b'mtRegisterSrc') else readers)
                field = name[14:]
                bank, start, end = fields[field]
                if writers:
                    writers_by_field[field] = next(iter(writers))
                for t in readers:
                    reads_by_task[t].append(field)
                for idx in range(start // tile, (end - 1) // tile + 1):
                    blocks[bank, idx].update(writers | readers)
                continue
            if not writers or name in reset or name.startswith((b'difftest', b'__gsim_mt_mem_write_')):
                # RAM reads, host inputs/outputs, and all staging accesses
                # stay on the host side of the cut, never in the future.
                blocked.update(readers | writers)
                if name.startswith(b'__gsim_mt_mem_write_'):
                    staging.update(writers)
            if writers:
                u = next(iter(writers))
                for v in readers - writers:
                    pred[v].add(u)
                    anti[u].add(v)  # Single-image temporaries, including worker-private ones.
    assert all(rank[u] < rank[v] for v in order for u in pred[v])
    # Index-addressed DiffTest slots are independent. Preserve a deterministic
    # ordering for non-slot device calls, in addition to the model DAG.
    devices = [t for t in order if any(not call[0].startswith('DiffExt')
               for call in effects['external_calls'].get(str(t), []))]
    for u, v in zip(devices, devices[1:]):
        pred[v].add(u)
    duration, finish = timings(a, n)
    # Estimate when the old value is actually dead, not the level of the
    # last node in an arbitrary topological sort. Do not move a long chain
    # behind the end of the current critical path.
    touched = [set() for _ in order]
    for block, users in blocks.items():
        for t in users:
            touched[t].add(block)
    early = set()
    for t in order:
        if t not in blocked and pred[t] <= early:
            early.add(t)
    limit = horizon * max(finish)
    while True:
        available = {b: max((finish[t] for t in users - early), default=0) for b, users in blocks.items()}
        ready = {}
        for t in order:
            if t not in early or not pred[t] <= ready.keys():
                continue
            start = max(max((available[b] for b in touched[t]), default=0),
                        max((finish[v] for v in anti[t] - early), default=0),
                        max((ready[v] for v in pred[t]), default=0))
            end = start + duration[t] + 180
            if end <= limit:
                ready[t] = end
        if len(early) == len(ready):
            break
        early = set(ready)
    assert early and not early & staging
    late = set(order) - early
    # Retain the original late lane order. Rank unrelated workers by their
    # measured retirement rather than arbitrary same-depth task IDs.
    prior = {}
    for row in lanes:
        row = [t for t in row if t in late]
        prior.update({v:u for u,v in zip(row,row[1:])})
    stamp, past = {}, {}
    for t in order:
        if t in late:
            parents = pred[t] & late
            if t in prior:
                parents.add(prior[t])
            start = max((stamp[v] for v in parents),default=0)
            stamp[t] = max(finish[t], start + 1)
            past[t] = 1 << t
            for v in parents:
                past[t] |= past[v]
    late_order = sorted(late, key=lambda t: (stamp[t],rank[t]))
    seq = {t:k for k,t in enumerate(late_order)}
    # Move a tile only after its *last* T user, including old-state readers.
    # Group equal frontiers. The transfer and last T task share one dispatch;
    # all other users are predecessors of that dispatch. T+1 consumers wait
    # for its publication, not for a machine-wide cycle boundary.
    transfers = defaultdict(set)
    deps = [set() for _ in owner]
    for t in order:
        deps[t] = pred[t] & (early if t in early else late)
        if t in early:
            deps[t].update(anti[t] & late)
    moved = set()
    feeds = {t: {writers_by_field[k] for k in reads_by_task[t] if k in writers_by_field} for t in early}
    deferred_tiles = 0
    for block, tasks in blocks.items():
        old, new = tasks & late, tasks & early
        if not new:
            continue
        moved.add(block)
        last = max(old, key=seq.get) if old else None
        # Do not serialize previously independent T jobs just to make one
        # the last reader. Delay that copy to its first T+1 consumer instead.
        if old and (all(past[last] & (1 << v) for v in old) or any(last in feeds[t] for t in new)):
            anchor = last
            deps[anchor].update(old - {anchor})
            for t in new:
                deps[t].add(anchor)
        else:
            deferred_tiles += bool(old)
            anchor = min(new, key=rank.get)
            deps[anchor].update(old)
            for t in new - {anchor}:
                deps[t].add(anchor)
        transfers[anchor].add(block)
    spans = {t: intervals(xs, limits, tile) for t, xs in transfers.items()}
    every = {(b, i) for b, z in limits.items() for i in range((z + tile - 1) // tile)}
    rest = intervals(every - moved, limits, tile)
    assert sum(z-s for b,s,z in rest) + sum(z-s for row in spans.values() for b,s,z in row) == sum(limits.values())
    # Place each ready future task directly after its last current producer.
    # A producer and up to one direct future consumer form a single codelet.
    frontier = dict(seq)
    for t in order:
        if t in early:
            frontier[t] = max((frontier[v] for v in deps[t]), default=-1)
    # A true pair has a register *value* edge, not just a last-reader
    # ordering edge. Prefer these consumers among simultaneously ready jobs.
    prices = load(a['prices'])['A']
    pairable = set()
    for t in early:
        if frontier[t] < 0:
            continue
        u = late_order[frontier[t]]
        if (u in deps[t] and u in spans and u in feeds[t]
                and prices[str(t)]['bytes'] + prices[str(u)]['bytes'] <= 24576):
            pairable.add(t)
    def priority(t):
        return (frontier[t], t in early, t not in pairable, rank[t])
    # A dependent consumer cannot be moved before a same-frontier parent.
    pairable = {t for t in pairable if not any(v in early and frontier[v] == frontier[t] for v in deps[t])}
    wave = sorted(order, key=priority)
    groups = []
    for t in wave:
        if t in pairable and len(groups[-1]) == 1 and groups[-1][0] in late:
            groups[-1].append(t)
        else:
            groups.append([t])
    fused = sum(len(group) > 1 for group in groups)
    assert fused and len(wave) == n
    # Terminal future jobs cannot affect any result in this wave. Put
    # them after the lane's last host-visible job to allow a split join.
    leaves = early - set().union(*deps) - spans.keys()
    tail = [g for g in groups if g[0] in leaves]
    groups = [g for g in groups if g[0] not in leaves] + tail
    codelets(a, out, groups, spans)
    sources['pairs'] = out/'pairs.cpp'
    stats = dict(width=width, tasks=n, advance=len(early), staging_writers=len(staging),
                 horizon=horizon, internal_edges=sum(len(pred[t]) for t in early), deferred_tiles=deferred_tiles,
                 tile=tile, fused=fused, moved_bytes=sum(z-s for row in spans.values() for b,s,z in row),
                 anchors=len(spans), copies=sum(map(len, spans.values())), spans=len(rest), plans={})
    with (out / 'schedule.inc').open('x') as f:
        def emit(line):
            print(line, file=f)
        emit(f'constexpr unsigned width={width}, advanced={len(early)}, fusedPairs={fused};')
        for group in groups:
            if len(group) == 2:
                emit(f'extern "C" void pair{group[0]}(SSimTop *);')
        emit('static bool resetting(const SSimTop &d){return ' + '||'.join('d.' + x.decode() for x in sorted(reset)) + ';}')
        emit('static const Fn updates[]={' + ','.join(f'&SSimTop::mtUpdateStateW{i}' for i in range(width)) + '};')
        emit('static const Bank banks[]={')
        for i in range(width):
            emit(f'{{offsetof(SSimTop,mtRegisterSrcW{i}),offsetof(SSimTop,mtRegisterDstW{i}),sizeof(SSimTop::MtRegisterBlockW{i})}},')
        emit('};')
        def slices(name, seq):
            emit(f'static const Span {name}[]={{')
            for b, s, z in seq:
                emit(f'{{{b},{s},{z}}},')
            emit('};')
        emit('#ifdef WAVE_TRACE')
        slices('staging', staged_ranges)
        emit('#endif')
        slices('remaining', rest)
        bounds = [sum(b < i for b, s, z in rest) for i in range(width+1)]
        emit('static const unsigned bounds[]={' + ','.join(map(str, bounds)) + '};')
        offsets, all_copies = {}, []
        for t, row in spans.items():
            offsets[t] = len(all_copies), len(row)
            all_copies += row
        slices('shifted', all_copies)
        for name, units, edges in [('cold', [[t] for t in order], pred),
                                   ('prime', [[t] for t in order if t in early], pred),
                                   ('steady', groups, deps)]:
            lanes_out = [[] for _ in lanes]
            pos, required, publish = {}, {}, set()
            clock = [[0] * width for _ in lanes]
            stamp = {}
            for group in units:
                t = group[0]
                lane = owner[t]
                row = lanes_out[lane]
                row.append(group)
                needs = set.union(*(edges[j] for j in group)) - set(group)
                # Dominance via the vector clock of each release. Discard
                # waits already implied by another required publication.
                waits = []
                for u in sorted(needs, key=lambda u: pos[u][2], reverse=True):
                    other, ticket, _ = pos[u]
                    if clock[lane][other] >= ticket:
                        continue
                    assert other != lane
                    waits.append((other, ticket))
                    publish.add((other, ticket))
                    clock[lane] = list(map(max, clock[lane], stamp[u]))
                required[t] = waits
                clock[lane][lane] = len(row)
                for u in group:
                    pos[u] = lane, len(row), len(pos)
                    stamp[u] = clock[lane].copy()
            assert all(pos[u][2] < pos[v][2] for v in pos for u in edges[v])
            stats['plans'][name] = dict(publish=len(publish), waits=sum(map(len, required.values())),
                                        largest_lane=max(map(len, lanes_out)))
            flat = []
            emit(f'static const Op {name}_ops[]={{')
            starts = [0]
            for i, row in enumerate(lanes_out):
                for j, group in enumerate(row, 1):
                    t = group[0]
                    waits = required[t]
                    emit(f'{{{len(flat)},{len(waits)},{int((i,j) in publish)},')
                    off, count = offsets.get(t, (0, 0)) if name == 'steady' else (0, 0)
                    emit(f'{{&SSimTop::mtTask{t},{off},{count},{int(t in early)}}},')
                    emit(f'pair{t}}},' if len(group) == 2 else 'nullptr},')
                    flat.extend(waits)
                starts.append(starts[-1] + len(row))
            emit('};')
            emit(f'static const Wait {name}_waits[]={{' + ','.join('{%d,%d}' % e for e in flat) + '};')
            tails = [starts[i]+max((j+1 for j,gp in enumerate(row) if gp[0] not in leaves),default=0)
                     for i,row in enumerate(lanes_out)]
            emit(f'static const Plan {name}={{{name}_ops,{name}_waits,{{' + ','.join(map(str, starts)) +
                 '},{' + ','.join(map(str,tails)) + '}};')
            stats['plans'][name]['tail'] = starts[-1] - sum(tails[i]-starts[i] for i in range(width))
    (out / 'plan.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)
    return sources
