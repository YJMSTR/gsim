"""Build cold, priming and retimed value-DAG schedules for sealed GSIM-MT."""
from array import array
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re
import statistics
import zipfile
from priority import distribute
from columns import extract
from forward import cut, contract, codelets
import state_deps
import prefix
from issue import emit as emit_issue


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


def reset_inputs(a, width):
    # The native register, RAM and device update methods are unmodified.
    model = checked(a['ctrl']).parent
    assert 'bool SSimTop::mtAnyAsyncResetAsserted() {\n  return false;' in checked(a['ctrl']).read_text()
    reset, banks = set(), set()
    owners = defaultdict(set)
    before = after = 0
    call = re.compile(rb'^  mtConeCommitBlock\(&mtRegisterSrcW(\d+), &mtRegisterDstW\1, \(unsigned\)sizeof\(mtRegisterSrcW\1\), nullptr, 0u, 0\);$', re.M)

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
            lane = int(body.split(b'(',1)[0])
            for word in re.findall(rb'[A-Za-z_$][\w$]*',body):
                owners[word].add(lane)
            before += start.count(b'_valid) {') + start.count(b'_valid[')
            after += end.count(b'_valid) {') + end.count(b'_valid[')
            reset.update(re.findall(rb'if \(unlikely\(([\w$]+)\)\)', body))
        banks.update(int(m[1]) for m in call.finditer(data))
        if len(banks) == width:
            break
    assert banks == set(range(width)) and reset
    print('register transfers', len(banks), 'RAM guards before/after', before, after, flush=True)
    return reset, owners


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


def build(a, out, horizon, penalty):
    tile = 64
    g, effects = load(a['graph']), load(a['effect'])
    assert g['controller'] == a['ctrl']['sha256']
    owner, lanes = g['owner'], g['lanes']
    n, width = len(owner), len(lanes)
    sources = {}
    reset, update_users = reset_inputs(a, width)
    needs = [set() for _ in owner]
    fields, limits, staged_ranges = layout(checked(a['layout']))
    assert len(limits) == width and 0 < horizon <= 1 and penalty >= 0
    order = sorted(range(n), key=lambda t: (g['depth'][t], t))
    rank = {v: k for k, v in enumerate(order)}
    pred, anti = [set() for _ in owner], [set() for _ in owner]
    for u, v, *_ in g['tokens'] + g['must'] + g['local'] + g['raw']:
        pred[v].add(u)
    blocked = set(effects['external']) | set(effects['diagnostics'])
    blocks = defaultdict(set)
    staging = set()
    writers_by_field, reads_by_task = {}, [[] for _ in order]
    outputs = [0]*n
    real_writers, port_reads = set(), defaultdict(set)
    header = checked(a['header']).read_bytes()
    ports = set(re.findall(rb'\bset_([\w$]+)\(', header))
    accessors = ports | set(re.findall(rb'\bget_([\w$]+)\(', header))
    del header
    host_users = {t for t, locks in enumerate(g['locks']) if 'opaque_call' in locks}
    with checked(a['objects_map']).open('rb') as fp:
        for line in fp:
            name, *uses = line.split()
            writers = {int(x[:-1]) for x in uses if x[-1:] == b'W'}
            readers = {int(x[:-1]) for x in uses if x[-1:] == b'R'}
            assert len(writers) <= 1
            if name in accessors:
                host_users.update(readers | writers)
            if name.startswith((b'mtRegisterSrcW', b'mtRegisterDstW')):
                assert not (writers if name.startswith(b'mtRegisterSrc') else readers)
                field = name[14:]
                bank, start, end = fields[field]
                for t in readers | writers:
                    needs[t].add(bank)
                if writers:
                    writers_by_field[field] = next(iter(writers))
                    outputs[writers_by_field[field]] += 1
                for t in readers:
                    reads_by_task[t].append(field)
                for idx in range(start // tile, (end - 1) // tile + 1):
                    blocks[bank, idx].update(writers | readers)
                continue
            if name.startswith(b'__gsim_mt_mem_write_'):
                assert name in update_users
            if name in update_users:
                for t in writers | readers:
                    needs[t].update(update_users[name])
            real_writers.update(writers)
            if not writers and name in ports:
                for t in readers:
                    port_reads[t].update(readers)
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
    # A read-only port has already been published by the host. The first
    # reader is not a producer. Keep independent local serialization and
    # every real value, diagnostic and device edge.
    input_roots = {t for t in port_reads if not pred[t] and t not in real_writers and
                   t not in effects['external'] and t not in effects['diagnostics'] and outputs[t]}
    removed = {(u,v) for u,v in g['raw'] if u in input_roots and v in port_reads[u]}
    for u,v in removed:
        pred[v].discard(u)
    assert all(rank[u] < rank[v] for v in order for u in pred[v])
    # Index-addressed DiffTest slots are independent. Preserve a deterministic
    # ordering for non-slot device calls, in addition to the model DAG.
    devices = [t for t in order if any(not call[0].startswith('DiffExt')
               for call in effects['external_calls'].get(str(t), []))]
    for u, v in zip(devices, devices[1:]):
        pred[v].add(u)
    duration, finish = timings(a, n)
    early, deps, feeds = cut(order,blocked,pred,anti,reads_by_task,writers_by_field,
                              outputs,duration,finish,horizon)
    assert not early & staging
    moved = {block for block, users in blocks.items() if users & early}
    sources['columns'],roots,columns = extract(a,out,order,pred,owner,outputs,fields,moved,tile,reset,load,checked)
    print('root credits',len(removed),'columns',columns,'roots',len(roots),flush=True)
    for t,count in roots.items():
        duration[t] *= (outputs[t]-count)/outputs[t]
    # Only one placement solve. In particular, disabling cross-cycle work
    # must not change the placement/order of thousands of unaffected tasks.
    owner,positions = distribute([[t] for t in order],pred,owner,duration,g['locks'],
                                 set(effects['diagnostics']),penalty)
    order = [order[i] for i in positions]
    groups, leaves = contract(order,blocked,early,deps,feeds,pred,outputs,load(a['prices'])['A'])
    assert set(roots).isdisjoint(early) and not any(len(g)>1 and set(roots).intersection(g) for g in groups)
    # The previous generation's terminal future jobs finish before their
    # own lane publishes state. Acquire just those lanes in every consumer
    # and every writer that can clobber a still-live operand. No tail fence
    # on the host: the per-operation state proof covers these edges too.
    steady_needs = [row.copy() for row in needs]
    for t in leaves:
        for u in deps[t] | anti[t]:
            steady_needs[u].add(owner[t])
    fused = sum(len(g)==2 for g in groups)
    carried = codelets(a,out,groups,early,writers_by_field,width,load,checked)
    sources['pairs'] = out/'pairs.cpp'
    groups.sort(key=lambda g:g[0] in leaves)
    # Only a pure closed subset of the next wave is permitted before
    # host entry; a port getter counts as an external reader as well.
    forbidden = blocked | set(roots) | host_users | early | leaves
    ready_front = prefix.select(groups, deps, forbidden)
    stats = dict(width=width, tasks=n, advance=len(early), staging_writers=len(staging), penalty=penalty,
                 columns=columns, input_edges=len(removed),
                 horizon=horizon, internal_edges=sum(len(pred[t]) for t in early),
                 tile=tile, fused=fused, carried=carried, plans={})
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
        for name, units, edges in [('cold', [[t] for t in order], pred),
                                   ('prime', [[t] for t in order if t in early], pred),
                                   ('steady', groups, deps)]:
            front_count = emit_issue(out, name, units, edges, owner, set(effects['diagnostics']), ready_front)
            if name == 'steady':
                stats['front_candidates'] = len(ready_front)
                stats['front_ops'] = front_count
                assert 0 < front_count <= len(ready_front)
            lanes_out = [[] for _ in lanes]
            pos, required, publish = {}, {}, set()
            clock = [[0] * width for _ in lanes]
            stamp = {}
            for group in units:
                t = group[0]
                lane = owner[t]
                row = lanes_out[lane]
                row.append(group)
                predecessors = set.union(*(edges[j] for j in group)) - set(group)
                # Dominance via the vector clock of each release. Discard
                # waits already implied by another required publication.
                waits = []
                for u in sorted(predecessors, key=lambda u: pos[u][2], reverse=True):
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
            state_deps.emit(out,name,units,owner,steady_needs if name=='steady' else needs,edges)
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
                    future = name == 'steady' and t in early
                    call = f'pair{t}' if len(group)==2 else f'ahead{t}' if future else 'nullptr'
                    emit(f'{{&SSimTop::mtTask{t},{t},{int(future)}}},{call}}},')
                    flat.extend(waits)
                starts.append(starts[-1] + len(row))
            emit('};')
            flags = [starts[lane]+ticket-1 for lane,ticket in flat]
            emit(f'static const Wait {name}_waits[]={{' + ','.join(map(str,flags)) + '};')
            tails = [starts[i]+max((j+1 for j,gp in enumerate(row) if gp[0] not in leaves),default=0)
                     for i,row in enumerate(lanes_out)]
            emit(f'static const Plan {name}={{{name}_ops,{name}_waits,{{' + ','.join(map(str, starts)) +
                 '},{' + ','.join(map(str,tails)) + '}};')
            stats['plans'][name]['tail'] = starts[-1] - sum(tails[i]-starts[i] for i in range(width))
    (out / 'plan.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)
    return sources
