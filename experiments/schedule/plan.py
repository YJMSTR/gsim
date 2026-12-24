"""Emit single-cycle plans over a fixed model's original logical state banks."""
from collections import defaultdict
import json
import re

from columns import extract
from model import checked, layout, load, reset_inputs, timings


# Paired with the width of Op.local. A task bypassing the queue head can
# never have an unfinished local predecessor more than SEARCH tasks away.
SEARCH = 12


def dependencies(a, g, effects, fields, updates):
    tasks = range(len(g['owner']))
    pred = [set() for _ in tasks]
    banks = [set() for _ in tasks]
    for u, v, *_ in g['tokens'] + g['must'] + g['local'] + g['raw']:
        pred[v].add(u)
    outputs = [0] * len(tasks)
    ports = set(re.findall(rb'\bset_([\w$]+)\(', checked(a['header']).read_bytes()))
    written, shared = set(), defaultdict(set)
    with checked(a['objects_map']).open('rb') as fp:
        for line in fp:
            key, *uses = line.split()
            writers = {int(x[:-1]) for x in uses if x.endswith(b'W')}
            readers = {int(x[:-1]) for x in uses if x.endswith(b'R')}
            assert len(writers) <= 1
            if key.startswith((b'mtRegisterSrcW', b'mtRegisterDstW')):
                assert not (writers if key.startswith(b'mtRegisterSrc') else readers)
                for t in readers | writers:
                    banks[t].add(fields[key[14:]][0])
                for t in writers:
                    outputs[t] += 1
                continue
            if key.startswith(b'__gsim_mt_mem_write_'):
                assert key in updates
            if key in updates:
                for t in writers | readers:
                    banks[t].update(updates[key])
            if writers:
                written.update(writers)
                for t in readers - writers:
                    pred[t].update(writers)
            elif key in ports:
                for t in readers:
                    shared[t].update(readers)
    # The caller publishes input ports before a step. A read-only first
    # reader with no combinational outputs is not another reader's producer.
    opaque = set(effects['external']) | set(effects['diagnostics'])
    roots = {t for t in shared if not pred[t] and outputs[t]} - written - opaque
    redundant = {(u, v) for u, v in g['raw'] if u in roots and v in shared[u]}
    for u, v in redundant:
        pred[v].remove(u)
    order = sorted(tasks, key=lambda t: (g['depth'][t], t))
    devices = [t for t in order if any(not c[0].startswith('DiffExt')
               for c in effects['external_calls'].get(str(t), []))]
    for u, v in zip(devices, devices[1:]):
        pred[v].add(u)
    # Deferred diagnostics are committed in the original logical lane order,
    # independent of how many physical workers a plan uses.
    diagnostics = set(effects['diagnostics'])
    for row in g['lanes']:
        queue = [t for t in row if t in diagnostics]
        for u, v in zip(queue, queue[1:]):
            pred[v].add(u)
    return order, pred, banks, outputs, len(redundant)


def place(g, order, pred, duration, width):
    """Bottom-level priority with insertion into idle slots. Costs never add legality."""
    home = [w % width for w in g['owner']]
    if width == 1:
        return home, order
    work = [d + 150 for d in duration]
    rank = work.copy()
    for t in reversed(order):
        for u in pred[t]:
            rank[u] = max(rank[u], work[u] + rank[t] + 220)
    holes = [[(0, float('inf'))] for _ in range(width)]
    finish = [0] * len(order)
    starts = [0] * len(order)
    placed = home.copy()
    counts = [0] * width
    capacity = (len(order) * 127 + 100 * width - 1) // (100 * width)
    hard = {'pin', 'worker_private', 'opaque_call', 'binding', 'non_normal'}
    for t in sorted(order, key=lambda v: -rank[v]):
        keep = not hard.isdisjoint(g['locks'][t])
        old = home[t]
        start = max((finish[u] for u in pred[t]), default=0)
        latest = sorted(pred[t], key=finish.__getitem__, reverse=True)[:3]
        best = None
        for w in ([old] if keep else range(width)):
            if not keep and counts[w] >= capacity:
                continue
            ready = start
            for u in latest:
                v = placed[u]
                ready = max(ready, finish[u] + (0 if v == w else 145 if v // 8 == w // 8 else 300))
            tax = 0 if w == old else 850 if w // 8 == old // 8 else 1700
            for j, (lo, hi) in enumerate(holes[w]):
                at = max(lo, ready)
                end = at + work[t]
                if end <= hi:
                    choice = (end + tax, end, at, w, j)
                    if best is None or choice < best:
                        best = choice
                    break
        _, end, at, w, j = best
        lo, hi = holes[w][j]
        holes[w][j:j + 1] = ([(lo, at)] if at - lo > 160 else []) + ([(end, hi)] if hi - end > 160 else [])
        starts[t], finish[t], placed[t] = at, end, w
        counts[w] += 1
    return placed, sorted(order, key=starts.__getitem__)


def emit(f, g, order, pred, banks, owner, width):
    rows = [[] for _ in range(width)]
    pos = [0] * len(order)
    rank = {t: i for i, t in enumerate(order)}
    state = [0] * len(order)
    known = [0] * len(order)
    ancestors = [0] * len(order)
    reduced = [[] for _ in order]
    for t in order:
        row = rows[owner[t]]
        pos[t] = len(row)
        row.append(t)
        before = 1 << owner[t]
        for u in sorted(pred[t], key=rank.__getitem__, reverse=True):
            assert rank[u] < rank[t]
            if ancestors[t] & (1 << u):
                continue
            reduced[t].append(u)
            ancestors[t] |= ancestors[u] | (1 << u)
            before |= known[u]
        need = sum(1 << w for w in {b % width for b in banks[t]})
        state[t] = need & ~before
        known[t] = before | state[t]
    # A remote publication can stand for older producers on its lane only
    # if the publisher itself depends on them, even under local reordering.
    local, remote, publish = [set() for _ in order], [[] for _ in order], set()
    for t in order:
        by_lane = defaultdict(list)
        for u in reduced[t]:
            by_lane[owner[u]].append(u)
        local[t].update(by_lane.pop(owner[t], ()))
        for sources in by_lane.values():
            last = max(sources, key=pos.__getitem__)
            local[last].update(set(sources) - {last})
            remote[t].append(last)
            publish.add(last)
    flat = [t for row in rows for t in row]
    index = {t: i for i, t in enumerate(flat)}
    waits, offsets = [], [0]
    print(f'static const Op ops{width}[]={{', file=f)
    for row in rows:
        for t in row:
            mask = 0
            for u in local[t]:
                distance = pos[t] - pos[u]
                assert distance > 0 and owner[t] == owner[u]
                if distance <= SEARCH:
                    mask |= 1 << (SEARCH - distance)
            print(f'{{&SSimTop::mtTask{t},0x{state[t]:x}ull,{len(waits)},{mask},'
                  f'{len(remote[t])},{t},{g["owner"][t]},{int(t in publish)}}},', file=f)
            waits.extend(sorted(index[u] for u in remote[t]))
        offsets.append(offsets[-1] + len(row))
    print('};', file=f)
    print(f'static const unsigned short waits{width}[]={{' + ','.join(map(str, waits or [0])) + '};', file=f)
    print(f'static const Plan p{width}={{ops{width},waits{width},' + '{' + ','.join(map(str, offsets)) + '}};', file=f)
    return dict(threads=width, publishers=len(publish), waits=len(waits), largest_lane=max(map(len, rows)))


def build(a, out, widths):
    g, effects = load(a['graph']), load(a['effect'])
    assert g['controller'] == a['ctrl']['sha256']
    n, lanes = len(g['owner']), len(g['lanes'])
    assert n < 65536 and 0 < min(widths) <= max(widths) <= lanes <= 64
    reset, updates = reset_inputs(a, lanes)
    fields, sizes, staging = layout(checked(a['layout']))
    assert len(sizes) == lanes
    order, pred, banks, outputs, removed = dependencies(a, g, effects, fields, updates)
    columns, roots, count = extract(a, out, order, pred, g['owner'], outputs, fields, reset, load, checked)
    duration = timings(a, n)
    for t, copied in roots.items():
        duration[t] *= (outputs[t] - copied) / outputs[t]
    plans = []
    with (out / 'schedule.inc').open('x') as f:
        print(f'constexpr unsigned search={SEARCH}, tasks={n};', file=f)
        print('static bool reset(const SSimTop &d){return ' + '||'.join('d.' + s.decode() for s in sorted(reset)) + ';}', file=f)
        print('static const Fn updates[]={' + ','.join(f'&SSimTop::mtUpdateStateW{i}' for i in range(lanes)) + '};', file=f)
        print('#ifdef SCHEDULE_TRACE\nstatic const Span destinations[]={', file=f)
        for i in range(lanes):
            print(f'{{offsetof(SSimTop,mtRegisterDstW{i}),sizeof(SSimTop::MtRegisterBlockW{i})}},', file=f)
        print('};\nstatic const Span staging[]={', file=f)
        for _, lo, hi in staging:
            print(f'{{{lo},{hi-lo}}},', file=f)
        print('};\n#endif', file=f)
        for w in widths:
            owner, sequence = place(g, order, pred, duration, w)
            plans.append(emit(f, g, sequence, pred, banks, owner, w))
        print('const Plan *choose(unsigned n){switch(n){', file=f)
        for w in widths:
            print(f'case {w}: return &p{w};', file=f)
        print('default: return nullptr;}}', file=f)
    info = dict(lanes=lanes, tasks=n, input_edges=removed, columns=count, plans=plans)
    (out / 'plan.json').write_text(json.dumps(info, indent=2))
    return columns, info
