"""Topology overlay: physical worker permutation is independent of the ticket program."""
from collections import Counter
from pathlib import Path
import os
import sys
import time
from network import DATA, E, OUT, P, PLAN, W, X, Network, bits, hardware, load_graph, read, save, state_access
import placement
sys.path.append(str(P / 'trees/engine/experiments/ind'))
import proof


def distances(rows):
    # Charge one hop across L3s; a socket crossing instead costs the OS distance ratio.
    nodes = {r['node'] for r in rows}
    distance = {n:list(map(int, Path(f'/sys/devices/system/node/node{n}/distance').read_text().split())) for n in nodes}
    def hops(a, b):
        x, y = a['node'], b['node']
        if x != y:
            return distance[x][y]/distance[x][x]
        return int(a['llc'] != b['llc'])
    return [[hops(a,b) for b in rows] for a in rows]


def assign(rows, net, forecast):
    # Equal votes per observed signal, not per field (Q would drown out the critical chain).
    signals = {k: net.edges[k] for k in ('unique','critical','credit','Q','D')}
    if forecast is not None:
        signals.update(guard=net.edges['guard'], forecast=forecast.edges['forecast'])
    votes = Counter()
    for counter in signals.values():
        total = sum(c for (a,b),c in counter.items() if a != b)
        for pair,c in counter.items():
            if pair[0] != pair[1]:
                votes[pair] += c/total
    hops = distances(rows)
    def objective(order):
        return sum(weight*hops[order[a]][order[b]] for (a,b),weight in votes.items())
    ids = list(range(len(rows)))
    initial = cost = objective(ids)
    # Keep the host(s) in place, and preserve the admitted CPU set exactly.
    movable = [w for w in ids if w and (forecast is not None or w != len(rows)//2)]
    swaps = []
    while True:
        best = (cost, None)
        for i,a in enumerate(movable):
            for b in movable[i+1:]:
                if not hops[ids[a]][ids[b]]:
                    continue
                ids[a],ids[b] = ids[b],ids[a]
                value = objective(ids)
                ids[a],ids[b] = ids[b],ids[a]
                if value + 1e-12 < best[0]:
                    best = value, (a,b)
        if not best[1]:
            break
        cost, (a,b) = best
        swaps.append([a,b])
        ids[a],ids[b] = ids[b],ids[a]
    return dict(permutation=ids, initial=initial, final=cost, swaps=swaps)


def remote(rows, a, b):
    return rows[a]['node'] != rows[b]['node'] or rows[a]['llc'] != rows[b]['llc']


def unlock(net, rows, g, single):
    """Restore the real dual DAG before dropping *artificial* local issue order."""
    tags = net.tags
    by_task = {(t,inst):i for i,(t,m) in enumerate(tags) for inst in bits(m)}
    parents = [set() for _ in tags]
    for (t,inst),i in by_task.items():
        parents[i].update(by_task[u,inst] for u in g.parents[t])
    # Also preserve the original batch builder's stronger fixed-order chains.
    owner = {t:single.owner[i] for i,(t,m) in enumerate(single.tags)}
    last = {}
    for i in net.order:
        t,m = tags[i]
        if t in g.fixed:
            key = (owner[t],m)
            if key in last:
                parents[i].add(last[key])
            last[key] = i
    relaxed = 0
    for i in range(1,len(tags)):
        w = net.owner[i]
        if w != net.owner[i-1]:
            continue
        # Only let pure co-issues bypass a pure predecessor stalled at an L3 boundary.
        if tags[i][1] == tags[i-1][1] == 3 and any(remote(rows, w, net.owner[p]) for p in net.remote[i-1]):
            relaxed += 1
        else:
            parents[i].add(i-1)
    order, reduced = placement.reduce_edges(parents)
    rank = [0]*len(tags)
    for j,i in enumerate(order):
        rank[i] = j
    lanes = [[] for _ in rows]
    for i,w in enumerate(net.owner):
        lanes[w].append(i)
    ops, waits, _ = placement.lower(reduced, lanes, net.owner, rank, [(1<<len(rows))-1]*len(tags), 16)
    return dict(lanes=net.raw['lanes'], ops=ops, waits=waits), relaxed


def frontier(net, rows):
    """Keep all same-cluster polls. Remove a remote acquire only through a proven carrier."""
    ops = net.raw['ops']
    done = [0]*len(ops)
    state = [0]*len(ops)
    rank = {i:r for r,i in enumerate(net.order)}
    keep = [set() for _ in ops]
    credits = [0]*len(ops)
    for i in net.order:
        w = net.owner[i]
        before, banks = 0, 1<<w
        for p in net.local[i]:
            before |= done[p]
            banks |= state[p]
        for p in sorted(net.remote[i], key=rank.get, reverse=True):
            if remote(rows,w,net.owner[p]) and before & (1<<p):
                continue
            keep[i].add(p)
            before |= done[p]
            banks |= state[p]
        assert all(before & (1<<p) for p in net.preds[i])
        credit = ops[i][5]
        for b in bits(credit & banks):
            if remote(rows,w,b):
                credit ^= 1<<b
        credits[i] = credit
        state[i] = banks | credit
        assert state[i] & ops[i][5] == ops[i][5]
        done[i] = before | 1<<i
    publish = set().union(*keep)
    result, waits = [], []
    for i,(_,a,b,slot,mask,_) in enumerate(ops):
        first = len(waits)
        waits.extend(ops[u][3] for u in net.remote[i] if u in keep[i])
        result.append([i, first, len(waits), slot if i in publish else 0, mask, credits[i]])
    return dict(lanes=net.raw['lanes'], ops=result, waits=waits)


def array(name, kind, items):
    return f'static constexpr {kind} {name}[] = {{\n' + ',\n'.join(map(str,items)) + '\n};\n'


def emit(name, raw, include_lanes):
    ops = raw['ops']
    code = []
    if include_lanes:
        tags = [tag for lane in raw['lanes'] for tag in lane]
        code.append(array(name+'Ops','Op',(
            f'{{{m}ULL,{c}ULL,{a},{b},{tags[i][0]},{s},{tags[i][1]}}}' for i,a,b,s,m,c in ops)))
        code.append(array(name+'Deps','unsigned short',raw['waits'] or [0]))
        at = 0
        lanes = []
        for lane in raw['lanes']:
            count = sum(bool(m) for t,m in lane)
            lanes.append(f'{{{name}Ops+{at},{name}Deps,{count},{len(lane)}}}')
            at += len(lane)
        code.append(array(name,'Lane',lanes))
    width = len(raw['lanes'])
    capacity = max(width,max(op[3] for op in ops)+1)
    assert capacity <= 65536
    source = list(range(width))+[-1]*(capacity-width)
    owners = [w for w,lane in enumerate(raw['lanes']) for _ in lane]
    for i,_,_,s,_,_ in ops:
        if s:
            source[s] = owners[i]
    assert all(source[s] >= 0 for s in raw['waits'])
    code.append(array(name+'Source','int',source))
    return ''.join(code), capacity


def main():
    started = time.monotonic()
    rows = hardware(os.sched_getaffinity(0))
    assert rows == read(DATA/'atNetwork/topology.json')
    g,info,work = load_graph()
    access = state_access(info,len(work))
    guards = set(read(PLAN/'event.json')['selected'])
    targets = read(PLAN/'forward.json')['targets']
    def make(raw):
        return Network(raw, work, access, guards)
    raw = read(PLAN/'plans.json')
    base = {label:make(raw[label]) for label in ('normal','timed','joint')}
    identity = list(range(W))
    maps = {label:assign(rows, base[label], base.get('timed') if label=='normal' else None) for label in ('normal','joint')}
    # A no-improvement solution remains identity. In that case use interleaving only as a negative control.
    for label,m in maps.items():
        if m['permutation'] != identity:
            m['alternative'] = m['permutation']
            m['kind'] = 'solver'
        else:
            groups = {}
            for i,r in enumerate(rows):
                groups.setdefault(r['llc'],[]).append(i)
            m['alternative'] = [x for col in zip(*groups.values(),strict=True) for x in col]
            m['kind'] = 'striped-control'
        assert sorted(m['alternative']) == identity
    meta = dict(hardware=rows, maps=maps, layouts={})
    # Optional projection only: never request a CPU, change memory policy, or create a thread there.
    if len(sys.argv)>1:
        split = hardware(map(int,sys.argv[1].split(',')))
        assert len(split) == W and len({r['node'] for r in split}) > 1
        meta['projection_only'] = dict(hardware=split, layouts={})
        for label,net in base.items():
            alt = assign(split,net,base['timed'] if label != 'joint' else None)
            meta['projection_only']['layouts'][label] = dict(initial=net.measure(split), mapping=alt,
                projected=net.measure([split[i] for i in alt['permutation']]))
    text = [array('admitted','int',[r['cpu'] for r in rows])]
    pool = 0
    for label,m in maps.items():
        text.append(array(label+'Map','unsigned',m['alternative']))
    for label,net in base.items():
        code,size = emit(label,net.raw,False)
        pool = max(pool,size)
        text.append(code)
    for label,net in base.items():
        mapping = maps['joint' if label=='joint' else 'normal']['alternative']
        for p,indices in enumerate((identity,mapping)):
            hw = [rows[i] for i in indices]
            candidate, relaxed = net,0
            if label == 'joint':
                rebuilt, relaxed = unlock(net, hw, g, base['normal'])
                candidate = make(rebuilt)
            output = frontier(candidate, hw)
            after = make(output)
            assert net.tags == after.tags and net.owner == after.owner
            tag = f'{label}At{p}'
            code,size = emit(tag, output, True)
            pool = max(pool,size)
            text.append(code)
            text.append(array(tag+'Group','unsigned',[next(i for i,v in enumerate(hw) if not remote(hw,j,i)) for j in identity]))
            report = proof.check(g, info, label, output, targets if label=='timed' else [])
            assert report['check']['ok']
            meta['layouts'][tag] = dict(before=net.measure(hw), after=after.measure(hw), relaxed=relaxed,
                                         wait_delta=len(output['waits'])-len(net.raw['waits']))
            save(E/(tag+'.json'), output)
            save(E/(tag+'.proof.json'),report)
            print(tag,'wait delta',meta['layouts'][tag]['wait_delta'],'relaxed',relaxed, 'cross',
                  meta['layouts'][tag]['before']['edges']['wait']['cross_llc'],after.measure(hw)['edges']['wait']['cross_llc'],flush=True)
    text.append(f'constexpr unsigned Capacity=Slots>{pool}?Slots:{pool};\n')
    inc = OUT/'topology.inc'
    inc.write_text(''.join(text))
    import hashlib
    meta.update(seconds=time.monotonic()-started, sha256=hashlib.sha256(inc.read_bytes()).hexdigest())
    save(E/'layout.json',meta)
    print('maps', maps, 'seconds', meta['seconds'])


if __name__ == '__main__':
    main()
