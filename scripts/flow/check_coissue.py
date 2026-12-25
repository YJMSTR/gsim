#!/usr/bin/env python3
"""Small-graph edge-case checks for coissue.synthesize (run by PI, stdlib only)."""
import heapq
import json

from graph import Graph
from coissue import synthesize


def make_graph(n, parents=None, fixed=(), effects=(), home=None):
    parents = parents if parents is not None else [set() for _ in range(n)]
    home = list(home) if home is not None else [0] * n
    return Graph(
        model='Toy', controller='Toy.cpp', width=max(1, max(home, default=0) + 1),
        capacity=max(n + 8, 16), home=home, cost=[1] * n, parents=parents,
        state=[1 << w for w in home], fixed=set(fixed), effects=set(effects),
        sources=[None] * n,
    )


def make_info(n, opaque=()):
    return {}, {}, set(opaque), set(), set()


def topo_indices(parents):
    n = len(parents)
    indeg = [0] * n
    children = [[] for _ in range(n)]
    for v in range(n):
        for u in parents[v]:
            children[u].append(v)
            indeg[v] += 1
    ready = sorted(v for v in range(n) if indeg[v] == 0)
    order = []
    while ready:
        v = ready.pop(0)
        order.append(v)
        for c in children[v]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
                ready.sort()
    assert len(order) == n, 'test fixture itself is cyclic'
    return {v: i for i, v in enumerate(order)}


def verify(name, g, info, work, owner, workers):
    n = len(g.parents)
    lanes, parents, metrics = synthesize(g, info, work, owner, workers)
    lanes2, parents2, metrics2 = synthesize(g, info, work, owner, workers)
    assert lanes == lanes2 and parents == parents2 and metrics == metrics2, (name, 'non-deterministic')
    assert len(lanes) == workers
    json.dumps(metrics)  # PI serializes metrics to JSON

    pos = {}
    for w, lane in enumerate(lanes):
        for i, x in enumerate(lane):
            task, mask = x
            assert isinstance(task, int) and mask in (1, 2, 3), (name, x)
            assert x not in pos, (name, 'duplicate entry', x)
            pos[x] = (w, i)

    split = workers // 2 if workers >= 2 else 0
    h0, h1 = set(range(split)), set(range(split, workers))
    unsafe = set(g.fixed) | set(g.effects) | set(info[2])
    for t in range(n):
        co = (t, 3) in pos
        if co:
            assert (t, 1) not in pos and (t, 2) not in pos, (name, 'mixed masks', t)
            assert t not in unsafe, (name, 'unsafe task co-issued', t)
        else:
            assert (t, 1) in pos and (t, 2) in pos, (name, 'missing instance task', t)
            assert pos[(t, 1)][0] in h0 or workers == 1, (name, 'mask 1 outside local half', t)
            assert pos[(t, 2)][0] in h1 or workers == 1, (name, 'mask 2 outside local half', t)

    assert set(parents) == set(pos), (name, 'parents keys differ from lane entries')
    for x, ps in parents.items():
        assert isinstance(ps, set) and x not in ps
        for p in ps:
            assert p in pos, (name, 'parent not a scheduled entry', p)

    # Topological order of the co-issue dependency graph and ancestor bitsets.
    index = {x: i for i, x in enumerate(sorted(pos))}
    indeg = {x: 0 for x in pos}
    children = {x: [] for x in pos}
    for x, ps in parents.items():
        indeg[x] = len(ps)
        for p in ps:
            children[p].append(x)
    heap = [x for x in pos if indeg[x] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        x = heapq.heappop(heap)
        order.append(x)
        for c in children[x]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(heap, c)
    assert len(order) == len(pos), (name, 'parents has a cycle')

    def entry(t, inst):
        return (t, 3) if (t, 3) in pos else (t, 1 if inst == 0 else 2)

    # Exact reachability of every original edge in each instance from parents alone.
    ancestors = {x: 0 for x in pos}
    for x in order:
        m = 0
        for p in parents[x]:
            m |= ancestors[p] | (1 << index[p])
        ancestors[x] = m
    for v in range(n):
        for u in g.parents[v]:
            for inst in (0, 1):
                assert ancestors[entry(v, inst)] & (1 << index[entry(u, inst)]), (
                    name, 'lost g.parents reachability', inst, u, v)
    # Same logical owner program order for fixed/diagnostic tasks.
    orig_topo = topo_indices(g.parents)
    for a in g.fixed:
        for b in g.fixed:
            if a != b and owner[a] == owner[b] and orig_topo[a] < orig_topo[b]:
                for inst in (0, 1):
                    assert ancestors[entry(b, inst)] & (1 << index[entry(a, inst)]), (
                        name, 'diagnostic program order lost', a, b, inst)

    # Executor model A: strict in-order lane heads, spinning on parents tokens.
    heads = [0] * workers
    done = set()
    logs = [[], []]
    steps = 0
    total = len(pos)
    while len(done) < total:
        progressed = False
        for w in range(workers):
            if heads[w] >= len(lanes[w]):
                continue
            x = lanes[w][heads[w]]
            if parents[x] <= done:
                done.add(x)
                heads[w] += 1
                steps += 1
                progressed = True
                t, m = x
                if m & 1:
                    logs[0].append(t)
                if m & 2:
                    logs[1].append(t)
        assert progressed, (name, 'in-order lane executor deadlocked', len(done), total)
    assert steps == total

    for inst, log in enumerate(logs):
        assert sorted(log) == list(range(n)), (name, 'wrong per-instance task multiset', inst)
        seen = [0] * n
        for i, t in enumerate(log):
            seen[t] = i
        for v in range(n):
            for u in g.parents[v]:
                assert seen[u] < seen[v], (name, 'in-order lane violated g.parents', inst, u, v)

    # Executor model B: pure dataflow on parents alone (ignores lane order).
    done_b = set()
    while len(done_b) < total:
        ready = [x for x in pos if x not in done_b and parents[x] <= done_b]
        assert ready, (name, 'dataflow executor deadlocked')
        for x in ready:
            done_b.add(x)

    for key in ('coissued', 'split_pairs', 'nodes', 'edges', 'estimated_finish'):
        assert isinstance(metrics[key], int)
    assert metrics['nodes'] == total


def main():
    # 1. Empty graph.
    verify('empty-2', make_graph(0), make_info(0), [], [], 2)
    verify('empty-4', make_graph(0), make_info(0), [], [], 4)

    # 2. Single pure vs fixed vs opaque task.
    verify('pure-1', make_graph(1), make_info(1), [5], [1], 2)
    verify('fixed-1', make_graph(1, fixed={0}, effects={0}), make_info(1, {0}), [5], [0], 2)
    verify('opaque-only-1', make_graph(1, fixed=set(), effects=set()), make_info(1, {0}), [5], [1], 3)

    # 3. Dense transitive parents, effects chain, diagnostics sharing folded owner.
    n = 24
    parents = [{u for u in range(v)} for v in range(n)]
    effects = {2, 7, 15}
    diag_extra = {1, 4, 5, 11, 19, 22}
    fixed = effects | diag_extra
    home = [i % 6 for i in range(n)]  # 6 native lanes folded to 3 owners
    owner = [h % 3 for h in home]
    g = make_graph(n, parents, fixed, effects, home)
    work = [1 + (t * 7) % 23 for t in range(n)]
    for workers in (1, 2, 3, 4, 5):
        verify('dense-w%d' % workers, g, make_info(n, opaque=fixed | {9}), work, owner, workers)

    # 4. Two long independent chains (one pure, one effect) with cross links.
    n2 = 18
    p2 = [set() for _ in range(n2)]
    for v in range(1, n2):
        p2[v].add(v - 1)
    for v in range(9, n2):
        p2[v].add(v - 9)
    fx = {8, 17}
    verify('cross-chain-3', make_graph(n2, p2, fx, {17}, [i % 4 for i in range(n2)]),
           make_info(n2, fx), [0 if i == 3 else 1 + (i % 5) for i in range(n2)],
           [i % 3 for i in range(n2)], 3)

    # 5. Guards reject malformed input and cycles.
    cyc = make_graph(2, [{1}, {0}])
    try:
        synthesize(cyc, make_info(2), [1, 1], [0, 0], 2)
    except ValueError:
        pass
    else:
        raise AssertionError('cyclic g.parents not rejected')
    try:
        synthesize(make_graph(2), make_info(2), [1], [0, 0], 2)
    except ValueError:
        pass
    else:
        raise AssertionError('mismatched work length not rejected')

    print('coissue small-graph checks passed')


if __name__ == '__main__':
    main()
