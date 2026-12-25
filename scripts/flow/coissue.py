"""Co-issue pure compute of two model instances on shared physical lanes.

A lane entry is ``(task, mask)`` with ``mask`` in {1, 2, 3}:
- ``mask == 3``: the lane runs ``task`` once on object 0 and once on object 1.
  Only pure tasks (outside ``g.fixed`` and ``info``'s opaque set, including host
  effects, diagnostics, heap references and other external calls) are fused.
- ``mask == 1``: the lane runs ``task`` on object 0 only, placed exclusively in
  the first half of lanes (``0 .. half-1``).
- ``mask == 2``: the lane runs ``task`` on object 1 only, placed exclusively in
  the second half of lanes (``half .. workers-1``; for ``workers == 1`` both
  halves share lane 0).

Every original task ``t`` is covered either by one ``(t, 3)`` entry or by one
``(t, 1)`` and one ``(t, 2)`` entry. ``parents`` maps every scheduled entry to
its direct predecessors (after transitive reduction) and contains:
- both instances' ``g.parents`` reachability, effects included: an original
  edge ``u -> v`` constrains instance 0's execution of ``u`` before instance
  0's execution of ``v`` and instance 1's ``u`` before instance 1's ``v``;
- program order of fixed/diagnostic tasks sharing the same logical ``owner[t]``;
- non-overlapping lane order consistent with the computed start times, so no
  executor (pure dataflow or in-order spinning per lane) can deadlock.

Per-host state tokens, ``g.state`` waits, event handling, mounting of model
pointers and host-effect synchronization belong to the caller's C++ executor.
No task names, model names or fixed task IDs are special-cased.
"""
import heapq


def _topo_order(nodes, parents):
    """Deterministic Kahn topological order with tie-break by node tuple."""
    node_set = set(nodes)
    indeg = {v: 0 for v in nodes}
    children = {v: [] for v in nodes}
    for v in nodes:
        seen = set()
        for u in parents[v]:
            if u not in node_set:
                raise ValueError('dependency references a node outside the graph')
            if u not in seen:
                seen.add(u)
                children[u].append(v)
        indeg[v] = len(seen)
    for v in nodes:
        children[v].sort()
    heap = [v for v in nodes if indeg[v] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        v = heapq.heappop(heap)
        order.append(v)
        for c in children[v]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(heap, c)
    if len(order) != len(node_set):
        raise ValueError('dependency graph contains a cycle')
    return order, children


def _reduce(parents, order):
    """Drop only edges covered by a path through another parent (exact order)."""
    index = {v: i for i, v in enumerate(order)}
    closure = [0] * len(order)
    reduced = {}
    for v in order:
        mask = 0
        keep = set()
        for u in sorted(parents[v], key=index.__getitem__, reverse=True):
            bit = 1 << index[u]
            if mask & bit:
                continue
            keep.add(u)
            mask |= closure[index[u]]
        reduced[v] = keep
        closure[index[v]] = mask | (1 << index[v])
    return reduced


def synthesize(g, info, work, owner, workers):
    """Build dual-instance co-issue lanes, dependency map and cost metrics."""
    n = len(g.parents)
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a positive integer')
    if len(work) != n or len(owner) != n:
        raise ValueError('work, owner and g.parents must have equal length')
    _readers, _writers, opaque, _states, _exposed = info

    lanes = [[] for _ in range(workers)]
    fixed = set(g.fixed)
    # Co-issue is allowed only for tasks free of host effects, diagnostics,
    # fixed-worker constraints and opaque/pointer/call side effects.
    unsafe = fixed | set(g.effects) | set(opaque)
    co = [t not in unsafe for t in range(n)]

    original_parents = {v: set(g.parents[v]) for v in range(n)}
    topo, _ = _topo_order(list(range(n)), original_parents)
    reduced_original = _reduce(original_parents, topo)

    def node_for(t, instance):
        if co[t]:
            return (t, 3)
        return (t, 1) if instance == 0 else (t, 2)

    nodes = sorted(
        [(t, 3) for t in range(n) if co[t]] +
        [(t, m) for t in range(n) if not co[t] for m in (1, 2)]
    )
    base_parents = {x: set() for x in nodes}
    for v in range(n):
        for u in reduced_original[v]:
            base_parents[node_for(v, 0)].add(node_for(u, 0))
            base_parents[node_for(v, 1)].add(node_for(u, 1))

    # Fixed and diagnostic tasks sharing a logical owner keep program order.
    # Walking original topological order cannot introduce a cycle. These tasks
    # are never co-issued, so both per-instance nodes exist.
    groups = {}
    for t in topo:
        if t in fixed:
            groups.setdefault(owner[t], []).append(t)
    extra_order_edges = 0
    for seq in groups.values():
        for a, b in zip(seq, seq[1:]):
            extra_order_edges += 1
            base_parents[(b, 1)].add((a, 1))
            base_parents[(b, 2)].add((a, 2))

    co_topo, children = _topo_order(nodes, base_parents)
    cost = {}
    for x in nodes:
        unit = max(1, int(round(work[x[0]])))
        # One physical worker executes mask 3 on both objects back to back.
        cost[x] = unit * (2 if x[1] == 3 else 1)
    priority = {}
    for x in reversed(co_topo):
        priority[x] = cost[x] + max((priority[c] for c in children[x]), default=0)

    # Local halves: disjoint lane sets whenever workers >= 2.
    split = workers // 2 if workers >= 2 else 0
    h0 = list(range(split)) if workers >= 2 else [0]
    h1 = list(range(split, workers)) if workers >= 2 else [0]
    eligible = {1: h0, 2: h1, 3: list(range(workers))}

    gaps = [[(0, float('inf'))] for _ in range(workers)]
    unplaced = {x: len(base_parents[x]) for x in nodes}
    ready = [(-priority[x], x[0], x[1]) for x in nodes if unplaced[x] == 0]
    heapq.heapify(ready)
    start, finish = {}, {}
    placed = 0
    while ready:
        _, t, m = heapq.heappop(ready)
        x = (t, m)
        ready_at = max((finish[p] for p in base_parents[x]), default=0)
        duration = cost[x]
        best = None
        for w in eligible[m]:
            lane_gaps = gaps[w]
            for j, (low, high) in enumerate(lane_gaps):
                begin = low if low > ready_at else ready_at
                end = begin + duration
                if end <= high:
                    cand = (end, begin, w, j)
                    if best is None or cand < best:
                        best = cand
                    break
        end, begin, w, j = best
        low, high = gaps[w][j]
        gaps[w][j:j+1] = ([(low, begin)] if begin > low else []) + [(end, high)]
        start[x], finish[x] = begin, end
        lanes[w].append(x)
        placed += 1
        for c in children[x]:
            unplaced[c] -= 1
            if unplaced[c] == 0:
                heapq.heappush(ready, (-priority[c], c[0], c[1]))
    if placed != len(nodes):
        raise ValueError('scheduling did not place every node')

    for lane in lanes:
        lane.sort(key=lambda x: (start[x], x[0], x[1]))

    # Lane order is consistent with all finish/start times and costs > 0, so
    # adding lane-predecessor edges keeps the graph acyclic with strictly
    # increasing start times along every edge. This prevents in-order lane
    # spinning from waiting on a token that sits behind a later lane item.
    lane_edges = 0
    final_parents = {x: set(ps) for x, ps in base_parents.items()}
    for lane in lanes:
        for prev, cur in zip(lane, lane[1:]):
            final_parents[cur].add(prev)
            lane_edges += 1

    schedule_order = sorted(nodes, key=lambda x: (start[x], x[0], x[1]))
    parents = _reduce(final_parents, schedule_order)

    coissued = sum(1 for t in range(n) if co[t])
    lane_busy = [0] * workers
    lane_finish = [0] * workers
    for w, lane in enumerate(lanes):
        lane_busy[w] = sum(cost[x] for x in lane)
        lane_finish[w] = max((finish[x] for x in lane), default=0)
    metrics = {
        'tasks': n,
        'workers': workers,
        'nodes': len(nodes),
        'coissued': coissued,
        'split_pairs': n - coissued,
        'coissue_ratio': (coissued / n) if n else 0.0,
        'fixed_tasks': sum(1 for t in range(n) if t in fixed),
        'opaque_tasks': sum(1 for t in range(n) if t in opaque),
        'edges': sum(len(ps) for ps in parents.values()),
        'base_edges': sum(len(ps) for ps in base_parents.values()),
        'diagnostic_owner_edges': extra_order_edges,
        'lane_order_edges': lane_edges,
        'estimated_finish': max(finish.values(), default=0),
        'lane_busy': lane_busy,
        'lane_finish': lane_finish,
        'half_split': split,
    }
    return lanes, parents, metrics
