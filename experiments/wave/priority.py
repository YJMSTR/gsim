"""Place the original and mixed cuts on one common set of workers."""

def distribute(groups, edges, owner, duration, locks, diagnostics, penalty):
    """Place mobile work using measured service times and release latencies.

    Every hard-bound task, worker-private operation and diagnostic stream
    stays on its original lane. Lane preference is a cost, not a new edge.
    """
    work = [sum(duration[t]+150 for t in group) for group in groups]
    ids = {t:i for i,g in enumerate(groups) for t in g}
    lanes = [owner[g[0]] for g in groups]
    width = max(owner)+1
    parents = [{ids[v] for t in group for v in edges[t]}-{i} for i,group in enumerate(groups)]
    last = {}
    for i,g in enumerate(groups):
        if g[0] in diagnostics:
            if lanes[i] in last:
                parents[i].add(last[lanes[i]])
            last[lanes[i]] = i
    users = [[] for g in groups]
    for i,sources in enumerate(parents):
        for u in sources:
            assert u<i
            users[u].append(i)
    ranks = work.copy()
    for i in range(len(groups)-1,-1,-1):
        ranks[i] += max((ranks[v]+220 for v in users[i]),default=0)
    # Consider tasks in bottom-level order. Keep insertion gaps, since a
    # critical task can reserve a lane well before all its inputs arrive.
    holes = [[(0,1e15)] for _ in range(width)]
    finish = [0]*len(groups)
    starts = [0]*len(groups)
    placed = owner.copy()
    counts = [0]*width
    hard = {'pin','worker_private','opaque_call','binding','non_normal'}
    for i in sorted(range(len(groups)),key=lambda k:-ranks[k]):
        t = groups[i][0]
        keep = len(groups[i])>1 or not hard.isdisjoint(locks[t])
        old = owner[t]
        start = max((finish[u] for u in parents[i]), default=0)
        fast = sorted(parents[i],key=finish.__getitem__,reverse=True)[:3]
        best = None
        for w in ([old] if keep else range(width)):
            if not keep and counts[w]>=108:
                continue
            ready = start
            for u in fast:
                v = lanes[u]
                ready = max(ready,finish[u]+(0 if v==w else 145 if v//8==w//8 else 300))
            tax = 0 if w==old else penalty * (0.5 if w//8==old//8 else 1)
            for j,(lo,hi) in enumerate(holes[w]):
                at = max(lo,ready)
                end = at+work[i]
                if end > hi:
                    continue
                choice = (end+tax, end, at, w, j)
                if best is None or choice<best:
                    best = choice
                break
        _,end,at,w,j = best
        lo,hi = holes[w][j]
        holes[w][j:j+1] = ([(lo,at)] if at-lo>160 else []) + ([(end,hi)] if hi-end>160 else [])
        starts[i], finish[i], placed[t], lanes[i] = at,end,w,w
        counts[w] += 1
    assert max(counts)<=128
    print('placement',penalty,'moved',sum(x!=y for x,y in zip(owner,placed)),
          'max lane',max(counts),'span',int(max(finish)),flush=True)
    return placed, sorted(range(len(groups)),key=starts.__getitem__)
