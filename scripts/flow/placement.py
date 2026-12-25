"""Schedule a DAG without imposing worker order on unrelated operations."""
from collections import Counter
from graphlib import TopologicalSorter
from itertools import groupby


def coalesce_calls(graph, mode):
    """Keep an already ordered stream of host calls on a common worker.

    Consecutive external nodes cannot run in parallel. A cache-line transfer
    and a wait for the next owner's current task buy nothing on each link.
    Don't contract the nodes: each still has its own release and data inputs.
    """
    if mode == 'keep':
        return graph.home
    home = graph.home.copy()
    for _, items in groupby(enumerate(sorted(graph.effects)), lambda pair: pair[1] - pair[0]):
        tasks = [t for _, t in items]
        if len(tasks) < 2:
            continue
        lane, _ = Counter(home[t] for t in tasks).most_common(1)[0]
        for t in tasks:
            home[t] = lane
    return home


def reduce_edges(parents):
    """Drop only dependencies covered by an actual path, never by lane order."""
    order = list(TopologicalSorter(dict(enumerate(parents))).static_order())
    index = {v: i for i, v in enumerate(order)}
    closure = [0] * len(order)
    reduced = [set() for _ in order]
    for v in order:
        mask = 0
        for u in sorted(parents[v], key=index.get, reverse=True):
            if mask & (1 << u):
                continue
            reduced[v].add(u)
            mask |= closure[u]
        closure[v] = mask | (1 << v)
    return order, reduced


def place(parents, home, work, fixed, width, cluster, move, latency):
    """Bottom-level first, insert into idle gaps, charge inter-cache transfers.

    Placement is a heuristic. Only DAG edges and the owner's state phase
    are allowed to discharge a wait in the resulting out-of-order schedule.
    """
    order, parents = reduce_edges(parents)
    users = [[] for _ in order]
    for v in order:
        for u in parents[v]:
            users[u].append(v)
    priority = work.copy()
    for v in reversed(order):
        if users[v]:
            priority[v] += latency + max(priority[k] for k in users[v])
    gaps = [[(0, float('inf'))] for _ in range(width)]
    start = [0] * len(order)
    end = [0] * len(order)
    owner = home.copy()
    lanes = [[] for _ in range(width)]
    for v in sorted(order, key=lambda x: -priority[x]):
        # Use the last arrival from each sending lane. Earlier arrivals
        # can't affect the score when they pay the same transfer cost.
        arrivals = {}
        for u in parents[v]:
            w = owner[u]
            arrivals[w] = max(arrivals.get(w, 0), end[u])
        critical = sorted(arrivals, key=arrivals.get, reverse=True)
        best = None
        old = home[v]
        for w in ([old] if v in fixed else range(width)):
            at = 0
            for source in critical:
                ready = arrivals[source]
                if ready + latency <= at:
                    break
                if w != source:
                    ready += latency // 2 if w // cluster == source // cluster else latency
                at = max(at, ready)
            penalty = 0 if w == old else move // 2 if w // cluster == old // cluster else move
            if best and at + work[v] + penalty > best[0]:
                continue
            for j, (low, high) in enumerate(gaps[w]):
                begin = max(low, at)
                finish = begin + work[v]
                if finish <= high:
                    choice = (finish + penalty, finish, begin, w, j)
                    if best is None or choice < best:
                        best = choice
                    break
        _, finish, begin, w, j = best
        low, high = gaps[w][j]
        gaps[w][j:j+1] = ([(low, begin)] if begin > low else []) + [(finish, high)]
        start[v], end[v], owner[v] = begin, finish, w
        lanes[w].append(v)
    for lane in lanes:
        lane.sort(key=start.__getitem__)
    return parents, lanes, owner, end


def lower(parents, lanes, owner, end, state, window):
    """Generate a release per remote producer and a bounded local scoreboard."""
    width = len(lanes)
    n = len(owner)
    order = sorted(range(n), key=end.__getitem__)
    pos = {v: i for lane in lanes for i, v in enumerate(lane)}
    slots, deps, masks, credits = {}, [], [0] * n, [0] * n
    for v in order:
        covered = 1 << owner[v]
        for u in parents[v]:
            if end[u] >= end[v]:
                raise ValueError('non-forward edge')
            covered |= credits[u]
            if owner[v] == owner[u]:
                distance = pos[v] - pos[u]
                if distance <= 0:
                    raise ValueError('non-forward local dependency')
                if distance <= window:
                    masks[v] |= 1 << (64 - distance)
            elif u not in slots:
                slots[u] = width + len(slots)
        credits[v] = state[v] | covered
        state[v] &= ~covered
    ops = []
    for lane in lanes:
        for v in lane:
            start = len(deps)
            deps.extend(slots[u] for u in sorted(parents[v], key=end.__getitem__, reverse=True)
                        if owner[u] != owner[v])
            ops.append((v, start, len(deps), slots.get(v, 0), masks[v], state[v]))
    return ops, deps, slots
