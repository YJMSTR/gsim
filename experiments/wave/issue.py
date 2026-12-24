"""Generate the native, reorder-safe dependency plan for the wave scheduler."""

def reduce_dag(pred):
    """Transitive reduction for a forward DAG, using integer ancestor sets."""
    ancestors = [0] * len(pred)
    result = []
    for v, sources in enumerate(pred):
        reached = 0
        kept = []
        for u in sorted(sources, reverse=True):
            if (reached >> u) & 1:
                continue
            kept.append(u)
            reached |= ancestors[u] | (1 << u)
        assert all((reached >> u) & 1 for u in sources)
        ancestors[v] = reached
        result.append(kept)
    return result


def emit(out, name, units, edges, owner, diagnostics, prefix):
    """Append cold/prime/steady metadata matching Plan.ops' flat lane order."""
    assert name in ('cold', 'prime', 'steady')
    width = max(owner)+1
    count = len(units)
    task_op = {}
    for op, group in enumerate(units):
        assert len(group) in (1, 2)
        for task in group:
            assert task not in task_op
            task_op[task] = op

    lanes = [owner[group[0]] for group in units]
    rows = [[] for _ in range(width)]
    position = [0] * count
    for op, lane in enumerate(lanes):
        assert 0 <= lane < width
        position[op] = len(rows[lane])
        rows[lane].append(op)
    assert all(len(row) <= 128 for row in rows)

    pred = [set() for _ in units]
    for op, group in enumerate(units):
        for task in group:
            for source in edges[task]:
                assert source in task_op, (name, task, source)
                other = task_op[source]
                if other != op:
                    pred[op].add(other)

    # Diagnostic packets are drained in per-worker FIFO order. The original
    # late lane order is therefore mandatory even when no value edge exists.
    previous = [None] * width
    for op, group in enumerate(units):
        if any(task in diagnostics for task in group):
            lane = lanes[op]
            if previous[lane] is not None:
                pred[op].add(previous[lane])
            previous[lane] = op

    assert all(u < v for v, sources in enumerate(pred) for u in sources)
    pred = reduce_dag(pred)

    # One publication per source lane suffices for each consumer. Out-of-order
    # execution requires the publisher to depend explicitly on every source it
    # represents; unlike the old tickets, this never assumes lane completion
    # order. Same-lane dependencies remain cheap local bit tests.
    local = [set() for _ in units]
    remote = [[] for _ in units]
    publishers = set()
    for consumer, sources in enumerate(pred):
        by_lane = {}
        for source in sources:
            if lanes[source] == lanes[consumer]:
                local[consumer].add(source)
            else:
                by_lane.setdefault(lanes[source], []).append(source)
        for sources_in_lane in by_lane.values():
            publisher = max(sources_in_lane, key=position.__getitem__)
            remote[consumer].append(publisher)
            publishers.add(publisher)
            for source in sources_in_lane:
                if source != publisher:
                    local[publisher].add(source)

    flat = [op for row in rows for op in row]
    flat_index = [0] * count
    for index, op in enumerate(flat):
        flat_index[op] = index

    path = out / 'issue_plan.inc'
    with path.open('a') as f:
        def line(text):
            print(text, file=f)

        line(f'static const IssueOp issue_{name}_ops[]={{')
        waits = []
        metadata = []
        for op in flat:
            mask = [0, 0]
            for source in local[op]:
                assert lanes[source] == lanes[op]
                place = position[source]
                assert place < position[op]
                mask[place >> 6] |= 1 << (place & 63)
            indices = sorted(flat_index[source] for source in remote[op])
            metadata.append((mask, len(waits), len(indices), op in publishers))
            waits.extend(indices)
        for mask, offset, size, publish in metadata:
            line(f'{{{{0x{mask[0]:x}ull,0x{mask[1]:x}ull}},{offset},{size},{int(publish)}}},')
        line('};')
        line(f'static const unsigned issue_{name}_waits[]={{' +
             ','.join(map(str, waits or [0])) + '};')
        line(f'static IssueToken issue_{name}_tokens[{max(1, count)}]={{}};')
        line(f'static const IssueSchedule issue_{name}_schedule={{'
             f'issue_{name}_ops,issue_{name}_waits,issue_{name}_tokens}};')

        if name == 'steady':
            # A release may represent multiple same-lane sources. Re-close
            # the candidate set over the actual (reduced) issue graph. No
            # worker may wait on a host token or publish a deferred effect.
            eligible = set()
            masks = [[0, 0] for _ in rows]
            for op, group in enumerate(units):
                if not lanes[op] or group[0] not in prefix:
                    continue
                assert len(group) == 1
                if local[op] <= eligible and all(src in eligible for src in remote[op]):
                    eligible.add(op)
                    pos = position[op]
                    masks[lanes[op]][pos >> 6] |= 1 << (pos & 63)
            line('static constexpr Word front[width][2]={')
            for lo, hi in masks:
                line(f'{{0x{lo:x}ull,0x{hi:x}ull}},')
            line('};')
            line(f'static constexpr unsigned frontCount={len(eligible)};')
            line('inline const IssueSchedule &issue_schedule_for(const Plan &plan){')
            line('  if(&plan==&cold)return issue_cold_schedule;')
            line('  if(&plan==&prime)return issue_prime_schedule;')
            line('  return issue_steady_schedule;')
            line('}')
            return len(eligible)
    return 0
