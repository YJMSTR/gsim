"""Co-locate nearby publications only with identical, small subscriber sets."""


def emit(dispatch, out):
    lanes, ops, waits = (dispatch[k] for k in ('lanes', 'ops', 'waits'))
    worker = [w for w, lane in enumerate(lanes) for _ in lane]
    assert len(worker) == len(ops)
    publishers, readers = {}, {}
    for i, (position, a, b, slot, _, _) in enumerate(ops):
        assert position == i and 0 <= a <= b <= len(waits)
        if slot:
            assert slot >= len(lanes) and slot not in publishers
            publishers[slot] = i
            readers[slot] = set()
    for i, (_, a, b, *_) in enumerate(ops):
        for j in range(a, b):
            readers[waits[j]].add(worker[i])

    rows = []
    indices = {}
    for slot, i in publishers.items():
        group = rows[-1] if rows else None
        if (not group or worker[i] != worker[start] or i - start > 3
                or len(readers[slot]) > 4 or readers[slot] != readers[group[0]]):
            start = i
            group = []
            rows.append(group)
        indices[slot] = len(rows) * 8 + len(group)
        group.append(slot)
    vslot = [indices[s] if s else 0 for _, _, _, s, _, _ in ops]
    vjoins = [indices[s] for s in waits]

    # Recover producers from the new physical flags alone. No state token
    # is stored here; those have a separate padded array in the worker.
    reverse = {s: i for i, s in enumerate(vslot) if s}
    assert len(reverse) == len(publishers)
    seen = {s: set() for s in reverse}
    for i, (_, a, b, slot, _, _) in enumerate(ops):
        assert not vslot[i] if not slot else reverse[vslot[i]] == i
        for j in range(a, b):
            assert reverse[vjoins[j]] == publishers[waits[j]]
            seen[vjoins[j]].add(worker[i])
    for row, group in enumerate(rows, 1):
        assert 1 <= len(group) <= 4
        for k, slot in enumerate(group):
            cell = 8 * row + k
            assert seen[cell] == readers[slot] == readers[group[0]]
            assert worker[reverse[cell]] == worker[publishers[group[0]]]
            assert 0 <= reverse[cell] - publishers[group[0]] <= 3
            assert len(group) == 1 or len(seen[cell]) <= 4

    words = 8 * (len(rows) + 1)
    ctype = 'unsigned short' if words <= 65536 else 'unsigned'
    with (out/'vista.inc').open('x') as f:
        print(f'constexpr unsigned VistaWords={words};', file=f)
        for name, values in [('vslot', vslot), ('vjoins', vjoins)]:
            print(f'static constexpr {ctype} {name}[]={{'+','.join(map(str, values))+'};', file=f)
    single = sum(len(group) == 1 for group in rows)
    return dict(original_slots=len(publishers), reordered_rows=len(rows), shared_groups=len(rows)-single,
                single_groups=single, waits=len(waits), high_fanout=sum(len(v)>4 for v in readers.values()))
