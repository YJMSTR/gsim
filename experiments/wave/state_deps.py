"""Generate per-operation state-release waits with a happens-before proof."""
from pathlib import Path


def emit(out, name, units, owner, state_readers, effects):
    """Append masks in Plan.ops order for cold, prime, then steady.

    A mandatory ancestor is a release/acquire witness: its own state release,
    or a state wait it performs, also covers every descendant. No lane order
    is used as a witness, since issue execution is deliberately out of order.
    """
    assert name in ('cold', 'prime', 'steady')
    width = max(owner) + 1
    assert width <= 64
    count = len(units)
    task_op = {}
    for op, group in enumerate(units):
        assert len(group) in (1, 2)
        for task in group:
            assert task not in task_op
            task_op[task] = op

    lanes = [owner[group[0]] for group in units]
    assert all(0 <= lane < width for lane in lanes)
    direct = [0] * count
    pred = [set() for _ in units]
    for op, group in enumerate(units):
        for at, task in enumerate(group):
            readers = state_readers[task]
            assert all(0 <= worker < width for worker in readers)
            direct[op] |= sum(1 << worker for worker in readers)
            for source in effects[task]:
                assert source in task_op, (name, task, source)
                other = task_op[source]
                if other == op:
                    # A fused pair executes in its listed order.
                    assert group.index(source) < at, (name, source, task)
                else:
                    assert other < op, (name, source, task)
                    pred[op].add(other)

    # known[v] is the set of state releases proven before v. Every set bit in
    # masks[v] is necessary; every omitted bit has an ancestor/own-lane proof.
    known = [0] * count
    masks = [0] * count
    for op in range(count):
        inherited = 0
        for source in pred[op]:
            inherited |= known[source]
        before = inherited | (1 << lanes[op])
        masks[op] = direct[op] & ~before
        known[op] = before | direct[op]

    # Check the emitted witnesses, rather than merely re-checking direct sets:
    # each requirement must be an own release, a wait here, or inherited from
    # a mandatory predecessor whose emitted wait/own release proves it.
    proven = [0] * count
    for op in range(count):
        available = masks[op] | (1 << lanes[op])
        for source in pred[op]:
            available |= proven[source]
        assert not direct[op] & ~available, (name, units[op])
        proven[op] = available

    rows = [[] for _ in range(width)]
    for op, lane in enumerate(lanes):
        rows[lane].append(op)
    flat = [op for row in rows for op in row]
    text = ','.join(f'0x{masks[op]:x}ull' for op in flat) or '0ull'
    with (Path(out) / 'state_deps.inc').open('a') as f:
        print(f'static constexpr uint64_t {name}_state[]={{{text}}};', file=f)
