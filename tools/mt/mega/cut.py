"""Compile an adjacent-cycle cut from a certified order and byte footprints.

The caller authenticates the complete input bundle. Intervals are half-open
model byte ranges. Updates are in bank order; task records include every body
variant and the auxiliary reads made by probes, keys and feedback checks.
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path


WORKERS = 48
WINDOW = 16
ALL_BANKS = (1 << WORKERS) - 1
ALL_TAIL = (1 << WINDOW) - 1


@dataclass
class Access:
    reads: list = field(default_factory=list)
    writes: list = field(default_factory=list)
    opaque: bool = False
    event: bool = False


@dataclass(frozen=True)
class Candidate:
    lane: int
    delta: int
    task: int
    states: int


def _bits(mask: int):
    while mask:
        yield (mask & -mask).bit_length() - 1
        mask &= mask - 1


def _boundary(path: Path) -> tuple[list[int], list[Candidate]]:
    # Only the certified namespace is used, not the baseline schedule.
    _, marker, order = path.read_text(encoding="ascii").partition("namespace certified {")
    if not marker or not re.search(r"\blaneWindow\s*=\s*16;", order):
        raise ValueError("expected a certified order with a 16-task window")

    def array(name):
        match = re.search(rf"\b{name}\[\]\s*=\s*\{{(.*?)\}};", order, re.S)
        if not match:
            raise ValueError(f"missing certified {name} in {path}")
        return match[1]

    starts = [int(x) for x in array("laneStarts").split(",")]
    if len(starts) != WORKERS + 1 or starts[0] != 0:
        raise ValueError(f"expected {WORKERS} lanes starting at zero")
    ops = [tuple(map(int, row)) for row in re.findall(
        r"\{(\d+)ULL,(\d+)ULL,(\d+),(\d+),(\d+),(\d+)\}", array("laneOps")
    )]
    if len(ops) != starts[-1] or sorted(op[4] for op in ops) != list(range(len(ops))):
        raise ValueError("certified operations must cover each task exactly once")

    tail = []
    roots = []
    for lane, (start, end) in enumerate(zip(starts, starts[1:])):
        if end - start <= 2 * WINDOW + 1:
            raise ValueError(f"lane {lane} is too short for the adjacent-cycle cut")
        tail.extend(op[4] for op in ops[end - WINDOW:end])
        if lane == 0:
            continue
        # At delta <= WINDOW there are no implicit prefix dependencies.
        # A root must also have no local mask bits or explicit remote joins.
        for delta in range(WINDOW + 1):
            local, states, _, joins, task, _ = ops[start + delta]
            if not local and not joins:
                if states & ~ALL_BANKS:
                    raise ValueError(f"task {task} requires an invalid bank")
                roots.append(Candidate(lane, delta, task, states))
    return tail, roots


def _footprints(inputs: Path, tasks: list[int]) -> list[Access]:
    opaque = set(json.loads((inputs / "opaque.json").read_bytes()))
    info = {task: Access(opaque=task in opaque) for task in tasks}
    missing = set(tasks)
    with (inputs / "footprints.jsonl").open(encoding="ascii") as rows:
        for line, text in enumerate(rows, 1):
            row = json.loads(text)
            task = row["task"]
            if task not in info:
                raise ValueError(f"footprints.jsonl:{line}: unexpected task {task}")
            access = info[task]
            access.reads.extend(row["reads"])
            if "status" not in row and "writes" not in row:
                # Auxiliary reads are additional evidence, never a body.
                continue
            missing.discard(task)
            access.writes.extend(row["writes"])
            status = row["status"]
            if status == "event":
                access.event = True
            elif status != "clean":
                access.opaque = True
    if missing:
        raise ValueError(f"missing body footprints for tasks {sorted(missing)}")
    return [info[task] for task in tasks]


def _merged(spans: list):
    # Multiple bodies of one task may touch the same byte. Normalize reads
    # and writes separately, so each active bit has exactly one owner.
    spans.sort()
    start = end = 0
    for lo, hi in spans:
        if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi:
            raise ValueError(f"invalid byte range [{lo}, {hi})")
        if lo > end:
            if start < end:
                yield start, end
            start = lo
        end = max(end, hi)
    if start < end:
        yield start, end


def _intersections(entries: list[Access]) -> list[int]:
    """Return symmetric conflicts: overlapping accesses with at least one write."""
    events = []
    for index, entry in enumerate(entries):
        for write, spans in enumerate((entry.reads, entry.writes)):
            for lo, hi in _merged(spans):
                events.append((lo, True, write, index))
                events.append((hi, False, write, index))
    events.sort()  # Ends precede starts at the same address.
    active = [0, 0]
    hits = [0] * len(entries)
    for _, start, write, index in events:
        if start:
            hits[index] |= active[1] | (active[0] if write else 0)
        active[write] ^= 1 << index
    for index, row in enumerate(hits):
        for other in _bits(row):
            hits[other] |= 1 << index
        hits[index] &= ~(1 << index)
    return hits


def _credits(root: Candidate, need: int, hazards: int, banks: list[int]):
    # The lane's own tail is finished. A bank ticket also orders every tail
    # that precedes its update, including opaque tails (all banks).
    need |= root.states | (1 << root.lane)
    residual = defaultdict(int)
    pending = []
    for index in _bits(hazards):
        lane, bit = divmod(index, WINDOW)
        if lane == root.lane or banks[index] & need:
            continue
        if banks[index]:
            pending.append(banks[index])
        else:
            residual[lane] |= 1 << bit

    # Greedily cover the most outstanding hazards. Ties use first encounter
    # in lane/position order, then increasing bank number within a tail.
    while pending:
        frequency = Counter(bank for mask in pending for bank in _bits(mask))
        ticket = 1 << max(frequency, key=frequency.get)
        need |= ticket
        pending = [mask for mask in pending if not mask & ticket]
    return need & ~(1 << root.lane), residual


def emit(inputs: Path, target: Path) -> None:
    """Write cut.inc at target from the authenticated application inputs."""
    tail, roots = _boundary(inputs / "include" / "order.inc")
    tasks = _footprints(inputs, tail + [root.task for root in roots])
    updates = [Access(row["reads"], row["writes"])
               for row in json.loads((inputs / "updates.json").read_bytes())]
    ports = json.loads((inputs / "ports.json").read_bytes())
    events = set(json.loads((inputs / "events.json").read_bytes()))
    if len(updates) != WORKERS or not ports:
        raise ValueError("expected one update per bank and nonempty port ranges")

    # Bit layout: update banks, all tails, all candidate roots, port writer.
    hits = _intersections(updates + tasks + [Access(writes=ports)])
    if any(mask & ALL_BANKS for mask in hits[:WORKERS]):
        raise ValueError("state updates conflict with one another")
    banks = [ALL_BANKS if task.opaque else hits[WORKERS + i] & ALL_BANKS
             for i, task in enumerate(tasks)]
    conflict = [[0] * WORKERS for _ in range(WORKERS)]
    for i in range(len(tail)):
        lane, bit = divmod(i, WINDOW)
        for bank in _bits(banks[i]):
            conflict[bank][lane] |= 1 << bit
    if not all(any(row) for row in conflict):
        raise ValueError("missing tail dependencies for a state update")

    counts = [0] * WORKERS
    heads = []
    direct = []
    tail_mask = (1 << len(tail)) - 1
    for i, root in enumerate(roots, len(tail)):
        index = WORKERS + i
        if tasks[i].opaque or tasks[i].event or hits[-1] & (1 << index):
            continue
        if root.task in events:
            raise ValueError(f"event task {root.task} would cross the cycle boundary")
        hazards = (hits[index] >> WORKERS) & tail_mask
        need, residual = _credits(root, banks[i], hazards, banks)
        first = len(direct)
        direct.extend((lane, ALL_TAIL ^ bits) for lane, bits in sorted(residual.items()))
        heads.append((root.delta, root.task, first, len(direct), need))
        counts[root.lane] += 1
    if not heads or len(direct) >= 1 << 16 or any(task >= 1 << 16 for _, task, *_ in heads):
        raise ValueError("empty or unrepresentable adjacent-cycle cut")

    with target.open("w", encoding="ascii", newline="\n") as out:
        print("static constexpr unsigned short ignore[workers][workers]={", file=out)
        for row in conflict:
            print("  {" + ",".join(str(ALL_TAIL ^ bits) for bits in row) + "},", file=out)
        print("};\nstruct Root { unsigned short delta,task,first,end; Word banks; };", file=out)
        begin = accumulate(counts, initial=0)
        print("static constexpr unsigned rootBegin[]={" + ",".join(map(str, begin)) + "};", file=out)
        print("static constexpr Root rootOps[]={", file=out)
        for delta, task, first, end, need in heads:
            print(f"  {{{delta},{task},{first},{end},{need}ULL}},", file=out)
        print("};\nstruct TailCredit { unsigned short lane,skip; };", file=out)
        print(f"static constexpr std::array<TailCredit,{len(direct)}> tailCredits={{{{", file=out)
        for lane, skip in direct:
            print(f"  {{{lane},{skip}}},", file=out)
        print("}};", file=out)
