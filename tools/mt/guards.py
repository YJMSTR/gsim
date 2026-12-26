"""Compile scalar assumptions into publisher checks and exact reader guards."""
from array import array
from collections import Counter, defaultdict
from itertools import accumulate
import re
import struct

from schedule import table


def activity(path):
    changes = defaultdict(int)
    count = 0
    with path.open('rb') as stream:
        while raw := stream.read(4):
            size, = struct.unpack('<I', raw)
            offsets = array('I')
            offsets.fromfile(stream, size)
            bit = 1 << count
            for offset in offsets:
                changes[offset] |= bit
            count += 1
    if not count:
        raise ValueError('at least two calibration samples are required')
    return dict(changes), count


def read_access(path):
    def fields(items):
        return [tuple(map(int, pair.split(':'))) for pair in items]
    with path.open() as stream:
        for line in stream:
            left, right = line.split('|')
            task, work, indirect, effect, unsafe, deferred, *reads = left.split()
            if any(map(int, (indirect, effect, unsafe))):
                continue
            yield int(task), int(work), fields(reads), fields(right.split()), bool(int(deferred))


def cache_lines(work, reads, writes, samples):
    # A conditional store can leave an old value in place. Include *every*
    # persistent destination, not just values read by downstream tasks.
    read = {j for a, n in reads for j in range(a, a + n)}
    written = {j for a, n in writes for j in range(a, a + n)}
    def lines(offsets):
        masks = defaultdict(int)
        for j in offsets:
            masks[j & ~63] |= 1 << (j & 63)
        return masks

    def price(masks):
        return sum(3 if m.bit_count() == 64 else 5 if m.bit_count() > 8 else 4
                   for m in masks.values())

    mask = lines(read | written)
    feedback = lines(read & written)
    heat = Counter()
    expense = price(mask)
    if work < 3 * (16 + expense):
        return []
    rates = []
    for changes, count in samples:
        changed = 0
        for base, m in mask.items():
            toggles = 0
            while m:
                toggles |= changes.get(base + (m & -m).bit_length() - 1, 0)
                m &= m - 1
            heat[base] += toggles.bit_count()
            changed |= toggles
        rates.append(changed.bit_count() / count)
    rate = sum(rates) / len(rates)
    if work * (1 - rate) < 3 * (16 + expense * (1 + rate) + 2 * price(feedback) * rate):
        return []
    return [(base, mask[base], feedback.get(base, 0))
            for base in sorted(mask, key=lambda base: (-heat[base], base))]


def group_spills(outgoing):
    # Small fanouts cost less as scalar checks. For larger fanouts compare
    # each byte once and retain a separate interest mask for each reader.
    grouped = {}
    for t, edges in enumerate(outgoing):
        if len(edges) < 16:
            continue
        tiles = defaultdict(Counter)
        for offset, reader, _ in edges:
            tiles[offset & ~63][reader] |= 1 << (offset & 63)
        if len(edges) >= 4 * len(tiles):
            grouped[t] = tiles
            edges.clear()
    return grouped


def scalar_layout(path, model, owners):
    # Match only top-level integers in the compiler's actual record layout.
    # Nested fields, arrays, ports and ambiguous owners get reader-side tests.
    pattern = re.compile(r'^ *(\d+) \|   (?:u?int(8|16|32|64)_t|(?:unsigned )?_BitInt\((\d+)\)) ([\w$]+)$')
    active = False
    result = {}
    with path.open() as stream:
        for line in stream:
            if not active:
                active = line.strip() == '0 | class ' + model
                continue
            if '[sizeof=' in line:
                break
            if match := pattern.match(line):
                owner = owners.get(match[4], -1)
                bits = int(match[2] or match[3])
                if owner >= 0 and not bits % 8:
                    a = int(match[1])
                    result[a, a + bits // 8] = owner
    return result


def emit_guard(out, task, offsets, values):
    # An exact-length comparison is essential here: an adjacent byte may
    # belong to a different task that is still running on another worker.
    name = f'phase_check_{task}'
    print(f'.section .text.{name},"ax",@progbits\n.p2align 4\n.globl {name}\n.hidden {name}\n{name}:', file=out)
    positions = sorted(offsets)
    i = 0
    while i < len(positions):
        start = positions[i]
        for n, suffix in ((8, 'q'), (4, 'l'), (2, 'w'), (1, 'b')):
            if i + n <= len(positions) and positions[i + n - 1] == start + n - 1:
                break
        value = int.from_bytes(values[start:start + n], 'little', signed=True)
        if n == 8 and not -(1 << 31) <= value < 1 << 31:
            print(f'movabsq ${value}, %rax\ncmpq %rax, {start}(%rdi)', file=out)
        else:
            print(f'cmp{suffix} ${value}, {start}(%rdi)', file=out)
        print(f'jne .Lmiss{task}', file=out)
        i += n
    print(f'movl $1,%eax\nret\n.Lmiss{task}:\nxorl %eax,%eax\nret', file=out)


class Guards:
    def __init__(self, graph, model, root, samples):
        self.graph = graph
        self.root = root
        self.count = len(graph.order)
        layout = (root / 'layout.txt').read_text().splitlines()
        self.begin, self.end = map(int, layout[0].split()[1:])
        if self.end >= 1 << 31:
            raise ValueError('model exceeds signed x86 displacement range')
        self.banks = [tuple(map(int, row.split()[1:])) for row in layout[1:]]
        self.scalars = scalar_layout(root / 'records.txt', model, graph.scalars)
        self.samples = [activity(path / 'activity.bin') for path in samples]
        self.fast, self.needs, self.const = set(), defaultdict(list), {}
        self.writes = bytearray(self.end)
        self.saved = Counter()
        self.cache, self.wide = {}, {}
        self.deferred = set()

    def collect(self, stem, raw):
        for line in stem.with_suffix('.map').read_text().splitlines():
            kind, task, *fields = line.split()
            t = int(task)
            if kind == 'A' and t not in self.graph.fixed:
                self.fast.add(t)
            if kind not in ('W', 'K', 'R'):
                continue
            a, b = map(int, fields)
            if not 0 <= a < b <= self.end:
                raise ValueError('invalid model access')
            if kind == 'W':
                for j in range(a, b):
                    if self.writes[j] < 2:
                        self.writes[j] += 1
            elif kind == 'K' and self.scalars.get((a, b)) == t:
                self.const[a, b] = t
            elif kind == 'R':
                self.needs[t].append((a, b))
        if not stem.with_suffix('.bc').exists():
            return
        for row in stem.with_suffix('.cuts').read_text().splitlines():
            name, work, *_ = row.split()
            self.saved[int(name.split('_')[2])] += int(work)
        for t, size, reads, writes, deferred in read_access(stem.with_suffix('.access')):
            if not deferred and (t not in self.fast or not writes):
                continue
            if any(a < self.begin or a + n > self.end for a, n in reads + writes):
                continue
            if not deferred and len(writes) == 1 and size >= 1024:
                a, n = writes[0]
                if 512 <= n <= 4096 and n % 8 == 0:
                    self.wide[t] = (raw, a, n)
            if lines := cache_lines(size - self.saved[t], reads, writes, self.samples):
                self.cache[t] = lines
                if deferred:
                    # Placement and all ordering edges stay fixed. A callback
                    # invalidates the fill, including when a previous hit exists.
                    self.fast.add(t)
                    self.deferred.add(t)

    def emit(self, sliced):
        root = self.root
        prediction = (root / 'prediction').read_bytes()
        values, stable = memoryview(prediction)[:self.end], memoryview(prediction)[self.end:]
        bank = {j: w for w, (q, _, n) in enumerate(self.banks)
                for j in range((q + 63) & ~63, (q + n) & ~63, 64)}
        tiles = defaultdict(Counter)
        outgoing = [[] for _ in range(self.count)]
        direct = set()
        with (root / 'guards.S').open('w') as asm, (root / 'needs.bin').open('wb') as audit:
            for t in range(self.count):
                if t not in self.fast:
                    continue
                local = set()
                for a, b in self.needs[t]:
                    if not all(x == 255 for x in stable[a:b]):
                        raise ValueError('load substitution lacks a stable input')
                    audit.write(struct.pack('<III', t, a, b))
                    base = a & ~63
                    w = bank.get(base)
                    producer = self.const.get((a, b))
                    if w is not None and b <= base + 64 and self.graph.credits[t] & (1 << w):
                        tiles[base][t] |= ((1 << (b - a)) - 1) << (a - base)
                    elif (producer in self.fast and producer not in sliced and
                          self.graph.ancestors[t] & (1 << producer) and
                          all(self.writes[j] == 1 for j in range(a, b))):
                        # Only a unique, dominating, exact-width store on a
                        # dependency path can certify another task's input.
                        outgoing[producer].extend((j, t, values[j]) for j in range(a, b))
                    else:
                        local.update(range(a, b))
                if local:
                    direct.add(t)
                    emit_guard(asm, t, local, values)
            print('.section .note.GNU-stack,"",@progbits', file=asm)
        self.trials = direct.difference(sliced).difference(i for i, row in enumerate(outgoing) if row)
        grouped = group_spills(outgoing)
        starts, splits, rows, targets = [0], [], [], 0
        with (root / 'expected.bin').open('wb') as data, (root / 'targets.bin').open('wb') as edges:
            def emit_row(base, subscribers):
                nonlocal targets
                line = values[base:base + 64]
                data.write(line)
                if len(line) < 64:
                    data.write(bytes(64 - len(line)))
                start, mask = targets, 0
                for t, bits in sorted(subscribers.items()):
                    edges.write(struct.pack('<QII', bits, t, 0))
                    mask |= bits
                    targets += 1
                rows.append(f'{{{mask}ULL,{base},{start},{targets}}}')

            state = [[] for _ in self.banks]
            for base in sorted(tiles):
                state[bank[base]].append(base)
            for bases in state:
                general = []
                for base in bases:
                    nonzero = sum(1 << j for j, v in enumerate(values[base:base + 64]) if v)
                    if any(bits & nonzero for bits in tiles[base].values()):
                        general.append(base)
                    else:
                        emit_row(base, tiles[base])
                splits.append(len(rows))
                for base in general:
                    emit_row(base, tiles[base])
                starts.append(len(rows))

            spill_rows = [len(rows)]
            for t in range(self.count):
                if t in grouped:
                    for base, subscribers in sorted(grouped[t].items()):
                        emit_row(base, subscribers)
                spill_rows.append(len(rows))
        with (root / 'spill.bin').open('wb') as data:
            for group in outgoing:
                for record in group:
                    data.write(struct.pack('<IIB3x', *record))
        needs = [len(self.needs[t]) if t in self.fast else 0 for t in range(self.count)]
        groups = [self.cache.get(t, []) if t not in sliced else [] for t in range(self.count)]
        feedback, feedback_begin = [], [0]
        index = 0
        for group in groups:
            for _, _, overlap in group:
                if overlap:
                    feedback.append(f'{{{overlap}ULL,{index}}}')
                index += 1
            feedback_begin.append(len(feedback))
        with (root / 'guards.inc').open('w') as out:
            for t in sorted(self.fast):
                print(f'extern "C" void phase_body_{t}(Model*);', file=out)
            for t in sorted(direct):
                print(f'extern "C" int phase_check_{t}(Model*);', file=out)
            table(out, 'Guard', 'guards', (f'phase_check_{t}' if t in direct else 'nullptr'
                                           for t in range(self.count)))
            print('#ifdef GSIM_MT_CHECK', file=out)
            table(out, 'unsigned', 'needBegin', accumulate(needs, initial=0))
            print('#endif', file=out)
            table(out, 'unsigned', 'qBegin', starts)
            table(out, 'unsigned', 'qSplit', splits)
            table(out, 'Row', 'rows', rows)
            table(out, 'unsigned', 'spill', accumulate(map(len, outgoing), initial=0))
            table(out, 'unsigned', 'spillRows', spill_rows)
            table(out, 'unsigned', 'cacheBegin', accumulate(map(len, groups), initial=0))
            table(out, 'Key', 'keys', (f'{{{mask}ULL,{base}}}' for g in groups for base, mask, _ in g))
            table(out, 'unsigned', 'feedbackBegin', feedback_begin)
            table(out, 'Feedback', 'feedback', feedback)
            table(out, 'bool', 'deferred', (int(t in self.deferred) for t in range(self.count)))
            table(out, 'bool', 'eligible', (int(t in self.trials) for t in range(self.count)))
        with (root / 'tables.S').open('w') as out:
            print('.section .rodata', file=out)
            print('#ifdef GSIM_MT_CHECK', file=out)
            print('.p2align 2\n.globl mt_needs\nmt_needs:\n.incbin "needs.bin"', file=out)
            print(f'.globl mt_values\nmt_values:\n.incbin "prediction",0,{self.end}', file=out)
            print('#endif', file=out)
            for symbol in ('expected', 'targets', 'spill'):
                print(f'.p2align 6\n.globl mt_{symbol}\n.hidden mt_{symbol}\nmt_{symbol}:\n'
                      f'.incbin "{symbol}.bin"', file=out)
            print('.section .note.GNU-stack,"",@progbits', file=out)
        print(f'{len(self.fast)} specialized tasks, {starts[-1]} state lines, {targets} subscriptions, '
              f'{sum(map(len, outgoing))} scalar checks, {len(rows) - starts[-1]} grouped lines, '
              f'{sum(map(bool, groups))} reusable tasks, {len(feedback)} feedback lines, '
              f'{len(self.deferred)} guarded diagnostics')

    def policy(self, dense):
        if not dense <= self.trials:
            raise ValueError('cannot remove a producer certificate')
        active = self.fast - dense
        with (self.root / 'policy.inc').open('w') as out:
            table(out, 'Body', 'bodies', (f'phase_body_{t}' if t in active else 'nullptr'
                                        for t in range(self.count)))
