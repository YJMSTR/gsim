"""Read the generated ready ABI. No dependence on a design or port name."""
import csv
from dataclasses import dataclass
import re


@dataclass
class Graph:
    model: str
    controller: str
    width: int
    capacity: int
    home: list
    cost: list
    parents: list
    state: list
    fixed: set
    effects: set
    sources: list
    reset_inactive: bool


def entries(code, name):
    data = re.search(r'^const (?:int|uint32_t) [\w$]+::' + name + r'\[\d+\] = \{([\d, -]*)\};', code, re.M)
    return [int(x) for x in data[1].strip(', ').split(',') if x]


def body_end(data, start):
    """The generator may put a loop's closing brace in column zero."""
    cursor = start
    depth = 1
    while depth:
        end = data.index(b'\n}', cursor)
        chunk = data[cursor:end + 2]
        if b'"' in chunk or b'//' in chunk or b'/*' in chunk:
            chunk = re.sub(rb'"(?:[^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/', b'', chunk, flags=re.S)
        depth += chunk.count(b'{') - chunk.count(b'}')
        if depth < 0:
            raise ValueError('unbalanced generated function')
        cursor = end + 2
    return end


def extract(directory):
    with (directory / 'mt-task-phases.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['phase'] == 'compute']
    n = len(rows)
    if not n or [int(r['task']) for r in rows] != list(range(n)):
        raise ValueError('expected contiguous compute tasks from a ready model')
    src = [None] * n
    diagnostics = set()
    control = {}
    tables = []
    units = set()
    reset_definitions = []
    reset = re.compile(rb'^bool ([\w$]+)::mtAnyAsyncResetAsserted\(\) \{\n', re.M)
    marker = re.compile(rb'^void ([\w$]+)::mtTask(\d+)\(\) \{\n', re.M)
    runtime = re.compile(rb'^void [\w$]+::(mtRunLookaheadTail|mtReplayAfterAsyncReset|mtRunWorker)\([^\n]*\) \{\n', re.M)
    for file in sorted(directory.glob('*.cpp')):
        data = file.read_bytes()
        # Translation-unit splitting is independent of worker placement.
        # Accept only the sole model definition with exactly a constant return.
        if b'::mtAnyAsyncResetAsserted()' in data:
            for match in reset.finditer(data):
                body = data[match.end():body_end(data, match.end() - 1)]
                reset_definitions.append((match[1].decode(), body.strip()))
        if any(key in data for key in (b'::mtDispatchW', b'::mtWaitSlots[', b'::mtBubbleSlotTask[')):
            tables.append(data.decode())
        if b'::mtRun' in data or b'::mtReplay' in data:
            for m in runtime.finditer(data):
                if m[1] == b'mtRunWorker':
                    control['controller'] = file.name
                    continue
                body = data[m.end():body_end(data, m.end() - 1)]
                if m[1] == b'mtRunLookaheadTail':
                    bound = re.search(rb'^    uint32_t scanEnd = head \+ 1u \+ (\d+);', body, re.M)
                    if bound:
                        control['window'] = int(bound[1])
                else:
                    control['replay'] = body
        for m in marker.finditer(data):
            units.add(m[1].decode())
            t = int(m[2])
            if src[t] is not None:
                raise ValueError('duplicate task')
            end = body_end(data, m.end() - 1)
            src[t] = (file.name, m.end(), end)
            if any(data.find(key, m.end(), end) >= 0 for key in
                   (b'gAssert(', b'gprintf(', b'mtDefer', b'printf(', b'fprintf(')):
                diagnostics.add(t)
    if len(units) != 1 or None in src or len(control) != 3:
        raise ValueError('expected a complete generated ready model with masked lookahead')
    model, = units
    tables = '\n'.join(tables)
    lanes = re.findall(r'^const [\w$]+::MtDispatch [\w$]+::mtDispatchW(\d+)\[\d+\] = \{\n(.*?)\n\};', tables, re.S | re.M)
    width = len(lanes)
    window = control['window']
    slots = entries(tables, 'mtBubbleSlotTask')
    if not 1 < width <= 64 or not 0 < window <= 64 or slots[:width] != [-1] * width:
        raise ValueError('requires ready state credits and 2..64 workers')
    waits = entries(tables, 'mtWaitSlots')
    effects = set(range(n)) - set(map(int, re.findall(rb'^  mtTask(\d+)\(\);', control['replay'], re.M)))
    home = [-1] * n
    state = [0] * n
    parents = [set() for _ in rows]
    for worker, body in lanes:
        w = int(worker)
        row = []
        last = None
        for record in re.finditer(r'::mtTask(\d+),\d+,(\d+),(\d+),\d+,\d+,(\d+)ULL', body):
            v, start, stop, mask = map(int, record.groups())
            if home[v] != -1 or w != int(rows[v]['worker']):
                raise ValueError('invalid dispatch owner')
            home[v] = w
            # A native task also happens after its own worker's update.
            state[v] = 1 << w
            for slot in waits[start:stop]:
                if slot < width:
                    state[v] |= 1 << slot
                elif slots[slot] >= 0:
                    parents[v].add(slots[slot])
                else:
                    raise ValueError('ready token has no producer')
            # The native mask omits predecessors older than its scan bound.
            # They include local prerequisites of compressed publications.
            # Do not infer independence just because a bit is missing.
            parents[v].update(row[:-window])
            while mask:
                bit = mask & -mask
                parents[v].add(row[bit.bit_length() - 65])
                mask ^= bit
            if v in diagnostics:
                if last is not None:
                    parents[v].add(last)
                last = v
            row.append(v)
    if -1 in home:
        raise ValueError('missing dispatch entries')
    # Black boxes share host state. The published ready plan serializes
    # them, but preserve their original order explicitly across migrations.
    calls = sorted(effects)
    for a, b in zip(calls, calls[1:]):
        parents[b].add(a)
    return Graph(model, control['controller'], width, len(slots), home,
                 [int(r['cost']) for r in rows], parents, state, effects | diagnostics, effects, src,
                 reset_definitions == [(model, b'return false;')])


def durations(graph, profile, overhead):
    if profile is None:
        return [max(1, c // 8) + overhead for c in graph.cost]
    with profile.open() as f:
        rows = [tuple(map(int, row)) for row in csv.reader(f)]
    if [i for i, _, _ in rows] != list(range(len(graph.cost))) or any(
            count <= 0 or ticks < 0 for _, count, ticks in rows):
        raise ValueError('invalid or incomplete GSIM_MT_BUBBLE_TASKTIMES file')
    return [max(1, round(ticks / count)) + overhead for _, count, ticks in rows]
