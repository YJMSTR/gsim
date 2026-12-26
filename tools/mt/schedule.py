"""Convert the generator's full dependency graph to a bounded ready schedule."""
from collections import defaultdict
import csv
from graphlib import TopologicalSorter
from itertools import accumulate
import subprocess


def table(out, kind, name, items):
    data = ',\n'.join(map(str, items)) or '{}'
    print(f'static constexpr {kind} {name}[] = {{\n{data}\n}};', file=out)


def read_times(path, count):
    with path.open() as stream:
        rows = [tuple(map(int, row)) for row in csv.reader(stream)]
    if [t for t, _, _ in rows] != list(range(count)) or any(n <= 0 or v < 0 for _, n, v in rows):
        raise ValueError(f'incomplete task profile: {path}')
    return [max(1, round(value / calls)) for _, calls, value in rows]


class Schedule:
    def __init__(self, model, width):
        self.width = width
        path = model / 'mt-schedule.csv'
        with path.open() as stream:
            # A single task can list hundreds of KiB of scalar names.
            limit = csv.field_size_limit()
            try:
                csv.field_size_limit(max(limit, path.stat().st_size))
                rows = sorted(csv.DictReader(stream), key=lambda r: int(r['task']))
            finally:
                csv.field_size_limit(limit)
        n = len(rows)
        if not n or [int(r['task']) for r in rows] != list(range(n)):
            raise ValueError('expected consecutive task ids')
        self.home = [int(r['worker']) for r in rows]
        self.state = [int(r['state']) for r in rows]
        self.fixed = {i for i, row in enumerate(rows) if int(row['fixed'])}
        self.scalars = {}
        parents = []
        for t, row in enumerate(rows):
            if not 0 <= self.home[t] < width or not 0 <= self.state[t] < (1 << width):
                raise ValueError(f'invalid owner or state dependency for task {t}')
            for field in row['scalars'].split():
                self.scalars[field] = -1 if field in self.scalars else t
            edges = set(map(int, row['parents'].split()))
            if not all(0 <= p < n for p in edges):
                raise ValueError(f'invalid predecessor for task {t}')
            parents.append(edges)
        self.order = list(TopologicalSorter(dict(enumerate(parents))).static_order())
        rank = {t: i for i, t in enumerate(self.order)}
        self.edges = [[] for _ in rows]
        self.ancestors = [0] * n
        self.credits = self.state.copy()
        # Reduction is by true predecessor paths, never just queue order.
        for t in self.order:
            for p in sorted(parents[t], key=rank.get, reverse=True):
                if self.ancestors[t] & (1 << p):
                    continue
                self.edges[t].append(p)
                self.ancestors[t] |= self.ancestors[p] | (1 << p)
                self.credits[t] |= self.credits[p]

    def place(self, samples, domains):
        """Insert tasks in idle gaps in descending bottom-level order."""
        n = len(self.order)
        profiles = [read_times(root / 'native.csv', n) for root in samples]
        work = [max(costs) + 80 for costs in zip(*profiles)]
        priority = work.copy()
        for t in reversed(self.order):
            for p in self.edges[t]:
                priority[p] = max(priority[p], work[p] + 195 + priority[t])
        owner = self.home.copy()
        gaps = [[(0, float('inf'))] for _ in domains]
        lanes = [[] for _ in domains]
        start, end = [0] * n, [0] * n
        for t in sorted(self.order, key=lambda v: -priority[v]):
            old = self.home[t]
            arrivals = defaultdict(int)
            for p in self.edges[t]:
                arrivals[owner[p]] = max(arrivals[owner[p]], end[p])
            choices = [old] if t in self.fixed else range(self.width)
            best = None
            for w in choices:
                at = 0
                for source, finish in arrivals.items():
                    if source != w:
                        finish += 97 if domains[source] == domains[w] else 195
                    at = max(at, finish)
                move = 0 if old == w else 1600 if domains[old] == domains[w] else 3200
                if best and at + work[t] + move > best[0]:
                    continue
                for i, (low, high) in enumerate(gaps[w]):
                    begin = max(low, at)
                    finish = begin + work[t]
                    if finish <= high:
                        choice = (finish + move, finish, begin, w, i)
                        if best is None or choice < best:
                            best = choice
                        break
            _, finish, begin, w, i = best
            low, high = gaps[w][i]
            gaps[w][i:i + 1] = ([(low, begin)] if begin > low else []) + [(finish, high)]
            start[t], end[t], owner[t] = begin, finish, w
            lanes[w].append(t)
        for lane in lanes:
            lane.sort(key=start.__getitem__)
        return lanes

    def rebalance(self, tool, lanes, domains, profiles):
        """Preserve a common linear extension while relieving overloaded tails."""
        n = len(self.order)
        parents = [set(ps) for ps in self.edges]
        home = [-1] * n
        for w, lane in enumerate(lanes):
            for t in lane:
                home[t] = w
            for a, b in zip(lane, lane[1:]):
                parents[b].add(a)
        # The optimizer takes two workloads. With more samples, pair the first
        # one with the upper envelope of the rest. A single sample is valid.
        service = [read_times(root / 'tasks.csv', n) for root in profiles]
        banks = [read_times(root / 'banks.csv', self.width) for root in profiles]
        costs = [(a + 60, max(rest or [a]) + 60) for a, *rest in zip(*service)]
        finish = [0] * n
        for t in TopologicalSorter(dict(enumerate(parents))).static_order():
            finish[t] = max((finish[p] for p in parents[t]), default=0) + sum(costs[t])
        order = sorted(range(n), key=finish.__getitem__)
        data = [f'{n} {self.width}', ' '.join(map(str, domains))]
        data.extend(f'{a} {max(rest or [a])}' for a, *rest in zip(*banks))
        for t in order:
            row = [t, home[t], int(t in self.fixed), self.state[t], *costs[t],
                   len(self.edges[t]), *sorted(self.edges[t])]
            data.append(' '.join(map(str, row)))
        result = subprocess.run([tool], input='\n'.join(data) + '\n', stdout=subprocess.PIPE,
                                text=True, check=True).stdout.split()
        if len(result) != n + 1 or result[0] != 'owner':
            raise ValueError('invalid placement result')
        owner = list(map(int, result[1:]))
        placed = [[] for _ in domains]
        for t in order:
            w = owner[t]
            if (not 0 <= w < self.width or domains[w] != domains[home[t]] or
                    (t in self.fixed and w != home[t])):
                raise ValueError(f'illegal migration for task {t}')
            placed[w].append(t)
        return placed

    def emit(self, path, lanes, window):
        n = len(self.order)
        positions = {t: (w, i) for w, lane in enumerate(lanes) for i, t in enumerate(lane)}
        if set(positions) != set(self.order) or sum(map(len, lanes)) != n:
            raise ValueError('placement must be a permutation of the tasks')
        covered = [0] * n
        state = self.state.copy()
        local = [0] * n
        slots = {}
        for t in self.order:
            w, i = positions[t]
            inherited = 1 << w
            for p in self.edges[t]:
                inherited |= covered[p]
                pw, pi = positions[p]
                if pw != w:
                    slots.setdefault(p, self.width + len(slots))
                elif pi >= i:
                    raise ValueError('local predecessor must be earlier in the queue')
                elif i - pi <= window:
                    local[t] |= 1 << (64 - (i - pi))
            covered[t] = inherited | state[t]
            state[t] &= ~inherited
        joins, entries = [], []
        for w, lane in enumerate(lanes):
            for t in lane:
                first = len(joins)
                joins.extend(slots[p] for p in self.edges[t] if positions[p][0] != w)
                entries.append(f'{{{local[t]}ULL,{state[t]}ULL,{first},{len(joins)},'
                               f'{t},{slots.get(t, 0)}}}')
        with path.open('w') as out:
            print(f'static constexpr unsigned slotCount = {self.width + len(slots)};', file=out)
            print(f'static constexpr Word window = {(1 << window) - 1}ULL;', file=out)
            table(out, 'unsigned', 'lane', accumulate(map(len, lanes), initial=0))
            table(out, 'unsigned', 'joins', joins)
            table(out, 'Operation', 'queue', entries)
