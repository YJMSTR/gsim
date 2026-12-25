"""Astra: read the *lowered* plans, not the generator's placement estimate."""
from collections import Counter
from graphlib import TopologicalSorter
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import statistics
import sys

P, X, E, OUT = (Path(os.environ[k]) for k in ('P', 'X', 'EVID', 'OUT'))
W = int(os.environ['WIDTH'])
DATA = P / 'evidence'
PLAN = DATA / 'planW1' / str(W)
sys.path.insert(0, str(P / 'trees/engine/scripts/flow'))


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=1)
        f.write('\n')


def load_graph():
    key = Path('wideSource') / str(W)
    data = (X / key / 'graph.pkl').read_bytes()
    assert hashlib.sha256(data).hexdigest() == read(DATA / key / 'extraction.json')['inputs']
    g, info, work = pickle.loads(data)
    assert g.width == W and 1 < W <= 64 and W % 2 == 0
    return g, info, work


def hardware(cpus):
    cpus = sorted(cpus)
    rows = []
    for cpu in cpus:
        base = Path(f'/sys/devices/system/cpu/cpu{cpu}')
        node, = base.glob('node[0-9]*')
        caches = [d for d in (base / 'cache').glob('index*') if (d / 'level').read_text().strip() == '3']
        llc, = caches
        rows.append(dict(cpu=cpu, node=int(node.name[4:]), llc=(llc / 'shared_cpu_list').read_text().strip(),
                         smt=(base / 'topology/thread_siblings_list').read_text().strip()))
    assert len({r['smt'] for r in rows}) == len(cpus)
    return rows


def bits(m):
    while m:
        yield (m & -m).bit_length() - 1
        m &= m - 1


def state_access(info, n):
    # `readers` indexes mentions, including lvalues. This is not a count of loads or bytes.
    out = [Counter() for _ in range(n)]
    for field, tasks in info[0].items():
        m = re.match(rb'mtRegister(Src|Dst)W(\d+)\.', field)
        if m:
            key = ('Q' if m[1] == b'Src' else 'D', int(m[2]))
            for t in tasks:
                out[t][key] += 1
    return out


class Network:
    def __init__(self, raw, work, accesses, guards, window=16):
        lanes, ops, waits = raw['lanes'], raw['ops'], raw['waits']
        self.raw = raw
        self.width = len(lanes)
        self.owner = [w for w, lane in enumerate(lanes) for _ in lane]
        tags = [tuple(x) for lane in lanes for x in lane]
        self.tags = tags
        self.pubs = {op[3]: i for i, op in enumerate(ops) if op[3]}
        assert len(self.pubs) == sum(bool(op[3]) for op in ops) and len(tags) == len(ops)
        self.local, self.remote, self.preds = [], [], []
        i = 0
        for lane in lanes:
            for pos, _ in enumerate(lane):
                idx, first, stop, slot, mask, credit = ops[i]
                assert idx == i and credit < 1 << self.width
                # With W lookahead positions, j can issue while j-W still waits.
                # Distances W+1..2W+1 generate the complete older prefix by transitivity.
                local = set(range(i - min(pos, 2*window+1), i - window))
                for b in bits(mask):
                    d = 64-b
                    assert d <= min(pos, window)
                    local.add(i-d)
                remote = [self.pubs[s] for s in waits[first:stop]]
                assert all(self.owner[u] != self.owner[i] for u in remote)
                self.local.append(local)
                self.remote.append(remote)
                self.preds.append(local.union(remote))
                i += 1
        self.order = list(TopologicalSorter(dict(enumerate(self.preds))).static_order())
        cost = [work[t]*max(1, k.bit_count()) for t, k in tags]
        self.finish = [0]*len(tags)
        tail = cost.copy()
        for i in self.order:
            self.finish[i] = cost[i] + max((self.finish[u] for u in self.preds[i]), default=0)
        for i in reversed(self.order):
            for u in self.preds[i]:
                tail[u] = max(tail[u], cost[u] + tail[i])
        self.span = max(self.finish)
        self.near = self.span - statistics.median(work)
        self.edges = {k:Counter() for k in ('wait', 'unique', 'critical', 'credit', 'Q', 'D', 'guard', 'forecast')}
        seen = set()
        dual = any(mask & 2 for t, mask in tags)
        for i, (t, mask) in enumerate(tags):
            w = self.owner[i]
            for u in self.remote[i]:
                pair = (self.owner[u], w)
                self.edges['wait'][pair] += 1
                if (u, w) not in seen:
                    self.edges['unique'][pair] += 1
                    seen.add((u, w))
                if self.finish[u]+tail[i] >= self.near:
                    self.edges['critical'][pair] += 1
                if not mask:
                    self.edges['forecast'][pair] += 1
                if t in guards or tags[u][0] in guards:
                    self.edges['guard'][pair] += 1
            for bank in bits(ops[i][5]):
                self.edges['credit'][bank, w] += 1
            if not mask:
                continue
            for (side, bank), count in accesses[t].items():
                for inst in bits(mask):
                    width = self.width // (2 if dual else 1)
                    self.edges[side][bank % width + inst*width, w] += count
        self.critical_work = sum(cost[i] for i,(t,m) in enumerate(tags)
                                 if m and t in guards and self.finish[i]+tail[i]-cost[i] >= self.near)

    def measure(self, rows):
        counts = {}
        assert len(rows) == self.width
        for label, pairs in self.edges.items():
            counts[label] = dict(total=sum(pairs.values()),
                                 different_worker=sum(c for (a,b),c in pairs.items() if a != b),
                                 cross_llc=sum(c for (a,b),c in pairs.items() if rows[a]['llc'] != rows[b]['llc']),
                                 cross_node=sum(c for (a,b),c in pairs.items() if rows[a]['node'] != rows[b]['node']))
        return dict(required_span=self.span, near_gate=self.near, guard_near_work=self.critical_work, edges=counts)


if __name__ == '__main__':
    rows = hardware(os.sched_getaffinity(0))
    g, info, work = load_graph()
    accesses = state_access(info, len(work))
    guards = set(read(PLAN/'event.json')['selected'])
    save(E/'topology.json', rows)
    raw = read(PLAN/'plans.json')
    result = {}
    for label, plan in raw.items():
        net = Network(plan, work, accesses, guards)
        result[label] = net.measure(rows[:net.width])
        save(E/(label+'-pairs.json'), {k:[[a,b,c] for (a,b),c in sorted(pairs.items())] for k,pairs in net.edges.items()})
    save(E/'graph.json', result)
    print('Required DAG cost, near-critical guard cost, (cross LLC / total)')
    for k,v in result.items():
        print(k,v['required_span'],v['guard_near_work'], {key:(x['cross_llc'],x['total']) for key,x in v['edges'].items()})
