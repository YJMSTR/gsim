"""Two-factor IND01 supplement. Only the strict 16-worker protocol is admissible."""
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

from network import hardware
sys.path.insert(0, str(Path(os.environ['P']) / 'trees/engine/experiments/ind'))
import bench as base
from bench import P, E, X, W, APPS, SPAN, LAST, START, spec, clock, sha, prior, load, save

# Parent setup is unchanged except for excluding all reduced-frequency policies.
spec['variants'] = {'strict':spec['variants']['strict']}
CELLS = ('00','10','11','01')
SINGLE = ('flow','dense','sparse','tail','slack')
BATCH = ('seq','separate','joint')
CONTROL = {'flow','seq','separate','serial'}


class Overlay(base.Trial):
    def __init__(self, build, gate, phase):
        assert phase in ('gate','main','confirm') and W==16
        assert load(E/'pre.json')['individual_pinning'] and spec['variants']['strict']=={'DIFFTEST_N':1}
        self.phase, self.audit, self.count = phase, phase=='gate', 0
        self.pools, self.share = {}, {}
        current = prior(build) / str(W)
        self.build = load(current/'built.json')
        overlay = load(current/'topo.json')
        self.meta = load(prior(overlay['plan']) / 'layout.json')
        assert self.meta['sha256'] == overlay['header']
        self.hw = hardware(os.sched_getaffinity(0))
        assert self.meta['hardware']==self.hw
        assert overlay['source']==sha(Path(__file__).with_name('engine.cpp'))
        self.cpus = [r['cpu'] for r in self.hw]
        self.exe = X / build / str(W) / ('checked' if self.audit else 'native')
        assert sha(self.exe) == self.build['models'][self.exe.name]
        frozen = load(prior('gate16b')/'passed.json')
        assert frozen['build']['events']==self.build['events'] and frozen['width']==W
        assert all(spec[k]==frozen['spec'][k] for k in ('warm','reset','span','drain','queue','apps'))
        self.refs = {'strict':frozen['references']['strict']}
        self.plan = load(prior('planW1')/str(W)/'plan.json')
        self.identity = dict(build=self.build,overlay=overlay,hw=self.hw,refs=self.refs,
                             protocol=spec,script=sha(Path(__file__)),driver=sha(Path(base.__file__)))
        if not self.audit:
            accepted = load(prior(gate)/'passed.json')
            assert accepted['identity']==self.identity and accepted['phase']=='gate'
        self.locality = {}

    def check_binding(self, row, arm, cell, slot):
        if arm in ('flow','seq','serial'):
            return
        dual = arm=='joint'
        order = self.meta['maps']['joint' if dual else 'normal']['alternative'] if cell[0]=='1' else list(range(W))
        cols = []
        for line in (P/row['folder']/'locality.tsv').read_text().splitlines():
            w,cpu,*values = map(int,line.split())
            assert len(values)==8
            j = w + (slot*W//2 if arm=='separate' else 0)
            assert cpu==self.cpus[order[j]] and w in row['worker_ids'], (arm,cell,w,cpu,j,order)
            cols.append((w,cpu,values))
        assert [v[0] for v in cols]==row['worker_ids']
        row['cpus'] = [v[1] for v in cols]
        row['locality'] = [sum(c) for c in zip(*(v[2] for v in cols), strict=True)]
        assert sum(row['locality'][::2])==row['counts']['blocked']
        assert sum(row['locality'][1::2])==row['counts']['spin']

    def sample(self, phase, block, case, arm, cell, apps, rep=0):
        self.count += 1
        parallel, probe = arm in ('joint','separate'), phase=='probe'
        team = [self.pools['strict'][app] for app in apps]
        command = {'seq':'flow','separate':'dense'}.get(arm,arm)
        n = W//2 if arm=='separate' else W
        key = f'{self.count:03d}-{phase}-{block}-{case}-{arm}-{cell}-{rep}'
        if arm=='joint':
            os.ftruncate(self.share['strict'],0)
        for slot,p in enumerate(team):
            p.prepare(key,command,n,slot if parallel else 0,probe)
            p.message = p.message.rstrip()+f' {cell[0]} {cell[1]}\n'.encode()
        rows=[]
        begin=clock()
        for p in team:
            p.send()
            if not parallel:
                rows.append(p.finish())
        if parallel:
            rows=[p.finish() for p in team]
        end=clock()
        for i,r in enumerate(rows):
            self.verify(r,arm,'strict')
            self.check_binding(r,arm,cell,i)
        if parallel:
            assert max(r['begin'] for r in rows)<min(r['end'] for r in rows)
            assert sorted(cpu for r in rows for cpu in r['cpus'])==self.cpus
            span = max(r['end'] for r in rows)-min(r['begin'] for r in rows)
        else:
            span = sum(r['end']-r['begin'] for r in rows)
        entry = dict(key=key,phase=phase,block=block,case=case,arm=arm,cell=cell,rep=rep,
                     wall_ns=end-begin,span_ns=span,items={r['app']:r['finished']-r['issued'] for r in rows},rows=rows)
        if probe:
            totals = Counter()
            for r in rows:
                totals.update(r['counts'])
            steps = LAST-START
            assert totals['ran']+totals['skipped']+totals['hits']==len(rows)*self.plan['batch']['tasks']*steps
            if arm=='sparse':
                assert totals['tested']==self.plan['selected']*steps
            if arm=='joint':
                assert totals['paired']==self.plan['batch']['coissued']*steps
            if arm in ('slack','tail'):
                assert totals['checks']==self.plan['targets']*steps
            entry['counts']=dict(totals)
            entry['bins']=[sum(c) for c in zip(*(r['locality'] for r in rows),strict=True)]
        name = {'gate':'gate','probe':'probes'}.get(phase,'runs')
        with (E/(name+'.jsonl')).open('a') as f:
            f.write(json.dumps(entry,separators=(',',':'))+'\n')

    def run(self):
        with ExitStack() as scope:
            self.setup(scope)
            phases = {'gate':['gate'], 'main':['probe','aa','main'], 'confirm':['confirm']}[self.phase]
            for phase in phases:
                for block in range(spec.get(phase,1)):
                    reverse = bool(block%2) ^ (phase=='confirm')
                    apps = APPS[::-1] if reverse else APPS
                    for case in [*apps,'batch']:
                        team = apps if case=='batch' else [case]
                        arms = BATCH if case=='batch' else SINGLE
                        if phase=='gate' and case!='batch':
                            self.sample(phase,block,case,'serial','00',team)
                        for arm in arms[::-1] if reverse else arms:
                            if phase=='probe' and arm in CONTROL:
                                continue
                            order = CELLS if arm not in CONTROL else ('00',)
                            k = (block//2 + (2 if phase=='confirm' else 0)) % len(order)
                            order = order[k:]+order[:k]
                            for cell in order[::-1] if reverse else order:
                                self.sample(phase,block,case,arm,cell,team)
                                if phase=='aa':
                                    self.sample(phase,block,case,arm,cell,team,1)
                                if phase=='gate' and case=='batch':
                                    self.sample(phase,block,case,arm,cell,team[::-1],1)
                    print(phase,block,'complete',self.count,flush=True)
        save(E/('passed.json' if self.audit else 'completed.json'),dict(identity=self.identity,phase=self.phase,jobs=self.count))


if __name__ == '__main__':
    Overlay(*sys.argv[1:]).run()
