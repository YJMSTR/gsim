"""Retiming by register value, not by the last user of a storage tile."""
from collections import defaultdict
import re


def cut(order, blocked, pred, anti, reads, writers, outputs, duration, finish, horizon):
    # Consumers use Dst(T) directly in place of Src(T+1); WAR edges on
    # ordinary single-image combinational wires remain mandatory.
    feeds = [{writers[k] for k in keys if k in writers} for keys in reads]
    early = set()
    for t in order:
        if t not in blocked and outputs[t] <= 8 and pred[t] <= early:
            early.add(t)
    limit = max(finish)*horizon
    while True:
        ready = {}
        for t in order:
            if t not in early or not pred[t] <= ready.keys():
                continue
            sources = (feeds[t] | anti[t]) - early
            start = max(max((finish[u] for u in sources),default=0),
                        max((ready[u] for u in pred[t]),default=0))
            end = start+duration[t]+160
            if end <= limit:
                ready[t] = end
        if len(ready) == len(early):
            break
        early = set(ready)
    late = set(order)-early
    assert early and all(pred[t]<=early for t in early)
    deps = [pred[t] & late if t in late else pred[t] | ((feeds[t] | anti[t]) & late)
            for t in range(len(order))]
    return early, deps, feeds


def contract(order, blocked, early, deps, feeds, pred, outputs, prices):
    # Keep every host-side operation in its optimized lane and order.
    # A direct producer/consumer pair contracts only the last input edge.
    current = [t for t in order if t not in early]
    pos = {t:i for i,t in enumerate(current)}
    merged = {}
    for t in order:
        if t not in early or pred[t] or not deps[t]:
            continue
        u = max(deps[t],key=pos.get)
        if (u in feeds[t] and u not in merged and u not in blocked and
                prices[str(t)]['bytes'] + prices[str(u)]['bytes'] <= 24576):
            merged[u] = t
    assert merged
    future = early-set(merged.values())
    groups = [[u,merged[u]] if u in merged else [u] for u in current]
    groups += [[t] for t in order if t in future]
    # Only sinks with no next-state stores or reads of an early-produced
    # register may outlive this join. They cannot race next-bank writeback.
    leaves = {t for t in future-set().union(*deps) if not outputs[t] and not feeds[t]&early}
    return groups, leaves


def codelets(a, out, groups, early, writers, width, load, checked):
    pairs = {g[0]:g[1] for g in groups if len(g)==2}
    wanted = early | pairs.keys()
    fields = sorted(k for k,t in writers.items() if t in early)
    slots = {k:b'carry'+str(i).encode() for i,k in enumerate(fields)}
    pattern = re.compile(rb'void SSimTop::mtTask(\d+)\(\) \{')
    store = re.compile(rb'\bmtRegisterDstW([\w$]+\.[\w$]+)')
    found = {}
    for entry in load(a['rows'])['items'].values():
        data = checked(entry['source']).read_bytes()
        for m in pattern.finditer(data):
            t = int(m[1])
            if t not in wanted:
                continue
            body = data[m.start():data.index(b'\n}',m.end())+2]
            if t in early:
                # Rewrite only complete field references in generated tasks.
                # Dst fields are single-writer and never read as operands.
                body = store.sub(lambda m: slots[m[1]],body)
                assert b'mtRegisterDstW' not in body
                body = body.replace(b'mtRegisterSrcW',b'mtRegisterDstW')
            found[t] = body
        if len(found)==len(wanted):
            break
    assert found.keys()==wanted
    by_bank = defaultdict(list)
    with (out/'pairs.cpp').open('w') as f:
        def emit(line):
            print(line,file=f)
        emit('#include "SimTop.h"')
        for key,name in slots.items():
            b,field = key.decode().split('.')
            emit(f'static decltype(SSimTop::MtRegisterBlockW{b}::{field}) {name.decode()};')
            by_bank[int(b)].append((name.decode(),'d->mtRegisterDstW'+key.decode()))
        emit('extern "C" void seedCarry(SSimTop *d){')
        for values in by_bank.values():
            for name,field in values:
                emit(f'__builtin_memcpy(&{name}, &{field}, sizeof({name}));')
        emit('}')
        for b,values in by_bank.items():
            emit(f'extern "C" void apply{b}(SSimTop *d){{')
            for name,field in values:
                emit(f'__builtin_memcpy(&{field}, &{name}, sizeof({name}));')
            emit('}')
        for t in sorted(wanted):
            emit(found[t].decode())
        for x,y in pairs.items():
            emit(f'extern "C" void pair{x}(SSimTop *d){{')
            emit(f'[[clang::always_inline]] d->mtTask{x}();')
            emit(f'[[clang::always_inline]] d->mtTask{y}();}}')
        for t in sorted(early-set(pairs.values())):
            emit(f'extern "C" void ahead{t}(SSimTop *d){{d->mtTask{t}();}}')
    with (out/'forward.inc').open('w') as f:
        print('extern "C" void seedCarry(SSimTop *);',file=f)
        for b in by_bank:
            print(f'extern "C" void apply{b}(SSimTop *);',file=f)
        print('static void (*const apply[])(SSimTop *)={'+','.join(f'apply{b}' if b in by_bank else 'nullptr' for b in range(width))+'};',file=f)
        for t in sorted(early-set(pairs.values())):
            print(f'extern "C" void ahead{t}(SSimTop *);',file=f)
    (out/'localize').write_text(''.join(f'_ZN7SSimTop{len(str(t))+6}mtTask{t}Ev\n' for t in sorted(wanted)))
    return len(fields)
