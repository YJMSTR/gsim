"""Distribute independent shift-register columns, never RAM or device calls."""
from collections import defaultdict
import re


def extract(a, out, order, pred, owner, outputs, fields, moved, tile, reset, load, checked):
    # A long run of copies can otherwise hold up the first publication of
    # a root for thousands of unrelated loads. Only take guarded, single-
    # writer whole fields with a guard implied by deassertion of reset.
    candidates = {t for t in order if not pred[t] and outputs[t] >= 512}
    marker = re.compile(rb'void SSimTop::mtTask(\d+)\(\) \{')
    row = re.compile(rb'    mtRegisterDstW([\w$]+\.[\w$]+) = mtRegisterSrcW([\w$]+\.[\w$]+);')
    test = re.compile(rb'  ([\w$]+) = \(([\w$]+) == 0x0\);')
    chunk = re.compile(rb'  if \(([\w$]+)\) \{')
    rows = [[] for _ in range(max(owner)+1)]
    roots = {}
    extracted = {}
    targets = set()
    for item in load(a['rows'])['items'].values():
        if not candidates:
            break
        text = checked(item['source']).read_bytes()
        for m in marker.finditer(text):
            t = int(m[1])
            if t not in candidates:
                continue
            candidates.remove(t)
            stop = text.index(b'\n}',m.end())+2
            body = text[m.start():stop].splitlines()
            guards, selected, enabled = set(), {}, False
            for i,line in enumerate(body):
                if (cond := test.fullmatch(line)) and cond[2] in reset:
                    guards.add(cond[1])
                if (branch := chunk.fullmatch(line)):
                    enabled = branch[1] in guards
                elif line.startswith(b'  }'):
                    enabled = False
                if not enabled or not (copy := row.fullmatch(line)):
                    continue
                dst,src = copy.groups()
                b,start,end = fields[dst]
                if any((bank,idx) in moved for bank,x,z in (fields[dst],fields[src])
                       for idx in range(x//tile,(z-1)//tile+1)):
                    continue
                selected[i] = (b,start//64,dst)
            if len(selected)<512:
                continue
            # A target must not have a competing store in any other branch
            # or any read within the function (the model's global invariant
            # is also independently checked by plan.py).
            touched = defaultdict(int)
            for key in re.findall(rb'mtRegisterDstW([\w$]+\.[\w$]+)',text[m.start():stop]):
                touched[key] += 1
            before = len(targets)
            for i,(bank,line,dst) in selected.items():
                if touched[dst] != 1:
                    continue
                assert dst not in targets
                targets.add(dst)
                # Keep an entire destination line on one worker.
                rows[(line+bank)%len(rows)].append((bank,line,body[i].strip()))
                body[i] = b''
            roots[t] = b'\n'.join(body)
            extracted[t] = len(targets)-before
    assert roots and targets
    # These functions are a separate TU. Localize the abbreviated member
    # methods before linking so reset still resolves to the originals.
    source = out/'columns.cpp'
    with source.open('wb') as f:
        f.write(b'#include "SimTop.h"\n')
        for t,body in sorted(roots.items()):
            f.write(body+b'\n')
            f.write(f'extern "C" void shortRoot{t}(SSimTop *d){{d->mtTask{t}();}}\n'.encode())
        for i,copies in enumerate(rows):
            f.write(f'extern "C" void columns{i}(SSimTop *d){{\n'.encode())
            for b,line,stmt in sorted(copies):
                f.write(b'd->'+stmt.replace(b'= mtRegisterSrc',b'= d->mtRegisterSrc')+b'\n')
            f.write(b'}\n')
    with (out/'columns.inc').open('w') as f:
        for t in sorted(roots):
            print(f'extern "C" void shortRoot{t}(SSimTop *);',file=f)
        for i in range(len(rows)):
            print(f'extern "C" void columns{i}(SSimTop *);',file=f)
        print('static void (*const columns[])(SSimTop *)={'+','.join(f'columns{i}' for i in range(len(rows)))+'};',file=f)
        print('static void (*const shortRoot[])(SSimTop *)={'+','.join(f'shortRoot{t}' if t in roots else 'nullptr' for t in range(len(owner)))+'};',file=f)
    (out/'local-columns').write_text(''.join(f'_ZN7SSimTop{len(str(t))+6}mtTask{t}Ev\n' for t in sorted(roots)))
    return source, extracted, len(targets)
