"""Independent sparse change detection for pure Flow8 compute tasks.

Inspired by original GSIM's value-change active flags (cppEmitter.cpp), but
implemented at task granularity on the ready/Flow model without touching task
bodies, tokens, or ABI layout.

`generate(src, g, info, header, work, owner, out)` writes `event.inc` and
`event.json`. The include defines `eventguard::skip(Model* d, unsigned t)`.

Caller contract (owned by PI):
- Call `skip(d, t)` with original task id `t` only at the exact point `t` is
  ready to execute (t's token/state dependencies satisfied) on t's fixed worker,
  never concurrently with t itself or another `skip` for the same t.
- Execute the original task `mtTask{t}` iff `skip` returns false. Tokens and
  publication remain owned by PI, so skipped tasks still publish normally.
- One initialized live model per process after fork; no model re-init while
  guards are active. Live async reset/replay disables generation up front.

Selection is purely structural (no task-id filters, no effect/fixed/opaque
tasks, no model/width/workload special cases). A selected task is straight-line,
pure, and unconditionally writes complete constant-indexed coverage of every
output base, with t as sole potential writer and no ancestor/self feedback.
Every model read is a validated constant-index internal wire or register-bank
field (covering non-register-source internal wire reads beyond carry.parse),
and every potential writer of a read wire is a strict `g.parents` ancestor of
t (or an already-covered state bank for `mtRegisterSrcW`). No new dependencies
are added, and no unordered wire is read.

Static per-task snapshot slots start zeroed (invalid). First call for t records
the inputs, marks valid, and returns false (zero skips on first pass). Later
calls update the previous-input snapshot and return true iff the previous
snapshot was valid and every input is unchanged. No timing or stats code lives
in `event.inc`; PI handles cost stats and detect-only/skip controls.
"""
from graphlib import CycleError, TopologicalSorter
import json
from pathlib import Path
import re

import carry
from resources import UINT, IDENT, CALL

SIDE_EFFECT = carry.SIDE_EFFECT
TYPES = carry.TYPES | {b'_BitInt'}
SAFE_PUNCT = frozenset(b' \t\r\n()+-*/%&|^~!<>=?:,')

BANK_TOKEN = rb'mtRegister(?:Src|Dst)W\d+\.' + IDENT + rb'(?:\[\d+\])*'
TOKEN = re.compile(rb'(?<![\w$])(?:' + BANK_TOKEN + rb'|' + IDENT + rb'(?:\[\d+\])*)')
BANK_FULL = re.compile(rb'mtRegister(Src|Dst)W(\d+)\.(' + IDENT + rb')((?:\[\d+\])*)')
ASSIGN_FULL = re.compile(rb'  (' + IDENT + rb')((?:\[\d+\])*) = ([^;]+);')
LOCAL_FULL = re.compile(rb'  (' + UINT + rb') (' + IDENT + rb')((?:\[\d+\])*)\{\};')
WIRE_FIELD = re.compile(rb'^(' + UINT + rb') (' + IDENT + rb')((?:\[\d+\])*)' + rb'; // width =', re.M)
NUM_LITERAL = re.compile(rb'(?:0[xX][0-9a-fA-F]+|0[bB][01]+|\d+)[uUlL]*')
INDEX = re.compile(rb'\d+')
BITINT = re.compile(rb'(?:unsigned )?_BitInt\((\d+)\)')
ASYNC_FALSE = re.compile(rb'^bool [\w$]+::mtAnyAsyncResetAsserted\(\) \{\s*return false;\s*\}', re.M)

MAX_INPUTS = 48
MAX_OUTPUT_ELEMS = 512
MAX_BASE_ELEMS = 256
MAX_DIM = 1 << 20
MAX_LINES = 1 << 17
MAX_LINE = 4 << 20


def _clean_gap(gap):
    if not gap:
        return True
    cleaned = NUM_LITERAL.sub(b'', gap)
    return all(ch in SAFE_PUNCT for ch in cleaned)


def _indices(sub):
    return tuple(int(x) for x in INDEX.findall(sub))


def _bounds_ok(indices, dims):
    return len(indices) == len(dims) and all(0 <= i < d for i, d in zip(indices, dims))


def _fits_u64(kind):
    if kind.endswith(b'_t'):
        return True
    m = BITINT.fullmatch(kind)
    return m is not None and 1 <= int(m[1]) <= 64


def _body_lines(fh, start, end):
    fh.seek(start)
    pos = start
    while pos < end:
        line = fh.readline()
        if not line:
            return
        pos += len(line)
        if len(line) > MAX_LINE:
            yield None
            return
        yield line.rstrip(b'\n')


def _parse_task(lines, t, ctx):
    """Return (inputs, n_written_elements) or None.

    inputs is a sorted list of (C++ expression on Model* d, base key).
    """
    locals_ = {}
    inputs = {}                # expr bytes -> base key
    read_bases = set()
    written_bases = set()
    written_elems = set()
    base_count = {}
    line_count = 0
    anc_bits = ctx['anc_bits']
    state_bits = ctx['state_bits']
    wire_types = ctx['wire_types']
    fields = ctx['fields']
    types = ctx['types']
    allowed_calls = ctx['allowed_calls']
    writer_mask = ctx['writer_mask']

    for line in lines:
        if line is None:
            return None
        line_count += 1
        if line_count > MAX_LINES:
            return None
        if not line.strip():
            continue
        if b'"' in line or b"'" in line or b'//' in line or b'/*' in line:
            return None

        lm = LOCAL_FULL.fullmatch(line)
        if lm:
            _, name, sub = lm.groups()
            if name in locals_ or name in wire_types or name in ctx['reserved_names']:
                return None
            dims = _indices(sub)
            if any(d <= 0 or d > MAX_DIM for d in dims):
                return None
            locals_[name] = dims
            continue

        am = ASSIGN_FULL.fullmatch(line)
        if not am:
            return None
        lhs, lsub, rhs = am.groups()
        if not rhs or SIDE_EFFECT.search(rhs) or b'::' in rhs:
            return None
        lidx = _indices(lsub)

        if lhs in locals_:
            if not _bounds_ok(lidx, locals_[lhs]):
                return None
        elif lhs in wire_types:
            if lhs in ctx['ports'] or lhs in ctx['states']:
                return None
            dims = wire_types[lhs][1]
            if not _bounds_ok(lidx, dims):
                return None
            if (lhs, lidx) in written_elems:
                return None
            written_elems.add((lhs, lidx))
            written_bases.add(lhs)
            base_count[lhs] = base_count.get(lhs, 0) + 1
            if len(written_elems) > MAX_OUTPUT_ELEMS:
                return None
        else:
            return None

        prev = 0
        for m in TOKEN.finditer(rhs):
            if not _clean_gap(rhs[prev:m.start()]):
                return None
            prev = m.end()
            if rhs[prev:prev + 1] == b'[':
                return None
            tok = m.group(0)
            base = tok.split(b'[', 1)[0]
            tidx = _indices(tok[len(base):])

            bm = BANK_FULL.fullmatch(tok)
            if bm:
                side, bank_b, field, _ = bm.groups()
                bank = int(bank_b)
                finfo = fields.get((bank_b, field))
                if finfo is None or bank >= 64 or not _bounds_ok(tidx, finfo[1]):
                    return None
                if not _fits_u64(finfo[0]):
                    return None
                iname = b'mtRegister' + side + b'W' + bank_b + b'.' + field
                # Never read a bank field whose writer may be unordered with t.
                if writer_mask(iname) & ~anc_bits:
                    return None
                # Packed source registers are committed at state update: the
                # state token for this bank must already be covered for t.
                if side == b'Src' and not ((state_bits >> bank) & 1):
                    return None
                inputs[b'd->' + tok] = iname
                read_bases.add(iname)
            elif base in locals_:
                if not _bounds_ok(tidx, locals_[base]):
                    return None
            elif base in wire_types:
                kind, dims = wire_types[base]
                if base in ctx['states'] or not _bounds_ok(tidx, dims) or not _fits_u64(kind):
                    return None
                if writer_mask(base) & ~anc_bits:
                    return None
                inputs[b'd->' + tok] = base
                read_bases.add(base)
            elif b'[' not in tok and (tok in types or (
                    tok in allowed_calls and rhs[prev:prev + 1] == b'(')):
                continue
            else:
                return None
            if len(inputs) > MAX_INPUTS:
                return None

        if not _clean_gap(rhs[prev:]):
            return None
        if set(CALL.findall(rhs)) - allowed_calls:
            return None

    if not written_bases or (read_bases & written_bases):
        return None

    # Complete, unconditional overwrite of every output base (no hold writes).
    out_elems = 0
    for b in written_bases:
        size = 1
        for d in wire_types[b][1]:
            size *= d
        if size > MAX_BASE_ELEMS or base_count.get(b, 0) != size:
            return None
        # Sole potential writer, and no ancestor even mentions the output
        # (excludes feedback loops back into t or any predecessor of t).
        if writer_mask(b) != (1 << t):
            return None
        if ctx['mention_mask'](b) & anc_bits:
            return None
        out_elems += size

    ordered = sorted(inputs.items())
    return [(expr, base) for expr, base in ordered], out_elems


def _case_code(t, off, in_list):
    lines = [f'  case {t}: {{', f'    U* const eg = egWords + {off};']
    for i, (expr, _) in enumerate(in_list):
        lines.append(f'    const U v{i} = static_cast<U>({expr.decode()});')
    cond = 'eg[0] != 0' + ''.join(f' && eg[{i + 1}] == v{i}' for i in range(len(in_list)))
    lines.append(f'    const bool same = {cond};')
    lines.append('    eg[0] = 1;')
    for i in range(0, len(in_list), 4):
        chunk = ' '.join(f'eg[{j + 1}] = v{j};' for j in range(i, min(i + 4, len(in_list))))
        lines.append('    ' + chunk)
    lines.append('    return same;')
    lines.append('  }')
    return '\n'.join(lines)


def _empty_result(out, reason, n, work):
    inc = b'namespace eventguard {\ninline bool skip(Model*, unsigned) { return false; }\n}\n'
    stats = dict(count=0, selected=[], costs=[], covered_work=0,
                 total_work=sum(int(x) for x in work[:n]) if work is not None else 0,
                 guard_words=0, max_inputs=MAX_INPUTS, disabled=reason, tasks=[])
    (out / 'event.inc').write_bytes(inc)
    (out / 'event.json').write_text(json.dumps(stats, indent=1) + '\n')
    return stats


def generate(src, g, info, header, work, owner, out):
    src = Path(src)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(g.sources)

    if work is None:
        work = list(g.cost)
    ctrl = (src / g.controller).read_bytes()
    if not ASYNC_FALSE.search(ctrl):
        return _empty_result(out, 'async or unknown replay', n, work)
    if (src / (g.model[1:] + '_sigs.txt')).exists():
        return _empty_result(out, 'internal signal tracing', n, work)

    marker_a = header.find(b'uint32_t _var_start;')
    marker_b = header.find(b'uint32_t _var_end;', marker_a + 1) if marker_a >= 0 else -1
    if marker_a < 0 or marker_b < 0:
        return _empty_result(out, 'missing variable sentinels', n, work)
    wire_types = {}
    for m in WIRE_FIELD.finditer(header, marker_a, marker_b):
        kind, name, sub = m.groups()
        wire_types[name] = (kind, _indices(sub))
    if not wire_types:
        return _empty_result(out, 'no internal wire fields', n, work)

    fields, _ = carry.storage(header)
    readers, writers, opaque, states, ports = info
    opaque_set = set(opaque)
    states = set(states)
    ports = set(ports)
    fixed = set(g.fixed) | set(g.effects)

    # Dependency closure over original task ids only (carry may have appended
    # synthetic tasks to g.parents if invoked earlier on the same graph object).
    parents = []
    for t in range(n):
        parents.append({u for u in g.parents[t] if 0 <= u < n and u != t})
    try:
        topo = list(TopologicalSorter(dict(enumerate(parents))).static_order())
    except CycleError:
        return _empty_result(out, 'task dependency cycle', n, work)

    anc = [0] * n
    state_cov = [0] * n
    for v in topo:
        a = 0
        s = int(g.state[v]) if v < len(g.state) else 0
        for u in parents[v]:
            a |= anc[u] | (1 << u)
            s |= state_cov[u]
        anc[v] = a
        state_cov[v] = s

    writer_masks = {}
    mention_masks = {}

    def writer_mask(name):
        m = writer_masks.get(name)
        if m is None:
            m = 0
            for u in writers.get(name, ()):
                if 0 <= u < n:
                    m |= 1 << u
            # Opaque tasks can store via calls/pointers or unmodeled syntax;
            # conservatively treat any mention by an opaque task as a write.
            for u in readers.get(name, ()):
                if u in opaque_set and 0 <= u < n:
                    m |= 1 << u
            writer_masks[name] = m
        return m

    def mention_mask(name):
        m = mention_masks.get(name)
        if m is None:
            m = 0
            for u in readers.get(name, ()):
                if 0 <= u < n:
                    m |= 1 << u
            mention_masks[name] = m
        return m

    allowed_calls = {b'_BitInt'}
    for name in (b'gdiv', b'likely', b'unlikely'):
        if b'#define ' + name in header:
            allowed_calls.add(name)
    allowed_calls.update(re.findall(rb'#define (UINT_CONCAT\d+)\(', header))
    reserved_names = {b'd', b'eg', b'same', b'egWords'}
    types = TYPES

    candidates = [t for t in range(n) if t not in fixed and t not in opaque_set]
    by_file = {}
    for t in candidates:
        name, start, end = g.sources[t]
        if name is None or start is None or end is None or not (0 <= start < end):
            continue
        by_file.setdefault(name, []).append(t)

    plans = []
    for name in sorted(by_file):
        tasks = sorted(by_file[name], key=lambda t: g.sources[t][1])
        with (src / name).open('rb') as fh:
            for t in tasks:
                _, start, end = g.sources[t]
                ctx = dict(anc_bits=anc[t], state_bits=state_cov[t],
                           wire_types=wire_types, fields=fields, ports=ports, states=states,
                           types=types, allowed_calls=allowed_calls,
                           writer_mask=writer_mask, mention_mask=mention_mask,
                           reserved_names=reserved_names)
                parsed = _parse_task(_body_lines(fh, start, end), t, ctx)
                if parsed is not None:
                    in_list, out_elems = parsed
                    plans.append((t, in_list, out_elems))

    plans.sort(key=lambda p: p[0])
    selected = [p[0] for p in plans]
    costs = [int(work[t]) for t in selected]
    code_parts = []
    tasks_json = []
    off = 0
    total_words = 0
    for t, in_list, out_elems in plans:
        k = len(in_list)
        stride = ((k + 8) // 8) * 8  # whole 64B cache lines, padded >= 1 word slot
        code_parts.append(_case_code(t, off, in_list))
        off += stride
        total_words += stride
        tasks_json.append(dict(id=t, work=int(work[t]), inputs=k, outputs=out_elems,
                              worker=int(owner[t]) if owner is not None and t < len(owner) else -1))

    if code_parts:
        body = ('namespace eventguard {\n'
                f'alignas(64) static U egWords[{total_words}];\n'
                'inline bool skip(Model* d, unsigned t) {\n'
                '  (void)d;\n'
                '  switch (t) {\n' +
                '\n'.join(code_parts) +
                '\n  default: return false;\n  }\n}\n}\n')
        inc = body.encode()
    else:
        inc = b'namespace eventguard {\ninline bool skip(Model*, unsigned) { return false; }\n}\n'

    stats = dict(count=len(selected), selected=selected, costs=costs,
                 covered_work=sum(costs),
                 total_work=sum(int(x) for x in work[:n]),
                 guard_words=total_words, max_inputs=MAX_INPUTS, disabled=None,
                 tasks=tasks_json)
    (out / 'event.inc').write_bytes(inc)
    (out / 'event.json').write_text(json.dumps(stats, indent=1) + '\n')
    return stats
