"""Execute pure T+1 roots after their last T readers, before the T join.

Only the generated assignment grammar below is eligible. A tail reads final
D into an instance-local snapshot, and recycles internal single-writer wires
whose old values have no more readers. No architectural state is advanced.
T+1 still acquires its normal predecessors and compares every Q to the snapshot
before using those wires. Unknown syntax or a live asynchronous replay path
precludes forwarding, not the normal ready schedule.
"""
from collections import defaultdict
from graphlib import TopologicalSorter
import re

from resources import UINT, IDENT, LOCAL, CALL

SRC = rb'mtRegisterSrcW\d+\.' + IDENT + rb'(?:\[\d+\])*'
TOKEN = re.compile(rb'(?<![\w$])(?:' + SRC + rb'|' + IDENT + rb'(?:\.' + IDENT + rb')?(?:\[\d+\])*)')
ASSIGN = re.compile(rb'  (' + IDENT + rb')((?:\[\d+\])*) = ([^;]+);')
INPUT = re.compile(rb'mtRegisterSrcW(\d+)\.(' + IDENT + rb')((?:\[\d+\])*)')
SIDE_EFFECT = re.compile(rb'(?<![=!<>])=(?!=)|\+\+|--|->|["\'{};]')
TYPES = frozenset(b'int unsigned bool char signed long short true false int8_t uint8_t int16_t uint16_t int32_t uint32_t int64_t uint64_t'.split())
PURE = frozenset((b'_BitInt', b'UINT_CONCAT2', b'UINT_CONCAT3'))


def storage(header):
    """Scalar types and constant bounds from the original (unpacked) ABI."""
    fields = {}
    for bank in re.finditer(rb'struct MtRegisterBlockW(\d+) \{\n(.*?)\n\};', header, re.S):
        w = bank[1]
        if not all(b'MtRegisterBlockW' + w + b' mtRegister' + side + b'W' + w + b'{};' in header
                   for side in (b'Src', b'Dst')):
            continue
        for m in re.finditer(rb'^  (' + UINT + rb') (' + IDENT + rb')((?:\[\d+\])*);', bank[2], re.M):
            dims = tuple(map(int, re.findall(rb'\d+', m[3])))
            fields[w, m[2]] = (m[1], dims)
    members = set(re.findall(rb'^' + UINT + rb' (' + IDENT + rb')(?:\[\d+\])*; // width =', header, re.M))
    return fields, members


def parse(body, t, info, fields, members):
    readers, writers, _, states, ports = info
    local, assigned, outputs = set(), set(), set()
    inputs = {}
    lines = []
    for line in body.splitlines():
        if not line.strip():
            continue
        if m := LOCAL.fullmatch(line):
            if m[1] in members or m[1] in (b'd', b'flowSnapshot'):
                return
            local.add(m[1])
            lines.append(line)
            continue
        m = ASSIGN.fullmatch(line)
        if not m or SIDE_EFFECT.search(m[3]) or set(CALL.findall(m[3])) - PURE:
            return
        lhs, idx, rhs = m.groups()
        # Build a replacement in one pass. Only already assigned elements
        # of a model array can be read; dynamic subscripts are excluded.
        pos = 0
        expr = bytearray()
        for match in TOKEN.finditer(rhs):
            tok = match[0]
            base = tok.split(b'[', 1)[0]
            if rhs[match.end():match.end()+1] == b'[' and base not in local:
                return
            if tok in assigned:
                replacement = b'd->' + tok
            elif base in local or tok in TYPES or (tok in PURE and rhs[match.end():match.end()+1] == b'('):
                continue
            elif ref := INPUT.fullmatch(tok):
                field = fields.get((ref[1], ref[2]))
                if field is None:
                    return
                kind, dims = field
                indices = tuple(map(int, re.findall(rb'\d+', ref[3])))
                if len(indices) != len(dims) or any(i >= d for i, d in zip(indices, dims)):
                    return
                if tok not in inputs:
                    if len(inputs) == 128:
                        return
                    inputs[tok] = (len(inputs), kind, int(ref[1]))
                replacement = b'flowSnapshot.in%d' % inputs[tok][0]
            else:
                return
            expr.extend(rhs[pos:match.start()])
            expr.extend(replacement)
            pos = match.end()
        expr.extend(rhs[pos:])
        if lhs not in local:
            if (lhs not in members or lhs in states or lhs in ports or lhs + idx in assigned or
                    writers.get(lhs) != {t} or lhs in (b'cycles', b'LOG_START', b'LOG_END')):
                return
            assigned.add(lhs + idx)
            outputs.add(lhs)
            lhs = b'd->' + lhs
        lines.append(b'  ' + lhs + idx + b' = ' + expr + b';')
    if not inputs or not outputs:
        return
    users = set().union(*(readers[k] for k in outputs)) - {t}
    if users:
        return inputs, users, len(assigned), b'\n'.join(lines).decode()


DIAGNOSTICS = r'''
#ifdef GSIM_MT_CARRY_DIAG
struct FlowCarryStats {
  std::atomic<uint64_t> computed{0}, reused{0}, hits{0}, misses{0}, overlap{0};
  ~FlowCarryStats() {
    fprintf(stderr, "[carry] computed=%llu reused=%llu hits=%llu misses=%llu overlap=%llu\n",
            (unsigned long long)computed.load(), (unsigned long long)reused.load(),
            (unsigned long long)hits.load(), (unsigned long long)misses.load(),
            (unsigned long long)overlap.load());
  }
};
static FlowCarryStats flowCounts;
#define FLOW_COUNT(key) flowCounts.key.fetch_add(1, std::memory_order_relaxed)
#else
#define FLOW_COUNT(key) ((void)0)
#endif
'''


def emit(g, t, inputs, body, worker):
    fields, same, matches, save = [], [], [], []
    for token, (i, kind, _) in inputs.items():
        src = token.decode()
        dst = src.replace('mtRegisterSrcW', 'mtRegisterDstW', 1)
        fields.append(f'    {kind.decode()} in{i};')
        same.append(f'flowSnapshot.in{i} == d->{dst}')
        matches.append(f'flowSnapshot.in{i} == d->{src}')
        save.append(f'  flowSnapshot.in{i} = d->{dst};')
    # This POD lives inside the emitter's zero-filled [_var_start, _var_end)
    # region. init(), including a second init() of a live model, invalidates it.
    declaration = ('struct alignas(64) {\n    bool valid;\n' + '\n'.join(fields) +
                   f'\n}} mtFlowSnapshot{t};\n')
    pre, run = f'flowAhead{t}', f'flowCurrent{t}'
    code = f'''
static void {run}({g.model}* d) {{
  auto& flowSnapshot = d->mtFlowSnapshot{t};
  if (flowSnapshot.valid && {' && '.join(matches)}) {{
    FLOW_COUNT(hits);
    return;
  }}
  FLOW_COUNT(misses);
  flowSnapshot.valid = false;
  d->mtTask{t}();
}}
static void {pre}({g.model}* d) {{
  auto& flowSnapshot = d->mtFlowSnapshot{t};
  if (flowSnapshot.valid && {' && '.join(same)}) {{
    FLOW_COUNT(reused);
    return;
  }}
{chr(10).join(save)}
{body}
  flowSnapshot.valid = true;
  FLOW_COUNT(computed);
#ifdef GSIM_MT_CARRY_DIAG
  const auto parity = d->mtGeneration.load(std::memory_order_relaxed) & 1;
  for (int w = 1; w < {g.width}; ++w) {{
    if (w != {worker} && d->mtDoneFlags[w - 1].parity.load(std::memory_order_acquire) != parity) {{
      FLOW_COUNT(overlap);
      break;
    }}
  }}
#endif
}}
'''
    return declaration, code, pre, run


def prepare(src, g, work, info, threshold, header, owner):
    ctrl = (src / g.controller).read_bytes()
    if (src / (g.model[1:] + '_sigs.txt')).exists():
        return '', {}, dict(count=0, disabled='internal signal tracing'), ''
    if not re.search(rb'^bool [\w$]+::mtAnyAsyncResetAsserted\(\) \{\s*return false;\s*\}', ctrl, re.M):
        return '', {}, dict(count=0, disabled='async or unknown replay'), ''
    fields, members = storage(header)
    readers, writers, opaque, _, _ = info
    before = [0] * len(work)
    for v in TopologicalSorter(dict(enumerate(g.parents))).static_order():
        for u in g.parents[v]:
            before[v] |= before[u] | (1 << u)
    # Filter before opening 2+ GB of task bodies. A candidate cannot read a
    # shared combinational input, even when its own netlist rank is early.
    candidates = {t for t, cost in enumerate(work) if cost >= threshold} - g.fixed - opaque
    for name, uses in readers.items():
        if name in members:
            candidates.difference_update(uses - writers.get(name, set()))
    by_path = defaultdict(list)
    for t in sorted(candidates, key=lambda t: (-work[t], t)):
        by_path[g.sources[t][0]].append(t)
    plans = []
    for name, tasks in by_path.items():
        with (src / name).open('rb') as file:
            for t in tasks:
                _, start, end = g.sources[t]
                file.seek(start)
                result = parse(file.read(end - start), t, info, fields, members)
                if result and all(before[u] & (1 << t) for u in result[1]):
                    plans.append((t, *result))
    code, declarations, entries, selected = [], [], {}, []
    covered = wires = operands = size = 0
    total = sum(work)
    for t, inputs, users, outputs, body in sorted(plans, key=lambda p: (-work[p[0]], p[0])):
        # Bound code growth and the number of additional task entries.
        if len(selected) == 64 or size + len(body) > 16 << 20 or b'mtFlowSnapshot%d' % t in members:
            continue
        parents = {t} | users
        state = g.state[t]
        for token, (_, _, bank) in inputs.items():
            dst = token.split(b'[', 1)[0].replace(b'mtRegisterSrcW', b'mtRegisterDstW', 1)
            parents.update(readers.get(dst, ()))  # includes every writer, even opaque accesses
            state |= 1 << bank
        declaration, function, pre, run = emit(g, t, inputs, body, owner[t])
        tail = len(work)
        entries[t], entries[tail] = run, pre
        g.parents.append(parents)
        g.state.append(state)
        work.append(work[t])
        covered += work[t]
        # The original invocation is now a comparison in steady state.
        work[t] = min(work[t], 80 + 2 * len(inputs))
        declarations.append(declaration)
        code.append(function)
        selected.append(t)
        operands += len(inputs)
        wires += outputs
        size += len(body)
    stats = dict(count=len(selected), roots=selected, covered_work=covered, total_work=total,
                 wires=wires, operands=operands, threshold=threshold)
    functions = DIAGNOSTICS + ''.join(code) + '\n#undef FLOW_COUNT\n' if code else ''
    return functions, entries, stats, ''.join(declarations)
