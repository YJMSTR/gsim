"""Cross-cycle T+1 forwarding with a private child-process sidecar cache.

Uses carry's accepted eligibility criteria (--carry 256) without changing the
Model ABI or the parsed _var layout. issue() evaluates an eligible pure root
for T+1 from current D (mtRegisterDstW) values entirely into sidecar fields and
returns true only when it computed new work (false when merely reusing an
existing valid snapshot with unchanged D). hit() runs at the exact original
T+1 task position: only when the snapshot is valid, no async reset is asserted,
and every Q input (mtRegisterSrcW) equals the saved D snapshot does it apply
the assigned output elements to d-> and return true (caller skips the task).
On any miss (invalidating the snapshot when Q disagrees or async is asserted)
it writes nothing to Model and returns false so the caller runs the task.

Only original task IDs are exported in forward.json. PI owns scheduling
(including slack) of issue taps after every `after` task and owns all waits,
tokens, jobs calls, fork checkpoints and DiffTest checks.
"""
from copy import copy
import json
from pathlib import Path
import re

import carry

THRESHOLD = 256
STORE_LINE = re.compile(r'^  d->([a-zA-Z_$][\w$]*)((?:\[\d+\])*) = ', re.M)
DTARGET = re.compile(r'd->([a-zA-Z_$][\w$]*)((?:\[\d+\])*)')


def _empty(out, stats):
    code = (
        'namespace forward {\n'
        'bool hit(Model* d, unsigned original_task) {\n'
        '  (void)d; (void)original_task;\n'
        '  return false;\n'
        '}\n'
        'bool issue(Model* d, unsigned original_task) {\n'
        '  (void)d; (void)original_task;\n'
        '  return false;\n'
        '}\n'
        '}  // namespace forward\n'
    )
    result = {'targets': [], 'stats': stats}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'forward.inc').write_text(code)
    (out / 'forward.json').write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    return result


def generate(src, g, info, header, work, owner, out):
    src, out = Path(src), Path(out)
    n_original = len(g.sources)
    orig_work_sum = sum(work)

    # Run our own carry.prepare for its exact accepted selection criteria on
    # private copies of every list it appends to or edits. Its returned C++
    # uses header-resident mtFlowSnapshot fields and synthetic sink IDs; we
    # discard that code/entries and emit sidecar-only code for its roots.
    g_copy = copy(g)
    g_copy.parents = [set(p) for p in g.parents]
    g_copy.state = list(g.state)
    work_copy = list(work)
    _, _, carry_stats, _ = carry.prepare(
        src, g_copy, work_copy, info, THRESHOLD, header, owner)

    if not carry_stats.get('count') or not carry_stats.get('roots'):
        stats = dict(carry_stats)
        stats.setdefault('count', 0)
        stats['threshold'] = THRESHOLD
        stats['total_work'] = orig_work_sum
        return _empty(out, stats)

    fields, members = carry.storage(header)
    readers = info[0]
    selected = sorted(set(int(t) for t in carry_stats['roots']))
    plans = []
    for t in selected:
        if not 0 <= t < n_original:
            raise ValueError('carry returned non-original task ID')
        name, start, end = g.sources[t]
        with (src / name).open('rb') as unit:
            unit.seek(start)
            raw = unit.read(end - start)
        parsed = carry.parse(raw, t, info, fields, members)
        if parsed is None:
            raise ValueError(f'carry root {t} failed deterministic re-parse')
        inputs, users, assigned_count, body = parsed

        # Sidecar input snapshot: save D at issue, compare D for reuse and Q
        # for exact T+1 hit. Types come from MtRegisterBlockW declarations.
        in_decls, save_d, match_d, match_q = [], [], [], []
        after = {t} | {u for u in users if 0 <= u < n_original}
        in_items = sorted(((v[0], tok, v[1]) for tok, v in inputs.items()))
        for i, tok, kind in in_items:
            if i != len(in_decls):
                raise ValueError('non-contiguous input index')
            src_ref = tok.decode()
            dst_ref = src_ref.replace('mtRegisterSrcW', 'mtRegisterDstW', 1)
            if dst_ref == src_ref or 'mtRegisterSrcW' not in src_ref.split('.', 1)[0]:
                raise ValueError('unexpected input token')
            dst_base = tok.split(b'[', 1)[0].replace(b'mtRegisterSrcW', b'mtRegisterDstW', 1)
            # readers index contains every mention (read or write, opaque
            # included) of dst_base: covers all D writers and readers so the
            # tap runs only after final T D values are stable.
            after.update(u for u in readers.get(dst_base, ()) if 0 <= u < n_original)
            in_decls.append(f'    {kind.decode()} in{i};')
            save_d.append(f'    flowSnapshot.in{i} = d->{dst_ref};')
            match_d.append(f'flowSnapshot.in{i} == d->{dst_ref}')
            match_q.append(f'flowSnapshot.in{i} == d->{src_ref}')

        # Sidecar private outputs: exact declared member type (arrays kept).
        pairs = STORE_LINE.findall(body)
        if len(pairs) != assigned_count or not pairs:
            raise ValueError('output assignment accounting mismatch')
        if len({b + idx for b, idx in pairs}) != len(pairs):
            raise ValueError('duplicate output assignment element')
        bases = sorted({b for b, _ in pairs})
        base_index = {b: k for k, b in enumerate(bases)}
        out_decls = [f'    decltype(Model::{b}) out{k};' for b, k in sorted(base_index.items(), key=lambda kv: kv[1])]

        # carry.parse reserves both `d` and `flowSnapshot` against local names,
        # and already rewrote Q input operands to flowSnapshot.in{i}.
        def repl(match):
            key = match.group(1)
            if key not in base_index:
                raise ValueError('body referenced unowned model field')
            return f'flowSnapshot.out{base_index[key]}{match.group(2)}'
        rewritten = DTARGET.sub(repl, body)
        if 'd->' in rewritten:
            raise ValueError('unrewritten model reference in body')

        apply_out = [
            f'    d->{b}{idx} = flowSnapshot.out{base_index[b]}{idx};'
            for b, idx in pairs
        ]
        plans.append((t, in_decls, out_decls, save_d, match_d, match_q,
                      rewritten, apply_out, sorted(after)))

    lines = [
        '// Generated by forward.py. Private sidecar cache; no Model ABI changes.',
        'namespace forward {',
        'namespace {',
        '',
    ]
    cases_issue, cases_hit = [], []
    for t, in_decls, out_decls, save_d, match_d, match_q, rewritten, apply_out, _ in plans:
        lines.append(f'struct alignas(64) Sidecar{t} {{')
        lines.append('  bool valid;')
        lines.extend(in_decls)
        lines.extend(out_decls)
        lines.append('};')
        lines.append(f'static Sidecar{t} cache{t};')
        lines.append('')
        lines.append(f'static bool issue{t}(Model* d) {{')
        lines.append(f'  auto& flowSnapshot = cache{t};')
        lines.append('  if (d->mtAnyAsyncResetAsserted()) {')
        lines.append('    flowSnapshot.valid = false;')
        lines.append('    return false;')
        lines.append('  }')
        lines.append(f'  if (flowSnapshot.valid && {" && ".join(match_d)}) {{')
        lines.append('    return false;')
        lines.append('  }')
        lines.append('  flowSnapshot.valid = false;')
        lines.extend(save_d)
        lines.extend('  ' + line for line in rewritten.splitlines())
        lines.append('  flowSnapshot.valid = true;')
        lines.append('  return true;')
        lines.append('}')
        lines.append('')
        lines.append(f'static bool hit{t}(Model* d) {{')
        lines.append(f'  auto& flowSnapshot = cache{t};')
        lines.append('  if (!flowSnapshot.valid) return false;')
        lines.append('  if (d->mtAnyAsyncResetAsserted()) {')
        lines.append('    flowSnapshot.valid = false;')
        lines.append('    return false;')
        lines.append('  }')
        lines.append(f'  if (!({" && ".join(match_q)})) {{')
        lines.append('    flowSnapshot.valid = false;')
        lines.append('    return false;')
        lines.append('  }')
        lines.extend(apply_out)
        lines.append('  return true;')
        lines.append('}')
        lines.append('')
        cases_issue.append(f'    case {t}: return issue{t}(d);')
        cases_hit.append(f'    case {t}: return hit{t}(d);')

    lines.extend([
        '}  // namespace',
        'bool hit(Model* d, unsigned original_task) {',
        '  switch (original_task) {',
        *cases_hit,
        '    default: return false;',
        '  }',
        '}',
        'bool issue(Model* d, unsigned original_task) {',
        '  switch (original_task) {',
        *cases_issue,
        '    default: return false;',
        '  }',
        '}',
        '}  // namespace forward',
        '',
    ])

    targets = [{'id': t, 'after': after} for t, *_, after in plans]
    stats = dict(carry_stats)
    stats.update(
        threshold=THRESHOLD,
        count=len(targets),
        roots=[t['id'] for t in targets],
        total_work=orig_work_sum,
        after_edges=sum(len(t['after']) for t in targets),
        max_after=max((len(t['after']) for t in targets), default=0),
        private_sidecar=True,
    )
    result = {'targets': targets, 'stats': stats}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'forward.inc').write_text('\n'.join(lines))
    (out / 'forward.json').write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    return result
