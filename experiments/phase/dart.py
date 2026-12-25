"""Emit per-task direct phase dispatch functions from policy.inc tables."""

import re


def _table(text, kind, name):
    head = re.compile(r'\b' + kind + r'\s+' + name + r'\s*\[\s*\]\s*=\s*\{\s*$')
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if head.search(line.strip())]
    assert len(starts) == 1, (kind, name, len(starts))
    entries = []
    for line in lines[starts[0] + 1:]:
        s = line.strip()
        if s.startswith('}'):
            break
        if not s:
            continue
        assert s.endswith(','), s
        entries.append(s[:-1].strip())
    else:
        raise AssertionError('unterminated table ' + name)
    return entries


def emit(policy, count, out):
    assert isinstance(count, int) and not isinstance(count, bool) and count >= 0
    with open(policy, 'r') as f:
        text = f.read()
    bodies = _table(text, 'Body', 'body')
    guards = _table(text, 'Check', 'guard')
    assert len(bodies) == count and len(guards) == count, (len(bodies), len(guards), count)

    lines = []
    direct = 0
    guarded = 0
    empty = 0
    names = []
    for t in range(count):
        b = bodies[t]
        g = guards[t]
        assert b == 'nullptr' or b == f'phase_body_{t}', (t, b)
        assert g == 'nullptr' or g == f'phase_check_{t}', (t, g)
        names.append(f'dart_{t}')
        lines.append(f'static bool dart_{t}(Model* d,bool allowed) {{')
        if b == 'nullptr':
            empty += 1
            lines.append('    (void)allowed;')
        else:
            direct += 1
            if g != 'nullptr':
                guarded += 1
                lines.append(f'    if (allowed && phase_check_{t}(d)) {{')
            else:
                lines.append('    if (allowed) {')
            lines.append('#ifdef IND_AUDIT')
            lines.append(f'        validate(d,{t});')
            lines.append('#endif')
            lines.append(f'        {b}(d);')
            lines.append('        return true;')
            lines.append('    }')
        lines.append(f'    d->mtTask{t}();')
        lines.append('    return false;')
        lines.append('}')

    lines.append('using DartFn=bool(*)(Model*,bool);')
    lines.append('static constexpr DartFn dart[N]={%s};' % ','.join(names))
    with open(out / 'dart.inc', 'x') as f:
        f.write('\n'.join(lines) + '\n')
    return {
        'tasks': count,
        'direct': direct,
        'guards': guarded,
        'empty_body': empty,
    }
