"""Find storage mentioned by generated tasks for layout and retiming only.

This index is never used to eliminate compute edges. For temporal forwarding
a mention counts as a potential access, including arguments to opaque calls.
"""
from collections import defaultdict
import re
from graph import body_end

IDENT = rb'[a-zA-Z_$][\w$]*'
UINT = rb'(?:u?int(?:8|16|32|64)_t|(?:unsigned )?_BitInt\(\d+\))'
NAME = re.compile(rb'(?<![\w$])' + IDENT + rb'(?:\.' + IDENT + rb')?')
LOCAL = re.compile(rb'^  ' + UINT + rb' (' + IDENT + rb')(?:\[\d+\])*\{\};$', re.M)
ALIAS = re.compile(rb'^  ' + UINT + rb'(?:& | \(&)(' + IDENT + rb')\)?(?:\[\d+\])* = (mtWorkerStateW\d+\.\1);$', re.M)
STORE = re.compile(rb'(?:^ *|[{;] +)(' + IDENT + rb'(?:\.' + IDENT + rb')?)(?:\[[^;]*\])? = ', re.M)
CALL = re.compile(rb'(?<![\w$])(' + IDENT + rb')\(')
KEYWORDS = frozenset(b'if else likely unlikely unsigned _BitInt int8_t uint8_t int16_t uint16_t int32_t uint32_t int64_t uint64_t gdiv sizeof UINT_CONCAT2 UINT_CONCAT3 true false'.split())


def scan(directory, g):
    readers, writers = defaultdict(set), defaultdict(set)
    opaque = set(g.effects)
    states, exposed = set(), set()
    header = (directory / (g.model[1:] + '.h')).read_bytes()
    exposed.update(re.findall(rb'\b(?:get|set)_(' + IDENT + rb')\(', header))
    del header
    tasks = defaultdict(list)
    for t, (source, start, end) in enumerate(g.sources):
        tasks[source].append((t, start, end))
    for path in sorted(directory.glob('*.cpp')):
        data = path.read_bytes()
        for m in re.finditer(rb'^void [\w$]+::mtUpdateStateW\d+\w*\(\) \{\n', data, re.M):
            states.update(NAME.findall(data, m.end(), body_end(data, m.end() - 1)))
        for t, start, end in tasks[path.name]:
            body = data[start:end]
            if b'"' in body:
                body = re.sub(rb'"(?:[^"\\]|\\.)*"', b'', body)
            local = set(LOCAL.findall(body))
            aliases = dict(ALIAS.findall(body))
            # Macro names such as `likely` are legal signal names too.
            names = set(NAME.findall(body)) - local
            stores = set(STORE.findall(body)) - local
            # External calls are ordered separately. The diagnostic sink is
            # worker-local; its program order is fixed on that worker.
            calls = set(CALL.findall(body)) - KEYWORDS - {b'gAssert', b'gprintf', b'fflush', b'__builtin_parityl'}
            if calls or b'->' in body or b'++' in body or b'--' in body:
                opaque.add(t)
            # Keep alias target names even on the statement defining the
            # reference. Every explicit access to the alias touches it too.
            for key in names:
                readers[aliases.get(key, key)].add(t)
            for key in stores:
                writers[aliases.get(key, key)].add(t)
    return readers, writers, opaque, states, exposed
