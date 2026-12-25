"""Lower priority array writes to a zero mask and a single select.

Only generated, initialized unsigned scalar wires may be read on an extra
path. No calls, volatile inputs, arbitrary expressions or subscripts. Preserve
all bits of the fallback value, even for a one-bit destination in the RTL.
"""
import re
from resources import IDENT

WORD = rb'uint(?:8|16|32)_t'
MEMBER = re.compile(rb'^' + WORD + rb' (' + IDENT + rb'); // width =', re.M)
LOCAL = re.compile(rb'^  ' + WORD + rb' (' + IDENT + rb')\{\};$', re.M)
ALIAS = re.compile(rb'^  ' + WORD + rb'& (' + IDENT + rb') = (mtWorkerStateW\d+)\.\1;$', re.M)
SELECT = re.compile(
    rb'^  if \((' + IDENT + rb')\) \{\n'
    rb'    (' + IDENT + rb'\[\d+\]) = 0x0;\n'
    rb'  \} else \{\n'
    rb'    if \((' + IDENT + rb')\) \{\n'
    rb'      \2 = (0x[0-9a-fA-F]{1,8});\n'
    rb'    \} else \{\n'
    rb'      \2 = (' + IDENT + rb');\n'
    rb'    \}\n  \}$', re.M)


class Selects:
    def __init__(self, header):
        begin = header.index(b'uint32_t _var_start;')
        end = header.index(b'uint32_t _var_end;', begin)
        self.members = set(MEMBER.findall(header, begin, end))
        self.banks = set(re.findall(rb' (mtWorkerStateW\d+)\{\};', header))
        self.count = 0

    def lower(self, body):
        if not SELECT.search(body):
            return body
        scalars = set(LOCAL.findall(body))
        scalars.update(k for k, bank in ALIAS.findall(body) if bank in self.banks)

        def emit(m):
            clear, target, test, value, other = m.groups()
            if any(k not in scalars and k not in self.members for k in (clear, test, other)):
                return m[0]
            self.count += 1
            return b'  %s = (-(!%s)) & (%s ? %su : %s);' % (target, clear, test, value, other)

        return SELECT.sub(emit, body)
