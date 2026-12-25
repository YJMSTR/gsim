"""Place neighboring storage by writer to avoid bouncing cache lines.

Use the analysis shared with the temporal pass. Reordering affects cost only:
no dependency is inferred or removed from the resulting field order.
"""
import re
from resources import IDENT, UINT

REGISTER = re.compile(rb'struct MtRegisterBlockW(\d+) \{\n')
FIELD = re.compile(rb'( *)' + UINT + rb' (' + IDENT + rb')(?:\[\d+\])*; // width = \d+, lineno = .+\n')


def pack(header, owner, info):
    readers, writers, _, _, ports = info
    def key(name, bank):
        if bank is None:
            if name in ports:
                return None
            dst = name
        else:
            dst = b'mtRegisterDstW' + bank + b'.' + name
        ids = writers.get(dst, ())
        if len(ids) == 1:
            t, = ids
            return 0, owner[t], t
        if bank is not None:
            lanes = {owner[t] for t in readers.get(b'mtRegisterSrcW' + bank + b'.' + name, ())}
            if len(lanes) == 1:
                return 1, next(iter(lanes)), -1
            return 2, 0, -1
        return None

    out = bytearray()
    pending = []
    aligned = 0
    def flush():
        nonlocal aligned
        previous = None
        for placement, line in sorted(pending, key=lambda item: item[0]):
            # A bank is copied in its entirety at every clock edge. Keep
            # tasks of the same writer adjacent, not cache-line padded: they
            # cannot false-share, and padding increases commit traffic.
            boundary = placement if bank is None else placement[:2]
            if previous is not None and previous != boundary:
                indent = len(line) - len(line.lstrip(b' '))
                out.extend(line[:indent] + b'alignas(64) ' + line[indent:])
                aligned += 1
            else:
                out.extend(line)
            previous = boundary
        pending.clear()

    bank = None
    direct = False
    for line in header.splitlines(keepends=True):
        if bank is not None or direct:
            field = FIELD.fullmatch(line)
            if field:
                placement = key(field[2], bank)
                if placement is not None:
                    pending.append((placement, line))
                    continue
        # An accessor, initializer, other type or unknown construct terminates
        # the current run. Never move fields across a declaration boundary.
        flush()
        if line == b'uint32_t _var_start;\n':
            direct = True
            out.extend(b'#ifdef RANDOMIZE_INIT\n#error "Use --no-pack with RANDOMIZE_INIT"\n#endif\n')
        elif line == b'uint32_t _var_end;\n':
            direct = False
        elif bank is not None and line == b'};\n':
            # Native dirty-chunk commits use an unsigned index and add 64
            # before their bounds check. Refuse overflow after alignment.
            out.extend(line)
            out.extend(b'static_assert(sizeof(MtRegisterBlockW' + bank +
                       b') <= 0xffffffffULL - 64, "register bank too large for chunk commit");\n')
            bank = None
            continue
        elif m := REGISTER.fullmatch(line):
            bank = m[1]
        out.extend(line)
    flush()
    return out, aligned
