"""Inputs to the post-link scheduler: authenticated model, graph and costs."""
from array import array
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re
import statistics
import zipfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked(item):
    path = Path(item['path'])
    if digest(path) != item['sha256']:
        raise ValueError(path)
    return path


def load(item):
    return json.loads(checked(item).read_text())


def layout(path):
    # Clang's record dump includes nested records. Use only direct children
    # of the source bank, assigning inter-field padding to the preceding field.
    fields, bases, sizes = {}, {}, {}
    bank = previous = None
    staging = []
    active = None
    header = re.compile(rb'  struct SSimTop::MtRegisterBlockW(\d+) mtRegister(Src|Dst)W\d+$')
    with path.open('rb') as f:
        for line in f:
            if b' | ' not in line:
                continue
            off, desc = line.rstrip().split(b' | ', 1)
            if desc.startswith(b'  ') and not desc.startswith(b'   '):
                if b' __gsim_mt_mem_write_' in desc:
                    if active is None:
                        active = int(off)
                elif active is not None:
                    staging.append((0, active, int(off)))
                    active = None
            if desc.startswith(b'  struct SSimTop::MtRegisterBlockW'):
                m = header.fullmatch(desc)
                if not m:
                    raise ValueError(desc)
                b = int(m[1])
                if m[2] == b'Src':
                    bases[b] = int(off)
                    bank = b
                else:
                    assert bank == b and previous
                    sizes[b] = int(off) - bases[b]
                    fields[previous][2] = sizes[b]
                    bank = previous = None
            elif bank is not None and desc.startswith(b'    ') and not desc.startswith(b'     '):
                key = str(bank).encode() + b'.' + desc.rsplit(None, 1)[1]
                start = int(off) - bases[bank]
                if previous:
                    fields[previous][2] = start
                assert key not in fields
                fields[key] = [bank, start, None]
                previous = key
    assert sizes and all(0 <= a < z <= sizes[b] for b, a, z in fields.values())
    assert staging and active is None
    return fields, sizes, staging


def reset_inputs(a, width):
    # The native register, RAM and device update methods are unmodified.
    model = checked(a['ctrl']).parent
    assert 'bool SSimTop::mtAnyAsyncResetAsserted() {\n  return false;' in checked(a['ctrl']).read_text()
    reset, banks = set(), set()
    owners = defaultdict(set)
    before = after = 0
    call = re.compile(rb'^  mtConeCommitBlock\(&mtRegisterSrcW(\d+), &mtRegisterDstW\1, \(unsigned\)sizeof\(mtRegisterSrcW\1\), nullptr, 0u, 0\);$', re.M)

    for obj in a['objects']:
        src = Path(obj).with_suffix('.cpp')
        if src.parent != model or not src.stem.startswith('SimTop'):
            continue
        with src.open('rb') as f:
            data = f.read()
        if b'  mtConeCommitBlock(' not in data:
            continue
        for body in data.split(b'void SSimTop::mtUpdateStateW')[1:]:
            body = body.split(b'\nvoid SSimTop::', 1)[0]
            start, end = body.split(b'  mtConeCommitBlock(')
            lane = int(body.split(b'(',1)[0])
            for word in re.findall(rb'[A-Za-z_$][\w$]*',body):
                owners[word].add(lane)
            before += start.count(b'_valid) {') + start.count(b'_valid[')
            after += end.count(b'_valid) {') + end.count(b'_valid[')
            reset.update(re.findall(rb'if \(unlikely\(([\w$]+)\)\)', body))
        banks.update(int(m[1]) for m in call.finditer(data))
        if len(banks) == width:
            break
    assert banks == set(range(width)) and reset
    print('register transfers', len(banks), 'RAM guards before/after', before, after, flush=True)
    return reset, owners


def timings(a, count):
    # Frozen training data only determines priorities, never legal edges.
    train = a['profiles']['train']
    path = checked(dict(path=train['file'], sha256=train['sha']))
    with zipfile.ZipFile(path) as z:
        with z.open('body.npy') as f:
            assert f.read(8) == b'\x93NUMPY\x01\x00'
            header = f.read(int.from_bytes(f.read(2), 'little'))
            assert b"'<i8'" in header and b"'fortran_order': False" in header
            values, m = array('q', f.read()), train['n']
            assert len(values) == m * count
            return [statistics.median(values[i:i+m]) for i in range(0,len(values),m)]
