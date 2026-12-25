import ctypes
import os
import subprocess
from masks import guards

LIBC = ctypes.CDLL(None, use_errno=True)
for name, res, args in (
    ("mmap", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]),
    ("mprotect", ctypes.c_int, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]),
    ("munmap", ctypes.c_int, [ctypes.c_void_p, ctypes.c_size_t]),
):
    fn = getattr(LIBC, name)
    fn.restype, fn.argtypes = res, args

def make_pred(n, direct):
    s = sorted(direct)
    zero = {s[k] for k in range(2, len(s), 5)}
    return bytes(0 if i in zero else 0x80 | ((i * 37 + 5) & 0x7F) for i in range(n))

def verify(fn, addr, pred, direct):
    assert direct and all(type(i) is int and 0 <= i < len(pred) for i in direct) and addr % 64 != 0
    ctypes.memmove(addr, pred, len(pred))
    assert fn(addr) == 1, "baseline failed"
    for i in range(len(pred)):
        cell = ctypes.c_ubyte.from_address(addr + i)
        orig = cell.value
        cell.value = orig ^ 0xFF
        got = fn(addr)
        cell.value = orig
        assert got == (0 if i in direct else 1), f"flip byte {i}: got {got}"
        assert fn(addr) == 1, f"restore failed at byte {i}"

def main():
    out, page = os.environ["OUT"], os.sysconf("SC_PAGESIZE")
    d4 = {1, 127} | {o + j for o in (16, 33, 64, 91) for j in range(8)}
    p4 = bytearray(make_pred(128, d4))
    for o, v in zip((16, 33, 64, 91), (0x123456789ABCDEF0, 0x8000000000000001, 0xFFFFFFFFFFFFFFFF, 0xDEADBEEFCAFEBABE)):
        p4[o:o + 8] = v.to_bytes(8, "little")
    ds = [{0, 7, 8, 9, 63, 64, 65, 127, 128, 129, 191},
          {3, 4, 29, 58, 59, 60, 97, 131, 132, 200, 201, 202, 239},
          set(range(64)), set(range(0, 64)) | set(range(70, 134)) | set(range(140, 204)), d4, {64}]
    cases = [(bytes(p4) if i == 4 else make_pred(n, d), d) for i, (n, d) in enumerate(zip((200, 260, 80, 210, 128, 65), ds))]
    span = page - 37
    dg = {2, 5, 63, 64, 71, 72, 511, 1023, 1024, 2047, 2048, span - 130,
          span - 65, span - 64, span - 25, span - 21, span - 18, span - 9, span - 2, span - 1}
    pg = bytearray(make_pred(span, dg))
    pg[span - 64] = 0
    cases.append((bytes(pg), dg))
    asm, so = os.path.join(out, "phase_mask.s"), os.path.join(out, "phase_mask.so")
    with open(asm, "w") as f:
        f.write(".text\n")
        for t, (pred, d) in enumerate(cases):
            guards(f, t, set(d), pred, 4)
        f.write('.section .note.GNU-stack,"",@progbits\n')
    subprocess.run(["clang-23", "-shared", "-fPIC", "-march=znver4", asm, "-o", so], check=True)
    lib = ctypes.CDLL(so)
    fns = [getattr(lib, f"phase_check_{t}") for t in range(len(cases))]
    for fn in fns:
        fn.argtypes, fn.restype = [ctypes.c_void_p], ctypes.c_int
    for t in range(len(cases) - 1):
        raw = ctypes.create_string_buffer(len(cases[t][0]) + 128)
        verify(fns[t], ctypes.addressof(raw) + 13 + 16 * t, *cases[t])
    base = LIBC.mmap(None, 2 * page, 3, 0x22, -1, 0)
    if base in (None, 0xFFFFFFFFFFFFFFFF) or base % page != 0:
        raise SystemExit(1)
    try:
        if LIBC.mprotect(base + page, page, 0) != 0:
            raise SystemExit(1)
        maddr = base + page - span
        assert maddr % 64 != 0 and maddr + max(dg) == base + page - 1
        verify(fns[-1], maddr, *cases[-1])
    finally:
        if LIBC.munmap(base, 2 * page) != 0:
            raise SystemExit(1)
if __name__ == "__main__":
    main()
