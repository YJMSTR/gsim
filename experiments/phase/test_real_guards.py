import ctypes, os, re, subprocess, sys
from pathlib import Path

CMP = re.compile(r"cmp([bwlq]) \$(-?\d+),(\d+)\(%rdi\)")
MOV = re.compile(r"movabsq \$(-?\d+),%rax")
CMR = re.compile(r"cmpq %rax,(\d+)\(%rdi\)")
FUNC = re.compile(r"phase_check_(\d+):")
WIDTH = {"b": 1, "w": 2, "l": 4, "q": 8}

def extract(path):
    tasks, exp, cur, pending = {}, {}, None, None
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if not s: continue
        if s.startswith(".") and not s.startswith(".L"):
            if pending is not None or not re.match(r"\.(text|p2align|globl|hidden|section)(\s|$)", s): raise ValueError(f"bad directive: {s}")
            cur = None
            continue
        m = FUNC.fullmatch(s)
        if m:
            cur = int(m.group(1))
            if pending is not None or cur in tasks: raise ValueError(f"bad function {s}")
            tasks[cur] = set()
            continue
        if cur is None: raise ValueError(f"unparsed outside function: {s}")
        if pending is not None:
            cm = CMR.fullmatch(s)
            if not cm: raise ValueError(f"movabsq without cmpq: {s}")
            op, imm, off, pending = "q", pending, int(cm.group(1)), None
        elif (cm := CMP.fullmatch(s)): op, imm, off = cm.group(1), int(cm.group(2)), int(cm.group(3))
        elif (mm := MOV.fullmatch(s)): pending = int(mm.group(1)); continue
        elif s in (f"jne .Lbad{cur}", f".Lbad{cur}:", "movl $1,%eax", "xorl %eax,%eax", "ret"): continue
        else: raise ValueError(f"unknown line in {cur}: {s}")
        n = WIDTH[op]
        for i, b in enumerate((imm & ((1 << (8 * n)) - 1)).to_bytes(n, "little")):
            if exp.get(off + i, b) != b: raise ValueError(f"address conflict at {off + i}")
            exp[off + i] = b; tasks[cur].add(off + i)
    if pending is not None or not tasks or any(not v for v in tasks.values()): raise ValueError("incomplete extraction")
    return tasks, exp

def build(name, X, OUT):
    asm, so = OUT / f"{name}_unhidden.S", OUT / f"{name}_unhidden.so"
    with asm.open("x") as f:
        for line in (X / name / "guard.S").read_text().splitlines():
            if not line.strip().startswith(".hidden"): f.write(line + "\n")
    subprocess.run(["clang-23", "-shared", "-fPIC", "-march=znver4", str(asm), "-o", str(so)], check=True)
    return ctypes.CDLL(str(so))

def main():
    old, new = sys.argv[1:3]; X, OUT = Path(os.environ["X"]), Path(os.environ["OUT"])
    tasks, exp = extract(X / old / "guard.S")
    new_tasks = {int(m.group(1)) for l in (X / new / "guard.S").read_text().splitlines() if (m := FUNC.fullmatch(l.strip()))}
    if new_tasks != set(tasks): raise AssertionError("task set mismatch")
    libs = [build(n, X, OUT) for n in (old, new)]
    size = max(exp) + 128; buf = (ctypes.c_ubyte * size)()
    for off, b in exp.items(): buf[off] = b
    addr, fns = ctypes.addressof(buf), []
    for lib in libs:
        fns.append([getattr(lib, f"phase_check_{t}") for t in sorted(tasks)])
    for row in fns:
        for fn in row: fn.argtypes, fn.restype = [ctypes.c_void_p], ctypes.c_int
    hits = flips = holes = 0
    for i, t in enumerate(sorted(tasks)):
        covered, (fo, fn) = tasks[t], (fns[0][i], fns[1][i])
        assert fo(addr) == 1 and fn(addr) == 1; hits += 1
        for p in sorted(covered):
            orig = buf[p]; buf[p] = orig ^ 0xFF; ro, rn = fo(addr), fn(addr); buf[p] = orig
            assert (ro, rn, fo(addr), fn(addr)) == (0, 0, 1, 1), f"flip {t}:{p}"; flips += 1
        for line in sorted({p & ~63 for p in covered}):
            hole = next((h for h in range(line, line + 64) if h not in covered and h < size), None)
            if hole is not None:
                orig = buf[hole]; buf[hole] = orig ^ 0xFF; ro, rn = fo(addr), fn(addr); buf[hole] = orig
                assert (ro, rn, fo(addr), fn(addr)) == (1, 1, 1, 1), f"hole {t}:{hole}"; holes += 1
    print(f"汇总: 任务={len(tasks)} 命中样本={hits} 错位样本={flips} 洞样本={holes}")

if __name__ == "__main__": main()
