#!/usr/bin/env python3
"""Directed black-box test for spindle_group burst-block extraction (LLVM 23)."""

import collections
from pathlib import Path
import os
import re
import subprocess
import sys


LAYOUT_TEXT = "bank 0 8192 8192\n"
Q_LO = 0
Q_HI = 8192
D_LO = 8192
D_HI = 16384

# (key, task_id, positive, variant) -- 3 positives + 13 negatives.
CASE_SPECS = [
    ("pos_const", 1001, True, 0),
    ("pos_qmove", 1002, True, 1),
    ("pos_mixed", 1003, True, 0),
    ("neg_read_d", 1004, False, 1),
    ("neg_write_q", 1005, False, 0),
    ("neg_oob_store", 1006, False, 1),
    ("neg_dup_store", 1007, False, 0),
    ("neg_partial_overlap", 1008, False, 1),
    ("neg_cross_boundary_read", 1009, False, 0),
    ("neg_vol_store", 1010, False, 1),
    ("neg_vol_load", 1011, False, 0),
    ("neg_atomic_store", 1012, False, 1),
    ("neg_ext_call", 1013, False, 0),
    ("neg_runtime_index", 1014, False, 1),
    ("neg_arith_store", 1015, False, 0),
    ("neg_under_512", 1016, False, 1),
]

POSITIVE_TASKS = {t for _, t, pos, _ in CASE_SPECS if pos}
FUNC_DEF_RE = re.compile(r"^define\b.*@([A-Za-z0-9_.$-]+)\s*\(([^)]*)\)")
GEP_RE = re.compile(
    r"^\s*(%[A-Za-z0-9_.$-]+)\s*=\s*getelementptr(?:\s+inbounds)?\s+i8,\s*ptr\s+"
    r"(%[A-Za-z0-9_.$-]+)\s*,\s*i(?:32|64)\s+(-?\d+)(?:\s*,.*)?$"
)
STORE_RE = re.compile(
    r"^\s*store\s+(?P<flags>(?:(?:volatile|atomic)\s+)*)"
    r"(?P<ty>i\d+)\s+(?P<val>[^,]+),\s*ptr\s+(?P<rest>.+)$"
)
LOAD_RE = re.compile(
    r"^\s*(?:%[A-Za-z0-9_.$-]+\s*=\s*)?load\s+"
    r"(?P<flags>(?:(?:volatile|atomic)\s+)*)"
    r"(?P<ty>i\d+)\s*,\s*ptr\s+(?P<rest>.+)$"
)
SG_CALL_RE = re.compile(r"\bcall\s+void\s+@spindle_group\s*\(([^)]*)\)")


def _align_for(width, off):
    if off is None:
        return 1
    nbytes = width // 8
    a = 1
    while a * 2 <= nbytes and off % (a * 2) == 0:
        a *= 2
    return a


def _build_body(key):
    """Return (body_lines, meta) for one tested block without its terminator."""
    seq = 0

    def fresh(prefix):
        nonlocal seq
        seq += 1
        return f"%{prefix}{seq}"

    lines = []
    stores = collections.Counter()
    vol_stores = collections.Counter()
    atomic_stores = collections.Counter()
    q_load_ranges = []

    def emit_gep(off):
        name = fresh("g")
        lines.append(f"  {name} = getelementptr i8, ptr %m, i64 {off}")
        return name

    def emit_store(width, off, val, flags=""):
        p = emit_gep(off)
        align = _align_for(width, off)
        pre = f"{flags} " if flags else ""
        lines.append(f"  store {pre}i{width} {val}, ptr {p}, align {align}")
        stores[(width, off)] += 1
        if "volatile" in flags:
            vol_stores[(width, off)] += 1
        if "atomic" in flags:
            atomic_stores[(width, off)] += 1

    def emit_q_load(width, off):
        p = emit_gep(off)
        v = fresh("v")
        align = _align_for(width, off)
        lines.append(f"  {v} = load i{width}, ptr {p}, align {align}")
        q_load_ranges.append((off, off + width // 8))
        return v

    n_base = 511 if key == "neg_under_512" else 520

    for k in range(n_base):
        off = D_LO + 8 * k
        val = str((k * 1315423911 + 17) & 0x7FFFFFFFFFFFFFFF)
        if key == "pos_qmove":
            val = emit_q_load(64, Q_LO + 8 * k)
        elif key == "pos_mixed" and k % 2 == 1:
            val = emit_q_load(64, Q_LO + 8 * k)
        elif key == "neg_read_d" and k == 0:
            p_d = emit_gep(14000)
            v_d = fresh("d")
            lines.append(f"  {v_d} = load i64, ptr {p_d}, align 8")
            val = v_d
        elif key == "neg_cross_boundary_read" and k == 0:
            p_c = emit_gep(8188)
            v_c = fresh("c")
            lines.append(f"  {v_c} = load i64, ptr {p_c}, align 4")
            val = v_c
        emit_store(64, off, val)

    if key == "pos_mixed":
        for j in range(8):
            v = str(11 + j) if j % 2 == 0 else emit_q_load(8, 5000 + j)
            emit_store(8, 13000 + j, v)
        for j in range(8):
            v = str(101 + j) if j % 2 == 0 else emit_q_load(16, 5100 + 2 * j)
            emit_store(16, 13100 + 2 * j, v)
        for j in range(8):
            v = str(1001 + j) if j % 2 == 0 else emit_q_load(32, 5200 + 4 * j)
            emit_store(32, 13200 + 4 * j, v)

    elif key == "neg_write_q":
        emit_store(64, 64, "777")

    elif key == "neg_oob_store":
        emit_store(64, 16384, "888")

    elif key == "neg_dup_store":
        emit_store(64, D_LO, "555")

    elif key == "neg_partial_overlap":
        emit_store(64, D_LO + 4, "666")

    elif key == "neg_vol_store":
        emit_store(64, 13000, "999", flags="volatile")

    elif key == "neg_vol_load":
        p = emit_gep(128)
        v_vol = fresh("vl")
        lines.append(f"  {v_vol} = load volatile i64, ptr {p}, align 8")

    elif key == "neg_atomic_store":
        p = emit_gep(13008)
        lines.append(f"  store atomic i64 999, ptr {p} monotonic, align 8")
        stores[(64, 13008)] += 1
        atomic_stores[(64, 13008)] += 1

    elif key == "neg_ext_call":
        lines.append("  call void @burst_ext_helper()")

    elif key == "neg_runtime_index":
        p_q = emit_gep(32)
        v_idx = fresh("idx")
        lines.append(f"  {v_idx} = load i64, ptr {p_q}, align 8")
        p_dyn = fresh("dyn")
        lines.append(f"  {p_dyn} = getelementptr i8, ptr %m, i64 {v_idx}")
        lines.append(f"  store i64 4242, ptr {p_dyn}, align 1")
        stores[(64, None)] += 1

    elif key == "neg_arith_store":
        p_q = emit_gep(256)
        v_q = fresh("qa")
        lines.append(f"  {v_q} = load i64, ptr {p_q}, align 8")
        v_sum = fresh("sum")
        lines.append(f"  {v_sum} = add i64 {v_q}, 37")
        p_d = emit_gep(13000)
        lines.append(f"  store i64 {v_sum}, ptr {p_d}, align 8")
        stores[(64, 13000)] += 1

    d_store_ranges = []
    for (w, off), cnt in stores.items():
        if off is not None and off >= D_LO:
            d_store_ranges.extend([(off, off + w // 8)] * cnt)

    # Structural self-checks on the generated candidate block.
    is_pos = key.startswith("pos_")
    intentional_overlap = key in ("neg_dup_store", "neg_partial_overlap")
    if not intentional_overlap:
        ordered = sorted(d_store_ranges)
        for prev, cur in zip(ordered, ordered[1:]):
            assert prev[1] <= cur[0], f"{key}: overlapping D stores {prev} and {cur}"
    for lo, hi in q_load_ranges:
        assert Q_LO <= lo and hi <= Q_HI, f"{key}: Q load outside Q: {(lo, hi)}"
    if key != "neg_oob_store":
        for lo, hi in d_store_ranges:
            assert D_LO <= lo and hi <= D_HI, f"{key}: D store outside D: {(lo, hi)}"

    i64_stores = sum(cnt for (w, _), cnt in stores.items() if w == 64)
    if key == "neg_under_512":
        assert i64_stores == 511 and i64_stores < 512
    else:
        assert i64_stores >= 520, f"{key}: expected >=520 i64 D stores, got {i64_stores}"
    if is_pos:
        assert not intentional_overlap and len(d_store_ranges) == len(set(d_store_ranges))

    meta = {
        "positive": is_pos,
        "stores": stores,
        "vol_stores": vol_stores,
        "atomic_stores": atomic_stores,
    }
    return lines, meta


def _build_function(key, task_id, positive, form_variant):
    body_lines, meta = _build_body(key)
    out = [f"define void @phase_body_{task_id}(ptr %m) {{"]
    if form_variant == 0:
        # Tested block ends with ret void; trivial entry block has 0 stores.
        out.append("entry:")
        out.append("  br label %body")
        out.append("body:")
        out.extend(body_lines)
        out.append("  ret void")
    else:
        # Tested block ends with unconditional branch; trivial exit block returns.
        out.append("entry:")
        out.extend(body_lines)
        out.append("  br label %done")
        out.append("done:")
        out.append("  ret void")
    out.append("}")
    return "\n".join(out) + "\n", meta


def _build_module(specs):
    parts = ['target triple = "x86_64-unknown-linux-gnu"', "", "declare void @burst_ext_helper()", ""]
    metas = {}
    for key, task_id, positive, form_variant in specs:
        fn_text, meta = _build_function(key, task_id, positive, form_variant)
        parts.append(fn_text)
        metas[task_id] = (key, meta)
    return "\n".join(parts) + "\n", metas


def _parse_functions(text):
    funcs = {}
    cur_name = None
    cur_lines = []
    for line in text.splitlines():
        if cur_name is None:
            m = FUNC_DEF_RE.match(line)
            if m:
                cur_name = m.group(1)
                cur_lines = [line]
        else:
            cur_lines.append(line)
            if line.rstrip() == "}":
                funcs[cur_name] = cur_lines
                cur_name = None
                cur_lines = []
    return funcs


def _resolve_ptr_offset(ptr_expr, geps, memo, root_ptr):
    s = ptr_expr.strip()
    if s.startswith("getelementptr"):
        m = re.findall(r"i(?:32|64)\s+(-?\d+)", s)
        return int(m[-1]) if m else None
    tok = s.split(",")[0].strip().split()[0]
    if not tok.startswith("%"):
        return None

    def resolve(v, seen):
        if v in memo:
            return memo[v]
        if v in seen or v not in geps:
            return None
        base, off = geps[v]
        if base == root_ptr:
            res = off
        else:
            b = resolve(base, seen | {v})
            res = None if b is None else b + off
        memo[v] = res
        return res

    return resolve(tok, set())


def _sg_args_from_line(line):
    idx = line.find("@spindle_group")
    if idx < 0:
        return None
    open_idx = line.find("(", idx)
    if open_idx < 0:
        return None
    depth = 0
    for pos in range(open_idx, len(line)):
        ch = line[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                inner = line[open_idx + 1 : pos]
                return [a.strip() for a in inner.split(",") if a.strip()]
    return None


def _analyze_function(lines):
    header = lines[0]
    m = FUNC_DEF_RE.match(header)
    arg_ptr = "%m"
    if m and m.group(2).strip():
        arg_m = re.search(r"ptr\s+(%[A-Za-z0-9_.$-]+)", m.group(2))
        if arg_m:
            arg_ptr = arg_m.group(1)

    geps = {}
    for line in lines:
        gm = GEP_RE.match(line)
        if gm:
            geps[gm.group(1)] = (gm.group(2), int(gm.group(3)))

    memo = {}
    stores = collections.Counter()
    vol_stores = collections.Counter()
    atomic_stores = collections.Counter()
    loads = []
    sg_calls = []
    has_ext_call = False
    has_add = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("declare"):
            continue
        sm = STORE_RE.match(line)
        if sm:
            width = int(sm.group("ty")[1:])
            flags = sm.group("flags") or ""
            off = _resolve_ptr_offset(sm.group("rest"), geps, memo, arg_ptr)
            key = (width, off)
            stores[key] += 1
            if "volatile" in flags:
                vol_stores[key] += 1
            if "atomic" in flags:
                atomic_stores[key] += 1
            continue
        lm = LOAD_RE.match(line)
        if lm:
            width = int(lm.group("ty")[1:])
            flags = lm.group("flags") or ""
            off = _resolve_ptr_offset(lm.group("rest"), geps, memo, arg_ptr)
            loads.append((width, off, flags))
            continue
        if SG_CALL_RE.search(line):
            args = _sg_args_from_line(line)
            if args is not None:
                sg_calls.append(args)
        if re.search(r"\bcall\b[^\n]*@burst_ext_helper\b", line):
            has_ext_call = True
        if re.search(r"=\s*(?:add|sub|mul)\s+i\d+\b", line):
            has_add = True

    return {
        "stores": stores,
        "vol_stores": vol_stores,
        "atomic_stores": atomic_stores,
        "loads": loads,
        "sg_calls": sg_calls,
        "has_ext_call": has_ext_call,
        "has_add": has_add,
    }


def _run(cmd):
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"command failed ({proc.returncode}): {' '.join(str(c) for c in cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


def _disassemble(bc_path, ll_path):
    _run(["llvm-dis-23", str(bc_path), "-o", str(ll_path)])
    return ll_path.read_text(encoding="utf-8")


def _check_neg(fn_name, info, meta):
    assert not info["sg_calls"], f"{fn_name}: unexpected spindle_group calls {info['sg_calls']}"
    assert info["stores"] == meta["stores"], (
        f"{fn_name}: stores changed on rejected block:\n"
        f"expected {meta['stores']}\ngot      {info['stores']}"
    )
    assert info["vol_stores"] == meta["vol_stores"], (
        f"{fn_name}: volatile stores changed: {info['vol_stores']} != {meta['vol_stores']}"
    )
    assert info["atomic_stores"] == meta["atomic_stores"], (
        f"{fn_name}: atomic stores changed: {info['atomic_stores']} != {meta['atomic_stores']}"
    )

    key = meta["key"]
    if key == "neg_read_d":
        assert any(w == 64 and off is not None and D_LO <= off < D_HI for w, off, _ in info["loads"]), (
            f"{fn_name}: expected preserved D load, got loads {info['loads']}"
        )
    elif key == "neg_cross_boundary_read":
        assert any(w == 64 and off == 8188 for w, off, _ in info["loads"]), (
            f"{fn_name}: expected preserved cross-boundary load at 8188, got {info['loads']}"
        )
    elif key == "neg_vol_load":
        assert any("volatile" in fl for _, _, fl in info["loads"]), (
            f"{fn_name}: expected preserved volatile load"
        )
    elif key == "neg_ext_call":
        assert info["has_ext_call"], f"{fn_name}: expected preserved external call"
    elif key == "neg_arith_store":
        assert info["has_add"], f"{fn_name}: expected preserved arithmetic instruction"
    elif key == "neg_under_512":
        i64_count = sum(cnt for (w, _), cnt in info["stores"].items() if w == 64)
        assert 0 < i64_count < 512, f"{fn_name}: expected <512 i64 stores, got {i64_count}"


def _check_pos(fn_name, task_id, info):
    calls = info["sg_calls"]
    assert len(calls) == 1, f"{fn_name}: expected exactly one spindle_group call, got {len(calls)}"
    args = calls[0]
    assert len(args) == 2, f"{fn_name}: unexpected spindle_group arg count {args}"
    assert args[0].startswith("ptr"), f"{fn_name}: first arg not ptr: {args}"
    assert args[1] == f"i32 {task_id}", (
        f"{fn_name}: wrong task id in spindle_group: {args[1]} != i32 {task_id}"
    )
    assert sum(info["stores"].values()) == 0, (
        f"{fn_name}: positive block kept original stores: {info['stores']}"
    )


def _invoke_tool(tool, out_dir, tag, ir_text, specs, metas, require_bc):
    ll_path = out_dir / f"{tag}.ll"
    bc_path = out_dir / f"{tag}.bc"
    layout_path = out_dir / f"{tag}_layout.txt"
    queue_path = out_dir / f"{tag}_queue.txt"
    out_stem = out_dir / f"{tag}_out"
    out_bc = Path(str(out_stem) + ".bc")
    out_ll = out_dir / f"{tag}_out.ll"
    in_dis_ll = out_dir / f"{tag}_in_dis.ll"

    ll_path.write_text(ir_text, encoding="utf-8")
    layout_path.write_text(LAYOUT_TEXT, encoding="utf-8")
    _run(["llvm-as-23", str(ll_path), "-o", str(bc_path)])

    # Verify the test's own parser and expected store sets against assembled input.
    in_funcs = _parse_functions(_disassemble(bc_path, in_dis_ll))
    for _, task_id, _, _ in specs:
        fn_name = f"phase_body_{task_id}"
        assert fn_name in in_funcs, f"assembled input missing {fn_name}"
        info = _analyze_function(in_funcs[fn_name])
        meta = metas[task_id][1]
        assert not info["sg_calls"], f"input {fn_name} already has spindle_group"
        assert info["stores"] == meta["stores"], (
            f"input parser mismatch for {fn_name}: {info['stores']} != {meta['stores']}"
        )

    assert not out_bc.exists(), f"stale output: {out_bc}"
    queue_path.write_text(f"{bc_path} {out_stem}\n", encoding="utf-8")
    _run([str(tool), str(layout_path.resolve()), str(queue_path.resolve())])

    assert out_bc.exists() == require_bc, f"{tag}: unexpected output presence for {out_bc}"
    if not require_bc:
        return

    funcs = _parse_functions(_disassemble(out_bc, out_ll))
    found_tasks = {
        int(name[len("phase_body_"):])
        for name in funcs
        if name.startswith("phase_body_") and name[len("phase_body_"):].isdigit()
    }
    expected_tasks = {t for _, t, _, _ in specs}
    assert found_tasks == expected_tasks, (
        f"{tag}: phase_body_* function set changed: {found_tasks} != {expected_tasks}"
    )

    total_sg = 0
    for key, task_id, positive, _ in specs:
        fn_name = f"phase_body_{task_id}"
        info = _analyze_function(funcs[fn_name])
        total_sg += len(info["sg_calls"])
        meta = metas[task_id][1]
        meta = dict(meta, key=key)
        if positive:
            _check_pos(fn_name, task_id, info)
        else:
            _check_neg(fn_name, info, meta)
    assert total_sg == len(POSITIVE_TASKS & expected_tasks), (
        f"{tag}: unexpected total spindle_group calls {total_sg}"
    )
    return True


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_burst.py <absolute executable tool path>")
    tool = Path(sys.argv[1]).resolve()
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise SystemExit(f"tool is not an executable file: {tool}")
    out_root = Path(os.environ["OUT"]).resolve()
    if not out_root.is_dir():
        raise SystemExit(f"OUT is not an existing directory: {out_root}")
    out_dir = out_root / "test_burst"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Combined module: 3 positives and 13 negatives coexist in one module.
    ir_main, metas_main = _build_module(CASE_SPECS)
    _invoke_tool(tool, out_dir, "combined", ir_main, CASE_SPECS, metas_main, require_bc=True)

    # 2) All-negative module: never gains spindle_group calls, never loses writes.
    neg_specs = [(key, t + 2000, False, v) for key, t, pos, v in CASE_SPECS if not pos]
    neg_ir, neg_metas = _build_module(neg_specs)
    _invoke_tool(tool, out_dir, "allneg", neg_ir, neg_specs, neg_metas, require_bc=False)

    print("test_burst: OK")


if __name__ == "__main__":
    main()
