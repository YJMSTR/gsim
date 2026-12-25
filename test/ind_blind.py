#!/usr/bin/env python3
"""Independent blind differential correctness harness for event_guard and forward.

Run by PI after strategy freeze (members only author this file, never run it):
  python3 test/ind_blind.py \
    --generator /path/to/gsim \
    --scripts /path/to/scripts/flow \
    --events /path/to/event_guard_dir \
    --forward /path/to/forward_dir \
    --out /fresh/new/dir \
    --threads 16    # or --threads 48 for same-width recheck (default 16)

Two unrelated self-authored FIRRTL families per set (small or medium), each
with two deterministic workload classes (quiet-settle/burst and churn/contention).
Native ready generation is the reference; candidate binaries patch only task
invocation sites in the generated controller while preserving every wait, token
publish, state credit and async-reset replay. Traces compare committed Q banks
(mtRegisterSrcW*), every output pin and ordered host side-effect counters each
cycle; comparison stops at the first divergent cycle. Each test process runs one
model instance with no re-init; sparse and forward run in distinct binaries.

No input seed or trace result is printed to stdout/stderr or report.json; seeds
are passed to the compiler and traces stay in PI's --out directory.
"""
import argparse
import concurrent.futures
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True


def sanitize(text):
    return re.sub(r'IND_SEED=0x[0-9a-fA-F]+ULL', 'IND_SEED=<redacted>', str(text))


def run_checked(cmd, env, timeout, log_path, redact=()):
    try:
        result = subprocess.run([str(c) for c in cmd], env=env, text=True,
                                capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f'command timed out after {timeout}s (arguments redacted)')
    shown = ' '.join('<redacted>' if any(r in str(c) for r in redact) else str(c)
                     for c in cmd)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            f'cmd: {shown}\nrc={result.returncode}\n--- stdout ---\n'
            f'{result.stdout}\n--- stderr ---\n{result.stderr}\n')
    if result.returncode:
        raise RuntimeError(f'command failed (rc={result.returncode}), log={log_path}')
    return result


def clean_env(root, workers):
    home = root / 'home'
    tmp = root / 'tmp'
    home.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('GSIM_MT_') and k != 'GSIM_THREADS'}
    env.update({
        'HOME': str(home), 'TMPDIR': str(tmp), 'LANG': 'C', 'LC_ALL': 'C',
        'GSIM_THREADS': str(workers), 'GSIM_MT_EXECUTOR': 'dense',
        'PYTHONDONTWRITEBYTECODE': '1',
    })
    return env


@contextlib.contextmanager
def candidate_module(name, script_dir):
    script_dir = Path(script_dir).resolve()
    path = script_dir / f'{name}.py'
    if not path.is_file():
        raise FileNotFoundError(f'missing candidate script: {path}')
    old_path = list(sys.path)
    sys.path.insert(0, str(script_dir))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    try:
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.path[:] = old_path
        sys.modules.pop(name, None)


def call_generate(mod, src, g, info, header, work, owner, out_gen, log_path):
    out_gen.parent.mkdir(parents=True, exist_ok=True)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), \
            contextlib.redirect_stderr(captured):
        out_gen.mkdir(parents=True, exist_ok=True)
        try:
            mod.generate(src, g, info, header, work, owner, out_gen)
        except FileExistsError as exc:
            # Some generators call out.mkdir() without exist_ok before writing anything.
            if exc.filename not in (str(out_gen), str(out_gen.resolve())):
                raise
            shutil.rmtree(out_gen)
            mod.generate(src, g, info, header, work, owner, out_gen)
        except FileNotFoundError:
            # Or generators write straight into an expected pre-existing out directory.
            out_gen.mkdir(parents=True, exist_ok=True)
            mod.generate(src, g, info, header, work, owner, out_gen)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(captured.getvalue())


def ctype(width):
    if width <= 8:
        return 'uint8_t'
    if width <= 16:
        return 'uint16_t'
    if width <= 32:
        return 'uint32_t'
    return 'uint64_t'


def u(width, value):
    value = int(value)
    assert 0 <= value < (1 << width), (width, value)
    return f'UInt<{width}>({value})'


def wadd(a, b, width):
    return f'bits(add({a}, {b}), {width - 1}, 0)'


def wsub(a, b, width):
    return f'bits(sub({a}, {b}), {width - 1}, 0)'


def wmul(a, b, width):
    return f'bits(mul({a}, {b}), {width - 1}, 0)'


def mux(c, a, b):
    return f'mux({c}, {a}, {b})'


SWITCH_TAP = ('IndSwitchTap', [('x', 32, 'in'), ('ch', 8, 'in'), ('y', 16, 'out')])


def build_crossbar_fir():
    top = 'IndCrossbar'
    L = ['FIRRTL version 3.3.0', 'circuit IndCrossbar :',
         '  extmodule IndSwitchTap :', '    input x : UInt<32>',
         '    input ch : UInt<8>', '    output y : UInt<16>',
         '    defname = IndSwitchTap', '  module IndCrossbar :',
         '    input clock : Clock', '    input reset : UInt<1>',
         '    input async_reset : AsyncReset']
    for i in range(4):
        L.append(f'    input in_valid{i} : UInt<1>')
        L.append(f'    input in_dst{i} : UInt<2>')
        L.append(f'    input in_flit{i} : UInt<32>')
        L.append(f'    input out_rdy{i} : UInt<1>')
    for i in range(4):
        L.append(f'    output out_valid{i} : UInt<1>')
        L.append(f'    output out_data{i} : UInt<32>')
        L.append(f'    output out_tag{i} : UInt<16>')
        L.append(f'    output credit{i} : UInt<4>')
        L.append(f'    output count{i} : UInt<3>')
    L.append('    output busy_mix : UInt<32>')

    # Sequential state declarations.
    for i in range(4):
        for k in range(4):
            init = ((i + 3) * 2654435761 + k * 40503) & 0xffffffff
            L.append(f'    regreset q{i}_{k} : UInt<32>, clock, reset, {u(32, init)}')
        L.append(f'    regreset wp{i} : UInt<2>, clock, reset, {u(2, 0)}')
        L.append(f'    regreset rp{i} : UInt<2>, clock, reset, {u(2, 0)}')
        L.append(f'    regreset cnt{i} : UInt<3>, clock, reset, {u(3, 0)}')
        L.append(f'    regreset wd{i} : UInt<16>, clock, async_reset, '
                 f'{u(16, 0x5500 + i * 37)}')
    for o in range(4):
        L.append(f'    regreset cr{o} : UInt<4>, clock, reset, {u(4, 8)}')
        L.append(f'    regreset rr{o} : UInt<2>, clock, reset, {u(2, 0)}')
        L.append(f'    regreset out_v{o} : UInt<1>, clock, reset, {u(1, 0)}')
        L.append(f'    regreset out_q{o} : UInt<32>, clock, reset, {u(32, 0)}')

    # Per-input FIFO head selection, push pointers and slot writes.
    for i in range(4):
        tree = (f'mux(eq(rp{i}, {u(2, 0)}), q{i}_0, '
                f'mux(eq(rp{i}, {u(2, 1)}), q{i}_1, '
                f'mux(eq(rp{i}, {u(2, 2)}), q{i}_2, q{i}_3)))')
        L.append(f'    node head{i} = {tree}')
        L.append(f'    node dst_h{i} = bits(head{i}, 31, 30)')
        L.append(f'    node push{i} = and(in_valid{i}, not(eq(cnt{i}, {u(3, 4)})))')
        for k in range(4):
            L.append(f'    when push{i} :')
            L.append(f'      when eq(wp{i}, {u(2, k)}) :')
            L.append(f'        connect q{i}_{k}, cat(in_dst{i}, bits(in_flit{i}, 29, 0))')
        L.append(f'    when push{i} :')
        L.append(f'      connect wp{i}, {wadd(f"wp{i}", u(2, 1), 2)}')

    # Crossbar requests, rotated priority grants, credits and transform cones.
    for o in range(4):
        L.append(f'    node avail{o} = or(not(out_v{o}), out_rdy{o})')
        for i in range(4):
            req = (f'and(and(and(not(eq(cnt{i}, {u(3, 0)})), '
                   f'eq(dst_h{i}, {u(2, o)})), avail{o}), '
                   f'not(eq(cr{o}, {u(4, 0)})))')
            L.append(f'    node req{o}_{i} = {req}')
        for r in range(4):
            perm = [(r + k) % 4 for k in range(4)]
            L.append(f'    node sel{o}_{r}_{perm[0]} = req{o}_{perm[0]}')
            earlier = [perm[0]]
            for p in perm[1:]:
                acc = f'req{o}_{earlier[0]}'
                for q in earlier[1:]:
                    acc = f'or({acc}, req{o}_{q})'
                L.append(f'    node sel{o}_{r}_{p} = and(not({acc}), req{o}_{p})')
                earlier.append(p)
        for i in range(4):
            gsel = (f'mux(eq(rr{o}, {u(2, 0)}), sel{o}_0_{i}, '
                    f'mux(eq(rr{o}, {u(2, 1)}), sel{o}_1_{i}, '
                    f'mux(eq(rr{o}, {u(2, 2)}), sel{o}_2_{i}, sel{o}_3_{i})))')
            L.append(f'    node grant{o}_{i} = {gsel}')
        L.append(f'    node has_g{o} = or(or(grant{o}_0, grant{o}_1), '
                 f'or(grant{o}_2, grant{o}_3))')
        L.append(f'    node fire{o} = and(out_v{o}, out_rdy{o})')
        dec_wrap = mux(f'gt(cr{o}, {u(4, 0)})', wsub(f'cr{o}', u(4, 1), 4), f'cr{o}')
        inc_wrap = mux(f'lt(cr{o}, {u(4, 15)})', wadd(f'cr{o}', u(4, 1), 4), f'cr{o}')
        cn = (f'mux(and(has_g{o}, not(fire{o})), {dec_wrap}, '
              f'mux(fire{o}, {inc_wrap}, cr{o}))')
        L.append(f'    node cr_next{o} = {cn}')
        L.append(f'    connect cr{o}, cr_next{o}')
        gidx = (f'mux(grant{o}_0, {u(2, 0)}, mux(grant{o}_1, {u(2, 1)}, '
                f'mux(grant{o}_2, {u(2, 2)}, {u(2, 3)})))')
        L.append(f'    node gidx{o} = {gidx}')
        L.append(f'    when has_g{o} :')
        L.append(f'      connect rr{o}, {wadd(f"gidx{o}", u(2, 1), 2)}')
        L.append(f'    node raw{o} = mux(grant{o}_0, head0, mux(grant{o}_1, head1, '
                 f'mux(grant{o}_2, head2, head3)))')
        salt = 0x9e3779b9 ^ (o * 0x01010101)
        ma = wadd(f'xor(raw{o}, {u(32, salt)})', u(32, 0x7f4a7c15 + o), 32)
        L.append(f'    node ma{o} = {ma}')
        L.append(f'    node mb{o} = {wmul(f"ma{o}", u(32, 2654435761 + o * 97), 32)}')
        L.append(f'    node rot{o} = cat(bits(mb{o}, 23, 0), bits(mb{o}, 31, 24))')
        L.append(f'    node mc{o} = xor(rot{o}, cat({u(28, o + 1)}, cr{o}))')
        L.append(f'    node tx{o} = {wadd(f"mc{o}", u(32, o * 17 + 3), 32)}')
        L.append(f'    when avail{o} :')
        L.append(f'      connect out_v{o}, has_g{o}')
        L.append(f'      when has_g{o} :')
        L.append(f'        connect out_q{o}, tx{o}')
        L.append(f'    connect out_valid{o}, out_v{o}')
        L.append(f'    connect out_data{o}, out_q{o}')
        L.append(f'    connect credit{o}, cr{o}')
        L.append(f'    inst tap{o} of IndSwitchTap')
        L.append(f'    connect tap{o}.x, tx{o}')
        L.append(f'    connect tap{o}.ch, cat(cr{o}, {u(4, o * 3 + 1)})')
        L.append(f'    connect out_tag{o}, tap{o}.y')

    # Pop pointers, occupancy counters, async watchdogs and observability fold.
    for i in range(4):
        L.append(f'    node pop{i} = or(or(grant0_{i}, grant1_{i}), '
                 f'or(grant2_{i}, grant3_{i}))')
        L.append(f'    when pop{i} :')
        L.append(f'      connect rp{i}, {wadd(f"rp{i}", u(2, 1), 2)}')
        inc_c = wadd(f'cnt{i}', u(3, 1), 3)
        dec_c = wsub(f'cnt{i}', u(3, 1), 3)
        cn = (f'mux(and(push{i}, not(pop{i})), {inc_c}, '
              f'mux(and(pop{i}, not(push{i})), {dec_c}, cnt{i}))')
        L.append(f'    node cnt_next{i} = {cn}')
        L.append(f'    connect cnt{i}, cnt_next{i}')
        L.append(f'    connect count{i}, cnt{i}')
        L.append(f'    connect wd{i}, {wadd(f"wd{i}", f"bits(in_flit{i}, 15, 0)", 16)}')
    L.append('    node bm0 = xor(cat(wd0, wd1), cat(wd2, wd3))')
    L.append('    node bm1 = xor(tx0, xor(tx1, xor(tx2, tx3)))')
    L.append('    connect busy_mix, xor(bm0, bm1)')
    return top, '\n'.join(L) + '\n', [SWITCH_TAP]


PEAK_TAP = ('IndPeakTap', [('x', 16, 'in'), ('tag', 8, 'in'), ('y', 16, 'out')])


def rotl32(expr, r):
    return f'cat(bits({expr}, {31 - r}, 0), bits({expr}, 31, {32 - r}))'


def build_dsp_fir():
    top = 'IndSpectralArray'
    L = ['FIRRTL version 3.3.0', 'circuit IndSpectralArray :',
         '  extmodule IndPeakTap :', '    input x : UInt<16>',
         '    input tag : UInt<8>', '    output y : UInt<16>',
         '    defname = IndPeakTap', '  module IndSpectralArray :',
         '    input clock : Clock', '    input reset : UInt<1>',
         '    input async_reset : AsyncReset']
    for i in range(8):
        L.append(f'    input s{i} : UInt<16>')
    L += ['    input en_mask : UInt<8>', '    input mode : UInt<3>',
          '    input gain_in : UInt<12>', '    input thr : UInt<16>',
          '    input agc_hold : UInt<1>']
    for i in range(8):
        L.append(f'    output y{i} : UInt<32>')
    for j in range(4):
        L.append(f'    output beam{j} : UInt<32>')
    L += ['    output peak_idx : UInt<3>', '    output peak_mag : UInt<32>',
          '    output agc_gain : UInt<16>', '    output fold : UInt<32>']
    for k in range(4):
        L.append(f'    output tap_y{k} : UInt<16>')

    for i in range(8):
        for k in range(4):
            L.append(f'    regreset d{i}_{k} : UInt<16>, clock, reset, '
                     f'{u(16, 100 + i * 13 + k * 7)}')
        L.append(f'    regreset phase{i} : UInt<32>, clock, reset, '
                 f'{u(32, 0x1234567 + i * 0x1111)}')
        L.append(f'    regreset yq{i} : UInt<32>, clock, reset, {u(32, 0)}')
    L.append(f'    regreset agc_q : UInt<16>, clock, reset, {u(16, 4096)}')
    L.append(f'    regreset amon : UInt<32>, clock, async_reset, '
             f'{u(32, 0xdeadbeef)}')

    coeffs = (111, 251, 409, 613)
    for i in range(8):
        en = f'bits(en_mask, {i}, {i})'
        L.append(f'    node en{i} = {en}')
        step = f'cat(gain_in, {u(20, 0x54321 + i * 7919)})'
        L.append(f'    node ph_step{i} = {step}')
        ph_next = mux(f'eq(mode, {u(3, 0)})', f'phase{i}',
                      wadd(f'phase{i}', f'ph_step{i}', 32))
        L.append(f'    connect phase{i}, {ph_next}')
        L.append(f'    when en{i} :')
        L.append(f'      connect d{i}_0, s{i}')
        L.append(f'      connect d{i}_1, d{i}_0')
        L.append(f'      connect d{i}_2, d{i}_1')
        L.append(f'      connect d{i}_3, d{i}_2')
        for k in range(4):
            L.append(f'    node p{i}_{k} = mul(d{i}_{k}, {u(16, coeffs[k] + i * 3)})')
        L.append(f'    node a0_{i} = add(p{i}_0, p{i}_1)')
        L.append(f'    node a1_{i} = add(p{i}_2, p{i}_3)')
        L.append(f'    node sum{i} = bits(add(a0_{i}, a1_{i}), 31, 0)')
        L.append(f'    node gn{i} = cat({u(4, 0)}, bits(mul(d{i}_0, gain_in), 27, 0))')
        L.append(f'    node fir{i} = xor(sum{i}, xor(gn{i}, phase{i}))')
        L.append(f'    when en{i} :')
        L.append(f'      connect yq{i}, fir{i}')
        L.append(f'    connect y{i}, yq{i}')
        L.append(f'    node b0_{i} = xor(yq{i}, phase{i})')
        L.append(f'    node mag{i} = bits(yq{i}, 30, 15)')

    # Three butterfly stages over 8 lanes with distinct rotations.
    prev = [f'b0_{i}' for i in range(8)]
    for st, (stride, rot) in enumerate(((4, 5), (2, 11), (1, 17))):
        cur = [None] * 8
        for base in range(0, 8, 2 * stride):
            for k in range(stride):
                a = prev[base + k]
                b = prev[base + k + stride]
                iu = base + k
                iv = base + k + stride
                L.append(f'    node u{st}_{iu} = {wadd(a, b, 32)}')
                L.append(f'    node v{st}_{iv} = xor({a}, {rotl32(b, rot)})')
                cur[iu] = f'u{st}_{iu}'
                cur[iv] = f'v{st}_{iv}'
        prev = cur
    for j in range(4):
        L.append(f'    node beam_w{j} = {wadd(prev[j], f"cat(agc_q, {u(16, j + 1)})", 32)}')
        L.append(f'    connect beam{j}, beam_w{j}')

    # Pairwise max/magnitude-index reduction tree (16-bit magnitude, 3-bit index).
    mags = [f'mag{i}' for i in range(8)]
    idxs = [u(3, i) for i in range(8)]
    depth = 0
    while len(mags) > 1:
        nm, ni = [], []
        for j in range(0, len(mags), 2):
            ma, mb = mags[j], mags[j + 1]
            ia, ib = idxs[j], idxs[j + 1]
            gt = f'pg{depth}_{j}'
            L.append(f'    node {gt} = gt({ma}, {mb})')
            L.append(f'    node pm{depth}_{j} = mux({gt}, {ma}, {mb})')
            L.append(f'    node pi{depth}_{j} = mux({gt}, {ia}, {ib})')
            nm.append(f'pm{depth}_{j}')
            ni.append(f'pi{depth}_{j}')
        mags, idxs = nm, ni
        depth += 1
    peak_m, peak_i = mags[0], idxs[0]

    over = f'gt({peak_m}, thr)'
    dec = mux(f'gt(agc_q, {u(16, 64)})', wsub('agc_q', u(16, 4), 16), 'agc_q')
    inc = mux(f'lt(agc_q, {u(16, 60000)})', wadd('agc_q', u(16, 2), 16), 'agc_q')
    L.append(f'    node agc_next = mux({over}, {dec}, {inc})')
    L.append('    when not(agc_hold) :')
    L.append('      connect agc_q, agc_next')
    L.append('    connect agc_gain, agc_q')
    L.append(f'    connect peak_idx, {peak_i}')
    L.append(f'    connect peak_mag, cat({peak_m}, bits({prev[7]}, 15, 0))')
    L.append('    connect amon, xor(amon, phase3)')

    for k in range(4):
        L.append(f'    inst ptap{k} of IndPeakTap')
        L.append(f'    connect ptap{k}.x, xor(mag{2 * k}, bits(thr, 15, 0))')
        L.append(f'    connect ptap{k}.tag, cat({peak_i}, {u(5, k * 7 + 3)})')
        L.append(f'    connect tap_y{k}, ptap{k}.y')
    L.append('    node ft0 = xor(cat(tap_y0, tap_y1), cat(tap_y2, tap_y3))')
    L.append(f'    node fold_a = xor(cat(agc_q, {peak_m}), '
             f'cat({peak_i}, {u(29, 0)}))')
    L.append('    connect fold, xor(fold_a, xor(amon, ft0))')
    return top, '\n'.join(L) + '\n', [PEAK_TAP]


def render_taps_cpp(taps):
    lines = [
        'std::atomic<unsigned long long> ind_host_calls{0};',
        'std::atomic<unsigned long long> ind_host_acc{0xcbf29ce484222325ULL};',
    ]
    for func, ports in taps:
        params = []
        for idx, (_name, w, direction) in enumerate(ports):
            params.append(f'{ctype(w)}{"& r" if direction == "out" else " p"}{idx}')
        lines.append(f'void {func}({", ".join(params)}) {{')
        lines.append('  unsigned long long seq = ind_host_calls.fetch_add('
                     '1, std::memory_order_relaxed);')
        lines.append('  unsigned long long v = 0x243f6a8885a308d3ULL;')
        for idx, (_n, _w, d) in enumerate(ports):
            if d == 'in':
                lines.append(f'  v = (v ^ (static_cast<unsigned long long>(p{idx}) * '
                             f'(0x9e3779b97f4a7c15ULL + {idx}ULL))) * 0x100000001b3ULL;')
        lines.append('  unsigned long long term = (v ^ (seq * 0xbf58476d1ce4e5b9ULL)) '
                     '* 0x94d049bb133111ebULL;')
        lines.append('  term ^= term >> 29;')
        lines.append('  ind_host_acc.fetch_add(term, std::memory_order_relaxed);')
        for idx, (_n, w, d) in enumerate(ports):
            if d == 'out':
                sh = 7 + (idx % 5)
                lines.append(f'  r{idx} = static_cast<{ctype(w)}>('
                             f'(term >> {sh}) ^ (term >> {sh + 13}));')
        lines.append('}')
    return '\n'.join(lines) + '\n'


def state_fold_cpp(header_bytes):
    text = header_bytes.decode('utf-8', 'replace')
    banks = re.findall(r'struct MtRegisterBlockW(\d+) \{\n(.*?)\n\};',
                       text, re.S)
    out = []
    for bank_id, body in banks:
        for m in re.finditer(r'^\s*[a-zA-Z0-9_() ]+?\s+([\w$]+)((?:\[\d+\])*)\s*; // width =',
                             body, re.M):
            name, dims_raw = m.group(1), m.group(2)
            dims = [int(x) for x in re.findall(r'\d+', dims_raw)]
            base = f'dut.mtRegisterSrcW{bank_id}.{name}'
            if not dims:
                out.append(f'    ind_fold_one(h, static_cast<unsigned long long>({base}));')
            else:
                idx_names = [f'ind_k{d}' for d in range(len(dims))]
                access = base + ''.join(f'[{k}]' for k in idx_names)
                for level, (iv, bound) in enumerate(zip(idx_names, dims)):
                    pad = '    ' + '  ' * level
                    out.append(f'{pad}for (int {iv} = 0; {iv} < {bound}; ++{iv}) {{')
                pad_end = '    ' + '  ' * len(dims)
                out.append(f'{pad_end}ind_fold_one(h, static_cast<unsigned long long>({access}));')
                for level in reversed(range(len(dims))):
                    out.append('    ' + '  ' * level + '}')
    if not out:
        raise ValueError('no mtRegisterSrcW bank fields found in generated header')
    return '\n'.join(out) + '\n'


def output_getters_cpp(header_bytes):
    text = header_bytes.decode('utf-8', 'replace')
    names = re.findall(r'^[a-zA-Z0-9_()]+\s+get_([\w$]+)\(\);', text, re.M)
    if not names:
        raise ValueError('no output getters found in generated header')
    return '\n'.join(
        f'    std::printf(" %llu", static_cast<unsigned long long>(dut.get_{n}()));'
        for n in names) + '\n'


def crossbar_stim_cpp(model_cls):
    common = r'''
static inline uint64_t ind_step_prng(uint64_t& s) {
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545f4914f6cdd1dULL;
}
'''
    c0 = r'''
static void drive_class0(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0xd1b54a32d192ed03ULL;
  static uint32_t fl0 = 0x11223344u, fl1 = 0x55667788u, fl2 = 0x99aabbccu, fl3 = 0xddeeff00u;
  static unsigned d0 = 1, d1 = 2, d2 = 3, d3 = 0;
  unsigned phase = cycle % 48u;
  bool quiet = phase < 26u;
  bool rst = (cycle < 4u) || (cycle % 173u == 0u);
  bool arst = (cycle == 419u || cycle == 420u || cycle == 811u);
  unsigned v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  unsigned r0 = 1, r1 = 1, r2 = 1, r3 = 1;
  if (!quiet) {
    uint64_t z = ind_step_prng(rs);
    unsigned hot = (cycle / 16u) % 4u;
    v0 = ((z >> 0) & 7u) != 0u;
    v1 = ((z >> 3) & 7u) != 0u;
    v2 = ((z >> 6) & 7u) != 0u;
    v3 = ((z >> 9) & 7u) != 0u;
    d0 = (phase >= 34u) ? hot : ((z >> 12) & 3u);
    d1 = (phase >= 34u) ? hot : ((z >> 14) & 3u);
    d2 = (z >> 16) & 3u;
    d3 = (z >> 18) & 3u;
    fl0 = static_cast<uint32_t>(z * 0x9e3779b97f4a7c15ULL);
    fl1 = static_cast<uint32_t>(z ^ (z >> 23));
    fl2 = static_cast<uint32_t>((z >> 11) + cycle * 2654435761u);
    fl3 = static_cast<uint32_t>((z * 6364136223846793005ULL) >> 17);
    r0 = ((z >> 24) & 3u) != 0u;
    r1 = ((z >> 26) & 3u) != 0u;
    r2 = (cycle % 7u) != 0u;
    r3 = ((cycle + 3u) % 5u) != 0u;
  }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst); dut.set_async_reset(arst);
  dut.set_in_valid0(v0); dut.set_in_valid1(v1); dut.set_in_valid2(v2); dut.set_in_valid3(v3);
  dut.set_in_dst0(d0); dut.set_in_dst1(d1); dut.set_in_dst2(d2); dut.set_in_dst3(d3);
  dut.set_in_flit0(fl0); dut.set_in_flit1(fl1); dut.set_in_flit2(fl2); dut.set_in_flit3(fl3);
  dut.set_out_rdy0(r0); dut.set_out_rdy1(r1); dut.set_out_rdy2(r2); dut.set_out_rdy3(r3);
  dut.set_in_flit0(static_cast<uint32_t>(fl0 ^ 0xa5a5a5a5u));
  dut.set_in_flit0(fl0);
}
'''
    c1 = r'''
static void drive_class1(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0x632be5ab1d4e2f77ULL;
  static uint32_t fl0 = 0x01020304u, fl1 = 0x11213141u, fl2 = 0x21222324u, fl3 = 0x31323334u;
  static unsigned d0 = 0, d1 = 0, d2 = 1, d3 = 1;
  unsigned phase = cycle % 64u;
  bool quiet = phase < 10u;
  bool rst = (cycle < 3u) || (cycle % 251u == 128u);
  bool arst = (cycle % 67u == 31u);
  unsigned v0, v1, v2, v3, r0, r1, r2, r3;
  if (!quiet) {
    uint64_t z = ind_step_prng(rs);
    unsigned hot = (cycle / 7u) % 4u;
    v0 = ((z >> 0) & 15u) < 13u;
    v1 = ((z >> 4) & 15u) < 14u;
    v2 = ((z >> 8) & 15u) < 13u;
    v3 = ((z >> 12) & 15u) < 14u;
    d0 = hot; d1 = ((z >> 16) & 3u); d2 = hot; d3 = ((z >> 18) & 3u);
    if ((cycle % 11u) < 3u) { d0 = d1 = d2 = d3 = 2u; }
    fl0 = static_cast<uint32_t>(z ^ (cycle * 0x9e3779b9u));
    fl1 = static_cast<uint32_t>((z >> 29) + cycle * 40503u);
    fl2 = static_cast<uint32_t>(z * 0x85ebca6bu);
    fl3 = static_cast<uint32_t>((z >> 7) ^ (cycle * 0xc2b2ae35u));
    r0 = ((z >> 30) & 1u); r1 = ((z >> 31) & 1u);
    r2 = (cycle % 3u != 0u); r3 = (cycle % 4u != 1u);
  } else {
    v0 = v1 = v2 = v3 = 0u;
    r0 = r1 = r2 = r3 = 1u;
  }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst); dut.set_async_reset(arst);
  dut.set_in_valid0(v0); dut.set_in_valid1(v1); dut.set_in_valid2(v2); dut.set_in_valid3(v3);
  dut.set_in_dst0(d0); dut.set_in_dst1(d1); dut.set_in_dst2(d2); dut.set_in_dst3(d3);
  dut.set_in_flit0(fl0); dut.set_in_flit1(fl1); dut.set_in_flit2(fl2); dut.set_in_flit3(fl3);
  dut.set_out_rdy0(r0); dut.set_out_rdy1(r1); dut.set_out_rdy2(r2); dut.set_out_rdy3(r3);
}
'''
    return common + c0.replace('MODEL', model_cls) + c1.replace('MODEL', model_cls)


def dsp_stim_cpp(model_cls):
    c0 = r'''
static void drive_class0(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0x517cc1b727220a95ULL;
  static uint32_t s[8] = {11, 37, 71, 113, 149, 197, 241, 307};
  static unsigned enm = 0xff, mode = 2, gain = 0x345, thr = 0x1800, hold = 1;
  unsigned ph = cycle % 56u;
  bool quiet = ph < 34u;
  bool rst = (cycle < 4u) || (cycle % 197u == 0u);
  bool arst = (cycle == 333u || cycle == 712u);
  if (!quiet) {
    uint64_t z = ind_step_prng(rs);
    unsigned step_idx = (cycle / 22u) % 3u;
    enm = (step_idx == 0u) ? 0xffu : (step_idx == 1u ? (1u << ((cycle / 3u) % 8u)) : 0x5au);
    mode = 1u + static_cast<unsigned>((z >> 8) % 7u);
    gain = static_cast<unsigned>((gain + 37u + (z & 31u)) & 0xfffu);
    hold = ((cycle / 9u) % 3u == 0u) ? 0u : 1u;
    for (unsigned i = 0; i < 8u; ++i)
      s[i] = (s[i] + (i * 53u + 29u) + static_cast<unsigned>((z >> (i * 3u)) & 15u)) & 0xffffu;
    thr = static_cast<unsigned>((thr + 97u + (z & 0x3fu)) & 0xffffu);
    if ((cycle % 44u) < 6u) thr = 0x0200u;
  }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst); dut.set_async_reset(arst);
  dut.set_s0(s[0]); dut.set_s1(s[1]); dut.set_s2(s[2]); dut.set_s3(s[3]);
  dut.set_s4(s[4]); dut.set_s5(s[5]); dut.set_s6(s[6]); dut.set_s7(s[7]);
  dut.set_en_mask(enm); dut.set_mode(mode); dut.set_gain_in(gain);
  dut.set_thr(thr); dut.set_agc_hold(hold);
  dut.set_gain_in(static_cast<uint32_t>(gain ^ 0x5a5u));
  dut.set_gain_in(gain);
}
'''
    c1 = r'''
static void drive_class1(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0x94d049bb133111ebULL;
  static uint32_t s[8] = {0x1234, 0x2345, 0x3456, 0x4567, 0x5678, 0x6789, 0x789a, 0x89ab};
  static unsigned enm = 0xa5, mode = 3, gain = 0x777, thr = 0x4000, hold = 0;
  unsigned ph = cycle % 64u;
  bool quiet = ph < 10u;
  bool rst = (cycle < 3u) || (cycle % 163u == 77u);
  bool arst = (cycle % 59u == 22u);
  if (!quiet) {
    uint64_t z = ind_step_prng(rs);
    enm = static_cast<unsigned>((z >> 5) & 0xffu);
    mode = 1u + static_cast<unsigned>((z >> 13) % 7u);
    gain = static_cast<unsigned>((cycle * 173u + (z & 0x3ffu)) & 0xfffu);
    thr = ((cycle / 5u) % 2u == 0u) ? 0x0100u : 0xf000u;
    hold = ((z >> 21) & 7u) == 0u ? 1u : 0u;
    for (unsigned i = 0; i < 8u; ++i)
      s[i] = static_cast<uint32_t>((z >> ((i * 7u) & 31u)) ^
                                   (cycle * (977u + i * 131u))) & 0xffffu;
  } else {
    enm = 0u; mode = 0u; hold = 1u;
  }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst); dut.set_async_reset(arst);
  dut.set_s0(s[0]); dut.set_s1(s[1]); dut.set_s2(s[2]); dut.set_s3(s[3]);
  dut.set_s4(s[4]); dut.set_s5(s[5]); dut.set_s6(s[6]); dut.set_s7(s[7]);
  dut.set_en_mask(enm); dut.set_mode(mode); dut.set_gain_in(gain);
  dut.set_thr(thr); dut.set_agc_hold(hold);
}
'''
    return ind_prng_only() + c0.replace('MODEL', model_cls) + c1.replace('MODEL', model_cls)


def ind_prng_only():
    return r'''
static inline uint64_t ind_step_prng(uint64_t& s) {
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545f4914f6cdd1dULL;
}
'''


def render_main(kind, top, header_bytes, taps, cycles, stimulus):
    model_cls = 'S' + top
    parts = [
        f'#include "{top}.h"',
        '#include <atomic>', '#include <cstdint>', '#include <cstdio>',
        '#include <cstdlib>',
        '#ifndef IND_SEED', '#define IND_SEED 1ULL', '#endif',
        'static const uint64_t kSeed = IND_SEED;',
        'static inline void ind_fold_one(unsigned long long& h, unsigned long long v) {',
        '  h = (h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2))) * 0x100000001b3ULL;',
        '}',
        render_taps_cpp(taps),
    ]
    if kind == 'event':
        parts.append(
            'extern std::atomic<unsigned long long> ind_ev_calls, ind_ev_skips;\n')
    elif kind == 'forward':
        parts.append(
            'extern std::atomic<unsigned long long> ind_fwd_hit_calls, ind_fwd_hit_true,\n'
            '    ind_fwd_issue_calls, ind_fwd_issue_true;\n')
    parts.append(stimulus(model_cls))
    dispatch = 'if (klass == 0) drive_class0(cycle, dut); else drive_class1(cycle, dut);'
    fold = state_fold_cpp(header_bytes)
    gets = output_getters_cpp(header_bytes)
    parts.append(f'''
int main(int argc, char** argv) {{
  unsigned klass = argc > 1 ? static_cast<unsigned>(std::strtoul(argv[1], nullptr, 10)) : 0u;
  {model_cls} dut;
  for (unsigned cycle = 0; cycle < {int(cycles)}u; ++cycle) {{
    {dispatch}
    dut.step();
    unsigned long long h = 0xcbf29ce484222325ULL;
{fold}
    std::printf("%u %016llx %llu %016llx", cycle, h,
                static_cast<unsigned long long>(ind_host_calls.load()),
                static_cast<unsigned long long>(ind_host_acc.load()));
{gets}
    std::printf("\\n");
  }}
  std::fflush(stdout);
''')
    if kind == 'event':
        parts.append('  std::fprintf(stderr, "ev_calls=%llu ev_skips=%llu\\n", '
                     'ind_ev_calls.load(), ind_ev_skips.load());\n')
    elif kind == 'forward':
        parts.append('  std::fprintf(stderr, "fwd_hit_calls=%llu fwd_hit_true=%llu '
                     'fwd_issue_calls=%llu fwd_issue_true=%llu\\n", '
                     'ind_fwd_hit_calls.load(), ind_fwd_hit_true.load(), '
                     'ind_fwd_issue_calls.load(), ind_fwd_issue_true.load());\n')
    parts.append('  return 0;\n}\n')
    return '\n'.join(parts)


class BlindFailure(RuntimeError):
    pass


def func_span(code, needle):
    start = code.index(needle)
    brace = code.index('{', start)
    end = code.index('\n}\n', brace) + 3
    return start, end


def splice_func(code, needle, fn):
    s, e = func_span(code, needle)
    return code[:s] + fn(code[s:e]) + code[e:]


def insert_after_includes(code, model_cls, preamble):
    first_fn = code.index('void ' + model_cls + '::')
    incs = list(re.finditer(r'(?m)^#include[^\n]*\n', code[:first_fn]))
    pos = incs[-1].end() if incs else 0
    return code[:pos] + '\n' + preamble + '\n' + code[pos:]


def patch_event_controller(code, model_cls, n_tasks):
    preamble = (
        '#include <atomic>\n#include <cstdint>\n'
        f'using Model = {model_cls};\n'
        'using U = uint64_t;\nusing Fn = void(Model::*)();\n'
        'std::atomic<unsigned long long> ind_ev_calls{0};\n'
        'std::atomic<unsigned long long> ind_ev_skips{0};\n'
        '#include "event.inc"\n'
        'static inline bool ind_ev_skip(Model* m, unsigned t) {\n'
        '  ind_ev_calls.fetch_add(1, std::memory_order_relaxed);\n'
        '  bool r = ::eventguard::skip(m, t);\n'
        '  if (r) ind_ev_skips.fetch_add(1, std::memory_order_relaxed);\n'
        '  return r;\n'
        '}\n')
    code = insert_after_includes(code, model_cls, preamble)

    def patch_worker(span):
        found = [int(x) for x in re.findall(r'\bmtTask(\d+)\(\);', span)]
        if sorted(found) != list(range(n_tasks)):
            raise BlindFailure(
                f'mtRunWorker task coverage mismatch: expected {n_tasks} tasks, '
                f'found {len(found)}')
        return re.sub(
            r'\bmtTask(\d+)\(\);',
            lambda m: f'if (!ind_ev_skip(this, {m.group(1)}u)) mtTask{m.group(1)}();',
            span)

    code = splice_func(code, f'void {model_cls}::mtRunWorker(', patch_worker)

    def patch_tail(span):
        target = '(this->*entry.fn)();'
        if span.count(target) != 1:
            raise BlindFailure('unexpected mtRunLookaheadTail runTask body')
        return span.replace(target,
                            'if (!ind_ev_skip(this, entry.taskId)) (this->*entry.fn)();')

    return splice_func(code, f'void {model_cls}::mtRunLookaheadTail(', patch_tail)


def validate_forward_json(gen_dir, n_tasks):
    path = gen_dir / 'forward.json'
    if not path.is_file():
        raise BlindFailure(f'forward.json not produced in {gen_dir}')
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get('targets'), list):
        raise BlindFailure('forward.json must contain a targets list')
    ids = set()
    for entry in data['targets']:
        if (not isinstance(entry, dict) or
                not isinstance(entry.get('id'), int) or isinstance(entry.get('id'), bool) or
                not isinstance(entry.get('after'), list) or
                any(not isinstance(a, int) or isinstance(a, bool) for a in entry['after'])):
            raise BlindFailure('malformed entry in forward.json targets')
        if not 0 <= entry['id'] < n_tasks or any(not 0 <= a < n_tasks for a in entry['after']):
            raise BlindFailure('forward.json target or after id out of range')
        ids.add(entry['id'])
    return sorted(ids)


def patch_forward_controller(code, model_cls, n_tasks, target_ids):
    tset = set(target_ids)
    table = ', '.join('true' if i in tset else 'false' for i in range(n_tasks))
    preamble = (
        '#include <atomic>\n#include <cstdint>\n'
        f'using Model = {model_cls};\n'
        'using U = uint64_t;\nusing Fn = void(Model::*)();\n'
        'std::atomic<unsigned long long> ind_fwd_hit_calls{0};\n'
        'std::atomic<unsigned long long> ind_fwd_hit_true{0};\n'
        'std::atomic<unsigned long long> ind_fwd_issue_calls{0};\n'
        'std::atomic<unsigned long long> ind_fwd_issue_true{0};\n'
        '#include "forward.inc"\n'
        f'static const bool ind_fwd_target_table[{max(1, n_tasks)}] = {{{table or "false"}}};\n'
        'static inline bool ind_fwd_hit(Model* m, unsigned t) {\n'
        '  ind_fwd_hit_calls.fetch_add(1, std::memory_order_relaxed);\n'
        '  bool r = ::forward::hit(m, t);\n'
        '  if (r) ind_fwd_hit_true.fetch_add(1, std::memory_order_relaxed);\n'
        '  return r;\n'
        '}\n'
        'static inline bool ind_fwd_hit_target(Model* m, unsigned t) {\n'
        f'  return t < {n_tasks}u && ind_fwd_target_table[t] && ind_fwd_hit(m, t);\n'
        '}\n'
        'static inline bool ind_fwd_issue(Model* m, unsigned t) {\n'
        '  ind_fwd_issue_calls.fetch_add(1, std::memory_order_relaxed);\n'
        '  bool r = ::forward::issue(m, t);\n'
        '  if (r) ind_fwd_issue_true.fetch_add(1, std::memory_order_relaxed);\n'
        '  return r;\n'
        '}\n')
    code = insert_after_includes(code, model_cls, preamble)

    def patch_worker(span):
        for tid in target_ids:
            pat = re.compile(r'\bmtTask' + str(tid) + r'\(\);')
            if len(pat.findall(span)) != 1:
                raise BlindFailure(f'expected one slot for target task {tid} in mtRunWorker')
            span = pat.sub(lambda _m, t=tid: f'if (!ind_fwd_hit(this, {t}u)) mtTask{t}();',
                           span)
        return span

    code = splice_func(code, f'void {model_cls}::mtRunWorker(', patch_worker)

    def patch_tail(span):
        target = '(this->*entry.fn)();'
        if span.count(target) != 1:
            raise BlindFailure('unexpected mtRunLookaheadTail runTask body')
        return span.replace(
            target,
            'if (!ind_fwd_hit_target(this, entry.taskId)) (this->*entry.fn)();')

    code = splice_func(code, f'void {model_cls}::mtRunLookaheadTail(', patch_tail)
    if not target_ids:
        return code

    def patch_step(span):
        anchor = '\n  ++cycles;\n'
        if span.count(anchor) != 1:
            raise BlindFailure('expected single cycle increment in stepMt')
        lines = ['  if (!this->mtAnyAsyncResetAsserted()) {\n']
        for tid in target_ids:
            lines.append(f'    (void)ind_fwd_issue(this, {tid}u);\n')
        lines.append('  }\n')
        block = ''.join(lines)
        pos = span.index(anchor) + 1
        return span[:pos] + block + span[pos:]

    return splice_func(code, f'void {model_cls}::stepMt(', patch_step)


def copy_native(native, dst):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(native, dst)


def compile_binary(cxx, model_dir, cpp_names, main_cpp, exe, env, seed, extra_inc=None,
                   log_path=None):
    cmd = [str(cxx), '-std=c++17', '-O1', '-Wno-parentheses-equality',
           '-Wno-unused-variable', f'-DIND_SEED=0x{seed & ((1 << 64) - 1):x}ULL',
           '-I' + str(model_dir)]
    if extra_inc is not None:
        cmd.append('-I' + str(extra_inc))
    cmd.extend(str(model_dir / name) for name in cpp_names)
    cmd.extend([str(main_cpp), '-pthread', '-o', str(exe)])
    run_checked(cmd, env, timeout=600, log_path=log_path, redact=('IND_SEED=',))


def compare_traces(base_text, cand_text, label, diag_path, expected_cycles):
    base_lines = base_text.splitlines()
    cand_lines = cand_text.splitlines()
    if len(base_lines) != expected_cycles:
        raise BlindFailure(f'{label}: baseline produced {len(base_lines)} lines, '
                           f'expected {expected_cycles}')
    n = min(len(base_lines), len(cand_lines))
    diff = next((i for i in range(n) if base_lines[i] != cand_lines[i]), None)
    if diff is None and len(base_lines) != len(cand_lines):
        diff = n
    if diff is not None:
        lo, hi = max(0, diff - 1), min(len(base_lines), diff + 2)
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(
            f'label: {label}\nfirst_divergent_index: {diff}\n'
            f'base_lines: {len(base_lines)} cand_lines: {len(cand_lines)}\n' +
            '\n'.join(f'[{j}] base: {base_lines[j]}\n    cand: '
                      f'{cand_lines[j] if j < len(cand_lines) else "<missing>"}'
                      for j in range(lo, hi)) + '\n')
        raise BlindFailure(f'{label}: first divergence at cycle index {diff} '
                           f'(details in {diag_path})')
    payload_distinct = len({tuple(line.split()[1:]) for line in base_lines})
    if payload_distinct < min(64, expected_cycles // 8):
        raise BlindFailure(f'{label}: baseline trace degenerate '
                           f'({payload_distinct} distinct payloads)')


def parse_counters(text):
    return {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', text)}


def run_binary(exe, klass, env, trace_path, err_path, timeout=120):
    try:
        result = subprocess.run([str(exe), str(klass)], env=env, text=True,
                                capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise BlindFailure(f'process {exe.name} class {klass} timed out after {timeout}s')
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(result.stdout)
    err_path.write_text(result.stderr)
    if result.returncode != 0:
        raise BlindFailure(f'process {exe.name} class {klass} exited with '
                           f'rc={result.returncode} (log: {err_path})')
    return result.stdout, result.stderr


def build_family_plan(holdout):
    if holdout == 'queue':
        import ind_queue
        return [('IndQueue', ind_queue.build, ind_queue.stimulus)]
    if holdout == 'vision':
        import ind_vision
        return [('IndVision', ind_vision.build, ind_vision.stimulus)]
    return [('IndCrossbar', build_crossbar_fir, crossbar_stim_cpp),
            ('IndSpectralArray', build_dsp_fir, dsp_stim_cpp)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generator', required=True, type=Path,
                   help='gsim executable generating native ready models')
    p.add_argument('--scripts', required=True, type=Path,
                   help='BASE_FLOW scripts/flow directory (graph.py, resources.py)')
    p.add_argument('--events', required=True, type=Path,
                   help='directory containing event_guard.py')
    p.add_argument('--forward', required=True, type=Path,
                   help='directory containing forward.py')
    p.add_argument('--out', required=True, type=Path,
                   help='NEW output directory (must not already exist)')
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--holdout', choices=('small', 'queue', 'vision'), default='small')
    p.add_argument('--synchronous', action='store_true',
                   help='Also test without asynchronous replay, which disables sparse eligibility.')
    p.add_argument('--lookahead', type=int, default=12, help='ready lookahead window')
    p.add_argument('--target-tasks', type=int, default=192)
    p.add_argument('--cycles', type=int, default=768)
    p.add_argument('--jobs', type=int, default=2, help='parallel model compilations')
    p.add_argument('--seed', type=lambda s: int(s, 0), default=0x6a09e667f3bcc909)
    p.add_argument('--cxx', default='clang++')
    return p.parse_args()


def run_all(args, out, report):
    scripts_dir = args.scripts.resolve()
    sys.path.insert(0, str(scripts_dir))
    from graph import extract, durations  # noqa: E402
    from resources import scan  # noqa: E402

    threads = args.threads
    inactive = []
    if not 2 <= threads <= 64:
        raise BlindFailure(f'--threads must be in 2..64 for ready graph.extract, '
                           f'got {threads}')
    env = clean_env(out / '_env', threads)
    generator = args.generator.resolve()
    if not generator.is_file() and shutil.which(str(generator)) is None:
        raise BlindFailure(f'generator not found: {generator}')

    report['config']['threads'] = threads
    report['config']['workers'] = threads
    for top, builder, stimulus in build_family_plan(args.holdout):
        fam_dir = out / top
        logs_dir = fam_dir / 'logs'
        fir_path = fam_dir / f'{top}.fir'
        fir_path.parent.mkdir(parents=True, exist_ok=True)
        gen_top, fir_text, taps = builder()
        if gen_top != top:
            raise BlindFailure('family top mismatch')
        if args.synchronous:
            fir_text = fir_text.replace('input async_reset : AsyncReset', 'input async_reset : UInt<1>')
        fir_path.write_text(fir_text)

        native = fam_dir / 'native'
        native.mkdir(parents=True, exist_ok=True)
        gsim_cmd = [str(generator), '--mt-mode=on',
                    f'--mt-target-tasks={args.target_tasks}',
                    '--mt-scheduler=ready',
                    f'--mt-lookahead-window={args.lookahead}',
                    '--cpp-max-size-KB=24', '--dir', str(native), str(fir_path)]
        run_checked(gsim_cmd, env, timeout=300, log_path=logs_dir / 'gsim.log')

        g = extract(native)
        if g.model != 'S' + top:
            raise BlindFailure(f'unexpected model class {g.model} for {top}')
        info = scan(native, g)
        header = (native / (g.model[1:] + '.h')).read_bytes()
        work = durations(g, None, 0)
        owner = list(g.home)
        n_tasks = len(g.sources)
        if len(work) != n_tasks or len(owner) != n_tasks or g.width != threads:
            raise BlindFailure(f'invalid graph dimensions for {top}')

        print(f'ind_blind: {top} native ready generated; calling candidate generators',
              flush=True)
        ev_gen = fam_dir / 'gen_event'
        with candidate_module('event_guard', args.events) as ev_mod:
            call_generate(ev_mod, native, g, info, header, work, owner, ev_gen,
                          logs_dir / 'event_generate.log')
        if not (ev_gen / 'event.inc').is_file():
            raise BlindFailure(f'event.inc missing in {ev_gen}')

        fwd_gen = fam_dir / 'gen_forward'
        with candidate_module('forward', args.forward) as fwd_mod:
            call_generate(fwd_mod, native, g, info, header, work, owner, fwd_gen,
                          logs_dir / 'forward_generate.log')
        if not (fwd_gen / 'forward.inc').is_file():
            raise BlindFailure(f'forward.inc missing in {fwd_gen}')
        target_ids = validate_forward_json(fwd_gen, n_tasks)

        # Build three isolated model source trees; only controller invocation sites differ.
        ev_build = fam_dir / 'build_ev'
        fwd_build = fam_dir / 'build_fwd'
        copy_native(native, ev_build)
        copy_native(native, fwd_build)
        orig_ctrl = (native / g.controller).read_text()
        (ev_build / g.controller).write_text(
            patch_event_controller(orig_ctrl, g.model, n_tasks))
        (fwd_build / g.controller).write_text(
            patch_forward_controller(orig_ctrl, g.model, n_tasks, target_ids))

        cpp_names = sorted(p.name for p in native.glob('*.cpp'))
        main_base = fam_dir / 'main_base.cpp'
        main_ev = fam_dir / 'main_ev.cpp'
        main_fwd = fam_dir / 'main_fwd.cpp'
        main_base.write_text(render_main('base', top, header, taps, args.cycles, stimulus))
        main_ev.write_text(render_main('event', top, header, taps, args.cycles, stimulus))
        main_fwd.write_text(render_main('forward', top, header, taps, args.cycles, stimulus))

        bin_dir = fam_dir / 'bin'
        bin_dir.mkdir(parents=True, exist_ok=True)
        exe_base, exe_ev, exe_fwd = bin_dir / 'base', bin_dir / 'ev', bin_dir / 'fwd'
        compile_jobs = [
            (native, None, main_base, exe_base, logs_dir / 'compile_base.log'),
            (ev_build, ev_gen, main_ev, exe_ev, logs_dir / 'compile_ev.log'),
            (fwd_build, fwd_gen, main_fwd, exe_fwd, logs_dir / 'compile_fwd.log'),
        ]

        def do_compile(spec):
            mdir, extra_inc, mcpp, exe, clog = spec
            compile_binary(args.cxx, mdir, cpp_names, mcpp, exe, env, args.seed,
                           extra_inc=extra_inc, log_path=clog)

        print(f'ind_blind: {top} compiling baseline and candidate binaries', flush=True)
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, args.jobs)) as pool:
            futs = [pool.submit(do_compile, spec) for spec in compile_jobs]
            for fut in futs:
                fut.result()

        fam_report = {'n_tasks': n_tasks, 'target_count': len(target_ids),
                      'classes': {}}
        report['families'][top] = fam_report
        for klass in (0, 1):
            base_out, _ = run_binary(
                exe_base, klass, env, logs_dir / f'base_class{klass}.trace',
                logs_dir / f'base_class{klass}.stderr')
            ev_out, ev_err = run_binary(
                exe_ev, klass, env, logs_dir / f'ev_class{klass}.trace',
                logs_dir / f'ev_class{klass}.stderr')
            compare_traces(base_out, ev_out, f'{top}/event/class{klass}',
                           logs_dir / f'divergence_event_class{klass}.txt',
                           args.cycles)
            evc = parse_counters(ev_err)
            if 'ev_calls' not in evc or 'ev_skips' not in evc:
                raise BlindFailure(f'{top}: missing event guard counters in stderr')
            fam_report['classes'].setdefault(str(klass), {})['event'] = {
                **evc,
                'skip_active': evc['ev_skips'] > 0,
                'both_paths_active': 0 < evc['ev_skips'] < evc['ev_calls'],
                'trace_matched': True,
            }

            fwd_out, fwd_err = run_binary(
                exe_fwd, klass, env, logs_dir / f'fwd_class{klass}.trace',
                logs_dir / f'fwd_class{klass}.stderr')
            compare_traces(base_out, fwd_out, f'{top}/forward/class{klass}',
                           logs_dir / f'divergence_forward_class{klass}.txt',
                           args.cycles)
            fc = parse_counters(fwd_err)
            needed = ('fwd_hit_calls', 'fwd_hit_true',
                      'fwd_issue_calls', 'fwd_issue_true')
            if any(k not in fc for k in needed):
                raise BlindFailure(f'{top}: missing forward counters in stderr')
            fc['hit_misses'] = fc['fwd_hit_calls'] - fc['fwd_hit_true']
            fc['trace_matched'] = True
            fam_report['classes'][str(klass)]['forward'] = fc
            report_path = out / 'report.json'
            report_path.write_text(json.dumps(report, indent=2) + '\n')
            print(f'ind_blind: {top} class {klass} traces matched', flush=True)

        ev_tot_skips = sum(fam_report['classes'][str(k)]['event']['ev_skips']
                           for k in (0, 1))
        ev_tot_calls = sum(fam_report['classes'][str(k)]['event']['ev_calls']
                           for k in (0, 1))
        fwd_tot_hit_true = sum(fam_report['classes'][str(k)]['forward']['fwd_hit_true']
                               for k in (0, 1))
        fwd_tot_hit_calls = sum(fam_report['classes'][str(k)]['forward']['fwd_hit_calls']
                                for k in (0, 1))
        fwd_tot_issue_true = sum(fam_report['classes'][str(k)]['forward']['fwd_issue_true']
                                 for k in (0, 1))
        gates = {
            'event_skips_observed': ev_tot_skips > 0,
            'event_both_paths_observed': 0 < ev_tot_skips < ev_tot_calls,
            'forward_targets_present': len(target_ids) > 0,
            'forward_hit_materialized': fwd_tot_hit_true > 0,
            'forward_hit_missed_and_recomputed': fwd_tot_hit_calls > fwd_tot_hit_true,
            'forward_issue_computed_new': fwd_tot_issue_true > 0,
        }
        fam_report['family_path_gates'] = gates
        report['families'][top] = fam_report
        if not all(gates.values()):
            inactive.append(f'{top}: ' + ', '.join(k for k, v in gates.items() if not v))

    if inactive:
        report['status'] = 'FAIL_INACTIVE_PATHS'
        raise BlindFailure('Inactive guard/forward paths: ' + '; '.join(inactive))

    report['status'] = 'PASS'
    return report


def main():
    args = parse_args()
    out = args.out.resolve()
    if out.exists() or out.is_symlink():
        raise SystemExit(f'--out must be a new path (already exists): {out}')
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / 'report.json'
    report = {
        'status': 'RUNNING',
        'scope': ('Self-authored families and two deterministic workload classes per '
                  'family only; differential equivalence on tested paths, no general claim.'),
        'config': {'threads': args.threads, 'synchronous': args.synchronous, 'holdout': args.holdout,
                   'lookahead': args.lookahead,
                   'target_tasks': args.target_tasks, 'cycles': args.cycles},
        'families': {},
    }
    try:
        run_all(args, out, report)
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        (out / 'logs').mkdir(parents=True, exist_ok=True)
        (out / 'logs' / 'failure_traceback.txt').write_text(tb)
        msg = sanitize(exc)
        if report['status'] != 'FAIL_INACTIVE_PATHS':
            report['status'] = 'FAIL'
        report['error_type'] = type(exc).__name__
        report['error'] = msg
        report_path.write_text(json.dumps(report, indent=2) + '\n')
        print(f'ind_blind: FAIL ({type(exc).__name__}): {msg}', file=sys.stderr, flush=True)
        return 1
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(f'ind_blind: PASS ({len(report["families"])} self-authored RTL x 2 workload classes; '
          'committed state, outputs and ordered host effects matched)', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
