#!/usr/bin/env python3
"""IndQueue: hierarchical multi-bank cache replacement and request scheduler."""
class _E:
    __slots__ = ('s', 'w')

    def __init__(self, s, w):
        self.s = s
        self.w = w


def _lit(w, v):
    v = int(v) & ((1 << w) - 1)
    return _E(f'UInt<{w}>({v})', w)


def _u(w, v):
    return f'UInt<{w}>({int(v) & ((1 << w) - 1)})'


class _B:
    def __init__(self):
        self.L = []
        self.k = 0

    def raw(self, tag, expr, w):
        self.k += 1
        nm = f'{tag}_{self.k}'
        self.L.append(f'    node {nm} = {expr}')
        return _E(nm, w)

    def ref(self, name, w):
        return _E(name, w)

    def z(self, x, w):
        if x.w == w:
            return x
        if x.w > w:
            return self.raw('z', f'bits({x.s}, {w - 1}, 0)', w)
        return self.raw('z', f'cat({_u(w - x.w, 0)}, {x.s})', w)

    def bits(self, x, hi, lo):
        assert 0 <= lo <= hi < x.w, (hi, lo, x.w)
        return self.raw('bt', f'bits({x.s}, {hi}, {lo})', hi - lo + 1)

    def bit(self, x, i):
        return self.bits(x, i, i)

    def cat(self, a, b):
        return self.raw('ct', f'cat({a.s}, {b.s})', a.w + b.w)

    def wadd(self, a, b, w):
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('wa', f'bits(add({a.s}, {b.s}), {w - 1}, 0)', w)

    def wsub(self, a, b, w):
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('ws', f'bits(sub({a.s}, {b.s}), {w - 1}, 0)', w)

    def wmul(self, a, b, w):
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('wm', f'bits(mul({a.s}, {b.s}), {w - 1}, 0)', w)

    def mux(self, c, a, b):
        assert c.w == 1 and a.w == b.w, (c.w, a.w, b.w)
        return self.raw('mx', f'mux({c.s}, {a.s}, {b.s})', a.w)

    def eq(self, a, b):
        w = max(a.w, b.w)
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('eq', f'eq({a.s}, {b.s})', 1)

    def eqc(self, a, v):
        return self.eq(a, _lit(a.w, v))

    def gt(self, a, b):
        w = max(a.w, b.w)
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('gt', f'gt({a.s}, {b.s})', 1)

    def lt(self, a, b):
        w = max(a.w, b.w)
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('lt', f'lt({a.s}, {b.s})', 1)

    def band(self, a, b):
        w = max(a.w, b.w)
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('an', f'and({a.s}, {b.s})', w)

    def bor(self, a, b):
        w = max(a.w, b.w)
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('or', f'or({a.s}, {b.s})', w)

    def bxor(self, a, b):
        w = max(a.w, b.w)
        a, b = self.z(a, w), self.z(b, w)
        return self.raw('xr', f'xor({a.s}, {b.s})', w)

    def bnot(self, a):
        return self.raw('nt', f'not({a.s})', a.w)

    def rotl(self, x, r):
        w = x.w
        assert 0 < r < w, (w, r)
        e = f'cat(bits({x.s}, {w - 1 - r}, 0), bits({x.s}, {w - 1}, {w - r}))'
        return self.raw('rl', e, w)

    def mux4(self, s2, a, b, c, d):
        lo = self.mux(self.bit(s2, 0), b, a)
        hi = self.mux(self.bit(s2, 0), d, c)
        return self.mux(self.bit(s2, 1), hi, lo)


TAP_SPEC = ('IndQueueTap', [('x', 32, 'in'), ('y', 16, 'in'),
                            ('t', 16, 'in'), ('z', 32, 'out')])


def build():
    top = 'IndQueue'
    B = _B()
    L = B.L
    head = [
        'FIRRTL version 3.3.0',
        'circuit IndQueue :',
        '  extmodule IndQueueTap :',
        '    input x : UInt<32>',
        '    input y : UInt<16>',
        '    input t : UInt<16>',
        '    output z : UInt<32>',
        '    defname = IndQueueTap',
        '  module IndQueue :',
        '    input clock : Clock',
        '    input reset : UInt<1>',
        '    input in_req_mask : UInt<16>',
        '    input in_op : UInt<4>',
        '    input in_set : UInt<4>',
        '    input in_tag : UInt<16>',
        '    input in_data : UInt<32>',
        '    input in_prio : UInt<8>',
        '    input in_credit_ctl : UInt<8>',
        '    input in_way_hint : UInt<4>',
        '    input in_flush : UInt<1>',
        '    input in_mode : UInt<3>',
        '    output out_status : UInt<32>',
        '    output out_data : UInt<32>',
        '    output out_fold : UInt<32>',
        '    output out_tap_mix : UInt<32>',
    ]
    in_tag = B.ref('in_tag', 16)
    in_data = B.ref('in_data', 32)
    in_op = B.ref('in_op', 4)
    in_prio = B.ref('in_prio', 8)
    in_mode = B.ref('in_mode', 3)
    in_flush = B.ref('in_flush', 1)
    in_hint = B.ref('in_way_hint', 4)
    in_cc = B.ref('in_credit_ctl', 8)
    in_rmask = B.ref('in_req_mask', 16)

    # Shared input hash: byte swap low 16 data bits into address tag bits.
    bswap = B.cat(B.bits(in_data, 7, 0), B.bits(in_data, 15, 8))
    tag_sh = B.bxor(in_tag, bswap)
    base_set = B.bits(B.ref('in_set', 4), 1, 0)

    # Global control registers.
    g_regs = [
        ('g_rr4', 2, 0), ('g_tok', 8, 64), ('g_epoch', 32, 0x12345678),
        ('oq0', 32, 0), ('oq1', 32, 0x9e3779b9), ('oq2', 32, 0x7f4a7c15),
        ('oq3', 32, 0x3c6ef372),
    ]
    grp_rr = []
    grp_tok = []
    for g in range(4):
        g_regs.append((f'grp_rr{g}', 2, g))
        g_regs.append((f'grp_tok{g}', 8, 32 + 4 * g))
    for name, w, init in g_regs:
        L.append(f'    regreset {name} : UInt<{w}>, clock, reset, {_u(w, init)}')
    for wname in ('tw0', 'tw1'):
        L.append(f'    wire {wname} : UInt<32>')

    # First pass: declare all bank registers and build per-bank combinational logic
    # up to `want`/`score` so top-level cross-bank arbitration can be computed before
    # emitting grant-dependent state updates.
    bank_pre = []
    all_wants = []
    en_bs = []
    active_parts = []
    for b in range(16):
        p = f'b{b}_'
        salt16 = (b * 0x3c6f + 0x1234) & 0xffff
        tag_b = B.bxor(tag_sh, _lit(16, salt16))
        set_b = B.bxor(base_set, _lit(2, b & 3))
        data_b = B.bxor(in_data, _lit(32, (b * 0x9e3779b1 + 0x10203) & 0xffffffff))
        prio_b = B.bxor(in_prio, _lit(8, b * 17 + 3))
        hint_b = B.bxor(in_hint, _lit(4, (b * 5 + 1) & 15))

        regs = []
        for s in range(4):
            for w in range(4):
                tv = (b * 0x21 + s * 7 + w * 3 + 5) & 0xfff
                tv = (tv << 4) | (8 if (s + w + b) % 2 == 0 else 0) | ((s + w) & 3)
                regs.append((f'{p}tg{s}_{w}', 16, tv))
                regs.append((f'{p}dt{s}_{w}', 32,
                             (0x13579bdf ^ (b * 65537) ^ (s * 257) ^ (w * 40503)) & 0xffffffff))
                regs.append((f'{p}ag{s}_{w}', 16, (s * 4 + w) * 11 % 64 * 4))
        for k in range(4):
            regs.append((f'{p}qt{k}', 16, (b * 31 + k * 7) & 0xffff))
            regs.append((f'{p}qd{k}', 32, (0x2468ace0 + b * 999 + k * 77) & 0xffffffff))
            regs.append((f'{p}qm{k}', 8, (b * 13 + k * 29) & 0xff))
        regs += [(f'{p}qwp', 2, 0), (f'{p}qrp', 2, 0), (f'{p}qcnt', 3, 0),
                 (f'{p}credit', 8, 32 + (b % 4) * 4), (f'{p}epoch', 32, 0x10203040 + b * 7919),
                 (f'{p}rr_way', 2, b & 3), (f'{p}ms', 8, 0), (f'{p}stat', 32, b * 0x01010101)]
        for name, w, init in regs:
            L.append(f'    regreset {name} : UInt<{w}>, clock, reset, {_u(w, init)}')

        R = lambda nm, w: B.ref(p + nm, w)
        # Mode 0 hashes addresses to banks; other modes use request mask directly.
        bmatch = B.eqc(B.bits(tag_b, 3, 0), b)
        en_b = B.mux(B.eqc(in_mode, 0), B.band(B.bit(in_rmask, b), bmatch),
                     B.bit(in_rmask, b))
        push = B.band(en_b, B.bnot(B.eqc(R('qcnt', 3), 4)))
        qwp, qrp, qcnt = R('qwp', 2), R('qrp', 2), R('qcnt', 3)

        head_t = B.mux4(qrp, R('qt0', 16), R('qt1', 16), R('qt2', 16), R('qt3', 16))
        head_d = B.mux4(qrp, R('qd0', 32), R('qd1', 32), R('qd2', 32), R('qd3', 32))
        head_m = B.mux4(qrp, R('qm0', 8), R('qm1', 8), R('qm2', 8), R('qm3', 8))
        h_tag = B.bits(head_t, 15, 4)
        h_set = B.bits(head_t, 3, 2)
        h_op = B.bits(head_t, 1, 0)
        e_op2 = B.bxor(h_op, B.bits(in_op, 1, 0))
        is_wr = B.bor(B.eqc(e_op2, 1), B.eqc(e_op2, 3))

        credit = R('credit', 8)
        want = B.band(B.bnot(B.eqc(qcnt, 0)), B.gt(credit, _lit(8, 1)))

        wtag, wdat, wag, hits = [], [], [], []
        for w in range(4):
            wt = B.mux4(h_set, R(f'tg0_{w}', 16), R(f'tg1_{w}', 16),
                        R(f'tg2_{w}', 16), R(f'tg3_{w}', 16))
            wd = B.mux4(h_set, R(f'dt0_{w}', 32), R(f'dt1_{w}', 32),
                        R(f'dt2_{w}', 32), R(f'dt3_{w}', 32))
            wa = B.mux4(h_set, R(f'ag0_{w}', 16), R(f'ag1_{w}', 16),
                        R(f'ag2_{w}', 16), R(f'ag3_{w}', 16))
            ht = B.band(B.eq(B.bits(wt, 15, 4), h_tag), B.eq(B.bit(wt, 3), _lit(1, 1)))
            hw = B.band(ht, B.bnot(in_flush))
            wtag.append(wt)
            wdat.append(wd)
            wag.append(wa)
            hits.append(hw)
        any_hit = B.bor(B.bor(hits[0], hits[1]), B.bor(hits[2], hits[3]))
        hi01 = B.mux(hits[1], _lit(2, 1), _lit(2, 0))
        hi23 = B.mux(hits[3], _lit(2, 3), _lit(2, 2))
        hit_idx = B.mux(B.bor(hits[2], hits[3]), hi23, hi01)

        # LRU max-age reduction with round-robin tie-break rotation.
        m01 = B.mux(B.gt(wag[0], wag[1]), wag[0], wag[1])
        m23 = B.mux(B.gt(wag[2], wag[3]), wag[2], wag[3])
        maxa = B.mux(B.gt(m01, m23), m01, m23)
        cand = [B.eq(wag[w], maxa) for w in range(4)]
        lru_sel = [None] * 4
        for r in range(4):
            perm = [(r + k) % 4 for k in range(4)]
            row = {perm[0]: cand[perm[0]]}
            accs = [cand[perm[0]]]
            for pp in perm[1:]:
                acc_or = accs[0]
                for extra in accs[1:]:
                    acc_or = B.bor(acc_or, extra)
                row[pp] = B.band(B.bnot(acc_or), cand[pp])
                accs.append(cand[pp])
            if r == 0:
                rows = []
            rows.append(row)
        for w in range(4):
            lru_sel[w] = B.mux4(R('rr_way', 2), rows[0][w], rows[1][w],
                                rows[2][w], rows[3][w])
        # Encode one-hot lru_sel into 2-bit way index.
        lru_w01 = B.mux(lru_sel[1], _lit(2, 1), _lit(2, 0))
        lru_w23 = B.mux(lru_sel[3], _lit(2, 3), _lit(2, 2))
        lru_way = B.mux(B.bor(lru_sel[2], lru_sel[3]), lru_w23, lru_w01)

        hash_way = B.bits(B.bxor(head_t, B.bits(R('epoch', 32), 15, 0)), 3, 2)
        pol3 = B.bxor(in_mode, B.bits(head_m, 2, 0))
        vw_a = B.mux(B.eqc(pol3, 0), lru_way, B.mux(B.eqc(pol3, 1), lru_way, R('rr_way', 2)))
        vw_b = B.mux(B.eqc(pol3, 2), R('rr_way', 2), B.bits(hint_b, 1, 0))
        vw_c = B.mux(B.eqc(pol3, 3), B.bits(hint_b, 1, 0), hash_way)
        vw_d = B.mux(B.eqc(pol3, 4), hash_way, hash_way)
        vway = B.mux4(B.bits(pol3, 1, 0), vw_a, vw_b, vw_c, vw_d)
        tway = B.mux(any_hit, hit_idx, vway)

        # Per-way rich score cones.
        scs = []
        for w in range(4):
            acc = B.bxor(B.z(wtag[w], 32), B.bxor(B.cat(wag[w], wtag[w]),
                                                  B.bxor(wdat[w], head_d)))
            for r in range(8):
                rot = B.rotl(acc, (3 + 5 * r + 2 * w + b) % 31 + 1)
                m = B.wmul(B.bxor(rot, B.z(wag[w], 32)), _lit(32, 0x9e3779b1 + 97 * r + 13 * w), 32)
                acc = B.wadd(B.bxor(m, B.z(credit, 32)), _lit(32, 0x7f4a7c15 ^ (r * 8191 + w * 131 + b)), 32)
            scs.append(acc)
        sc01 = B.wadd(scs[0], scs[1], 32)
        sc23 = B.wadd(scs[2], scs[3], 32)
        sc_sum = B.bxor(B.wadd(sc01, sc23, 32), B.rotl(scs[1], 11))
        score16 = B.wadd(B.bxor(B.bits(sc_sum, 31, 16), B.bits(sc_sum, 15, 0)),
                         B.cat(B.bits(head_m, 7, 4), B.cat(B.bits(R('stat', 32), 31, 28), B.cat(B.z(qcnt, 3), B.bit(credit, 0)))), 16)

        # Background 16-line mix reduction (keeps every set/way cone live).
        leaves = []
        for s in range(4):
            for w in range(4):
                tg_r, dt_r, ag_r = R(f'tg{s}_{w}', 16), R(f'dt{s}_{w}', 32), R(f'ag{s}_{w}', 16)
                lv = B.bxor(dt_r, B.cat(tg_r, ag_r))
                lv = B.rotl(lv, (w * 7 + s * 3 + b) % 31 + 1)
                lv = B.wadd(B.wmul(lv, _lit(32, 0x85ebca6b ^ (s * 131 + w * 17 + b)), 32),
                            _lit(32, 0x01010101 * (s + 1) + w), 32)
                leaves.append(lv)
        lvl = leaves
        depth = 0
        while len(lvl) > 1:
            nxt = []
            for j in range(0, len(lvl), 2):
                if (depth + j) % 3 == 0:
                    nxt.append(B.wadd(lvl[j], lvl[j + 1], 32))
                elif (depth + j) % 3 == 1:
                    nxt.append(B.bxor(lvl[j], B.rotl(lvl[j + 1], 9)))
                else:
                    nxt.append(B.wsub(B.bxor(lvl[j], lvl[j + 1]), _lit(32, j * 31 + depth), 32))
            lvl = nxt
            depth += 1
        line_root = lvl[0]

        # Result data cone and victim/hit observability.
        hit_data = B.mux4(hit_idx, wdat[0], wdat[1], wdat[2], wdat[3])
        vict_data = B.mux4(vway, wdat[0], wdat[1], wdat[2], wdat[3])
        base_d = B.mux(any_hit, hit_data, vict_data)
        res_mix = B.bxor(B.wadd(head_d, base_d, 32), B.bxor(line_root, sc_sum))
        for r in range(6):
            rr = B.rotl(res_mix, (5 + 7 * r + b) % 31 + 1)
            res_mix = B.wadd(B.bxor(rr, B.z(credit, 32)),
                             B.wmul(B.bxor(head_d, _lit(32, 0x1000193 * (r + 1))), _lit(32, 0x27d4eb2d + r * 31), 32), 32)
        res_out = B.wadd(B.bxor(res_mix, R('epoch', 32)), B.z(prio_b, 32), 32)

        score_mix = B.wadd(score16, B.bxor(B.bits(sc_sum, 15, 0), B.z(credit, 16)), 16)
        bank_pre.append(dict(
            p=p, b=b, R=R, regs=regs, push=push, en_b=en_b, credit=credit,
            qwp=qwp, qrp=qrp, qcnt=qcnt, head_t=head_t, h_tag=h_tag, h_set=h_set,
            is_wr=is_wr, any_hit=any_hit, vway=vway, tway=tway, wtag=wtag, wag=wag,
            wdat=wdat, scs=scs, res_mix=res_mix, res_out=res_out, score=score_mix,
            want=want, head_d=head_d, pol3=pol3, line_root=line_root,
        ))
        all_wants.append(want)
        en_bs.append(en_b)
        active_parts.append(B.bor(want, en_b))

    any_active = active_parts[0]
    for a in active_parts[1:]:
        any_active = B.bor(any_active, a)

    # Hierarchical arbitration: 4 groups of 4 banks, then global group arbiter.
    gsel_groups, g_oks, lw_idxs = [], [], []
    g_res, g_score, g_head = [], [], []
    for g in range(4):
        w4 = all_wants[4 * g:4 * g + 4]
        rows = []
        for r in range(4):
            perm = [(r + k) % 4 for k in range(4)]
            row = {perm[0]: w4[perm[0]]}
            accs = [w4[perm[0]]]
            for pp in perm[1:]:
                ao = accs[0]
                for ex in accs[1:]:
                    ao = B.bor(ao, ex)
                row[pp] = B.band(B.bnot(ao), w4[pp])
                accs.append(w4[pp])
            rows.append(row)
        rr_g = B.ref(f'grp_rr{g}', 2)
        gsel = [B.mux4(rr_g, rows[0][i], rows[1][i], rows[2][i], rows[3][i]) for i in range(4)]
        gsel_groups.append(gsel)
        l01 = B.mux(gsel[1], _lit(2, 1), _lit(2, 0))
        l23 = B.mux(gsel[3], _lit(2, 3), _lit(2, 2))
        lw = B.mux(B.bor(gsel[2], gsel[3]), l23, l01)
        lw_idxs.append(lw)
        ghas = B.bor(B.bor(gsel[0], gsel[1]), B.bor(gsel[2], gsel[3]))
        g_oks.append(B.band(ghas, B.gt(B.ref(f'grp_tok{g}', 8), _lit(8, 0))))
        g_res.append(B.mux4(lw, *[bank_pre[4 * g + i]['res_out'] for i in range(4)]))
        g_score.append(B.mux4(lw, *[bank_pre[4 * g + i]['score'] for i in range(4)]))
        g_head.append(B.mux4(lw, *[bank_pre[4 * g + i]['head_t'] for i in range(4)]))

    gr_rows = []
    for r in range(4):
        perm = [(r + k) % 4 for k in range(4)]
        row = {perm[0]: g_oks[perm[0]]}
        accs = [g_oks[perm[0]]]
        for pp in perm[1:]:
            ao = accs[0]
            for ex in accs[1:]:
                ao = B.bor(ao, ex)
            row[pp] = B.band(B.bnot(ao), g_oks[pp])
            accs.append(g_oks[pp])
        gr_rows.append(row)
    g_rr4 = B.ref('g_rr4', 2)
    gg_raw = [B.mux4(g_rr4, gr_rows[0][i], gr_rows[1][i], gr_rows[2][i], gr_rows[3][i])
              for i in range(4)]
    tok_ok = B.gt(B.ref('g_tok', 8), _lit(8, 0))
    gg_ok = [B.band(x, tok_ok) for x in gg_raw]
    grant_any = B.bor(B.bor(gg_ok[0], gg_ok[1]), B.bor(gg_ok[2], gg_ok[3]))
    wg01 = B.mux(gg_ok[1], _lit(2, 1), _lit(2, 0))
    wg23 = B.mux(gg_ok[3], _lit(2, 3), _lit(2, 2))
    w_grp = B.mux(B.bor(gg_ok[2], gg_ok[3]), wg23, wg01)
    win_res = B.mux4(w_grp, *g_res)
    win_score = B.mux4(w_grp, *g_score)
    win_head = B.mux4(w_grp, *g_head)

    want_vec = _lit(16, 0)
    grant_vec = _lit(16, 0)
    grant_map = {}
    for g in range(4):
        for i in range(4):
            b = 4 * g + i
            gb = B.band(gg_ok[g], gsel_groups[g][i])
            grant_map[b] = gb
    for b in reversed(range(16)):
        want_vec = B.cat(B.bits(want_vec, 14, 0), all_wants[b])
        grant_vec = B.cat(B.bits(grant_vec, 14, 0), grant_map[b])

    # Top-level state next values (all hold during idle quiet spans).
    L.append(f"    connect g_rr4, {B.mux(grant_any, B.wadd(w_grp, _lit(2, 1), 2), g_rr4).s}")
    gt = B.ref('g_tok', 8)
    gt_dec = B.mux(B.gt(gt, _lit(8, 3)), B.wsub(gt, _lit(8, 4), 8), _lit(8, 0))
    gt_inc = B.mux(B.lt(gt, _lit(8, 62)), B.wadd(gt, _lit(8, 2), 8), _lit(8, 64))
    L.append(f"    connect g_tok, {B.mux(grant_any, gt_dec, gt_inc).s}")
    for g in range(4):
        rr_g = B.ref(f'grp_rr{g}', 2)
        L.append(f"    connect grp_rr{g}, {B.mux(gg_ok[g], B.wadd(lw_idxs[g], _lit(2, 1), 2), rr_g).s}")
        tk = B.ref(f'grp_tok{g}', 8)
        tk_dec = B.mux(B.gt(tk, _lit(8, 1)), B.wsub(tk, _lit(8, 2), 8), _lit(8, 0))
        tk_inc = B.mux(B.lt(tk, _lit(8, 62)), B.wadd(tk, _lit(8, 2), 8), _lit(8, 64))
        L.append(f"    connect grp_tok{g}, {B.mux(gg_ok[g], tk_dec, tk_inc).s}")
    ge = B.ref('g_epoch', 32)
    L.append(f"    connect g_epoch, {B.mux(any_active, B.wadd(ge, _lit(32, 0x9e3779b9), 32), ge).s}")

    # Per-bank state updates driven by grants, flushes and saturating aging.
    all_fold_terms = []
    for d in bank_pre:
        b, p, R = d['b'], d['p'], d['R']
        grant_b = grant_map[b]
        pop = B.band(grant_b, B.bnot(B.eqc(d['qcnt'], 0)))
        push = d['push']
        qwp, qrp, qcnt = d['qwp'], d['qrp'], d['qcnt']
        salt16 = (b * 0x3c6f + 0x1234) & 0xffff
        tag_b = B.bxor(tag_sh, _lit(16, salt16))
        set_b = B.bxor(base_set, _lit(2, b & 3))
        data_b = B.bxor(in_data, _lit(32, (b * 0x9e3779b1 + 0x10203) & 0xffffffff))
        prio_b = B.bxor(in_prio, _lit(8, b * 17 + 3))
        pack_qt = B.cat(B.cat(B.bits(tag_b, 15, 4), set_b), B.bits(in_op, 1, 0))

        we = [B.band(push, B.eqc(qwp, k)) for k in range(4)]
        for k in range(4):
            L.append(f"    connect {p}qt{k}, {B.mux(we[k], pack_qt, R(f'qt{k}', 16)).s}")
            L.append(f"    connect {p}qd{k}, {B.mux(we[k], data_b, R(f'qd{k}', 32)).s}")
            L.append(f"    connect {p}qm{k}, {B.mux(we[k], prio_b, R(f'qm{k}', 8)).s}")
        L.append(f"    connect {p}qwp, {B.mux(push, B.wadd(qwp, _lit(2, 1), 2), qwp).s}")
        L.append(f"    connect {p}qrp, {B.mux(pop, B.wadd(qrp, _lit(2, 1), 2), qrp).s}")
        q_inc = B.wadd(qcnt, _lit(3, 1), 3)
        q_dec = B.wsub(qcnt, _lit(3, 1), 3)
        q_n1 = B.mux(B.band(push, B.bnot(pop)), q_inc, qcnt)
        q_n2 = B.mux(B.band(pop, B.bnot(push)), q_dec, q_n1)
        L.append(f"    connect {p}qcnt, {q_n2.s}")

        # Credits refill to 64 while idle, pay 2 per granted request.
        cr = d['credit']
        cr_dec = B.mux(B.gt(cr, _lit(8, 1)), B.wsub(cr, _lit(8, 2), 8), _lit(8, 0))
        cr_step = B.mux(B.bit(in_cc, 4), _lit(8, 8), _lit(8, 4))
        cr_inc = B.mux(B.lt(cr, _lit(8, 60)), B.wadd(cr, cr_step, 8), _lit(8, 64))
        L.append(f"    connect {p}credit, {B.mux(pop, cr_dec, cr_inc).s}")
        ep = R('epoch', 32)
        L.append(f"    connect {p}epoch, {B.mux(any_active, B.wadd(ep, _lit(32, 0x9e3779b9 + b * 101), 32), ep).s}")
        L.append(f"    connect {p}rr_way, {B.mux(pop, B.wadd(R('rr_way', 2), _lit(2, 1), 2), R('rr_way', 2)).s}")
        ms = R('ms', 8)
        ms_inc = B.mux(B.lt(ms, _lit(8, 255)), B.wadd(ms, _lit(8, 1), 8), ms)
        L.append(f"    connect {p}ms, {B.mux(pop, B.mux(d['any_hit'], _lit(8, 0), ms_inc), ms).s}")

        # Packed statistics: hits[31:24], misses[23:16], evicts[15:8], flushes[7:0].
        st = R('stat', 32)
        s_h = B.wadd(B.bits(st, 31, 24), _lit(8, 1), 8)
        s_m = B.wadd(B.bits(st, 23, 16), _lit(8, 1), 8)
        s_e = B.wadd(B.bits(st, 15, 8), _lit(8, 1), 8)
        s_f = B.wadd(B.bits(st, 7, 0), _lit(8, 1), 8)
        st_acc = B.cat(B.cat(B.mux(d['any_hit'], s_h, B.bits(st, 31, 24)),
                             B.mux(d['any_hit'], B.bits(st, 23, 16), s_m)),
                       B.cat(B.mux(B.band(d['is_wr'], B.bnot(d['any_hit'])), s_e, B.bits(st, 15, 8)),
                             B.bits(st, 7, 0)))
        st_fl = B.cat(B.cat(B.bits(st, 31, 24), B.bits(st, 23, 16)),
                      B.cat(B.bits(st, 15, 8), s_f))
        st_next = B.mux(pop, B.mux(in_flush, st_fl, st_acc), st)
        L.append(f"    connect {p}stat, {st_next.s}")

        # Per-line tag/data/age next-state cones (4 sets x 4 ways).
        sel_s = [B.eqc(d['h_set'], s) for s in range(4)]
        sel_w = [B.eqc(d['tway'], w) for w in range(4)]
        dirty_b = B.mux(d['is_wr'], _lit(1, 1), _lit(1, 0))
        st_new = B.mux(d['is_wr'], _lit(2, 3), B.mux(d['any_hit'], _lit(2, 2), _lit(2, 1)))
        alloc_tag = B.cat(d['h_tag'], B.cat(_lit(1, 1), B.cat(dirty_b, st_new)))
        wdata_upd = []
        for w in range(4):
            wu = B.wadd(B.bxor(d['res_mix'], d['wdat'][w]), _lit(32, 0x9e3779b9 ^ (w * 0x10203 + b)), 32)
            wdata_upd.append(wu)
        pop_acc = B.band(pop, B.bnot(in_flush))
        for s in range(4):
            clr_s = B.band(pop, B.band(in_flush, sel_s[s]))
            for w in range(4):
                tg_r, dt_r, ag_r = R(f'tg{s}_{w}', 16), R(f'dt{s}_{w}', 32), R(f'ag{s}_{w}', 16)
                tg_hit = B.bor(tg_r, B.mux(d['is_wr'], _lit(16, 12), _lit(16, 8)))
                tg_work = B.mux(pop_acc, B.mux(d['any_hit'], tg_hit, alloc_tag), tg_r)
                tg_next = B.mux(clr_s, B.band(tg_r, _lit(16, 0xfff0)), tg_work)
                touch = B.band(pop_acc, B.band(sel_s[s], sel_w[w]))
                ag_inc = B.mux(B.lt(ag_r, _lit(16, 256)), B.wadd(ag_r, _lit(16, 8), 16), ag_r)
                ag_next = B.mux(touch, _lit(16, 0), ag_inc)
                dt_next = B.mux(touch, wdata_upd[w], dt_r)
                L.append(f"    connect {p}tg{s}_{w}, {tg_next.s}")
                L.append(f"    connect {p}dt{s}_{w}, {dt_next.s}")
                L.append(f"    connect {p}ag{s}_{w}, {ag_next.s}")
        all_fold_terms.append(B.bxor(d['res_out'], B.z(d['score'], 32)))

    af = all_fold_terms[0]
    for t in all_fold_terms[1:]:
        af = B.bxor(af, t)
    oq0_n = B.cat(want_vec, grant_vec)
    oq1_n = B.mux(grant_any, win_res, B.ref('oq1', 32))
    oq2 = B.ref('oq2', 32)
    oq2_n = B.mux(grant_any, B.wadd(B.bxor(oq2, af), B.z(win_score, 32), 32), oq2)
    oq3 = B.ref('oq3', 32)
    L.append(f"    connect oq0, {oq0_n.s}")
    L.append(f"    connect oq1, {oq1_n.s}")
    L.append(f"    connect oq2, {oq2_n.s}")

    L.append('    inst tap0 of IndQueueTap')
    L.append(f"    connect tap0.x, {B.ref('oq1', 32).s}")
    L.append(f"    connect tap0.y, {B.bits(B.ref('oq0', 32), 31, 16).s}")
    L.append(f"    connect tap0.t, {B.bits(B.ref('oq2', 32), 15, 0).s}")
    L.append('    connect tw0, tap0.z')
    L.append('    inst tap1 of IndQueueTap')
    L.append(f"    connect tap1.x, {B.bxor(B.ref('oq1', 32), B.rotl(B.ref('oq3', 32), 7)).s}")
    L.append(f"    connect tap1.y, {B.bits(B.ref('oq2', 32), 31, 16).s}")
    L.append(f"    connect tap1.t, {B.bxor(B.bits(B.ref('oq2', 32), 15, 0), B.bits(B.ref('oq0', 32), 15, 0)).s}")
    L.append('    connect tw1, tap1.z')
    oq3_n = B.mux(grant_any, B.wadd(B.bxor(B.ref('tw0', 32), B.rotl(B.ref('tw1', 32), 13)),
                                   _lit(32, 0x9e3779b9), 32), oq3)
    L.append(f"    connect oq3, {oq3_n.s}")
    L.append('    connect out_status, oq0')
    L.append('    connect out_data, oq1')
    L.append('    connect out_fold, oq2')
    L.append('    connect out_tap_mix, oq3')
    _ = (g_head, win_head)
    text = '\n'.join(head + L) + '\n'
    return top, text, [TAP_SPEC]


def stimulus(model_cls):
    pre = r'''
static inline uint64_t iq_prng64(uint64_t& s) {
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545f4914f6cdd1dULL;
}
'''
    c0 = r'''
static void drive_class0(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0x243f6a8885a308d3ULL;
  static uint32_t tag = 0x13579bdfu, data = 0x2468ace0u;
  static unsigned reqm = 0u, op = 0u, setv = 0u, prio = 0x40u, cc = 0x20u, hint = 0u, mode = 0u, fl = 0u;
  unsigned ph = cycle % 256u;
  bool quiet = ph < 176u;
  bool rst = (cycle < 6u) || ((cycle % 211u) >= 100u && (cycle % 211u) < 103u) ||
             ((cycle % 389u) >= 250u && (cycle % 389u) < 252u);
  if (!quiet) {
    uint64_t z = iq_prng64(rs);
    unsigned burst = ph - 176u;
    unsigned hot_tag = ((cycle / 12u) % 6u) * 0x101u + 0x30u;
    tag = (hot_tag << 4) | static_cast<uint32_t>((z >> 4) & 0x0fu);
    if (burst >= 56u) {
      tag = ((cycle / 2u) % 10u) * 0x10u + 0x220u;
      setv = (cycle / 16u) & 3u;
      reqm = (burst >= 68u) ? 0x0101u : 0x1111u;
    } else {
      setv = (hot_tag >> 2) & 3u;
      reqm = ((z >> 20) & 15u) != 0u ? (0x1111u << ((cycle / 8u) & 3u)) : 0u;
    }
    op = ((z >> 8) & 3u);
    prio = static_cast<unsigned>((0x80u + ((z >> 16) & 0x3fu)) & 0xffu);
    cc = static_cast<unsigned>((z >> 28) & 0x3fu);
    hint = static_cast<unsigned>((z >> 32) & 0x0fu);
    mode = (burst < 24u) ? 0u : static_cast<unsigned>((cycle / 24u) % 4u);
    fl = (burst >= 70u && burst < 74u) ? 1u : 0u;
    data = static_cast<uint32_t>(z ^ (cycle * 0x9e3779b9u));
  } else {
    reqm = 0u;
    fl = 0u;
  }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst);
  dut.set_in_req_mask(reqm);
  dut.set_in_op(op);
  dut.set_in_set(setv);
  dut.set_in_tag(tag);
  dut.set_in_data(data);
  dut.set_in_prio(prio);
  dut.set_in_credit_ctl(cc);
  dut.set_in_way_hint(hint);
  dut.set_in_flush(fl);
  dut.set_in_mode(mode);
  dut.set_in_data(static_cast<uint32_t>(data ^ 0x5a5a5a5au));
  dut.set_in_data(data);
}
'''
    c1 = r'''
static void drive_class1(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0x94d049bb133111ebULL;
  static uint32_t tag = 0xdead0000u, data = 0xc001d00du;
  static unsigned reqm = 0xffffu, op = 3u, setv = 1u, prio = 0xc0u, cc = 0x7fu, hint = 0xfu, mode = 5u, fl = 0u;
  unsigned ph = cycle % 64u;
  bool quiet = ph < 8u;
  bool rst = (cycle < 4u) || ((cycle % 149u) >= 70u && (cycle % 149u) < 73u) ||
             ((cycle % 271u) >= 190u && (cycle % 271u) < 192u);
  if (!quiet) {
    uint64_t z = iq_prng64(rs);
    unsigned conflict_hot = (cycle / 10u) % 16u;
    tag = ((conflict_hot * 16u + ((z >> 3) & 7u)) & 0xfffu) << 4;
    if ((cycle % 23u) < 14u) tag = (static_cast<uint32_t>(conflict_hot) << 4) ^ 0x500u ^ static_cast<uint32_t>((z >> 7) & 0x70u);
    reqm = ((z & 15u) < 13u) ? 0xffffu : static_cast<unsigned>((z >> 32) & 0xffffu);
    op = static_cast<unsigned>((z >> 5) & 3u);
    setv = ((cycle / 5u) % 4u);
    prio = static_cast<unsigned>((z >> 16) & 0xffu);
    cc = static_cast<unsigned>((z >> 24) & 0xffu);
    hint = static_cast<unsigned>((cycle + (z & 3u)) & 0xfu);
    mode = static_cast<unsigned>((cycle / 3u + ((z >> 40) & 3u)) & 7u);
    fl = ((cycle % 37u) < 4u || ((z >> 48) & 31u) == 0u) ? 1u : 0u;
    data = static_cast<uint32_t>((z >> 11) ^ (cycle * 0x85ebca6bu));
  } else {
    reqm = 0u;
    fl = 0u;
  }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst);
  dut.set_in_req_mask(reqm);
  dut.set_in_op(op);
  dut.set_in_set(setv);
  dut.set_in_tag(tag);
  dut.set_in_data(data);
  dut.set_in_prio(prio);
  dut.set_in_credit_ctl(cc);
  dut.set_in_way_hint(hint);
  dut.set_in_flush(fl);
  dut.set_in_mode(mode);
}
'''
    return pre + c0.replace('MODEL', model_cls) + c1.replace('MODEL', model_cls)
