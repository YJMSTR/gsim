#!/usr/bin/env python3
"""Independent blind-test family: IndVision vector image-processing pipeline.

Self-contained module (stdlib built-ins only, no imports).
API:
  build() -> (top_name, firrtl_3_3_0_text, taps)
  stimulus(model_cls) -> C++ source for drive_class0 / drive_class1
"""


def _u(width, value):
    value = int(value)
    assert 0 <= value < (1 << width), (width, value)
    return f'UInt<{width}>({value})'


def _wadd(a, b, w):
    return f'bits(add({a}, {b}), {w - 1}, 0)'


def _wsub(a, b, w):
    return f'bits(sub({a}, {b}), {w - 1}, 0)'


def _wmul(a, b, w):
    return f'bits(mul({a}, {b}), {w - 1}, 0)'


def _ext16(expr, hi, lo):
    b = hi - lo + 1
    assert 0 < b <= 16
    if b == 16:
        return f'bits({expr}, 15, 0)'
    return f'cat({_u(16 - b, 0)}, bits({expr}, {hi}, {lo}))'


def _rotl32(expr, r):
    return f'cat(bits({expr}, {31 - r}, 0), bits({expr}, 31, {32 - r}))'


TOP_NAME = 'IndVision'
TAP_NAME = 'IndVisionTap'
N_LANES = 128
TAPS = [(TAP_NAME, [('x', 32, 'in'), ('ch', 8, 'in'), ('y', 16, 'out')])]


def _neighbors(i):
    row, col = divmod(i, 16)
    return (
        row * 16 + (col - 1) % 16,          # l
        row * 16 + (col + 1) % 16,          # r
        ((row - 1) % 8) * 16 + col,         # u
        ((row + 1) % 8) * 16 + col,         # d
        ((row - 1) % 8) * 16 + (col - 1) % 16,  # ul
        ((row - 1) % 8) * 16 + (col + 1) % 16,  # ur
        ((row + 1) % 8) * 16 + (col - 1) % 16,  # dl
        ((row + 1) % 8) * 16 + (col + 1) % 16,  # dr
    )


def _emit_pass1(L):
    """Register state and lane-local pixel/contrast/sharpen/Sobel cones."""
    for k in range(8):
        L.append(f'    node g_me{k} = eq(mode, {_u(3, k)})')
    for i in range(N_LANES):
        L.append(f'    regreset px{i} : UInt<16>, clock, reset, {_u(16, (0x1200 + i * 977) & 0xffff)}')
        L.append(f'    regreset lp{i} : UInt<16>, clock, reset, {_u(16, (0x1000 + i * 733) & 0xffff)}')
        L.append(f'    regreset hp{i} : UInt<16>, clock, reset, {_u(16, (i * 191) & 0xffff)}')
        L.append(f'    regreset ed{i} : UInt<16>, clock, reset, {_u(16, (i * 37) & 0xffff)}')
    L.append(f'    regreset gagr : UInt<16>, clock, reset, {_u(16, 0x8000)}')
    L.append(f'    regreset gframe : UInt<32>, clock, reset, {_u(32, 0)}')
    for k in range(4):
        L.append(f'    regreset tq{k} : UInt<16>, clock, reset, {_u(16, 0x3300 + 71 * k)}')

    L.append(f'    node g_gain16 = cat({_u(4, 0)}, gain)')
    L.append('    node g_gmix = xor(g_gain16, gagr)')

    S = []
    for i in range(N_LANES):
        il, ir, iu, idn, iul, iur, idl, idr = _neighbors(i)
        N = []

        def n(suffix, expr):
            name = f'{suffix}_{i}'
            N.append(f'    node {name} = {expr}')
            return name

        b = n('b', f'bits(en_mask, {i % 16}, {i % 16})')
        pa = n('pa', f'mux({b}, pix0, pix1)')
        pb = n('pb', f'mux(g_me0, pix2, pix3)')
        pc = n('pc', f'mux(g_me1, {pa}, {pb})')
        ps = n('ps', _wadd(pc, _u(16, ((i * 131 + 17) ^ 0x5a5a) & 0xffff), 16))
        pd = n('pd', _wsub(ps, f'px{i}', 16))
        pe = n('pe', _wadd(ps, pd, 16))
        pf = n('pf', f'mux(in_valid, {pe}, {pc})')
        pg = n('pg', _wadd(pf, f'lp{i}', 16))
        ph = n('ph', _wsub(pg, f'hp{i}', 16))
        pj = n('pj', f'mux(g_me2, {ph}, {pf})')
        pk = n('pk', f'xor({pj}, {_u(16, (i * 4099 + 0x2718) & 0xffff)})')
        pxn = n('pxn', f'mux(g_me3, {pk}, {pj})')

        ns0 = n('ns0', _wadd(f'px{il}', f'px{ir}', 16))
        ns1 = n('ns1', _wadd(f'px{iu}', f'px{idn}', 16))
        ns2 = n('ns2', _wadd(f'px{iul}', f'px{iur}', 16))
        ns3 = n('ns3', _wadd(f'px{idl}', f'px{idr}', 16))
        ns4 = n('ns4', _wadd(ns0, ns1, 16))
        ns5 = n('ns5', _wadd(ns2, ns3, 16))
        ns6 = n('ns6', _wadd(ns4, ns5, 16))
        sum9 = n('sum9', f'add({ns6}, px{i})')
        mean = n('mean', _ext16(sum9, 15, 3))
        dev = n('dev', _wsub(f'px{i}', mean, 16))
        dneg = n('dneg', _wsub(mean, f'px{i}', 16))
        lt_d = n('ltd', f'lt(px{i}, {mean})')
        adev = n('adev', f'mux({lt_d}, {dneg}, {dev})')
        gc = n('gc', f'mul(bits({adev}, 7, 0), gain)')
        gs = n('gs', f'bits({gc}, 15, 0)')
        cadj = n('cadj', _wadd(mean, gs, 16))
        cmix = n('cmix', f'mux(g_me4, {cadj}, {mean})')
        lpd = n('lpd', _wsub(cmix, f'lp{i}', 16))
        lps = n('lps', _ext16(lpd, 15, 2))
        lpn = n('lpn', _wadd(f'lp{i}', lps, 16))

        lapl = n('lapl', _wadd(f'px{il}', f'px{ir}', 16))
        lapu = n('lapu', _wadd(f'px{iu}', f'px{idn}', 16))
        lapc = n('lapc', _wadd(lapl, lapu, 16))
        lap4 = n('lap4', _wmul(f'px{i}', _u(16, 4), 16))
        lap = n('lap', _wsub(lap4, lapc, 16))
        lapa = n('lapa', _ext16(lap, 14, 1))
        usm = n('usm', _wadd(cmix, lapa, 16))
        ush = n('ush', _wsub(usm, f'hp{i}', 16))
        ush2 = n('ush2', _wmul(ush, _u(16, 3 + (i % 5)), 16))
        ush3 = n('ush3', _ext16(ush2, 15, 3))
        shp = n('shp', _wadd(usm, ush3, 16))

        gxa = n('gxa', _wadd(f'px{iur}', f'px{idr}', 16))
        gxb = n('gxb', _wadd(f'px{ir}', f'px{ir}', 16))
        gxc = n('gxc', _wadd(gxa, gxb, 16))
        gxd = n('gxd', _wadd(f'px{iul}', f'px{idl}', 16))
        gxe = n('gxe', _wadd(f'px{il}', f'px{il}', 16))
        gxf = n('gxf', _wadd(gxd, gxe, 16))
        gx = n('gx', _wsub(gxc, gxf, 16))
        gxn = n('gxn', _wsub(gxf, gxc, 16))
        gxgt = n('gxgt', f'lt({gxc}, {gxf})')
        gxabs = n('gxabs', f'mux({gxgt}, {gxn}, {gx})')
        gya = n('gya', _wadd(f'px{idl}', f'px{idr}', 16))
        gyb = n('gyb', _wadd(f'px{idn}', f'px{idn}', 16))
        gyc = n('gyc', _wadd(gya, gyb, 16))
        gyd = n('gyd', _wadd(f'px{iul}', f'px{iur}', 16))
        gye = n('gye', _wadd(f'px{iu}', f'px{iu}', 16))
        gyf = n('gyf', _wadd(gyd, gye, 16))
        gy = n('gy', _wsub(gyc, gyf, 16))
        gyn = n('gyn', _wsub(gyf, gyc, 16))
        gygt = n('gygt', f'lt({gyc}, {gyf})')
        gyabs = n('gyabs', f'mux({gygt}, {gyn}, {gy})')
        gmag = n('gmag', _wadd(gxabs, gyabs, 16))
        eover = n('eover', f'gt({gmag}, edge_thr)')
        eout = n('eout', f'mux({eover}, {shp}, {cmix})')
        hps = n('hps', _wadd(f'hp{i}', usm, 16))
        lpen = n('lpen', f'and(in_valid, {b})')
        pxen = n('pxen', f'or(in_valid, {eover})')
        eds = n('eds', _wadd(f'ed{i}', gmag, 16))
        edr = n('edr', _ext16(eds, 14, 1))
        edn = n('edn', f'mux(in_valid, {edr}, ed{i})')

        L.extend(N)
        S.append(dict(pxn=pxn, mean=mean, lpn=lpn, cmix=cmix, usm=usm, shp=shp,
                      gmag=gmag, eover=eover, eout=eout, hps=hps, lpen=lpen,
                      pxen=pxen, edn=edn, edr=edr, cadj=cadj))
    return S


def _emit_pass2(L, S):
    """Cross-lane sharpened-neighborhood diffusion, adaptive AGC feedback and reg updates."""
    words_a, words_b = [], []
    for i in range(N_LANES):
        s = S[i]
        il, ir, iu, idn, iul, iur, idl, idr = _neighbors(i)
        shp, gmag, eover, eout = s['shp'], s['gmag'], s['eover'], s['eout']
        mean, usm = s['mean'], s['usm']
        N = []

        def n(suffix, expr):
            name = f'{suffix}_{i}'
            N.append(f'    node {name} = {expr}')
            return name

        exa = n('exa', f'xor({eout}, px{ir})')
        exb = n('exb', _wadd(exa, f'px{idn}', 16))
        exc = n('exc', f'mux({eover}, {exb}, {eout})')
        pxe = n('pxe', _wadd(s['pxn'], exc, 16))
        pxm = n('pxm', f'mux(g_me5, {pxe}, {s["pxn"]})')
        shq = n('shq', _wadd(eout, s['edr'], 16))
        shq2 = n('shq2', f'xor({shq}, hp{i})')
        shq3 = n('shq3', f'cat({_u(16, 0)}, {shq2})')

        csa = n('csa', _wadd(S[il]['shp'], S[ir]['shp'], 16))
        csb = n('csb', _wadd(S[iu]['shp'], S[idn]['shp'], 16))
        csc = n('csc', _wadd(csa, csb, 16))
        csd = n('csd', _wadd(csc, shp, 16))
        csm = n('csm', _ext16(csd, 14, 2))
        csv = n('csv', _wsub(shp, csm, 16))
        csg = n('csg', _wmul(csv, 'g_gmix', 16))
        css = n('css', _wadd(shp, csg, 16))
        csc1 = n('csc1', f'mux({eover}, {css}, {usm})')
        csc2 = n('csc2', f'mux(g_me7, {csc1}, {css})')
        tpa = n('tpa', _wadd(s['lpn'], csc2, 16))
        tpb = n('tpb', _wsub(f'lp{i}', mean, 16))
        tpc = n('tpc', _wadd(tpa, tpb, 16))
        tpd = n('tpd', _wmul(tpc, _u(16, 5 + (i % 3)), 16))
        tpe = n('tpe', _ext16(tpd, 15, 3))
        tpf = n('tpf', _wadd(tpe, f'hp{i}', 16))
        tpg = n('tpg', _wsub(tpf, f'px{il}', 16))
        tph = n('tph', _wadd(tpg, f'px{iu}', 16))
        tpi = n('tpi', f'mux(in_valid, {tph}, lp{i})')
        lp_next = n('lpnxt', f'mux({s["lpen"]}, {tpi}, lp{i})')

        hpa = n('hpa', _wadd(s['hps'], csc2, 16))
        hpb = n('hpb', _wsub(hpa, usm, 16))
        hpc = n('hpc', _ext16(hpb, 13, 2))
        hpd = n('hpd', _wadd(hpc, css, 16))
        hpe = n('hpe', _wadd(hpd, shq2, 16))
        hpf = n('hpf', f'mux(g_me3, {hpe}, {s["hps"]})')
        hp_next = n('hpnxt', f'mux(in_valid, {hpf}, hp{i})')

        era = n('era', _wadd(gmag, csg, 16))
        erb = n('erb', _wsub(era, mean, 16))
        erc = n('erc', f'mux({eover}, {era}, {erb})')
        erd = n('erd', _wadd(erc, s['edn'], 16))
        ere = n('ere', _ext16(erd, 15, 2))
        erf = n('erf', _wadd(ere, pxm, 16))
        edg = n('edg', f'xor({erf}, px{idn})')
        ed_next = n('ednxt', f'mux(in_valid, {edg}, ed{i})')

        pxr = n('pxr', _wadd(csc2, mean, 16))
        pxs = n('pxs', _wsub(pxr, exc, 16))
        pxt = n('pxt', _wadd(pxs, gmag, 16))
        pxu = n('pxu', _wmul(pxt, _u(16, 11), 16))
        pxv = n('pxv', _ext16(pxu, 15, 4))
        pxw = n('pxw', _wadd(pxv, pxm, 16))
        pxx = n('pxx', f'mux(g_me0, {pxw}, {csc2})')
        pxy = n('pxy', _wadd(pxx, tph, 16))
        pxz = n('pxz', f'mux({s["pxen"]}, {pxy}, px{i})')

        dga = n('dga', _wadd(S[iul]['shp'], S[iur]['shp'], 16))
        dgb = n('dgb', _wadd(S[idl]['shp'], S[idr]['shp'], 16))
        dgc = n('dgc', _wadd(dga, dgb, 16))
        dgm = n('dgm', _ext16(dgc, 14, 2))
        dgd = n('dgd', _wsub(csc2, dgm, 16))
        dge = n('dge', _wmul(dgd, _u(16, 3), 16))
        dgf = n('dgf', _wadd(csc2, dge, 16))
        dgg = n('dgg', _wadd(S[iu]['gmag'], S[idn]['gmag'], 16))
        dgh = n('dgh', _wadd(S[il]['gmag'], S[ir]['gmag'], 16))
        dgi = n('dgi', _wadd(dgg, dgh, 16))
        dgj = n('dgj', _ext16(dgi, 15, 2))
        dgk = n('dgk', _wadd(gmag, dgj, 16))
        dgl = n('dgl', f'gt({dgk}, edge_thr)')
        dgm2 = n('dgm2', f'mux({dgl}, {dgf}, {csc2})')
        dgn = n('dgn', _wsub(dgm2, f'lp{i}', 16))
        dgo = n('dgo', _wadd(dgn, f'px{i}', 16))
        dgp = n('dgp', _wmul(dgo, 'g_gmix', 16))
        dgq = n('dgq', _ext16(dgp, 15, 4))
        dgr = n('dgr', _wadd(dgq, mean, 16))
        dgs = n('dgs', f'mux({dgl}, {dgr}, {dgm2})')

        fna = n('fna', _wadd(dgs, f'ed{i}', 16))
        fnb = n('fnb', f'xor({fna}, hp{i})')
        fnc = n('fnc', f'cat({fnb}, {gmag})')
        fnd = n('fnd', _wadd(dgm2, s['cadj'], 16))
        fne = n('fne', _wsub(fnd, mean, 16))
        fnf = n('fnf', f'cat({dgs}, {fne})')
        fng = n('fng', f'xor({fnc}, {fnf})')
        fnh = n('fnh', _wadd(fng, shq3, 32))
        fni = n('fni', f'mux({dgl}, {fnh}, {fnc})')
        pxf1 = n('pxf1', f'mux({dgl}, {dgs}, {pxz})')
        px_next = n('pxnxt', f'mux({s["pxen"]}, {pxf1}, px{i})')

        L.extend(N)
        L.append(f'    connect px{i}, {px_next}')
        L.append(f'    connect lp{i}, {lp_next}')
        L.append(f'    connect hp{i}, {hp_next}')
        L.append(f'    connect ed{i}, {ed_next}')
        words_a.append(fni)
        words_b.append(fng)
    return words_a, words_b


def _butterflies(L, tag, words):
    cur = list(words)
    for st, stride in enumerate((64, 32, 16, 8, 4, 2, 1)):
        nxt = [None] * N_LANES
        for base in range(0, N_LANES, 2 * stride):
            for k in range(stride):
                ia, ib = base + k, base + k + stride
                a, b = cur[ia], cur[ib]
                bu = f'g_{tag}u{st}_{ia}'
                br = f'g_{tag}r{st}_{ia}'
                bd = f'g_{tag}d{st}_{ia}'
                bv = f'g_{tag}v{st}_{ib}'
                L.append(f'    node {bu} = {_wadd(a, b, 32)}')
                L.append(f'    node {br} = {_rotl32(b, (st * 3 + 5) % 24 + 3)}')
                L.append(f'    node {bd} = {_wsub(b, a, 32)}')
                L.append(f'    node {bv} = xor({br}, {bd})')
                nxt[ia], nxt[ib] = bu, bv
        cur = nxt
    return cur


def _sum_tree(L, tag, exprs):
    cur = list(exprs)
    w = 16
    lvl = 0
    while len(cur) > 1:
        nxt = []
        for j in range(0, len(cur), 2):
            name = f'g_{tag}s{lvl}_{j // 2}'
            L.append(f'    node {name} = add({cur[j]}, {cur[j + 1]})')
            nxt.append(name)
        cur = nxt
        w += 1
        lvl += 1
    return cur[0], w


def _emit_global(L, words_a, words_b):
    bf_a = _butterflies(L, 'a', words_a)
    bf_b = _butterflies(L, 'b', words_b)

    gsum, gw = _sum_tree(L, 'm', [f'gmag_{i}' for i in range(N_LANES)])
    L.append(f'    node g_gmean = bits({gsum}, {gw - 1}, 7)')
    lsum, lw = _sum_tree(L, 'l', [f'lp{i}' for i in range(N_LANES)])
    L.append(f'    node g_lmean = bits({lsum}, {lw - 1}, 7)')

    mags = [f'gmag_{i}' for i in range(N_LANES)]
    idxs = [_u(7, i) for i in range(N_LANES)]
    depth = 0
    while len(mags) > 1:
        nm, ni = [], []
        for j in range(0, len(mags), 2):
            ma, mb = mags[j], mags[j + 1]
            ia, ib = idxs[j], idxs[j + 1]
            g = f'g_pkgt{depth}_{j // 2}'
            m = f'g_pkmax{depth}_{j // 2}'
            ix = f'g_pkix{depth}_{j // 2}'
            L.append(f'    node {g} = gt({ma}, {mb})')
            L.append(f'    node {m} = mux({g}, {ma}, {mb})')
            L.append(f'    node {ix} = mux({g}, {ia}, {ib})')
            nm.append(m)
            ni.append(ix)
        mags, idxs = nm, ni
        depth += 1
    peak_m, peak_i = mags[0], idxs[0]

    L.append(f'    node g_aover = gt({peak_m}, edge_thr)')
    L.append(f'    node g_adec0 = {_wsub("gagr", _u(16, 8), 16)}')
    L.append(f'    node g_alt = lt(gagr, {_u(16, 256)})')
    L.append(f'    node g_adec = mux(g_alt, {_u(16, 256)}, g_adec0)')
    L.append(f'    node g_ainc0 = {_wadd("gagr", _u(16, 4), 16)}')
    L.append(f'    node g_agt = gt(gagr, {_u(16, 60000)})')
    L.append(f'    node g_ainc = mux(g_agt, {_u(16, 60000)}, g_ainc0)')
    L.append('    node g_agc1 = mux(g_aover, g_adec, g_ainc)')
    L.append('    node g_agc2 = mux(in_valid, g_agc1, gagr)')
    L.append('    connect gagr, g_agc2')
    L.append(f'    node g_gf0 = {_wadd("gframe", _u(32, 1), 32)}')
    L.append('    node g_gf1 = mux(in_valid, g_gf0, gframe)')
    L.append('    connect gframe, g_gf1')

    for k in range(4):
        tx = f'g_tapx{k}'
        tc = f'g_tapc{k}'
        tn = f'g_tqn{k}'
        tw = f'g_tqw{k}'
        L.append(f'    node {tx} = {_wadd(bf_a[k * 16], bf_b[k * 24], 32)}')
        L.append(f'    node {tc} = cat(mode, bits(en_mask, {k * 3 + 4}, {k * 3}))')
        L.append(f'    inst vtap{k} of {TAP_NAME}')
        L.append(f'    connect vtap{k}.x, {tx}')
        L.append(f'    connect vtap{k}.ch, {tc}')
        L.append(f'    node {tn} = mux(in_valid, vtap{k}.y, tq{k})')
        L.append(f'    connect tq{k}, {tn}')
        L.append(f'    node {tw} = cat({_u(16, 0)}, tq{k})')

    L.append(f'    node g_pi16 = cat({_u(9, 0)}, {peak_i})')
    L.append(f'    node g_pklo = xor({peak_m}, g_pi16)')
    L.append(f'    node g_pkw = cat(g_pklo, {peak_m})')
    L.append(f'    node g_lpw = cat(g_lmean, g_gmean)')
    L.append('    node g_o0a = xor(' + bf_a[0] + ', ' + bf_b[64] + ')')
    L.append(f'    node g_o0b = {_wadd("g_o0a", "g_tqw0", 32)}')
    L.append(f'    node g_o0c = xor(g_o0b, g_pkw)')
    L.append('    node g_o1a = xor(' + bf_a[17] + ', ' + bf_b[91] + ')')
    L.append(f'    node g_o1b = {_wadd("g_o1a", "g_tqw1", 32)}')
    L.append('    node g_o2a = xor(' + bf_a[33] + ', ' + bf_b[7] + ')')
    L.append(f'    node g_o2b = {_wadd("g_o2a", "g_tqw2", 32)}')
    L.append('    node g_o2c = xor(g_o2b, g_lpw)')
    L.append(f'    node g_gfr = cat(bits(gframe, 15, 0), bits(gframe, 31, 16))')
    L.append(f'    node g_o3a = {_wadd("g_gfr", bf_a[127], 32)}')
    L.append(f'    node g_o3b = {_wadd("g_o3a", "g_tqw3", 32)}')
    L.append('    node g_o3c = xor(g_o3b, g_pkw)')
    L.append('    connect out0, g_o0c')
    L.append('    connect out1, g_o1b')
    L.append('    connect out2, g_o2c')
    L.append('    connect out3, g_o3c')


def build():
    L = [
        'FIRRTL version 3.3.0',
        f'circuit {TOP_NAME} :',
        f'  extmodule {TAP_NAME} :',
        '    input x : UInt<32>',
        '    input ch : UInt<8>',
        '    output y : UInt<16>',
        f'    defname = {TAP_NAME}',
        f'  module {TOP_NAME} :',
        '    input clock : Clock',
        '    input reset : UInt<1>',
        '    input pix0 : UInt<16>',
        '    input pix1 : UInt<16>',
        '    input pix2 : UInt<16>',
        '    input pix3 : UInt<16>',
        '    input in_valid : UInt<1>',
        '    input mode : UInt<3>',
        '    input gain : UInt<12>',
        '    input edge_thr : UInt<16>',
        '    input en_mask : UInt<16>',
        '    output out0 : UInt<32>',
        '    output out1 : UInt<32>',
        '    output out2 : UInt<32>',
        '    output out3 : UInt<32>',
    ]
    S = _emit_pass1(L)
    wa, wb = _emit_pass2(L, S)
    _emit_global(L, wa, wb)
    n_nodes = sum(1 for line in L if line.startswith('    node '))
    assert 15000 <= n_nodes <= 35000, n_nodes
    return TOP_NAME, '\n'.join(L) + '\n', TAPS


def stimulus(model_cls):
    c0 = r'''
static inline uint64_t ind_vis_prng(uint64_t& s) {
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545f4914f6cdd1dULL;
}

static inline uint32_t ind_vis_scene(uint32_t x, uint32_t ea, uint32_t eb, uint32_t tex) {
  uint32_t v = 1400u + ((x * 53u + tex * 19u) & 0x3ffu);
  x &= 255u;
  if (x >= ea && x < ea + 44u) v += 44000u;
  if (x >= eb && x < eb + 26u) v += 19000u;
  if (x < ((ea + 230u) & 255u)) v += 600u;
  return v & 0xffffu;
}

static void drive_class0(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0x9e3779b97f4a7c15ULL;
  static uint32_t hold[4] = {1400u, 1500u, 1600u, 1700u};
  static uint32_t ea = 24u, eb = 140u;
  unsigned ph = cycle % 96u;
  bool hold_win = ph < 36u;
  bool rst = (cycle < 4u) || (cycle % 211u == 37u) || (cycle % 337u == 129u);
  unsigned in_valid = 1u, enm = 0xffffu, mode = 2u, gain = 0x200u, ethr = 0x1600u;
  uint32_t p[4];

  if (hold_win) {
    in_valid = (cycle % 12u == 0u) ? 1u : 0u;
    enm = (in_valid) ? (1u << ((cycle / 12u) % 16u)) : 0u;
    mode = 0u;
    gain = 0x180u;
    ethr = 0x7000u;
    for (unsigned k = 0; k < 4u; ++k) p[k] = hold[k];
  } else if (ph < 80u) {
    uint64_t z = ind_vis_prng(rs);
    ea = (ea + 3u + static_cast<unsigned>((z >> 4) & 3u)) & 255u;
    eb = (ea + 121u) & 255u;
    unsigned base = (cycle * 7u) & 255u;
    for (unsigned k = 0; k < 4u; ++k) {
      uint32_t v = ind_vis_scene(base + k * 4u, ea, eb, (cycle / 96u) & 7u);
      hold[k] = v;
      p[k] = v;
    }
    in_valid = 1u;
    enm = static_cast<unsigned>((z >> 16) & 0xffffu) | 0x0101u;
    mode = static_cast<unsigned>((z >> 8) % 8u);
    gain = static_cast<unsigned>(0x100u + ((z >> 24) & 0x1ffu));
    ethr = static_cast<unsigned>(0x0c00u + ((z >> 32) & 0x1fffu));
  } else {
    uint64_t z = ind_vis_prng(rs);
    ea = (ea + 9u) & 255u;
    eb = (ea + 121u) & 255u;
    unsigned base = (cycle * 19u) & 255u;
    for (unsigned k = 0; k < 4u; ++k) {
      uint32_t v = ind_vis_scene(base + k * 4u, ea, eb, (cycle / 13u) & 15u);
      hold[k] = v;
      p[k] = v ^ (static_cast<uint32_t>(z >> (k * 8u)) & 0x03ffu);
    }
    in_valid = 1u;
    enm = 0xffffu;
    mode = static_cast<unsigned>(4u + (cycle % 4u));
    gain = 0x3ffu;
    ethr = (cycle % 6u < 3u) ? 0x0200u : 0x5000u;
  }
  if (rst) { in_valid = 0u; enm = 0u; }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst);
  dut.set_pix0(p[0]); dut.set_pix1(p[1]); dut.set_pix2(p[2]); dut.set_pix3(p[3]);
  dut.set_in_valid(in_valid); dut.set_mode(mode); dut.set_gain(gain);
  dut.set_edge_thr(ethr); dut.set_en_mask(enm);
}
'''
    c1 = r'''
static void drive_class1(unsigned cycle, MODEL& dut) {
  static uint64_t rs = kSeed ^ 0xd1b54a32d192ed03ULL;
  static uint32_t tex_hold[4] = {9120u, 18430u, 27110u, 40120u};
  static uint32_t tseed = 17u;
  unsigned ph = cycle % 128u;
  bool burst = ph >= 96u;
  bool rst = (cycle < 3u) || (cycle % 263u == 61u) || (cycle % 419u == 211u);
  unsigned in_valid = 0u, enm = 0u, mode = 1u, gain = 0x210u, ethr = 0x9000u;
  uint32_t p[4];

  if (burst) {
    uint64_t z = ind_vis_prng(rs);
    if (ph == 96u) {
      tseed = static_cast<uint32_t>(z & 0xffffu) + 31u;
      for (unsigned k = 0; k < 4u; ++k) {
        uint32_t v = ind_vis_scene(cycle * 3u + k * 37u, (tseed & 255u), ((tseed >> 4) + 96u) & 255u, tseed);
        tex_hold[k] = v ^ static_cast<uint32_t>((k * 0x1111u) ^ tseed);
      }
    }
    for (unsigned k = 0; k < 4u; ++k) {
      uint32_t jitter = static_cast<uint32_t>((z >> (k * 9u)) & 0x3fu);
      p[k] = (tex_hold[k] + jitter) & 0xffffu;
    }
    in_valid = ((z >> 40) & 7u) != 0u ? 1u : 0u;
    enm = ((cycle / 4u) % 3u == 0u) ? 0xffffu : static_cast<unsigned>((z >> 12) & 0xffffu);
    mode = static_cast<unsigned>((z >> 3) & 7u);
    gain = static_cast<unsigned>((0x140u + ((z >> 20) & 0x2ffu)) & 0xfffu);
    ethr = static_cast<unsigned>((0x1000u + ((z >> 28) & 0x1fffu)) & 0xffffu);
  } else {
    // Long stationary texture windows: frozen pixel words and control, no valid writes.
    in_valid = 0u;
    enm = 0x0021u & ((cycle % 40u == 0u) ? 0xffffu : 0u);
    mode = 1u;
    gain = 0x210u;
    ethr = 0x9000u;
    for (unsigned k = 0; k < 4u; ++k) p[k] = tex_hold[k];
  }
  if (rst) { in_valid = 0u; enm = 0u; }
  dut.set_clock(cycle & 1u);
  dut.set_reset(rst);
  dut.set_pix0(p[0]); dut.set_pix1(p[1]); dut.set_pix2(p[2]); dut.set_pix3(p[3]);
  dut.set_in_valid(in_valid); dut.set_mode(mode); dut.set_gain(gain);
  dut.set_edge_thr(ethr); dut.set_en_mask(enm);
}
'''
    return c0.replace('MODEL', model_cls) + c1.replace('MODEL', model_cls)
