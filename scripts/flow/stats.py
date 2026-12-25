#!/usr/bin/env python3
"""Paired statistics over flow measurement JSONL for PM-1225-IND01.

Usage:
    python3 stats.py path [path ...]   # JSONL files, or '-' for stdin

Each non-blank JSONL line is one arm measurement with keys:
    phase    'aa' | 'main' | 'confirm'
    block    int
    case     str
    policy   'strict' | 'cycles' | 'retire'
    arm      str
    baseline str   (reference arm name in the block)
    wall_ns  int   (>0, dispatch-to-last-exit wall time)
    span_ns  int   (>0, steady interval duration)
    items    dict  {app: latency_ns int >= 0}, non-empty
    cycles   int   (>=0, fixed workload cycles for case+policy)

Pairing is strictly within (phase, block, case, policy). `case` + `policy`
is a fixed workload group (same item app set and same `cycles` on every row).
Nothing is ever aggregated across different policies.

Conventions:
  wall_ratio   = arm.wall_ns / baseline.wall_ns      (<1: arm is faster)
  wall_speedup = baseline.wall_ns / arm.wall_ns      (>1: arm is faster)
  effect sign  = +1 candidate faster, -1 candidate slower, 0 unchanged
                 (sign of -median paired relative wall delta).
  aa_noise_max = max over A/A blocks/non-baseline arms of
                 abs(arm.wall_ns / baseline.wall_ns - 1.0) for the same
                 (case, policy) (null when no A/A blocks exist for it).

On any schema/pairing/workload error: nothing is written to stdout, a
diagnostic goes to stderr, and the exit status is nonzero.
"""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict

PHASES = ('aa', 'main', 'confirm')
POLICIES = ('strict', 'cycles', 'retire')
REQUIRED_KEYS = (
    'phase', 'block', 'case', 'policy', 'arm', 'baseline',
    'wall_ns', 'span_ns', 'items', 'cycles',
)


class StatsError(ValueError):
    """Invalid input rows or invalid paired workload structure."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_int(row, key, minimum, where):
    value = row[key]
    if not _is_int(value) or value < minimum:
        raise StatsError(f'{where}: {key} must be int >= {minimum}, got {value!r}')


def _check_str(row, key, where):
    value = row[key]
    if not isinstance(value, str) or not value:
        raise StatsError(f'{where}: {key} must be a non-empty string, got {value!r}')


def validate_row(obj, where):
    if not isinstance(obj, dict):
        raise StatsError(f'{where}: row must be a JSON object')
    missing = [k for k in REQUIRED_KEYS if k not in obj]
    if missing:
        raise StatsError(f'{where}: missing keys {missing}')
    if obj['phase'] not in PHASES:
        raise StatsError(f"{where}: invalid phase {obj['phase']!r}")
    if obj['policy'] not in POLICIES:
        raise StatsError(f"{where}: invalid policy {obj['policy']!r}")
    for key in ('case', 'arm', 'baseline'):
        _check_str(obj, key, where)
    _check_int(obj, 'block', -2**63, where)
    _check_int(obj, 'wall_ns', 1, where)
    _check_int(obj, 'span_ns', 1, where)
    _check_int(obj, 'cycles', 0, where)
    items = obj['items']
    if not isinstance(items, dict) or not items:
        raise StatsError(f'{where}: items must be a non-empty dict')
    for app, lat in items.items():
        if not isinstance(app, str) or not app:
            raise StatsError(f'{where}: item app names must be non-empty strings')
        if not _is_int(lat) or lat < 0:
            raise StatsError(f'{where}: items[{app!r}] latency must be int >= 0, got {lat!r}')
    return obj


def load_rows(paths):
    rows = []

    def consume(stream, label):
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            where = f'{label}:{lineno}'
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise StatsError(f'{where}: invalid JSON: {exc}') from exc
            rows.append(validate_row(obj, where))

    for path in paths:
        if path == '-':
            consume(sys.stdin, '<stdin>')
        else:
            with open(path, 'r', encoding='utf-8') as fh:
                consume(fh, path)
    if not rows:
        raise StatsError('no measurement rows found')
    return rows


def _percentile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def _spread(vals):
    s = sorted(float(v) for v in vals)
    med = float(statistics.median(s))
    q1 = _percentile(s, 0.25)
    q3 = _percentile(s, 0.75)
    mad = float(statistics.median(abs(v - med) for v in s))
    return {
        'min': s[0], 'q1': q1, 'median': med, 'q3': q3, 'max': s[-1],
        'iqr': q3 - q1, 'mad': mad,
    }


def _effect_sign(rel_delta_median):
    # rel_delta < 0 means candidate faster (improvement +1).
    if rel_delta_median < 0.0:
        return 1
    if rel_delta_median > 0.0:
        return -1
    return 0


def _item_medians(rows, apps):
    return {
        app: float(statistics.median(r['items'][app] for r in rows))
        for app in apps
    }


def _arm_phase_stats(rows_by_block, block_ids, arm, apps):
    rows = [rows_by_block[b][arm] for b in block_ids]
    n_apps = len(apps)
    wall_tp = [n_apps * 1e9 / r['wall_ns'] for r in rows]
    steady_tp = [n_apps * 1e9 / r['span_ns'] for r in rows]
    span_med = float(statistics.median(r['span_ns'] for r in rows))
    return {
        'wall_ns_median': float(statistics.median(r['wall_ns'] for r in rows)),
        'span_ns_median': span_med,
        'steady_interval_ns': span_med,
        'wall_throughput_apps_per_s': float(statistics.median(wall_tp)),
        'wall_throughput_apps_per_s_min': min(wall_tp),
        'wall_throughput_apps_per_s_max': max(wall_tp),
        'steady_throughput_apps_per_s': float(statistics.median(steady_tp)),
        'item_latency_medians_ns': _item_medians(rows, apps),
    }


def _paired_comparison(rows_by_block, block_ids, arm, ref, apps):
    cand_rows = [rows_by_block[b][arm] for b in block_ids]
    ref_rows = [rows_by_block[b][ref] for b in block_ids]
    wall_ratios = [c['wall_ns'] / r['wall_ns'] for c, r in zip(cand_rows, ref_rows)]
    wall_speedups = [r['wall_ns'] / c['wall_ns'] for c, r in zip(cand_rows, ref_rows)]
    wall_deltas = [c['wall_ns'] - r['wall_ns'] for c, r in zip(cand_rows, ref_rows)]
    wall_rel = [d / r['wall_ns'] for d, r in zip(wall_deltas, ref_rows)]
    span_ratios = [c['span_ns'] / r['span_ns'] for c, r in zip(cand_rows, ref_rows)]
    span_deltas = [c['span_ns'] - r['span_ns'] for c, r in zip(cand_rows, ref_rows)]
    span_rel = [d / r['span_ns'] for d, r in zip(span_deltas, ref_rows)]

    wins = sum(1 for c, r in zip(cand_rows, ref_rows) if c['wall_ns'] < r['wall_ns'])
    losses = sum(1 for c, r in zip(cand_rows, ref_rows) if c['wall_ns'] > r['wall_ns'])
    ties = len(cand_rows) - wins - losses
    span_wins = sum(1 for c, r in zip(cand_rows, ref_rows) if c['span_ns'] < r['span_ns'])
    n = len(cand_rows)

    item_ratio_med = {}
    item_delta_med = {}
    for app in apps:
        ratios = [
            c['items'][app] / r['items'][app]
            for c, r in zip(cand_rows, ref_rows) if r['items'][app] > 0
        ]
        item_ratio_med[app] = float(statistics.median(ratios)) if ratios else None
        item_delta_med[app] = float(statistics.median(
            c['items'][app] - r['items'][app] for c, r in zip(cand_rows, ref_rows)
        ))

    rel_med = float(statistics.median(wall_rel))
    return {
        'arm': arm,
        'baseline': ref,
        'blocks': list(block_ids),
        'block_count': n,
        'wall_ratio_median': float(statistics.median(wall_ratios)),
        'wall_ratio_iqr': _spread(wall_ratios)['iqr'],
        'wall_ratio_spread': _spread(wall_ratios),
        'wall_speedup_median': float(statistics.median(wall_speedups)),
        'wall_speedup_spread': _spread(wall_speedups),
        'wall_delta_ns_median': float(statistics.median(wall_deltas)),
        'wall_rel_delta_median': rel_med,
        'effect_sign': _effect_sign(rel_med),
        'span_ratio_median': float(statistics.median(span_ratios)),
        'span_ratio_spread': _spread(span_ratios),
        'span_delta_ns_median': float(statistics.median(span_deltas)),
        'span_rel_delta_median': float(statistics.median(span_rel)),
        'steady_interval_ns': float(statistics.median(r['span_ns'] for r in cand_rows)),
        'baseline_steady_interval_ns': float(statistics.median(r['span_ns'] for r in ref_rows)),
        'wins': wins,
        'losses': losses,
        'ties': ties,
        'win_rate': wins / n,
        'span_wins': span_wins,
        'wall_throughput_apps_per_s_median': float(statistics.median(
            len(apps) * 1e9 / c['wall_ns'] for c in cand_rows
        )),
        'baseline_throughput_apps_per_s_median': float(statistics.median(
            len(apps) * 1e9 / r['wall_ns'] for r in ref_rows
        )),
        'item_latency_medians_ns': _item_medians(cand_rows, apps),
        'baseline_item_latency_medians_ns': _item_medians(ref_rows, apps),
        'item_latency_ratio_medians': item_ratio_med,
        'item_latency_delta_ns_medians': item_delta_med,
    }


def _aa_summary(rows_by_block, block_ids, ref_by_block):
    wall_devs = []
    span_devs = []
    pairs = {}
    for b in block_ids:
        ref = ref_by_block[b]
        for arm in sorted(rows_by_block[b]):
            if arm == ref:
                continue
            r = rows_by_block[b][arm]
            base = rows_by_block[b][ref]
            wr = r['wall_ns'] / base['wall_ns']
            sr = r['span_ns'] / base['span_ns']
            wall_devs.append(abs(wr - 1.0))
            span_devs.append(abs(sr - 1.0))
            pairs.setdefault(arm, []).append(wr)
    if not wall_devs:
        return None
    return {
        'present': True,
        'blocks': list(block_ids),
        'block_count': len(block_ids),
        'aa_noise_max': max(wall_devs),
        'aa_span_noise_max': max(span_devs),
        'pairs': [
            {
                'arm': arm,
                'paired_wall_ratio_median': float(statistics.median(vals)),
                'paired_wall_ratio_spread': _spread(vals),
                'block_count': len(vals),
            }
            for arm, vals in sorted(pairs.items())
        ],
    }


def analyze(rows, sources=None):
    blocks = {}
    workload = {}
    for idx, raw in enumerate(rows):
        row = validate_row(raw, f'row[{idx}]')
        gkey = (row['case'], row['policy'])
        app_set = frozenset(row['items'])
        if gkey not in workload:
            workload[gkey] = (app_set, row['cycles'])
        else:
            exp_apps, exp_cycles = workload[gkey]
            if app_set != exp_apps:
                raise StatsError(
                    f'inconsistent workload for case={row["case"]!r} '
                    f'policy={row["policy"]!r}: item app set differs'
                )
            if row['cycles'] != exp_cycles:
                raise StatsError(
                    f'inconsistent workload for case={row["case"]!r} '
                    f'policy={row["policy"]!r}: cycles {row["cycles"]} != {exp_cycles}'
                )
        bkey = (row['phase'], row['block'], row['case'], row['policy'])
        block_map = blocks.setdefault(bkey, {})
        if row['arm'] in block_map:
            raise StatsError(
                f'duplicated row for phase={row["phase"]} block={row["block"]} '
                f'case={row["case"]!r} policy={row["policy"]} arm={row["arm"]!r}'
            )
        block_map[row['arm']] = row

    # Validate individual blocks and group them by (case, policy, phase).
    phase_blocks = defaultdict(list)
    ref_by_block = {}
    for (phase, block, case, policy), rows_by_arm in sorted(blocks.items()):
        baselines = {r['baseline'] for r in rows_by_arm.values()}
        if len(baselines) != 1:
            raise StatsError(
                f'incomplete/inconsistent baseline in phase={phase} block={block} '
                f'case={case!r} policy={policy}: {sorted(baselines)}'
            )
        ref = next(iter(baselines))
        if ref not in rows_by_arm:
            raise StatsError(
                f'incomplete block phase={phase} block={block} case={case!r} '
                f'policy={policy}: reference arm {ref!r} missing'
            )
        if len(rows_by_arm) < 2:
            raise StatsError(
                f'incomplete block phase={phase} block={block} case={case!r} '
                f'policy={policy}: fewer than 2 arms'
            )
        if phase == 'aa':
            if ref == 'repeat' or set(rows_by_arm) != {ref, 'repeat'}:
                raise StatsError(
                    f'invalid A/A arms in block={block} case={case!r} policy={policy}: '
                    'expected only the named reference and its repeat'
                )
        ref_by_block[(phase, block, case, policy)] = ref
        phase_blocks[(case, policy, phase)].append((block, rows_by_arm))

    # Validate completeness across blocks of the same (case, policy, phase).
    phase_info = {}
    for (case, policy, phase), blist in sorted(phase_blocks.items()):
        blist.sort(key=lambda x: x[0])
        first_arms = set(blist[0][1])
        first_ref = ref_by_block[(phase, blist[0][0], case, policy)]
        for block_id, rows_by_arm in blist:
            if set(rows_by_arm) != first_arms:
                missing = sorted(first_arms - set(rows_by_arm))
                extra = sorted(set(rows_by_arm) - first_arms)
                raise StatsError(
                    f'incomplete block set for case={case!r} policy={policy} phase={phase} '
                    f'block={block_id}: missing arms {missing}, extra arms {extra}'
                )
            ref = ref_by_block[(phase, block_id, case, policy)]
            if ref != first_ref:
                raise StatsError(
                    f'inconsistent reference arm for case={case!r} policy={policy} '
                    f'phase={phase} block={block_id}: {ref!r} != {first_ref!r}'
                )
        block_ids = [b for b, _ in blist]
        rows_by_block = {b: rows_by_arm for b, rows_by_arm in blist}
        refs = {b: ref_by_block[(phase, b, case, policy)] for b in block_ids}
        phase_info[(case, policy, phase)] = (block_ids, rows_by_block, first_ref, refs)

    group_keys = sorted({(c, p) for (c, p, _ph) in phase_info})
    out_groups = []
    for case, policy in group_keys:
        app_set, cycles = workload[(case, policy)]
        apps = sorted(app_set)
        phases_out = {}
        for phase in PHASES:
            info = phase_info.get((case, policy, phase))
            if info is None:
                continue
            block_ids, rows_by_block, ref, refs = info
            arm_names = sorted(rows_by_block[block_ids[0]])
            phases_out[phase] = {
                'blocks': list(block_ids),
                'block_count': len(block_ids),
                'baseline': ref,
                'arms': {
                    arm: _arm_phase_stats(rows_by_block, block_ids, arm, apps)
                    for arm in arm_names
                },
            }

        aa_info = phase_info.get((case, policy, 'aa'))
        aa = None
        aa_noise_max = None
        if aa_info is not None:
            aa = _aa_summary(aa_info[1], aa_info[0], aa_info[3])
            aa_noise_max = aa['aa_noise_max']

        main_info = phase_info.get((case, policy, 'main'))
        confirm_info = phase_info.get((case, policy, 'confirm'))
        cand_set = set()
        if main_info is not None:
            cand_set.update(
                a for a in main_info[1][main_info[0][0]] if a != main_info[2]
            )
        if confirm_info is not None:
            cand_set.update(
                a for a in confirm_info[1][confirm_info[0][0]] if a != confirm_info[2]
            )

        comparisons = []
        confirm_checked = 0
        confirm_coherent_count = 0
        for cand in sorted(cand_set):
            main_cmp = None
            confirm_cmp = None
            if main_info is not None and cand in main_info[1][main_info[0][0]]:
                main_cmp = _paired_comparison(
                    main_info[1], main_info[0], cand, main_info[2], apps
                )
            if confirm_info is not None and cand in confirm_info[1][confirm_info[0][0]]:
                confirm_cmp = _paired_comparison(
                    confirm_info[1], confirm_info[0], cand, confirm_info[2], apps
                )

            if main_cmp is not None:
                if aa_noise_max is not None:
                    rels = []
                    for b in main_info[0]:
                        r = main_info[1][b][cand]['wall_ns']
                        base = main_info[1][b][main_info[2]]['wall_ns']
                        rels.append((base - r) / base)
                    main_cmp['wins_beyond_aa_noise'] = sum(
                        1 for imp in rels if imp > aa_noise_max
                    )
                else:
                    main_cmp['wins_beyond_aa_noise'] = None
                main_cmp['aa_noise_max'] = aa_noise_max
                main_cmp['exceeds_aa_noise'] = (
                    abs(main_cmp['wall_rel_delta_median']) > aa_noise_max
                    if aa_noise_max is not None else None
                )

            confirm_block = {
                'present': confirm_cmp is not None,
                'result': confirm_cmp,
                'main_effect_sign': main_cmp['effect_sign'] if main_cmp else None,
                'confirm_effect_sign': confirm_cmp['effect_sign'] if confirm_cmp else None,
                'sign_coherent': None,
                'confirm_blocks_matching_main_median_sign': None,
                'confirm_block_sign_match_rate': None,
                'aa_noise_max': aa_noise_max,
                'exceeds_aa_noise': (
                    abs(confirm_cmp['wall_rel_delta_median']) > aa_noise_max
                    if confirm_cmp is not None and aa_noise_max is not None else None
                ),
            }
            if main_cmp is not None and confirm_cmp is not None:
                ms = main_cmp['effect_sign']
                cs = confirm_cmp['effect_sign']
                confirm_block['sign_coherent'] = ms != 0 and ms == cs
                confirm_ids = confirm_info[0]
                c_rel = [
                    (confirm_info[1][b][cand]['wall_ns']
                     - confirm_info[1][b][confirm_info[2]]['wall_ns'])
                    / confirm_info[1][b][confirm_info[2]]['wall_ns']
                    for b in confirm_ids
                ]
                c_signs = [_effect_sign(v) for v in c_rel]
                matching = sum(1 for s in c_signs if ms != 0 and s == ms)
                confirm_block['confirm_blocks_matching_main_median_sign'] = matching
                confirm_block['confirm_block_sign_match_rate'] = matching / len(c_signs)
                confirm_checked += 1
                if confirm_block['sign_coherent']:
                    confirm_coherent_count += 1

            comparisons.append({
                'arm': cand,
                'phase': 'main' if main_cmp is not None else 'confirm',
                'main': main_cmp,
                'confirm': confirm_block,
            })

        out_groups.append({
            'case': case,
            'policy': policy,
            'apps': apps,
            'app_count': len(apps),
            'cycles': cycles,
            'aa': aa,
            'aa_noise_max': aa_noise_max,
            'phases': phases_out,
            'comparisons': comparisons,
            'confirm_sign_coherence': {
                'compared': confirm_checked,
                'coherent': confirm_coherent_count,
                'all_coherent': (confirm_coherent_count == confirm_checked
                                 if confirm_checked else None),
                'coherent_fraction': (confirm_coherent_count / confirm_checked
                                      if confirm_checked else None),
            },
        })

    return {
        'schema': 'ind01-flow-paired-stats-v1',
        'sources': list(sources) if sources is not None else None,
        'row_count': len(rows),
        'group_count': len(out_groups),
        'conventions': {
            'pairing': 'within (phase, block, case, policy) against block baseline arm',
            'no_cross_policy_aggregation': True,
            'wall_ratio': 'arm.wall_ns / baseline.wall_ns per block; <1 means arm faster',
            'wall_speedup': 'baseline.wall_ns / arm.wall_ns per block; >1 means arm faster',
            'effect_sign': '+1 candidate faster, -1 candidate slower, 0 unchanged',
            'steady_interval_ns': 'median span_ns (steady interval, excludes startup window)',
            'wall_throughput_apps_per_s': 'len(items) * 1e9 / wall_ns (median across blocks)',
            'aa_noise_max': 'max abs(paired A/A wall ratio - 1) in same (case, policy)',
        },
        'groups': out_groups,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='stats.py',
        description='Paired flow statistics from JSONL (machine JSON on stdout).',
    )
    parser.add_argument(
        'path', nargs='+',
        help='paired measurement JSONL file path(s); use - for stdin',
    )
    args = parser.parse_args(argv)
    try:
        rows = load_rows(args.path)
        result = analyze(rows, sources=args.path)
        payload = json.dumps(result, ensure_ascii=False, sort_keys=True)
    except (StatsError, OSError) as exc:
        print(f'stats.py: error: {exc}', file=sys.stderr)
        return 2
    sys.stdout.write(payload + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
