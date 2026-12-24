#!/usr/bin/env python3
"""Fail-closed statistics for one run.py paired-results directory."""
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

WAVE_FIELDS = (
    'n', 'instructions', 'packets', 'checks', 'fused', 'tail',
    'queued_frames', 'queued_instructions', 'dispatches', 'max_frames',
    'window', 'steps', 'advanced', 'fused_pairs', 'drains_started',
    'overlapped', 'outside_join', 'issue', 'columns', 'partial', 'launched',
)
TRACE_FIELDS = {'record_bytes', 'interleaved', 'equal_frames', 'trace', 'trace_path',
                'before_host', 'covered_drains'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    def object_no_duplicates(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, f'{path}: duplicate key {key}')
            out[key] = value
        return out

    def constant(value):
        raise ValueError(f'{path}: non-finite JSON number {value}')

    with path.open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=object_no_duplicates,
                         parse_constant=constant)


def integer(value, name, positive=False):
    require(type(value) is int and value >= (1 if positive else 0), name)
    return value


def one(pattern, text, tag):
    matches = re.findall(pattern, text, re.MULTILINE)
    require(len(matches) == 1, f'{tag}: log field {pattern}')
    return matches[0]


def log_int(field, text, tag):
    return int(one(rf'\b{field}=(\d+)', text, tag))


def validate_arm(root, row, summary, plan, frozen):
    tag = row['tag']
    label = tag.rsplit('-', 1)[1]
    folder = root / tag
    command = load(folder / 'command.json')
    require(load(folder / 'result.json') == row, f'{tag}: result mismatch')
    require(not (folder / 'trace.bin').exists(), f'{tag}: timed trace present')
    require(not TRACE_FIELDS.intersection(row), f'{tag}: trace fields present')

    cpus = summary['cpus']
    app, cycles = summary['app'], summary['cycles']
    argv, env = command['argv'], command['env']
    require(command.get('cpus') == cpus, f'{tag}: cpus mismatch')
    require(type(argv) is list and all(type(x) is str for x in argv), f'{tag}: argv')
    require(type(env) is dict and all(type(k) is str and type(v) is str
                                      for k, v in env.items()), f'{tag}: env')
    expected = ['-i', frozen['apps'][app]['path'], '--diff', frozen['nemu']['path'],
                '-b', '0', '-e', '0', '-C', str(cycles)]
    require(argv[1:] == expected, f'{tag}: workload arguments')
    if label in ('S', 'P'):
        executable = Path(summary['controls'][label]['path'])
    else:
        executable = Path(frozen['origin']['path'] if label == 'A' else Path(summary['build']) / 'wave')
    require(Path(argv[0]) == executable, f'{tag}: wrong executable')
    for key in ('TMPDIR', 'HOME', 'PWD'):
        require(Path(env[key]) == folder, f'{tag}: {key} path')
    require(env.get('GSIM_THREADS') == str(len(cpus)) and
            env.get('GSIM_MT_EXECUTOR') == 'dense' and
            env.get('GSIM_MT_CPU_AFFINITY') == 'auto', f'{tag}: executor')

    text = (folder / 'emu.log').read_text(encoding='utf-8', errors='replace')
    require('Difftest enabled.' in text and 'EXCEEDING CYCLE/INSTR LIMIT' in text,
            f'{tag}: incomplete log')
    require(not re.search(r'ABORT|Assertion failed|Refill test failed|different at pc|'
                          r'mismatch|failed to pin|ERROR|reset re-entry', text, re.I),
            f'{tag}: error in log')
    require(one(r'The image is (.+)$', text, tag) == argv[2], f'{tag}: image log path')
    require(one(r'The reference model is (.+)$', text, tag) == argv[4],
            f'{tag}: reference log path')
    require(one(r'^(?:emu|wave|schedule) compiled at .+$', text, tag).startswith(
        executable.name + ' '), f'{tag}: executable log identity')

    require(row['app'] == app and type(row['rc']) is int and row['rc'] == 0,
            f'{tag}: app/rc')
    wall = row['wall_s']
    require(type(wall) in (int, float) and math.isfinite(wall) and wall > 0,
            f'{tag}: wall_s')
    require(type(row['cpu_s']) in (int, float) and math.isfinite(row['cpu_s']) and
            row['cpu_s'] >= 0 and integer(row['rss_kib'], f'{tag}: rss', True) > 0,
            f'{tag}: resource fields')
    guest = integer(row['guest'], f'{tag}: guest', True)
    require(integer(row['cycles'], f'{tag}: cycles', True) == cycles, f'{tag}: cycles')
    require(row['pc'] == one(r'LIMIT at pc = (0x[0-9a-f]+)', text, tag) and
            guest == int(one(r'instrCnt = ([\d,]+)', text, tag).replace(',', '')) and
            cycles == int(one(r'cycleCnt = ([\d,]+)', text, tag).replace(',', '')) and
            row['host_ms'] == int(one(r'Host time spent: ([\d,]+)ms', text, tag).replace(',', '')),
            f'{tag}: common log fields')
    integer(row['host_ms'], f'{tag}: host_ms')
    require(type(row['hz']) in (int, float) and
            math.isclose(row['hz'], cycles / wall, rel_tol=1e-12, abs_tol=0.0),
            f'{tag}: hz')

    if label == 'S':
        require(not set(env).intersection({'GSIM_WAVE', 'DIFFTEST_N', 'GSIM_DIFF_BATCH'}) and
                not any(field in row for field in WAVE_FIELDS) and
                log_int('workers', text, tag) == len(cpus), f'{tag}: midterm control')
        return
    if label == 'A':
        require(env.get('GSIM_WAVE') == '0' and env.get('GSIM_OVERLAP') == '0' and
                env.get('GSIM_DIFF_BATCH') == '0' and 'DIFFTEST_N' not in env and
                not any(field in row for field in WAVE_FIELDS), f'{tag}: sealed-A fields')
        return

    require(all(field in row for field in WAVE_FIELDS), f'{tag}: incomplete wave fields')
    values = {field: integer(row[field], f'{tag}: {field}') for field in WAVE_FIELDS}
    for field, value in values.items():
        require(log_int(field, text, tag) == value, f'{tag}: {field} log mismatch')
    require(env['GSIM_WAVE'] in ('1', '2') and
            all(env[key] in ('0', '1') for key in
                ('GSIM_OVERLAP', 'GSIM_DIFF_BATCH', 'GSIM_ISSUE', 'GSIM_COLUMNS', 'GSIM_STATE', 'GSIM_ROLL')),
            f'{tag}: environment domain')
    width = int(env['GSIM_WAVE'])
    n = int(env.get('DIFFTEST_N', '1'))
    require(n > 0 and values['window'] == width and values['n'] == n and
            values['checks'] > 0, f'{tag}: configuration')
    for key, setting in [('issue','GSIM_ISSUE'),('columns','GSIM_COLUMNS'),('partial','GSIM_STATE')]:
        require(values[key] == int(env[setting] == '1' and width > 0), f'{tag}: {key} configuration')
    require(values['overlapped'] <= values['drains_started'], f'{tag}: overlap counters')
    if n == 1:
        require(values['checks'] == values['packets'] and values['tail'] == 0,
                f'{tag}: N=1 checks')
    if n >= 64:
        require(values['checks'] == values['instructions'] // n + values['tail'],
                f'{tag}: N=64 checks')
    if env['GSIM_DIFF_BATCH'] == '1':
        require(values['queued_instructions'] > 0 and values['max_frames'] > 1,
                f'{tag}: batch counters')
    if width == 2:
        require(values['steps'] > 0 and
                values['advanced'] == plan['advance'] * values['steps'] and
                values['fused_pairs'] == plan['fused'] * values['steps'],
                f'{tag}: wave counters')
    else:
        require(width == 1 and not any(values[key] for key in
                ('steps', 'advanced', 'fused_pairs', 'outside_join')),
                f'{tag}: serial counters')
    if label != 'P':
        active = integer(row['preissue'], f'{tag}: preissue')
        require(active in (0, 1) and active == log_int('preissue', text, tag) and
                str(active) == env['GSIM_PREISSUE'] and row['front_ops'] == log_int('front_ops', text, tag)
                == active * plan['front_ops'], f'{tag}: preissue configuration')
        if label in ('R', 'C', 'B'):
            require(active == int(label == 'B'), f'{tag}: host cone enabled on wrong arm')
    if label in ('B', 'R', 'P'):
        require(n == 64 and width == 2 and env['GSIM_OVERLAP'] == '1' and
                env['GSIM_DIFF_BATCH'] == '1' and values['fused_pairs'] > 0 and
                values['advanced'] > 0 and values['outside_join'] > 0 and
                values['drains_started'] > 0 and values['overlapped'] > 0 and
                values['launched'] == values['steps'] and env['GSIM_ROLL']=='1',
                f'{tag}: full N=64 fused/overlap configuration')
    if label == 'C':
        require(n == 64 and width == 1 and env['GSIM_OVERLAP']=='1' and
                env['GSIM_DIFF_BATCH']=='1' and not values['launched'], f'{tag}: no-fusion configuration')


def exact_sign_flip(differences):
    """Two-sided enumeration of mean(ln(baseline/candidate)) sign flips."""
    observed = math.fsum(differences)
    threshold = abs(observed)
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        statistic = math.fsum(sign * value for sign, value in zip(signs, differences))
        extreme += abs(statistic) >= threshold
    permutations = 1 << len(differences)
    return extreme / permutations, extreme, permutations


def comparison(blocks, baseline, candidate):
    pairs = [(block[baseline]['wall_s'], block[candidate]['wall_s']) for block in blocks]
    differences = [math.log(base / cand) for base, cand in pairs]
    log_speedup = math.fsum(differences) / len(differences)
    wins = sum(cand < base for base, cand in pairs)
    ties = sum(cand == base for base, cand in pairs)
    p, extreme, permutations = exact_sign_flip(differences)
    return {
        'baseline': baseline, 'candidate': candidate, 'blocks': len(blocks),
        'paired_mean_log_speedup': log_speedup,
        'geomean_speedup': math.exp(log_speedup),
        'latency_reduction_pct': -100.0 * math.expm1(-log_speedup),
        'wins': wins, 'ties': ties, 'losses': len(blocks) - wins - ties,
        'win_fraction': wins / len(blocks),
        'p_exact': p, 'p_extreme': extreme, 'p_permutations': permutations,
    }


def analyze(directory, arm_string):
    require(re.fullmatch(r'[A-Z]{2,}', arm_string) is not None and
            len(set(arm_string)) == len(arm_string), 'arms must be unique uppercase labels')
    root = Path(directory).resolve()
    require(root.is_dir(), 'input must be a results directory')
    summary = load(root / 'results.json')
    require(type(summary) is dict and summary.get('mode') == 'paired', 'not paired results')
    require(type(summary.get('cpus')) is list and summary['cpus'] and
            all(type(cpu) is int and cpu >= 0 for cpu in summary['cpus']) and
            len(set(summary['cpus'])) == len(summary['cpus']), 'invalid cpus')
    integer(summary.get('cycles'), 'cycles', True)
    require(type(summary.get('build')) is str and summary['build'], 'invalid build')
    rows = summary.get('rows')
    require(type(rows) is list and rows, 'missing rows')

    selected = []
    seen = set()
    for index, row in enumerate(rows):
        require(type(row) is dict and type(row.get('tag')) is str, 'invalid row')
        match = re.fullmatch(r'(\d+)-([A-Z])', row['tag'])
        require(match and int(match[1]) == index and row['tag'] not in seen, 'invalid tag/order')
        seen.add(row['tag'])
        if match[2] in arm_string:
            selected.append(row)
    width = len(arm_string)
    require(selected and len(selected) % width == 0, 'incomplete selected blocks')
    blocks = []
    for offset in range(0, len(selected), width):
        block_rows = selected[offset:offset + width]
        labels = [row['tag'].rsplit('-', 1)[1] for row in block_rows]
        require(len(set(labels)) == width and set(labels) == set(arm_string),
                f'unbalanced block {offset // width}')
        blocks.append({row['tag'].rsplit('-', 1)[1]: row for row in block_rows})

    flat = [row for block in blocks for row in block.values()]
    app = flat[0].get('app')
    require(type(app) is str and app, 'invalid app')
    summary['app'] = app
    frozen = load(Path(__file__).resolve().parents[3] / 'evidence/frozen.json')
    require(app in frozen['apps'], 'unknown app')
    plan = load(Path(summary['build']) / 'plan.json')
    for label in set(arm_string) & {'S', 'P'}:
        meta = summary['controls'][label]
        file = Path(meta['path'])
        name = 'schedule' if label == 'S' else 'wave'
        require(file.name == name and file != Path(summary['build'])/'wave' and
                hashlib.sha256(file.read_bytes()).hexdigest() == meta['sha256']
                == load(file.parent/'build.json')['sha'][name], f'{label}: control binary changed')
    for row in flat:
        validate_arm(root, row, summary, plan, frozen)
    for field in ('app', 'rc', 'guest', 'cycles', 'pc'):
        require(all(row.get(field) == flat[0].get(field) for row in flat),
                f'cross-arm mismatch: {field}')
    present = [row['instructions'] for row in flat if 'instructions' in row]
    require(not present or all(value == present[0] for value in present),
            'cross-arm mismatch: instructions')

    per_arm = {}
    for label in arm_string:
        times = [block[label]['wall_s'] for block in blocks]
        total = math.fsum(times)
        per_arm[label] = {
            'n': len(times), 'median_wall_s': statistics.median(times),
            'total_wall_s': total, 'mean_wall_s': total / len(times),
            'throughput_hz': summary['cycles'] * len(times) / total,
        }

    baseline, candidate = arm_string[:2]
    pairs = [(baseline, candidate)] + [(reference, candidate) for reference in arm_string[2:]]
    covered = {frozenset(pair) for pair in pairs}
    for pair in itertools.combinations(arm_string, 2):
        if frozenset(pair) not in covered:
            pairs.append(pair)
            covered.add(frozenset(pair))
    return {
        'ok': True, 'app': app, 'cycles': summary['cycles'], 'blocks': len(blocks),
        'arms': per_arm,
        'comparisons': [comparison(blocks, base, cand) for base, cand in pairs],
        'assumptions': [
            'wall_s is elapsed process time; throughput_hz is cycles times runs divided by total wall_s.',
            'paired_mean_log_speedup is the mean over blocks of ln(baseline_wall_s/candidate_wall_s); geomean_speedup is its exponential.',
            'latency_reduction_pct is 100*(1-exp(-paired_mean_log_speedup)), a geometric-mean paired estimate.',
            'A win is strictly lower candidate wall_s; ties are not wins.',
            'p_exact is two-sided exact enumeration of all 2^blocks equally likely within-block sign flips of paired log speedup.',
            'The randomization test assumes independent blocks and exchangeable arm labels within each block under the sharp null of no arm effect.',
            'Pairwise p-values are unadjusted for multiplicity.',
        ],
    }


def main(argv):
    try:
        require(len(argv) == 3, 'usage: paired.py path/to/results-dir ABC')
        output = analyze(argv[1], argv[2])
        status = 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        output = {'ok': False, 'error': str(error) or type(error).__name__}
        status = 2
    print(json.dumps(output, separators=(',', ':'), allow_nan=False))
    return status


if __name__ == '__main__':
    sys.exit(main(sys.argv))
