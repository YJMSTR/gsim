#!/usr/bin/env python3
"""Independently audit run.py gate traces and replayed DiffTest counters."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

HEADER = struct.Struct('<8Q')
HEADER_NAMES = ('step', 'commits', 'fused', 'exceptions', 'interrupts', 'traps', 'order', 'staged')
EVENT_NAMES = ('sequence', 'bag', 'number')
TAGS = ('control', 'serial-cut', 'wave', 'window')


class Failure(Exception):
    def __init__(self, message, **detail):
        super().__init__(message)
        self.detail = dict(message=message, **detail)


def integer(obj, key, minimum=0):
    value = obj.get(key)
    if type(value) is not int or value < minimum:
        raise Failure('invalid integer', field=key, value=value)
    return value


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise Failure('unreadable or malformed JSON', path=str(path), cause=str(exc))


def load_case(root):
    summary = load_json(root / 'results.json')
    if not isinstance(summary, dict) or summary.get('mode') != 'gate':
        raise Failure('not a run.py gate output', path=str(root))
    rows = summary.get('rows')
    if not isinstance(rows, list):
        raise Failure('missing gate rows')
    by_tag = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('tag'), str):
            raise Failure('malformed gate row')
        if row['tag'] in by_tag:
            raise Failure('duplicate gate row', trace=row['tag'])
        by_tag[row['tag']] = row
    if set(by_tag) != set(TAGS):
        raise Failure('unexpected gate rows', expected=list(TAGS), actual=sorted(by_tag))
    size = integer(by_tag['control'], 'record_bytes', 1)
    build = Path(summary['build'])
    kinds = load_json(build/'build.json')['events']
    bank_bytes = integer(load_json(build/'plan.json'), 'width', 1)*16
    if kinds.count('v_difftest_InstrCommit') != 1 or size != HEADER.size + len(kinds)*24 + bank_bytes:
        raise Failure('unsupported trace record layout', record_bytes=size)
    cycles = integer(summary, 'cycles', 1)
    for tag, row in by_tag.items():
        integer(row, 'n', 1)
        integer(row, 'guest', 1)
        for key in ('instructions', 'fused', 'packets', 'checks'):
            integer(row, key, 1 if key in ('instructions', 'packets', 'checks') else 0)
        if integer(row, 'tail') not in (0, 1):
            raise Failure('invalid tail', trace=tag)
        if integer(row, 'record_bytes', 1) != size:
            raise Failure('record size differs from control', trace=tag)
        if integer(row, 'cycles', 1) != cycles:
            raise Failure('cycle count differs from summary', trace=tag)
        if tag != 'control':
            integer(row, 'equal_frames', 1)
    control = by_tag['control']
    if not isinstance(control.get('app'), str) or not isinstance(control.get('pc'), str):
        raise Failure('missing application or program counter metadata')
    for tag in TAGS[1:]:
        for key in ('app', 'pc', 'guest', 'cycles', 'instructions', 'packets', 'fused'):
            if by_tag[tag].get(key) != control.get(key):
                raise Failure('metadata differs from control', trace=tag, field=key)
    return by_tag, size, bank_bytes, HEADER.size + kinds.index('v_difftest_InstrCommit')*24 + 16


def difference(data, reference, frame, size, tag, bank_bytes):
    offset = next(i for i, (a, b) in enumerate(zip(data, reference)) if a != b)
    detail = dict(frame=frame, byte=offset, reference='control', candidate=tag,
                  reference_sha256=hashlib.sha256(reference).hexdigest(),
                  frame_sha256=hashlib.sha256(data).hexdigest())
    if offset < 64:
        detail.update(section='header', field=HEADER_NAMES[offset // 8])
    elif offset < size - bank_bytes:
        relative = offset - 64
        detail.update(section='events', event=relative // 24,
                      field=EVENT_NAMES[(relative % 24) // 8])
    else:
        relative = offset - (size - bank_bytes)
        detail.update(section='bank', bank=relative // 16,
                      half='ab'[(relative % 16) // 8])
    raise Failure('first differing frame', **detail)


def inspect_trace(root, tag, row, size, bank_bytes, commit_number, reference=None):
    path = root / tag / 'trace.bin'
    n = row['n']
    whole = hashlib.sha256()
    raw = dict(valid_slots=0, nFused=0, packets=0, interrupts=0)
    arch = dict(valid_slots=0, nFused=0, packets=0, interrupts=0)
    full_comparisons = pending = frames = 0
    previous = final = None
    try:
        with path.open('rb') as stream:
            file_bytes = os.fstat(stream.fileno()).st_size
            if file_bytes < size or file_bytes % size:
                raise Failure('truncated or empty trace', trace=tag, bytes=file_bytes,
                              record_bytes=size, frame=file_bytes // size + 1,
                              section='trace_length')
            ref = reference.open('rb') if reference else None
            try:
                while True:
                    data = stream.read(size)
                    other = ref.read(size) if ref else None
                    if not data:
                        if other:
                            raise Failure('first differing frame', frame=frames + 1,
                                          section='trace_length', reference='control', candidate=tag)
                        break
                    if len(data) != size:
                        raise Failure('truncated trace frame', trace=tag, frame=frames + 1)
                    if ref and len(other) != size:
                        raise Failure('first differing frame', frame=frames + 1,
                                      section='trace_length', reference='control', candidate=tag)
                    frames += 1
                    whole.update(data)
                    if ref and data != other:
                        difference(data, other, frames, size, tag, bank_bytes)
                    header = HEADER.unpack_from(data)
                    if header[0] != frames:
                        raise Failure('noncontiguous or skipped frame', trace=tag, frame=frames,
                                      section='header', field='step', step=header[0])
                    commits, fused, exceptions, interrupts, traps = header[1:6]
                    if exceptions or traps:
                        raise Failure('nonzero trap/exception is unsupported', trace=tag,
                                      frame=frames, exceptions=exceptions, traps=traps)
                    valid_slots = struct.unpack_from('<Q', data, commit_number)[0]
                    if valid_slots != commits:
                        raise Failure('commit count differs from valid slots', trace=tag,
                                      frame=frames, commits=commits, valid_slots=valid_slots)
                    if fused and not commits:
                        raise Failure('nFused without a valid commit slot', trace=tag, frame=frames)
                    raw['valid_slots'] += commits
                    raw['nFused'] += fused
                    raw['packets'] += bool(commits)
                    raw['interrupts'] += interrupts
                    if previous is not None:
                        old_commits, old_fused, old_interrupts = previous
                        arch['valid_slots'] += old_commits
                        arch['nFused'] += old_fused
                        arch['packets'] += bool(old_commits)
                        arch['interrupts'] += old_interrupts
                        if old_commits:
                            if n == 1:
                                full_comparisons += 1  # one architectural comparison per packet
                            else:
                                pending += old_commits + old_fused
                                crossings, pending = divmod(pending, n)
                                full_comparisons += bool(crossings)
                    previous = (commits, fused, interrupts)
                    final = dict(frame=frames, valid_slots=header[1], nFused=header[2],
                                 packets=int(bool(header[1])), interrupts=header[4])
            finally:
                if ref:
                    ref.close()
    except OSError as exc:
        raise Failure('unreadable trace', trace=tag, path=str(path), cause=str(exc))
    if frames < row['cycles']:
        raise Failure('fewer frames than executed cycles', trace=tag, frames=frames,
                      cycles=row['cycles'])
    tail = int(n > 1 and pending != 0)
    arch['instructions'] = arch['valid_slots'] + arch['nFused']
    replay = dict(arch, full_comparisons=full_comparisons,
                  comparisons=full_comparisons + tail,
                  pending_instructions=pending, tail=tail, n=n)
    expected = {'instructions': row['instructions'], 'nFused': row['fused'],
                'packets': row['packets'], 'comparisons': row['checks'], 'tail': row['tail']}
    for key, value in expected.items():
        if replay[key] != value:
            raise Failure('replayed counter differs from result.json', trace=tag, field=key,
                          replayed=replay[key], reported=value)
    if tag != 'control' and row['equal_frames'] != frames:
        raise Failure('equal_frames differs from audited frame count', trace=tag,
                      reported=row['equal_frames'], audited=frames)
    return dict(frames=frames, sha256=whole.hexdigest(), raw=raw,
                excluded_final=final, arch_diff=replay)


def audit_case(argument):
    root = Path(argument)
    rows, size, bank_bytes, commit_number = load_case(root)
    traces = {'control': inspect_trace(root, 'control', rows['control'], size, bank_bytes, commit_number)}
    comparisons = {}
    for tag in TAGS[1:]:
        traces[tag] = inspect_trace(root, tag, rows[tag], size, bank_bytes, commit_number,
                                    root / 'control' / 'trace.bin')
        comparisons[tag] = dict(reference='control', frames=traces[tag]['frames'], identical=True)
    control = rows['control']
    arch = traces['control']['arch_diff']
    window = traces['window']['arch_diff']
    return dict(path=str(root), ok=True, app=control['app'], frames=traces['control']['frames'],
                record_bytes=size,
                original=dict(instrCnt=control['guest'], cycleCnt=control['cycles'], pc=control['pc'],
                              instrCnt_minus_arch_diff=control['guest'] - arch['instructions']),
                arch_diff={key: arch[key] for key in ('instructions', 'valid_slots', 'nFused', 'packets')},
                window={key: window[key] for key in ('n', 'full_comparisons', 'comparisons',
                                                     'pending_instructions', 'tail')},
                traces=traces, comparisons=comparisons)


def validated_totals(cases):
    arch_keys = ('instructions', 'valid_slots', 'nFused', 'packets')
    window_keys = ('full_comparisons', 'comparisons', 'pending_instructions', 'tail')
    arch = {key: sum(case['arch_diff'][key] for case in cases) for key in arch_keys}
    arch['n1_comparisons'] = sum(case['traces']['control']['arch_diff']['comparisons'] for case in cases)
    window = {key: sum(case['window'][key] for case in cases) for key in window_keys}
    return dict(cases=len(cases),
                original={key: sum(case['original'][key] for case in cases)
                          for key in ('instrCnt', 'cycleCnt')},
                arch_diff=arch, window=window,
                case_frames=sum(case['frames'] for case in cases),
                trace_frames=sum(trace['frames'] for case in cases for trace in case['traces'].values()))


def main(arguments):
    if not arguments:
        print(json.dumps(dict(ok=False, error=dict(message='usage: python3 audit.py <gate-output-dir> [more ...]'))))
        return 2
    cases = []
    for argument in arguments:
        try:
            cases.append(audit_case(argument))
        except Failure as exc:
            cases.append(dict(path=argument, ok=False, error=exc.detail))
        except (KeyError, TypeError, AttributeError) as exc:
            cases.append(dict(path=argument, ok=False,
                              error=dict(message='malformed gate metadata', cause=str(exc))))
    good = all(case['ok'] for case in cases)
    report = dict(ok=good, cases=cases,
                  validated_totals=validated_totals(cases) if good else None)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
