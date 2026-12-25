#!/usr/bin/env python3
"""Offline frame-by-frame comparison of STV resumed observer streams.

Format derived solely from the project's own independent sources:
- kmh-stv-01/gsim/experiments/stv/build.py (observer writer)
- kmh-stv-01/gsim/experiments/stv/session.py (reader/verifier)

Each directory holds:
- state.bin: 32-byte raw XXH3-128 state digest pairs, one per resumed frame.
- events.bin: little-endian uint64 records of width ``7 + 3 * event_count``.
  Words 0..6 are (cycles, commits, fused, exceptions, interrupts, traps, order);
  event kind j occupies words (7+3j, 8+3j, 9+3j), and session.py summarizes its
  activity by summing word ``9+3*j``. Resumed frame i has cycles == start+i+1.
- nstep.bin: little-endian 4-tuples ``<4Q`` (step, k, enabled, rc) recording
  wrapped difftest_nstep calls on the trace thread; enabled must be nonzero.

state.bin and events.bin are always compared strictly, frame by frame, with
exactly ``span + 4`` frames each. With ``same_diff=True`` nstep records must
also match one-for-one in order and value. With ``same_diff=False`` only nstep
sequence equality is relaxed (allowing explicitly reduced/batched nstep calls);
nstep must still be nonempty, ordered by non-decreasing step, and have every
callback record enabled on BOTH reference and actual (variants included).
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

STATE_FRAME_BYTES = 32
EVENT_HEADER_FIELDS = (
    "cycles",
    "commits",
    "fused",
    "exceptions",
    "interrupts",
    "traps",
    "order",
)
NSTEP_RECORD = struct.Struct("<4Q")
NSTEP_FIELDS = ("step", "k", "enabled", "rc")
_NSTEP_CHUNK = 65536  # multiple of NSTEP_RECORD.size


class FrameMismatch(RuntimeError):
    """First divergence encountered, carrying frame, field and side context."""

    def __init__(self, stream, frame, field, expected, actual, *,
                 source="comparison", record=None):
        self.stream = str(stream)
        self.frame = frame
        self.field = field
        self.expected = expected
        self.actual = actual
        self.source = source
        self.record = record
        where = f"{self.stream} frame {frame}"
        if record is not None:
            where += f" record {record}"
        where += f" field {field}"
        super().__init__(
            f"{source}: {where}: expected {expected!r}, actual {actual!r}"
        )

    def as_dict(self):
        return {
            "error": "FrameMismatch",
            "stream": self.stream,
            "frame": self.frame,
            "record": self.record,
            "field": self.field,
            "expected": self.expected,
            "actual": self.actual,
            "source": self.source,
            "message": str(self),
        }


def _check_sized_stream(directory, name, frame_bytes, expected_frames):
    path = Path(directory) / name
    if not path.is_file():
        raise FrameMismatch(name, 0, "exists", True, False, source=str(directory))
    size = path.stat().st_size
    if size == 0 or size % frame_bytes != 0:
        complete = size // frame_bytes
        raise FrameMismatch(
            name, complete, "size_bytes", f"positive multiple of {frame_bytes}", size,
            source=str(directory),
        )
    frames = size // frame_bytes
    if frames != expected_frames:
        raise FrameMismatch(
            name, min(frames, expected_frames), "frame_count",
            expected_frames, frames, source=str(directory),
        )
    return path


def _event_field_name(index):
    if index < len(EVENT_HEADER_FIELDS):
        return EVENT_HEADER_FIELDS[index]
    offset = index - len(EVENT_HEADER_FIELDS)
    return f"event[{offset // 3}].w{offset % 3}"


def _iter_nstep(path, digest):
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(_NSTEP_CHUNK)
            if not chunk:
                return
            digest.update(chunk)
            for record in NSTEP_RECORD.iter_unpack(chunk):
                yield record


def _window_frame_for_step(step, start, frame_count):
    # Resumed window frame i carries cycle start+i+1. Clamping keeps the
    # reported frame inside the window even for out-of-window diagnostic steps;
    # the exact record ordinal is always carried separately in ``record``.
    return min(frame_count - 1, max(0, step - start - 1))


def _check_nstep_record(record, prev_step, ordinal, *, start, frame_count, source):
    step, _, enabled, _ = record
    frame = _window_frame_for_step(step, start, frame_count)
    if not enabled:
        raise FrameMismatch(
            "nstep.bin", frame, "enabled", "nonzero (original callback enabled)",
            enabled, source=source, record=ordinal,
        )
    if prev_step is not None and step < prev_step:
        raise FrameMismatch(
            "nstep.bin", frame, "step", f"non-decreasing (>= {prev_step})", step,
            source=source, record=ordinal,
        )


def _nstep_summary(counter):
    return {str(key): counter[key] for key in sorted(counter)}


def compare(reference: Path, actual: Path, event_count: int, start: int, span: int, same_diff=True):
    """Compare two STV observer output directories; raise FrameMismatch on divergence.

    Returns a JSON-serializable dict with ``coverage``, ``hashes`` and ``counts``.
    ``same_diff=False`` relaxes ONLY nstep record-by-record equality; state,
    event callbacks, cycle order and nstep callback enablement remain strict.
    """
    if isinstance(event_count, bool) or not isinstance(event_count, int) or event_count < 0:
        raise ValueError(f"event_count must be a non-negative int, got {event_count!r}")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError(f"start must be a non-negative int, got {start!r}")
    if isinstance(span, bool) or not isinstance(span, int) or span < 0:
        raise ValueError(f"span must be a non-negative int, got {span!r}")

    ref_dir = Path(reference)
    act_dir = Path(actual)
    expected_frames = span + 4
    event_width = 7 + 3 * event_count
    event_struct = struct.Struct("<" + "Q" * event_width)
    event_frame_bytes = event_struct.size

    state_ref = _check_sized_stream(ref_dir, "state.bin", STATE_FRAME_BYTES, expected_frames)
    state_act = _check_sized_stream(act_dir, "state.bin", STATE_FRAME_BYTES, expected_frames)
    event_ref = _check_sized_stream(ref_dir, "events.bin", event_frame_bytes, expected_frames)
    event_act = _check_sized_stream(act_dir, "events.bin", event_frame_bytes, expected_frames)

    state_hashes = (hashlib.sha256(), hashlib.sha256())
    event_hashes = (hashlib.sha256(), hashlib.sha256())

    commits_total = 0
    empty_frames = 0
    multi_frames = 0
    max_commit = 0
    fused_total = 0
    exceptions_total = 0
    interrupts_total = 0
    traps_total = 0
    event_sums = [0] * event_count

    with state_ref.open("rb") as sr, state_act.open("rb") as sa:
        for index in range(expected_frames):
            rb = sr.read(STATE_FRAME_BYTES)
            ab = sa.read(STATE_FRAME_BYTES)
            state_hashes[0].update(rb)
            state_hashes[1].update(ab)
            if rb != ab:
                for offset, (xb, yb) in enumerate(zip(rb, ab)):
                    if xb != yb:
                        half = offset // 16
                        raise FrameMismatch(
                            "state.bin", index, f"digest[{half}].byte[{offset % 16}]",
                            xb, yb,
                        )
                # Unreachable given equal lengths and rb != ab, kept defensive-free.
                raise FrameMismatch("state.bin", index, "bytes", rb.hex(), ab.hex())

    with event_ref.open("rb") as er, event_act.open("rb") as ea:
        for index in range(expected_frames):
            rb = er.read(event_frame_bytes)
            ab = ea.read(event_frame_bytes)
            event_hashes[0].update(rb)
            event_hashes[1].update(ab)
            rt = event_struct.unpack(rb)
            at = event_struct.unpack(ab)
            expected_cycle = start + index + 1
            if rt[0] != expected_cycle:
                raise FrameMismatch(
                    "events.bin", index, "cycles", expected_cycle, rt[0],
                    source="reference",
                )
            for field_index in range(event_width):
                if rt[field_index] != at[field_index]:
                    raise FrameMismatch(
                        "events.bin", index, _event_field_name(field_index),
                        rt[field_index], at[field_index],
                    )
            commit = rt[1]
            commits_total += commit
            if commit == 0:
                empty_frames += 1
            elif commit > 1:
                multi_frames += 1
            if commit > max_commit:
                max_commit = commit
            fused_total += rt[2]
            exceptions_total += rt[3]
            interrupts_total += rt[4]
            traps_total += rt[5]
            for kind in range(event_count):
                event_sums[kind] += rt[9 + 3 * kind]

    nstep_ref_path = Path(ref_dir) / "nstep.bin"
    nstep_act_path = Path(act_dir) / "nstep.bin"
    for directory, path in ((ref_dir, nstep_ref_path), (act_dir, nstep_act_path)):
        if not path.is_file():
            raise FrameMismatch("nstep.bin", 0, "exists", True, False, source=str(directory))
        size = path.stat().st_size
        if size == 0:
            raise FrameMismatch("nstep.bin", 0, "records", "nonempty", 0, source=str(directory))
        if size % NSTEP_RECORD.size != 0:
            raise FrameMismatch(
                "nstep.bin", size // NSTEP_RECORD.size, "record_alignment_bytes",
                f"multiple of {NSTEP_RECORD.size}", size % NSTEP_RECORD.size,
                source=str(directory),
            )

    nstep_hashes = (hashlib.sha256(), hashlib.sha256())
    ref_iter = _iter_nstep(nstep_ref_path, nstep_hashes[0])
    act_iter = _iter_nstep(nstep_act_path, nstep_hashes[1])
    sentinel = object()
    ref_count = act_count = 0
    ref_enabled = act_enabled = 0
    ref_prev_step = act_prev_step = None
    ref_nstep_counts = Counter()
    act_nstep_counts = Counter()

    while True:
        r_rec = next(ref_iter, sentinel)
        a_rec = next(act_iter, sentinel)
        if r_rec is sentinel and a_rec is sentinel:
            break
        if same_diff and (r_rec is sentinel or a_rec is sentinel):
            if a_rec is sentinel:
                frame = _window_frame_for_step(r_rec[0], start, expected_frames)
                raise FrameMismatch(
                    "nstep.bin", frame, "records",
                    f"record {r_rec} (reference has at least {ref_count + 1} records)",
                    f"end of stream after {act_count} records", record=act_count,
                )
            frame = _window_frame_for_step(a_rec[0], start, expected_frames)
            raise FrameMismatch(
                "nstep.bin", frame, "records",
                f"end of stream after {ref_count} records",
                f"extra record {a_rec}", record=ref_count,
            )
        if r_rec is not sentinel:
            _check_nstep_record(
                r_rec, ref_prev_step, ref_count,
                start=start, frame_count=expected_frames, source="reference",
            )
            ref_prev_step = r_rec[0]
            ref_count += 1
            ref_enabled += int(bool(r_rec[2]))
            ref_nstep_counts[r_rec[1]] += 1
        if a_rec is not sentinel:
            _check_nstep_record(
                a_rec, act_prev_step, act_count,
                start=start, frame_count=expected_frames, source="actual",
            )
            act_prev_step = a_rec[0]
            act_count += 1
            act_enabled += int(bool(a_rec[2]))
            act_nstep_counts[a_rec[1]] += 1
        if same_diff:
            for field_index, name in enumerate(NSTEP_FIELDS):
                if r_rec[field_index] != a_rec[field_index]:
                    raise FrameMismatch(
                        "nstep.bin",
                        _window_frame_for_step(r_rec[0], start, expected_frames),
                        name, r_rec[field_index], a_rec[field_index],
                        record=ref_count - 1,
                    )

    coverage = {
        "frames": expected_frames,
        "commits": commits_total,
        "empty": empty_frames,
        "multi": multi_frames,
        "max_commit": max_commit,
        "fused": fused_total,
        "exceptions": exceptions_total,
        "interrupts": interrupts_total,
        "traps": traps_total,
        "events": {str(kind): event_sums[kind] for kind in range(event_count)},
        "nstep": _nstep_summary(ref_nstep_counts),
        "nstep_actual": _nstep_summary(act_nstep_counts),
    }
    hashes = {
        "reference": {
            "state.bin": state_hashes[0].hexdigest(),
            "events.bin": event_hashes[0].hexdigest(),
            "nstep.bin": nstep_hashes[0].hexdigest(),
        },
        "actual": {
            "state.bin": state_hashes[1].hexdigest(),
            "events.bin": event_hashes[1].hexdigest(),
            "nstep.bin": nstep_hashes[1].hexdigest(),
        },
    }
    counts = {
        "state_frames": expected_frames,
        "event_frames": expected_frames,
        "event_kinds": event_count,
        "reference_nstep_records": ref_count,
        "actual_nstep_records": act_count,
        "reference_enabled_nstep": ref_enabled,
        "actual_enabled_nstep": act_enabled,
        "nstep_record_delta": act_count - ref_count,
        "nstep_record_ratio": act_count / ref_count,
    }
    return {
        "ok": True,
        "same_diff": bool(same_diff),
        "start": start,
        "span": span,
        "coverage": coverage,
        "hashes": hashes,
        "counts": counts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline STV frame comparison for state.bin, events.bin and nstep.bin."
    )
    parser.add_argument("reference", type=Path, help="reference directory with the three .bin files")
    parser.add_argument("actual", type=Path, help="candidate/variant directory with the three .bin files")
    parser.add_argument("--event-count", type=int, required=True, help="number of 3-word event callback kinds")
    parser.add_argument("--start", type=int, required=True, help="resumed window start cycle (START)")
    parser.add_argument("--span", type=int, required=True, help="requested window span (frames = span + 4)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--same-diff", dest="same_diff", action="store_true", default=True,
        help="require exact nstep record sequence equality (default)",
    )
    mode.add_argument(
        "--reduced-nstep", dest="same_diff", action="store_false",
        help="explicitly allow reduced/batched nstep sequence; state and events stay strict",
    )
    parser.add_argument("--out", type=Path, default=None, help="optional file to write JSON report to")
    args = parser.parse_args(argv)

    try:
        report = compare(
            args.reference, args.actual, args.event_count, args.start, args.span,
            same_diff=args.same_diff,
        )
    except FrameMismatch as exc:
        print(json.dumps(exc.as_dict(), indent=2, sort_keys=True), file=sys.stderr)
        return 1

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
