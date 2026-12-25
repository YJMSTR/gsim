#!/usr/bin/env python3
"""Independent read-only cross-check of strict gate traces against serial.

Pure stdlib implementation. It does not import, invoke, or delegate to any
observer or to frames.py; it only reads batch files and writes EVID/frame-audit.json.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

STATE_FRAME_BYTES = 32
EVENT_KINDS = 30
ORDERED_FRAME_BYTES = 40 * (1 + EVENT_KINDS)
EVENT_WORDS = 7 + 3 * EVENT_KINDS
EVENT_FRAME_BYTES = 8 * EVENT_WORDS
EVENT_STRUCT = struct.Struct("<" + "Q" * EVENT_WORDS)
NSTEP_STRUCT = struct.Struct("<4Q")

ARMS = ("serial", "flow", "phase")
FRAME_STREAMS = (
    ("state.bin", STATE_FRAME_BYTES),
    ("ordered.bin", ORDERED_FRAME_BYTES),
    ("events.bin", EVENT_FRAME_BYTES),
)
ALL_FILES = ("state.bin", "ordered.bin", "events.bin", "nstep.bin")
PHASES = ("gate", "aa", "main", "confirm")
CASES = ("coremark", "microbench")
SUMMED_COUNT_KEYS = (
    "steps",
    "frames",
    "commits",
    "empty",
    "multi",
    "fused",
    "exceptions",
    "interrupts",
    "traps",
    "nstep_records",
    "nstep_enabled",
)


class AuditError(Exception):
    """Structured audit failure; main reports it as JSON and exits nonzero."""

    def __init__(self, message, **context):
        super().__init__(message)
        self.context = context

    def as_dict(self):
        data = {"error": type(self).__name__, "message": str(self)}
        for key, value in self.context.items():
            data[key] = str(value) if isinstance(value, Path) else value
        return data


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_stage_name(stage):
    if (
        not isinstance(stage, str)
        or not stage
        or stage in (".", "..")
        or "/" in stage
        or "\\" in stage
        or Path(stage).name != stage
    ):
        raise AuditError("stage argument must be a stage name, not a path", stage=stage)


def _read_post(stage_dir):
    path = stage_dir / "post.json"
    if not path.is_file():
        raise AuditError("missing post.json prior check", file=str(path))
    try:
        post = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuditError("unreadable post.json", file=str(path), detail=str(exc))
    if not isinstance(post, dict):
        raise AuditError("post.json must be a JSON object", file=str(path))
    rc = post.get("rc")
    if not _is_int(rc) or rc != 0 or post.get("reason") or post.get("swap"):
        raise AuditError(
            "prior post.json admission failed (require rc==0 and not reason and not swap)",
            file=str(path),
            rc=rc if (_is_int(rc) or rc is None) else str(rc),
            reason=post.get("reason"),
            swap=post.get("swap"),
        )
    return {"rc": rc, "reason": post.get("reason"), "swap": post.get("swap")}


def _validate_row(sample, row, row_index):
    line_context = {
        "line": sample["_line"],
        "case": sample["case"],
        "arm": sample["arm"],
        "row_index": row_index,
    }
    if not isinstance(row, dict):
        raise AuditError("rows entry must be an object", **line_context)
    if row.get("app") != sample["case"]:
        raise AuditError(
            "row app does not match single-application sample case",
            expected=sample["case"], actual=row.get("app"), **line_context,
        )
    folder = row.get("folder")
    if not isinstance(folder, str) or not folder:
        raise AuditError("row folder must be a non-empty relative path string", **line_context)
    rel = Path(folder)
    if rel.is_absolute() or ".." in rel.parts:
        raise AuditError("row folder must be relative to P without '..'", folder=folder, **line_context)

    endpoint = row.get("endpoint")
    if not isinstance(endpoint, dict):
        raise AuditError("row endpoint must be an object", **line_context)
    n = endpoint.get("n")
    packets = endpoint.get("packets")
    checks = endpoint.get("checks")
    if not _is_int(n) or n != 1:
        raise AuditError("endpoint.n must equal 1", actual=n if _is_int(n) or n is None else str(n), **line_context)
    if (
        not _is_int(packets)
        or not _is_int(checks)
        or not (packets == checks > 0)
    ):
        raise AuditError(
            "endpoint requires packets == checks > 0",
            packets=packets if _is_int(packets) or packets is None else str(packets),
            checks=checks if _is_int(checks) or checks is None else str(checks),
            **line_context,
        )
    for key in ("pc", "instr", "cycles"):
        if key not in endpoint:
            raise AuditError(f"endpoint missing {key}", **line_context)

    for key in ("issued", "finished", "begin", "end"):
        if not _is_int(row.get(key)):
            raise AuditError(f"row {key} must be an integer", **line_context)
    if not (
        sample["wall_ns"]
        >= row["finished"] - row["issued"]
        >= row["end"] - row["begin"]
        == sample["span_ns"]
        > 0
    ):
        raise AuditError(
            "timing chain wall_ns >= finished-issued >= end-begin == span_ns > 0 violated",
            wall_ns=sample["wall_ns"],
            finished_minus_issued=row["finished"] - row["issued"],
            end_minus_begin=row["end"] - row["begin"],
            span_ns=sample["span_ns"],
            **line_context,
        )

    worker_ids = row.get("worker_ids")
    if not isinstance(worker_ids, list) or any(not _is_int(w) for w in worker_ids):
        raise AuditError("worker_ids must be a list of integers", **line_context)
    if sample["arm"] != "serial" and len(worker_ids) != sample["width"]:
        raise AuditError(
            "worker_ids length must equal width for flow/phase (only serial may differ)",
            expected=sample["width"], actual=len(worker_ids), **line_context,
        )


def _read_gate_jsonl(gate_path):
    if not gate_path.is_file():
        raise AuditError("missing gate.jsonl", file=str(gate_path))
    samples = []
    try:
        lines = gate_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AuditError("cannot read gate.jsonl", file=str(gate_path), detail=str(exc))
    for line_number, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        try:
            sample = json.loads(text)
        except ValueError as exc:
            raise AuditError("invalid JSON line in gate.jsonl", file=str(gate_path), line=line_number, detail=str(exc))
        if not isinstance(sample, dict):
            raise AuditError("gate.jsonl line must be a JSON object", file=str(gate_path), line=line_number)
        sample["_line"] = line_number

        phase = sample.get("phase")
        if phase not in PHASES:
            raise AuditError("invalid sample phase", line=line_number, actual=phase if isinstance(phase, str) else str(phase))
        if not _is_int(sample.get("block")):
            raise AuditError("sample block must be an int", line=line_number)
        case = sample.get("case")
        if case not in CASES:
            raise AuditError("invalid sample case", line=line_number, actual=str(case))
        arm = sample.get("arm")
        if arm not in ARMS:
            raise AuditError("invalid sample arm", line=line_number, actual=str(arm))
        width = sample.get("width")
        if not _is_int(width) or width not in (32, 48):
            raise AuditError("sample width must be 32 or 48", line=line_number)
        cycles = sample.get("cycles")
        if not _is_int(cycles) or cycles <= 0:
            raise AuditError("sample cycles must be a positive integer", line=line_number)
        for key in ("wall_ns", "span_ns"):
            if not _is_int(sample.get(key)):
                raise AuditError(f"sample {key} must be an int", line=line_number)
        rows = sample.get("rows")
        if not isinstance(rows, list) or not rows:
            raise AuditError("sample rows must be a non-empty list", line=line_number)
        for row_index, row in enumerate(rows):
            _validate_row(sample, row, row_index)

        folders = {row["folder"] for row in rows}
        if len(folders) != 1:
            raise AuditError(
                "all rows of one single-application sample must reference the same trace folder",
                line=line_number, folders=sorted(folders),
            )
        sample["_folder"] = rows[0]["folder"]
        samples.append(sample)

    if not samples:
        raise AuditError("gate.jsonl contains no samples", file=str(gate_path))
    return samples


def _resolve_trace_folder(root, folder_rel):
    base = root.resolve()
    folder_path = (base / folder_rel).resolve()
    if not folder_path.is_relative_to(base):
        raise AuditError("trace folder escapes batch root P", folder=folder_rel)
    if not folder_path.is_dir():
        raise AuditError("trace folder directory does not exist", folder=folder_rel, path=str(folder_path))
    return folder_path


def _load_trace_bytes(folder_path, folder_rel, expected_frames):
    raw = {}
    hashes = {}
    for name in ALL_FILES:
        path = folder_path / name
        if not path.is_file():
            raise AuditError("missing trace stream file", file=name, folder=folder_rel, path=str(path))
        data = path.read_bytes()
        raw[name] = data
        hashes[name] = hashlib.sha256(data).hexdigest()

    for name, frame_bytes in FRAME_STREAMS:
        size = len(raw[name])
        if size != frame_bytes * expected_frames:
            raise AuditError(
                f"{name} frame count must equal cycles+4 ({expected_frames})",
                file=name, folder=folder_rel, offset=size,
                expected_frames=expected_frames,
                actual_frames=size // frame_bytes if size % frame_bytes == 0 else f"{size / frame_bytes:.6f}",
                size_bytes=size, expected_size_bytes=frame_bytes * expected_frames,
            )
    nstep_size = len(raw["nstep.bin"])
    if nstep_size == 0 or nstep_size % NSTEP_STRUCT.size != 0:
        raise AuditError(
            "nstep.bin must be a non-empty multiple of 32-byte records",
            file="nstep.bin", folder=folder_rel, offset=nstep_size % NSTEP_STRUCT.size,
            size_bytes=nstep_size, record_bytes=NSTEP_STRUCT.size,
        )
    return raw, hashes


def _first_byte_diff(expected, actual):
    limit = min(len(expected), len(actual))
    for index in range(limit):
        if expected[index] != actual[index]:
            return index
    return limit if len(expected) != len(actual) else None


def _compare_frame_streams(serial_raw, candidate_raw, case, candidate_arm, serial_folder, candidate_folder, expected_frames):
    for frame_index in range(expected_frames):
        for name, frame_bytes in FRAME_STREAMS:
            start = frame_index * frame_bytes
            end = start + frame_bytes
            ref_slice = serial_raw[name][start:end]
            act_slice = candidate_raw[name][start:end]
            if ref_slice != act_slice:
                inner = _first_byte_diff(ref_slice, act_slice)
                if inner is None:
                    inner = 0
                offset = start + inner
                raise AuditError(
                    f"first byte divergence in {name}: {candidate_arm} vs serial",
                    file=name,
                    folder=candidate_folder,
                    reference_folder=serial_folder,
                    case=case,
                    reference_arm="serial",
                    candidate_arm=candidate_arm,
                    frame=frame_index,
                    offset=offset,
                    frame_offset=inner,
                    expected_byte=ref_slice[inner] if inner < len(ref_slice) else None,
                    actual_byte=act_slice[inner] if inner < len(act_slice) else None,
                )


def _summarize_trace(case, arm, folder_rel, sample, raw):
    events = raw["events.bin"]
    commits_total = 0
    empty_frames = 0
    multi_frames = 0
    max_commit = 0
    fused_total = 0
    exceptions_total = 0
    interrupts_total = 0
    traps_total = 0
    event_sums = [0] * EVENT_KINDS
    first_timestamp = None
    last_timestamp = None

    for frame_index in range(sample["cycles"] + 4):
        offset = frame_index * EVENT_FRAME_BYTES
        words = EVENT_STRUCT.unpack_from(events, offset)
        timestamp = words[0]
        if frame_index == 0:
            first_timestamp = timestamp
        else:
            expected_timestamp = last_timestamp + 1
            if timestamp != expected_timestamp:
                raise AuditError(
                    "events.bin step timestamps must be strictly consecutive and ordered",
                    file="events.bin", folder=folder_rel, case=case, arm=arm,
                    frame=frame_index, offset=offset,
                    field="step", expected=expected_timestamp, actual=timestamp,
                )
        last_timestamp = timestamp

        commit = words[1]
        commits_total += commit
        if commit == 0:
            empty_frames += 1
        elif commit > 1:
            multi_frames += 1
        if commit > max_commit:
            max_commit = commit
        fused_total += words[2]
        exceptions_total += words[3]
        interrupts_total += words[4]
        traps_total += words[5]
        for kind in range(EVENT_KINDS):
            event_sums[kind] += words[9 + 3 * kind]

    nstep = raw["nstep.bin"]
    record_count = len(nstep) // NSTEP_STRUCT.size
    enabled_count = 0
    prev_step = None
    k_counter = Counter()
    for record_index in range(record_count):
        step_value, k_value, enabled, _rc = NSTEP_STRUCT.unpack_from(nstep, record_index * NSTEP_STRUCT.size)
        record_offset = record_index * NSTEP_STRUCT.size
        if enabled == 0:
            raise AuditError(
                "nstep callback record must have nonzero enabled",
                file="nstep.bin", folder=folder_rel, case=case, arm=arm,
                record=record_index, frame=max(0, min(sample["cycles"] + 3, step_value - first_timestamp + 1)),
                offset=record_offset + 16, field="enabled", expected="nonzero", actual=enabled,
            )
        if prev_step is not None and step_value < prev_step:
            raise AuditError(
                "nstep.bin steps must be ordered (non-decreasing)",
                file="nstep.bin", folder=folder_rel, case=case, arm=arm,
                record=record_index, offset=record_offset,
                field="step", expected=f">= {prev_step}", actual=step_value,
            )
        prev_step = step_value
        enabled_count += 1
        k_counter[str(k_value)] += 1

    counts = {
        "steps": sample["cycles"] + 4,
        "frames": sample["cycles"] + 4,
        "commits": commits_total,
        "empty": empty_frames,
        "multi": multi_frames,
        "max_commit": max_commit,
        "fused": fused_total,
        "exceptions": exceptions_total,
        "interrupts": interrupts_total,
        "traps": traps_total,
        "events": {str(kind): event_sums[kind] for kind in range(EVENT_KINDS)},
        "nstep_records": record_count,
        "nstep_enabled": enabled_count,
        "first_event_step": first_timestamp,
        "last_event_step": last_timestamp,
        "nstep_steps_min": NSTEP_STRUCT.unpack_from(nstep, 0)[0],
        "nstep_steps_max": prev_step,
        "nstep_k": {key: k_counter[key] for key in sorted(k_counter, key=lambda item: int(item))},
    }
    return {
        "folder": folder_rel,
        "counts": counts,
        "worker_ids_lengths": [len(row["worker_ids"]) for row in sample["rows"]],
        "timing": {
            "wall_ns": sample["wall_ns"],
            "span_ns": sample["span_ns"],
            "block": sample["block"],
            "phase": sample["phase"],
        },
    }


def _compare_nstep_to_serial(serial_raw, candidate_raw, case, candidate_arm, candidate_folder):
    ref = serial_raw["nstep.bin"]
    act = candidate_raw["nstep.bin"]
    ref_records = len(ref) // NSTEP_STRUCT.size
    act_records = len(act) // NSTEP_STRUCT.size
    common = min(ref_records, act_records)
    for index in range(common):
        r_start = index * NSTEP_STRUCT.size
        a_start = index * NSTEP_STRUCT.size
        if ref[r_start:r_start + NSTEP_STRUCT.size] != act[a_start:a_start + NSTEP_STRUCT.size]:
            inner = _first_byte_diff(
                ref[r_start:r_start + NSTEP_STRUCT.size],
                act[a_start:a_start + NSTEP_STRUCT.size],
            )
            inner = 0 if inner is None else inner
            r_fields = NSTEP_STRUCT.unpack_from(ref, r_start)
            a_fields = NSTEP_STRUCT.unpack_from(act, a_start)
            raise AuditError(
                "first nstep record divergence: candidate vs serial (strict original frequency)",
                file="nstep.bin", folder=candidate_folder, case=case,
                reference_arm="serial", candidate_arm=candidate_arm,
                record=index, frame=max(0, r_fields[0] - 1), offset=a_start + inner,
                record_offset=inner, field="4Q", expected=r_fields, actual=a_fields,
            )
    if ref_records != act_records:
        index = common
        if ref_records < act_records:
            extra = NSTEP_STRUCT.unpack_from(act, index * NSTEP_STRUCT.size)
            raise AuditError(
                "extra nstep records in candidate vs serial",
                file="nstep.bin", folder=candidate_folder, case=case,
                reference_arm="serial", candidate_arm=candidate_arm,
                record=index, offset=index * NSTEP_STRUCT.size,
                expected_records=ref_records, actual_records=act_records, extra_record=extra,
            )
        missing_ref = NSTEP_STRUCT.unpack_from(ref, index * NSTEP_STRUCT.size)
        raise AuditError(
            "missing nstep records in candidate vs serial",
            file="nstep.bin", folder=candidate_folder, case=case,
            reference_arm="serial", candidate_arm=candidate_arm,
            record=index, offset=index * NSTEP_STRUCT.size,
            expected_records=ref_records, actual_records=act_records, next_serial_record=missing_ref,
        )


def _merge_arm_counts(counts_list):
    merged = {}
    for key in SUMMED_COUNT_KEYS:
        merged[key] = sum(item[key] for item in counts_list)
    merged["max_commit"] = max(item["max_commit"] for item in counts_list)
    merged["events"] = {
        str(kind): sum(item["events"][str(kind)] for item in counts_list)
        for kind in range(EVENT_KINDS)
    }
    return merged


def audit_stage(root, stage):
    _validate_stage_name(stage)
    stage_dir = root / "evidence" / stage
    post_summary = _read_post(stage_dir)

    protocol = {}
    protocol_path = root / "protocol.json"
    if protocol_path.is_file():
        try:
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise AuditError("unreadable protocol.json", file=str(protocol_path), detail=str(exc))
    expected_apps = protocol.get("apps", list(CASES)) if isinstance(protocol, dict) else list(CASES)
    if set(expected_apps) != set(CASES):
        raise AuditError("protocol apps must be the two expected applications", expected=list(CASES), actual=expected_apps)

    samples = _read_gate_jsonl(stage_dir / "gate.jsonl")
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample["case"], []).append(sample)

    present_cases = set(grouped)
    if present_cases != set(CASES):
        raise AuditError(
            "gate.jsonl must cover both applications",
            expected_cases=sorted(CASES), actual_cases=sorted(present_cases),
        )

    groups = {}
    for case in CASES:
        groups[case] = _audit_case(root, case, grouped[case])

    totals_by_arm = {}
    for arm in ARMS:
        totals_by_arm[arm] = _merge_arm_counts([groups[case]["arms"][arm]["counts"] for case in CASES])

    return {
        "ok": True,
        "stage": stage,
        "stage_dir": str(stage_dir),
        "post": post_summary,
        "groups": groups,
        "totals": {"two_app_sums_by_arm": totals_by_arm},
    }


def _audit_case(root, case, case_samples):
    arm_counts = Counter(sample["arm"] for sample in case_samples)
    expected_arm_counts = Counter({"serial": 1, "flow": 1, "phase": 1})
    if arm_counts != expected_arm_counts or set(arm_counts) != set(ARMS):
        raise AuditError(
            f"case {case} requires serial/flow/phase each exactly once",
            case=case, actual_arm_counts=dict(arm_counts), expected_arm_counts=dict(expected_arm_counts),
        )
    by_arm = {sample["arm"]: sample for sample in case_samples}
    widths = {by_arm[arm]["width"] for arm in ARMS}
    cycles_set = {by_arm[arm]["cycles"] for arm in ARMS}
    if len(widths) != 1 or len(cycles_set) != 1:
        raise AuditError(
            "serial/flow/phase for a case must share width and cycles for (case,width,cycles) endpoint equality",
            case=case, widths=sorted(widths), cycles=sorted(cycles_set),
        )
    width = next(iter(widths))
    cycles = next(iter(cycles_set))

    reference_endpoint = by_arm["serial"]["rows"][0]["endpoint"]
    for arm in ARMS:
        for row_index, row in enumerate(by_arm[arm]["rows"]):
            if row["endpoint"] != reference_endpoint:
                diff_keys = sorted(
                    key for key in set(row["endpoint"]) | set(reference_endpoint)
                    if row["endpoint"].get(key) != reference_endpoint.get(key)
                )
                raise AuditError(
                    "endpoint mismatch within (case,width,cycles)",
                    case=case, width=width, cycles=cycles, arm=arm, row_index=row_index,
                    differing_fields=diff_keys, expected=reference_endpoint, actual=row["endpoint"],
                )

    expected_frames = cycles + 4
    raw_by_arm = {}
    hashes_by_arm = {}
    arm_details = {}
    arm_folders = {}
    for arm in ARMS:
        sample = by_arm[arm]
        folder_rel = sample["_folder"]
        folder_path = _resolve_trace_folder(root, folder_rel)
        raw, hashes = _load_trace_bytes(folder_path, folder_rel, expected_frames)
        raw_by_arm[arm] = raw
        hashes_by_arm[arm] = hashes
        arm_folders[arm] = folder_rel

    for candidate_arm in ("flow", "phase"):
        _compare_frame_streams(
            raw_by_arm["serial"], raw_by_arm[candidate_arm], case, candidate_arm,
            arm_folders["serial"], arm_folders[candidate_arm], expected_frames,
        )
        _compare_nstep_to_serial(
            raw_by_arm["serial"], raw_by_arm[candidate_arm], case, candidate_arm,
            arm_folders[candidate_arm],
        )

    for arm in ARMS:
        arm_details[arm] = _summarize_trace(case, arm, arm_folders[arm], by_arm[arm], raw_by_arm[arm])
        arm_details[arm]["hashes"] = hashes_by_arm[arm]

    return {
        "case": case,
        "width": width,
        "cycles": cycles,
        "steps": expected_frames,
        "frames": expected_frames,
        "endpoint": reference_endpoint,
        "counts": arm_details["serial"]["counts"],
        "counts_by_arm": {arm: arm_details[arm]["counts"] for arm in ARMS},
        "hashes": {arm: hashes_by_arm[arm] for arm in ARMS},
        "arms": arm_details,
        "matched_arms": ["serial", "flow", "phase"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Independent read-only cross-check of gate traces vs serial (writes EVID/frame-audit.json)."
    )
    parser.add_argument("gateStage", nargs="+", help="stage name(s), e.g. gate (names, not paths)")
    args = parser.parse_args(argv)

    evid_env = os.environ.get("EVID")
    evid_dir = Path(evid_env).resolve() if evid_env else None
    p_env = os.environ.get("P")
    root = Path(p_env).resolve() if p_env else Path("PM-1225-IND01").resolve()
    if not (root / "protocol.json").is_file() and (Path.cwd() / "protocol.json").is_file():
        root = Path.cwd().resolve()

    try:
        if evid_dir is None:
            raise AuditError("EVID environment variable is required")
        evid_dir.mkdir(parents=True, exist_ok=True)

        results = {}
        for stage in args.gateStage:
            results[stage] = audit_stage(root, stage)
        report = results[args.gateStage[0]] if len(args.gateStage) == 1 else {"ok": True, "stages": results}
        text = json.dumps(report, indent=2, sort_keys=True)
        (evid_dir / "frame-audit.json").write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    except AuditError as exc:
        report = {"ok": False, "error": exc.as_dict()}
    except Exception as exc:  # Report I/O, JSON and struct corruption cleanly with nonzero exit.
        report = {"ok": False, "error": {"error": type(exc).__name__, "message": str(exc)}}

    text = json.dumps(report, indent=2, sort_keys=True)
    if evid_dir is not None:
        try:
            evid_dir.mkdir(parents=True, exist_ok=True)
            (evid_dir / "frame-audit.json").write_text(text + "\n", encoding="utf-8")
        except OSError:
            pass
    print(text, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
