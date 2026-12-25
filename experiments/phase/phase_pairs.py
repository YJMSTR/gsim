#!/usr/bin/env python3
"""Paired AA/main/confirm phase analysis for PM-1225-IND01 (stdlib only)."""

import csv
import json
import os
import statistics
import sys

ARMS = ("flow", "phase")
METRICS = ("wall_ns", "span_ns")
CASES = ("coremark", "microbench")
WIDTHS = (32, 48)

FIELDS = [
    "width",
    "case",
    "cycles",
    "metric",
    "aa_pct",
    "main_flow_khz",
    "main_phase_khz",
    "confirm_flow_khz",
    "confirm_phase_khz",
    "main_gain_pct",
    "confirm_gain_pct",
    "main_wins",
    "confirm_wins",
    "accepted",
    "min_phase_khz",
]


def _is_int(value):
    return type(value) is int


def _validate_stage_name(stage):
    if (
        not isinstance(stage, str)
        or not stage
        or stage in (".", "..")
        or "/" in stage
        or "\\" in stage
        or os.path.basename(stage) != stage
    ):
        raise ValueError(f"stage must be a name, not a path: {stage!r}")


def _validate_sample(rec, allowed_phases, stage):
    if not isinstance(rec, dict):
        raise ValueError(f"{stage}: JSONL record must be an object")
    phase = rec.get("phase")
    if phase not in allowed_phases:
        raise ValueError(f"{stage}: unexpected phase {phase!r}")
    block = rec.get("block")
    if not _is_int(block):
        raise ValueError(f"{stage}: block must be an int")
    case = rec.get("case")
    if case not in CASES:
        raise ValueError(f"{stage}: invalid case {case!r}")
    width = rec.get("width")
    if not _is_int(width) or width not in WIDTHS:
        raise ValueError(f"{stage}: invalid width {width!r}")
    cycles = rec.get("cycles")
    if not _is_int(cycles) or cycles <= 0:
        raise ValueError(f"{stage}: cycles must be a positive int")
    arm = rec.get("arm")
    if arm not in ARMS:
        raise ValueError(f"{stage}: invalid arm {arm!r}")
    wall_ns = rec.get("wall_ns")
    span_ns = rec.get("span_ns")
    if not _is_int(wall_ns) or not _is_int(span_ns) or span_ns <= 0:
        raise ValueError(f"{stage}: wall_ns/span_ns invalid")

    rows = rec.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{stage}: rows must be a non-empty list")
    endpoints = []
    for row in rows:
        if not isinstance(row, dict) or row.get("app") != case:
            raise ValueError(f"{stage}: row app inconsistent with case {case!r}")
        ep = row.get("endpoint")
        if not isinstance(ep, dict):
            raise ValueError(f"{stage}: endpoint must be an object")
        n = ep.get("n")
        packets = ep.get("packets")
        checks = ep.get("checks")
        if not _is_int(n) or n != 1:
            raise ValueError(f"{stage}: endpoint n must be 1")
        if not _is_int(packets) or not _is_int(checks) or packets != checks or checks <= 0:
            raise ValueError(f"{stage}: endpoint packets must equal checks > 0")
        issued, finished = row.get("issued"), row.get("finished")
        begin, end = row.get("begin"), row.get("end")
        if not all(_is_int(v) for v in (issued, finished, begin, end)):
            raise ValueError(f"{stage}: row timestamps must be ints")
        if not (wall_ns >= finished - issued >= end - begin == span_ns > 0):
            raise ValueError(f"{stage}: invalid time ordering or span/wall bounds")
        endpoints.append(ep)

    return {
        "phase": phase,
        "block": block,
        "case": case,
        "width": width,
        "cycles": cycles,
        "arm": arm,
        "wall_ns": wall_ns,
        "span_ns": span_ns,
        "endpoints": endpoints,
    }


def load_stage(root, stage, allowed_phases):
    _validate_stage_name(stage)
    stage_dir = os.path.join(root, "evidence", stage)
    with open(os.path.join(stage_dir, "post.json"), "r", encoding="utf-8") as f:
        post = json.load(f)
    if not (
        isinstance(post, dict)
        and post.get("rc") == 0
        and not post.get("reason")
        and not post.get("swap")
    ):
        raise ValueError(f"{stage}: post.json admission failed")

    samples = []
    with open(os.path.join(stage_dir, "runs.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if isinstance(rec, dict) and rec.get("phase") == "gate":
                continue
            samples.append(_validate_sample(rec, allowed_phases, stage))
    return samples


def _require_blocks(blocks, expected_blocks, expected_per_arm, label):
    if len(blocks) != expected_blocks:
        raise ValueError(f"{label}: expected {expected_blocks} blocks, got {len(blocks)}")
    for block, arms in blocks.items():
        if set(arms) != set(ARMS):
            raise ValueError(f"{label}: block {block} missing flow or phase arm")
        for arm in ARMS:
            if len(arms[arm]) != expected_per_arm:
                raise ValueError(
                    f"{label}: block {block} arm {arm} expected "
                    f"{expected_per_arm} samples, got {len(arms[arm])}"
                )


def analyze_groups(main_samples, confirm_samples):
    ref_endpoints = {}
    grouped = {}
    for sample in list(main_samples) + list(confirm_samples):
        key = (sample["case"], sample["width"], sample["cycles"])
        for ep in sample["endpoints"]:
            if key not in ref_endpoints:
                ref_endpoints[key] = ep
            elif ep != ref_endpoints[key]:
                raise ValueError(f"endpoint mismatch for (case,width,cycles)={key}")
        phases = grouped.setdefault(key, {})
        blocks = phases.setdefault(sample["phase"], {})
        arms = blocks.setdefault(sample["block"], {})
        arms.setdefault(sample["arm"], []).append(sample)

    rows = []
    for case, width, cycles in sorted(grouped, key=lambda k: (k[1], k[0], k[2])):
        phases = grouped[(case, width, cycles)]
        aa_blocks = phases.get("aa", {})
        main_blocks = phases.get("main", {})
        confirm_blocks = phases.get("confirm", {})
        _require_blocks(aa_blocks, 2, 2, f"AA {(width, case, cycles)}")
        _require_blocks(main_blocks, 4, 1, f"main {(width, case, cycles)}")
        _require_blocks(confirm_blocks, 2, 1, f"confirm {(width, case, cycles)}")

        for metric in METRICS:
            aa_devs = []
            for block in sorted(aa_blocks):
                for arm in ARMS:
                    pair = aa_blocks[block][arm]
                    ns1, ns2 = pair[0][metric], pair[1][metric]
                    aa_devs.append(abs((ns1 / ns2 - 1.0) * 100.0))
            aa_pct = max(aa_devs)

            def stage_stats(blocks):
                flow_ns = []
                phase_ns = []
                for block in sorted(blocks):
                    flow_ns.append(blocks[block]["flow"][0][metric])
                    phase_ns.append(blocks[block]["phase"][0][metric])
                flow_khz = [1e6 * cycles / ns for ns in flow_ns]
                phase_khz = [1e6 * cycles / ns for ns in phase_ns]
                gains = [flow / phase - 1.0 for flow, phase in zip(flow_ns, phase_ns)]
                improvements = [
                    1.0 - phase / flow for flow, phase in zip(flow_ns, phase_ns)
                ]
                wins = sum(1 for phase, flow in zip(phase_ns, flow_ns) if phase < flow)
                return {
                    "flow_khz_median": statistics.median(flow_khz),
                    "phase_khz_median": statistics.median(phase_khz),
                    "phase_khz_all": phase_khz,
                    "gain_pct": 100.0 * statistics.median(gains),
                    "improvement_pct": 100.0 * statistics.median(improvements),
                    "wins": wins,
                    "blocks": len(blocks),
                }

            m = stage_stats(main_blocks)
            c = stage_stats(confirm_blocks)
            accepted = (
                m["wins"] + c["wins"] == 6
                and m["improvement_pct"] > aa_pct
                and c["improvement_pct"] > aa_pct
            )
            rows.append(
                {
                    "width": width,
                    "case": case,
                    "cycles": cycles,
                    "metric": metric,
                    "aa_pct": aa_pct,
                    "main_flow_khz": m["flow_khz_median"],
                    "main_phase_khz": m["phase_khz_median"],
                    "confirm_flow_khz": c["flow_khz_median"],
                    "confirm_phase_khz": c["phase_khz_median"],
                    "main_gain_pct": m["gain_pct"],
                    "confirm_gain_pct": c["gain_pct"],
                    "main_wins": m["wins"],
                    "confirm_wins": c["wins"],
                    "accepted": accepted,
                    "min_phase_khz": min(m["phase_khz_all"] + c["phase_khz_all"]),
                }
            )
    return rows


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        raise ValueError("usage: phase_pairs.py mainStage confirmStage")
    root = os.environ.get("P")
    evid = os.environ.get("EVID")
    if not root or not evid or not os.path.isabs(evid) or not os.path.isdir(evid):
        raise ValueError("P and absolute existing EVID directory must be set")

    main_samples = load_stage(root, args[0], ("aa", "main"))
    confirm_samples = load_stage(root, args[1], ("confirm",))
    rows = analyze_groups(main_samples, confirm_samples)

    out_path = os.path.join(evid, "pairs.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    stdout_writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    stdout_writer.writeheader()
    stdout_writer.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
