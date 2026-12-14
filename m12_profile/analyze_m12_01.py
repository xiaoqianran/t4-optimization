"""CPU-only attribution of the archived M12-05 trace for M12-01."""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_trace(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)["traceEvents"]


def load_diagnostics(diag_dir: Path) -> tuple[dict, dict]:
    phase_by_key = {}
    counts = collections.Counter()
    for path in sorted(diag_dir.glob("diag-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            event = row.get("event")
            if event:
                counts[event] += 1
            if event == "scheduler_step" and row.get("total", 0) > 0:
                phase_by_key[(row["signature"], str(row["occurrence"]))] = row["phase"]
    return phase_by_key, counts


def attribute_kernel_events(events: list[dict], phase_by_key: dict) -> tuple[list[dict], dict]:
    """Map GPU kernel correlations through CPU launch events and CPU step scopes."""
    scopes = collections.defaultdict(list)
    annotation_counts = collections.Counter()
    for event in events:
        if event.get("ph") != "X" or not event.get("name", "").startswith("PHASE14_STEP|"):
            continue
        category = event.get("cat")
        if category == "user_annotation":
            annotation_counts["cpu_phase14_step"] += 1
            try:
                _, signature, occurrence = event["name"].split("|")
            except ValueError:
                continue
            key = (signature, str(occurrence))
            if key in phase_by_key:
                scopes[(event.get("pid"), event.get("tid"))].append(
                    (event["ts"], event["ts"] + event.get("dur", 0), key)
                )
        elif category == "gpu_user_annotation":
            annotation_counts["gpu_mirrored_phase14_step"] += 1

    launches = collections.defaultdict(list)
    for event in events:
        category = event.get("cat", "")
        if (
            event.get("ph") == "X"
            and ("cuda_runtime" in category or "cuda_driver" in category)
            and "launch" in event.get("name", "").lower()
        ):
            correlation = (event.get("args") or {}).get("correlation")
            if correlation is not None:
                launches[correlation].append(event)

    output = []
    reasons = collections.Counter()
    for event in events:
        if event.get("ph") != "X" or "kernel" not in event.get("cat", "").split(","):
            continue
        if event.get("dur", 0) <= 0:
            continue
        args = event.get("args") or {}
        correlation = args.get("correlation")
        launch_rows = launches.get(correlation, [])
        phase = "unattributed"
        if correlation is None or not launch_rows:
            reason = "no_cpu_launch_correlation"
        elif len(launch_rows) != 1:
            reason = "multiple_cpu_launch_events"
        else:
            launch = launch_rows[0]
            candidates = {
                key
                for start, end, key in scopes.get((launch.get("pid"), launch.get("tid")), [])
                if start <= launch["ts"] <= end
            }
            if len(candidates) == 1:
                key = next(iter(candidates))
                phase = phase_by_key.get(key, "phase_unknown")
                reason = "unique_phase_launch"
            elif not candidates:
                reason = "outside_phase_scope"
            else:
                reason = "ambiguous_phase_scope"
        reasons[reason] += 1
        output.append({
            "name": event.get("name", ""),
            "ts": event["ts"],
            "dur": event["dur"],
            "phase": phase,
            "reason": reason,
            "args": args,
        })
    annotation_counts["cpu_phase_scopes"] = sum(len(v) for v in scopes.values())
    annotation_counts["unique_launch_correlations"] = sum(len(v) == 1 for v in launches.values())
    return output, {"reasons": dict(reasons), "annotations": dict(annotation_counts)}


def exclusive_union(rows: list[dict]) -> dict:
    """Partition GPU active time; overlapping phase labels remain explicit."""
    points = collections.defaultdict(collections.Counter)
    for row in rows:
        start, end = row["ts"], row["ts"] + row["dur"]
        if end > start:
            label = row["phase"]
            points[start][label] += 1
            points[end][label] -= 1
    active = collections.Counter()
    result = collections.Counter()
    previous = None
    for timestamp in sorted(points):
        labels = [name for name, count in active.items() if count > 0]
        if previous is not None and labels:
            label = labels[0] if len(labels) == 1 else "overlap"
            result[label] += timestamp - previous
        active.update(points[timestamp])
        previous = timestamp
    return {key: round(value, 3) for key, value in result.items()}


def _counter(values) -> list:
    return [{"value": key, "count": count} for key, count in values.most_common()]


def trace_joined_int8_gemm(events: list[dict], gpu_active_union_us: float) -> dict:
    """Join CUTLASS INT8 Mixed kernels to exact CPU GEMM dimensions by External id."""
    cpu_shapes = {}
    for event in events:
        if event.get("cat") != "cpu_op" or event.get("name") != "_C::cutlass_scaled_mm":
            continue
        args = event.get("args") or {}
        external_id = args.get("External id")
        dims = args.get("Input Dims") or []
        if external_id is None or len(dims) < 3:
            continue
        try:
            m, k = dims[1]
            k2, n = dims[2]
        except (TypeError, ValueError):
            continue
        if k == k2:
            cpu_shapes[external_id] = (int(m), int(k), int(n))

    by_shape = collections.defaultdict(list)
    unmatched = []
    all_cutlass_time_us = 0.0
    for event in events:
        if event.get("cat") != "kernel" or "cutlass::Kernel2" not in event.get("name", ""):
            continue
        all_cutlass_time_us += event.get("dur", 0)
        if "GemmShape<128, 128, 64>" not in event.get("name", ""):
            continue
        external_id = (event.get("args") or {}).get("External id")
        shape = cpu_shapes.get(external_id)
        if shape is None:
            unmatched.append(event)
        else:
            by_shape[shape].append(event.get("dur", 0))

    rows = []
    total_flops = 0
    total_time_us = 0.0
    for (m, k, n), durations in by_shape.items():
        time_us = sum(durations)
        flops_per_call = 2 * m * n * k
        flops = flops_per_call * len(durations)
        total_flops += flops
        total_time_us += time_us
        rows.append({
            "M": m,
            "K": k,
            "N": n,
            "calls": len(durations),
            "mean_us": round(time_us / len(durations), 3),
            "cumulative_us": round(time_us, 3),
            "GFLOP_per_call": round(flops_per_call / 1e9, 3),
            "TOPS": round(flops / (time_us * 1e-6) / 1e12, 3) if time_us else None,
        })
    rows.sort(key=lambda row: row["cumulative_us"], reverse=True)
    matched_calls = sum(row["calls"] for row in rows)
    return {
        "kernel_variant": "CUTLASS GemmShape<128, 128, 64>",
        "matched_invocations": matched_calls,
        "unmatched_variant_events": len(unmatched),
        "shape_configurations": len(rows),
        "total_tflop": round(total_flops / 1e12, 3),
        "matched_kernel_time_us": round(total_time_us, 3),
        "aggregate_tops": round(total_flops / (total_time_us * 1e-6) / 1e12, 3)
        if total_time_us else None,
        "total_cutlass_kernel_time_us": round(all_cutlass_time_us, 3),
        "matched_fraction_of_cutlass_time_pct": round(
            total_time_us / all_cutlass_time_us * 100, 3
        ) if all_cutlass_time_us else None,
        "share_of_gpu_active_union_time_pct": round(
            total_time_us / gpu_active_union_us * 100, 3
        ) if gpu_active_union_us else None,
        "per_shape": rows,
        "interpretation_limit": (
            "Trace-derived throughput uses exact CPU op dimensions joined to GPU kernel events; "
            "it is not an NCU replay duration or a model-wide Roofline."
        ),
    }


def analyze(trace_path: Path, diag_dir: Path) -> dict:
    events = read_trace(trace_path)
    phase_by_key, diag_counts = load_diagnostics(diag_dir)
    kernels, attribution = attribute_kernel_events(events, phase_by_key)

    by_name = collections.defaultdict(list)
    for row in kernels:
        by_name[row["name"]].append(row)
    top_kernels = []
    for name, rows in sorted(
        by_name.items(), key=lambda item: sum(x["dur"] for x in item[1]), reverse=True
    )[:20]:
        durations = [row["dur"] for row in rows]
        top_kernels.append({
            "name": name,
            "count": len(rows),
            "cumulative_us": round(sum(durations), 3),
            "mean_us": round(sum(durations) / len(durations), 3),
            "max_us": round(max(durations), 3),
            "phase_counts": dict(collections.Counter(x["phase"] for x in rows)),
        })

    cutlass = collections.defaultdict(list)
    for row in kernels:
        if "cutlass::Kernel2" not in row["name"]:
            continue
        match = re.search(r"GemmShape<(\d+),\s*(\d+),\s*(\d+)>", row["name"])
        if match:
            cutlass[tuple(int(x) for x in match.groups())].append(row)
    cutlass_variants = []
    for tile, rows in sorted(cutlass.items()):
        args = [x["args"] for x in rows]
        cutlass_variants.append({
            "tile": list(tile),
            "count": len(rows),
            "cumulative_us": round(sum(x["dur"] for x in rows), 3),
            "phase_counts": dict(collections.Counter(x["phase"] for x in rows)),
            "grid": _counter(collections.Counter(tuple(x.get("grid", [])) for x in args)),
            "registers_per_thread": _counter(collections.Counter(x.get("registers per thread") for x in args)),
            "shared_memory_bytes": _counter(collections.Counter(x.get("shared memory") for x in args)),
            "trace_occupancy_estimate_pct": _counter(
                collections.Counter(x.get("est. achieved occupancy %") for x in args)
            ),
        })

    cpu_ops = collections.defaultdict(list)
    for event in events:
        if event.get("cat") == "cpu_op":
            external_id = (event.get("args") or {}).get("External id")
            if external_id is not None:
                cpu_ops[external_id].append(event)
    fp16_gemm = []
    seen_fp16 = set()
    for row in kernels:
        if "turing_fp16_s1688gemm" not in row["name"]:
            continue
        external_id = row["args"].get("External id")
        for op in cpu_ops.get(external_id, []):
            op_args = op.get("args") or {}
            key = (row["name"], op.get("name"), str(op_args.get("Input Dims")))
            if key not in seen_fp16:
                seen_fp16.add(key)
                fp16_gemm.append({
                    "kernel": row["name"],
                    "cpu_op": op.get("name"),
                    "input_dims": op_args.get("Input Dims"),
                    "input_strides": op_args.get("Input Strides"),
                    "external_id": external_id,
                })

    targets = []
    target_specs = {
        (128, 128, 64): ("mixed-cutlass-128x128x64", "Mixed-phase dominant INT8 GEMM"),
        (128, 128, 128): ("decode-cutlass-128x128x128", "Decode-phase INT8 GEMM"),
    }
    for tile, (target_id, rationale) in target_specs.items():
        rows = cutlass.get(tile, [])
        if rows:
            ordered = sorted(rows, key=lambda x: x["ts"])
            selected = ordered[399] if len(ordered) >= 400 else None
            targets.append({
                "id": target_id,
                "rationale": rationale,
                "kernel_name_pattern": f"GemmShape<{tile[0]}, {tile[1]}, {tile[2]}>",
                "ncu_invocation_number": 400,
                "trace_selected_invocation_grid": (
                    selected["args"].get("grid") if selected else None
                ),
                "count": len(rows),
                "cumulative_us": round(sum(x["dur"] for x in rows), 3),
                "phase_counts": dict(collections.Counter(x["phase"] for x in rows)),
                "trace_registers_per_thread": sorted({
                    x["args"].get("registers per thread") for x in rows
                    if x["args"].get("registers per thread") is not None
                }),
                "trace_shared_memory_bytes": sorted({
                    x["args"].get("shared memory") for x in rows
                    if x["args"].get("shared memory") is not None
                }),
                "trace_occupancy_estimate_pct": sorted({
                    x["args"].get("est. achieved occupancy %") for x in rows
                    if x["args"].get("est. achieved occupancy %") is not None
                }),
                "grid_configurations": _counter(collections.Counter(
                    tuple(x["args"].get("grid", [])) for x in rows
                )),
            })

    active_union = exclusive_union(kernels)
    active_total = round(sum(active_union.values()), 3)
    trace_joined = trace_joined_int8_gemm(events, active_total)
    unattributed = [x for x in kernels if x["phase"] == "unattributed"]
    unattributed_groups = collections.defaultdict(list)
    for row in unattributed:
        unattributed_groups[row["name"]].append(row)
    unattributed_summary = [
        {
            "name": name,
            "count": len(rows),
            "cumulative_us": round(sum(x["dur"] for x in rows), 3),
        }
        for name, rows in sorted(
            unattributed_groups.items(), key=lambda item: sum(x["dur"] for x in item[1]), reverse=True
        )
    ]

    return {
        "analysis_version": "m12-01-v1",
        "trace_sha256": sha256_file(trace_path),
        "diag_files": {
            path.name: sha256_file(path) for path in sorted(diag_dir.glob("diag-*.json"))
        },
        "diagnostics": {
            "nonempty_scheduler_steps": len(phase_by_key),
            "scheduler_step_rows": diag_counts.get("scheduler_step", 0),
            "runner_batch_rows": diag_counts.get("runner_batch", 0),
            "runner_execute_rows": diag_counts.get("runner_execute", 0),
        },
        "phase14_annotations": attribution["annotations"],
        "kernel_event_count": len(kernels),
        "kernel_cumulative_us": round(sum(x["dur"] for x in kernels), 3),
        "gpu_active_union_us": active_total,
        "gpu_active_union_us_by_label": active_union,
        "certified_phase_active_fraction": round(
            sum(active_union.get(x, 0) for x in ("prefill", "mixed", "decode")) / active_total, 6
        ) if active_total else None,
        "attribution_reasons": attribution["reasons"],
        "unattributed_kernel_groups": unattributed_summary,
        "top_kernels_cumulative": top_kernels,
        "cutlass_variants": cutlass_variants,
        "ncu_targets": targets,
        "trace_joined_int8_gemm": trace_joined,
        "unattributed_fp16_gemm_cpu_ops": fp16_gemm,
        "interpretation_limits": [
            "Kernel cumulative durations can overlap; use GPU active-union time for time coverage.",
            "Outside-scope kernels have CPU launch correlations but launch outside PHASE14_STEP; they are not missing trace records.",
            "Trace register/shared-memory/occupancy fields are profiler estimates, not Nsight Compute hardware-counter results.",
            "No measured DRAM bytes, achieved Tensor Core throughput, or hardware-counter Roofline is claimed by this CPU analysis.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--diag-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.trace, args.diag_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "kernel_event_count": result["kernel_event_count"],
        "gpu_active_union_us": result["gpu_active_union_us"],
        "attribution_reasons": result["attribution_reasons"],
        "ncu_targets": result["ncu_targets"],
    }, ensure_ascii=False, indent=2))
