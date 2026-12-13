"""CPU-only conservative analysis of the one-card Modal profiler archive."""
import argparse
import collections
import gzip
import json
import math
import statistics
from pathlib import Path

from m12_profile.analyze_phase14 import unique, trace_stats, exclusive


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def kernel_summary(path):
    data = read_json(path)
    events = data.get("traceEvents", [])
    cumulative = collections.Counter()
    counts = collections.Counter()
    intervals = []
    cuda_api = collections.Counter()
    ops = []
    for event in events:
        if event.get("ph") != "X" or not isinstance(event.get("dur"), (int, float)):
            continue
        name = str(event.get("name", "unknown"))
        cat = str(event.get("cat", ""))
        if "kernel" in cat.split(",") and event["dur"] > 0:
            cumulative[name] += float(event["dur"])
            counts[name] += 1
            intervals.append((float(event["ts"]), float(event["ts"]) + float(event["dur"]), name))
        elif "cuda_runtime" in cat or "cuda_driver" in cat:
            cuda_api[name] += float(event["dur"])
        elif cat == "cpu_op" and any(x in name for x in ("aten::mm", "aten::addmm", "aten::bmm", "aten::linear")):
            args = event.get("args", {})
            dims = args.get("Input Dims") or args.get("input_dims")
            types = args.get("Input type") or args.get("input_types")
            estimate = estimate_matmul(name, dims, types)
            if estimate:
                ops.append(estimate)
    union = 0.0
    if intervals:
        end = None
        for start, stop, _ in sorted(intervals):
            if end is None or start > end:
                union += stop - start
                end = stop
            elif stop > end:
                union += stop - end
                end = stop
    exclusive_time = exclusive(intervals)
    return {
        "file": Path(path).name,
        "kernel_event_count": sum(counts.values()),
        "kernel_unique_names": len(counts),
        "kernel_cumulative_us": sum(cumulative.values()),
        "kernel_active_union_us": union,
        "kernel_exclusive_us_by_name": dict(sorted(exclusive_time.items(), key=lambda x: x[1], reverse=True)[:30]),
        "top_kernels_cumulative": [
            {"name": name, "count": counts[name], "cumulative_us": value,
             "mean_us": value / counts[name]}
            for name, value in cumulative.most_common(30)
        ],
        "top_cuda_api_cumulative": [
            {"name": name, "cumulative_us": value}
            for name, value in cuda_api.most_common(20)
        ],
        "shape_derived_matmul_estimates": sorted(ops, key=lambda x: x["flops_estimate"], reverse=True)[:30],
        "timing_note": "Cumulative kernel durations can overlap; kernel_active_union_us deduplicates overlap. Exclusive-by-name time is conservative; it is not a hardware-counter Roofline measurement.",
    }


def _dtype_bytes(types):
    if not types:
        return None
    s = str(types).lower()
    if "half" in s or "float16" in s or "bfloat16" in s:
        return 2
    if "float" in s or "int32" in s:
        return 4
    if "int8" in s or "char" in s:
        return 1
    return None


def estimate_matmul(name, dims, types):
    if not isinstance(dims, list) or len(dims) < 2:
        return None
    try:
        a = dims[0]
        b = dims[1]
        if not isinstance(a, list) or not isinstance(b, list) or len(a) < 2 or len(b) < 2:
            return None
        m, k = int(a[-2]), int(a[-1])
        kb, n = int(b[-2]), int(b[-1])
        if min(m, k, kb, n) <= 0 or k != kb:
            return None
        size = _dtype_bytes(types)
        if size is None:
            return None
        flops = 2 * m * n * k
        min_bytes = (m * k + k * n + m * n) * size
        return {"op": name, "m": m, "n": n, "k": k, "dtype_bytes": size,
                "flops_estimate": flops, "minimum_tensor_bytes_estimate": min_bytes,
                "arithmetic_intensity_estimate_flop_per_byte": flops / min_bytes,
                "note": "shape-derived minimum tensor bytes; not measured DRAM traffic"}
    except (TypeError, ValueError, IndexError):
        return None


def analyze(root):
    root = Path(root)
    diag = root / "diag"
    rows, dropped = [], 0
    for path in sorted(diag.glob("diag-*.json")):
        item = read_json(path)
        rows.extend(item.get("rows", []))
        dropped += int(item.get("dropped", 0))
    steps, dup_steps = unique(rows, "scheduler_step")
    batches, dup_batches = unique(rows, "runner_batch")
    executes, dup_executes = unique(rows, "runner_execute")
    timings, dup_timings = unique(rows, "scheduler_cpu")
    nonempty = {key: row for key, row in steps.items() if row.get("total", 0) > 0}
    phases = collections.defaultdict(lambda: {"steps": 0, "tokens": collections.Counter(),
                                               "matched_batches": 0, "logical_tokens": 0,
                                               "padded_tokens": 0, "modes": collections.Counter(),
                                               "scheduler_cpu_us": []})
    rejected = collections.Counter()
    for key, row in nonempty.items():
        phase = row.get("phase", "unknown")
        out = phases[phase]
        out["steps"] += 1
        out["tokens"].update(row.get("tokens", {}))
        batch = batches.get(key)
        if batch is None or key not in executes:
            rejected["missing_runner"] += 1
        elif batch.get("logical") != row.get("total") or batch.get("padded", 0) < batch.get("logical", 0):
            rejected["batch_count_mismatch"] += 1
        else:
            out["matched_batches"] += 1
            out["logical_tokens"] += batch["logical"]
            out["padded_tokens"] += batch["padded"]
            out["modes"][batch.get("mode", "unknown")] += 1
        timing = timings.get(key)
        if timing:
            out["scheduler_cpu_us"].append(timing["duration_ns"] / 1000)
    phase_report = {}
    for name, item in phases.items():
        times = item.pop("scheduler_cpu_us")
        padded = item["padded_tokens"]
        item["padding_fraction"] = 1 - item["logical_tokens"] / padded if padded else None
        item["scheduler_cpu_median_us"] = statistics.median(times) if times else None
        item["tokens"] = dict(item["tokens"])
        item["modes"] = dict(item["modes"])
        phase_report[name] = item
    traces = [trace_stats(path, nonempty) for path in sorted((root / "trace").glob("*.json*"))]
    kernels = [kernel_summary(path) for path in sorted((root / "trace").glob("*.json*"))]
    result = {
        "diagnostic_rows": len(rows), "dropped_rows": dropped,
        "nonempty_scheduler_steps": len(nonempty),
        "matched_batches": sum(x["matched_batches"] for x in phase_report.values()),
        "duplicates": {"scheduler": dup_steps, "runner_batch": dup_batches,
                       "runner_execute": dup_executes, "scheduler_cpu": dup_timings},
        "rejected": dict(rejected), "phase": phase_report,
        "traces": traces, "kernel_summaries": kernels,
        "roofline_status": "shape-derived estimates only unless a separate NCU counter capture is present",
    }
    if not nonempty or not traces:
        raise RuntimeError("missing scheduler steps or profiler traces")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    result = analyze(args.run_dir)
    path = args.run_dir / "analysis.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"analysis": str(path), "steps": result["nonempty_scheduler_steps"],
                      "traces": len(result["traces"]), "kernels": sum(x["kernel_event_count"] for x in result["kernel_summaries"])}, indent=2))
