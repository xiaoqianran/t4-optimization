"""Extract trace-selected T4 NCU counters without inventing Roofline data."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path


TARGET_TILE = re.compile(r"GemmShape<\s*(?:\(int\)\s*)?(\d+),\s*(?:\(int\)\s*)?(\d+),\s*(?:\(int\)\s*)?(\d+)>")
OCCUPANCY = re.compile(r"theoretical occupancy \(([\d.]+)%\)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _number(row: dict, key: str):
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _integer(row: dict, key: str):
    value = _number(row, key)
    return int(value) if value is not None else None


def _dimensions(value: str):
    match = re.search(r"\((\d+),\s*(\d+),\s*(\d+)\)", value or "")
    return [int(x) for x in match.groups()] if match else None


def analyze_report(
    csv_text: str,
    details_text: str,
    sm_count: int = 40,
    trace_analysis: dict | None = None,
) -> dict:
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    kernel_rows = []
    for row in rows:
        name = row.get("Kernel Name", "")
        match = TARGET_TILE.search(name)
        if "Kernel2" in name and match:
            kernel_rows.append((row, [int(x) for x in match.groups()]))

    occupancies = [float(x) for x in OCCUPANCY.findall(details_text)]
    if len(kernel_rows) != 2:
        raise ValueError(f"Expected exactly two selected CUTLASS kernels, found {len(kernel_rows)}")
    if len(occupancies) != len(kernel_rows):
        raise ValueError(
            f"Expected {len(kernel_rows)} theoretical occupancy values, found {len(occupancies)}"
        )

    kernels = []
    for index, (row, tile) in enumerate(kernel_rows):
        grid = _dimensions(row.get("Grid Size", ""))
        block = _dimensions(row.get("Block Size", ""))
        sms = _integer(row, "device__attribute_multiprocessor_count") or sm_count
        kernel = {
            "tile": tile,
            "kernel_name": row.get("Kernel Name", ""),
            "grid": grid,
            "block": block,
            "sm_count": sms,
            "grid_underfills_sm_count": bool(grid and grid[0] < sms),
            "theoretical_occupancy_pct": occupancies[index],
            "duration_ms_diagnostic_only": _number(row, "gpu__time_duration.avg"),
            "sm_throughput_pct_peak_elapsed": _number(
                row, "sm__throughput.avg.pct_of_peak_sustained_elapsed"
            ),
            "tensor_imma_pct_peak_elapsed": _number(
                row, "sm__inst_executed_pipe_tensor_op_imma.avg.pct_of_peak_sustained_elapsed"
            ),
            "tensor_hmma_pct_peak_elapsed": _number(
                row, "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_elapsed"
            ),
            "dram_throughput_pct_peak_elapsed": _number(
                row, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
            ),
            "dram_bytes_gb_per_s": _number(row, "dram__bytes.sum.per_second"),
            "compute_memory_access_throughput_pct_peak_elapsed": _number(
                row, "gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed"
            ),
            "l2_sector_hit_pct": _number(row, "lts__t_sector_hit_rate.pct"),
            "l1tex_sector_hit_pct": _number(row, "l1tex__t_sector_hit_rate.pct"),
            "registers_per_thread": _integer(row, "launch__registers_per_thread"),
            "shared_memory_kib_per_block": _number(row, "launch__shared_mem_per_block"),
            "occupancy_limit_blocks_by_registers": _integer(
                row, "launch__occupancy_limit_registers"
            ),
            "occupancy_limit_blocks_by_shared_memory": _integer(
                row, "launch__occupancy_limit_shared_mem"
            ),
            "spill_requests": _integer(row, "derived__local_spilling_requests"),
            "instructions_executed": _integer(row, "inst_executed"),
            "active_warps_pct_peak": _number(
                row, "sm__warps_active.avg.pct_of_peak_sustained_active"
            ),
        }
        if kernel["grid_underfills_sm_count"]:
            kernel["grid_underfill"] = (
                f"{grid[0]} CTAs for {sms} SMs; some SMs cannot receive a CTA in this launch."
            )
        kernels.append(kernel)

    trace_joined = (trace_analysis or {}).get("trace_joined_int8_gemm")
    return {
        "analysis_version": "m12-ncu-v1",
        "kernel_count": len(kernels),
        "clock_state": "dynamic (NCU --clock-control none; --pipeline-boost-state dynamic)",
        "fixed_frequency_warning": (
            "Data collection happened without fixed GPU frequencies." in details_text
        ),
        "kernels": kernels,
        "trace_joined_int8_gemm": trace_joined,
        "interpretation": [
            "IMMA utilization is the relevant Tensor Core metric for these INT8 kernels; HMMA being zero is expected and is not evidence of a disabled Tensor Core path.",
            "SM/IMMA/DRAM percent-of-peak values are retained as raw diagnostics only. In M12-03 they do not reconcile with independently joined trace-derived TOPS, so do not use them alone to classify compute-vs-memory limits.",
            "The Decode launch has only 32 CTAs for 40 SMs and uses 65.536 KiB shared memory plus 253 registers per thread. The observed launch underfills the GPU and is limited to one CTA per SM by both registers and shared memory.",
            "NCU replay duration is diagnostic only because clocks were dynamic and profiling replay adds instrumentation overhead. Do not compare it to the unprofiled trace duration or use it as a throughput baseline.",
            "The NCU run used a finite dev[:384] workload, while the trace-derived throughput comes from the separate M12-05 sustained 384-outstanding run. Their launch grids are not interchangeable.",
            "This is a two-launch kernel profile, not a full-model Roofline. No model-wide arithmetic intensity or end-to-end bottleneck is inferred.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sm-count", type=int, default=40)
    parser.add_argument("--trace-analysis", type=Path)
    args = parser.parse_args()
    trace_analysis = (
        json.loads(args.trace_analysis.read_text(encoding="utf-8"))
        if args.trace_analysis else None
    )
    result = analyze_report(
        args.csv.read_text(encoding="utf-8"),
        args.details.read_text(encoding="utf-8"),
        args.sm_count,
        trace_analysis,
    )
    result.update({
        "ncu_report_bytes": args.report.stat().st_size,
        "ncu_report_sha256": sha256_file(args.report),
        "raw_csv_sha256": sha256_file(args.csv),
        "details_sha256": sha256_file(args.details),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "kernel_count": result["kernel_count"],
        "kernels": [
            {
                "tile": x["tile"],
                "grid": x["grid"],
                "imma_pct": x["tensor_imma_pct_peak_elapsed"],
                "dram_pct": x["dram_throughput_pct_peak_elapsed"],
                "occupancy_pct": x["theoretical_occupancy_pct"],
                "spill_requests": x["spill_requests"],
            }
            for x in result["kernels"]
        ],
        "fixed_frequency_warning": result["fixed_frequency_warning"],
        "trace_joined_int8_gemm": result["trace_joined_int8_gemm"],
    }, ensure_ascii=False, indent=2))
