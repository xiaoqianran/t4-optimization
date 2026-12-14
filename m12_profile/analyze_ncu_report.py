"""Extract trace-selected T4 NCU counters without inventing Roofline data.

Fail-closed contract: exactly the expected tile set, every required counter
present and numeric, and theoretical occupancy anchored to its kernel
section in the details text. A report that cannot prove these raises
ValueError; callers classify that as a partial profile, never a pass.
"""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path


TARGET_TILE = re.compile(r"GemmShape<\s*(?:\(int\)\s*)?(\d+),\s*(?:\(int\)\s*)?(\d+),\s*(?:\(int\)\s*)?(\d+)>")
OCCUPANCY = re.compile(r"theoretical occupancy \(([\d.]+)%\)")
EXPECTED_TILES = {(128, 128, 64), (128, 128, 128)}
# CSV column -> output field. Every entry is required: a missing or
# non-numeric counter invalidates the extraction instead of becoming null.
REQUIRED_METRICS = {
    "gpu__time_duration.avg": "duration_ms_diagnostic_only",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_throughput_pct_peak_elapsed",
    "sm__inst_executed_pipe_tensor_op_imma.avg.pct_of_peak_sustained_elapsed": "tensor_imma_pct_peak_elapsed",
    "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_elapsed": "tensor_hmma_pct_peak_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "dram_throughput_pct_peak_elapsed",
    "dram__bytes.sum.per_second": "dram_bytes_gb_per_s",
    "gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed": "compute_memory_access_throughput_pct_peak_elapsed",
    "lts__t_sector_hit_rate.pct": "l2_sector_hit_pct",
    "l1tex__t_sector_hit_rate.pct": "l1tex_sector_hit_pct",
    "launch__registers_per_thread": "registers_per_thread",
    "launch__shared_mem_per_block": "shared_memory_kbyte_per_block",
    "launch__occupancy_limit_registers": "occupancy_limit_blocks_by_registers",
    "launch__occupancy_limit_shared_mem": "occupancy_limit_blocks_by_shared_memory",
    "derived__local_spilling_requests": "spill_requests",
    "inst_executed": "instructions_executed",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "active_warps_pct_peak",
}
INTEGER_FIELDS = {
    "registers_per_thread",
    "occupancy_limit_blocks_by_registers",
    "occupancy_limit_blocks_by_shared_memory",
    "spill_requests",
    "instructions_executed",
}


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


def _occupancy_by_tile(details_text: str) -> dict:
    """Anchor each occupancy value to the Kernel2 section it appears in.

    The threadblock tile is the first GemmShape after the section's
    Kernel2< marker; later GemmShape spellings in the same name are warp
    and epilogue tiles and must not be used for pairing.
    """
    result = {}
    for match in OCCUPANCY.finditer(details_text):
        section_start = details_text.rfind("Kernel2<", 0, match.start())
        if section_start < 0:
            raise ValueError("theoretical occupancy found outside a Kernel2 section")
        tile_match = TARGET_TILE.search(details_text, section_start, match.start())
        if not tile_match:
            raise ValueError("theoretical occupancy section has no GemmShape tile")
        tile = tuple(int(x) for x in tile_match.groups())
        if tile in result:
            raise ValueError(f"duplicate theoretical occupancy for tile {tile}")
        result[tile] = float(match.group(1))
    return result


def analyze_report(
    csv_text: str,
    details_text: str,
    sm_count: int = 40,
    trace_analysis: dict | None = None,
    expected_tiles=EXPECTED_TILES,
) -> dict:
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    kernel_rows = []
    for row in rows:
        name = row.get("Kernel Name", "")
        match = TARGET_TILE.search(name)
        if "Kernel2" in name and match:
            kernel_rows.append((row, tuple(int(x) for x in match.groups())))

    tiles = [tile for _, tile in kernel_rows]
    if len(tiles) != len(set(tiles)):
        raise ValueError(f"duplicate selected CUTLASS tiles: {tiles}")
    if set(tiles) != set(expected_tiles):
        raise ValueError(
            f"Expected selected CUTLASS tiles {sorted(expected_tiles)}, found {sorted(tiles)}"
        )
    occupancies = _occupancy_by_tile(details_text)
    if set(occupancies) != set(expected_tiles):
        raise ValueError(
            f"Expected theoretical occupancy for tiles {sorted(expected_tiles)}, "
            f"found {sorted(occupancies)}"
        )

    kernels = []
    for row, tile in kernel_rows:
        grid = _dimensions(row.get("Grid Size", ""))
        block = _dimensions(row.get("Block Size", ""))
        if not grid or not block:
            raise ValueError(f"tile {tile}: missing Grid Size or Block Size")
        metrics = {}
        missing = []
        for column, field in REQUIRED_METRICS.items():
            value = _integer(row, column) if field in INTEGER_FIELDS else _number(row, column)
            if value is None:
                missing.append(column)
            metrics[field] = value
        if missing:
            raise ValueError(f"tile {tile}: required NCU counters missing/non-numeric: {missing}")
        sms = _integer(row, "device__attribute_multiprocessor_count") or sm_count
        kernel = {
            "tile": list(tile),
            "kernel_name": row.get("Kernel Name", ""),
            "grid": grid,
            "block": block,
            "sm_count": sms,
            "grid_underfills_sm_count": bool(grid and grid[0] < sms),
            "theoretical_occupancy_pct": occupancies[tile],
            **metrics,
            # NCU reports launch__shared_mem_per_block in Kbyte/block
            # (1000-byte units: 65.536 Kbyte == 65536 bytes), not KiB.
            "shared_memory_bytes_per_block": round(metrics["shared_memory_kbyte_per_block"] * 1000),
        }
        if kernel["grid_underfills_sm_count"]:
            kernel["grid_underfill"] = (
                f"{grid[0]} CTAs for {sms} SMs; some SMs cannot receive a CTA in this launch."
            )
        kernels.append(kernel)

    interpretation = [
        "IMMA utilization is the relevant Tensor Core metric for these INT8 kernels; HMMA being zero is expected and is not evidence of a disabled Tensor Core path.",
        "SM/IMMA/DRAM percent-of-peak values are retained as raw diagnostics only; do not use them alone to classify compute-vs-memory limits without reconciling against independently joined trace-derived throughput.",
        "NCU replay duration is diagnostic only because clocks were dynamic and profiling replay adds instrumentation overhead. Do not compare it to the unprofiled trace duration or use it as a throughput baseline.",
        "This is a two-launch kernel profile, not a full-model Roofline. No model-wide arithmetic intensity or end-to-end bottleneck is inferred.",
    ]
    for kernel in kernels:
        if kernel["grid_underfills_sm_count"]:
            interpretation.append(
                f"Tile {kernel['tile']} launch has only {kernel['grid'][0]} CTAs for "
                f"{kernel['sm_count']} SMs, {kernel['shared_memory_bytes_per_block']} bytes shared "
                f"memory and {kernel['registers_per_thread']} registers per thread; it underfills "
                "the GPU in this launch."
            )

    trace_joined = (trace_analysis or {}).get("trace_joined_int8_gemm")
    return {
        "analysis_version": "m12-ncu-v2",
        "kernel_count": len(kernels),
        "clock_state": "dynamic (NCU --clock-control none; --pipeline-boost-state dynamic)",
        "fixed_frequency_warning": (
            "Data collection happened without fixed GPU frequencies." in details_text
        ),
        "kernels": kernels,
        "trace_joined_int8_gemm": trace_joined,
        "interpretation": interpretation,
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
