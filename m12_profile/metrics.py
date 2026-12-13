"""Single-card hot-window accounting; no GPU or Modal dependency."""
import math
import statistics


def spread(values):
    values = list(values)
    if len(values) < 2 or min(values) <= 0:
        return 0.0 if len(values) == 1 else math.inf
    return (max(values) - min(values)) / statistics.mean(values)


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def window_metrics(records, admissions, lo, hi):
    """Completion-credit metrics with carry-in/out kept explicit."""
    assert hi > lo
    seconds = hi - lo
    completed = [r for r in records if lo <= r["completed"] < hi]
    valid = [r for r in completed if r.get("valid")]
    admitted = [a for a in admissions if lo <= a["admitted"] < hi]
    by_id = {r["execution_id"]: r for r in records}
    carry_in = [r for r in valid if r["admitted"] < lo]
    carry_out = [by_id[a["execution_id"]] for a in admitted
                 if a["execution_id"] in by_id and by_id[a["execution_id"]]["completed"] >= hi
                 and by_id[a["execution_id"]].get("valid")]
    tokens = sum(r["completion_tokens"] for r in valid)
    carry_in_tokens = sum(r["completion_tokens"] for r in carry_in)
    carry_out_tokens = sum(r["completion_tokens"] for r in carry_out)
    latencies = [r["completed"] - r["admitted"] for r in valid]
    return {
        "lo": lo, "hi": hi, "seconds": seconds,
        "admitted": len(admitted), "completed": len(completed),
        "valid": len(valid), "invalid": len(completed) - len(valid),
        "tokens": tokens, "tps": tokens / seconds,
        "sps": len(valid) / seconds,
        "mean_output": tokens / len(valid) if valid else 0.0,
        "unique": len({r["id"] for r in valid}),
        "p50_completion_s": quantile(latencies, 0.50),
        "p95_completion_s": quantile(latencies, 0.95),
        "carry_in": len(carry_in), "carry_out": len(carry_out),
        "carry_in_tokens": carry_in_tokens,
        "carry_out_tokens": carry_out_tokens,
        "boundary_token_fraction": abs(carry_in_tokens - carry_out_tokens) / tokens if tokens else math.inf,
    }


def window_with_bins(records, admissions, lo, hi, bin_seconds=20):
    result = window_metrics(records, admissions, lo, hi)
    bins = [window_metrics(records, admissions, start, min(start + bin_seconds, hi))
            for start in range(lo, hi, bin_seconds)]
    result["bins"] = bins
    result["bin_tps_spread"] = spread(x["tps"] for x in bins)
    result["bin_sps_spread"] = spread(x["sps"] for x in bins)
    return result


def telemetry_window(samples, start, lo, hi, summarize_fn):
    """Return raw telemetry summary plus sampling-coverage diagnostics."""
    begin, end = start + lo, start + hi
    rows = sorted((x for x in samples if x.get("index") == 0 and begin <= x.get("t", -1) < end),
                  key=lambda x: x["t"])
    times = [x["t"] for x in rows]
    gaps = [b - a for a, b in zip([begin] + times, times + [end])]
    summary = summarize_fn(samples, begin, end, 0)
    active = summary.get("active_samples", 0)
    power_ok = bool(rows) and all(isinstance(x.get("power.draw"), (int, float)) and x["power.draw"] > 0 for x in rows)
    thermal = []
    fractions = summary.get("decoded_mask_fractions", {})
    flags = summary.get("active_reason_flags", {})
    for reason in ("hw_thermal_slowdown", "sw_thermal_slowdown", "hw_power_brake_slowdown"):
        if fractions.get(reason, 0) > 0 or any(k.endswith("." + reason) and v.get("active", 0) > 0 for k, v in flags.items()):
            thermal.append(reason)
    return {
        "summary": summary,
        "sample_count": len(rows),
        "sample_rate_hz": len(rows) / (hi - lo),
        "max_gap_s": max(gaps) if gaps else None,
        "active_fraction": active / len(rows) if rows else 0.0,
        "power_samples_valid": power_ok,
        "reason_visibility": "available" if fractions else "unavailable",
        "thermal_flags": thermal,
        "coverage_valid": len(rows) >= (hi - lo) // 2 and bool(rows) and max(gaps) <= 2.0 and active >= 0.8 * len(rows) and power_ok,
    }
