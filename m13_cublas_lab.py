"""M13 cuBLAS INT8 exact-shape discriminator (worker side).

Question: at the exact GEMM shapes the real engine runs, is cuBLAS also
stuck near the CUTLASS trace-derived ~32.86 TOPS, or does it reach the
47+ TOPS seen in earlier probes? The answer decides whether writing a
new occupancy-raising kernel is justified.

Layouts (column-major cuBLAS view):
- TN: A transposed, B not. This matches the real engine's physical
  layout (activations row-major MxK, weights row-major NxK).
- NN: both column-major native; a layout upper-bound reference only.
Algorithms: 99 = CUBLAS_GEMM_DEFAULT_TENSOR_OP, -1 = CUBLAS_GEMM_DEFAULT.
Primary decision variant is TN/99; the others bound layout/algorithm
effects so a slow TN cannot be misread as a hardware ceiling.
"""
import ctypes as C
import statistics
import subprocess
import time

from harness import CUBLAS_DISCRIMINATOR_SHAPES, DECODE_GEMM_SHAPES, REAL_GEMM_SHAPES
from native_lab import Driver, P, I, bind
from sm75_lab import upload

ALL_SHAPES = REAL_GEMM_SHAPES + DECODE_GEMM_SHAPES
VARIANTS = (
    {"layout": "TN", "transa": 1, "algo": 99, "primary": True},
    {"layout": "TN", "transa": 1, "algo": -1, "primary": False},
    {"layout": "NN", "transa": 0, "algo": 99, "primary": False},
)
# Trace-derived CUTLASS TOPS per shape (M12-03 SUMMARY, M12-05 trace join).
TRACE_TOPS = {
    (8192, 2048, 12288): 33.22, (4714, 2048, 12288): 32.63,
    (8192, 6144, 2048): 34.51, (4714, 6144, 2048): 32.90,
    (8192, 2048, 3072): 32.37, (8192, 2048, 2048): 32.17,
    (4714, 2048, 3072): 31.03, (4714, 2048, 2048): 31.06,
    (692, 2048, 12288): 34.72, (692, 6144, 2048): 27.20,
    (692, 2048, 3072): 30.18, (692, 2048, 2048): 27.15,
}
CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I = 3, 10, 72


def row_value(i):
    return i % 7 - 3


def col_value(j):
    return j % 5 - 2


def expected(i, j, k):
    return k * row_value(i) * col_value(j)


def a_bytes(m, k, transa):
    """A[i,k] = row_value(i) in the physical layout cuBLAS will read."""
    if transa:  # physical row-major MxK
        return b"".join(bytes([row_value(i) & 0xFF]) * k for i in range(m))
    seq = bytes(row_value(i) & 0xFF for i in range(m))  # column-major MxK
    return seq * k


def b_bytes(k, n):
    """B[k,j] = col_value(j); physical row-major NxK == column-major KxN."""
    return b"".join(bytes([col_value(j) & 0xFF]) * k for j in range(n))


def sample_positions(m, n, count=4096):
    corners = [(0, 0), (m - 1, 0), (0, n - 1), (m - 1, n - 1), (m // 2, n // 2)]
    positions = set(corners)
    step_i = max(1, m // 64)
    step_j = max(1, n // 64)
    for i in range(0, m, step_i):
        for j in range(0, n, step_j):
            positions.add((i, j))
    rest = sorted(positions - set(corners))
    return corners + rest[: max(0, count - len(corners))]


def sm_clock_mhz():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        parts = [p.strip() for p in out.stdout.strip().split(",")]
        return {"sm_clock_mhz": float(parts[0]), "temp_c": float(parts[1]),
                "power_w": float(parts[2])}
    except Exception:
        return {"sm_clock_mhz": None, "temp_c": None, "power_w": None}


def measure_adaptive(d, fn, target_ms=50.0, samples=7, warm_s=0.3):
    """Sustained warmup, then event-timed samples of ~target_ms each."""
    fn()
    d.sync()
    start = time.monotonic()
    launches = 1
    while time.monotonic() - start < warm_s:
        for _ in range(8):
            fn()
        d.sync()
        launches += 8
    # Estimate single-launch time, then size the inner loop.
    a, b = P(), P()
    d.ecreate(C.byref(a), 0)
    d.ecreate(C.byref(b), 0)
    try:
        d.erecord(a, None)
        fn()
        d.erecord(b, None)
        d.esync(b)
        x = C.c_float()
        d.etime(C.byref(x), a, b)
        est_ms = max(x.value, 1e-4)
        inner = max(1, min(1024, round(target_ms / est_ms)))
        values = []
        for _ in range(samples):
            d.erecord(a, None)
            for _ in range(inner):
                fn()
            d.erecord(b, None)
            d.esync(b)
            x = C.c_float()
            d.etime(C.byref(x), a, b)
            values.append(x.value / inner)
    finally:
        d.edestroy(a)
        d.edestroy(b)
    med = statistics.median(values)
    if med <= 0:
        raise RuntimeError("nonpositive timing")
    return {
        "ms": med,
        "samples_ms": values,
        "spread_pct": 100 * (max(values) - min(values)) / med,
        "inner": inner,
        "warmup_launches": launches,
    }


def run_lane(payload):
    lane = payload["lane"]
    d = Driver()
    started = time.time()
    rows = []
    errors = []
    lib = C.CDLL("libcublas.so.12")
    create = bind(lib, "cublasCreate_v2", [C.POINTER(P)])
    destroy = bind(lib, "cublasDestroy_v2", [P])
    gemm = bind(lib, "cublasGemmEx", [P, I, I, I, I, I, P, P, I, I, P, I, I, P, P, I, I, I, I])
    h = P()
    create(C.byref(h))
    # Large exact shapes can need more workspace than the cuBLAS default;
    # M13-01 failed status=15 (NOT_SUPPORTED) on the first shape without it.
    workspace = d.mem(128 * 1024 * 1024)
    bind(lib, "cublasSetWorkspace_v2", [P, P, C.c_size_t])(h, P(workspace), 128 * 1024 * 1024)
    try:
        for shape_index, (m, k, n) in enumerate(ALL_SHAPES):
            a_ptr, b_ptr, c_ptr = d.mem(m * k), d.mem(k * n), d.mem(m * n * 4)
            try:
                upload(d, b_ptr, b_bytes(k, n))
                # ABBA variant order alternates by shape to cancel clock drift.
                order = VARIANTS if shape_index % 2 == 0 else tuple(reversed(VARIANTS))
                for variant in order:
                  try:
                    transa = variant["transa"]
                    upload(d, a_ptr, a_bytes(m, k, transa))
                    alpha, beta = I(1), I(0)
                    lda = k if transa else m

                    def fn(transa=transa, lda=lda, algo=variant["algo"]):
                        gemm(h, transa, 0, m, n, k, C.byref(alpha), P(a_ptr),
                             CUDA_R_8I, lda, P(b_ptr), CUDA_R_8I, k,
                             C.byref(beta), P(c_ptr), CUDA_R_32I, m,
                             CUBLAS_COMPUTE_32I, algo)

                    clock_before = sm_clock_mhz()
                    fn()
                    d.sync()
                    positions = sample_positions(m, n)
                    bad = []
                    for i, j in positions:
                        got = d.value(c_ptr + 4 * (j * m + i), I)
                        if got != expected(i, j, k):
                            bad.append((i, j, got, expected(i, j, k)))
                    if bad:
                        raise RuntimeError(f"sample mismatch shape={(m,k,n)} {variant}: {bad[:3]}")
                    r = measure_adaptive(d, fn)
                    tops = 2 * m * n * k / (r["ms"] * 1e9)
                    trace = TRACE_TOPS.get((m, k, n))
                    rows.append({
                        "lane": lane,
                        "shape": [m, k, n],
                        "layout": variant["layout"],
                        "algo": variant["algo"],
                        "primary": variant["primary"],
                        "discriminator_shape": (m, k, n) in CUBLAS_DISCRIMINATOR_SHAPES,
                        "sampled_correct": True,
                        "checked_elements": len(positions),
                        "tops": tops,
                        "trace_cutlass_tops": trace,
                        "ratio_vs_trace": tops / trace if trace else None,
                        "clock_before": clock_before,
                        "clock_after": sm_clock_mhz(),
                        **r,
                    })
                  except Exception as exc:
                    # One unsupported variant/shape must not kill the lane;
                    # the decision falls back to the next primary candidate.
                    errors.append({
                        "lane": lane, "shape": [m, k, n],
                        "layout": variant["layout"], "algo": variant["algo"],
                        "error": f"{type(exc).__name__}: {exc}",
                    })
            finally:
                d.free(a_ptr)
                d.free(b_ptr)
                d.free(c_ptr)
    finally:
        destroy(h)
        d.free(workspace)
        d.close()
    return {
        "track": f"lane{lane}",
        "lane": lane,
        "started_unix": started,
        "ended_unix": time.time(),
        "rows": rows,
        "errors": errors,
    }


def decide(lane_results):
    """Pre-registered decision on the primary TN/99 variant.

    FLOP-weighted aggregate TOPS over discriminator shapes, median across
    lanes. >=40: occupancy hypothesis survives, kernel candidate justified.
    <=36: cuBLAS is at the same ceiling, do not write the kernel.
    Between: inconclusive, needs a same-card CUTLASS A/B.
    """
    # Primary is TN/99; if cuBLAS does not support it at these shapes,
    # TN/default is the decision variant and the substitution is recorded.
    def complete(layout, algo):
        return all(
            len([r for r in result["rows"] if r["layout"] == layout
                 and r["algo"] == algo and r["discriminator_shape"]
                 and r.get("sampled_correct")]) == len(CUBLAS_DISCRIMINATOR_SHAPES)
            for result in lane_results
        )

    if complete("TN", 99):
        primary_layout, primary_algo = "TN", 99
    elif complete("TN", -1):
        primary_layout, primary_algo = "TN", -1
    else:
        raise ValueError("no TN variant completed all discriminator shapes")
    per_lane = []
    for result in lane_results:
        rows = [r for r in result["rows"]
                if r["layout"] == primary_layout and r["algo"] == primary_algo
                and r["discriminator_shape"] and r.get("sampled_correct")]
        flops = sum(2 * r["shape"][0] * r["shape"][1] * r["shape"][2] for r in rows)
        seconds = sum(r["ms"] for r in rows) / 1000.0
        per_lane.append(flops / seconds / 1e12)
    aggregate = statistics.median(per_lane)
    if aggregate >= 40:
        verdict = "occupancy_hypothesis_survives"
    elif aggregate <= 36:
        verdict = "same_ceiling_do_not_write_kernel"
    else:
        verdict = "inconclusive"
    return {
        "primary_variant": f"{primary_layout} algo{primary_algo}",
        "per_lane_aggregate_tops": per_lane,
        "median_aggregate_tops": aggregate,
        "trace_reference_tops": 32.86,
        "verdict": verdict,
    }
