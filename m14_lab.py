"""M14 parallel tracks: A cuBLAS+epilogue composite, B small-tile GEMM.

Both tracks use identical shapes, input pattern, scales, and oracle so
results are directly comparable to each other and to the CUTLASS trace.
Output semantics match the real engine: fp16 row-major MxN with
per-row activation scale * per-column weight scale.
"""
import array
import base64
import ctypes as C
import statistics
import struct
import time

from harness import validate_gemm_shape
from m13_cublas_lab import a_bytes, b_bytes, col_value, row_value, sample_positions, sm_clock_mhz
from native_lab import Driver, I, P, U32, U64, bind
from sm75_lab import module, upload

SHAPES = tuple(
    (m, 2048, 12288) for m in (542, 555, 574, 603, 611, 621, 608)
) + ((603, 6144, 2048), (603, 2048, 3072), (603, 2048, 2048))
TRACE_TOPS = {shape: 32.86 for shape in SHAPES}
CANDIDATES = {
    "gemm_32x64": (32, 64, 128),
    "gemm_64x64": (64, 64, 128),
    "gemm_128x64": (128, 64, 256),
    "gemm_64x128": (64, 128, 256),
}


def row_scale(i):
    return 0.001 * (1 + i % 5)


def col_scale(j):
    return 0.002 * (1 + j % 3)


def expected_fp16(i, j, k):
    v = k * row_value(i) * col_value(j) * row_scale(i) * col_scale(j)
    return struct.unpack("<e", struct.pack("<e", v))[0]


def scales_bytes(count, fn):
    return array.array("f", [fn(i) for i in range(count)]).tobytes()


def check_output(d, out_ptr, m, k, n):
    positions = sample_positions(m, n)
    bad = []
    for i, j in positions:
        got = d.value(out_ptr + 2 * (i * n + j), C.c_uint16)
        got_f = struct.unpack("<e", struct.pack("<H", got))[0]
        exp = expected_fp16(i, j, k)
        if abs(got_f - exp) > max(0.01, abs(exp) * 0.01):
            bad.append((i, j, got_f, exp))
            if len(bad) >= 3:
                break
    if bad:
        raise RuntimeError(f"output mismatch shape={(m, k, n)}: {bad}")
    return len(positions)


def measure(d, fn, target_ms=50.0, samples=7, warm_s=0.3):
    from m13_cublas_lab import measure_adaptive

    return measure_adaptive(d, fn, target_ms=target_ms, samples=samples, warm_s=warm_s)


def launch(d, fn, grid_x, grid_y, threads, args, stream=None):
    params = (P * len(args))(*(C.cast(C.byref(x), P) for x in args))
    d.launch(fn, grid_x, grid_y, 1, threads, 1, 1, 0, stream, params, None)


def run_track_a(d, fs, lane):
    """cuBLAS TN INT8 -> int32, then scaling epilogue -> fp16."""
    lib = C.CDLL("libcublas.so.12")
    create = bind(lib, "cublasCreate_v2", [C.POINTER(P)])
    destroy = bind(lib, "cublasDestroy_v2", [P])
    gemm = bind(lib, "cublasGemmEx", [P, I, I, I, I, I, P, P, I, I, P, I, I, P, P, I, I, I, I])
    h = P()
    create(C.byref(h))
    workspace = d.mem(128 * 1024 * 1024)
    bind(lib, "cublasSetWorkspace_v2", [P, P, C.c_size_t])(h, P(workspace), 128 * 1024 * 1024)
    rows = []
    try:
        for m, k, n in SHAPES:
            validate_gemm_shape(m, k, n)
            a_ptr, b_ptr = d.mem(m * k), d.mem(k * n)
            c_ptr, out_ptr = d.mem(m * n * 4), d.mem(m * n * 2)
            rs_ptr, cs_ptr = d.mem(m * 4), d.mem(n * 4)
            try:
                upload(d, a_ptr, a_bytes(m, k, 1))
                upload(d, b_ptr, b_bytes(k, n))
                upload(d, rs_ptr, scales_bytes(m, row_scale))
                upload(d, cs_ptr, scales_bytes(n, col_scale))
                alpha, beta = I(1), I(0)

                def gemm_fn():
                    gemm(h, 1, 0, m, n, k, C.byref(alpha), P(a_ptr), 3, k,
                         P(b_ptr), 3, k, C.byref(beta), P(c_ptr), 10, m, 72, 99)

                def epilogue_fn():
                    launch(d, fs["epilogue_scale_colmajor"],
                           (m + 1023) // 1024, n, 256,
                           [U64(c_ptr), U64(rs_ptr), U64(cs_ptr), U64(out_ptr),
                            U32(m), U32(n)])

                def epilogue_tiled_fn():
                    launch(d, fs["epilogue_scale_tiled"],
                           (m + 63) // 64, (n + 15) // 16, 256,
                           [U64(c_ptr), U64(rs_ptr), U64(cs_ptr), U64(out_ptr),
                            U32(m), U32(n)])

                def composite_fn():
                    gemm_fn()
                    epilogue_fn()

                def composite_tiled_fn():
                    gemm_fn()
                    epilogue_tiled_fn()

                # Pipelined: split N into 4 chunks over 2 streams so the
                # epilogue of chunk i overlaps the GEMM of chunk i+1.
                cuda = C.CDLL("libcuda.so.1")
                stream_create = bind(cuda, "cuStreamCreate", [C.POINTER(P), C.c_uint])
                stream_sync = bind(cuda, "cuStreamSynchronize", [P])
                stream_destroy = bind(cuda, "cuStreamDestroy_v2", [P])
                set_stream = bind(lib, "cublasSetStream_v2", [P, P])
                streams = []
                for _ in range(2):
                    st = P()
                    stream_create(C.byref(st), 0)
                    streams.append(st)
                handles = []
                for _ in range(2):
                    hh = P()
                    create(C.byref(hh))
                    bind(lib, "cublasSetWorkspace_v2", [P, P, C.c_size_t])(
                        hh, P(workspace), 128 * 1024 * 1024)
                    handles.append(hh)

                def composite_pipelined_fn():
                    chunks = 4
                    cn = n // chunks
                    for ci in range(chunks):
                        st = streams[ci % 2]
                        hh = handles[ci % 2]
                        set_stream(hh, st)
                        gemm(hh, 1, 0, m, cn, k, C.byref(alpha), P(a_ptr), 3, k,
                             P(b_ptr + ci * cn * k), 3, k, C.byref(beta),
                             P(c_ptr + ci * cn * m * 4), 10, m, 72, 99)
                        launch(d, fs["epilogue_scale_tiled"],
                               (m + 63) // 64, (cn + 15) // 16, 256,
                               [U64(c_ptr + ci * cn * m * 4), U64(rs_ptr),
                                U64(cs_ptr + ci * cn * 4), U64(out_ptr + ci * cn * 2),
                                U32(m), U32(n)], stream=st)
                    for st in streams:
                        stream_sync(st)

                # Padded composite: round M up to 64 so cuBLAS takes
                # the fast path; epilogue writes padded rows into a
                # padded output buffer, real rows are the first m.
                mp = (m + 63) // 64 * 64
                ap_ptr = d.mem(mp * k)
                cp_ptr = d.mem(mp * n * 4)
                outp_ptr = d.mem(mp * n * 2)
                rsp_ptr = d.mem(mp * 4)
                upload(d, ap_ptr, a_bytes(m, k, 1) + bytes((mp - m) * k))
                upload(d, rsp_ptr, scales_bytes(mp, row_scale))

                def composite_padded_fn():
                    gemm(h, 1, 0, mp, n, k, C.byref(alpha), P(ap_ptr), 3, k,
                         P(b_ptr), 3, k, C.byref(beta), P(cp_ptr), 10, mp, 72, 99)
                    launch(d, fs["epilogue_scale_tiled"],
                           mp // 64, (n + 15) // 16, 256,
                           [U64(cp_ptr), U64(rsp_ptr), U64(cs_ptr),
                            U64(outp_ptr), U32(mp), U32(n)])

                composite_padded_fn()
                d.sync()
                checked = check_output(d, outp_ptr, m, k, n)
                for name, fn in (("cublas_gemm_only", gemm_fn),
                                 ("epilogue_only", epilogue_fn),
                                 ("epilogue_tiled_only", epilogue_tiled_fn),
                                 ("cublas_plus_epilogue", composite_fn),
                                 ("cublas_plus_epilogue_tiled", composite_tiled_fn),
                                 ("cublas_plus_epilogue_pipelined", composite_pipelined_fn),
                                 ("cublas_plus_epilogue_padded64", composite_padded_fn)):
                    r = measure(d, fn)
                    tops = 2 * m * n * k / (r["ms"] * 1e9)
                    trace = TRACE_TOPS.get((m, k, n))
                    rows.append({
                        "lane": lane, "track_kind": "A", "variant": name,
                        "shape": [m, k, n], "sampled_correct": True,
                        "checked_elements": checked, "tops": tops,
                        "trace_cutlass_tops": trace,
                        "ratio_vs_trace": tops / trace if trace else None,
                        "clock_after": sm_clock_mhz(), **r,
                    })
            finally:
                for ptr in (a_ptr, b_ptr, c_ptr, out_ptr, rs_ptr, cs_ptr):
                    d.free(ptr)
    finally:
        destroy(h)
        d.free(workspace)
    return rows


def run_track_b(d, fs, lane, cutlass_libraries=None):
    """Small-tile WMMA INT8 GEMM candidates with fused scaling epilogue."""
    rows = []
    errors = []
    cutlass_libs = {}
    if cutlass_libraries:
        import os
        import tempfile

        for name, so_b64 in sorted(cutlass_libraries.items()):
            fd, path = tempfile.mkstemp(suffix=".so")
            with os.fdopen(fd, "wb") as f:
                f.write(base64.b64decode(so_b64, validate=True))
            lib = C.CDLL(path)
            lib.cutlass_candidate.argtypes = [P, P, P, I, I, I, P, C.c_size_t, P]
            lib.cutlass_candidate.restype = I
            lib.cutlass_candidate_splitk.argtypes = [P, P, P, I, I, I, P, C.c_size_t, P, I]
            lib.cutlass_candidate_splitk.restype = I
            cutlass_libs[name] = lib
            for slices in (2, 4):
                cutlass_libs[f"{name}_splitk{slices}"] = (lib, slices)
    for m, k, n in SHAPES:
        validate_gemm_shape(m, k, n)
        a_ptr, b_ptr, out_ptr = d.mem(m * k), d.mem(k * n), d.mem(m * n * 2)
        c_ptr = d.mem(m * n * 4)
        ws_ptr = d.mem(16 * 1024 * 1024)
        rs_ptr, cs_ptr = d.mem(m * 4), d.mem(n * 4)
        try:
            upload(d, a_ptr, a_bytes(m, k, 1))
            upload(d, b_ptr, b_bytes(k, n))
            upload(d, rs_ptr, scales_bytes(m, row_scale))
            upload(d, cs_ptr, scales_bytes(n, col_scale))
            for name, (bm, bn, threads) in CANDIDATES.items():
                try:
                    def fn(name=name, bm=bm, bn=bn, threads=threads):
                        launch(d, fs[name], (n + bn - 1) // bn, (m + bm - 1) // bm, threads,
                               [U64(a_ptr), U64(b_ptr), U64(rs_ptr), U64(cs_ptr),
                                U64(out_ptr), U32(m), U32(n), U32(k)])

                    fn()
                    d.sync()
                    checked = check_output(d, out_ptr, m, k, n)
                    r = measure(d, fn)
                    tops = 2 * m * n * k / (r["ms"] * 1e9)
                    trace = TRACE_TOPS.get((m, k, n))
                    rows.append({
                        "lane": lane, "track_kind": "B", "variant": name,
                        "shape": [m, k, n], "sampled_correct": True,
                        "checked_elements": checked, "tops": tops,
                        "trace_cutlass_tops": trace,
                        "ratio_vs_trace": tops / trace if trace else None,
                        "clock_after": sm_clock_mhz(), **r,
                    })
                except Exception as exc:
                    errors.append({"lane": lane, "shape": [m, k, n], "variant": name,
                                   "error": f"{type(exc).__name__}: {exc}"})
            for name, lib_fn in cutlass_libs.items():
                    try:

                        def cutlass_fn(lib_fn=lib_fn):
                            if isinstance(lib_fn, tuple):
                                upload(d, c_ptr, bytes(m * n * 4))
                                lib, slices = lib_fn
                                rc = lib.cutlass_candidate_splitk(
                                    P(a_ptr), P(b_ptr), P(c_ptr), m, n, k,
                                    P(ws_ptr), 16 * 1024 * 1024, None, slices)
                            else:
                                rc = lib_fn.cutlass_candidate(
                                    P(a_ptr), P(b_ptr), P(c_ptr), m, n, k,
                                    P(ws_ptr), 16 * 1024 * 1024, None)
                            if rc:
                                raise RuntimeError(f"cutlass status={rc}")
                            launch(d, fs["epilogue_scale_rowmajor"],
                                   (n + 511) // 512, m, 256,
                                   [U64(c_ptr), U64(rs_ptr), U64(cs_ptr),
                                    U64(out_ptr), U32(m), U32(n)])

                        cutlass_fn()
                        d.sync()
                        checked = check_output(d, out_ptr, m, k, n)
                        r = measure(d, cutlass_fn)
                        tops = 2 * m * n * k / (r["ms"] * 1e9)
                        trace = TRACE_TOPS.get((m, k, n))
                        rows.append({
                            "lane": lane, "track_kind": "B", "variant": name + "+epilogue",
                            "shape": [m, k, n], "sampled_correct": True,
                            "checked_elements": checked, "tops": tops,
                            "trace_cutlass_tops": trace,
                            "ratio_vs_trace": tops / trace if trace else None,
                            "clock_after": sm_clock_mhz(), **r,
                        })
                    except Exception as exc:
                        errors.append({"lane": lane, "shape": [m, k, n], "variant": name,
                                       "error": f"{type(exc).__name__}: {exc}"})
        finally:
            for ptr in (a_ptr, b_ptr, out_ptr, rs_ptr, cs_ptr, c_ptr, ws_ptr):
                d.free(ptr)
    return rows, errors


def run_lane(payload):
    lane = payload["lane"]
    kind = payload["kind"]
    cubin = base64.b64decode(payload["cubin_b64"], validate=True)
    d = Driver()
    started = time.time()
    try:
        names = ["epilogue_scale_colmajor", "epilogue_scale_tiled", "epilogue_scale_rowmajor", *CANDIDATES]
        with module(d, cubin, names) as fs:
            if kind == "A":
                rows, errors = run_track_a(d, fs, lane), []
            else:
                rows, errors = run_track_b(d, fs, lane, payload.get("cutlass_libraries"))
    finally:
        d.close()
    return {
        "track": f"{kind}{lane}", "lane": lane, "kind": kind,
        "started_unix": started, "ended_unix": time.time(),
        "rows": rows, "errors": errors,
    }
