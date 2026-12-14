"""M16 dispatch: large-M cutlass_scaled_mm -> cuBLAS INT8 + tiled epilogue.

Opt-in via VLLM_PLUGINS=t4_cublas_dispatch. The composite path only
engages while the flag file in T4_DISPATCH_FLAG exists, so one engine
session can A/B/A toggle without restart. Shapes that cuBLAS cliffs on
(M not large/tile-divisible) always stay on CUTLASS.
"""
import atexit
import ctypes
import json
import os

_registered = False
_stats = {"composite_calls": 0, "cutlass_calls": 0, "composite_shapes": {}, "all_shapes": {}}


def register():
    global _registered
    if _registered:
        return
    import torch
    import vllm
    import vllm._custom_ops as ops
    from torch.utils.cpp_extension import load_inline

    assert vllm.__version__ == "0.34.0", vllm.__version__
    flag = os.environ["T4_DISPATCH_FLAG"]
    stats_path = os.environ.get("T4_DISPATCH_STATS")

    epilogue = load_inline(
        name="t4_epilogue_tiled_v3",
        cpp_sources="void epilogue_tiled(int64_t c, int64_t rs, int64_t cs,"
                    " int64_t bias, int64_t out, int m, int n, int64_t stream);",
        cuda_sources=r"""
#include <cuda_fp16.h>
#include <stdint.h>
__global__ void __launch_bounds__(256)
epilogue_scale_tiled_kernel(const int32_t* __restrict__ c,
                            const float* __restrict__ row_scale,
                            const float* __restrict__ col_scale,
                            const __half* __restrict__ bias,
                            __half* __restrict__ out, int m, int n) {
    __shared__ float tile[16][65];
    int i0 = blockIdx.x * 64, j0 = blockIdx.y * 16;
    int tid = threadIdx.x;
    int di = tid / 16, dj = tid % 16;
    for (int r = 0; r < 4; ++r) {
        int i = i0 + di * 4 + r, j = j0 + dj;
        float v = 0.0f;
        if (i < m && j < n) {
            v = (float)c[(int64_t)j * m + i] * row_scale[i] * col_scale[j];
            if (bias) v += __half2float(bias[j]);
        }
        tile[dj][di * 4 + r] = v;
    }
    __syncthreads();
    int i = i0 + tid / 4;
    int j = j0 + (tid % 4) * 4;
    if (i < m && j + 3 < n) {
        __half2* dst = (__half2*)(out + (int64_t)i * n + j);
        dst[0] = __floats2half2_rn(tile[(tid % 4) * 4][tid / 4],
                                   tile[(tid % 4) * 4 + 1][tid / 4]);
        dst[1] = __floats2half2_rn(tile[(tid % 4) * 4 + 2][tid / 4],
                                   tile[(tid % 4) * 4 + 3][tid / 4]);
    }
}
void epilogue_tiled(int64_t c, int64_t rs, int64_t cs, int64_t bias,
                    int64_t out, int m, int n, int64_t stream) {
    dim3 grid((m + 63) / 64, (n + 15) / 16);
    epilogue_scale_tiled_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const int32_t*)c, (const float*)rs, (const float*)cs,
        (const __half*)bias, (__half*)out, m, n);
}
""",
        extra_cuda_cflags=["-arch=sm_75", "-O3"],
        functions=["epilogue_tiled"],
    )

    lib = ctypes.CDLL("libcublas.so")
    P = ctypes.c_void_p
    handle = P()
    if lib.cublasCreate_v2(ctypes.byref(handle)):
        raise RuntimeError("cublasCreate failed")
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    lib.cublasSetWorkspace_v2(handle, P(workspace.data_ptr()), len(workspace))
    gemm = lib.cublasGemmEx
    gemm.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                     ctypes.c_int, P, P, ctypes.c_int, ctypes.c_int, P,
                     ctypes.c_int, ctypes.c_int, P, P, ctypes.c_int,
                     ctypes.c_int, ctypes.c_int, ctypes.c_int]
    set_stream = lib.cublasSetStream_v2
    set_stream.argtypes = [P, P]
    buffers = {}
    alpha = ctypes.c_int(1)
    beta = ctypes.c_int(0)
    original = ops.cutlass_scaled_mm

    def composite(out, a, b, scale_a, scale_b, bias):
        m, k = a.shape
        n = b.shape[1]  # b is KxN column-major; buffer is NxK row-major
        mp = (m + 63) // 64 * 64  # cuBLAS fast path needs aligned M
        key = (mp, k, n)
        bufs = buffers.get(key)
        if bufs is None:
            bufs = (
                torch.zeros(mp, k, dtype=torch.int8, device=a.device),
                torch.empty(n, mp, dtype=torch.int32, device=a.device),
                torch.empty(mp, n, dtype=torch.float16, device=a.device),
                torch.ones(mp, dtype=torch.float32, device=a.device),
            )
            buffers[key] = bufs
        a_pad, c, out_pad, rs_pad = bufs
        a_pad[:m].copy_(a)
        rs_pad[:m].copy_(scale_a.reshape(-1)[:m])
        set_stream(handle, P(torch.cuda.current_stream().cuda_stream))
        status = gemm(handle, 1, 0, mp, n, k, ctypes.byref(alpha),
                      P(a_pad.data_ptr()), 3, k, P(b.data_ptr()), 3, k,
                      ctypes.byref(beta), P(c.data_ptr()), 10, mp, 72, 99)
        if status:
            raise RuntimeError(f"cublasGemmEx status={status} shape={m}x{k}x{n}")
        epilogue.epilogue_tiled(
            c.data_ptr(), rs_pad.data_ptr(), scale_b.data_ptr(),
            bias.data_ptr() if bias is not None else 0,
            out_pad.data_ptr(), mp, n,
            torch.cuda.current_stream().cuda_stream)
        out.copy_(out_pad[:m])
        _stats["composite_calls"] += 1
        shape_key = f"{m}x{k}x{n}"
        _stats["composite_shapes"][shape_key] = \
            _stats["composite_shapes"].get(shape_key, 0) + 1

    @torch.library.custom_op("t4dispatch::scaled_mm", mutates_args=())
    def dispatch_op(a: torch.Tensor, b: torch.Tensor,
                    scale_a: torch.Tensor, scale_b: torch.Tensor,
                    bias: torch.Tensor | None) -> torch.Tensor:
        m = a.shape[0]
        shape_key = f"{m}x{a.shape[1]}x{b.shape[1]}"
        _stats["all_shapes"][shape_key] = _stats["all_shapes"].get(shape_key, 0) + 1
        if 256 <= m <= 2048 and os.path.exists(flag):
            out = torch.empty((m, b.shape[1]), dtype=torch.float16,
                              device=a.device)
            composite(out, a, b, scale_a, scale_b, bias)
            return out
        _stats["cutlass_calls"] += 1
        return original(a, b, scale_a, scale_b, torch.float16, bias)

    @dispatch_op.register_fake
    def _(a, b, scale_a, scale_b, bias):
        return torch.empty((a.shape[0], b.shape[1]), dtype=torch.float16,
                           device=a.device)

    def patched(a, b, scale_a, scale_b, out_dtype, bias=None):
        if a.dtype == torch.int8 and out_dtype == torch.float16:
            target_shape = (*a.shape[:-1], b.shape[1])
            out = dispatch_op(a.view(-1, a.shape[-1]), b,
                              scale_a, scale_b, bias)
            return out.view(*target_shape)
        return original(a, b, scale_a, scale_b, out_dtype, bias)

    ops.cutlass_scaled_mm = patched

    def dump_stats():
        if stats_path:
            with open(stats_path, "w") as f:
                json.dump(_stats, f)

    atexit.register(dump_stats)
    _registered = True
    print("T4_CUBLAS_DISPATCH_REGISTERED", os.getpid(), flush=True)
