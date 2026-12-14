#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

// Track A epilogue: int32 C (column-major MxN, cuBLAS output) ->
// fp16 row-major MxN with per-row activation scale * per-col weight scale.
extern "C" __global__ void epilogue_scale_colmajor(
    const int* __restrict__ c, const float* __restrict__ row_scale,
    const float* __restrict__ col_scale, half* __restrict__ out,
    int m, int n) {
    int j = blockIdx.y;
    float cs = col_scale[j];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m;
         i += gridDim.x * blockDim.x) {
        float v = float(c[j * m + i]) * (row_scale[i] * cs);
        out[i * n + j] = __float2half_rn(v);
    }
}

// Track B candidate: small-tile INT8 GEMM, WMMA m16n16k16 s8->s32,
// smem-staged A (BMxBK row-major) and B (BNxBK physical row-major),
// fused per-row/per-col scaling epilogue to fp16 row-major.
// A: row-major MxK. B: row-major NxK (= column-major KxN).
template <int BM, int BN, int WARPS_M, int WARPS_N>
__device__ __forceinline__ void gemm_i8_smalltile(const int8_t* __restrict__ a, const int8_t* __restrict__ b,
                  const float* __restrict__ row_scale,
                  const float* __restrict__ col_scale,
                  half* __restrict__ out, int m, int n, int k) {
    constexpr int BK = 64;
    constexpr int SA_STRIDE = BK + 16;
    constexpr int SB_STRIDE = BK + 16;
    constexpr int WARPS = WARPS_M * WARPS_N;
    constexpr int THREADS = WARPS * 32;
    constexpr int WM = BM / WARPS_M;  // warp tile rows
    constexpr int WN = BN / WARPS_N;  // warp tile cols
    __shared__ __align__(16) union Smem {
        struct {
            int8_t sa[2][BM * SA_STRIDE];
            int8_t sb[2][BN * SB_STRIDE];
        };
        int32_t sc[BM * BN];
    } smem;
    auto& sa = smem.sa;
    auto& sb = smem.sb;
    int32_t* sc = smem.sc;

    int tid = threadIdx.x;
    int warp = tid / 32;
    int warp_m = warp / WARPS_N;
    int warp_n = warp % WARPS_N;
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc[WM / 16][WN / 16];
    #pragma unroll
    for (int i = 0; i < WM / 16; ++i)
        #pragma unroll
        for (int j = 0; j < WN / 16; ++j)
            wmma::fill_fragment(acc[i][j], 0);

    auto stage = [&](int buf, int kb) {
        #pragma unroll
        for (int idx = tid; idx < BM * BK / 16; idx += THREADS) {
            int r = idx / (BK / 16);
            int c = (idx % (BK / 16)) * 16;
            *reinterpret_cast<int4*>(sa[buf] + r * SA_STRIDE + c) =
                (bm + r < m) ? *reinterpret_cast<const int4*>(a + (bm + r) * k + kb + c)
                             : make_int4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int idx = tid; idx < BN * BK / 16; idx += THREADS) {
            int r = idx / (BK / 16);
            int c = (idx % (BK / 16)) * 16;
            *reinterpret_cast<int4*>(sb[buf] + r * SB_STRIDE + c) =
                *reinterpret_cast<const int4*>(b + (bn + r) * k + kb + c);
        }
    };
    stage(0, 0);
    __syncthreads();
    for (int kb = 0; kb < k; kb += BK) {
        int buf = (kb / BK) % 2;
        if (kb + BK < k) stage(buf ^ 1, kb + BK);
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> af[WM / 16];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::col_major> bf[WN / 16];
            #pragma unroll
            for (int i = 0; i < WM / 16; ++i)
                wmma::load_matrix_sync(af[i], sa[buf] + (warp_m * WM + i * 16) * SA_STRIDE + ks, SA_STRIDE);
            #pragma unroll
            for (int j = 0; j < WN / 16; ++j)
                wmma::load_matrix_sync(bf[j], sb[buf] + (warp_n * WN + j * 16) * SB_STRIDE + ks, SB_STRIDE);
            #pragma unroll
            for (int i = 0; i < WM / 16; ++i)
                #pragma unroll
                for (int j = 0; j < WN / 16; ++j)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < WM / 16; ++i)
        #pragma unroll
        for (int j = 0; j < WN / 16; ++j)
            wmma::store_matrix_sync(
                sc + (warp_m * WM + i * 16) * BN + warp_n * WN + j * 16,
                acc[i][j], BN, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        int r = idx / BN;
        int c = idx % BN;
        if (bm + r < m && bn + c < n) {
            float v = float(sc[idx]) * (row_scale[bm + r] * col_scale[bn + c]);
            out[(bm + r) * n + bn + c] = __float2half_rn(v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) gemm_64x64(const int8_t* a, const int8_t* b,
    const float* rs, const float* cs, half* out, int m, int n, int k) {
    gemm_i8_smalltile<64, 64, 2, 2>(a, b, rs, cs, out, m, n, k);
}
extern "C" __global__ void __launch_bounds__(256) gemm_128x64(const int8_t* a, const int8_t* b,
    const float* rs, const float* cs, half* out, int m, int n, int k) {
    gemm_i8_smalltile<128, 64, 4, 2>(a, b, rs, cs, out, m, n, k);
}
extern "C" __global__ void __launch_bounds__(256) gemm_64x128(const int8_t* a, const int8_t* b,
    const float* rs, const float* cs, half* out, int m, int n, int k) {
    gemm_i8_smalltile<64, 128, 2, 4>(a, b, rs, cs, out, m, n, k);
}
extern "C" __global__ void __launch_bounds__(128) gemm_32x64(const int8_t* a, const int8_t* b,
    const float* rs, const float* cs, half* out, int m, int n, int k) {
    gemm_i8_smalltile<32, 64, 2, 2>(a, b, rs, cs, out, m, n, k);
}

// Track A v2 epilogue: 64x16 smem tile transpose. Reads int32 C
// column-major coalesced along rows, writes fp16 row-major coalesced
// along columns. v1 wrote with stride n and cost as much as the GEMM.
extern "C" __global__ void __launch_bounds__(256) epilogue_scale_tiled(
    const int* __restrict__ c, const float* __restrict__ row_scale,
    const float* __restrict__ col_scale, half* __restrict__ out,
    int m, int n) {
    __shared__ __align__(16) int tile[16][65];
    int i0 = blockIdx.x * 64;
    int j0 = blockIdx.y * 16;
    int tid = threadIdx.x;
    // Load: 256 threads x 4 = 64x16, consecutive threads along i.
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int idx = tid + q * 256;
        int i = idx % 64;
        int j = idx / 64;
        tile[j][i] = c[(j0 + j) * m + i0 + i];
    }
    __syncthreads();
    // Store: consecutive threads along j, half2 vectorized.
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        int idx = tid + q * 256;
        int i = idx / 8;
        int j = (idx % 8) * 2;
        float rs = row_scale[i0 + i];
        half2 v;
        v.x = __float2half_rn(float(tile[j][i]) * (rs * col_scale[j0 + j]));
        v.y = __float2half_rn(float(tile[j + 1][i]) * (rs * col_scale[j0 + j + 1]));
        *reinterpret_cast<half2*>(out + (i0 + i) * n + j0 + j) = v;
    }
}

// Row-major int32 C -> fp16 scaled (for CUTLASS candidate output).
extern "C" __global__ void __launch_bounds__(256) epilogue_scale_rowmajor(
    const int* __restrict__ c, const float* __restrict__ row_scale,
    const float* __restrict__ col_scale, half* __restrict__ out,
    int m, int n) {
    int i = blockIdx.y;
    float rs = row_scale[i];
    for (int j = (blockIdx.x * blockDim.x + threadIdx.x) * 2; j < n;
         j += gridDim.x * blockDim.x * 2) {
        half2 v;
        v.x = __float2half_rn(float(c[i * n + j]) * (rs * col_scale[j]));
        v.y = __float2half_rn(float(c[i * n + j + 1]) * (rs * col_scale[j + 1]));
        *reinterpret_cast<half2*>(out + i * n + j) = v;
    }
}
