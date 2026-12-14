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
    constexpr int BK = 32;
    constexpr int WARPS = WARPS_M * WARPS_N;
    constexpr int THREADS = WARPS * 32;
    constexpr int WM = BM / WARPS_M;  // warp tile rows
    constexpr int WN = BN / WARPS_N;  // warp tile cols
    __shared__ __align__(16) int8_t sa[BM * BK];
    __shared__ __align__(16) int8_t sb[BN * BK];
    __shared__ __align__(16) int32_t sc[BM * BN];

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

    for (int kb = 0; kb < k; kb += BK) {
        // Cooperative staging, vectorized 16B loads where possible.
        #pragma unroll
        for (int idx = tid; idx < BM * BK / 16; idx += THREADS) {
            int r = idx / (BK / 16);
            int c = (idx % (BK / 16)) * 16;
            *reinterpret_cast<int4*>(sa + r * BK + c) =
                *reinterpret_cast<const int4*>(a + (bm + r) * k + kb + c);
        }
        #pragma unroll
        for (int idx = tid; idx < BN * BK / 16; idx += THREADS) {
            int r = idx / (BK / 16);
            int c = (idx % (BK / 16)) * 16;
            *reinterpret_cast<int4*>(sb + r * BK + c) =
                *reinterpret_cast<const int4*>(b + (bn + r) * k + kb + c);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> af[WM / 16];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::col_major> bf[WN / 16];
            #pragma unroll
            for (int i = 0; i < WM / 16; ++i)
                wmma::load_matrix_sync(af[i], sa + (warp_m * WM + i * 16) * BK + ks, BK);
            #pragma unroll
            for (int j = 0; j < WN / 16; ++j)
                wmma::load_matrix_sync(bf[j], sb + (warp_n * WN + j * 16) * BK + ks, BK);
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
        float v = float(sc[idx]) * (row_scale[bm + r] * col_scale[bn + c]);
        out[(bm + r) * n + bn + c] = __float2half_rn(v);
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
