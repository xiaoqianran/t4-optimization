#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <stdint.h>

template <int BM, int BN, int BK, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(1) dummy_anchor() {}

template <int BM, int BN, int BK, int WM, int WN, int STAGES>
int run_gemm(const int8_t* a, const int8_t* b, int32_t* c,
             int m, int n, int k, void* workspace, size_t workspace_bytes,
             cudaStream_t stream) {
    using Gemm = cutlass::gemm::device::GemmUniversal<
        int8_t, cutlass::layout::RowMajor,
        int8_t, cutlass::layout::ColumnMajor,
        int32_t, cutlass::layout::RowMajor,
        int32_t,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm75,
        cutlass::gemm::GemmShape<BM, BN, BK>,
        cutlass::gemm::GemmShape<WM, WN, BK>,
        cutlass::gemm::GemmShape<8, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<int32_t, 1, int32_t, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        STAGES, 16, 16>;
    typename Gemm::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        {m, n, k}, 1,
        {1.0f, 0.0f},
        a, b, c, c,
        0, 0, 0, 0,
        k, k, n, n);
    Gemm gemm_op;
    size_t needed = gemm_op.get_workspace_size(args);
    if (needed > workspace_bytes) return -1;
    auto status = gemm_op.initialize(args, workspace, stream);
    if (status != cutlass::Status::kSuccess) return int(status);
    status = gemm_op(stream);
    return int(status);
}

extern "C" int cutlass_64x64(const int8_t* a, const int8_t* b, int32_t* c,
    int m, int n, int k, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return run_gemm<64, 64, 64, 32, 32, 3>(a, b, c, m, n, k, ws, ws_bytes, stream);
}
extern "C" int cutlass_128x64(const int8_t* a, const int8_t* b, int32_t* c,
    int m, int n, int k, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return run_gemm<128, 64, 64, 64, 32, 3>(a, b, c, m, n, k, ws, ws_bytes, stream);
}
extern "C" int cutlass_64x128(const int8_t* a, const int8_t* b, int32_t* c,
    int m, int n, int k, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return run_gemm<64, 128, 64, 32, 64, 3>(a, b, c, m, n, k, ws, ws_bytes, stream);
}
extern "C" int cutlass_128x128(const int8_t* a, const int8_t* b, int32_t* c,
    int m, int n, int k, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return run_gemm<128, 128, 64, 64, 64, 2>(a, b, c, m, n, k, ws, ws_bytes, stream);
}
