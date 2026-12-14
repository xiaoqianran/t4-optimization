// CUTLASS SM75 INT8 GEMM candidates for M14 track B.
// One config per compilation unit, selected by -DM14_CONFIG=<id>;
// preflight compile-probes each config and keeps instantiating ones.
// A int8 row-major MxK, B int8 column-major KxN (physical row-major
// NxK weights), C int32 row-major MxN. Scaling epilogue is separate.
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <stdint.h>

template <int BM, int BN, int BK, int WM, int WN, int STAGES>
static int run_gemm(int8_t* a, int8_t* b, int32_t* c, int m, int n, int k,
                    void* workspace, size_t workspace_bytes, cudaStream_t stream,
                    int split_k = 1) {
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
        split_k > 1 ? cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel
                    : cutlass::gemm::GemmUniversalMode::kGemm,
        {m, n, k}, split_k, {1.0f, split_k > 1 ? 1.0f : 0.0f},
        a, b, c, c, 0, 0, 0, 0, k, k, n, n);
    Gemm op;
    if (op.get_workspace_size(args) > workspace_bytes) return -1;
    auto status = op.initialize(args, workspace, stream);
    if (status != cutlass::Status::kSuccess) return int(status);
    return int(op(stream));
}

extern "C" int cutlass_candidate(int8_t* a, int8_t* b, int32_t* c,
                                 int m, int n, int k, void* workspace,
                                 size_t workspace_bytes, cudaStream_t stream) {
#if M14_CONFIG == 0
    return run_gemm<128, 64, 64, 64, 32, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#elif M14_CONFIG == 1
    return run_gemm<128, 128, 64, 64, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#elif M14_CONFIG == 2
    return run_gemm<64, 128, 64, 32, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#elif M14_CONFIG == 3
    return run_gemm<64, 64, 64, 32, 32, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#elif M14_CONFIG == 4
    return run_gemm<128, 64, 64, 64, 32, 3>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#elif M14_CONFIG == 5
    return run_gemm<256, 64, 64, 64, 32, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#elif M14_CONFIG == 6
    return run_gemm<64, 256, 64, 32, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#elif M14_CONFIG == 7
    return run_gemm<128, 128, 64, 128, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream);
#else
#error unknown M14_CONFIG
#endif
}

extern "C" int cutlass_candidate_splitk(int8_t* a, int8_t* b, int32_t* c,
                                        int m, int n, int k, void* workspace,
                                        size_t workspace_bytes,
                                        cudaStream_t stream, int split_k) {
#if M14_CONFIG == 0
    return run_gemm<128, 64, 64, 64, 32, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#elif M14_CONFIG == 1
    return run_gemm<128, 128, 64, 64, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#elif M14_CONFIG == 2
    return run_gemm<64, 128, 64, 32, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#elif M14_CONFIG == 3
    return run_gemm<64, 64, 64, 32, 32, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#elif M14_CONFIG == 4
    return run_gemm<128, 64, 64, 64, 32, 3>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#elif M14_CONFIG == 5
    return run_gemm<256, 64, 64, 64, 32, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#elif M14_CONFIG == 6
    return run_gemm<64, 256, 64, 32, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#elif M14_CONFIG == 7
    return run_gemm<128, 128, 64, 128, 64, 2>(a, b, c, m, n, k, workspace, workspace_bytes, stream, split_k);
#endif
}
