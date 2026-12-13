# Modal M07 — bounded parallel hardware screening

Repository: https://github.com/xiaoqianran/t4-optimization (private).

## Contract
- Six independent lanes: FP16/INT8 GEMM, memory layout/bandwidth, W4A16 unpack reference, Split-KV reference, Triton MMA compilation and CUDA graph/stream execution. Each uses one actual T4 and same-card comparisons.
- Image dependencies must pass CPU import and SM75 build-flag checks before GPU allocation. CUDA event latency and wall-clock latency are different; preserve samples, correctness failures and device fingerprints.
- No model download, persistent deployment, retries or GPU use during skill editing. These are screening probes, not production kernel qualification or end-to-end vLLM gains.
- Budget is an estimate; keep bounded function/startup/wall times, capture owned App ID, stop and independently verify release. Do not restart blindly.

## M07-20261213-01 (failed dependency gate)
The previous CUDA 12.4.1 image did not contain PyTorch. Six scheduled lanes returned ModuleNotFoundError before any benchmark. No performance measurements exist. App ap-YoWGjYbGOf1ymOCSqmmEp3 was stopped; both owned and account-wide container lists were empty after cleanup. Source and raw JSON are in the repository. The corrective action was an explicit versioned PyTorch image plus a CPU preflight gate.

## M07-20261213-02 (image build timeout)
The standard PyTorch CUDA 12.4 registry image was unpacked but App initialization exceeded the 160 s wall limit; no GPU functions were created. The owned image-build container initially remained after stopping App ap-RyIP7d4ZZInRNqyPLeMmTf. It was explicitly stopped, then both owned and account-wide container lists independently returned empty before any further GPU allocation. Do not count this run as performance evidence. Native CUDA Driver API and cuBLAS probes were implemented as a dependency-light fallback.

## M07-20261213-03 (CPU source packaging failure)
Native CPU preflight failed because lab_config was omitted from the Modal source bundle. No GPU call was dispatched. The owned App was stopped and container list empty; fixed by packaging native_lab and lab_config together.

## M07-20261213-04 (real native T4 screening)
CPU preflight passed, two independent single-T4 lanes completed 18/18 sampled-correct rows. Raw result JSON, source hashes and resource closeout are in repository runs/M07-20261213-04. Both devices reported Tesla T4, SM75, 40 SMs, 256-bit bus. At 128 MiB, SM gather stride 1/3/33 achieved 243.685/133.648/27.107 effective GB/s (8.99x stride 1 vs 33), D2D 225.127 GB/s. All four spreads below 1%; 1 MiB stride 1 spread 155.27% invalidates stable extrapolation. At M=N=K=2048, cuBLAS GemmEx FP16 input FP32 output reached 17.887 TFLOP/s; INT8 input INT32 output reached 10.392 TOPS, with 0.16%/0.08% within-run spread. This is sampled correctness and library-specific screening, not proof of actual MMA dispatch, peak limits, INT4 or model gains. Next: inspect selected kernels and cuBLAS layout/algo, compare CUTLASS SM75 Tensor Core paths on identical shapes and improve independent correctness. App stopped and both container lists empty.
