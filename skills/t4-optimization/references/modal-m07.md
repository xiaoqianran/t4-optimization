# Modal M07 — bounded parallel hardware screening

Repository: https://github.com/xiaoqianran/t4-optimization (private).

## Contract
- Six independent lanes: FP16/INT8 GEMM, memory layout/bandwidth, W4A16 unpack reference, Split-KV reference, Triton MMA compilation and CUDA graph/stream execution. Each uses one actual T4 and same-card comparisons.
- Image dependencies must pass CPU import and SM75 build-flag checks before GPU allocation. CUDA event latency and wall-clock latency are different; preserve samples, correctness failures and device fingerprints.
- No model download, persistent deployment, retries or GPU use during skill editing. These are screening probes, not production kernel qualification or end-to-end vLLM gains.
- Budget is an estimate; keep bounded function/startup/wall times, capture owned App ID, stop and independently verify release. Do not restart blindly.

## M07-20261213-01 (failed dependency gate)
The previous CUDA 12.4.1 image did not contain PyTorch. Six scheduled lanes returned ModuleNotFoundError before any benchmark. No performance measurements exist. App ap-YoWGjYbGOf1ymOCSqmmEp3 was stopped; both owned and account-wide container lists were empty after cleanup. Source and raw JSON are in the repository. The corrective action was an explicit versioned PyTorch image plus a CPU preflight gate.
