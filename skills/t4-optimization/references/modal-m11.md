# Modal M11 — SM75 INT4, W4A16, W4A4 and low-rank compensation

## Status and scope

- Status: **microbenchmark evidence complete; no production-model qualification**.
- Hardware: Tesla T4 (SM75), CUDA 12.4.1 image.
- One final four-lane Modal batch ran W4A16, W4A4, packing/dequantization, and low-rank compensation independently and concurrently. Each lane tested three deterministic shapes; ABBA repetitions stayed on the same worker/card.
- Final raw result: runs/M11-20261213-09/results.json; 84 rows, 84 full_correct=true, zero bad elements. The local process exited 1 only because the entrypoint incorrectly required sampled_correct=true on every row; packing rows intentionally expose full byte-exact correctness instead. The App was stopped and both owned and account-wide container lists were empty. Closeout preserves the original process exit code and classifies this as results_complete_entrypoint_error, not a GPU failure.
- Estimated cost for the nine M11 attempts sums to approximately $0.3277; actual billed cost was not returned and must not be inferred from this estimate. The project owner's current policy is to optimize wall-clock time rather than minimize spend, while retaining bounded execution and mandatory resource release.

## Upstream source audit

Pinned source revisions and mechanisms are recorded in research/upstreams.md:

- CUTLASS 4c307811cae344367ea98073ae871383bc20cc75: explicit SM75 m8n8k32 S4×S4→S32 Tensor Core Warp MMA.
- Nunchaku 302e0e97024ebd68688fe890e5df83731edf7b54: W4A4 FP16 path supports SM75, group size 64 and four m8n8k32 operations for the earlier-architecture K64 fragment; BF16 path requires SM80. Its SVDQuant path fuses activation quantization with low-rank Down Projection. This experiment is a mechanism probe, not a full Nunchaku port.
- Marlin 1f25790bdd49fba53106164a24666dade68d7c90: the inspected kernel uses Ampere-specific cp.async and m16n8k16 FP16 MMA; do not treat that kernel as SM75-compatible.

## CPU preflight and compiled evidence

- CUDA compiler: nvcc 12.4.131; target explicitly sm_75.
- CUBIN SHA-256: 3808ba687bd3fb8245cbf9504da8e6cff29ba068da4cf33abb26d14eb602c5b3.
- CUDA source SHA-256: 8173c5b763b46b61e51132844a866a38e1efead5db23408b142fc6f65ee28fdd.
- Independent C++ reference SHA-256: 89c7bf53399509e7da995c3316b96f5ccfc3fae58838d24f7b565818233cd19b.
- Static SASS counts: IMMA=2, HMMA=5. ptxas compiled all eight entry kernels without reported spill stores or spill loads. These counts establish emitted instruction families, not throughput or utilization.
- Twelve deterministic CPU reference fixtures were generated before GPU allocation; each lane verifies the exact fixture digest and full output.

## Measured results

Median latency in milliseconds; synthetic mechanism fixtures, not end-to-end model throughput.

| Shape (M,N,K) | W4A16 cuBLAS dequant+GEMM | W4A16 fused MMA full chain | W4A4 GEMM | W4A4 quant-A + GEMM |
|---|---:|---:|---:|---:|
| 16,128,1024 | 0.029076 | 0.014726 | 0.014716 | 0.025326 |
| 64,128,4096 | 0.029606 | 0.050048 | 0.021820 | 0.029476 |
| 256,256,4096 | 0.069116 | 0.234084 | 0.122868 | 0.155716 |

Interpretation:
- The current fused W4A16 prototype is promising only at the smallest tested M. At M64 and M256 it loses materially to the dequantized cuBLAS chain. Keep cuBLAS as the baseline; do not promote this prototype.
- W4A4 MMA is numerically correct. Activation quantization adds measurable cost, particularly for small batches. M256 W4A4 timing had a 122.93% spread and is inconclusive; do not claim a stable speedup.
- Exact quantize/dequantize stages were byte-compared with the CPU fixture. Median quantize-A / quantize-W / dequantize-A / dequantize-W times were respectively 0.011466 / 0.015344 / 0.011252 / 0.011438 ms at M16; 0.012928 / 0.022068 / 0.011308 / 0.012070 ms at M64; 0.044950 / 0.044294 / 0.018236 / 0.018242 ms at M256.
- Low-rank compensation (rank 32) full-chain separate vs fused times: M16 0.070044 vs 0.065648 ms; M64 0.070392 vs 0.104216 ms; M256 0.177628 vs 0.455436 ms. The simple fused Down path scales poorly and is not a production SVDQuant implementation. Study Nunchaku's fragment layout and projection scheduling before another attempt.
- All 84 final rows have full-output numerical validation; max absolute error is recorded per row. Do not interpret correctness as model-quality validation.

## Run history and lessons

| Run | Purpose / outcome |
|---|---|
| M11-01 | Four-lane attempt failed before kernels: Modal binary artifact decoded as a list; memoryview rejected it. |
| M11-02 | Four-lane retry exposed nested dictionary/list serialization mismatch. |
| M11-03 / 04 | Single-lane debug suite did not route the M11 CPU preflight/artifacts; no GPU result. |
| M11-05 / 06 | Binary and dispatch contract still incomplete; worker received a dictionary instead of executable bytes. |
| M11-07 | First explicit one-payload worker dispatch exposed duplicate full_correct keyword in result assembly. |
| M11-08 | Single-lane W4A16 smoke/qualification: 24/24 full-output rows passed; resource release verified. |
| M11-09 | Four independent lanes ran concurrently: W4A4 12 rows, W4A16 24, SVD low-rank 24, packing 24. All 84 full-output checks passed. Local exit gate falsely required sampled_correct on packing rows; corrected in the shared validator. App ap-VZljNrViZgCDBYfhcqA5vK stopped; account-wide containers empty. |

The ~40-minute end-to-end research cycle was not 40 minutes of GPU compute. It included source audit, implementation, seven failed/debug iterations, then one single-lane W4A16 run and the final four-lane run. The final four-lane batch was parallel; the inefficient part was changing and relaunching between attempts rather than proving all RPC, schema, compiler, and closeout contracts in a complete CPU preflight. The code was not mutated inside active workers; fixes were made between separate immutable Apps.

## Decisions

- Keep all candidates experimental. No model defaults or Kaggle engine configuration changes.
- Keep cuBLAS W4A16 as the current baseline; revisit fused W4A16 only with a new measured data-layout/tiling hypothesis.
- Keep native W4A4 as a validated correctness candidate, not a proven performance win.
- Keep the current low-rank fused path rejected for M64/M256 until a better warp-level projection design exists.
- Do not rerun already-passing cases. Next GPU batch should target a distinct hypothesis and run all independent tracks concurrently after the full CPU gate passes.
