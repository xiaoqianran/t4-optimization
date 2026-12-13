# M09-02 — Layout preparation + INT8 GEMM, LDSM + MMA

2026-12-13, Modal CUDA 12.4.1, four distinct T4 lanes, 34/34 full-output rows. Source 046d06316dc0a737448c2e4bece38124fb076502; code hashes, result SHA and hardware telemetry in intent/results/closeout. No comparison of unrelated GPUs as causal A/B. Each phase 0.35s continuous warmup, five CUDA Event samples ×8 launches. Mirrored order on same GPU.

## A. Include padded transpose in the INT8 computation chain

Existing M08 cuBLAS GemmEx INT8→INT32 algorithm 99 and exact analytical signed inputs; compare NN, preprepared TN, TN+original direct transpose, TN+M09 padded transpose. Full C output and converted A checked. Each dynamic candidate includes every transpose in timing, no Host↔Device transfers. B unchanged; preprepared TN excludes layout preparation. GPU kernel dispatch inside cuBLAS remains untraced.

| M/N/K | NN ms | TN ms | TN+direct ms | TN+pad ms | pad/direct chain | NN→pad chain |
|---|---:|---:|---:|---:|---:|---:|
| 32/4096/4096 | 0.241152 | 0.093858 | 0.100328 | 0.098770 | 1.016× | 2.442× |
| 256/4096/4096 | 0.518878 | 0.300964 | 0.343692 | 0.322078 | 1.067× | 1.611× |
| 2048/2048/2048 | 0.921890 | 0.362548 | 0.523878 | 0.397064 | 1.319× | 2.322× |

At 2048³, the new padding path makes the dynamic transpose+GEMM chain 1.319x faster than the previous direct transpose chain, and 2.322x versus NN. Small M32 improvement over direct transpose chain is ~1.6%, below adoption threshold; preserve simple path. M256 ~6.7% speedup, needs independent repeat. All within-phase spreads <2%; warmup differs from M08-02, so compare this run's variants only. No universal cuBLAS improvement or vLLM performance claim.

## B. Exact loaded CUBIN: LDSM → FP16 MMA

A (16×8) and B (8×8, physically B^T) with two independently seeded signed small-integer input patterns represented in FP16. Each warp computes SM75 m16n8k8, FP32 accumulators, 128 repeated inner products; dense CPU reference checks every output fragment including both rows per lane. Same shared storage reservation and dynamic shared-copy selector; scalar vs LDSM address instructions differ.

| Mode / layout | Median ms | TFLOP/s | Max within-phase spread |
|---|---:|---:|---:|
| scalar/compact | 0.023200 | 14.538 | 4.12% |
| ldsm/compact | 0.021788 | 15.400 | 3.29% |
| ldsm/conflict | 0.066136 | 5.074 | 0.65% |
| ldsm/pad | 0.021958 | 15.281 | 16.46% |
| ldsm/swizzle | 0.021832 | 15.370 | 8.62% |

Conflict→compact ~3.04x; conflict→pad ~3.01x. LDSM compact vs scalar compact ~1.065x, not enough evidence to isolate the instruction effect given variation and different address arithmetic. Pad/swizzle phase spreads up to 16.46%/8.62%; prefer compact for this narrow tile and treat conflict avoidance as the robust finding, not a ranking of good layouts. This repeated fragment calculation is not a general tiled GEMM or real attention kernel.

CPU preflight ptxas compiled the SM75 binary, cuobjdump found 64 static LDSM and 40 static HMMA mnemonics across the module. GPU loaded the identical CUBIN, SHA-256 b653f621d9c0971f54dc3ec0df63164837648e3f00d597f0b8d857b89d975f24, and all 10 phases returned the same hash and full numerical pass. Stronger than offline-only inspection, but no dynamic instruction counter or actual cuBLAS dispatch was captured. CUBIN transferred directly, not retained as a redundant binary in Git; source, hash and toolchain evidence retained.

## Resource closeout

Both M09-01 and M09-02 closed; this App ap-aeak9axOBFvMjpbPwRVoY1 stopped, owned and account containers empty. Four GPU UUIDs, worker intervals overlap (2.54–3.95s pairwise, cross-host clocks not calibrated). Plan estimate $0.05111 this round, $0.10223 total M09, actual invoice unknown. No model download or persistent deployment.

Next: M10 compare naive materialized attention with tiled online softmax, full Q/K/V and independent reference; reuse measured layout and SM75 MMA fragments where appropriate. Separate causal/noncausal, prefill/decode, D64/96/128, and do not claim production kernel or model gains until qualified. Cache/vector-load research still open under M09.
