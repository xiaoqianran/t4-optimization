# M09-01 — Shared Memory, transpose and LDSM

2026-12-13, Modal CUDA 12.4.1; 4 distinct actual T4 SM75 UUIDs, 72/72 full-output rows. Source commit 85c3e90b218d61a2143417aad6b418cb3ee33a90; exact source hashes and result SHA in intent/closeout. Each variant run in mirrored order on the same card, 0.35s sustained warmup per phase, 5 CUDA Event samples × 8 or 12 launches; telemetry sampled during warmup/measurement. Short mechanism screening, not long thermal qualification.

## A. Shared-memory dependent pointer chase

| Stride (32-bit words) | Predicted bank conflicts | Median ms | Relative to stride 1 | Max within-phase spread |
|---:|---:|---:|---:|---:|
| 0 | broadcast | 0.073702 | 1.007× | 7.90% |
| 1 | 1 | 0.073204 | 1.000× | 13.05% |
| 2 | 2 | 0.140848 | 1.924× | 1.55% |
| 4 | 4 | 0.248072 | 3.389× | 0.61% |
| 8 | 8 | 0.425684 | 5.815× | 4.73% |
| 16 | 16 | 0.825136 | 11.272× | 4.95% |
| 32 | 32 | 1.510278 | 20.631× | 3.99% |
| 33 | 1 | 0.073938 | 1.010× | 9.74% |

Same 320 CTAs × 128 threads × 1024 dependent volatile loads/thread; warp addresses initialized as two-node cycles, fixed shared footprint 8704 B, all final offsets checked. Stride 32 vs 1 ~20.63x latency; stride 33 removes predicted conflicts. Broadcast stride 0 is not 32-way conflict. Baseline stride 1/33 spread ~13%/9.7%, so 20.6x is screening, not precision claim or literal 32x physical serialization. No hardware bank-transaction counter was collected.

## B. Global transpose, exact byte reference

Input K×M row-major, output M×K row-major. Same input bytes, full permutation check. Four variants: direct strided global loads; 32×32 tile with coalesced global traffic; padded pitch 36 bytes (INT8) or 33 words (u32); XOR mapping preserving bijection. Tiled variants same 256-thread CTA, four elements/thread and fixed shared reservation. Direct uses same power-of-two shift/mask mapping as M08 dynamic transpose.

| Shape M×K / type | Direct GB/s | Tile | Pad | XOR | Pad/direct |
|---|---:|---:|---:|---:|---:|
| 32×4096 / i8 | 23.87 | 24.34 | 24.12 | 24.42 | 1.010× |
| 256×4096 / i8 | 48.74 | 136.54 | 185.66 | 184.66 | 3.809× |
| 2048×2048 / i8 | 44.64 | 126.27 | 178.59 | 173.69 | 4.001× |
| 1024×1024 / u32 | 131.70 | 177.38 | 201.03 | 201.49 | 1.526× |
| 2048×2048 / u32 | 128.47 | 195.44 | 205.96 | 206.23 | 1.603× |

For INT8 2048², pad ~4.00x direct (0.187916→0.046973 ms); u32 2048² ~1.60x. Small INT8 M32 has no material improvement and higher timing spread; don't dispatch tile indiscriminately. Logical read+write GB/s, not physical DRAM counters. Pad vs XOR are similar; prefer simpler padding for this workload until shared capacity/alignment matters. INT8 row-stride 32 B addresses a 4-bank pattern on column load; pad36 and XOR mapping yield 32 distinct banks. Different instruction widths and per-word sub-accesses affect actual hardware serialization.

## C. Warp matrix fragments

Four 8×8 b16 matrices, identical packed output sums per lane. 320 CTAs ×128 threads ×128 iterations; two identical shared copies with data-dependent address selection, all lanes valid and 16B-aligned on SM75. Trans variant checks transposed fragments separately.

| Mode / layout | Median ms | Logical GB/s | Max phase spread |
|---|---:|---:|---:|
| scalar / compact | 0.027066 | 3099.32 | 1.38% |
| x1 / compact | 0.024968 | 3359.74 | 1.11% |
| x2 / compact | 0.024654 | 3402.53 | 1.61% |
| x4 / compact | 0.025362 | 3307.55 | 1.39% |
| x4 / conflict | 0.086122 | 974.04 | 0.45% |
| x4 / pad | 0.025418 | 3300.26 | 1.25% |
| x4 / swizzle | 0.025402 | 3302.34 | 1.08% |
| trans / compact | 0.025376 | 3305.73 | 4.21% |

x4 compact vs pitch64 conflict ~3.40x; padding80 and swizzle64 restore near compact time. x2 compact only ~1.10x scalar on this fragment-load+accumulate loop; do not attribute the entire difference solely to instruction count (address calculations differ). Logical shared bytes per lane include broadcast/reuse, not measured physical shared transactions. LDSM x1/x2/x4 and transpose exact fragments passed. CPU preflight ptxas compiled SM75 modules; cuobjdump found 88 static LDSM mnemonics across the matrix module; this is offline binary evidence, not the actual driver JIT executed SASS or dynamic instruction count.

## Source and implications

NVIDIA [CUDA Best Practices: shared memory banks and padding](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks); [PTX ISA 7.2 ldmatrix](https://docs.nvidia.com/cuda/archive/11.2.0/parallel-thread-execution/index.html). Upstream ssiu kernel_traits D96 layout adaptation already pinned in research/upstreams.md. M09 isolates address/layout mechanisms; no upstream kernel is claimed qualified.

## Resource closeout

App ap-SqpRgRwn4mJCAPyhOKEh5Q stopped, owned and account container lists empty. Four unique T4 UUIDs; worker intervals overlap (pairwise 5.98–7.30s, clocks not independently synchronized). Plan estimate $0.05111, actual billing unknown. No model downloads/deployment. Next: include optimized transpose in the M08 INT8 chain; validate LDSM feeding MMA with nonuniform operands.
