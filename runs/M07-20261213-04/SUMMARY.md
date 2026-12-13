# M07 native T4 screening — 2026-12-13

Actual Modal Tesla T4 SM75, 40 SMs, 256-bit memory bus. CUDA base image 12.4.1. Two independent single-T4 lanes; 18/18 sampled-correct rows. Five CUDA-event timing samples per row. No full-model throughput or quality qualification.

## Native memory: effective read + write bandwidth

| Size | SM stride 1 | SM stride 3 | SM stride 33 | Driver D2D |
|---|---:|---:|---:|---:|
| 1 MiB | 198.59 | 192.26 | 108.06 | 285.72 |
| 16 MiB | 236.60 | 133.35 | 27.23 | 226.91 |
| 128 MiB | 243.69 | 133.65 | 27.11 | 225.13 |

Units GB/s, not measured physical DRAM bytes. 128 MiB stride 1 versus stride 33: 8.99x. Small 1 MiB stride 1 timing spread was 155.27%; exclude from stable claims. 128 MiB spreads: 0.05%, 0.82%, 0.49%, D2D 0.24%.

## Native cuBLAS GemmEx

| M,N,K | FP16 inputs / FP32 output (TFLOP/s) | INT8 inputs / INT32 output (TOPS) |
|---|---:|---:|
| 32,4096,4096 | 5.921 | 2.360 |
| 256,4096,4096 | 16.502 | 9.025 |
| 2048,2048,2048 | 17.887 | 10.392 |

FP16 M256 spread 9.19%; require independent repeated controlled qualification. The large GEMM rates are this specific library configuration, not theoretical peak or proof of Tensor Core dispatch. INT8 slower in these tests does not establish a general INT8 disadvantage. Inspect actual kernel/PTX/SASS, layouts and algorithm choices next. Uniform exact GEMM inputs checked at four output elements; memory gather checked at six points. Not full numerical validation.

## Resource closeout

App ap-SgVafTmc0MatCUQXie1roo stopped; owned and account-wide container lists empty. Exact billed cost not retrieved; budget estimates are not billing receipts. Prior M07-01/02/03 failures archived separately. Four other Torch-dependent lanes not qualified. Do not infer results for INT4, attention, compiler or graph execution.
