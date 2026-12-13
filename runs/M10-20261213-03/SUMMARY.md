# M10-03 — explicit register MMA, compact V layout and Split-KV refinement

2026-12-13; four independent Tesla T4 lanes, 82/82 complete output passes. Source 56fabc063f5921ecdd92f49af3405fe21ba8997c; all 12 input/reference digests match M10-02. Same CUBIN loaded per worker: 3bd42d9152604e2fe67c744d1bcfd648a3bd947da6ee55100512058be3b9f965. CUDA 12.4.1 CPU compilation and disassembly found 288 static HMMA and 42 static LDSM mnemonics across the module, not dynamic counters. FP16 Q/K/V, FP32 scores/online state/output; materialized normalized P and online unnormalized P rounded to FP16, split paths use FP32 probabilities. Same-card mirrored order, 0.30s warmup and 5 event samples x4 launches. Independent CPU reference; tolerance atol=0.0008, rtol=0.005.

## Source change and hypothesis

Initial WMMA stored accumulated O in shared memory after each PV tile and reloaded it before the next tile; row softmax was serial on one lane/row. New SM75 MMA uses m16n8k8 FP16→FP32 fragments, register-resident O, four-lane row reductions, and LDSM x2.trans of V staged in compact aligned 8-column shared tiles. These are bundled mechanism changes, not separate causal ablations. Kernel launch remains one warp per CTA. Compiler reports 115/134/166 registers per thread and 2048/3072/4096 shared bytes for D64/96/128; WMMA 65/72/72 registers and 5824/7872/9920 shared bytes. No spills reported. Register pressure/occupancy and global K/V traffic may limit larger D; no profiler occupancy or physical bandwidth counters collected.

## Raw summarized results

| Track | Q/K/D/H/G | Causal | Variant | Median ms | Max abs error | Logical global scratch B | Max within-phase spread |
|---|---|---|---|---:|---:|---:|---:|
| prefill_d96 | 193/259/96/2/1 | True | materialized | 0.037324 | 0.000125915 | 599940 | 7.38% |
| prefill_d96 | 193/259/96/2/1 | True | online_wmma | 0.094412 | 0.000082821 | 0 | 2.12% |
| prefill_d96 | 193/259/96/2/1 | True | online_mma | 0.057120 | 0.000082791 | 0 | 7.37% |
| prefill_d96 | 512/512/96/2/2 | False | materialized | 0.041452 | 0.000063911 | 3145824 | 7.81% |
| prefill_d96 | 512/512/96/2/2 | False | online_wmma | 0.185164 | 0.000046544 | 0 | 2.47% |
| prefill_d96 | 512/512/96/2/2 | False | online_mma | 0.103996 | 0.000046544 | 0 | 0.69% |
| prefill_d96 | 1024/1024/96/2/2 | True | materialized | 0.137644 | 0.000353456 | 12583008 | 1.49% |
| prefill_d96 | 1024/1024/96/2/2 | True | online_wmma | 0.351664 | 0.000205755 | 0 | 1.95% |
| prefill_d96 | 1024/1024/96/2/2 | True | online_mma | 0.201660 | 0.000205755 | 0 | 1.02% |
| prefill_d64 | 256/256/64/2/2 | False | materialized | 0.039480 | 0.000082977 | 786528 | 91.14% |
| prefill_d64 | 256/256/64/2/2 | False | online_wmma | 0.072392 | 0.000055365 | 0 | 2.94% |
| prefill_d64 | 256/256/64/2/2 | False | online_mma | 0.041468 | 0.000055365 | 0 | 14.81% |
| prefill_d64 | 1024/1024/64/2/2 | False | materialized | 0.155124 | 0.000039145 | 12583008 | 1260.73% |
| prefill_d64 | 1024/1024/64/2/2 | False | online_wmma | 0.324180 | 0.000035457 | 0 | 2.54% |
| prefill_d64 | 1024/1024/64/2/2 | False | online_mma | 0.159444 | 0.000035457 | 0 | 1.19% |
| prefill_d64 | 2048/2048/64/2/2 | False | materialized | 0.580320 | 0.000033066 | 50331744 | 0.76% |
| prefill_d64 | 2048/2048/64/2/2 | False | online_wmma | 1.043520 | 0.000028114 | 0 | 1.83% |
| prefill_d64 | 2048/2048/64/2/2 | False | online_mma | 0.439340 | 0.000028114 | 0 | 1.95% |
| prefill_d128 | 256/256/128/2/2 | True | materialized | 0.043356 | 0.000455886 | 786528 | 8.03% |
| prefill_d128 | 256/256/128/2/2 | True | online_wmma | 0.110720 | 0.000221342 | 0 | 0.73% |
| prefill_d128 | 256/256/128/2/2 | True | online_mma | 0.059240 | 0.000221342 | 0 | 6.10% |
| prefill_d128 | 1024/1024/128/2/2 | True | materialized | 0.143084 | 0.000421882 | 12583008 | 0.88% |
| prefill_d128 | 1024/1024/128/2/2 | True | online_wmma | 0.446344 | 0.000234067 | 0 | 0.95% |
| prefill_d128 | 1024/1024/128/2/2 | True | online_mma | 0.229404 | 0.000234067 | 0 | 1.25% |
| prefill_d128 | 2048/2048/128/2/2 | True | materialized | 0.475868 | 0.000359297 | 50331744 | 0.90% |
| prefill_d128 | 2048/2048/128/2/2 | True | online_wmma | 1.154780 | 0.000195354 | 0 | 0.68% |
| prefill_d128 | 2048/2048/128/2/2 | True | online_mma | 0.658628 | 0.000195324 | 0 | 0.51% |
| decode_gqa | 1/1024/128/8/2 | True | materialized | 0.041580 | 0.000023998 | 49536 | 14.90% |
| decode_gqa | 1/1024/128/8/2 | True | split8 | 0.032488 | 0.000000052 | 33280 | 15.66% |
| decode_gqa | 1/1024/128/8/2 | True | split16 | 0.031424 | 0.000000030 | 66560 | 21.74% |
| decode_gqa | 1/1024/128/8/2 | True | split32 | 0.030484 | 0.000000037 | 133120 | 10.58% |
| decode_gqa | 1/4096/128/8/2 | True | materialized | 0.105636 | 0.000012688 | 196992 | 5.29% |
| decode_gqa | 1/4096/128/8/2 | True | split8 | 0.082964 | 0.000000034 | 33280 | 1.73% |
| decode_gqa | 1/4096/128/8/2 | True | split16 | 0.056368 | 0.000000022 | 66560 | 1.94% |
| decode_gqa | 1/4096/128/8/2 | True | split32 | 0.047548 | 0.000000019 | 133120 | 2.19% |
| decode_gqa | 1/4096/128/8/2 | True | split64 | 0.052988 | 0.000000037 | 266240 | 2.78% |
| decode_gqa | 1/16384/128/8/2 | True | materialized | 0.432788 | 0.000007458 | 786816 | 0.37% |
| decode_gqa | 1/16384/128/8/2 | True | split8 | 0.367880 | 0.000000045 | 33280 | 1.45% |
| decode_gqa | 1/16384/128/8/2 | True | split16 | 0.226580 | 0.000000022 | 66560 | 1.64% |
| decode_gqa | 1/16384/128/8/2 | True | split32 | 0.177812 | 0.000000022 | 133120 | 1.19% |
| decode_gqa | 1/16384/128/8/2 | True | split64 | 0.176632 | 0.000000019 | 266240 | 1.87% |

## Decisions

| Q/K/D/H/G | WMMA→MMA speedup | Materialized→MMA speedup |
|---|---:|---:|
| 193/259/96/2/1 | 1.653× | 0.653× |
| 256/256/64/2/2 | 1.746× | 0.952× |
| 256/256/128/2/2 | 1.869× | 0.732× |
| 512/512/96/2/2 | 1.780× | 0.399× |
| 1024/1024/64/2/2 | 2.033× | 0.973× |
| 1024/1024/96/2/2 | 1.744× | 0.683× |
| 1024/1024/128/2/2 | 1.946× | 0.624× |
| 2048/2048/64/2/2 | 2.375× | 1.321× |
| 2048/2048/128/2/2 | 1.753× | 0.723× |

- D64, 2048 tokens, H2/G2 noncausal: original WMMA 1.043520 ms, register MMA 0.439340 ms, materialized 0.580320 ms. 2.375× vs WMMA and 1.321× vs materialized, within-phase max spreads 1.83%, 1.95%, 0.76% respectively. Candidate merits longer independent repeat; no model default change. D64 256/1024 materialized phases have extreme outliers (up to 1260.73% spread), so no stable gain claim. D96/D128 register MMA improved vs WMMA but still slower than materialized. Do not conflate the bundled change with isolated register-only benefit.
- Decode H8/G2 D128: K4096 split32 0.047548 ms vs materialized 0.105636 ms (~2.22×); split64 0.052988 slower. K16384 split32 0.177812 ms vs materialized 0.432788 ms (~2.43×), split64 0.176632 ms, <1% gain while doubling partial scratch; retain split32 as screened candidate. K1024 noisy, no general fixed threshold. M10-02 and -03 separate cards, compare each same-card result independently. Long-context benefit replicated directionally, not long hot-window qualification.
- All finite output elements passed predefined tolerance. Max absolute error across this run: 0.0004558861255645752. Fused prefill uses no logically required global score/probability scratch, versus 48 MiB plus pointer tables for H2/Q=K2048 materialized. Both variants allocate shared benchmark buffers, so this is a calculated algorithm-specific scratch requirement, not measured allocator peak.
- M10-01 was stopped after CPU preflight and no returned GPU work; suspected large RPC input, not conclusively traced. M10-02 and -03 used compact CPU reference executable + digest, reconstructed references matched before timing. Preserve all failed attempt receipts.

## Resource closure

App ap-q6fc4CpdQxakLIxBJknT8g stopped; owned and account-wide container lists empty. Estimated resource cost $0.05149; three M10 intent estimates total $0.15447, actual billing unknown. Four distinct GPU UUIDs, no persistent deployment or downloads.
- prefill_d96: GPU-2eef8815-041e-8d05-1175-22b8a4a53369, Tesla T4, 620.70.10, 630, 5000, 29.59, 25.27, 70.00; measured interval 8.907s.
- prefill_d64: GPU-13cb4a15-0349-073f-00d9-3b4a148d821e, Tesla T4, 620.70.06, 630, 5000, 77.22, 32.76, 70.00; measured interval 10.137s.
- prefill_d128: GPU-b9845c8b-2edc-8916-1855-ad8b874dbef4, Tesla T4, 620.70.10, 585, 5000, 31.06, 25.71, 70.00; measured interval 11.262s.
- decode_gqa: GPU-77a38ba3-86e0-a7fb-f2de-db6ac8a3634d, Tesla T4, 620.70.06, 705, 5000, 59.19, 30.17, 70.00; measured interval 12.545s.
- Host interval overlap prefill_d96 / prefill_d64: 8.907s (host clocks not independently calibrated).
- Host interval overlap prefill_d96 / prefill_d128: 8.869s (host clocks not independently calibrated).
- Host interval overlap prefill_d96 / decode_gqa: 8.391s (host clocks not independently calibrated).
- Host interval overlap prefill_d64 / prefill_d128: 9.450s (host clocks not independently calibrated).
- Host interval overlap prefill_d64 / decode_gqa: 8.973s (host clocks not independently calibrated).
- Host interval overlap prefill_d128 / decode_gqa: 10.784s (host clocks not independently calibrated).

Next M11: investigate actual SM75 low-bit GEMM, CUTLASS/cuBLAS reference, W4A16 vs W4A4 with real quantization/dequantization and layout costs. M10 mature upstream FlashAttention/SDPA, actual occupancy/dispatch and longer repeat remain open; no speculative endless tile sweep.
