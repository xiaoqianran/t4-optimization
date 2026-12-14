# M12-03 — Trace-selected T4 NCU findings

## Result

The corrected Modal T4 run successfully profiled both intended CUTLASS INT8 kernels. The raw Nsight Compute report is 5,564,619 bytes, SHA-256 b32e1562f45d6fea4cc89258c4dabff8c033ac26d6c8121a74e9f9937b928df7. Offline report import succeeded after removing the unsupported print-metric-name option from the raw CSV page. The corrected CSV and normalized analysis are preserved beside this file.

The fixed Phase20 workload passed 384/384 requests, 384 unique IDs, 14,611 output tokens, and the canonical input SHA-256 remained cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d201ffb6d435.

## Hardware-counter results

| Metric | Mixed INT8 GEMM | Decode INT8 GEMM |
|---|---:|---:|
| CUTLASS tile | 128×128×64 | 128×128×128 |
| Actual NCU grid / block | 1024 / 128 | 32 / 256 |
| SM count | 40 | 40 |
| Registers per thread | 254 | 253 |
| Shared memory per CTA | 32.768 KiB | 65.536 KiB |
| Theoretical occupancy | 25% | 25% |
| Blocks per SM limited by registers | 2 | 1 |
| Blocks per SM limited by shared memory | 2 | 1 |
| SM throughput (% peak sustained elapsed) | 63.06% | 46.39% |
| INT8 IMMA pipe (% peak sustained elapsed) | 62.61% | 46.11% |
| DRAM throughput (% peak sustained elapsed) | 32.52% | 45.38% |
| DRAM bandwidth | 103.85 GB/s | 120.57 GB/s |
| L2 sector hit rate | 91.46% | 73.58% |
| Register spill requests | 0 | 0 |
| NCU diagnostic kernel duration | 4.695 ms | 0.233 ms |

INT8 Tensor Core work is represented by the IMMA pipe; HMMA is zero as expected for these INT8 kernels. Do not interpret that as disabled Tensor Cores.

## Interpretation

### Trace-joined exact-shape throughput

The independent M12-05 CPU-op / CUDA-kernel correlation joins 384 Mixed INT8 GEMM invocations to 12 exact (M,K,N) configurations. Aggregate work is 41.977 TFLOP over 1,277,301.937 µs, or 32.86 TOPS. Individual shapes are tightly grouped between 27.15 and 34.72 TOPS; there is no single obvious shape-specific cliff. These 384 matched invocations account for 65.75% of all CUTLASS kernel time and 47.92% of total GPU kernel active-union time. See ncu-metrics.json and SUMMARY.md for the per-shape table and source paths.

This trace-derived throughput is distinct from the two NCU replay duration values below. It is the more appropriate performance-ranking evidence for the archived M12-05 execution. NCU percent-of-peak SM/IMMA counters are preserved but not used to infer compute-vs-memory limitation because they do not reconcile with the trace-derived TOPS in this dynamic-clock run.

1. **Mixed kernel:** 254 registers/thread and 32.768 KiB shared memory/CTA limit theoretical occupancy to two CTAs per SM (25%); no register spill requests were observed. The 62.61% IMMA, 63.06% SM and 32.52% DRAM percentages are raw NCU counters only. They conflict with independently trace-derived shape TOPS and were collected with dynamic clocks, so they do not establish a compute-vs-memory bottleneck. The next investigation should first compare cuBLAS INT8 on the same exact shapes and matched clock/thermal conditions before attempting a new tile or epilogue.
2. **Decode kernel:** the launch has only 32 CTAs for 40 SMs, so eight SMs cannot receive a CTA in this launch. It consumes 65.536 KiB shared memory and 253 registers/thread, limiting it to one CTA per SM and 25% theoretical occupancy. NCU explicitly flags grid underfill. This is a concrete follow-up candidate, but first preserve the workload distinction and test whether a matched cuBLAS control confirms that the current INT8 path has a reproducible gap.
3. **No spilling was observed** in either selected launch. Increasing occupancy by reducing register/shared-memory usage is a candidate, not yet a proven optimization.
4. **The actual Mixed grid was 1024 CTAs**, whereas the 400th event in the archived M12-05 sustained-queue trace had grid 48. The CUTLASS tile variant matches, but the NCU replay used a finite `dev[:384]` workload rather than the sustained 384-outstanding queue. The Decode grid remained 32. Do not combine NCU counters with trace-derived TOPS as if they were the same launch conditions.

## Measurement limits

- NCU was run with --clock-control none and --pipeline-boost-state dynamic because Modal does not permit privileged GPU clock locking. The NCU output explicitly warns that data was collected without fixed frequencies.
- NCU diagnostic durations are not throughput baselines and must not be compared with the unprofiled Torch trace durations.
- This is a two-launch kernel profile, not a full-model Roofline. It does not establish model-wide arithmetic intensity or end-to-end bottlenecks.
- The 384-request correctness workload is valid; NCU profile timing remains diagnostic only.

## Resource closeout

App ap-nDACdY0B4LPZG4UFlHa1vA stopped; owned and account-wide container lists were empty; temporary Volume t4-m12-01-run was deleted; all 16 archived files passed manifest byte-count and SHA-256 verification. Estimated resource cost was $0.481467; actual billing was not retrieved.
