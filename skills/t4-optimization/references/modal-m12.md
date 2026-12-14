# Modal M12 — real-engine profiling and A/A qualification

## Run lineage

| Run | Phase | Outcome | GPU allocated |
|---|---|---|---|
| M12-20261213-01 | CUDA image build | Duplicate NVIDIA apt source / `Signed-By` conflict | No |
| M12-20261213-02 | Image assembly | Modal local source was added with `copy=False` before a later build layer needed it | No |
| M12-20261213-03 | CPU function startup | Local shell environment was not propagated to remote module import | No |
| M12-20261213-04 | CPU preflight | CPU preflight passed; remote RPC result deserialization failed locally because CNB did not have remote-only Torch | No |
| M12-20261213-05 | Real engine profile | Single Modal T4, A/A qualified, Torch Profiler and Phase14 diagnostics archived | Yes, one T4 |

The first four are preserved setup failures, not GPU performance data. Their exact causes and fixes are in `runs/M12-20261213-0{1,2,3,4}/SUMMARY.md`.

## M12-05 pinned environment

- Modal App: `ap-OqUptqtbWUNWQP8TsjzMhd`.
- Hardware: Tesla T4, SM75 (7.5), 40 SMs, 15,651,373,056 bytes reported memory.
- CUDA 13.0; Torch 2.14.0+cu130; vLLM 0.34.0; Triton-Turing 3.8.0 from `/opt/t4-fork/triton/__init__.py`.
- Nsight Compute 2025.3.1; Nsight Systems 2025.3.2. NCU metrics query was available; no focused NCU kernel replay was completed in this run.
- Exact Phase20 sustained corpus: 21,934 rows; canonical SHA-256 `cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d20181ffb6d435`.
- Model/engine: Hy-MT3-1.8B INT8, pinned revisions in `runs/M12-20261213-05/intent.json`, vLLM AsyncLLM, `TRITON_ATTN`, 256 active sequences, 8192 token budget, prefix cache disabled, 384 outstanding requests.

## Qualified same-card A/A

One uninterrupted 240s saturation interval: 120s warmup then two contiguous 60s measurement windows.

| Metric | A1 | A2 |
|---|---:|---:|
| Output tokens/s | 2930.37 | 2905.62 |
| Requests/s | 78.57 | 78.20 |
| 20s-bin TPS spread | 2.032% | 1.927% |
| 20s-bin requests/s spread | 0.445% | 1.790% |
| Boundary-token imbalance | 0.023% | 0.253% |
| Telemetry coverage | Pass | Pass |

A/A spread: 0.848% output tokens/s and 0.468% requests/s. Both windows passed the defined stability gates. All 384 profiler requests were valid. This is a qualified single-card baseline only; it is not a dual-T4 or Kaggle comparison and is not an optimization gain.

## Power and trace findings

- GPU utilization 100% during both windows.
- Mean power approximately 66.5–66.7 W against a reported 70 W limit.
- Mean temperature approximately 77.2–77.4 C.
- SW Power Cap was sampled active in 100% of samples; no thermal slowdown or hardware power-brake flags were observed. Treat this as a covariate, not proof of an actionable power bottleneck.
- Torch Profiler captured 12,129 CUDA kernel events and 43 unique kernel names.
- Phase14 diagnostics: 122 nonempty Scheduler steps, 122 matched Runner batches, 122 matched executes; no duplicates or rejected records. 92.59% of GPU kernel active-union time was certified to a phase using unique CUDA launch correlation; the remainder remains `unattributed`.
- Top cumulative families include CUTLASS INT8 GEMM, unified Attention, dynamic INT8 quantization, Turing FP16 GEMM and Triton fused quant/RMSNorm paths. Cumulative time is not itself exclusive critical-path time.
- Nsight Compute 2025.3.1 is installed on the Modal T4. M12-01 confirmed that ncu --query-metrics returns a 448,212-byte T4 metric inventory including DRAM byte/throughput, tensor-pipe instruction and shared-memory counters. This is metric discovery only; no hardware-counter values have yet been collected.

## Archive and release

- The Modal Volume was read back to CNB. Its main manifest was SHA-256 verified; the one late empty diagnostic sink file was separately recorded in `post_commit_files.json` and reconciled.
- `analysis.json` was generated on CNB after readback. `runs/M12-20261213-05/archive-manifest.json` covers the final local archive, including the analysis output.
- App `ap-OqUptqtbWUNWQP8TsjzMhd` is stopped; owned and account-wide container lists are empty; temporary Volume `t4-m12-run` is absent.
- Original entrypoint exit code 3 is preserved: its first archive check rejected the late empty diagnostic file. The subsequent supplemental SHA reconciliation succeeded and release was independently verified. Do not rewrite the original exit code as zero.

## M12-01 — first trace-selected NCU attempt (2026-12-14)

- Re-verified all 20 M12-05 archive members and SHA-256 values before execution. CPU trace analysis mapped 11,865/12,129 kernel events to a unique scheduler phase; 264 events (197.515 ms GPU active-union) launched outside the 24 captured Phase14 annotation scopes. The 24 CPU scopes and 24 GPU-mirrored annotations are not 48 independent scheduler steps. The diagnostic sink contains 122 scheduler steps, 122 runner batches and 122 execute records; Torch Profiler intentionally captured only 24 iterations.
- Trace-selected targets: Mixed CUTLASS GemmShape 128x128x64 (1,408 events; 1,594.110 ms cumulative kernel time) and Decode CUTLASS GemmShape 128x128x128 (1,536 events; 337.045 ms). The 400th invocation in the archived trace has grids [48,1,1] and [32,1,1], respectively. Trace register/shared-memory/occupancy fields remain profiler estimates, not measured hardware counters.
- App ap-AXt6cjAMOZX5qfG880dCbU, run M12-20261214-01, allocated exactly one Tesla T4 SM75. CPU preflight passed on Python 3.12.15, Torch 2.14.0+cu130, vLLM 0.34.0, Triton-Turing 3.8.0; the SM75 PTX canary emitted 64 HMMA SASS lines, with 26 registers and zero spill stores/loads. Exact Phase20 assets were hash-verified (60 files, 2,086,747,957 bytes; 21,934 rows; canonical input SHA-256 unchanged).
- The fixed 384-request NCU workload passed all 384 requests (14,611 output tokens; 384 unique IDs). NCU --query-metrics succeeded and the real NCU output exposed the target CUTLASS kernels, but the first filter matched zero kernels: Torch Profiler names use GemmShape<128, 128, 64>, while NCU demangles the same template as GemmShape<(int)128, (int)128, (int)64>. NCU returned exit code 0 with No kernels were profiled; no .ncu-rep was created. Therefore this is an NCU filter failure, not a T4 counter-permission failure, and no DRAM/occupancy/Roofline result is claimed.
- Resource closeout passed: App stopped at 16:47:22+08:00; owned and account-wide container lists empty; temporary Volume t4-m12-01-run deleted; 13/13 archived files passed the Volume manifest SHA-256/byte-count check. Estimated resource cost was $0.481467; actual billing remains unknown. Original failed result and closeout are preserved, not overwritten.
- Corrective action: share an escaped NCU name-regex in m12_profile/ncu_filter.py, test it against the actual demangled T4 names and negative shapes, then rerun only the same two trace-selected invocation-400 targets under a new run ID. The corrected exact filter and all six NCU sections passed a CPU-only Modal CLI parser preflight at 17:00; no GPU was allocated for this check. Keep the workload/correctness gate and bounded single-T4 lifecycle unchanged. No generic sweep or production-default change.
## M12-02 — corrected name filter, Modal clock-lock limitation (2026-12-14)

- Run M12-20261214-02; App ap-l30y3TDAfSJS14m5CmZwns; one Tesla T4 SM75. CPU preflight passed; exact Phase20 assets and SM75 PTX canary re-verified. The corrected NCU name filter matched the actual Mixed CUTLASS GemmShape<(int)128, (int)128, (int)64> 400th invocation, proving the template-name correction worked.
- NCU exited 9 before producing a report. Stderr explicitly states: "Failed to lock GPU clock frequencies!" The default NCU clock-control mode is base and attempts to lock frequencies; Modal serverless T4 does not grant that control. The Mixed kernel was selected, but profiling aborted before metrics were collected; the Decode kernel was not reached. No hardware-counter values or Roofline result exist, and the 384-request workload did not complete in this NCU-aborted attempt.
- Resource closeout passed: App stopped at 17:07:39+08:00; owned and account-wide container lists empty; temporary Volume deleted; all 12 archived artifacts passed manifest SHA-256/byte-count verification. Estimated resource cost $0.481467; actual billing remains unknown.
- Corrective action for the bounded final attempt: set NCU --clock-control none and --pipeline-boost-state dynamic in both CPU preflight and GPU profile command. The exact corrected filter, both clock flags and all six sections passed a second CPU-only Modal NCU CLI parser probe; no GPU was allocated for this probe. This avoids privileged frequency locking; the clock state is intentionally dynamic, so do not use replay timing as a throughput comparison. Preserve hardware fingerprint and telemetry, and still require both target kernels, report import/hash and full workload correctness before declaring NCU complete.
