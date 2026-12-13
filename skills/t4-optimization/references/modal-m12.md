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
- Nsight Compute is installed and its metrics query is accessible, but no top-kernel NCU replay has been completed. Measured DRAM bandwidth, occupancy, register pressure and a full hardware-counter Roofline remain pending.

## Archive and release

- The Modal Volume was read back to CNB. Its main manifest was SHA-256 verified; the one late empty diagnostic sink file was separately recorded in `post_commit_files.json` and reconciled.
- `analysis.json` was generated on CNB after readback. `runs/M12-20261213-05/archive-manifest.json` covers the final local archive, including the analysis output.
- App `ap-OqUptqtbWUNWQP8TsjzMhd` is stopped; owned and account-wide container lists are empty; temporary Volume `t4-m12-run` is absent.
- Original entrypoint exit code 3 is preserved: its first archive check rejected the late empty diagnostic file. The subsequent supplemental SHA reconciliation succeeded and release was independently verified. Do not rewrite the original exit code as zero.

## Next decision

M12-01 remains CPU-only: finish review of the trace, inspect the unattributed 7.41% and validate the top-kernel ranking. Then perform short, trace-selected NCU replays only. No generic tile sweep, no new GPU until the CPU analysis is complete, and no production default change from this profile alone.
