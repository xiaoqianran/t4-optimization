# M12 — Modal T4 performance attribution and profile-guided optimization

Status: **redesigned; implementation under CPU validation; no new GPU result claimed yet.**

## 1. Correct platform split

- **CNB `chutianqiuer`:** source control, immutable run plan, local orchestration, archive verification and Git publication.
- **Modal:** the only execution backend for M12 profiling and subsequent SM75 candidate tests. Every GPU allocation is a bounded, ephemeral `modal run` App with one T4 per worker, `single_use_containers=True`, `max_containers=1`, `retries=0`, no deployed endpoint and no GPU keepalive.
- **Kaggle:** historical Phase20 baseline and source/input provenance only. Kaggle Active Events, old notebook recovery and Kaggle session release are not prerequisites for a new Modal App. A later Kaggle port is a separate portability/acceptance experiment after Modal qualification.

The historical Phase20 result is a **dual-T4 aggregate** (5297.6767 output tokens/s, 300s holdout). It is not a single-T4 Modal baseline and must never be used as a direct A/B denominator. Modal must establish its own single-T4 A/A baseline and hardware fingerprint.

## 2. Fixed workload and software provenance

Use the exact Phase20 source recipe and immutable revisions:

- Model: `the-dev-kumar/Hy-MT3-1.8B-INT8`, revision `3d089364038b5a2e44a053af0666fce15fffa059`.
- Tokenizer: `tencent/Hy-MT3-1.8B`, revision `3e6f986e50bc409f31168973183bf653b236174d`.
- FLORES dataset: `yash9439/flores200`, revision `3c6628a4571f383d029d6e897a89ac953ae756d3`, `dev.parquet`.
- Input construction: recovered `prepare19.py`; sustained set is 21,934 fixed multilingual development tasks across 22 directions. Require exact Phase20 canonical JSON hash `cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d20181ffb6d435` before GPU inference.
- Engine: vLLM `0.34.0`, Torch `2.14.0+cu130`, Transformers `5.22.2`, PyArrow `23.0.1`, pinned Triton-Turing 3.8.0 wheel SHA-256 `7a5e742bf61e4093eb9da8fecc95cf2e7e7691e97fccab3407baeddcf3da6978`.
- Modal image: CUDA 13.0.1 cuDNN devel / Ubuntu 24.04 with Nsight Compute and Nsight Systems CLI. Record the actual Python patch version, CUDA driver/runtime, toolkit, Torch, vLLM, Triton import path, T4 UUID, SM75, memory and power limit. Fail closed on non-T4 or non-SM75 hardware.
- Engine args: `tensor_parallel_size=1`, `max_model_len=2048`, `max_num_seqs=256`, `max_num_batched_tokens=8192`, `gpu_memory_utilization=0.60`, prefix cache off, `TRITON_ATTN`, deterministic sampling, `FINAL_ONLY`, 384 outstanding requests on this single card.

Do not silently update any revision or dependency during a run. If the exact stack cannot be built on Modal, preserve the failed CPU-preflight evidence and resolve the ABI before allocating a T4.

## 3. M12-00 — Modal runtime, same-card baseline and bounded trace

### 3.1 CPU-only stage (inside the same Modal App)

1. Build the pinned CUDA 13.0.1 image and install the exact engine stack and Triton-Turing wheel with SHA verification.
2. Install the Phase14 observer as an actual `vllm.general_plugins` entry point. Do not rely on `PYTHONPATH` alone; verify plugin discovery and call registration directly in the CPU preflight.
3. Verify vLLM `profiler_config`, `AsyncLLM.start_profile/stop_profile`, the pinned Scheduler/ GPUModelRunner signatures and CUDAGraph wrapper contract.
4. Compile the existing SM75 FP16 MMA PTX canary using `ptxas -arch=sm_75`; inspect CUBIN with `cuobjdump --dump-sass`, record HMMA instructions, register count and spill diagnostics.
5. Download model/tokenizer/data on a CPU-only Modal function, prepare the exact Phase20 sustained input, and verify the canonical input hash. No T4 is allocated during this stage.
6. Commit a checkpoint manifest to a unique per-run temporary Modal Volume before dispatching the GPU function.

### 3.2 One real Modal T4

1. Allocate exactly one `gpu="T4"` worker. Verify one visible Tesla T4, compute capability `(7,5)`, memory, driver, CUDA, Torch and compiler imports. No substitution to L4/A10G/4060.
2. Sample `nvidia-smi` / NVML telemetry every 0.5s: GPU and memory utilization, memory used, SM/memory clocks, power draw/limit, temperature, P-state, raw clock-event masks and supported counter deltas. Unsupported fields remain null. Do not force clocks or power limits.
3. Load the model once and keep it resident for the entire A/A and diagnostic trace sequence.
4. Run one uninterrupted 240s saturation interval: 120s warmup, then contiguous 60s A1 and 60s A2 windows. Use the same work-conserving continuous queue, 384 outstanding requests, 256 active sequences and 8192 token budget. Do not drain or restart between A1 and A2.
5. Record admission/final ledgers with unique execution IDs, completion-credit tokens, late completions, carry-in/out, unique corpus IDs, requests/s, output tokens/s, latency percentiles and estimated tokens/J. Repeated corpus executions are not unique production requests; report both counts.
6. A/A screen: each 20s bin spread <=5%; A1/A2 tokens/s and requests/s spread <=2%; boundary-token imbalance <=2%; telemetry >=0.5 samples/s, max gap <=2s, >=80% active samples and valid power samples; no sampled thermal slowdown or hardware power-brake flags. SW Power Cap is a covariate, not a failure by itself. Adjacent windows are engineering repeatability, not independent hardware replicates.
7. In a separate diagnostic window, enable the recovered Phase14 Torch Profiler for at most 24 scheduler iterations and a bounded 384-request representative slice. Capture record shapes, CUDA runtime/kernel events, Scheduler/Runner annotations, CUDAGraph replay annotations and the conservative CUDA launch-correlation mapping. Keep this profiled window separate from A/A throughput; never publish profiled TPS as baseline performance.
8. Flush and commit baseline, trace, scheduler events and telemetry incrementally. Shut down AsyncLLM before final manifest creation and volume commit.

The first M12-00 output is a **single-T4 Modal profile**, not a kernel optimization result. If A/A fails, the trace can still be diagnostic but its baseline is marked unqualified. If profiler trace or event attribution is missing, do not infer hotspots.

## 4. M12-01 — trace, launch and Roofline attribution

Analyze the raw artifacts on CNB after hash-verified download:

- Reconcile scheduler steps, runner batches, executed model calls and CUDAGraph replays by exact signature + occurrence. Capture-time shape markers are not replay counts.
- Attribute CUDA kernels to scheduler/runner phase only through a unique CUDA launch correlation inside the exact annotated scope. Keep ambiguous/unmatched kernels as `unattributed`; never infer phase from a kernel name.
- Report kernel count and duration distribution, cumulative kernel time, GPU active-time union, exclusive/non-overlapping time, CUDA API duration, launch gaps, CPU scheduler time and common wall time separately. Do not sum overlapping kernel durations as wall time.
- Rank the top one or two bottlenecks by defensible exclusive/critical-path coverage and shape frequency, not cumulative duration alone.
- Run `ncu --query-metrics` and record actual available/accessible counters. For only the trace-selected top kernels, use a separate short replay with Nsight Compute (`ncu`) and Nsight Systems (`nsys`) when permissions allow. Collect compute throughput, DRAM throughput/bytes, occupancy limits, registers, spills and instruction families only when those exact counters are returned.
- If Modal denies performance counters, state that explicitly. Use PTX/SASS, launch trace, actual tensor shapes/strides and shape-derived minimum FLOP/byte estimates as estimates; do not fabricate measured DRAM bandwidth, occupancy or Tensor Core utilization.
- Compute a coverage-weighted Amdahl upper bound only from defensible non-overlapping critical-path time. If overlap/attribution prevents it, record `unknown` rather than a guessed bound.

## 5. M12-02 — select and test only evidence-backed candidates

Possible candidate families remain hypotheses until M12-01 identifies the relevant hot path:

- RoPE + Attention: only if the trace shows a meaningful standalone RoPE/launch/memory cost and the actual T4 Attention path is compatible.
- RMSNorm + Quant: only if separate normalization/quantization kernels contribute meaningful exclusive time and the exact FP16 rounding, residual and zero-row contract is preserved.
- Bias + Activation: only if those operations appear in the real model graph and are not already fused by the selected backend.
- Dequant + GEMM: only if the measured W8A8/weight path shows dequantization or intermediate traffic on the critical path. M11 W4A16/W4A4 results do not establish a W8A8 model opportunity.
- Attention backend / Split-KV / scheduler: reopen only if the actual profile shows Attention or launch/scheduler bottlenecks. M10 synthetic results do not qualify a production PagedAttention replacement.

For each selected candidate:
1. Pin upstream commit and exact source diff; explain what changes and why.
2. Build the smallest standalone implementation with an independent numerical reference and exact layout/stride contract.
3. CPU preflight: unit tests, SM75 compile, SASS, register/spill, binary transport, fixture hash and result schema.
4. Same-card A/B/ABBA CUDA Graph and eager tests on trace-derived shapes. Four paired repetitions; require >=1.05 median and >=1.02 in every pair for a strong mechanism candidate. Preserve full output validation; FP16/INT8 tolerance and rounding contract must be explicit.
5. Run independent candidates in parallel on separate single-use Modal T4 workers only after immutable source/config/fixture freeze. Never run A and B concurrently on the same GPU when making causal timing claims. If a lane fails, rerun only that lane under a new run ID.
6. Reject candidates that are numerically incorrect, do not actually dispatch, spill excessively, lose after layout/packing/copy cost, or have <2% plausible end-to-end upper bound.

## 6. M12-03 — full-model acceptance

Only candidates that pass standalone and real-shape chain gates proceed to full model acceptance. Use same Modal T4, same pinned model/input/config, same-card counterbalanced periods, actual dispatch evidence, fixed-ID quality comparisons, per-direction chrF++ (degradation no worse than 0.3), exact token agreement report, requests/s and output tokens/s. Require reproducible >=2% end-to-end improvement with no material energy or latency regression. Keep original vLLM path as fallback and default until acceptance. Do not repeat already-passing shapes or generic tile sweeps.

A qualified Modal candidate may then be ported to Kaggle as a separate environment-portability test. Re-establish Kaggle-local A/A; never compare Modal and Kaggle rates as a controlled A/B.

## 7. Resource, archive and budget policy

- No fixed dollar budget ceiling. Optimize research throughput and wall-clock time, not minimum GPU spend.
- Still use bounded timeouts, one T4 for M12-00, zero automatic retries, and explicit stop conditions. Increase parallelism only for independent frozen candidate lanes.
- Use one temporary named Modal Volume for large model/cache and raw trace handoff. Runs are serialized by a repository lock; the fixed Volume name is allowed only when absent at preflight, and is deleted before the next run. Commit checkpoints; after App stop, independently verify the App is stopped, its container list is empty and the account-wide container list is empty. Download the Volume to CNB, verify every manifest SHA-256 and byte count, then delete the temporary Volume and verify it is absent. If archive verification fails, preserve the Volume and block another GPU allocation.
- Distinguish estimated cost from Modal's actual billing report. Never claim an estimate is an actual charge.
- No persistent Modal deployment, endpoint, autoscaler, keepalive, unbounded loop or unattended GPU retry.

## 8. Decision rule

M12 is complete only when a real Modal T4 profile is archived and independently analyzed, top bottleneck(s) have measured evidence or explicit attribution limits, the selected next experiment follows from that evidence, and all Modal App/container/temporary-Volume resources are independently released. M12-00 itself makes no production optimization change.
## 9. NCU kernel-name filter contract (M12-01 correction)

- Torch Profiler and Nsight Compute do not necessarily render the same C++ template spelling. In the M12-05 trace, the CUTLASS names contain GemmShape<128, 128, 64> and GemmShape<128, 128, 128>; NCU 2025.3.1 reports the actual names as GemmShape<(int)128, (int)128, (int)64> and GemmShape<(int)128, (int)128, (int)128>.
- Never derive an NCU name filter from the Torch trace string alone. On the exact T4 image, enumerate available kernels or inspect a short NCU application run, then build a name regex against the actual NCU demangled string. Keep the expression in m12_profile/ncu_filter.py and test both positive targets plus a near-match negative shape.
- CPU preflight must execute the exact --kernel-id regex, replay mode, graph profiling mode and selected sections with NCU before GPU allocation. NCU exit code 0 with "No kernels were profiled" is a failed profile, not success.
- Completion requires a non-empty .ncu-rep, both target kernel names in the profile output, successful report import, a passing fixed-request correctness workload and a verified release receipt. A successful --query-metrics inventory is not evidence that counters were actually collected.
- M12-20261214-01 and M12-20261214-02 are preserved as failed setup attempts. M12-20261214-03 closed the NCU capture: both targets profiled, the 5.56 MB report imported offline, the fixed workload passed, and App/owned-account containers/temporary Volume were released. Do not repeat the NCU capture unless a new source trace or workload justifies different targets.
- Modal serverless T4 does not permit NCU's default base-clock lock. For bounded Modal profiling, set --clock-control none and --pipeline-boost-state dynamic in both CPU preflight and the actual GPU command. Record that clocks are dynamic; NCU replay duration is diagnostic only, not a stable throughput comparison.
## 10. M12-03 NCU report import and interpretation

- The M12-03 NCU profile successfully captured both trace-selected INT8 CUTLASS kernels with clock-control=none and pipeline-boost-state=dynamic. Modal's serverless T4 denied the default clock lock; dynamic clock collection must be explicitly disclosed and replay durations are diagnostic only.
- Import raw CSV with ncu --import report.ncu-rep --page raw --csv. Do not combine --print-metric-name with --page raw; Nsight Compute 2025.3.1 rejects that combination. Keep --print-metric-name for details pages only.
- NCU percentage-of-peak SM/IMMA counters can disagree with independently joined trace-derived TOPS in dynamic-clock runs. Preserve both, but do not use those percentages alone to classify compute-vs-memory bottlenecks. Join CPU-op External id, input dimensions and GPU kernel events for exact (M,K,N) shape throughput; state the calculation and source trace.
- For M12-03, the trace join covered 384 invocations across 12 exact shapes: 41.977 TFLOP / 1,277,301.937 us = 32.86 TOPS aggregate, with individual shapes 27.15–34.72 TOPS. These 384 calls accounted for 65.75% of CUTLASS kernel time and 47.92% of total GPU active-union time. This is trace-derived execution throughput, not the NCU replay duration.
- Next discriminator: a same-T4 cuBLAS INT8 control for the five exact M/K/N shapes selected in runs/M12-20261214-03/SUMMARY.md, with matching input layout, accumulation/output semantics, warmup, and clock/thermal sampling. Only if a reproducible gap remains should a new CUTLASS tile/epilogue candidate be built. No GPU is allocated for status or Skill maintenance.
