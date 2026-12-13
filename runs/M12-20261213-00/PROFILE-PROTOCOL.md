# M12-00 — Hot-state trace, Roofline and power attribution

This is the diagnostic gate for the existing M12 Kernel Fusion research item. It is not a fusion candidate and has no GPU result yet.

## Reuse the validated profiler path

The latest AgentDock ML Lab notebook embeds the Phase14 profiler implementation in cells 99 and 103. The source was extracted without executing notebook code and its embedded SHA-256 values were verified. The same pinned stack was vLLM 0.34.0, matching Phase20.

- `AsyncEngineArgs.profiler_config`: `profiler="torch"`, `torch_profiler_record_shapes=true`, `torch_profiler_use_gzip=true`, `torch_profiler_with_stack=false`, `ignore_frontend=true`.
- `AsyncLLM.start_profile(profile_prefix="m12", delay_iterations=0, max_iterations=24)` and `stop_profile()` bound the trace window.
- The Phase14 plugin annotates scheduler steps, runner batches, execute_model and CUDA Graph replay. `diag.active` gates the diagnostic hooks; the event sink is bounded and periodically flushed.
- The trace analyzer maps CUDA runtime/driver launch correlation IDs to GPU kernel events only when the association is unique. Ambiguous or unmatched events remain unattributed; never infer their phase from kernel names. Key source hashes are recorded in `preflight.json` (`phase_observer.py`, plugin entrypoint, worker, driver, analyzer and CPU tests).
- CPU-only validation of the extracted observer and trace analyzer passed 23/23 tests.

## Runtime gate — must pass before GPU allocation

1. Reconcile outstanding resources on the **selected backend only**. For Modal, inspect the selected Modal profile, Apps, owned/account containers and Volumes using `modal-runtime`. A historical Kaggle session is not a Modal allocation gate unless a shared quota/resource dependency is explicitly demonstrated. For Kaggle runs, follow the Kaggle procedure in `platform-portability.md` (and use `kaggle-runtime` only if installed) and independently verify Kaggle Active Events.
2. Confirm no Modal T4 containers or other owned Modal T4 work remain before a Modal allocation. Do not add another lifecycle implementation to this repository.
3. On the actual Kaggle runtime, verify one Tesla T4 (SM75 / compute capability 7.5), driver/CUDA, Python 3.12.3, Torch 2.14.0+cu130, vLLM 0.34.0, pinned Triton-Turing import, `profiler_config` support, and `AsyncLLM.start_profile/stop_profile`. Check `ncu --version` and `ncu --query-metrics`; do not assume counter permissions or metric availability.
4. Freeze source/config/input hashes before starting. One worker and one T4 only; no code changes while the worker is active.

## Diagnostic protocol

- Reuse Phase20's Hy-MT3 W8A8 model and exact revisions, original `TRITON_ATTN`, `tensor_parallel_size=1`, `max_num_seqs=256`, `max_num_batched_tokens=8192`, `gpu_memory_utilization=0.60`, prefix cache off, deterministic sampling and the same multilingual dev input hash.
- Load the model once. Run 120 seconds of continuous saturation warmup, then two contiguous 60-second uninstrumented A/A windows. Require A/A TPS and requests/s spread <=2%, 20-second bin spread <=5%, boundary-token imbalance <=2%, valid telemetry coverage, and no sampled thermal slowdown or hardware power-brake flags. Record SW Power Cap as a covariate, not a veto. This one-card diagnostic does not establish dual-T4 throughput.
- Capture a separate, bounded diagnostic trace (24 scheduler iterations initially). Do not use profiled throughput as the baseline or as an optimization result. Keep scheduler/runner annotation and trace output bounded; no per-request disk writes.
- Collect kernel names/counts, duration distributions, CUDA API/launch gaps, graph/eager mode, logical/padded batch shapes, scheduler phase, and GPU telemetry. Report cumulative kernel duration separately from GPU active-time union; overlapping kernels must not be double-counted as wall time.
- Rank hotspots by measured trace evidence. Compute an Amdahl upper bound only from defensible exclusive/critical-path time; if overlap or attribution prevents this, mark the bound unknown.
- For the top one or two kernels, use only NCU metrics actually listed and accessible on the selected T4. If counters are unavailable, report shape-derived FLOP/byte estimates as estimates, not measured DRAM bandwidth or occupancy. Do not force clocks or provider power limits.
- A candidate is eligible only if its defensible end-to-end upper bound can plausibly exceed the 2% gain gate. Then select one smallest follow-up experiment; do not run a generic tile or fusion sweep.

## Closeout

Persist raw trace, scheduler annotations, telemetry, source/config/input hashes, hardware fingerprint, parser output, A/A windows, counter availability, limitations and decision. Stop the exact Kaggle session, independently verify Active Events=0 and accelerator quota reservation=0, and verify Modal account-wide containers remain empty. No production defaults change from M12-00.
