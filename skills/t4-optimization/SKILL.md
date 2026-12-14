---
name: t4-optimization
description: Use when researching, implementing, profiling, benchmarking, or validating NVIDIA T4 / SM75 CUDA kernels, low-bit quantization, attention, GEMM, or Modal/Kaggle T4 experiments for the Hy-MT3 W8A8 engine. For generic Modal lifecycle also use modal-runtime. Not for unrelated GPU architectures.
---

# T4 Optimization — SM75 Kernel Lab

Continuation entry: repo root `ledger.md`. Evidence: `runs/INDEX.md`
and `references/`. Do not re-derive state from old references.

## Execution rules

- Wall-clock to reliable evidence beats GPU spend. Owner authorized
  efficient spend; budget=0 disables the cost gate (estimate still
  recorded). Bound timeouts/containers; never leave resources running.
- Parallelize independent tracks across single-use T4 lanes in one
  ephemeral App (up to 10). A/B comparisons sequential on one card;
  replicate the full matrix per lane and take lane medians.
- Freeze code/fixtures before GPU. No edits during a batch; fixes get
  a new run ID. Failed runs are evidence, never overwritten.
- CPU preflight gates the batch: imports, tests, nvcc sm_75 compile,
  ptxas registers/spills, SASS instruction check, fixture hashes,
  RPC round-trip. Binary payloads over RPC are base64 + SHA-256.
- One row-validity contract (`harness.valid_row`); no ad-hoc gates.
  One unsupported variant records an error row; the lane continues.
- After a run: stop the exact App, verify owned + account containers
  empty, archive results, commit/push. Release is verified, not assumed.
- Pre-register decision rules/thresholds in intent before GPU.

## Measurement rules

- Verify the real shape census in the workload before designing
  dispatch. Trace shapes from profiled finite batches mislead:
  continuous hot state is 95.8% M=513–1024 (typical ~600).
- Compare at identical output semantics (fp16, row×col scales).
  GEMM-only numbers overstate wins by epilogue traffic.
- Same-card A/B/A windows for engine claims; A/A spread ≤2% to
  qualify. Dynamic clocks on Modal; NCU replay time is not throughput.
- Microbench win ≠ engine win. Engine acceptance needs same-session
  A/B, zero invalid, chrF++ non-inferiority (≥ −0.3) before adoption.
- Stop on correctness/quality failure or reproducible gain <2%.

## Current facts (2026-12-14)

- Engine: Hy-MT3-1.8B W8A8 vLLM, CUTLASS INT8 GEMM ~32.9 TOPS,
  254 regs/thread, 25% occupancy, DRAM ~1/3 peak. Kaggle hot
  baseline 5298 t/s; Modal single T4 A/A 2930/2906 t/s.
- cuBLAS TN INT8: 48.1 TOPS at M=8192, cliffs to ~16 at M≤4714.
  Needs explicit workspace (128 MiB) or status=15. NN layout ~17.
- cuBLAS + smem-tiled scaling epilogue: 1.10–1.34× CUTLASS at
  M=8192, but that is ~1.6% of real FLOPs. Naive epilogue erases
  the win; stream pipelining does not help (DRAM-bound).
- Small-tile WMMA candidate: best 23.7 TOPS. Low registers/high
  occupancy are not sufficient; smem-load path limits.
- CUTLASS library sweep: best 64x256 at 0.96–1.09× current;
  current 128x128 near SM75 s8 ceiling. Shared-lib builds need
  `-fPIC`; compile-probe each (tile, warp, stages) in preflight.
- Target now: arbitrary-M ≈600 INT8 GEMM. See
  `references/modal-m13-m14.md` for M13–M16 evidence.

## Engine integration notes

- Patch point: `vllm._custom_ops.cutlass_scaled_mm(a, b, scale_a,
  scale_b, out_dtype, bias) -> out`; b is KxN column-major.
  a may be 3D; flatten and restore shape.
- vLLM fullgraph compile rejects graph breaks: dispatch through
  `torch.library.custom_op` + fake impl, not compiler.disable.
- Historical defaults: seqs=256, budget=8192, memory=.60, prefix
  cache off, TRITON_ATTN, 384 in-flight/card. Cadence2 and
  graph1024 failed qualification; do not rerun without new evidence.
- Phase10–13 fusion/GEMM sweeps failed in full model despite
  isolated wins. Attribution before implementation.

## NCU notes

- Modal T4: `--clock-control none --pipeline-boost-state dynamic`;
  clock locking is denied. Record dynamic clocks.
- Raw CSV: `ncu --import report.ncu-rep --page raw --csv`;
  `--print-metric-name` is invalid on the raw page.
- NCU exit 0 ≠ pass: require non-empty report, intended kernels,
  successful import, complete workload. Percent-of-peak counters
  can disagree with trace-derived TOPS; trust the join.
