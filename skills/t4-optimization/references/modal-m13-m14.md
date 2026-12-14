# Modal M13–M14: cuBLAS discriminator and parallel composite/candidate tracks

Evidence: `runs/M13-20261214-02/SUMMARY.md`, `runs/M14-20261214-03..07/`.
All runs: bounded ephemeral Apps, CPU preflight first, release verified,
account containers empty. Parallel replication: each lane runs the full
matrix on its own card; medians across lanes cancel card/clock variance.

## M13 discriminator (4 T4 lanes, 15 shapes x 3 variants)

- Question: is cuBLAS INT8 at exact real shapes also stuck near the
  CUTLASS trace-derived 32.86 TOPS? Answer: no, for large M.
- TN layout (activations row-major MxK, weights row-major NxK; the real
  engine's physical layout), algo99, FLOP-weighted aggregate median
  **48.08 TOPS** vs CUTLASS 32.86 (1.46x) on discriminator shapes.
- **M cliff**: M=8192 shapes 47.5–50.5 TOPS (1.46–1.48x CUTLASS);
  M=4714/692 only ~16 TOPS, CUTLASS ~2x faster there. cuBLAS dispatch
  needs large-tile-divisible M; CUTLASS handles arbitrary M.
- NN layout ~17 TOPS everywhere (status=15 at M=4714): layout decides
  dispatch. TN algo99 == TN default algorithm.
- cuBLAS needs an explicit workspace at large shapes: without
  `cublasSetWorkspace` (128 MiB used) the first shape fails status=15
  (NOT_SUPPORTED). Record this before debugging layouts.
- Decode small-M cuBLAS is weak too (M=32: 10.3, M=8: 1.0, M=1: 0.38
  TOPS); it is not a decode answer.

## M14 track A: cuBLAS + scaling epilogue composite (winner)

Same output semantics as the engine: fp16 row-major, per-row activation
scale x per-column weight scale.

- v1 epilogue (column blocks, stride-n fp16 writes) cost as much as the
  GEMM itself; composite only beat CUTLASS at K=6144.
- v2 smem-tiled transpose epilogue (64x16 tile, coalesced both sides,
  half2 stores) cut epilogue time ~3x. Sequential composite at M=8192:
  **36.6–46.3 TOPS, 1.10–1.34x CUTLASS trace** across the four shapes
  (replicated in M14-05 and M14-07).
- N-chunk dual-stream pipelining gave no gain: the epilogue is
  DRAM-bandwidth-bound and competes with the GEMM; smaller GEMM chunks
  also dispatch worse. Keep sequential.
- Composite still loses at M=4714/692 (cuBLAS cliff). Dispatch rule:
  large tile-divisible M -> cuBLAS composite; other M -> CUTLASS.
- Remaining epilogue headroom: int32 read + fp16 write traffic is
  ~164 GB/s effective vs 320 GB/s peak; bigger tiles / int4 loads may
  help, but the composite already wins without it.

## M14 track B: small-tile WMMA GEMM candidate (not competitive yet)

- WMMA m16n16k16 s8->s32, smem staging, fused scaling epilogue.
  Tiles 32x64/64x64/128x64/64x128; registers 69–90/thread (vs CUTLASS
  254), zero spills.
- v1 (BK32, single buffer): 15–19 TOPS. v2 (BK64, double buffer, smem
  padding): best 128x64 at **23.7 TOPS**, still 0.74x CUTLASS.
- Lesson: low registers/high occupancy alone do not win; the WMMA
  smem-load path (bank conflicts, staging, sync) is the limiter.
  Occupancy was necessary evidence, not a sufficient design.
- CUTLASS library config sweep attempt corrected by M15 CPU probe:
  the M14 failure was a missing `-fPIC` for the shared library plus
  invalid tile/warp combos, not the layout. At 128x64/warp64x32/
  stages2, four of eight layout combos instantiate in v3.5.1,
  including RowMajor A / ColumnMajor B / RowMajor C. A config sweep
  must compile-probe each (tile, warp, stages) combo in preflight
  and keep only instantiating ones.

## Rules carried forward

- Pre-register the decision rule and thresholds in intent before GPU.
- One unsupported variant/shape records an error row and the lane
  continues; never let one dispatch failure kill a parallel matrix.
- CPU preflight compiles the cubin and reports ptxas registers/SASS
  before any GPU allocation; it caught three compile errors at zero
  GPU cost in M14.
- Compare composite paths at identical output semantics; GEMM-only
  numbers overstate the win by the epilogue traffic.

## M15–M16 correction: the real M distribution

- CUTLASS config sweep (M15): best 64x256 s2 at 0.96–1.09x trace;
  small tiles worse. The library's SM75 s8 ceiling is near the
  engine's current 128x128.
- Engine A/B/A (M16) with large-M dispatch was a null result because
  the composite path was never called: a shape census of 366k
  `cutlass_scaled_mm` calls shows **95.8% of GEMM FLOPs at
  M=513–1024** (typical M~600, 493 distinct values); M=8192 is 1.4%.
  Trace-derived large-M shapes came from profiled finite-batch
  prefill chunks, not continuous hot state.
- The optimization target is therefore arbitrary-M ~600 INT8 GEMM,
  where cuBLAS cliffs and CUTLASS runs ~32 TOPS. Verify the shape
  census in the real workload before designing dispatch rules.

## M17 arbitrary-M hunt

- cuBLAS TN is fast only when M%32==0 (41-49 TOPS at M~600);
  arbitrary M cliffs to 16-18. Only 4.4% of real FLOPs align.
- Padding M up to 64 restores the composite: 32-44 TOPS at
  real arbitrary-M shapes.
- CUTLASS 128x128 + separate tiled epilogue wins outright:
  36.6-46.0 TOPS, ~1.12x the engine fused path (32.86).
  Fused TreeVisitor epilogue appears to cost ~12%.
- Split-K CUTLASS: correct after beta=1 + zeroed C, but
  1.2 TOPS. Dead. Predicated WMMA: 20-26 TOPS. Dead.
