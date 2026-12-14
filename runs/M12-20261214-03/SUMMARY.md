# M12-20261214-03 — trace-selected Modal T4 NCU replay (offline import completed)

**Final status: `ncu_profile_complete_postprocessed`; both NCU targets captured and the raw report was successfully imported offline. The original Modal entrypoint exit code 1 is preserved because its first import used an unsupported option; no optimization candidate has been tested.**

## 1. Outcome

| Item | Value |
|---|---|
| App ID | `ap-nDACdY0B4LPZG4UFlHa1vA` |
| GPU | Tesla T4, SM 7.5, 40 SM, 15,651,373,056 bytes |
| NCU | 2025.3.1.0 (build 36398880) |
| `ncu --clock-control` | `none` (Modal denies GPU clock locking) |
| `ncu` exit code | 0 |
| `ncu-report.ncu-rep` | 5,564,619 bytes, sha256 `b32e1562f45d6fea4cc89258c4dabff8c033ac26d6c8121a74e9f9937b928df7` |
| Kernels profiled | 2 (see §3) |
| Workload | 384/384 requests valid, 384 unique IDs, 14,611 output tokens, 475.854 s |
| Release | App stopped; owned and account-wide containers empty; temporary Volume deleted; `release_verified=true` |
| Cost | estimated 0.481467 USD; actual bill unknown |

The original Modal entrypoint exit code 1 is retained as historical evidence. It came from the fail-closed gate after the first raw CSV import used an unsupported option. The 5.56 MB NCU report itself was complete; an offline CPU-only import with the supported raw-page command succeeded, producing the 50,096-byte CSV and two-kernel analysis. The final postprocessed result is complete; the original closeout receipt is not overwritten.

## 2. Original import failure and offline recovery

Two import paths were attempted against the same 5.5 MB report:

- `ncu-raw.csv`: **79 bytes**, import exit code 1 — empty CSV. This is the failure that
  tripped the entrypoint gate and set `ncu_profile_partial`.
- `ncu-raw-postprocessed.csv`: **50,096 bytes**, import exit code 0, 663 columns, 3 rows
  (name row, unit row, 2 kernel rows). This is the usable extraction.

The report was produced and archived before the import defect, so the hardware data is
intact; only the wrapper's success criterion and the first import invocation were wrong.
The rest of the artifacts (`ncu-stdout.txt`, `ncu-stderr.txt`, `ncu-metrics-query.txt`,
`hardware.json`, `preflight.json`, `manifest.json`) are archived under `modal-artifacts/`.

## 3. Structural facts about the profiled kernels

Both kernels are CUTLASS SM75 INT8 Tensor-Core GEMMs (`OpMultiplyAddSaturate`, `imma`,
`gemm::GemmShape<8,8,16>` warp shape, `TreeVisitor2x` fused scaling epilogue).

| | Mixed variant | Decode variant |
|---|---|---|
| Threadblock tile | 128×128×64 | 128×128×128 |
| Grid × block | 1024 × 128 | 32 × 256 |
| Duration (replay) | 4.695 ms | 0.2326 ms |
| Registers/thread | 254 (256 allocated) | 253 (255 allocated) |
| Local spilling | 0 requests | 0 requests |
| Shared memory/block | 32.768 KB | 65.536 KB |
| Occupancy limit | 2 blocks (regs **and** smem) | 1 block (smem) |
| Active warps | 25.89 % | 30.49 % |
| Waves/SM | 12.80 | **0.80** |
| DRAM | 103.85 GB/s | 120.57 GB/s |
| L2 throughput | 41.69 % | 26.88 % |
| GPC clock during replay | 795.0 MHz | 585.0 MHz |

Structural observations (not full-model bottleneck conclusions):

1. Mixed uses 254 registers/thread and 32 KiB shared memory/CTA; both resource limits cap it at 2 blocks/SM (25% theoretical occupancy, 8 of 32 warps), with zero spill requests.
2. Decode uses 253 registers/thread and 64 KiB shared memory/CTA; it is limited to 1 block/SM (25% theoretical occupancy). Its 32-CTA grid is smaller than the T4's 40 SMs, leaving 8 SMs without a CTA in this launch.
3. DRAM throughput and SM/IMMA percent-of-peak values are recorded as raw counters only. Because clocks were dynamic and the percentages conflict with independently trace-derived TOPS, they do not establish whether the kernel is compute-, memory-, or instruction-limited.

**Counter caveat.** `gpc__cycles_elapsed` during replay is 795 MHz (mixed) and 585 MHz
(decode) against a 1590 MHz device maximum. With `clock-control=none` the replay ran at
50 % / 37 % of boost. Absolute replay latencies therefore must not be compared with the
M12-05 hot-state baseline. In addition, the SpeedOfLight SM-throughput percentage (63.06 %)
is inconsistent by more than 2× with shape-derived math throughput for the same kernel, so
percentage-of-peak counters are recorded but not used for any inference below.

## 4. Trace-derived throughput: exact shapes, no percentage counters

Shapes are not guessed. `_C::cutlass_scaled_mm` `Input Dims` are joined through
`External id` to the kernel events, giving exact `M`, `K`, `N` per invocation. Throughput is
then `2·M·N·K / duration`, which uses only two independently recorded quantities.

| M | K | N | Calls | Mean µs | GFLOP/call | TOPS |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 2048 | 12288 | 32 | 12413.24 | 412.317 | 33.22 |
| 4714 | 2048 | 12288 | 32 | 7271.65 | 237.263 | 32.63 |
| 8192 | 6144 | 2048 | 32 | 5974.09 | 206.158 | 34.51 |
| 4714 | 6144 | 2048 | 32 | 3606.36 | 118.632 | 32.90 |
| 8192 | 2048 | 3072 | 32 | 3183.94 | 103.079 | 32.37 |
| 8192 | 2048 | 2048 | 32 | 2136.08 | 68.719 | 32.17 |
| 4714 | 2048 | 3072 | 32 | 1911.80 | 59.316 | 31.03 |
| 4714 | 2048 | 2048 | 32 | 1272.95 | 39.544 | 31.06 |
| 692 | 2048 | 12288 | 32 | 1003.07 | 34.83 | 34.72 |
| 692 | 6144 | 2048 | 32 | 640.16 | 17.415 | 27.20 |
| 692 | 2048 | 3072 | 32 | 288.55 | 8.707 | 30.18 |
| 692 | 2048 | 2048 | 32 | 213.80 | 5.805 | 27.15 |

Aggregate over the 384 shape-matched invocations: **41.977 TFLOP in 1.2773 s = 32.86 TOPS**.

These 384 calls and their TOPS values come from the separate M12-05 sustained 384-outstanding trace, joined by CPU-op External id and exact Input Dims. They are not the NCU replay's finite dev[:384] workload and must not be combined with its replay durations or counter percentages as if they were measured under identical launch conditions.

- 12/12 configurations fall inside **27.15 – 34.72 TOPS**. Efficiency is flat in M, N and K;
  there is no shape-specific cliff, so the limiter is systemic, not one bad tiling choice.
- Largest single contributor: FFN up-projection `8192×2048×12288`, 397.2 ms cumulative
  (20.4 % of all CUTLASS time, 14.9 % of all kernel time) at 33.22 TOPS.
- These invocations cover 1,277,301.9 µs = **65.75 %** of the 1,942,586.5 µs attributed to
  all CUTLASS kernels by name, and 47.92 % of the 2,665,573.7 µs of all kernel time.
  The remaining 665,284.6 µs of CUTLASS time has no `_C::cutlass_scaled_mm` correlation and
  is left unmatched rather than assigned by kernel name.
- Reference points from this repository on the same hardware class: cuBLAS INT8 47.44 TOPS
  and register-resident INT8 MMA 121.49 TOPS (M08-02). The model path runs at 27 % of the
  register-resident ceiling.

## 5. What this does and does not establish

Established:

- The dominant cost in the real engine is INT8 CUTLASS GEMM: 72.9 % of kernel time by name,
  65.75 % of that matched to exact shapes.
- Its achieved throughput is ~32.9 TOPS on every real shape, flat across M/N/K.
- The selected kernels have high register/shared-memory footprints and zero observed spill requests; Decode's 32-CTA grid underfills the 40-SM GPU. These are concrete structural observations, not proof of the model-wide bottleneck.
- The decode variant under-fills the GPU by construction (`waves=0.80`, 32 blocks < 40 SMs).

Not established:

- No candidate was implemented or timed. No claim that any change improves end-to-end
  throughput.
- The replay ran at 37–50 % of boost clock, so replay latency is not a throughput baseline.
- The exact cause of the flat 32.9 TOPS in the separate M12-05 sustained trace is not proven. Competing explanations remain open: (a) issue/dependency latency in the IMMA path, (b) per-tile prologue/epilogue and StreamK fixup overhead, (c) a CUTLASS configuration ceiling on SM75, or (d) fused `TreeVisitor2x` epilogue overhead. The NCU replay used finite `dev[:384]` inputs and different Mixed launch geometry; its counters must not be treated as a direct measurement of the sustained trace.
- Zero spilling and 254 registers mean the compiler already saturated the register file;
  occupancy cannot be raised without changing the tile shape.

## 6. Next step (one falsifiable experiment)

Hypothesis: replacing the 128×128 tile configuration at the four prefill shapes with an
implementation that raises occupancy from 2 to ≥4 blocks/SM (or a different tile with a
lower accumulator-register footprint) reduces GEMM time by ≥15 % at equal numerics.

Cheap discriminator before writing any kernel: measure cuBLAS INT8 at exactly
`(8192,2048,3072)`, `(8192,2048,2048)`, `(8192,2048,12288)`, `(8192,6144,2048)` and
`(692,2048,2048)` on one T4, with the same input layout, accumulation/output semantics,
matched warmup and clock/thermal sampling. Compare against the trace-derived 32.9 TOPS
shape results only after the measurement regime is matched; do not use NCU replay duration.
If cuBLAS is also ~33 TOPS under the matched regime, a tile rewrite has no demonstrated
advantage and should be deprioritized; this alone does not prove a hardware ceiling. If
cuBLAS is materially faster (for example, near the repository's historical 47+ TOPS
reference under comparable clocks and semantics), the CUTLASS configuration hypothesis
survives and justifies one isolated candidate.

Estimated: one T4, single lane, ≤120 s wall, ~0.13 USD, no new kernel code.

## 7. Evidence files

- `ncu-metrics.json` — structured extraction of §3 and §4 (generated from the archived CSV).
- `ncu-raw-postprocessed.csv` — 50,096-byte counter extraction.
- `ncu-import-postprocessed.json` — import exit 0, `csv_bytes=50096`.
- `ncu-import-stderr.txt`, `ncu-raw.csv` — the failed 79-byte import, preserved.
- `modal-artifacts/M12-20261214-03/ncu-report.ncu-rep` — 5,564,619-byte NCU report.
- `cpu-analysis.json` — M12-05 trace attribution (12,129 kernels, 92.59 % phase-attributed).
- `closeout.json` — `release_verified=true`, `volume_deleted=true`, `actual_billed_cost=null`.
