# SM75 operator and optimization registry

Single shared decision ledger across backends. This is a catalog of evidence and recoverable source pointers, not a packaged CUDA binary library. The initial candidate families below refer to historical Kaggle experiments; independent Modal screening is indexed separately. No verified Colab qualification. Exact implementations and pinned versions are in evidence.md, compiler.md, profile-guided.md, hot-baseline.md and the recorded phase source archives. Preserve those hashes; do not reimplement a historical candidate under its old ID.

| Candidate family | Current status on historical workload | Source/evidence |
|---|---|---|
| Triton-Turing SM75 MMA / INT8 | Qualified pinned compiler on tested stack; revalidate actual dispatch after environment changes | compiler.md; evidence.md Phase 5 |
| Standard CUTLASS W8A8 GEMM | Adopted control; large-M alternatives did not qualify | evidence.md Phases 10–13; profile-guided.md |
| Standard TRITON_ATTN on audited fork | Adopted control; not the official unpatched compiler | compiler.md; decisions.md |
| RMSNorm / SwiGLU / quantization and paired projection fusion | Experimental standalone successes; combined chain/engine rejected | profile-guided.md; evidence.md Phases 10–13 |
| cuBLAS INT8 / Triton large-M GEMM, interleaved Gate/Up | Rejected for tested workload; no generic resweep | evidence.md Phases 11–13 |
| Graph1024 / cadence2 | Rejected performance candidates, retain default graph/cadence1 | hot-baseline.md; decisions.md |
| AsyncLLM bounded shared admission | Qualified for tested continuous workloads; not an operator, kept as engine acceptance evidence | scheduling.md; hot-baseline.md |
| FlashInfer SM75 | Prior 0.7.3 build failed; investigate exact incompatibility before retry | research-roadmap.md |
| FlashAttention-Turing / SageAttention-Turing | Unqualified research candidates | research-roadmap.md |
| INT4/W4A16, AWQ/GPTQ/Marlin | Model path remains unqualified; CUTLASS/Nunchaku source audit and T4 W4A16/W4A4 mechanism microbench now have full-output evidence. Marlin inspected kernel is Ampere-specific. | modal-m11.md; research-roadmap.md |
| KernelBench / KernelAgent / Helion | Research tooling, not installed or qualified by this record | research-roadmap.md |

## New Modal screening candidates (not engine-qualified)

| Candidate | Status and decision | Evidence |
|---|---|---|
| M08-register-MMA | microbench-pass; native FP16/INT8/INT4 fragments fully checked, 2s hot best 63.702/121.491/244.294; chain gains clock-confounded | modal-m08.md |
| M08-GemmEx-TN | microbench-pass; 1.75–3.40x INT8 compared with NN for tested shapes; M08-02 including naive dynamic copy 1.44–3.13x; actual dispatch still unknown | modal-m08.md |
| M08-bias-relu-scale | microbench-pass; 64 MiB ~2.99x, 1 MiB unstable; no model claim | modal-m08.md |

## Platform qualification index
| Backend | Current evidence | Next gate |
|---|---|---|
| Kaggle | Phase 1–20 historical measurements; dual T4 hot-state baseline and recovery metadata retained | Reconcile live archive/release; use matched baseline for any new run |
| Modal | M07 native memory/GEMM, M08-01/02 78/78 full constructed-output screening (see modal-m07.md, modal-m08.md) | 2s hot MMA and dynamic preparation measured; longer thermal/clock windows and actual library dispatch, real chains/models still unqualified |
| Colab | Provisional platform procedure only; no verified connector or performance | Authorized actual T4 assignment, durable output and termination path, local correctness and timing |

## Register an implementation/result
Use one stable candidate ID per implementation and version. Add a new record only when it helps reproduce or choose an experiment. Store exact code or immutable artifact URI plus SHA-256 outside this compact Skill for large artifacts. Keep failures and fallback paths. Minimum fields:
- candidate ID, operator family, source/revision/hash, baseline ID, backend/run ID, hardware/software fingerprint;
- shapes/dtypes/strides, masks/scales/rounding, input and reference hashes, actual dispatch and graph/eager modes;
- correctness tolerance and result, latency distribution, throughput, variability, energy if available, model/data revision and quality;
- status (proposed, compile-failed, numeric-failed, microbench-pass, engine-pass, rejected, inconclusive), explicit backend/workload scope, evidence archive URI/hash and release receipt.

For a new candidate follow the narrowest applicable gates in SKILL.md. Use `scripts/compile_probe.py` for compiler diagnosis; use existing timing, balance and evaluation helpers where appropriate. Do not report unimplemented ideas as an available operator. Preserve standalone versus full-chain results separately, and never make experimental variants the default without actual model acceptance.

### Modal M09 screening
- M09-bank: stride32 conflict vs stride1 ~20.6x, baseline variation; address-mapping evidence, no counter.
- M09-transpose-pad/xor: full byte permutation; INT8 2048² pad ~4x direct, small M32 not qualified.
- M09-LDSM: exact fragments, conflict layout ~3.39x slower than pad/swizzle; offline SASS validated. See modal-m09.md; no engine default changes.

- M09-TN-pad-chain: microbench-pass with full dynamic copy, 2048³ 2.32x NN / 1.32x previous copy chain, small M32 no adoption; actual cuBLAS dispatch untraced.
- M09-LDSM-MMA: exact SM75 CUBIN hash and full fragment reference; conflict vs compact ~3x, good-layout ranking unqualified. No production attention/GEMM claim.

### Modal M10 candidates
- M10-online-WMMA: numeric-pass, all nine prefill shapes slower than cuBLAS.
- M10-register-MMA: numeric-pass; D64 Q=K2048 1.32x materialized, D96/D128 not qualified; long repeat and actual dispatch open.
- M10-Split32: 16K H8/G2 decode 2.43–2.62x same-card materialized, Split64 marginal; not production KV/engine-qualified. See [modal-m10](modal-m10.md).


## Modal M11 low-bit mechanism candidates (microbench only)

| Candidate | Status and decision | Evidence |
|---|---|---|
| SM75 W4A16 fused dequant + MMA | 24/24 full-output checks; faster only at M16 in tested shapes; materially slower at M64/M256; do not promote | modal-m11.md; runs/M11-20261213-08 and -09 |
| SM75 W4A4 group64 INT4 MMA | 12/12 full-output checks; activation quantization overhead measured; M256 timing noisy; no stable speedup claim | modal-m11.md; runs/M11-20261213-09 |
| Group64 INT4 pack / dequant | 24/24 byte-exact checks; stage timings archived; correctness candidate, not model qualification | modal-m11.md; runs/M11-20261213-09 |
| Rank-32 low-rank compensation | 24/24 full-output checks; simple fused Down path loses at M64/M256; retain as rejected prototype | modal-m11.md; runs/M11-20261213-09 |
