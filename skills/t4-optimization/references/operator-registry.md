# SM75 operator and optimization registry

Single shared decision ledger across backends. This is a catalog of evidence and recoverable source pointers, not a packaged CUDA binary library. All measurements below are historical Kaggle experiments; no independent Modal or Colab qualification yet. Exact implementations and pinned versions are in evidence.md, compiler.md, profile-guided.md, hot-baseline.md and the recorded phase source archives. Preserve those hashes; do not reimplement a historical candidate under its old ID.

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
| INT4/W4A16, AWQ/GPTQ/Marlin | Unqualified for current model; verify actual SM75 kernels and quality | research-roadmap.md |
| KernelBench / KernelAgent / Helion | Research tooling, not installed or qualified by this record | research-roadmap.md |

## Platform qualification index
| Backend | Current evidence | Next gate |
|---|---|---|
| Kaggle | Phase 1–20 historical measurements; dual T4 hot-state baseline and recovery metadata retained | Reconcile live archive/release; use matched baseline for any new run |
| Modal | T4 migration procedure only; no verified performance in this Skill | Authorized actual T4, ABI/dispatch/numerical gate, local A/A and A/B |
| Colab | Provisional platform procedure only; no verified connector or performance | Authorized actual T4 assignment, durable output and termination path, local correctness and timing |

## Register an implementation/result
Use one stable candidate ID per implementation and version. Add a new record only when it helps reproduce or choose an experiment. Store exact code or immutable artifact URI plus SHA-256 outside this compact Skill for large artifacts. Keep failures and fallback paths. Minimum fields:
- candidate ID, operator family, source/revision/hash, baseline ID, backend/run ID, hardware/software fingerprint;
- shapes/dtypes/strides, masks/scales/rounding, input and reference hashes, actual dispatch and graph/eager modes;
- correctness tolerance and result, latency distribution, throughput, variability, energy if available, model/data revision and quality;
- status (proposed, compile-failed, numeric-failed, microbench-pass, engine-pass, rejected, inconclusive), explicit backend/workload scope, evidence archive URI/hash and release receipt.

For a new candidate follow the narrowest applicable gates in SKILL.md. Use `scripts/compile_probe.py` for compiler diagnosis; use existing timing, balance and evaluation helpers where appropriate. Do not report unimplemented ideas as an available operator. Preserve standalone versus full-chain results separately, and never make experimental variants the default without actual model acceptance.
