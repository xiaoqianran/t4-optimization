# Continuation checkpoint and decision ledger

> 2026-12-14 起续接入口改为仓库根目录 `ledger.md`；本文件保留历史决策细节，其 M12 前沿描述已被账本取代。

## Historical Kaggle checkpoint (2026-12-12 UTC)
- Read [hot-baseline.md](hot-baseline.md) for exact Phase18–20 evidence, source hashes, protocol, and unresolved archive/release. Phase20 Notebook v27 saved with outputs; three continuous periods independently audited (128307 valid executions); remote archives created, CNB raw transfer and release not yet confirmed. Session381870151 still connected at last check, model workers exited, 0 MiB both cards. Before a new **Kaggle** allocation, reconcile the existing Kaggle-owned session and complete archive/release using `kaggle-runtime`; check live state, never treat this historical checkpoint as release proof. This Kaggle checkpoint does not block independent Modal work.
- **Stable baseline:** A 5292.10 output t/s in 120s, A/A spread 0.56%. Independent 300s held-out A 5297.6767 t/s, 1589303 tokens, 42029 completions, all 24288 unique devtest IDs, five 60s blocks spread 1.44%, target6000=false. Completion-credit with replay, not unique production throughput.
- **Historical peak:** Phase19 A0 6439.85, A1 6078.03, same multilingual source recipe, 60s each; repeatability failed (5.78%). Do not compare these peak results with Phase20 as strict A/B. Phase8 5800.07 historical 60s retained, original raw summary missing. Phase18 5622.88 on repeated en/zh not matched; clock gate failed. Phase20 resolves stability, not throughput target.
- **Prefill cadence2:** B 5286.35 t/s, -0.11% aggregate vs A; paired +0.658%/-0.871%; no adoption. 1408 matched quality IDs exact token agreement 98.9347%. Keep cadence1. Do not rerun without new measured mechanism.

## Default versus experimental paths
| Area | Decision | Evidence / revisit condition |
|---|---|---|
| Compiler | Pinned audited Triton-Turing, isolated cache | Phase 5 restored actual SM75 MMA; revalidate after dependency or model change. |
| Engine | Standard W8A8 model replica/card, original TRITON_ATTN, 256 active sequences, token budget 8192, memory .60, prefix off | Phase20 qualified A: preserve actual Phase8 defaults, resolved async=true, cadence1, scheduled/active limits None, max seqs256, budget8192; keep default graph behavior (historical 512/256). Use no experimental QKV/SwiGLU plugin by default. Original Attention here means standard launch path on the pinned fork, not the official compiler. |
| Finite workload | Equal one-shot for similar cards | Weighted +0.95% did not pass; coarse dynamic -25.02%. Revisit only for sustained imbalance or new workload. |
| Continuous arrivals | AsyncLLM; 384 in-flight/card starting window; shared admission qualified for continuous multilingual saturation | Phase 7 shared max tail -88.78%, throughput +0.059%; Phase 8 hot 384 vs 192 +4.89%. |
| Custom GEMM | CUTLASS baseline | Phase 11 real M8192 gate/up CUTLASS beat tested cuBLAS and Triton; old M256 QKV coverage not observed in four diagnostic windows. Phase 13 paired GEMM failed. No more sweeps without new evidence. |
| Fusion | Research only; default off | Phase 10 combined candidate 0.997x; Phase 12 24/24 standalone and 0/24 complete-chain qualified. Phase 13 no new candidate beat Phase 12 gates. Retain as research only. |
| Mixed Graph | Keep prefill cap 512, decode 256 | G actual coverage improved by ~75 points but failed per-card throughput/energy/variation gates. Not causal proof of slower graphs; re-open only with new evidence. |
| Terminal overlap | Keep async=true | Phase 14 extra scheduled decode rows 997/card equal task counts in aggregate, ~1.51% of all rows. Not per-request proof or GPU time fraction. S sync ablation only; no EOS prediction. |
| Power / measurement | Optimize tokens/J at unchanged provider cap; qualify hot-state repeatability | Phase 8 sampled SW Power Cap. Phase 16 temperatures/clocks diverged and within-config spread 8.58/10.01%. Phase 17 independent warmup gates did not prevent end-state drift. Phase20 qualified contiguous windows and 300s holdout at ~5298 t/s; clock variation is a covariate, not standalone gate. |

| Prefill cadence2 | Tested; do not adopt | Phase20 A 5292.10 vs B 5286.35 t/s, both paired gains <2%; retain cadence1. No reason to repeat without fresh evidence. |

## Next research: Modal trace attribution (historical; superseded by ledger.md)
Read [research-roadmap.md](research-roadmap.md) and [modal-m12.md](modal-m12.md). M12-00 has a qualified single-T4 A/A and a real Torch Profiler trace. Next, finish conservative launch-correlation and phase attribution, validate Nsight Compute access on the trace-selected kernels, then nominate only one evidence-backed candidate. Do not rerun the same A/A or repeat image-build/debug work. Targeted Turing Kernel Lab remains a proposed research system, not yet qualified. INT4/W4A16 and SM75-compatible attention backends are separate research axes; do not sweep or assume speedups. KernelBench/KernelAgent are a proposed reusable research system, not installed or qualified. Use pinned source review, CPU compile gates, small real shape microbench, full-model same-session qualification, and only then 300s held-out. Never launch GPU solely to update Skill or to prove a repeated negative result. Preserve successful and unsuccessful candidates in registry. No project-wide global optimum claim.

## Decision report for every subsequent experiment
Record phase / source and config hashes / model and data revisions / baseline and changed variable / workload and unique ID policy / observed results and variability / quality and failures / estimated or measured energy / actual dispatch and telemetry / decision (adopt, reject, inconclusive, blocked) / next smallest justified experiment / backend, notebook version or Modal run IDs, and verified release evidence. Keep proposed experiments and measured outcomes separate. Update evidence and this ledger only with verified findings; preserve previous results as history rather than silently replacing them.

## Cross-platform policy
Kaggle evidence is preserved unchanged. Modal M12-05 has independently qualified one real single-T4 engine profile and same-card A/A repeatability; it has not yet qualified a custom operator or production optimization. Colab remains unqualified. Keep T4-specific platform help alongside shared operator evidence; `modal-runtime` handles Modal lifecycle; Kaggle lifecycle remains documented in `platform-portability.md` unless `kaggle-runtime` is installed on the selected host. Use [platform-portability.md](platform-portability.md) and [operator-registry.md](operator-registry.md) to choose the smallest experiment. Preserve a separate baseline for each hardware/software fingerprint and workload; do not pool or extrapolate single- and dual-card rates.

## Modal continuation (2026-12-13)
M07 and M08 native screening are closed with release evidence in the private t4-optimization repository. See [M08](modal-m08.md) and [M07](modal-m07.md); use canonical repository ROADMAP and upstream analysis. M08 TN layout and fusion gains are scoped to constructed inputs; no Kaggle engine default changes.

M08-02 closed: 4 lanes, 30/30 full output checks, ~98/93/94% nominal register-MMA peaks after 2s warmup, dynamic TN copy cost included. All containers released; next focus M09 memory mechanisms and actual kernel dispatch, not further blind MMA sweeps.

M09-01 closed, 4 T4 lanes, 72 full-output rows; see [modal-m09](modal-m09.md). Native bank, transpose, LDSM mechanism results preserved; integrate real chains before claiming gains.

M09-02 closed with 34 complete rows; M09 total 106/106, exact loaded LDSM/HMMA CUBIN and dynamic transpose chain validated. Next M10 naive vs tiled online softmax; retain bounded runner, no blind sweeps.

M10-01/02/03 closed: 142 full-output rows across two successful four-T4 runs. Register MMA D64 2048 scoped win; D96/D128 slower than cuBLAS; 16K decode Split32 directionally replicated 2.43–2.62x. See [modal-m10](modal-m10.md). Next M11 low-bit GEMM, actual dispatch and chain costs.


## Modal M11 low-bit GEMM (2026-12-13)

M11 source audit, CPU compile and final four-lane T4 microbench are documented in [modal-m11.md](modal-m11.md). The final batch has 84/84 full-output checks across W4A16, W4A4, group64 packing/dequantization and rank-32 low-rank compensation. The App was stopped and account-wide containers were empty. The first seven attempts were inefficient RPC/schema/debug iterations; M11-08 qualified the W4A16 single lane; M11-09 ran four independent lanes concurrently. Its raw results are complete; the original entrypoint exit code 1 was caused by a gate requiring sampled_correct even for byte-exact packing rows. Preserve the original exit code and classify the closeout as results_complete_entrypoint_error.

Decision: no production/model default changes. Keep cuBLAS W4A16 baseline; fused W4A16 is only promising at the smallest tested shape and loses at larger shapes. W4A4 is numerically valid but no stable speedup claim (M256 timing spread 122.93%). The simple fused low-rank path loses at M64/M256. Next research must start with a complete CPU-only preflight and four-lane immutable batch; do not repeat passing shapes.


## Modal M12 profile (2026-12-14)

- `M12-20261213-01`–`04` are preserved as setup/control-plane failures, not performance measurements: duplicate CUDA apt keyring; Modal local-source layer ordering; local environment variable not propagated to remote module import; and remote RPC return deserialization attempted to import remote-only Torch on CNB. The exact causes and corrective changes are recorded in each run folder.
- `M12-20261213-05` is the first successful Modal real-engine single-T4 profile. Actual device: Tesla T4, SM75, 40 SMs, 15,651,373,056 bytes memory. Runtime: Torch 2.14.0+cu130, CUDA 13.0, vLLM 0.34.0, Triton-Turing 3.8.0; Nsight Compute 2025.3.1 and Nsight Systems 2025.3.2.
- Phase20 exact sustained corpus hash matched (21,934 rows). 120s hot warmup then contiguous 60s A1/A2. A1 2930.37 output tokens/s / 78.57 requests/s; A2 2905.62 / 78.20. A/A spreads: 0.848% TPS, 0.468% requests/s. Both windows passed 20s-bin, boundary-token and telemetry coverage gates; no thermal or hardware power-brake flags. SW Power Cap was active in all samples; mean power ~66.5 W and mean temperature ~77.3 C. This is a qualified single-card A/A baseline, not a dual-card comparison or optimization gain.
- Torch Profiler produced 12,129 kernel events. Phase14 diagnostics reconciled 122 nonempty Scheduler steps with 122 Runner batches and 122 executes; no duplicates or rejected records. 92.59% of kernel active-union time had certified phase attribution; the remainder is explicitly `unattributed`. NCU CLI and metrics query were available, but no per-kernel NCU replay was completed; measured DRAM bandwidth/occupancy and a complete Roofline are still pending.
- Modal App `ap-OqUptqtbWUNWQP8TsjzMhd` was stopped; owned and account-wide container lists are empty. Temporary Volume `t4-m12-run` was deleted after archive recovery. The original entrypoint returned exit code 3 because its first manifest check missed a late empty diagnostic sink file; that file was separately hashed and reconciled. The durable closeout should preserve the original exit code while recording the later independently verified release state.
- Next step: finalize one canonical local archive manifest after analysis, review the 12,129-event trace and the `unattributed` portion, then run short NCU replays only for trace-selected top kernels. Do not allocate another T4 until this CPU analysis is complete.
