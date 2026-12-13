# M12-20261213-00 — CPU preflight; blocked before GPU

## Result

**Status: BLOCKED — no GPU allocated**

The Phase20 source archive was recovered from the latest 129-cell AgentDock ML Lab notebook using AST literal extraction only. The recovered 28,081-byte ZIP matches the recorded SHA-256 `b8f75ad6701690484b179a4e091348c9dec3be0197d082485a8a40305a23f322`, and its 15-member manifest was verified.

The six Phase20 evidence ZIPs were not recovered. The notebook's audit cell writes them under `/tmp/agentdock-phase20` and does not copy them into `/kaggle/working`; the current Kaggle output download contains only `agentdock-ml-lab.log`. The notebook metadata is CPU-only (`enable_gpu=false`), and its last two cells explicitly verify zero visible GPU devices.

## Profiler readiness

Recovered the previous Phase14 vLLM Torch Profiler implementation from notebook cells 99 and 103. It uses the same vLLM 0.34.0 version as Phase20, the built-in `profiler_config`, bounded `start_profile/stop_profile`, scheduler/runner/CUDAGraph annotations, and conservative CUDA launch-correlation analysis. The extracted source hashes were checked and its observer/analyzer tests passed 23/23.

Additional CPU validation:

- Phase20 logic tests: 5/5.
- Phase20 telemetry parser self-test: pass.
- T4 repository tests: 26/26.
- T4 Skill script tests: 32/32.
- Python compilation: pass.
- Total CPU checks: 87 passed, 0 failed.

## Resource and access status

- Kaggle CLI reports notebook status `COMPLETE`.
- Kaggle accelerator quota reports 0 seconds used and 0 seconds reserved.
- Kaggle Official MCP notebook/session read and output calls are denied by current permissions.
- PC1 browser attachment fails with `CDP_AMBIGUOUS` (two discovered endpoints; explicit CDP URL required); PC2 AgentDock node is offline.
- Modal account-wide container list is empty; M11's App was historically verified stopped.
- Active Events=0 has not been independently observed in this execution.

## Decision

Do not allocate a new T4 yet. The missing Phase20 evidence ZIPs and unverified Active Events state must be reconciled first. Once browser/session access is restored, use `PROFILE-PROTOCOL.md` to run the bounded one-T4 diagnostic. No model default, kernel or production configuration was changed.


## Superseded backend gate correction (2026-12-14)

The original M12-00 design incorrectly treated the historical Kaggle Phase20 Active Events check as a prerequisite for starting a Modal App. That was a cross-backend gating error. M12-05 subsequently ran on Modal after checking Modal's own profile, Apps, account-wide containers and Volumes. The Kaggle release check applies only before further Kaggle allocations; it is not a Modal gate unless a shared quota/resource dependency is proven. See `skills/modal-runtime` and `skills/t4-optimization/references/platform-portability.md`.
