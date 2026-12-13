# M12-20261213-05 — Modal T4 real-engine profile

**Status: qualified single-T4 A/A and trace captured; no optimization candidate tested.**

- Hardware: Tesla T4, SM75, 40 SMs.
- Stack: CUDA 13.0, Torch 2.14.0+cu130, vLLM 0.34.0, Triton-Turing 3.8.0.
- Exact Phase20 corpus: 21,934 rows, SHA-256 `cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d20181ffb6d435`.
- A1: 2930.37 output tokens/s, 78.57 requests/s.
- A2: 2905.62 output tokens/s, 78.20 requests/s.
- A/A spread: 0.848% TPS and 0.468% requests/s; both windows passed stability and telemetry gates.
- Trace: 12,129 CUDA kernel events; 122/122 Scheduler steps matched Runner batches and executes; 92.59% phase-attributed active-union time.
- SW Power Cap active in all telemetry samples; no thermal or hardware power-brake flags.
- NCU metrics query available; no focused NCU replay yet. Roofline is incomplete.
- Original process exit code 3 retained due the first manifest check missing one late empty diagnostic file. The extra file was separately SHA-256 recorded and reconciled.
- Modal App stopped, owned/account containers empty, temporary Volume deleted.

Full methodology and limitations: [`references/modal-m12.md`](../../skills/t4-optimization/references/modal-m12.md).
