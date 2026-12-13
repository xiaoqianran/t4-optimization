# M12-20261213-02 — Modal image assembly failure (no GPU)

- Backend: Modal `weizhiqianran`.
- App: `ap-DW7qSq4AJYSxDIrPFmqX7x`.
- Positive progress: CUDA 13.0.1 base built; Nsight Compute 13.0.3 and Nsight Systems 2025.3.2 packages installed; vLLM 0.34.0 and Torch 2.14.0+cu130 installed; pinned Triton-Turing wheel SHA-256 verified.
- Failure: Modal rejected a subsequent `run_commands` layer because `add_local_python_source(copy=False)` had already introduced local source files.
- GPU allocation: **none**. The CPU preflight function and T4 function were never dispatched.
- Corrective action: use `copy=True` for all local source additions before the plugin installation build step, and retain `/root` in `PYTHONPATH` for Modal-local Python modules.
- Closeout: App stopped; owned/account-wide containers empty; temporary Volume deleted.
- No performance result is claimed.
