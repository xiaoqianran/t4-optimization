# M12-20261213-03 — Modal runtime environment propagation failure (no GPU)

- App: `ap-ootmuoN0h8GtscX9eVuUe8`.
- CUDA 13.0.1 + Nsight Compute/Systems + Torch 2.14.0+cu130 + vLLM 0.34.0 + Triton-Turing image built successfully. The Phase14 plugin editable install also succeeded.
- Failure: Modal's remote function module import did not receive the local shell `T4_M12_VOLUME_NAME` environment value; the module-level validation raised before CPU preflight. This was a control-plane configuration error, not a GPU failure.
- GPU allocation: **none**. Only CPU function containers attempted module hydration; the T4 function was never invoked.
- Corrective action: use a fixed temporary Volume name (`t4-m12-run`) with the existing global run lock, verify the name is absent before each run, and delete it after readback. No concurrent M12 runs are permitted.
- Closeout: App stopped; account containers empty; temporary Volume deleted.
- No performance result is claimed.
