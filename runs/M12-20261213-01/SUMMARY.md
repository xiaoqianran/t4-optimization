# M12-20261213-01 — Modal image build failure (no GPU)

- Backend: Modal profile `weizhiqianran`.
- App: `ap-14cw9hr6tpmQoZfzQcpZ7Y`.
- Failure: CUDA 13.0.1 base image already contained an NVIDIA CUDA apt source. Installing `cuda-keyring` added a duplicate source with a conflicting `Signed-By`, so the Nsight package install failed.
- GPU allocation: **none**. The image build failed before the CPU preflight function or any T4 function was dispatched.
- Closeout: App stopped; owned and account-wide container lists empty; temporary Volume `t4-m12-m12-20261213-01` deleted.
- Corrective action: reuse the CUDA repository already configured in the base image; do not install a second keyring. Retry as M12-20261213-02.
- No performance result is claimed.
