# M10-01: CPU preflight passed, GPU dispatch blocked

Independent dense CPU references: 12 cases generated. CUDA 12.4 nvcc compiled all SM75 kernels and cuobjdump found 144 HMMA / 6 LDSM mnemonics in the CUBIN. No spills reported for the WMMA variants.

After CPU preflight the App remained ephemeral, with no running containers observed in two independent lists. No GPU output returned; exact App stopped explicitly. The four RemoteError entries are consequences of cancellation, not kernel correctness failures. Large reference payload upload/dispatch is a suspected (not proven) bottleneck; next run transfers only reference executable and hashes, reconstructing reference in the worker with SHA-256 verification. No GPU performance claim. App stopped and both container lists empty. Estimated resource budget $0.05149; actual billing unknown.
