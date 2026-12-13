# M11-01 — CPU compile passed; Modal binary argument serialization blocked GPU kernels

- CPU preflight compiled SM75 CUDA 12.4.1 CUBIN and independent C++ reference. SASS static counts: IMMA=2, HMMA=5; ptxas reported no spills in any of the eight kernels. 12 deterministic fixtures generated with exact input/reference hashes.
- Four Modal T4 workers were scheduled, but each failed before any quantization/GEMM kernel with TypeError: memoryview: a bytes-like object is required, not a list. Modal RPC decoded returned binary artifacts as integer lists; the worker attempted to write the reference executable before kernel execution. This is a transport/type contract failure, not an SM75 kernel correctness failure.
- Exact App stopped; owned and account-wide container lists empty. No GPU kernel result. Planned resource estimate $0.07159; actual bill unavailable.
- Fix: normalize CUBIN and reference executable payloads to bytes at both local dispatch and worker boundary; add CPU unit test. Rerun as a new immutable ID; preserve this failed run.
