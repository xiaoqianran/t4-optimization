# M12-20261213-04 — Modal CPU preflight passed; local result deserialization blocked GPU dispatch

## CPU preflight evidence

- Modal CUDA 13.0.1 image built with Nsight Compute 13.0.3 and Nsight Systems 2025.3.2.
- Torch `2.14.0+cu130`, CUDA `13.0`, vLLM `0.34.0`, Python `3.12.15`.
- Triton-Turing 3.8.0 imported from `/opt/t4-fork/triton/__init__.py`; the pinned wheel SHA-256 was verified during image build.
- Phase14 plugin registration passed; `AsyncEngineArgs.profiler_config`, `AsyncLLM.start_profile` and `stop_profile` were present.
- SM75 CPU compile passed: `ptxas` CUDA 13.0.88; `cuobjdump` CUDA 13.0.85; 64 HMMA SASS lines, 26 registers, zero spill stores/loads.
- Exact Phase20 sustained corpus prepared: 21,934 rows, SHA-256 `cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d20181ffb6d435`; warm0/warm1 hashes also matched. 60 files / 2,086,747,957 bytes of model, tokenizer and data assets prepared in 17.98s.
- `preflight.json` was committed to the Modal Volume and independently SHA-256 verified after download.

## Why no GPU ran

The Modal CPU function completed successfully, but its returned object failed to deserialize on CNB because the local environment does not have the `torch` module. This is a result-transport boundary failure, not a CUDA ABI or model failure. The local entrypoint stopped before calling `profile_t4`; **no T4 was allocated**.

Corrective action: Modal functions now return JSON strings, which are parsed locally. The preflight record also captures `vllm._C` module discovery and Nsight CLI paths.

## Closeout

- App `ap-AEbQBPkcZOPAaSVsypSyqI` stopped.
- Owned and account-wide containers: 0.
- Temporary Volume `t4-m12-run` deleted after manifest and SHA verification.
- `release_verified=true`; no GPU performance result exists.
