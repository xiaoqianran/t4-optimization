---
name: modal-runtime
description: Use when preparing, running, inspecting, transferring artifacts from, or releasing Modal Apps and Functions. Covers Modal CLI/SDK lifecycle, image construction, local source packaging, remote environment propagation, RPC serialization, Volumes, bounded GPU execution, and independent resource-release verification. Use this for generic Modal operations; domain Skills such as t4-optimization own workload, hardware, correctness, and benchmark policy.
---

# Modal Runtime

Use this Skill for the Modal control plane and execution lifecycle. Keep model/kernel logic, benchmark methodology, hardware-specific acceptance, and domain decisions in the calling Skill. Do not create a second cloud connector or reimplement generic Modal lifecycle inside a domain repository.

## 1. Establish the actual runtime before acting

1. Inspect the selected host/workspace and the exact managed `modal-runtime` Skill reference. Keep Modal credentials on the host; never print tokens, environment values, cookies, or profile files.
2. Run `modal --version` and `modal profile current`. Confirm the intended authenticated profile and workspace. Do not silently switch profiles.
3. Before allocation inspect `modal app list --json`, `modal container list --json`, and `modal volume list --json`. Identify resources owned by this task and distinguish unrelated resources. Do not stop an unrelated App or delete an unrelated Volume.
4. Check the installed Modal CLI/SDK surface (`modal --help`, relevant subcommand `--help`, and Python `inspect.signature` when needed). Do not assume an API, flag, GPU availability, region, quota, or price from memory. Record the exact SDK/CLI versions and observed availability.
5. A previous run being `COMPLETE`, a local process exiting, or a GPU showing zero memory does not prove Modal resources were released. Use the independent release procedure below.

## 2. Choose a bounded execution shape

For experiments, prefer `modal run` with a short-lived `modal.App` and `@app.function`, not `modal deploy` or a persistent endpoint.

- Separate CPU preparation/preflight from GPU execution where practical. CPU functions must not request a GPU. The GPU function must request the exact accelerator and verify the actual assigned device in-process.
- Bound each function with explicit `timeout` and `startup_timeout`; use `min_containers=0`, `max_containers` equal to the intended concurrency, `buffer_containers=0`, `retries=0`, and `single_use_containers=True` where supported by the installed SDK.
- Use a small `scaledown_window` for short-lived workers. Do not use artificial keepalive, unbounded loops, persistent deployments, or automatic GPU retry loops.
- Parallelize only independent, immutable work. Freeze source, configuration, input fixtures, and hashes before starting a batch. Do not edit code while workers are running. Compare A/B candidates sequentially on the same physical GPU when making causal timing claims; separate GPUs are appropriate only for independent lanes.
- Estimate CPU, GPU, image-build, storage, and transfer costs. Apply the user's current spending authorization: do not invent a tiny cap or repeatedly ask for approval when standing authorization exists. Still bound duration/concurrency and stop all resources. Distinguish estimates from actual billing receipts.

## 3. Build images deterministically

- Choose a base image that matches the pinned Python, CUDA runtime/toolkit, compiler, and framework ABI. Record the actual driver/runtime and verify them in the remote function. Never assume a CUDA devel image has the same driver as the host.
- Inspect the base image before adding package repositories or keyrings. CUDA images may already configure NVIDIA apt sources; adding `cuda-keyring` again can create duplicate `Signed-By` entries and break `apt-get update`. Reuse the configured repository unless inspection proves it is absent or invalid.
- Keep image layers deterministic and ordered. Add/copy all local source (`add_local_dir`, `add_local_python_source`) before later `run_commands`/package-install layers that need those files. Use `copy=True` when later image build steps must see the local source. Do not add local source after a layer that assumes it is present.
- Verify downloaded wheels and source archives by pinned SHA-256 before extraction or installation. Do not treat a successful HTTP response or package install as integrity proof.
- Separate official and experimental compiler caches. Include Python, CUDA, Torch, compiler commit/wheel hash, and SM architecture in cache identity.
- A CPU-only container may not load CUDA extensions such as `vllm._C`; do not treat that alone as proof of a broken GPU ABI. CPU preflight should validate Python imports, signatures, source packaging, and CPU-safe APIs. A bounded real-GPU smoke test must validate CUDA extension loading, device capability, kernel dispatch, and numerical behavior before a long run.

## 4. Package source and pass configuration to remote workers

- Do not rely on shell variables exported by the local `modal run` process being visible in remote containers or at module import time. Pass non-secret configuration through `Image.env(...)`, the supported Function environment API, or explicit serializable function arguments. Verify the values inside the remote function without logging secrets.
- Modal local Python modules may be hydrated into a remote path different from the local checkout. Prefer explicit `add_local_python_source(..., copy=True)` or `add_local_dir(..., copy=True)` and verify imports inside a CPU function. If a local module is loaded from a nonstandard path, explicitly set a tested `PYTHONPATH`; do not assume the local host's `sys.path` is reproduced remotely.
- Treat `modal.Function.remote()` as an RPC serialization boundary. Return JSON-compatible primitives (prefer a JSON string or plain dict/list of primitive values). Do not return framework objects, CUDA tensors, custom classes, exceptions, or Python objects whose deserializer requires packages installed only on the remote worker. For binary payloads use base64 plus byte count and SHA-256; verify after decode.
- Make run IDs, App IDs, Function call IDs, and Volume names explicit and durable. Do not rely only on parsing human-readable logs when the SDK/CLI can return structured identifiers.

## 5. Persist artifacts safely with Modal Volumes

Use a per-run Volume when a worker needs a durable cache or raw artifact handoff. Reuse a fixed Volume name only when runs are serialized by a lock and the preflight proves the Volume is absent; never allow concurrent runs to share a mutable run Volume unintentionally.

1. Write an initial intent record with run ID, App ID (when available), Volume name, source/config/input hashes, pinned dependencies, resource limits, and backend identity.
2. Write checkpoints incrementally. Call `volume.commit()` after a coherent checkpoint, not just at process exit.
3. Close and flush every writer explicitly before writing the final manifest: profilers, event sinks, gzip streams, loggers, asynchronous tasks, and background threads. Do not rely on `atexit` ordering. The manifest must enumerate every artifact that is expected to be archived. If files can appear after manifest creation, either eliminate that lifecycle or record a separately hashed supplemental manifest and mark the archive as incomplete until reconciled.
4. Build a manifest with relative path, byte count, and SHA-256 for every payload file. Commit the manifest last, then commit the Volume.
5. After the App has stopped, retrieve the exact run directory using the installed CLI syntax (for example, `modal volume get --force <volume> <remote-path> <local-destination>` when supported). Verify every listed file's size and SHA-256, verify no unexpected payload files exist, and preserve the retrieval log.
6. Delete the temporary Volume only after successful readback verification. Then list Volumes again and prove the exact temporary Volume is absent. If a manifest is missing, a file hash fails, or a nonempty Volume cannot be reconciled, preserve it for recovery and block the next GPU run. Delete an uncommitted Volume only after proving it is empty.

## 6. Stop and independently verify release

For the exact App created by the current run:

1. Stop it explicitly (`modal app stop -y <app-id>`) after work completes or fails.
2. Inspect `modal app info <app-id> --json`; require terminal `stopped` state.
3. Inspect `modal container list --app-id <app-id> --json`; require an empty owned list.
4. Inspect `modal container list --json`; require account-wide empty state when the task owns the account's experiment resources. If unrelated containers are present, identify ownership and report them; never claim account-wide empty.
5. Verify temporary Volumes separately after artifact readback and deletion.
6. Persist `app-info.json`, owned container list, account-wide container list, Volume list after deletion, stop result, and a machine-readable closeout. `release_verified=true` requires every applicable check, not just process exit or App state.

If the CLI cannot query a resource, report the release state as unknown/unverified. Do not silently skip verification or claim success.

## 7. Failure handling and retries

- Classify failures by phase: image build, CPU startup/preflight, asset download, GPU allocation, GPU startup, execution, serialization/return, artifact commit/readback, and release.
- Preserve failed run IDs and logs. A failed image build or CPU preflight is not GPU performance data. Do not overwrite a failed run with a retry; use a new run ID after committing the fix.
- Retry only the failed independent lane after identifying and correcting the cause. Keep `retries=0` for paid GPU functions unless the calling Skill explicitly defines a safe idempotent retry policy.
- On cancellation or timeout, stop the exact App, inspect owned and account-wide containers, reconcile Volumes, and record partial evidence. Never launch a replacement while the prior App/container/Volume state is unresolved.

## 8. Minimal operational record

Every run should preserve:

- run ID, App ID, Function/call/container IDs when available;
- profile/workspace and CLI/SDK versions (never credentials);
- source commit and source/config/input hashes;
- image base and build-layer/package versions;
- requested and actual GPU type/count, driver/runtime, memory, and hardware fingerprint;
- CPU/GPU startup, execution, and total durations;
- resource seconds and actual billing receipt when available (label estimates separately);
- raw logs/results, manifest, byte counts and SHA-256;
- release evidence for App, owned containers, account-wide containers, and temporary Volumes;
- failure phase and whether any GPU was actually allocated.

## 9. Domain Skill boundary

The calling domain Skill owns the experiment: workload, model, shapes, precision, correctness, dispatch, timing protocol, quality gates, and interpretation. This Skill owns only Modal execution, image/source transport, RPC, persistence, and lifecycle. For NVIDIA T4/SM75 work, read `t4-optimization` as well; do not duplicate its kernel research or benchmark policy here.
