"""One-card Modal T4 hot-state baseline and bounded vLLM profiler capture."""
import asyncio
import gzip
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metrics import spread, window_with_bins, telemetry_window

MODEL_ID = "tencent/Hy-MT3-1.8B"
MODEL_REV = "3e6f986e50bc409f31168973183bf653b236174d"
INT8_ID = "the-dev-kumar/Hy-MT3-1.8B-INT8"
INT8_REV = "3d089364038b5a2e44a053af0666fce15fffa059"
DATA_ID = "yash9439/flores200"
DATA_REV = "3c6628a4571f383d029d6e897a89ac953ae756d3"
TRITON_WHEEL_SHA256 = "7a5e742bf61e4093eb9da8fecc95cf2e7e7691e97fccab3407baeddcf3da6978"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_manifest(root):
    root = Path(root)
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"):
        rows.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                     "sha256": sha256_file(path)})
    return {"files": rows, "file_count": len(rows), "total_bytes": sum(x["bytes"] for x in rows)}


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_assets(run_id, root="/data/assets"):
    """Download the exact Phase20 model/data revisions and freeze its input hash on CPU."""
    from huggingface_hub import snapshot_download, hf_hub_download
    from prepare19 import prepare
    from hot20 import digest, EXPECTED, dumpgz

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "model").mkdir(exist_ok=True)
    (root / "int8").mkdir(exist_ok=True)
    (root / "dataset").mkdir(exist_ok=True)
    os.environ.update({"HF_HOME": "/data/hf-cache", "HF_HUB_DISABLE_TELEMETRY": "1"})

    def model():
        return snapshot_download(MODEL_ID, revision=MODEL_REV, local_dir=str(root / "model"),
                                 allow_patterns=["*.json", "*.jinja", "*.txt"], max_workers=4)

    def int8():
        return snapshot_download(INT8_ID, revision=INT8_REV, local_dir=str(root / "int8"),
                                 allow_patterns=["*.json", "*.safetensors", "*.jinja", "LICENSE*", "recipe.yaml", "README.md"],
                                 max_workers=4)

    def dataset():
        return hf_hub_download(DATA_ID, filename="dev.parquet", repo_type="dataset",
                               revision=DATA_REV, local_dir=str(root / "dataset"))

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fn) for fn in (model, int8, dataset)]
        downloaded = [f.result() for f in futures]

    _, warm, dev = prepare(root, "dev")
    actual = digest(dev)
    if actual != EXPECTED["dev"]:
        raise RuntimeError(f"Phase20 dev input hash mismatch: {actual}")
    dumpgz(root / "dev-inputs.json.gz", dev)
    warm_hashes = {"warm0": digest(warm[0]), "warm1": digest(warm[1])}
    for name in ("warm0", "warm1"):
        if warm_hashes[name] != EXPECTED[name]:
            raise RuntimeError(f"Phase20 {name} input hash mismatch: {warm_hashes[name]}")

    manifest = file_manifest(root)
    manifest.update({
        "run_id": run_id,
        "model": {"repo": MODEL_ID, "revision": MODEL_REV},
        "int8": {"repo": INT8_ID, "revision": INT8_REV},
        "dataset": {"repo": DATA_ID, "revision": DATA_REV, "split": "dev"},
        "dev_rows": len(dev), "dev_sha256": actual, "warm_hashes": warm_hashes,
        "download_paths": [str(x) for x in downloaded],
        "prepare_seconds": time.monotonic() - t0,
    })
    atomic_json(root / "manifest.json", manifest)
    return {k: manifest[k] for k in ("file_count", "total_bytes", "dev_rows", "dev_sha256", "warm_hashes", "prepare_seconds")}


def nvidia_query(args, timeout=10):
    p = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr or p.stdout)
    return p.stdout.strip()


def compile_sm75_canary(workdir="/tmp/m12-sm75-canary"):
    """Compile a known SM75 HMMA PTX path on CPU before allocating a T4."""
    import sys
    from sm75_lab import mma_ptx
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    ptx = root / "m12-sm75-mma.ptx"
    cubin = root / "m12-sm75-mma.cubin"
    ptx.write_text(mma_ptx("fp16", 4), encoding="utf-8")
    p = subprocess.run(["ptxas", "-arch=sm_75", "-v", str(ptx), "-o", str(cubin)],
                       capture_output=True, text=True, timeout=60)
    if p.returncode:
        raise RuntimeError(f"ptxas SM75 canary failed: {p.stderr[-3000:]}" )
    sass = subprocess.run(["cuobjdump", "--dump-sass", str(cubin)],
                          capture_output=True, text=True, timeout=30)
    if sass.returncode:
        raise RuntimeError(f"cuobjdump failed: {sass.stderr[-2000:]}" )
    hmma = sum(1 for line in sass.stdout.splitlines() if "HMMA" in line)
    if hmma < 1:
        raise RuntimeError("SM75 canary did not emit HMMA SASS")
    return {"ptx_sha256": sha256_file(ptx), "cubin_sha256": sha256_file(cubin),
            "ptxas_stderr": p.stderr[-3000:], "hmma_sass_lines": hmma,
            "ptxas_version": subprocess.run(["ptxas", "--version"], capture_output=True,
                                              text=True, timeout=10, check=True).stdout.strip(),
            "cuobjdump_version": subprocess.run(["cuobjdump", "--version"], capture_output=True,
                                                  text=True, timeout=10, check=True).stdout.strip()}


def hardware_fingerprint():
    import torch
    import vllm
    import triton
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    info = {
        "gpu_count": torch.cuda.device_count(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "vllm": vllm.__version__, "triton": triton.__version__,
        "triton_path": str(Path(triton.__file__).resolve()),
        "torch_arch_flags": torch._C._cuda_getArchFlags(),
        "profiler_config_supported": "profiler_config" in __import__("inspect").signature(AsyncEngineArgs).parameters,
        "async_start_profile": hasattr(AsyncLLM, "start_profile"),
        "async_stop_profile": hasattr(AsyncLLM, "stop_profile"),
        "nvidia_smi": nvidia_query(["--query-gpu=index,uuid,name,memory.total,driver_version,power.limit", "--format=csv,noheader"]),
    }
    props = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        props.append({"index": i, "name": torch.cuda.get_device_name(i),
                      "capability": list(torch.cuda.get_device_capability(i)),
                      "memory_bytes": p.total_memory, "multi_processor_count": p.multi_processor_count})
    info["devices"] = props
    info["ncu_path"] = shutil.which("ncu")
    info["nsys_path"] = shutil.which("nsys")
    for key, exe in (("ncu", info["ncu_path"]), ("nsys", info["nsys_path"])):
        if exe:
            try:
                p = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=20)
                info[f"{key}_version"] = (p.stdout + p.stderr).strip()[:2000]
                info[f"{key}_version_exit_code"] = p.returncode
            except Exception as e:
                info[f"{key}_version_error"] = f"{type(e).__name__}: {e}"
    if info["ncu_path"]:
        try:
            p = subprocess.run([info["ncu_path"], "--query-metrics"], capture_output=True,
                               text=True, timeout=30)
            info["ncu_query_exit_code"] = p.returncode
            info["ncu_metrics_excerpt"] = (p.stdout + p.stderr)[:16000]
        except Exception as e:
            info["ncu_query_error"] = f"{type(e).__name__}: {e}"
    else:
        info["ncu_query_exit_code"] = None
        info["ncu_metrics_excerpt"] = None
    if info["gpu_count"] != 1 or not props or props[0]["name"].lower().find("t4") < 0 or props[0]["capability"] != [7, 5]:
        raise RuntimeError(f"Modal did not assign exactly one SM75 Tesla T4: {info}")
    if info["torch_cuda"] != "13.0" or not info["profiler_config_supported"] or not info["async_start_profile"] or not info["async_stop_profile"]:
        raise RuntimeError(f"CUDA/vLLM profiler ABI mismatch: {info}")
    if "sm_75" not in (info["torch_arch_flags"] or "").split():
        raise RuntimeError(f"PyTorch wheel lacks sm_75 support: {info['torch_arch_flags']}")
    if "/opt/t4-fork/" not in info["triton_path"]:
        raise RuntimeError(f"Triton-Turing fork was not imported: {info['triton_path']}")
    return info


async def infer_one(engine, params, row, execution_id, cycle, admitted, start):
    final = None
    try:
        async for out in engine.generate(prompt={"prompt_token_ids": row["prompt_ids"]},
                                         sampling_params=params, request_id=execution_id):
            if out.finished:
                final = out
        if final is None:
            raise RuntimeError("missing final RequestOutput")
        if list(final.prompt_token_ids) != row["prompt_ids"]:
            raise RuntimeError("prompt token IDs changed in engine")
        choice = final.outputs[0]
        token_ids = list(choice.token_ids)
        text = choice.text.strip()
        finish = choice.finish_reason
        return {
            "execution_id": execution_id, "id": row["id"], "src": row["src"], "dst": row["dst"],
            "translation": text, "reference": row["reference"], "token_ids": token_ids,
            "completion_tokens": len(token_ids), "finish_reason": finish,
            "valid": bool(text and token_ids and finish == "stop"),
            "gpu": 0, "cycle": cycle, "admitted": admitted,
            "completed": time.monotonic() - start,
        }
    except Exception as e:
        return {
            "execution_id": execution_id, "id": row["id"], "src": row["src"], "dst": row["dst"],
            "translation": "", "reference": row["reference"], "token_ids": [],
            "completion_tokens": 0, "finish_reason": "error", "valid": False,
            "error": f"{type(e).__name__}: {str(e)[:300]}",
            "gpu": 0, "cycle": cycle, "admitted": admitted,
            "completed": time.monotonic() - start,
        }


async def run_continuous(engine, params, rows, seconds, label, max_inflight=384):
    assert rows and len({r["id"] for r in rows}) == len(rows)
    start = time.monotonic()
    deadline = start + seconds
    iterator = iter(rows)
    cycle = 0
    sequence = 0
    pending = {}
    admissions = []
    records = []

    def next_row():
        nonlocal iterator, cycle
        try:
            return next(iterator)
        except StopIteration:
            cycle += 1
            iterator = iter(rows)
            return next(iterator)

    def refill():
        nonlocal sequence
        while len(pending) < max_inflight and time.monotonic() < deadline:
            row = next_row()
            sequence += 1
            execution_id = f"{label}-{sequence}"
            admitted = time.monotonic() - start
            meta = {"execution_id": execution_id, "id": row["id"], "gpu": 0,
                    "admitted": admitted, "cycle": cycle}
            admissions.append(meta)
            task = asyncio.create_task(infer_one(engine, params, row, execution_id, cycle, admitted, start))
            pending[task] = meta

    refill()
    while pending:
        done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            pending.pop(task)
            records.append(task.result())
        refill()
    elapsed = time.monotonic() - start
    assert len(admissions) == len(records)
    assert len({x["execution_id"] for x in records}) == len(records)
    return {"start": start, "seconds": seconds, "elapsed": elapsed,
            "records": records, "admissions": admissions,
            "late": sum(r["completed"] >= seconds for r in records),
            "cycles": cycle, "max_inflight": max_inflight}


async def run_finite(engine, params, rows, label, max_inflight=384):
    assert rows and len({r["id"] for r in rows}) == len(rows)
    start = time.monotonic()
    iterator = iter(rows)
    pending = {}
    admissions = []
    records = []
    sequence = 0

    def refill():
        nonlocal sequence
        while len(pending) < max_inflight:
            row = next(iterator, None)
            if row is None:
                break
            sequence += 1
            execution_id = f"{label}-{sequence}"
            admitted = time.monotonic() - start
            admissions.append({"execution_id": execution_id, "id": row["id"], "gpu": 0, "admitted": admitted})
            task = asyncio.create_task(infer_one(engine, params, row, execution_id, 0, admitted, start))
            pending[task] = execution_id

    refill()
    while pending:
        done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            pending.pop(task)
            records.append(task.result())
        refill()
    assert len(records) == len(rows) == len(admissions)
    assert len({r["id"] for r in records}) == len(rows)
    return {"start": start, "seconds": time.monotonic() - start,
            "records": records, "admissions": admissions}


def baseline_report(run, samples, telemetry_errors, summarize_fn):
    records, admissions, start = run["records"], run["admissions"], run["start"]
    warm = window_with_bins(records, admissions, 0, 120)
    a1 = window_with_bins(records, admissions, 120, 180)
    a2 = window_with_bins(records, admissions, 180, 240)
    a1["telemetry"] = telemetry_window(samples, start, 120, 180, summarize_fn)
    a2["telemetry"] = telemetry_window(samples, start, 180, 240, summarize_fn)
    a1["telemetry_errors"] = telemetry_errors
    a2["telemetry_errors"] = telemetry_errors
    reasons = []
    if a1["invalid"] or a2["invalid"]:
        reasons.append("invalid completions")
    if spread([a1["tps"], a2["tps"]]) > 0.02:
        reasons.append("A/A tokens/s spread >2%")
    if spread([a1["sps"], a2["sps"]]) > 0.02:
        reasons.append("A/A requests/s spread >2%")
    for name, item in (("A1", a1), ("A2", a2)):
        if item["bin_tps_spread"] > 0.05 or item["bin_sps_spread"] > 0.05:
            reasons.append(f"{name} 20s bin spread >5%")
        if item["boundary_token_fraction"] > 0.02:
            reasons.append(f"{name} boundary-token imbalance >2%")
        if not item["telemetry"]["coverage_valid"]:
            reasons.append(f"{name} telemetry coverage invalid")
        if item["telemetry"]["thermal_flags"]:
            reasons.append(f"{name} thermal/power-brake flags")
    if telemetry_errors:
        reasons.append("telemetry collection errors")
    if a1["telemetry"]["reason_visibility"] != "available" or a2["telemetry"]["reason_visibility"] != "available":
        reasons.append("thermal/power-brake reason fields unavailable")
    for item in (a1, a2):
        energy = item["telemetry"]["summary"].get("estimated_energy_j")
        item["estimated_tokens_per_joule"] = item["tokens"] / energy if energy and energy > 0 else None
    return {
        "warmup": warm,
        "A1": a1,
        "A2": a2,
        "aa_tps_spread": spread([a1["tps"], a2["tps"]]),
        "aa_sps_spread": spread([a1["sps"], a2["sps"]]),
        "qualified": not reasons,
        "reasons": reasons,
        "elapsed_including_drain_s": run["elapsed"],
        "late_completions_after_240s": run["late"],
        "unique_dev_ids": len({r["id"] for r in records if r.get("valid")}),
        "total_executions": len(records),
        "cycles": run["cycles"],
        "max_inflight": run["max_inflight"],
    }


def run_profile(run_id, volume_root="/data", duration_s=240, commit=None):
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from hot20 import digest, EXPECTED, dumpgz
    from phase8.telemetry import discover, collect, summarize

    root = Path(volume_root)
    assets = root / "assets"
    out = root / "results" / run_id
    trace_dir = out / "trace"
    diag_dir = out / "diag"
    trace_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update({"HF_HOME": str(root / "hf-cache"), "HF_HUB_OFFLINE": "1",
                       "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
                       "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "TRITON_CACHE_DIR": "/tmp/triton-standard",
                       "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-standard", "VLLM_CACHE_ROOT": "/tmp/vllm-standard"})
    env = dict(os.environ)
    hardware = hardware_fingerprint()
    atomic_json(out / "hardware.json", hardware)
    shutil.copy2(assets / "manifest.json", out / "assets-manifest.json")
    data_path = assets / "dev-inputs.json.gz"
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        dev = json.load(f)
    if digest(dev) != EXPECTED["dev"]:
        raise RuntimeError("GPU worker input hash does not match the pinned Phase20 dev corpus")
    atomic_json(out / "input.json", {"rows": len(dev), "sha256": EXPECTED["dev"],
                                     "model_revision": MODEL_REV, "int8_revision": INT8_REV,
                                     "dataset_revision": DATA_REV})
    atomic_json(out / "manifest.json", file_manifest(out))
    if commit:
        commit()

    fields = discover(env)
    samples, telemetry_errors = [], []
    stop_monitor = threading.Event()

    def monitor():
        while not stop_monitor.is_set():
            try:
                samples.extend(collect(fields, env))
            except Exception as e:
                telemetry_errors.append(f"{type(e).__name__}: {str(e)[:250]}")
            stop_monitor.wait(0.5)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    engine = None
    profile_result = None
    try:
        engine_args = AsyncEngineArgs(
            model=str(assets / "int8"), tokenizer=str(assets / "model"), dtype="half",
            tensor_parallel_size=1, max_model_len=2048, max_num_seqs=256,
            max_num_batched_tokens=8192, gpu_memory_utilization=0.60,
            enable_prefix_caching=False, seed=42, trust_remote_code=False,
            disable_log_stats=True, attention_backend="TRITON_ATTN",
            profiler_config={"profiler": "torch", "torch_profiler_dir": str(trace_dir),
                             "torch_profiler_with_stack": False, "torch_profiler_record_shapes": True,
                             "torch_profiler_use_gzip": True, "ignore_frontend": True},
        )
        engine = AsyncLLM.from_engine_args(engine_args)
        params = SamplingParams(temperature=0.0, repetition_penalty=1.05, seed=42,
                                max_tokens=512, output_kind=RequestOutputKind.FINAL_ONLY)

        async def execute_windows_and_profile():
            # One uninterrupted 120s hot warmup followed by two contiguous 60s A/A windows.
            baseline_run = await run_continuous(engine, params, dev, duration_s, "m12-baseline", 384)

            # Separate diagnostic trace; profiled throughput is never mixed into A/A timing.
            flag = diag_dir / "diag.active"
            flag.touch()
            profile_rows = dev[:384]
            profile_started = time.monotonic()
            try:
                await engine.start_profile(profile_prefix="m12", delay_iterations=0, max_iterations=24)
                profiled = await run_finite(engine, params, profile_rows, "m12-profile", 384)
            finally:
                try:
                    await engine.stop_profile()
                finally:
                    flag.unlink(missing_ok=True)
            return baseline_run, profiled, time.monotonic() - profile_started

        baseline, profile_result, profile_seconds = asyncio.run(execute_windows_and_profile())
        stop_monitor.set()
        monitor_thread.join(timeout=8)
        dumpgz(out / "baseline-ledger.json.gz", baseline["records"])
        dumpgz(out / "baseline-admissions.json.gz", baseline["admissions"])
        dumpgz(out / "profile-ledger.json.gz", profile_result["records"])
        baseline_result = baseline_report(baseline, samples, telemetry_errors, summarize)
        atomic_json(out / "baseline.json", baseline_result)
        atomic_json(out / "manifest.json", file_manifest(out))
        if commit:
            commit()
        atomic_json(out / "profile.json", {
            "profile_seconds": profile_seconds,
            "requested_scheduler_iterations": 24,
            "requests": len(profile_result["records"]),
            "valid": sum(r["valid"] for r in profile_result["records"]),
            "invalid": sum(not r["valid"] for r in profile_result["records"]),
            "profile_throughput_is_not_baseline": True,
        })
        if any(not r["valid"] for r in profile_result["records"]):
            raise RuntimeError("diagnostic workload contains invalid or truncated completions")
        atomic_json(out / "manifest.json", file_manifest(out))
        if commit:
            commit()
    finally:
        if engine is not None:
            engine.shutdown()
        stop_monitor.set()
        monitor_thread.join(timeout=8)
        atomic_json(out / "telemetry-errors.json", telemetry_errors)
        dumpgz(out / "telemetry.json.gz", samples)
        # The engine core exits here; worker atexit handlers flush bounded diagnostic sinks.
        time.sleep(1)

    trace_files = sorted(str(p.relative_to(out)) for p in trace_dir.rglob("*") if p.is_file())
    diag_files = sorted(str(p.relative_to(out)) for p in diag_dir.rglob("*") if p.is_file() and p.name != "diag.active")
    if not trace_files:
        raise RuntimeError("Torch Profiler produced no trace files")
    if not diag_files:
        raise RuntimeError("Phase14 scheduler/runner diagnostic produced no event files")
    result = {
        "status": "profile_complete",
        "backend": "Modal",
        "gpu": hardware["devices"][0],
        "baseline_qualified": baseline_result["qualified"],
        "baseline_reasons": baseline_result["reasons"],
        "A1_tps": baseline_result["A1"]["tps"],
        "A2_tps": baseline_result["A2"]["tps"],
        "A1_sps": baseline_result["A1"]["sps"],
        "A2_sps": baseline_result["A2"]["sps"],
        "trace_files": trace_files,
        "diag_files": diag_files,
        "ncu_available": bool(hardware["ncu_path"]),
        "raw_evidence_path": str(out),
    }
    atomic_json(out / "summary.json", result)
    manifest = file_manifest(out)
    manifest.update({"run_id": run_id, "backend": "Modal", "gpu": hardware["devices"][0]})
    atomic_json(out / "manifest.json", manifest)
    return result
