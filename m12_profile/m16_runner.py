"""M16 engine A/B/A: same session, dispatch flag toggled between windows.

Windows: 120s warmup (CUTLASS), A1 60s CUTLASS, B 60s composite
dispatch, A2 60s CUTLASS. One continuous admission stream; toggles are
scheduled on the event loop at window boundaries.
"""
import asyncio
import gzip
import json
import os
import threading
import time
from pathlib import Path

from metrics import spread, window_with_bins, telemetry_window
from runner import (MODEL_REV, INT8_REV, DATA_REV, atomic_json, file_manifest,
                    hardware_fingerprint, run_continuous)


def run_engine_ab(run_id, volume_root="/data", commit=None):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from hot20 import digest, EXPECTED
    from phase8.telemetry import discover, collect, summarize

    root = Path(volume_root)
    assets = root / "assets"
    out = root / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)
    flag = out / "dispatch.active"
    flag.unlink(missing_ok=True)
    os.environ.update({
        "HF_HOME": str(root / "hf-cache"), "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TRITON_CACHE_DIR": "/tmp/triton-standard",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-standard",
        "VLLM_CACHE_ROOT": "/tmp/vllm-standard",
        "T4_DISPATCH_FLAG": str(flag),
        "T4_DISPATCH_STATS": str(out / "dispatch-stats.json"),
    })
    atomic_json(out / "hardware.json", hardware_fingerprint())
    with gzip.open(assets / "dev-inputs.json.gz", "rt", encoding="utf-8") as f:
        dev = json.load(f)
    if digest(dev) != EXPECTED["dev"]:
        raise RuntimeError("dev input hash mismatch")

    fields = discover(dict(os.environ))
    samples, telemetry_errors = [], []
    stop_monitor = threading.Event()

    def monitor():
        while not stop_monitor.is_set():
            try:
                samples.extend(collect(fields, dict(os.environ)))
            except Exception as e:
                telemetry_errors.append(f"{type(e).__name__}: {str(e)[:250]}")
            stop_monitor.wait(0.5)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    engine_args = AsyncEngineArgs(
        model=str(assets / "int8"), tokenizer=str(assets / "model"),
        dtype="half", tensor_parallel_size=1, max_model_len=2048,
        max_num_seqs=256, max_num_batched_tokens=8192,
        gpu_memory_utilization=0.60, enable_prefix_caching=False, seed=42,
        trust_remote_code=False, disable_log_stats=True,
        attention_backend="TRITON_ATTN",
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    params = SamplingParams(temperature=0.0, repetition_penalty=1.05, seed=42,
                            max_tokens=512,
                            output_kind=RequestOutputKind.FINAL_ONLY)

    async def execute():
        async def toggle(delay, on):
            await asyncio.sleep(delay)
            if on:
                flag.touch()
            else:
                flag.unlink(missing_ok=True)
            print(f"DISPATCH_FLAG {'ON' if on else 'OFF'}", flush=True)

        toggles = [asyncio.create_task(toggle(180, True)),
                   asyncio.create_task(toggle(240, False))]
        run = await run_continuous(engine, params, dev, 300, "m16-ab", 384)
        for t in toggles:
            t.cancel()
        return run

    run = asyncio.run(execute())
    stop_monitor.set()
    monitor_thread.join(timeout=8)
    records, admissions, start = run["records"], run["admissions"], run["start"]
    windows = {}
    for name, lo, hi in (("warmup", 0, 120), ("A1", 120, 180),
                         ("B", 180, 240), ("A2", 240, 300)):
        w = window_with_bins(records, admissions, lo, hi)
        w["telemetry"] = telemetry_window(samples, start, lo, hi, summarize)
        windows[name] = w
    a_tps = (windows["A1"]["tps"] + windows["A2"]["tps"]) / 2
    result = {
        "windows": windows,
        "aa_tps_spread": spread([windows["A1"]["tps"], windows["A2"]["tps"]]),
        "b_vs_a_tps_ratio": windows["B"]["tps"] / a_tps if a_tps else None,
        "b_vs_a_sps_ratio": windows["B"]["sps"] / (
            (windows["A1"]["sps"] + windows["A2"]["sps"]) / 2),
        "invalid": {k: v["invalid"] for k, v in windows.items()},
        "telemetry_errors": telemetry_errors,
        "total_executions": len(records),
        "unique_dev_ids": len({r["id"] for r in records if r.get("valid")}),
        "model_revision": MODEL_REV, "int8_revision": INT8_REV,
        "dataset_revision": DATA_REV,
    }
    atomic_json(out / "ab.json", result)
    atomic_json(out / "manifest.json", file_manifest(out))
    if commit:
        commit()
    return result
