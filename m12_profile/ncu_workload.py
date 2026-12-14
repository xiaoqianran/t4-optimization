"""Deterministic Phase20-shaped workload used only under Nsight Compute."""
import argparse
import asyncio
import gzip
import json
import os
import time
from pathlib import Path


def main(run_id: str):
    os.environ.update({
        "HF_HOME": "/data/hf-cache",
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "TRITON_CACHE_DIR": "/tmp/triton-standard",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-standard",
        "VLLM_CACHE_ROOT": "/tmp/vllm-standard",
        "VLLM_PLUGINS": "",
    })
    import torch
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from hot20 import digest, EXPECTED
    from runner import atomic_json, run_finite

    assets = Path("/data/assets")
    out = Path("/data/results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(assets / "dev-inputs.json.gz", "rt", encoding="utf-8") as f:
        dev = json.load(f)
    if digest(dev) != EXPECTED["dev"]:
        raise RuntimeError("M12-01 workload input hash differs from Phase20")
    rows = dev[:384]
    if len(rows) != 384 or len({x["id"] for x in rows}) != 384:
        raise RuntimeError("M12-01 requires 384 unique fixed Phase20 requests")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("M12-01 workload did not receive exactly one SM75 device")

    engine_args = AsyncEngineArgs(
        model=str(assets / "int8"),
        tokenizer=str(assets / "model"),
        dtype="half",
        tensor_parallel_size=1,
        max_model_len=2048,
        max_num_seqs=256,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.60,
        enable_prefix_caching=False,
        seed=42,
        trust_remote_code=False,
        disable_log_stats=True,
        attention_backend="TRITON_ATTN",
    )
    params = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.05,
        seed=42,
        max_tokens=512,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    engine = None
    started = time.monotonic()
    try:
        engine = AsyncLLM.from_engine_args(engine_args)
        result = asyncio.run(run_finite(engine, params, rows, "m12-01-ncu", 384))
        records = result["records"]
        valid = sum(bool(x.get("valid")) for x in records)
        summary = {
            "status": "pass" if len(records) == 384 and valid == 384 else "invalid",
            "run_id": run_id,
            "model": "the-dev-kumar/Hy-MT3-1.8B-INT8",
            "model_revision": "3d089364038b5a2e44a053af0666fce15fffa059",
            "input_rows": len(rows),
            "input_sha256": EXPECTED["dev"],
            "requests": len(records),
            "valid": valid,
            "invalid": len(records) - valid,
            "unique_ids": len({x["id"] for x in records}),
            "output_tokens": sum(x.get("completion_tokens", 0) for x in records),
            "elapsed_s": round(time.monotonic() - started, 3),
            "ncu_profile_is_not_throughput_baseline": True,
        }
        atomic_json(out / "ncu-workload.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
        if summary["status"] != "pass":
            raise RuntimeError(f"NCU workload correctness failed: {summary}")
    finally:
        if engine is not None:
            engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    main(parser.parse_args().run_id)
