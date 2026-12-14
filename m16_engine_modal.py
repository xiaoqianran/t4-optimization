"""M16 engine A/B/A: CUTLASS vs cuBLAS-composite dispatch, one T4 session."""
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal

RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
# Reused only sequentially: run_modal.sh takes a global lock, verifies this
# name is absent before launch, and deletes the Volume after SHA-checked readback.
VOLUME_NAME = os.getenv("T4_M12_VOLUME_NAME", "t4-m16-run")

app = modal.App("t4-optimization-m16-engine-ab")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("curl", "ca-certificates", "gnupg")
    .run_commands(
        "set -eu; apt-get update; "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-nsight-compute-13-0 cuda-nsight-systems-13-0; "
        "rm -rf /var/lib/apt/lists/*"
    )
    .uv_pip_install(
        "setuptools", "vllm==0.34.0", "transformers==5.22.2",
        "pandas==2.3.3", "pyarrow==23.0.1", "sacrebleu==2.6.0",
        extra_options="--torch-backend=cu130",
    )
    .run_commands(
        "set -eu; mkdir -p /opt/t4-fork; "
        "curl -fL --retry 1 --max-time 180 -sS "
        "https://github.com/nlzy/triton-turing/releases/download/turing-v3.8.0/"
        "triton-3.8.0-cp312-cp312-manylinux_2_34_x86_64.whl "
        "-o /tmp/triton-turing.whl; "
        "echo '7a5e742bf61e4093eb9da8fecc95cf2e7e7691e97fccab3407baeddcf3da6978  /tmp/triton-turing.whl' | sha256sum -c -; "
        "python -c \"import zipfile; zipfile.ZipFile('/tmp/triton-turing.whl').extractall('/opt/t4-fork')\"; "
        "python -c \"from pathlib import Path; [p.chmod(p.stat().st_mode | 0o111) for p in Path('/opt/t4-fork').rglob('*') if p.is_file() and p.name in ('ptxas','ptxas-blackwell')]\""
    )
    .add_local_python_source("sm75_lab", "native_lab", "harness", "lab_config", copy=True)
    .add_local_dir("m12_profile", "/opt/m12_profile", copy=True)
    .add_local_dir("m16_plugin", "/opt/m16_plugin", copy=True)
    .run_commands("python -m pip install --no-deps -e /opt/m12_profile/plugin", "python -m pip install --no-deps -e /opt/m16_plugin")
    .env({"PYTHONPATH": "/opt/t4-fork:/opt:/opt/m12_profile:/opt/m12_profile/phase20:/root"})
)

CPU_RATE = 0.0473 / 3600
MEM_RATE = 0.008 / 3600
T4_RATE = 0.54 / 3600
CPU_PREP_SECONDS = 2100
GPU_MAX_SECONDS = 1500  # bounded 1200s function timeout + 300s startup allowance
ESTIMATED_COST = (
    CPU_PREP_SECONDS * (2 * CPU_RATE + 8 * MEM_RATE)
    + GPU_MAX_SECONDS * (T4_RATE + 4 * CPU_RATE + 16 * MEM_RATE)
    + 0.045  # image-build, temporary-volume and artifact-transfer reserve
)


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_hashes():
    paths = [
        "m12_profile_modal.py", "run_modal.sh", "record_run.py", "analyze_m12.py", "lab_config.py", "harness.py",
        "sm75_lab.py", "native_lab.py",
        "m12_profile/runner.py", "m12_profile/metrics.py",
        "m12_profile/phase20/prepare19.py", "m12_profile/phase20/hot20.py",
        "m12_profile/phase20/queue19.py", "m12_profile/phase20/metrics19.py",
        "m12_profile/phase20/phase8/telemetry.py",
        "m12_profile/plugin/pyproject.toml",
        "m12_profile/plugin/sm75_phase14_diag/__init__.py",
        "m12_profile/plugin/sm75_phase14_diag/phase_observer.py", "m12_profile/m16_runner.py", "m16_plugin/t4_cublas_dispatch/__init__.py", "m16_engine_modal.py",
    ]
    return {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


@app.function(
    image=image, cpu=2, memory=8192, min_containers=0, max_containers=1,
    retries=0, single_use_containers=True, scaledown_window=5,
    timeout=1800, startup_timeout=300, volumes={"/data": volume},
)
def preflight_and_prepare(run_id: str):
    result_dir = Path("/data/results") / run_id
    result_dir.mkdir(parents=True, exist_ok=True)
    info = {"run_id": run_id, "gpu_allocated": False}
    try:
        from m12_profile.runner import prepare_assets, file_manifest, atomic_json as write_json, compile_sm75_canary
        import inspect
        import importlib.util
        import shutil
        import torch
        import triton
        import vllm
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        os.environ["PHASE14_DIAG_DIR"] = "/tmp/m12-cpu-preflight"
        os.environ["T4_DISPATCH_FLAG"] = "/tmp/m16-cpu-preflight.flag"
        Path(os.environ["PHASE14_DIAG_DIR"]).mkdir(parents=True, exist_ok=True)
        os.environ["VLLM_PLUGINS"] = ""
        from sm75_phase14_diag import register
        register()
        import vllm._custom_ops as _ops
        assert hasattr(_ops, 'cutlass_scaled_mm')

        vllm_c_spec = None
        vllm_c_spec_error = None
        try:
            spec = importlib.util.find_spec("vllm._C")
            vllm_c_spec = spec.origin if spec else None
        except Exception as e:
            vllm_c_spec_error = f"{type(e).__name__}: {str(e)[:300]}"
        ncu_path = shutil.which("ncu")
        nsys_path = shutil.which("nsys")
        info.update({
            "python": __import__("sys").version.split()[0],
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "vllm": vllm.__version__, "triton": triton.__version__,
            "triton_path": str(Path(triton.__file__).resolve()),
            "torch_arch_flags": torch._C._cuda_getArchFlags(),
            "async_engine_args_profiler_config": "profiler_config" in inspect.signature(AsyncEngineArgs).parameters,
            "async_llm_start_profile": hasattr(AsyncLLM, "start_profile"),
            "async_llm_stop_profile": hasattr(AsyncLLM, "stop_profile"),
            "phase14_plugin_registration": "pass",
            "vllm_C_spec": vllm_c_spec,
            "vllm_C_spec_error": vllm_c_spec_error,
            "vllm_extension_files": [x.name for x in Path(vllm.__file__).parent.rglob("*.so") if "_C" in x.name or "ops" in x.name][:40],
            "ncu_path": ncu_path,
            "nsys_path": nsys_path,
        })
        if vllm.__version__ != "0.34.0" or torch.version.cuda != "13.0":
            raise RuntimeError(f"pinned Modal engine ABI mismatch: {info}")
        if "sm_75" not in (info["torch_arch_flags"] or "").split():
            raise RuntimeError(f"PyTorch wheel lacks SM75: {info}")
        if "/opt/t4-fork/" not in info["triton_path"]:
            raise RuntimeError(f"Triton-Turing fork not imported: {info}")
        if not all(info[k] for k in ("async_engine_args_profiler_config", "async_llm_start_profile", "async_llm_stop_profile")):
            raise RuntimeError(f"vLLM profiler API mismatch: {info}")

        info["sm75_compile"] = compile_sm75_canary()
        info["assets"] = prepare_assets(run_id)
        info["status"] = "cpu_preflight_pass"
        write_json(result_dir / "preflight.json", info)
        write_json(result_dir / "manifest.json", file_manifest(result_dir))
        volume.commit()
        return json.dumps(info, ensure_ascii=False)
    except Exception as e:
        info["status"] = "cpu_preflight_failed"
        info["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        write_json(result_dir / "preflight-error.json", info)
        write_json(result_dir / "manifest.json", file_manifest(result_dir))
        volume.commit()
        raise


@app.function(
    image=image, gpu="T4", cpu=4, memory=16384, min_containers=0,
    max_containers=1, buffer_containers=0, retries=0,
    single_use_containers=True, scaledown_window=5,
    timeout=1200, startup_timeout=300, volumes={"/data": volume},
)
def profile_t4(run_id: str):
    volume.reload()
    os.environ["VLLM_PLUGINS"] = "t4_cublas_dispatch"
    os.environ["PHASE14_DIAG_DIR"] = f"/data/results/{run_id}/diag"
    os.environ["HF_HOME"] = "/data/hf-cache"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from m12_profile.runner import atomic_json, file_manifest
    from m12_profile.m16_runner import run_engine_ab

    out = Path("/data/results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    try:
        result = run_engine_ab(run_id, commit=volume.commit)
        atomic_json(out / "summary.json", result)
        manifest = file_manifest(out)
        manifest.update({"run_id": run_id, "backend": "Modal"})
        atomic_json(out / "manifest.json", manifest)
        volume.commit()
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        atomic_json(out / "gpu-error.json", {"run_id": run_id,
                    "error": f"{type(e).__name__}: {str(e)[:1500]}"})
        manifest = file_manifest(out)
        manifest.update({"run_id": run_id, "backend": "Modal", "partial": True})
        atomic_json(out / "manifest.json", manifest)
        volume.commit()
        raise


@app.local_entrypoint()
def main(run_id: str, budget: float = 0.0):
    from harness import validate_budget
    validate_budget(budget, ESTIMATED_COST)
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("invalid run ID")
    root = Path("runs") / run_id
    root.mkdir(parents=True, exist_ok=False)
    intent = {
        "run_id": run_id, "suite": "m16-engine-ab", "tracks": ["m16_engine"], "backend": "Modal",
        "app_id": app.app_id, "volume_name": VOLUME_NAME,
        "profile": "weizhiqianran", "gpu": "T4", "gpu_count": 1,
        "gpu_timeout_s": 1200, "gpu_startup_timeout_s": 300,
        "cpu_asset_timeout_s": 1800, "cpu_startup_timeout_s": 300,
        "retries": 0, "single_use_containers": True,
        "budget_target": budget if budget > 0 else None,
        "budget_limit_enforced": budget > 0,
        "spending_policy": "budget 0 = no fixed cap by explicit policy; positive budget gates the estimate; bounded one-run resource lifetime",
        "estimated_resource_cost": ESTIMATED_COST,
        "price_basis": {"T4_per_hour": 0.54, "CPU_core_hour": 0.0473, "GiB_hour": 0.008},
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": source_hashes(),
        "model": {"repo": "the-dev-kumar/Hy-MT3-1.8B-INT8", "revision": "3d089364038b5a2e44a053af0666fce15fffa059"},
        "tokenizer": {"repo": "tencent/Hy-MT3-1.8B", "revision": "3e6f986e50bc409f31168973183bf653b236174d"},
        "dataset": {"repo": "yash9439/flores200", "revision": "3c6628a4571f383d029d6e897a89ac953ae756d3", "split": "dev"},
        "note": "One ephemeral Modal T4. Kaggle is historical evidence only; no Kaggle runtime dependency.",
    }
    atomic_json(root / "intent.json", intent)
    try:
        preflight = json.loads(preflight_and_prepare.remote(run_id))
        atomic_json(root / "preflight.json", preflight)
        print("MODAL_CPU_PREFLIGHT_OK", json.dumps(preflight), flush=True)
        result = json.loads(profile_t4.remote(run_id))
        atomic_json(root / "summary.json", result)
        complete = result.get("b_vs_a_tps_ratio") is not None
        rows = [{"status": "pass" if complete else "error",
                 "error": None if complete else "A/B windows missing",
                 "b_vs_a_tps_ratio": result.get("b_vs_a_tps_ratio"),
                 "aa_tps_spread": result.get("aa_tps_spread")}]
        atomic_json(root / "results.json", [{"track": "m16_engine", "rows": rows}])
        print("MODAL_M16_AB_COMPLETE", json.dumps(result), flush=True)
        if not complete:
            raise RuntimeError("A/B windows missing")
    except Exception as e:
        atomic_json(root / "partial.json", [{"track": "m16_engine", "fatal": f"{type(e).__name__}: {str(e)[:1500]}", "rows": []}])
        raise
