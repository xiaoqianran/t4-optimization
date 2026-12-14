"""CPU probe: locate vLLM cutlass_scaled_mm call sites and signature."""
import modal

app = modal.App("t4-optimization-m16-callsite-probe")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04", add_python="3.12")
    .uv_pip_install("setuptools", "vllm==0.34.0", "transformers==5.22.2",
                    extra_options="--torch-backend=cu130")
)


@app.function(image=image, cpu=2, memory=8192, max_containers=1,
              min_containers=0, scaledown_window=5, retries=0, timeout=600,
              startup_timeout=60, single_use_containers=True)
def probe():
    import subprocess
    import sysconfig
    from pathlib import Path

    site = Path(sysconfig.get_paths()["purelib"])
    out = subprocess.run(
        ["grep", "-rn", "cutlass_scaled_mm", str(site / "vllm"),
         "--include=*.py"], capture_output=True, text=True, timeout=120)
    hits = [line.replace(str(site) + "/", "")[:300]
            for line in out.stdout.splitlines()[:60]]
    import torch
    ops = [name for name in dir(torch.ops._C) if "scaled_mm" in name]
    return {"hits": hits, "torch_ops": ops, "gpu_allocated": False}


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(probe.remote(), indent=2))
