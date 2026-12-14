import modal
app = modal.App("t4-optimization-m16-signature-probe")
image = (modal.Image.from_registry("nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04", add_python="3.12")
    .uv_pip_install("setuptools", "vllm==0.34.0", "transformers==5.22.2", extra_options="--torch-backend=cu130"))

@app.function(image=image, cpu=2, memory=8192, max_containers=1, min_containers=0,
              scaledown_window=5, retries=0, timeout=600, startup_timeout=60,
              single_use_containers=True)
def probe():
    import inspect
    import vllm._custom_ops as ops
    from vllm.model_executor.kernels.linear.scaled_mm import cutlass as kmod
    return {
        "custom_ops_source": inspect.getsource(ops.cutlass_scaled_mm),
        "kernel_module_source": inspect.getsource(kmod)[:9000],
        "gpu_allocated": False,
    }

@app.local_entrypoint()
def main():
    import json
    print(json.dumps(probe.remote(), indent=2))
