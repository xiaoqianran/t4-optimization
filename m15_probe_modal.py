"""M15 CPU-only probe: which CUTLASS SM75 s8 layout combos instantiate?

Compiles one config (128x64x64, warp 64x32x64, stages 2) across layout
combinations on CPU. No GPU allocation. Result decides whether a
CUTLASS config sweep is viable and what data layout it would require.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path

import modal

app = modal.App("t4-optimization-m15-cutlass-layout-probe")
image_id = os.getenv("T4_LAB_NATIVE_IMAGE_ID", "im-QufbPbkJiY57ZDfoZ6eG0O")
image = modal.Image.from_id(image_id)

SOURCE = r'''
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <stdint.h>
using Gemm = cutlass::gemm::device::GemmUniversal<
    int8_t, cutlass::layout::LAYOUT_A,
    int8_t, cutlass::layout::LAYOUT_B,
    int32_t, cutlass::layout::LAYOUT_C,
    int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<128, 64, 64>,
    cutlass::gemm::GemmShape<64, 32, 64>,
    cutlass::gemm::GemmShape<8, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<int32_t, 1, int32_t, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2, 16, 16>;
extern "C" int probe(int8_t* a, int8_t* b, int32_t* c, int m, int n, int k,
                     void* ws, size_t ws_bytes, cudaStream_t stream) {
    typename Gemm::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1,
        {1.0f, 0.0f}, a, b, c, c, 0, 0, 0, 0, k, k, n, n);
    Gemm op;
    if (op.get_workspace_size(args) > ws_bytes) return -1;
    auto status = op.initialize(args, ws, stream);
    if (status != cutlass::Status::kSuccess) return int(status);
    return int(op(stream));
}
'''


@app.function(image=image, cpu=4, memory=8192, max_containers=1, min_containers=0,
              scaledown_window=5, retries=0, timeout=1200, startup_timeout=60,
              single_use_containers=True)
def probe():
    import shutil
    import subprocess
    import tarfile
    import tempfile
    import urllib.request

    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("image lacks nvcc")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        url = "https://github.com/NVIDIA/cutlass/archive/refs/tags/v3.5.1.tar.gz"
        tarball = Path(tmp) / "cutlass.tar.gz"
        urllib.request.urlretrieve(url, tarball)
        digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
        with tarfile.open(tarball) as tf:
            tf.extractall(tmp, filter="data")
        include = Path(tmp) / "cutlass-3.5.1" / "include"
        for la, lb, lc in itertools.product(
                ("RowMajor", "ColumnMajor"), repeat=3):
            name = f"A={la} B={lb} C={lc}"
            src = Path(tmp) / "probe.cu"
            src.write_text(SOURCE.replace("LAYOUT_A", la)
                           .replace("LAYOUT_B", lb).replace("LAYOUT_C", lc))
            so = Path(tmp) / "probe.so"
            cmd = [nvcc, "-shared", "-arch=sm_75", "-O3", "-std=c++17", "-Xcompiler", "-fPIC",
                   f"-I{include}", str(src), "-o", str(so)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            results[name] = {
                "compiles": r.returncode == 0,
                "error_tail": "" if r.returncode == 0 else r.stderr[-600:],
            }
            print(name, results[name]["compiles"], flush=True)
    return {"tarball_sha256": digest, "results": results,
            "gpu_allocated": False}


@app.local_entrypoint()
def main():
    result = probe.remote()
    out = Path("runs/M15-cutlass-layout-probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
