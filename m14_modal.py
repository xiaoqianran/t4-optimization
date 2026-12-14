"""M14: two tracks in parallel on 8 T4 lanes.

A (4 lanes): cuBLAS TN INT8 + scaling epilogue composite path.
B (4 lanes): small-tile WMMA INT8 GEMM candidates, fused epilogue.
Same shapes/oracle/output semantics; CPU preflight compiles the cubin
and reports ptxas registers before any GPU allocation.
"""
import base64
import hashlib
import json
import os
import re
from pathlib import Path

import modal

from harness import (
    atomic_json,
    intent_fields,
    new_run_state,
    rows_complete,
    set_stage,
    source_hashes,
    validate_budget,
)

LANES_PER_TRACK = 4
LANES = LANES_PER_TRACK * 2
TIMEOUT, STARTUP, TAIL = 600, 120, 5
RATE = 0.000150 + 2 * 0.0000131 + 8 * 0.00000222
ESTIMATED_COST = LANES * (TIMEOUT + STARTUP + TAIL) * RATE + 0.02
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

app = modal.App("t4-optimization-m14-parallel")
image_id = os.getenv("T4_LAB_NATIVE_IMAGE_ID", "im-QufbPbkJiY57ZDfoZ6eG0O")
image = modal.Image.from_id(image_id).add_local_python_source(
    "native_lab", "lab_config", "harness", "sm75_lab",
    "m13_cublas_lab", "m14_lab",
)


@app.function(image=image, cpu=2, memory=4096, max_containers=1, min_containers=0,
              scaledown_window=5, retries=0, timeout=900, startup_timeout=60,
              single_use_containers=True)
def preflight(source, cutlass_source):
    import shutil
    import subprocess
    import tempfile

    nvcc = shutil.which("nvcc")
    if not nvcc or not shutil.which("cuobjdump"):
        raise RuntimeError("pinned image lacks nvcc/cuobjdump; no GPU allocation")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "m14.cu"
        cubin = Path(tmp) / "m14.cubin"
        src.write_text(source)
        cmd = [nvcc, "--cubin", "-arch=sm_75", "-O3", "-std=c++17",
               "-Xptxas=-v", str(src), "-o", str(cubin)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if r.returncode:
            raise RuntimeError("nvcc: " + r.stderr[-5000:])
        q = subprocess.run(["cuobjdump", "--dump-sass", str(cubin)],
                           capture_output=True, text=True, check=True, timeout=30)
        counts = {x: q.stdout.count(x) for x in ("IMMA", "HMMA", "LDSM")}
        if not counts["IMMA"]:
            raise RuntimeError(f"missing IMMA instructions: {counts}")
        binary = cubin.read_bytes()
        registers = {}
        for line in r.stderr.splitlines():
            match = re.search(r"Compiling entry function '(\w+)'.*", line)
            if match:
                current = match.group(1)
            match = re.search(r"Used (\d+) registers", line)
            if match:
                registers[current] = int(match.group(1))
        # CUTLASS candidate library: pinned tag tarball, hash recorded.
        cutlass = {"available": False}
        try:
            import tarfile
            import urllib.request

            url = "https://github.com/NVIDIA/cutlass/archive/refs/tags/v3.5.1.tar.gz"
            tarball = Path(tmp) / "cutlass.tar.gz"
            urllib.request.urlretrieve(url, tarball)
            digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
            with tarfile.open(tarball) as tf:
                tf.extractall(tmp, filter="data")
            include = Path(tmp) / "cutlass-3.5.1" / "include"
            csrc = Path(tmp) / "m14_cutlass.cu"
            csrc.write_text(cutlass_source)
            configs = ["cutlass_128x64_s2", "cutlass_128x128_s2",
                       "cutlass_64x128_s2", "cutlass_64x64_s2",
                       "cutlass_128x64_s3", "cutlass_256x64_s2",
                       "cutlass_64x256_s2", "cutlass_128x128_w128_s2"]
            libraries = {}
            compile_report = {}
            for idx, name in enumerate(configs):
                so = Path(tmp) / f"{name}.so"
                cmd = [nvcc, "-shared", "-arch=sm_75", "-O3", "-std=c++17",
                       "-Xcompiler", "-fPIC", f"-DM14_CONFIG={idx}",
                       f"-I{include}", str(csrc), "-o", str(so)]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                compile_report[name] = r.returncode == 0
                if r.returncode == 0:
                    libraries[name] = base64.b64encode(so.read_bytes()).decode("ascii")
            if not libraries:
                raise RuntimeError(f"no CUTLASS config instantiated: {compile_report}")
            cutlass = {
                "available": True,
                "tarball_sha256": digest,
                "compile_report": compile_report,
                "libraries": libraries,
            }
        except Exception as exc:
            cutlass = {"available": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}
        return {
            "cutlass": cutlass,
            "python_import": True,
            "gpu_allocated": False,
            "cubin_b64": base64.b64encode(binary).decode("ascii"),
            "cubin_sha256": hashlib.sha256(binary).hexdigest(),
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "sass_counts": counts,
            "registers_per_thread": registers,
            "compile_log_tail": r.stderr[-4000:],
        }


@app.function(image=image, gpu="T4", cpu=2, memory=8192, max_containers=LANES,
              min_containers=0, buffer_containers=0, scaledown_window=TAIL,
              retries=0, timeout=TIMEOUT, startup_timeout=STARTUP,
              single_use_containers=True)
def probe(payload):
    import traceback

    from m14_lab import run_lane

    try:
        return run_lane(payload)
    except Exception as e:
        return {
            "track": f"{payload.get('kind')}{payload.get('lane')}",
            "lane": payload.get("lane"), "kind": payload.get("kind"),
            "fatal": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-5000:],
            "rows": [], "errors": [],
        }


@app.local_entrypoint()
def main(run_id: str, budget: float = 0.0):
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("invalid run ID")
    validate_budget(budget, ESTIMATED_COST)
    root = Path("runs") / run_id
    root.mkdir(parents=True, exist_ok=False)
    tracks = [f"A{i}" for i in range(LANES_PER_TRACK)] + \
             [f"B{i}" for i in range(LANES_PER_TRACK)]
    state = new_run_state(run_id)
    intent = intent_fields(run_id, "m14-parallel", tracks, budget, ESTIMATED_COST)
    intent.update({
        "app_id": app.app_id,
        "gpu": "T4",
        "gpu_count": LANES,
        "parallel": "track A cuBLAS+epilogue x4 lanes, track B small-tile GEMM x4 lanes, simultaneous",
        "source_sha256": source_hashes([
            "m14_modal.py", "m14_lab.py", "kernels/m14.cu", "kernels/m14_cutlass.cu", "harness.py",
            "lab_config.py", "native_lab.py", "sm75_lab.py",
            "m13_cublas_lab.py", "run_modal.sh", "record_run.py",
        ]),
        "base_image": image_id,
    })
    atomic_json(root / "intent.json", intent)
    set_stage(state, "intent", "pass")
    results = []
    try:
        info = preflight.remote(Path("kernels/m14.cu").read_text(), Path("kernels/m14_cutlass.cu").read_text())
        public = {k: v for k, v in info.items() if k != "cubin_b64"}
        if isinstance(public.get("cutlass"), dict):
            public["cutlass"] = {k: v for k, v in public["cutlass"].items() if k != "libraries"}
        atomic_json(root / "preflight.json", public)
        if not info.get("python_import") or info.get("gpu_allocated"):
            raise RuntimeError(f"CPU preflight failed: {public}")
        set_stage(state, "preflight", "pass", public)
        print("CPU_PREFLIGHT_OK", json.dumps(public)[:800], flush=True)
        payloads = (
            [{"kind": "A", "lane": i, "cubin_b64": info["cubin_b64"]}
             for i in range(LANES_PER_TRACK)]
            + [{"kind": "B", "lane": i, "cubin_b64": info["cubin_b64"],
                "cutlass_libraries": info.get("cutlass", {}).get("libraries")}
               for i in range(LANES_PER_TRACK)]
        )
        for result in probe.map(payloads, order_outputs=False, return_exceptions=True):
            if isinstance(result, BaseException):
                result = {"track": "unknown", "fatal": repr(result), "rows": []}
            results.append(result)
            atomic_json(root / "partial.json", results)
            print("LANE_DONE", result.get("track"), len(result.get("rows", [])),
                  len(result.get("errors", [])), result.get("fatal", ""), flush=True)
        set_stage(state, "execute",
                  "pass" if rows_complete(results, tracks) else "failed")
    except Exception as exc:
        set_stage(state, "execute", "failed", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(root / "results.json", results)
        atomic_json(root / "stage-state.json", state)
    if not rows_complete(results, tracks):
        raise RuntimeError("M14 lanes incomplete; inspect archived results")
    set_stage(state, "archive", "pass")
    atomic_json(root / "stage-state.json", state)
    print("M14_COMPLETE lanes", len(results), flush=True)
