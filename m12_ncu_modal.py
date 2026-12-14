"""One bounded Modal T4 NCU replay for trace-selected M12 kernels."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

from m12_profile.analyze_m12_01 import analyze
from m12_profile.analyze_ncu_report import analyze_report
from m12_profile.ncu_filter import (
    NCU_CLOCK_CONTROL,
    NCU_KERNEL_ID_FILTER,
    NCU_PIPELINE_BOOST_STATE,
    NCU_TARGET_NAME_PATTERNS,
    match_ncu_variants,
)


RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
# Canonical Phase20 dev input hash; must match m12_profile/phase20/hot20.py
# EXPECTED["dev"] and the workload summary, or the run is not complete.
EXPECTED_INPUT_SHA256 = "cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d20181ffb6d435"
VOLUME_NAME = os.environ.get("T4_M12_VOLUME_NAME", "t4-m12-01-run")
NCU_SECTIONS = (
    "LaunchStats", "Occupancy", "SpeedOfLight",
    "ComputeWorkloadAnalysis", "MemoryWorkloadAnalysis", "InstructionStats",
)
app = modal.App("t4-optimization-m12-01-ncu")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("curl", "ca-certificates", "gnupg")
    .run_commands(
        "set -eu; apt-get update; "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-nsight-compute-13-0; "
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
    .add_local_python_source("sm75_lab", "native_lab", copy=True)
    .add_local_dir("m12_profile", "/opt/m12_profile", copy=True)
    .env({"PYTHONPATH": "/opt/t4-fork:/opt:/opt/m12_profile:/opt/m12_profile/phase20:/root"})
)

CPU_RATE = 0.0473 / 3600
MEM_RATE = 0.008 / 3600
T4_RATE = 0.54 / 3600
CPU_PREP_SECONDS = 1800
GPU_MAX_SECONDS = 1500  # 1200s function timeout plus 300s startup allowance
ESTIMATED_COST = (
    CPU_PREP_SECONDS * (2 * CPU_RATE + 8 * MEM_RATE)
    + GPU_MAX_SECONDS * (T4_RATE + 4 * CPU_RATE + 16 * MEM_RATE)
    + 0.045
)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    paths = [
        "m12_ncu_modal.py", "run_modal.sh", "record_run.py", "lab_config.py",
        "m12_profile/analyze_m12_01.py", "m12_profile/ncu_workload.py",
        "m12_profile/analyze_ncu_report.py",
        "m12_profile/ncu_filter.py", "m12_profile/tests/test_analyze_m12_01.py",
        "m12_profile/tests/test_ncu_filter.py", "m12_profile/tests/test_analyze_ncu_report.py",
        "m12_profile/runner.py",
        "m12_profile/metrics.py", "m12_profile/phase20/prepare19.py",
        "m12_profile/phase20/hot20.py", "m12_profile/phase20/queue19.py",
        "m12_profile/phase20/metrics19.py", "sm75_lab.py", "native_lab.py",
    ]
    return {path: sha256_file(path) for path in paths}


def verify_source_archive(source: Path) -> dict:
    manifest_path = source / "archive-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = source / "modal-artifacts" / "M12-20261213-05"
    expected = set()
    for item in manifest.get("files", []):
        prefix = "modal-artifacts/M12-20261213-05/"
        rel = item["path"][len(prefix):] if item["path"].startswith(prefix) else item["path"]
        expected.add(rel)
        path = base / rel
        if not path.is_file():
            raise FileNotFoundError(f"M12-05 archive member missing: {rel}")
        if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise RuntimeError(f"M12-05 archive member hash mismatch: {rel}")
    actual = {str(path.relative_to(base)) for path in base.rglob("*") if path.is_file()}
    if actual != expected or len(expected) != manifest.get("file_count"):
        raise RuntimeError(
            f"M12-05 archive inventory mismatch: expected={len(expected)} actual={len(actual)}"
        )
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "verified_files": len(expected),
        "total_bytes": sum((base / rel).stat().st_size for rel in expected),
    }


@app.function(
    image=image, cpu=2, memory=8192, min_containers=0, max_containers=1,
    retries=0, single_use_containers=True, scaledown_window=5,
    timeout=1800, startup_timeout=300, volumes={"/data": volume},
)
def preflight_and_prepare(run_id: str):
    out = Path("/data/results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    info = {"run_id": run_id, "gpu_allocated": False}
    try:
        import inspect
        import torch
        import triton
        import vllm
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        from m12_profile.runner import (
            atomic_json as write_json, compile_sm75_canary, file_manifest, prepare_assets,
        )

        ncu = shutil.which("ncu")
        if not ncu:
            raise RuntimeError("Nsight Compute CLI not found in CPU preflight image")

        def command(args, timeout=60):
            return subprocess.run([ncu, *args], capture_output=True, text=True, timeout=timeout)

        version = command(["--version"])
        help_result = command(["--help"])
        sets = command(["--list-sets"])
        sections = command(["--list-sections"])
        filter_probe = command([
            "--kernel-name-base", "demangled",
            "--rename-kernels", "0",
            "--clock-control", NCU_CLOCK_CONTROL,
            "--pipeline-boost-state", NCU_PIPELINE_BOOST_STATE,
            "--kernel-id", NCU_KERNEL_ID_FILTER,
            "--launch-count", "2",
            "--replay-mode", "kernel",
            "--graph-profiling", "node",
            *sum((["--section", section] for section in NCU_SECTIONS), []),
            "--list-sections",
        ])
        # Probe the exact post-processing argument combination before any GPU
        # allocation: M12-03 profiled successfully, then failed --import
        # because --print-metric-name is unsupported on the raw page. A
        # missing report file must be the only failure here; an unsupported
        # or unrecognized option means the import command itself is wrong.
        import_probe = command([
            "--import", "/nonexistent-t4-preflight-probe.ncu-rep",
            "--page", "raw", "--csv",
        ])
        import_probe_text = (import_probe.stdout + import_probe.stderr).lower()
        if any(token in import_probe_text for token in (
                "unsupported", "unrecognized", "unknown option", "invalid option")):
            raise RuntimeError(
                "NCU --import --page raw --csv argument combination rejected: "
                + (import_probe.stdout + import_probe.stderr)[-1000:]
            )
        help_text = help_result.stdout + help_result.stderr
        required_options = [
            "--kernel-id", "--kernel-name-base", "--launch-count",
            "--rename-kernels", "--replay-mode", "--graph-profiling", "--section",
            "--target-processes", "--clock-control", "--pipeline-boost-state",
            "--import", "--page", "--csv",
        ]
        missing = [x for x in required_options if x not in help_text]
        if any(x.returncode for x in (version, help_result, sets, sections, filter_probe)) or missing:
            raise RuntimeError(f"NCU CLI preflight failed: missing={missing}")
        if "Version 2025.3.1.0" not in version.stdout:
            raise RuntimeError(f"Unexpected NCU version: {version.stdout}")
        if torch.cuda.is_available():
            raise RuntimeError("CPU preflight unexpectedly sees a CUDA device")
        if vllm.__version__ != "0.34.0" or torch.version.cuda != "13.0":
            raise RuntimeError("Pinned vLLM/Torch/CUDA ABI mismatch")
        if "sm_75" not in (torch._C._cuda_getArchFlags() or "").split():
            raise RuntimeError("Pinned PyTorch wheel lacks SM75")
        if "/opt/t4-fork/" not in str(Path(triton.__file__).resolve()):
            raise RuntimeError("Triton-Turing fork was not imported")
        if "profiler_config" not in inspect.signature(AsyncEngineArgs).parameters:
            raise RuntimeError("Pinned AsyncEngineArgs signature changed")
        if not hasattr(AsyncLLM, "shutdown"):
            raise RuntimeError("Pinned AsyncLLM shutdown API unavailable")

        (out / "ncu-cli-help.txt").write_text(help_text, encoding="utf-8")
        (out / "ncu-sets.txt").write_text(sets.stdout + sets.stderr, encoding="utf-8")
        (out / "ncu-sections.txt").write_text(sections.stdout + sections.stderr, encoding="utf-8")
        (out / "ncu-filter-probe.txt").write_text(
            filter_probe.stdout + filter_probe.stderr, encoding="utf-8"
        )
        info.update({
            "status": "cpu_preflight_pass",
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "vllm": vllm.__version__,
            "triton": triton.__version__,
            "triton_path": str(Path(triton.__file__).resolve()),
            "torch_arch_flags": torch._C._cuda_getArchFlags(),
            "ncu_path": ncu,
            "ncu_version": version.stdout.strip(),
            "ncu_sets": sets.stdout,
            "ncu_sections": sections.stdout,
            "ncu_filter_probe_exit_code": filter_probe.returncode,
            "ncu_import_probe_exit_code": import_probe.returncode,
            "ncu_kernel_id_filter": NCU_KERNEL_ID_FILTER,
            "ncu_clock_control": NCU_CLOCK_CONTROL,
            "ncu_pipeline_boost_state": NCU_PIPELINE_BOOST_STATE,
            "ncu_sections_selected": list(NCU_SECTIONS),
            "ncu_required_options": required_options,
            "gpu_allocated": False,
        })
        info["sm75_compile"] = compile_sm75_canary()
        info["assets"] = prepare_assets(run_id)
        write_json(out / "preflight.json", info)
        write_json(out / "manifest.json", file_manifest(out))
        volume.commit()
        return json.dumps(info, ensure_ascii=False)
    except Exception as exc:
        info.update({"status": "cpu_preflight_failed", "error": f"{type(exc).__name__}: {str(exc)[:2000]}"})
        from m12_profile.runner import atomic_json as write_json, file_manifest
        write_json(out / "preflight-error.json", info)
        write_json(out / "manifest.json", file_manifest(out))
        volume.commit()
        raise


@app.function(
    image=image, gpu="T4", cpu=4, memory=16384, min_containers=0,
    max_containers=1, buffer_containers=0, retries=0,
    single_use_containers=True, scaledown_window=5,
    timeout=1200, startup_timeout=300, volumes={"/data": volume},
)
def ncu_replay(run_id: str):
    volume.reload()
    out = Path("/data/results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    from m12_profile.runner import atomic_json as write_json, file_manifest, hardware_fingerprint

    summary = {
        "run_id": run_id,
        "backend": "Modal",
        "requested_gpu": "T4",
        "ncu_profile_is_not_throughput_baseline": True,
    }
    try:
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
        hardware = hardware_fingerprint()
        write_json(out / "hardware.json", hardware)
        devices = hardware.get("devices") or []
        if hardware.get("gpu_count") != 1 or not devices:
            raise RuntimeError(f"Expected exactly one Modal GPU: {hardware}")
        if "t4" not in devices[0].get("name", "").lower() or devices[0].get("capability") != [7, 5]:
            raise RuntimeError(f"Modal did not assign a Tesla T4 SM75: {devices[0]}")

        ncu = hardware["ncu_path"]
        try:
            metric_query = subprocess.run(
                [ncu, "--query-metrics"],
                capture_output=True, text=True, timeout=90,
            )
            metric_query_text = metric_query.stdout + metric_query.stderr
            metric_query_exit = metric_query.returncode
        except Exception as exc:  # diagnostic only; never abort the profile
            metric_query_text = f"query-metrics failed: {type(exc).__name__}: {exc}"
            metric_query_exit = None
        (out / "ncu-metrics-query.txt").write_text(metric_query_text, encoding="utf-8")
        metric_lines = [
            line.strip() for line in metric_query_text.splitlines()
            if "__" in line and any(token in line.lower() for token in (
                "dram", "tensor", "sm__throughput", "warps_active", "register", "shared"
            ))
        ]
        write_json(out / "ncu-metrics-meta.json", {
            "exit_code": metric_query_exit,
            "selected_metric_lines": metric_lines[:300],
        })

        report = out / "ncu-report.ncu-rep"
        target_filter = NCU_KERNEL_ID_FILTER
        cmd = [
            ncu,
            "--target-processes", "all",
            "--kernel-name-base", "demangled",
            "--rename-kernels", "0",
            "--clock-control", NCU_CLOCK_CONTROL,
            "--pipeline-boost-state", NCU_PIPELINE_BOOST_STATE,
            "--kernel-id", target_filter,
            "--launch-count", "2",
            "--replay-mode", "kernel",
            "--graph-profiling", "node",
            *sum((["--section", section] for section in NCU_SECTIONS), []),
            "--export", str(report),
            "--force-overwrite",
            "--page", "details",
            "--print-details", "all",
            "--print-metric-name", "name",
            sys.executable, "/opt/m12_profile/ncu_workload.py", "--run-id", run_id,
        ]
        write_json(out / "ncu-command.json", {
            "argv": cmd,
            "target_filter": target_filter,
            "target_kernel_variants": list(NCU_TARGET_NAME_PATTERNS),
            "clock_control": NCU_CLOCK_CONTROL,
            "pipeline_boost_state": NCU_PIPELINE_BOOST_STATE,
            "invocation_number_per_kernel_name": 400,
            "max_profiled_launches": 2,
            "replay_mode": "kernel",
            "graph_profiling": "node",
            "sections": list(NCU_SECTIONS),
        })
        try:
            profiled = subprocess.run(
                cmd, capture_output=True, text=True, timeout=900, env=os.environ.copy()
            )
            ncu_exit_code = profiled.returncode
            ncu_stdout, ncu_stderr = profiled.stdout, profiled.stderr
        except subprocess.TimeoutExpired as exc:
            ncu_exit_code = 124
            ncu_stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            ncu_stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            ncu_stderr += "\nNCU subprocess timed out after 900 seconds"
        (out / "ncu-stdout.txt").write_text(ncu_stdout, encoding="utf-8")
        (out / "ncu-stderr.txt").write_text(ncu_stderr, encoding="utf-8")

        import_result = None
        if report.is_file():
            try:
                imported = subprocess.run(
                    [ncu, "--import", str(report), "--page", "raw", "--csv"],
                    capture_output=True, text=True, timeout=120,
                )
                (out / "ncu-raw.csv").write_text(imported.stdout, encoding="utf-8")
                (out / "ncu-import-stderr.txt").write_text(imported.stderr, encoding="utf-8")
                import_result = {"exit_code": imported.returncode, "csv_bytes": len(imported.stdout.encode())}
                if imported.returncode == 0 and imported.stdout.strip():
                    analysis = analyze_report(
                        imported.stdout,
                        ncu_stdout,
                        sm_count=devices[0]["multi_processor_count"],
                    )
                    write_json(out / "ncu-analysis.json", analysis)
                    import_result["analysis_kernel_count"] = analysis["kernel_count"]
            except Exception as exc:
                # Post-processing failure downgrades to partial below; it must
                # not destroy the summary/manifest of a completed GPU profile.
                import_result = {
                    "exit_code": None,
                    "error": f"{type(exc).__name__}: {str(exc)[:1500]}",
                }

        workload_path = out / "ncu-workload.json"
        workload = json.loads(workload_path.read_text(encoding="utf-8")) if workload_path.is_file() else None
        combined = ncu_stdout + "\n" + ncu_stderr
        profiled_names = re.findall(r'Profiling "([^"]+)"', combined)
        variants_seen = match_ncu_variants(profiled_names)
        if (
            ncu_exit_code == 0 and report.is_file()
            and all(variants_seen.values())
            and workload and workload.get("status") == "pass"
            and workload.get("input_sha256") == EXPECTED_INPUT_SHA256
            and import_result and import_result["exit_code"] == 0
            and import_result.get("analysis_kernel_count") == 2
        ):
            status = "ncu_profile_complete"
        elif report.is_file() and profiled_names:
            status = "ncu_profile_partial"
        else:
            status = "ncu_profile_failed"
        summary.update({
            "status": status,
            "hardware": devices[0],
            "ncu_version": hardware.get("ncu_version"),
            "ncu_clock_control": NCU_CLOCK_CONTROL,
            "ncu_pipeline_boost_state": NCU_PIPELINE_BOOST_STATE,
            "ncu_metrics_query_exit_code": metric_query_exit,
            "ncu_metrics_query_bytes": len(metric_query_text.encode()),
            "ncu_exit_code": ncu_exit_code,
            "ncu_report_exists": report.is_file(),
            "ncu_report_bytes": report.stat().st_size if report.is_file() else 0,
            "ncu_report_sha256": sha256_file(report) if report.is_file() else None,
            "profiled_kernel_names": profiled_names,
            "target_variants_seen": variants_seen,
            "ncu_import": import_result,
            "workload": workload,
            "actual_billed_cost": None,
        })
    except Exception as exc:
        summary.update({"status": "ncu_profile_error", "error": f"{type(exc).__name__}: {str(exc)[:2500]}"})

    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", file_manifest(out))
    volume.commit()
    return json.dumps(summary, ensure_ascii=False)


@app.local_entrypoint()
def main(run_id: str, budget: float = 0.0):
    from lab_config import validate_budget
    validate_budget(budget, ESTIMATED_COST)
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("invalid run ID")
    root = Path("runs") / run_id
    if root.exists():
        raise FileExistsError(f"run already exists: {root}")
    root.mkdir(parents=True)

    source = Path("runs/M12-20261213-05")
    source_archive = verify_source_archive(source)
    trace = source / "modal-artifacts/M12-20261213-05/trace/m12_rank0.1797179178390443767.pt.trace.json.gz"
    diag = source / "modal-artifacts/M12-20261213-05/diag"
    cpu_analysis = analyze(trace, diag)
    atomic_json(root / "cpu-analysis.json", cpu_analysis)
    profile = subprocess.run(["modal", "profile", "current"], capture_output=True, text=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    intent = {
        "run_id": run_id,
        "suite": "m12-ncu",
        "tracks": ["m12_ncu"],
        "backend": "Modal",
        "profile": profile.stdout.strip() if profile.returncode == 0 else "unknown",
        "volume_name": VOLUME_NAME,
        "gpu": "T4",
        "gpu_count": 1,
        "gpu_timeout_s": 1200,
        "gpu_startup_timeout_s": 300,
        "cpu_prep_timeout_s": 1800,
        "retries": 0,
        "single_use_containers": True,
        "budget_target": budget if budget > 0 else None,
        "budget_limit_enforced": budget > 0,
        "spending_policy": "budget 0 = no fixed cap by explicit policy; positive budget gates the estimate; one bounded trace-selected T4 NCU run",
        "estimated_resource_cost": round(ESTIMATED_COST, 6),
        "actual_billed_cost": None,
        "price_basis": {"T4_per_hour": 0.54, "CPU_core_hour": 0.0473, "GiB_hour": 0.008},
        "git_revision": head.stdout.strip() if head.returncode == 0 else None,
        "source_sha256": source_hashes(),
        "cpu_analysis_sha256": sha256_file(root / "cpu-analysis.json"),
        "source_archive": source_archive,
        "source_trace_sha256": cpu_analysis["trace_sha256"],
        "input_sha256": EXPECTED_INPUT_SHA256,
        "model": {
            "repo": "the-dev-kumar/Hy-MT3-1.8B-INT8",
            "revision": "3d089364038b5a2e44a053af0666fce15fffa059",
        },
        "tokenizer": {
            "repo": "tencent/Hy-MT3-1.8B",
            "revision": "3e6f986e50bc409f31168973183bf653b236174d",
        },
        "dataset": {
            "repo": "yash9439/flores200",
            "revision": "3c6628a4571f383d029d6e897a89ac953ae756d3",
            "split": "dev",
        },
        "ncu_targets": cpu_analysis["ncu_targets"],
        "note": "No Kaggle allocation. One Modal T4 only; NCU replay is diagnostic and not a throughput A/B.",
    }
    atomic_json(root / "intent.json", intent)

    try:
        cpu_result = json.loads(preflight_and_prepare.remote(run_id))
        atomic_json(root / "cpu-preflight-summary.json", cpu_result)
        if cpu_result.get("status") != "cpu_preflight_pass":
            raise RuntimeError(f"CPU preflight did not pass: {cpu_result}")
        gpu_result = json.loads(ncu_replay.remote(run_id))
        atomic_json(root / "summary.json", gpu_result)
        row = {
            "status": "pass" if gpu_result.get("status") == "ncu_profile_complete" else "error",
            "ncu_status": gpu_result.get("status"),
            "profiled_kernels": len(gpu_result.get("profiled_kernel_names", [])),
            "workload_valid": (gpu_result.get("workload") or {}).get("valid"),
            "error": gpu_result.get("error"),
        }
        atomic_json(root / "results.json", [{"track": "m12_ncu", "rows": [row]}])
        if row["status"] != "pass":
            raise RuntimeError(f"NCU profile was not complete: {gpu_result}")
        print(json.dumps(gpu_result, ensure_ascii=False, indent=2))
    except Exception as exc:
        atomic_json(root / "partial.json", [{
            "track": "m12_ncu",
            "fatal": f"{type(exc).__name__}: {str(exc)[:2000]}",
            "rows": [{"status": "error", "error": str(exc)[:1000]}],
        }])
        raise
