"""M13: cuBLAS INT8 exact-shape discriminator, 4 parallel T4 lanes.

Each lane runs the full shape x variant matrix on its own card
(parallel replication): shape comparisons stay within one card, lane
medians cancel card/clock variance, and wall-clock is one lane's time.
Bounded ephemeral App, retries=0, single-use containers, CPU preflight
before any GPU allocation, release verified by run_modal.sh.
"""
import json
import os
import re
import time
from pathlib import Path

import modal

from harness import (
    atomic_json,
    intent_fields,
    new_run_state,
    rows_complete,
    run_outcome,
    set_stage,
    source_hashes,
    validate_budget,
)

LANES = 4
TIMEOUT, STARTUP, TAIL = 600, 120, 5
RATE = 0.000150 + 2 * 0.0000131 + 8 * 0.00000222  # T4 + 2 CPU + 8 GiB, per s
ESTIMATED_COST = LANES * (TIMEOUT + STARTUP + TAIL) * RATE + 0.02
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

app = modal.App("t4-optimization-m13-cublas")
image_id = os.getenv("T4_LAB_NATIVE_IMAGE_ID", "im-QufbPbkJiY57ZDfoZ6eG0O")
image = modal.Image.from_id(image_id).add_local_python_source(
    "native_lab", "lab_config", "harness", "sm75_lab", "m13_cublas_lab"
)


@app.function(image=image, cpu=1, memory=2048, max_containers=1, min_containers=0,
              scaledown_window=5, retries=0, timeout=60, startup_timeout=60,
              single_use_containers=True)
def preflight():
    import m13_cublas_lab as lab
    from harness import CUBLAS_DISCRIMINATOR_SHAPES, REAL_GEMM_SHAPES

    assert len(REAL_GEMM_SHAPES) == 12
    assert set(CUBLAS_DISCRIMINATOR_SHAPES) <= set(REAL_GEMM_SHAPES)
    # Pattern/oracle self-check on CPU before allocating any GPU.
    for m, k, n in ((16, 64, 32), (692, 2048, 2048)):
        for transa in (0, 1):
            assert len(lab.a_bytes(m, k, transa)) == m * k
        assert len(lab.b_bytes(k, n)) == k * n
        assert lab.expected(3, 4, k) == k * lab.row_value(3) * lab.col_value(4)
    return {
        "python_import": True,
        "shapes": len(lab.ALL_SHAPES),
        "variants": len(lab.VARIANTS),
        "lanes": LANES,
        "gpu_allocated": False,
    }


@app.function(image=image, gpu="T4", cpu=2, memory=8192, max_containers=LANES,
              min_containers=0, buffer_containers=0, scaledown_window=TAIL,
              retries=0, timeout=TIMEOUT, startup_timeout=STARTUP,
              single_use_containers=True)
def probe(payload):
    import traceback

    from m13_cublas_lab import run_lane

    try:
        return run_lane(payload)
    except Exception as e:
        return {
            "track": f"lane{payload.get('lane')}",
            "lane": payload.get("lane"),
            "fatal": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-5000:],
            "rows": [],
        }


@app.local_entrypoint()
def main(run_id: str, budget: float = 0.0):
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError("invalid run ID")
    validate_budget(budget, ESTIMATED_COST)
    root = Path("runs") / run_id
    root.mkdir(parents=True, exist_ok=False)
    tracks = [f"lane{i}" for i in range(LANES)]
    state = new_run_state(run_id)
    intent = intent_fields(run_id, "m13-cublas", tracks, budget, ESTIMATED_COST)
    intent.update({
        "app_id": app.app_id,
        "gpu": "T4",
        "gpu_count": LANES,
        "parallel": "4 lanes, each full shape x variant matrix on its own card",
        "decision_rule": "primary TN algo99 FLOP-weighted median TOPS: >=40 occupancy hypothesis survives; <=36 same ceiling; else inconclusive",
        "source_sha256": source_hashes([
            "m13_cublas_modal.py", "m13_cublas_lab.py", "harness.py",
            "lab_config.py", "native_lab.py", "sm75_lab.py", "run_modal.sh",
            "record_run.py",
        ]),
        "base_image": image_id,
    })
    atomic_json(root / "intent.json", intent)
    set_stage(state, "intent", "pass")
    results = []
    try:
        info = preflight.remote()
        atomic_json(root / "preflight.json", info)
        if not info.get("python_import") or info.get("gpu_allocated"):
            raise RuntimeError(f"CPU preflight failed: {info}")
        set_stage(state, "preflight", "pass", info)
        print("CPU_PREFLIGHT_OK", info, flush=True)
        payloads = [{"lane": i} for i in range(LANES)]
        for result in probe.map(payloads, order_outputs=False, return_exceptions=True):
            if isinstance(result, BaseException):
                result = {"track": "unknown", "fatal": repr(result), "rows": []}
            results.append(result)
            atomic_json(root / "partial.json", results)
            print("LANE_DONE", result.get("track"), len(result.get("rows", [])),
                  result.get("fatal", ""), flush=True)
        set_stage(state, "execute",
                  "pass" if rows_complete(results, tracks) else "failed")
    except Exception as exc:
        set_stage(state, "execute", "failed", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(root / "results.json", results)
        atomic_json(root / "stage-state.json", state)
    if not rows_complete(results, tracks):
        atomic_json(root / "stage-state.json", state)
        raise RuntimeError("M13 lanes incomplete; inspect archived results")
    set_stage(state, "archive", "pass")
    from m13_cublas_lab import decide

    decision = decide(results)
    set_stage(state, "analyze", "pass", decision["verdict"])
    atomic_json(root / "decision.json", decision)
    atomic_json(root / "stage-state.json", state)
    print("M13_DECISION", json.dumps(decision, ensure_ascii=False), flush=True)
    print("RUN_OUTCOME_PRE_RELEASE", run_outcome(state), flush=True)
