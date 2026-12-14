"""Single home for run contracts, lifecycle state, and shape registry.

Slim-refactor rule: complexity must pay for a failure that actually
happened. This module exists because gate logic was copied in three places
(M11/M12-05/M12-03 all failed on gate copies), budgets failed open, and
shape definitions drifted between documents. Everything else stays in the
experiment entrypoints; there is no plugin framework.
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

from lab_config import validate_budget, validate_plan, validate_preflight  # noqa: F401

# Canonical Phase20 dev input hash (must match phase20/hot20.py EXPECTED).
EXPECTED_INPUT_SHA256 = "cdf94ec90af620ec46cbd3d74b5a327baf28be42436c0443e1d20181ffb6d435"

# --- Result-row contract (the one definition; entrypoints and closeout) ---

def valid_row(row):
    if not isinstance(row, dict):
        return False
    if row.get("error") or row.get("full_correct") is False or row.get("sampled_correct") is False:
        return False
    return row.get("full_correct") is True or row.get("sampled_correct") is True or row.get("status") == "pass"


def rows_complete(results, expected_tracks):
    """All expected tracks present, no fatal, every row valid. No any-pass."""
    if not isinstance(results, list) or len(results) != len(expected_tracks):
        return False
    if sorted(r.get("track") for r in results if isinstance(r, dict)) != sorted(expected_tracks):
        return False
    return all(
        not r.get("fatal") and r.get("rows") and all(valid_row(x) for x in r["rows"])
        for r in results
    )


# --- Lifecycle state: stages recorded separately, never one mixed status ---

STAGES = ("intent", "preflight", "execute", "archive", "analyze", "release", "closeout")
STAGE_STATUSES = ("pending", "pass", "partial", "failed", "skipped")


def new_run_state(run_id):
    return {
        "run_id": run_id,
        "started_unix": time.time(),
        "stages": {stage: {"status": "pending"} for stage in STAGES},
    }


def set_stage(state, stage, status, detail=None):
    if stage not in STAGES:
        raise ValueError(f"unknown stage: {stage}")
    if status not in STAGE_STATUSES:
        raise ValueError(f"unknown stage status: {status}")
    entry = {"status": status, "unix": time.time()}
    if detail is not None:
        entry["detail"] = detail
    state["stages"][stage] = entry
    return state


def run_outcome(state):
    """Complete requires execute+archive+release pass; analysis is separate.

    A failed offline analysis downgrades to partial evidence, it does not
    retroactively fail a completed GPU execution (the M12-03 lesson).
    """
    stages = state["stages"]
    core = ("execute", "archive", "release")
    if any(stages[s]["status"] == "failed" for s in core):
        return "failed"
    if all(stages[s]["status"] == "pass" for s in core):
        if stages["analyze"]["status"] in ("pass", "skipped", "pending"):
            return "complete"
        return "complete_analysis_partial"
    return "incomplete"


# --- Shared file helpers (one implementation, not one per entrypoint) ---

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


def source_hashes(paths):
    return {str(p): sha256_file(p) for p in paths}


def git_state():
    """Revision plus dirty flag: a revision alone cannot reproduce a run
    launched from a dirty tree."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return {
        "git_revision": head.stdout.strip() if head.returncode == 0 else None,
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def intent_fields(run_id, suite, tracks, budget, estimate):
    validate_budget(budget, estimate)
    return {
        "run_id": run_id,
        "suite": suite,
        "tracks": list(tracks),
        "backend": "Modal",
        "budget_target": budget if budget > 0 else None,
        "budget_limit_enforced": budget > 0,
        "estimated_resource_cost": estimate,
        "actual_billed_cost": None,
        "started_unix": time.time(),
        **git_state(),
    }


# --- Shape registry: one definition for baselines, candidates, and documents ---

# Exact CUTLASS shapes joined from the M12-05 trace (M, K, N).
REAL_GEMM_SHAPES = (
    (8192, 2048, 12288), (4714, 2048, 12288), (8192, 6144, 2048),
    (4714, 6144, 2048), (8192, 2048, 3072), (8192, 2048, 2048),
    (4714, 2048, 3072), (4714, 2048, 2048), (692, 2048, 12288),
    (692, 6144, 2048), (692, 2048, 3072), (692, 2048, 2048),
)
# The five-shape cuBLAS discriminator subset proposed in M12-03 SUMMARY.
CUBLAS_DISCRIMINATOR_SHAPES = (
    (8192, 2048, 12288), (8192, 6144, 2048), (8192, 2048, 3072),
    (8192, 2048, 2048), (692, 2048, 2048),
)
# Decode-side small-M shapes the trace join does not cover.
DECODE_GEMM_SHAPES = ((1, 2048, 12288), (8, 2048, 2048), (32, 6144, 2048))


def validate_gemm_shape(m, k, n):
    if not all(isinstance(x, int) and x > 0 for x in (m, k, n)):
        raise ValueError(f"invalid GEMM shape: {(m, k, n)}")
    return (m, k, n)


def validate_attention_case(case):
    """Dispatch guard for the M10 kernels' actual assumptions."""
    q, k, d, h, g, causal, seed = case
    if q <= 0 or k <= 0 or d not in (64, 96, 128):
        raise ValueError(f"unsupported attention case: {case}")
    if h <= 0 or g <= 0 or h % g:
        raise ValueError(f"invalid GQA head mapping: {case}")
    if causal not in (0, 1):
        raise ValueError(f"invalid causal flag: {case}")
    if causal and k <= 0:
        raise ValueError(f"empty visible set: {case}")
    return case


def validate_int4_case(case):
    """Dispatch guard for the M11 kernels' actual assumptions.

    Cases are (m, n, k, seed); kernels assume m%16==0, n%16==0, k%64==0
    (group-64 packing) and rank fixed at 32 in the low-rank branch.
    """
    m, n, k, seed = case
    if m <= 0 or n <= 0 or k <= 0 or m % 16 or n % 16 or k % 64:
        raise ValueError(f"unsupported INT4 case (need m%16=n%16=0, k%64=0): {case}")
    return case
