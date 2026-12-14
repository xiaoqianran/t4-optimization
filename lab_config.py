import math

TRACKS=("compute","memory","quant","attention","compiler","execution")
CPU=1
MEM_MIB=2048
TIMEOUT=105
STARTUP=35
TAIL=5
MAX_CONTAINERS=6
RATE=.000150+CPU*.0000131+MEM_MIB/1024*.00000222

def estimate_cost(count=6, seconds=TIMEOUT+STARTUP+TAIL):
    if not 1<=count<=MAX_CONTAINERS or not math.isfinite(seconds) or seconds<0: raise ValueError("invalid bounds")
    return count*seconds*RATE

def validate_budget(budget, estimate):
    """Budget 0 means uncapped by explicit policy; nan/inf/negative fail closed."""
    if isinstance(budget,bool) or not isinstance(budget,(int,float)) or not math.isfinite(budget) or budget<0:
        raise ValueError("budget must be finite, zero (uncapped) or positive")
    if not math.isfinite(estimate) or estimate<0:
        raise ValueError("invalid cost estimate")
    if budget>0 and estimate>budget:
        raise ValueError("estimated expense exceeds budget ceiling")
    return estimate

def validate_plan(budget=0.0,tracks=TRACKS):
    if not tracks or len(set(tracks))!=len(tracks) or not set(tracks)<=set(TRACKS):
        raise ValueError("invalid tracks")
    return validate_budget(budget, estimate_cost(len(tracks)))

def validate_preflight(info, suite):
    """Explicit CPU-preflight contract; nested dicts are checked item by item.

    A non-empty dict is not evidence: every required probe must report its
    own success marker, and unknown suites fail closed.
    """
    if not isinstance(info,dict):
        raise RuntimeError("CPU preflight returned no structured result")
    for key in ("python_import","ptx_sm75","mma_generation"):
        if info.get(key) is not True:
            raise RuntimeError(f"CPU preflight probe failed: {key}")
    if suite in ("m09","m09c"):
        memory=info.get("memory_ptx")
        if not isinstance(memory,dict) or not str(memory.get("status","")).startswith("compiled"):
            raise RuntimeError("CPU preflight probe failed: memory_ptx not compiled offline")
        modules=memory.get("modules")
        if not isinstance(modules,dict) or not modules or any(
                not isinstance(m,dict) or m.get("compiled") is not True for m in modules.values()):
            raise RuntimeError("CPU preflight probe failed: memory_ptx modules")
    if suite in ("m10","m10r","m11"):
        key="attention_cuda" if suite in ("m10","m10r") else "int4_cuda"
        probe=info.get(key)
        if not isinstance(probe,dict):
            raise RuntimeError(f"CPU preflight probe failed: {key}")
        for field in ("cubin","reference_binary","references"):
            # M11 transports binary artifacts base64-encoded under *_b64 keys.
            value=probe.get(field) or probe.get(field+"_b64")
            if not value:
                raise RuntimeError(f"CPU preflight probe failed: {key}.{field} missing")
    elif suite not in ("m07","m08","m08h","m09","m09c"):
        raise RuntimeError(f"unknown suite: {suite}")
    return True
