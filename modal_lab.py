"""One bounded ephemeral Modal app."""
import json,os,re,time
from pathlib import Path
import modal
from lab_config import TRACKS,CPU,MEM_MIB,TIMEOUT,STARTUP,TAIL,MAX_CONTAINERS,validate_plan

app=modal.App("t4-optimization-m07")
image_id=os.getenv("T4_LAB_IMAGE_ID")
image_ref=os.getenv("T4_LAB_IMAGE","pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime")
base=modal.Image.from_id(image_id) if image_id else modal.Image.from_registry(image_ref)
image=base.add_local_python_source("t4lab","lab_config")

@app.function(image=image,cpu=1,memory=2048,min_containers=0,max_containers=1,scaledown_window=5,retries=0,single_use_containers=True,timeout=25,startup_timeout=45)
def preflight():
    import torch
    import triton
    flags=torch._C._cuda_getArchFlags()
    if not torch.version.cuda or not flags or "sm_75" not in flags.split():
        raise RuntimeError(f"CUDA/SM75 support missing: {flags}")
    return dict(torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda,arch_flags=flags)


@app.function(image=image,gpu="T4",cpu=CPU,memory=MEM_MIB,min_containers=0,max_containers=MAX_CONTAINERS,buffer_containers=0,scaledown_window=TAIL,retries=0,single_use_containers=True,timeout=TIMEOUT,startup_timeout=STARTUP)
def probe(track):
    from t4lab import run
    try: return run(track)
    except Exception as e: return dict(track=track,fatal=f"{type(e).__name__}: {e}")

def atomic(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n");tmp.replace(path)

@app.local_entrypoint()
def main(run_id: str,budget: float=0.0):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id): raise ValueError("invalid run id")
    estimate=validate_plan(budget)
    root=Path("runs")/run_id;root.mkdir(parents=True,exist_ok=False)
    atomic(root/"intent.json",dict(app_id=app.app_id,tracks=TRACKS,estimated_resource_cost=estimate,budget_target=budget if budget>0 else None,budget_limit_enforced=budget>0,base_image=image_id or image_ref,started_unix=time.time(),note="estimate, not hard spending cap"))
    results=[]
    try:
        info=preflight.remote()
        atomic(root/"preflight.json",info)
        print("CPU_PREFLIGHT_OK",info,flush=True)
        for result in probe.map(TRACKS,order_outputs=False,return_exceptions=True):
            if isinstance(result,BaseException): result={"fatal":repr(result)}
            results.append(result);atomic(root/"partial.json",results)
            print("RESULT",result.get("track"),len(result.get("rows",[])),result.get("fatal",""),flush=True)
    finally:
        atomic(root/"results.json",results)
        print("ARCHIVE",root,"records",len(results),flush=True)
    from record_run import valid_row
    if len(results)!=len(TRACKS) or any(r.get("fatal") or not r.get("rows") or any(not valid_row(x) for x in r["rows"]) for r in results):
        raise RuntimeError("incomplete tracks: inspect archived results")
