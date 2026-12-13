"""Bounded native fallback; no PyTorch image build or model download."""
import json,os,re,time
from pathlib import Path
import modal
from lab_config import RATE

TRACKS=("memory","compute")
TIMEOUT,STARTUP,TAIL=35,20,5
app=modal.App("t4-optimization-native-m07")
image_id=os.getenv("T4_LAB_NATIVE_IMAGE_ID","im-QufbPbkJiY57ZDfoZ6eG0O")
image=modal.Image.from_id(image_id).add_local_python_source("native_lab","lab_config")

@app.function(image=image,cpu=1,memory=512,max_containers=1,min_containers=0,scaledown_window=5,retries=0,timeout=10,startup_timeout=20,single_use_containers=True)
def preflight():
    import native_lab
    return {"python_import":True,"ptx_sm75":".target sm_75" in native_lab.PTX}

@app.function(image=image,gpu="T4",cpu=1,memory=1024,max_containers=2,min_containers=0,buffer_containers=0,scaledown_window=TAIL,retries=0,timeout=TIMEOUT,startup_timeout=STARTUP,single_use_containers=True)
def probe(track):
    from native_lab import run
    try:return run(track)
    except Exception as e:return {"track":track,"fatal":f"{type(e).__name__}: {e}"}

def atomic(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)

@app.local_entrypoint()
def main(run_id:str,budget:float=.04):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id):raise ValueError("invalid run id")
    estimate=len(TRACKS)*(TIMEOUT+STARTUP+TAIL)*RATE
    if estimate>budget:raise ValueError("insufficient budget")
    root=Path("runs")/run_id;root.mkdir(parents=True,exist_ok=False)
    atomic(root/"intent.json",dict(app_id=app.app_id,tracks=TRACKS,budget_target=budget,estimated_resource_cost=estimate,base_image=image_id,started_unix=time.time()))
    results=[]
    try:
        info=preflight.remote()
        if not all(info.values()):raise RuntimeError("CPU preflight failed")
        atomic(root/"preflight.json",info);print("CPU_PREFLIGHT_OK",info,flush=True)
        for r in probe.map(TRACKS,order_outputs=False,return_exceptions=True):
            if isinstance(r,BaseException):r={"fatal":repr(r)}
            results.append(r);atomic(root/"partial.json",results)
            print("RESULT",r.get("track"),len(r.get("rows",[])),r.get("fatal",""),flush=True)
    finally:atomic(root/"results.json",results)
    if len(results)!=len(TRACKS) or any(r.get("fatal") or not any(x.get("sampled_correct") for x in r.get("rows",[])) for r in results):
        raise RuntimeError("native probe incomplete; inspect results")
