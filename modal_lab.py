"""One bounded ephemeral Modal app."""
import json,os,re,time
from pathlib import Path
import modal
from lab_config import TRACKS,CPU,MEM_MIB,TIMEOUT,STARTUP,TAIL,MAX_CONTAINERS,validate_plan

app=modal.App("t4-optimization-m07")
image_id=os.getenv("T4_LAB_IMAGE_ID","im-QufbPbkJiY57ZDfoZ6eG0O")
image=modal.Image.from_id(image_id).add_local_python_source("t4lab","lab_config")

@app.function(image=image,gpu="T4",cpu=CPU,memory=MEM_MIB,min_containers=0,max_containers=MAX_CONTAINERS,buffer_containers=0,scaledown_window=TAIL,retries=0,single_use_containers=True,max_inputs=1,timeout=TIMEOUT,startup_timeout=STARTUP)
def probe(track):
    from t4lab import run
    try: return run(track)
    except Exception as e: return dict(track=track,fatal=f"{type(e).__name__}: {e}")

def atomic(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n");tmp.replace(path)

@app.local_entrypoint()
def main(run_id: str,budget: float=.25):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id): raise ValueError("invalid run id")
    estimate=validate_plan(budget)
    root=Path("runs")/run_id;root.mkdir(parents=True,exist_ok=False)
    atomic(root/"intent.json",dict(app_id=app.app_id,tracks=TRACKS,estimated_resource_cost=estimate,budget_target=budget,base_image=image_id,started_unix=time.time(),note="estimate, not hard spending cap"))
    results=[]
    try:
        for result in probe.map(TRACKS,order_outputs=False,return_exceptions=True):
            if isinstance(result,BaseException): result={"fatal":repr(result)}
            results.append(result);atomic(root/"partial.json",results)
            print("RESULT",result.get("track"),len(result.get("rows",[])),result.get("fatal",""),flush=True)
    finally:
        atomic(root/"results.json",results)
        print("ARCHIVE",root,"records",len(results),flush=True)
