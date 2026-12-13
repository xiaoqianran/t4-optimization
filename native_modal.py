"""Bounded native fallback; no PyTorch image build or model download."""
import hashlib,json,os,re,subprocess,tempfile,time,traceback
from pathlib import Path
import modal
from lab_config import RATE

from sm75_lab import M08_TRACKS, HOT_TRACKS
from memory_lab import TRACKS as M09_TRACKS, CHAIN_TRACKS
from attention_lab import TRACKS as M10_TRACKS
from int4_lab import TRACKS as M11_TRACKS
SUITES={"m07":("memory","compute"),"m08":M08_TRACKS,"m08h":HOT_TRACKS,"m09":M09_TRACKS,"m09c":CHAIN_TRACKS,"m10":M10_TRACKS,"m10r":M10_TRACKS,"m11":M11_TRACKS}
TIMEOUT,STARTUP,TAIL=75,25,5
app=modal.App("t4-optimization-native")
image_id=os.getenv("T4_LAB_NATIVE_IMAGE_ID","im-QufbPbkJiY57ZDfoZ6eG0O")
image=modal.Image.from_id(image_id).add_local_python_source("native_lab","lab_config","sm75_lab","memory_lab","attention_lab","int4_lab")

@app.function(image=image,cpu=1,memory=2048,max_containers=1,min_containers=0,scaledown_window=5,retries=0,timeout=45,startup_timeout=20,single_use_containers=True)
def preflight(suite,source=None,ref_source=None):
    import native_lab,sm75_lab,memory_lab
    result={"python_import":True,"ptx_sm75":".target sm_75" in native_lab.PTX,
            "mma_generation":all(sm75_lab.mma_ptx(k,c).count("mma.sync.aligned")==8 for k in sm75_lab.MMA for c in (1,4))}
    if suite in ("m09","m09c"):result["memory_ptx"]=memory_lab.cpu_preflight(chain=suite=="m09c")
    if suite in ("m10","m10r"):
        from attention_lab import cpu_preflight
        result["attention_cuda"]=cpu_preflight(source,ref_source)
    if suite=="m11":
        from int4_lab import cpu_preflight
        result["int4_cuda"]=cpu_preflight(source,ref_source)
    return result

@app.function(image=image,gpu="T4",cpu=1,memory=2048,max_containers=5,min_containers=0,buffer_containers=0,scaledown_window=TAIL,retries=0,timeout=TIMEOUT,startup_timeout=STARTUP,single_use_containers=True)
def probe_m11(payload):
    import traceback
    from int4_lab import run as int4_run
    try:
        return int4_run(payload["track"],payload["cubin"],payload["reference_binary"],payload["records"])
    except Exception as e:
        return {"track":payload.get("track"),"fatal":f"{type(e).__name__}: {e}","traceback":traceback.format_exc()[-5000:]}

@app.function(image=image,gpu="T4",cpu=1,memory=2048,max_containers=5,min_containers=0,buffer_containers=0,scaledown_window=TAIL,retries=0,timeout=TIMEOUT,startup_timeout=STARTUP,single_use_containers=True)
def probe(track,cubin=None,records=None,reference_binary=None,refine=False):
    from native_lab import run as legacy_run
    from sm75_lab import run as sm75_run
    from memory_lab import run as memory_run
    try:
        if track in M10_TRACKS:
            from attention_lab import run as attention_run
            return attention_run(track,cubin,records,reference_binary,refine=refine)
        if track in M09_TRACKS+CHAIN_TRACKS:return memory_run(track,cubin)
        if track in M11_TRACKS:
            from int4_lab import run as int4_run
            return int4_run(track,cubin,records,reference_binary)
        return (sm75_run if track in M08_TRACKS+HOT_TRACKS else legacy_run)(track)
    except Exception as e:return {"track":track,"fatal":f"{type(e).__name__}: {e}","traceback":traceback.format_exc()[-5000:]}

def atomic(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)

@app.local_entrypoint()
def main(run_id:str,budget:float=0.0,suite:str="m07"):
    from record_run import valid_row
    tracks=SUITES[suite]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_id):raise ValueError("invalid run id")
    estimate=len(tracks)*(TIMEOUT+STARTUP+TAIL)*RATE+70*(.0000131+2*.00000222)
    if budget<0 or (budget>0 and estimate>budget):raise ValueError("estimated expense exceeds explicit budget ceiling")
    root=Path("runs")/run_id;root.mkdir(parents=True,exist_ok=False)
    atomic(root/"intent.json",dict(app_id=app.app_id,tracks=tracks,budget_target=budget if budget>0 else None,budget_limit_enforced=budget>0,estimated_resource_cost=estimate,base_image=image_id,suite=suite,started_unix=time.time(),
        git_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ("native_lab.py","sm75_lab.py","memory_lab.py","attention_lab.py","kernels/attention.cu","kernels/attention_ref.cpp","int4_lab.py","kernels/int4.cu","kernels/int4_ref.cpp","native_modal.py","lab_config.py","run_modal.sh")},
        gpu_timeout_s=TIMEOUT,startup_timeout_s=STARTUP,price_note="estimated only, not hard cap"))
    results=[]
    try:
        records={};reference_binary=None;source=None;ref_source=None
        if suite in ("m10","m10r"):
            source=Path("kernels/attention.cu").read_text()
            ref_source=Path("kernels/attention_ref.cpp").read_text()
        if suite=="m11":
            source=Path("kernels/int4.cu").read_text()
            ref_source=Path("kernels/int4_ref.cpp").read_text()
        info=preflight.remote(suite,source,ref_source)
        if not all(info.values()):raise RuntimeError("CPU preflight failed")
        cubin=None
        if suite=="m09c":
            cubin=info["memory_ptx"]["modules"]["ldmatrix_mma"].pop("cubin")
        if suite in ("m10","m10r"):
            cubin=info["attention_cuda"].pop("cubin")
            reference_binary=info["attention_cuda"].pop("reference_binary")
            records=info["attention_cuda"].pop("references")
            atomic(root/"references.json",records)
            print("CPU_REFERENCES_READY",sum(map(len,records.values())),"cubin_bytes",len(cubin),"reference_exe_bytes",len(reference_binary),flush=True)
        if suite=="m11":
            cubin=info["int4_cuda"].pop("cubin_b64")
            reference_binary=info["int4_cuda"].pop("reference_binary_b64")
            records=info["int4_cuda"].pop("records")
            atomic(root/"references.json",records)
            print("CPU_REFERENCES_READY",sum(map(len,records.values())),"cubin_bytes",len(cubin),"reference_exe_bytes",len(reference_binary),flush=True)
        atomic(root/"preflight.json",info);print("CPU_PREFLIGHT_OK",info,flush=True)
        if suite=="m11":
            payloads=[dict(track=track,cubin=cubin,records=records.get(track),reference_binary=reference_binary) for track in tracks]
            iterator=probe_m11.map(payloads,order_outputs=False,return_exceptions=True)
        else:
            iterator=probe.map(tracks,[cubin if track=="ldmatrix_mma" or suite in ("m10","m10r") else None for track in tracks],[records.get(track) for track in tracks],[reference_binary for _ in tracks],[suite=="m10r" for _ in tracks],order_outputs=False,return_exceptions=True)
        for r in iterator:
            if isinstance(r,BaseException):r={"fatal":repr(r)}
            results.append(r);atomic(root/"partial.json",results)
            print("RESULT",r.get("track"),len(r.get("rows",[])),r.get("fatal",""),flush=True)
    finally:atomic(root/"results.json",results)
    if len(results)!=len(tracks) or any(r.get("fatal") or not r.get("rows") or any(not valid_row(x) for x in r["rows"]) for r in results):
        raise RuntimeError("native probe incomplete; inspect results")
