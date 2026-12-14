"""M10 reproducible Attention experiment, no Torch/NumPy or model downloads."""
import array
import ctypes as C
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from harness import validate_attention_case
from native_lab import Driver,bind,P,I,U32,U64
from sm75_lab import module,buffers,read,upload,hot_measure,attribute,telemetry

# q,k,d,query_heads,kv_heads,causal,seed. GQA maps consecutive query heads to a KV head.
CASES={
    "prefill_d64":((256,256,64,2,2,0,64),(1024,1024,64,2,2,0,65),(2048,2048,64,2,2,0,66)),
    "prefill_d96":((193,259,96,2,1,1,96),(512,512,96,2,2,0,97),(1024,1024,96,2,2,1,98)),
    "prefill_d128":((256,256,128,2,2,1,128),(1024,1024,128,2,2,1,129),(2048,2048,128,2,2,1,130)),
    "decode_gqa":((1,1024,128,8,2,1,75),(1,4096,128,8,2,1,76),(1,16384,128,8,2,1,77)),
}
TRACKS=tuple(CASES)
ATOL,RTOL=.0008,.005
SHA=lambda b:hashlib.sha256(b).hexdigest()
def round16(x):return (x+15)&~15

def inputs(case):
    q,k,d,h,g,causal,seed=case
    rng=random.Random(seed)
    table=[struct.pack("<e",(i%25-12)/8) for i in range(256)]
    lo,hi=bytes(x[0] for x in table),bytes(x[1] for x in table)
    def mat(rows,heads):
        parts=[]
        for _ in range(heads):
            x=rng.randbytes(rows*d)
            y=bytearray(len(x)*2);y[::2]=x.translate(lo);y[1::2]=x.translate(hi)
            parts.append(bytes(y)+bytes((round16(rows)-rows)*d*2))
        return b"".join(parts)
    return mat(q,h),mat(k,g),mat(k,g)

def compile_reference(exe,source=Path("kernels/attention_ref.cpp")):
    subprocess.run(["g++","-O3","-std=c++17","-fopenmp-simd",str(source),"-o",str(exe)],check=True,timeout=20)
def prepare(track,exe,keep_ref=True):
    data=[]
    for case in CASES[track]:
        validate_attention_case(case)
        raw=b"".join(inputs(case))
        start=time.monotonic()
        r=subprocess.run([str(exe),*map(str,case[:6])],input=raw,capture_output=True,check=True,timeout=25)
        assert len(r.stdout)==case[0]*case[2]*case[3]*4
        data.append(dict(case=case,input_sha256=SHA(raw),reference_sha256=SHA(r.stdout),
                         cpu_reference_s=time.monotonic()-start))
        if keep_ref:data[-1]["ref"]=r.stdout
    return data

def cpu_preflight(source,ref_source):
    nvcc=shutil.which("nvcc")
    if not nvcc or not shutil.which("cuobjdump"):raise RuntimeError("pinned image lacks nvcc/cuobjdump; no GPU allocation")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"attention.cu";b=Path(tmp)/"attention.cubin";p.write_text(source)
        cmd=[nvcc,"--cubin","-arch=sm_75","-O3","-std=c++17","-Xptxas=-v",str(p),"-o",str(b)]
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=35)
        if r.returncode:raise RuntimeError("nvcc: "+r.stderr[-4000:])
        q=subprocess.run(["cuobjdump","--dump-sass",str(b)],capture_output=True,text=True,check=True,timeout=5)
        counts={k:q.stdout.count(k) for k in ("HMMA","LDSM")}
        if not counts["HMMA"]:raise RuntimeError("missing Tensor Core SASS in compiled cubin")
        binary=b.read_bytes()
        rp=Path(tmp)/"ref.cpp";rp.write_text(ref_source)
        exe=Path(tmp)/"reference";compile_reference(exe,rp)
        reference_binary=exe.read_bytes()
        references={t:prepare(t,exe,keep_ref=False) for t in TRACKS}
        return dict(reference_binary=reference_binary,reference_binary_sha256=SHA(reference_binary),references=references,cubin=binary,cubin_sha256=SHA(binary),source_sha256=SHA(source.encode()),static_sass_counts=counts,
                    nvcc_version=subprocess.check_output([nvcc,"--version"],text=True).strip(),
                    compile_log=r.stderr[-8000:])

def kernel(d,f,bx,by,threads,args):
    params=(P*len(args))(*(C.cast(C.byref(x),P) for x in args))
    d.launch(f,bx,by,1,threads,1,1,0,None,params,None)

def compare(got,ref):
    x=array.array("f");y=array.array("f");x.frombytes(got);y.frombytes(ref)
    if len(x)!=len(y) or not x:raise ValueError("output length")
    worst=ss=refss=0.;bad=0;maxratio=0.
    for a,b in zip(x,y):
        if not math.isfinite(a) or not math.isfinite(b):
            bad+=1;continue
        e=abs(a-b);worst=max(worst,e);ss+=e*e;refss+=b*b
        ratio=e/(ATOL+RTOL*abs(b));maxratio=max(maxratio,ratio)
        bad+=ratio>1
    return dict(full_correct=bad==0,sampled_correct=bad==0,checked_elements=len(y),bad_elements=bad,
                max_abs_error=worst,rmse=math.sqrt(ss/len(y)),normalized_rmse=math.sqrt(ss/max(refss,1e-30)),
                max_tolerance_ratio=maxratio,atol=ATOL,rtol=RTOL)

def ptr_table(d,ptrs,address):
    upload(d,address,struct.pack("<"+"Q"*len(ptrs),*ptrs))

def experiment(d,fs,case_record,cubin_sha,decode,refine=False):
    q,k,dim,h,g,causal,seed=case_record["case"];qp,kp=round16(q),round16(k)
    raw=inputs(case_record["case"]);ref=case_record["ref"]
    if SHA(b"".join(raw))!=case_record["input_sha256"] or SHA(ref)!=case_record["reference_sha256"]:
        raise RuntimeError("reference/input digest mismatch")
    rows=[];float4=C.c_float
    # Query/head layout, contiguous padded QKV; exact same data/shape for all variants.
    score_bytes=4*h*q*k;prob_bytes=2*h*q*k;out_bytes=4*h*q*dim
    lib=C.CDLL("libcublas.so.12")
    create=bind(lib,"cublasCreate_v2",[C.POINTER(P)]);destroy=bind(lib,"cublasDestroy_v2",[P])
    gemm=bind(lib,"cublasGemmBatchedEx",[P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I,I])
    handle=P();create(C.byref(handle))
    split_scratch=4*h*q*(64 if refine else 32)*(dim+2) if decode else 4
    try:
        with buffers(d,*map(len,raw),out_bytes,score_bytes,prob_bytes,split_scratch,*([8*h]*6)) as ptrs:
            Q,K,V,O,S,Prob,Partial,*tables=ptrs
            for ptr,b in zip((Q,K,V),raw):upload(d,ptr,b)
            for table,ps in zip(tables,[
                [K+(i//(h//g))*kp*dim*2 for i in range(h)],
                [Q+i*qp*dim*2 for i in range(h)],
                [S+i*q*k*4 for i in range(h)],
                [V+(i//(h//g))*kp*dim*2 for i in range(h)],
                [Prob+i*q*k*2 for i in range(h)],
                [O+i*q*dim*4 for i in range(h)]]):ptr_table(d,ps,table)
            a,b,c,v,p,o=tables
            scale=float4(1/math.sqrt(dim));one=float4(1.);zero=float4(0.)
            def qk():
                gemm(handle,1,0,k,q,dim,C.byref(scale),P(a),2,dim,P(b),2,dim,C.byref(zero),P(c),0,k,h,68,-1)
            def softmax():
                kernel(d,fs["material_softmax"],h*q,1,128,[U64(S),U64(Prob),U32(q),U32(k),U32(h),U32(causal)])
            def pv():
                gemm(handle,0,0,dim,q,k,C.byref(one),P(v),2,dim,P(p),2,k,C.byref(zero),P(o),0,dim,h,68,-1)
            def material():
                qk();softmax();pv()
            def wmma(kind="wmma"):
                kernel(d,fs["online_"+kind+"_"+str(dim)],(q+15)//16,h,32,
                       [U64(Q),U64(K),U64(V),U64(O),U32(q),U32(k),U32(h),U32(g),U32(causal),scale])
            def split(splits):
                kernel(d,fs["decode_tile"],h*q,splits,128,
                       [U64(Q),U64(K),U64(V),U64(O),U64(Partial),U32(q),U32(k),U32(dim),U32(h),U32(g),U32(causal),U32(splits),scale])
                if splits>1:kernel(d,fs["decode_merge"],h*q,1,128,[U64(Partial),U64(O),U32(dim),U32(splits)])
            variants=["materialized","online_wmma"] if not decode else ["materialized","split1","split8","split32"]
            if refine:
                variants=["materialized","online_wmma","online_mma"] if not decode else ["materialized","split8","split16","split32"]+(["split64"] if k>=2048 else [])
            for phase,variant in enumerate(variants+variants[::-1]):
                if variant=="materialized":fn=material
                elif variant=="online_wmma":fn=wmma
                elif variant=="online_mma":fn=lambda:wmma("mma")
                else:
                    splits=int(variant[5:]);fn=lambda:split(splits)
                d.memset(O,0x7fc00000,out_bytes//4)
                fn();d.sync();metrics=compare(read(d,O,out_bytes),ref)
                scratch=score_bytes+prob_bytes+6*8*h if variant=="materialized" else (
                    4*h*q*splits*(dim+2) if variant.startswith("split") and splits>1 else 0)
                row=dict(name="attention_forward",variant=variant,phase=phase,shape=[q,k,dim,h,g],causal=bool(causal),seed=seed,
                         input_sha256=case_record["input_sha256"],reference_sha256=case_record["reference_sha256"],
                         loaded_cubin_sha256=cubin_sha,logical_global_workspace_bytes=scratch,
                         input_padded_bytes=sum(map(len,raw)),score_dtype="fp32",
                         probability_dtype="fp32" if variant.startswith("split") else "fp16",
                         output_dtype="fp32",**metrics)
                if not metrics["full_correct"]:
                    rows.append(dict(row,error="reference tolerance failed"));continue
                r=hot_measure(d,fn,warm_s=.30,inner=4,batch=4)
                if variant=="materialized":
                    # Stage timing after whole-chain timing, descriptive, not summed.
                    row["stage_ms"]={name:d.measure(f,inner=4)["ms"] for name,f in (("qk",qk),("softmax",softmax),("pv",pv))}
                row.update(r);rows.append(row)
    finally:destroy(handle)
    return rows

def run(track,cubin,records,reference_binary,refine=False):
    if track not in TRACKS or not cubin or not records or not reference_binary:raise ValueError("missing prepared M10 input")
    if [tuple(x["case"]) for x in records]!=list(CASES[track]):raise ValueError("case order")
    start=time.time();d=Driver();before=telemetry();measured_start=time.time();rows=[]
    try:
        names=["material_softmax","online_wmma_64","online_wmma_96","online_wmma_128","decode_tile","decode_merge"]
        if refine:names.extend(["online_mma_64","online_mma_96","online_mma_128"])
        digest=SHA(cubin)
        with tempfile.TemporaryDirectory() as tmp,module(d,cubin,names) as fs:
            exe=Path(tmp)/"reference";exe.write_bytes(reference_binary);exe.chmod(0o700)
            regenerated=prepare(track,exe)
            for record,actual in zip(records,regenerated):
                if record["input_sha256"]!=actual["input_sha256"] or record["reference_sha256"]!=actual["reference_sha256"]:
                    raise RuntimeError("CPU reference reconstruction digest mismatch")
                rows.extend(experiment(d,fs,actual,digest,track=="decode_gqa",refine=refine))
        return dict(track=track,started_unix=start,measured_start_unix=measured_start,measured_end_unix=time.time(),
                    reference_binary_sha256=SHA(reference_binary),task_id=os.getenv("MODAL_TASK_ID"),telemetry_before=before,telemetry_after=telemetry(),**d.props,rows=rows)
    finally:d.close()

