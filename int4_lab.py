"""M11 low-bit GEMM and SVDQuant mechanism probes for SM75."""
import array
import base64
import ctypes as C
import hashlib
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from harness import validate_int4_case
from native_lab import Driver,bind,P,I,U32,U64
from sm75_lab import module,buffers,read,upload,hot_measure,telemetry

CASES={
    "w4a16":((16,128,1024,75),(64,128,4096,76),(256,256,4096,77)),
    "w4a4":((16,128,1024,85),(64,128,4096,86),(256,256,4096,87)),
    "pack":((16,128,1024,95),(64,128,4096,96),(256,256,4096,97)),
    "svd_lora":((16,128,1024,105),(64,128,4096,106),(256,256,4096,107)),
}
TRACKS=tuple(CASES)
ATOL16,RTOL16=.002,.01
ATOL4,RTOL4=.001,.01
SHA=lambda b:hashlib.sha256(b).hexdigest()

def as_bytes(value):
    if isinstance(value,bytes):return value
    if isinstance(value,(bytearray,memoryview)):return bytes(value)
    if isinstance(value,list):return bytes(value)
    if isinstance(value,str):return base64.b64decode(value,validate=True)
    raise TypeError(f"expected binary artifact, got {type(value).__name__}")

def cpu_preflight(source,ref_source):
    nvcc=shutil.which("nvcc")
    if not nvcc or not shutil.which("cuobjdump") or not shutil.which("g++"):
        raise RuntimeError("pinned image lacks nvcc/cuobjdump/g++; no GPU allocation")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"int4.cu";b=Path(tmp)/"int4.cubin";p.write_text(source)
        cmd=[nvcc,"--cubin","-arch=sm_75","-O3","-std=c++17","-Xptxas=-v",str(p),"-o",str(b)]
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=35)
        if r.returncode:raise RuntimeError("nvcc: "+r.stderr[-5000:])
        q=subprocess.run(["cuobjdump","--dump-sass",str(b)],capture_output=True,text=True,check=True,timeout=6)
        counts={x:q.stdout.count(x) for x in ("IMMA","HMMA","LDSM")}
        if not counts["IMMA"] or not counts["HMMA"]:
            raise RuntimeError(f"missing expected Turing tensor instructions: {counts}")
        binary=b.read_bytes()
        rp=Path(tmp)/"reference.cpp";rp.write_text(ref_source)
        exe=Path(tmp)/"int4_reference"
        cr=subprocess.run(["g++","-O3","-std=c++17",str(rp),"-o",str(exe)],capture_output=True,text=True,timeout=20)
        if cr.returncode:raise RuntimeError("g++ reference: "+cr.stderr[-2000:])
        records={}
        for track,cases in CASES.items():
            for case in cases:validate_int4_case(case)
            records[track]=[]
            for case in cases:
                raw=subprocess.run([str(exe),*map(str,case)],capture_output=True,check=True,timeout=20).stdout
                fixture=parse_fixture(raw)
                records[track].append(dict(case=list(case),fixture_sha256=SHA(raw),
                    a_sha256=SHA(fixture["a"]),w_sha256=SHA(fixture["w"]),
                    qa_sha256=SHA(fixture["qa"]),qw_sha256=SHA(fixture["qw"]),
                    ref16_sha256=SHA(fixture["ref16"]),ref44_sha256=SHA(fixture["ref44"]),
                    refdown_sha256=SHA(fixture["refdown"]),refsvd_sha256=SHA(fixture["refsvd"]),
                    fixture_bytes=len(raw)))
        reference_binary=exe.read_bytes()
        return dict(cubin_b64=base64.b64encode(binary).decode("ascii"),cubin_sha256=SHA(binary),
                    source_sha256=SHA(source.encode()),
                    reference_binary_b64=base64.b64encode(reference_binary).decode("ascii"),
                    reference_binary_sha256=SHA(reference_binary),
                    nvcc_version=subprocess.check_output([nvcc,"--version"],text=True).strip(),
                    static_sass_counts=counts,compile_log=r.stderr[-9000:],records=records)

def parse_fixture(raw):
    if raw[:8]!=b"T4M11V1\0":raise ValueError("bad fixture magic")
    m,n,k,rank,seed=struct.unpack_from("<5I",raw,8);groups=k//64;off=28
    def take(size):
        nonlocal off
        x=raw[off:off+size]
        if len(x)!=size:raise ValueError("truncated fixture")
        off+=size;return x
    a=take(m*k*2);w=take(n*k*2);l1=take(k*rank*2);l2=take(n*rank*2)
    qa=take(m*k//2);qw=take(n*k//2)
    sa=take(m*groups*4);sw=take(n*groups*4)
    ref16=take(m*n*4);ref44=take(m*n*4);refdown=take(m*rank*4);refsvd=take(m*n*4)
    if off!=len(raw):raise ValueError("fixture trailing bytes")
    return dict(m=m,n=n,k=k,rank=rank,seed=seed,groups=groups,a=a,w=w,l1=l1,l2=l2,
                qa=qa,qw=qw,sa=sa,sw=sw,ref16=ref16,ref44=ref44,refdown=refdown,refsvd=refsvd)

def dequant_reference(qpacked,scales,rows,k):
    groups=k//64;qs=list(qpacked);ss=struct.unpack("<"+"f"*(rows*groups),scales)
    out=bytearray(rows*k*2)
    for r in range(rows):
        for j in range(k):
            b=qs[r*(k//2)+j//2];q=((b>>4) if j&1 else (b&15));q=(q^8)-8
            struct.pack_into("<e",out,(r*k+j)*2,q*ss[r*groups+j//64])
    return bytes(out)

def compare(got,ref,atol=ATOL16,rtol=RTOL16):
    x=array.array("f");y=array.array("f");x.frombytes(got);y.frombytes(ref)
    if len(x)!=len(y) or not x:raise ValueError("output length")
    worst=rmse=refss=0.0;bad=0;ratio=0.0
    for a,b in zip(x,y):
        if not math.isfinite(a) or not math.isfinite(b):bad+=1;continue
        e=abs(a-b);worst=max(worst,e);rmse+=e*e;refss+=b*b
        t=e/(atol+rtol*abs(b));ratio=max(ratio,t);bad+=t>1
    return dict(full_correct=bad==0,sampled_correct=bad==0,checked_elements=len(y),bad_elements=bad,
                max_abs_error=worst,rmse=math.sqrt(rmse/len(y)),
                normalized_rmse=math.sqrt(rmse/max(refss,1e-30)),max_tolerance_ratio=ratio,atol=atol,rtol=rtol)

def kernel(d,f,gx,gy,threads,args):
    params=(P*len(args))(*(C.cast(C.byref(x),P) for x in args))
    d.launch(f,gx,gy,1,threads,1,1,0,None,params,None)
def launch1(d,f,n,args,threads=256):
    params=(P*len(args))(*(C.cast(C.byref(x),P) for x in args))
    d.launch(f,(n+threads-1)//threads,1,1,threads,1,1,0,None,params,None)
def quantize(d,f,src,packed,scales,rows,k):
    kernel(d,f,k//64,rows,64,[U64(src),U64(packed),U64(scales),U32(rows),U32(k)])
def dequant(d,f,packed,scales,out,rows,k):
    launch1(d,f,rows*k,[U64(packed),U64(scales),U64(out),U32(rows),U32(k)])
def gemm44(d,f,qa,qw,sa,sw,out,m,n,k):
    kernel(d,f,m//8,n//8,32,[U64(qa),U64(qw),U64(sa),U64(sw),U64(out),U32(m),U32(n),U32(k)])
def gemm16(d,f,a,qw,sw,out,m,n,k):
    kernel(d,f,m//16,n//8,32,[U64(a),U64(qw),U64(sw),U64(out),U32(m),U32(n),U32(k)])

def make_cublas():
    lib=C.CDLL("libcublas.so.12")
    create=bind(lib,"cublasCreate_v2",[C.POINTER(P)])
    destroy=bind(lib,"cublasDestroy_v2",[P])
    gemm=bind(lib,"cublasGemmEx",[P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I])
    sgemm=bind(lib,"cublasSgemm_v2",[P,I,I,I,I,I,P,P,I,P,I,P,P,I])
    h=P();create(C.byref(h))
    return h,destroy,gemm,sgemm

def cublas_w4a16(gemm,h,wdeq,a,out,m,n,k):
    alpha,beta=C.c_float(1),C.c_float(0)
    gemm(h,1,0,n,m,k,C.byref(alpha),P(wdeq),2,k,P(a),2,k,C.byref(beta),P(out),0,n,68,-1)
def cublas_down(gemm,h,l1,a,down,m,k,rank):
    alpha,beta=C.c_float(1),C.c_float(0)
    gemm(h,0,0,rank,m,k,C.byref(alpha),P(l1),2,rank,P(a),2,k,C.byref(beta),P(down),0,rank,68,-1)
def cublas_up(sgemm,h,l2f,down,lora,m,n,rank):
    alpha,beta=C.c_float(1),C.c_float(0)
    sgemm(h,1,0,n,m,rank,C.byref(alpha),P(l2f),rank,P(down),rank,C.byref(beta),P(lora),n)

def run_track(d,fs,track,record,fixture,cubin_sha):
    m,n,k,r=fixture["m"],fixture["n"],fixture["k"],fixture["rank"]
    groups=k//64;qa_bytes=m*k//2;qw_bytes=n*k//2
    out_bytes=m*n*4;down_bytes=m*r*4
    sizes=[len(fixture["a"]),len(fixture["w"]),len(fixture["l1"]),len(fixture["l2"]),
           qa_bytes,qw_bytes,m*groups*4,n*groups*4,
           n*k*2,out_bytes,down_bytes,m*groups*r*4,n*r*4,out_bytes]
    h,destroy,gemm,sgemm=make_cublas()
    rows=[]
    try:
        with buffers(d,*sizes) as p:
            A,W,L1,L2,QA,QW,SA,SW,WDEQ,O,DOWN,PARTIAL,L2F,LORA=p
            for ptr,key in [(A,"a"),(W,"w"),(L1,"l1"),(L2,"l2")]:
                upload(d,ptr,fixture[key])
            quantize(d,fs["quantize_rows"],W,QW,SW,n,k);d.sync()
            if read(d,QW,qw_bytes)!=fixture["qw"] or read(d,SW,n*groups*4)!=fixture["sw"]:
                raise RuntimeError("full weight quantization/scale mismatch")
            dequant(d,fs["dequantize_w4"],QW,SW,WDEQ,n,k);d.sync()
            wdeq_ref=dequant_reference(fixture["qw"],fixture["sw"],n,k)
            if read(d,WDEQ,n*k*2)!=wdeq_ref:raise RuntimeError("full W4A16 dequantization mismatch")
            def qweight():quantize(d,fs["quantize_rows"],W,QW,SW,n,k)
            def qactivation():quantize(d,fs["quantize_rows"],A,QA,SA,m,k)
            def dequant_weight():dequant(d,fs["dequantize_w4"],QW,SW,WDEQ,n,k)
            def baseline16():cublas_w4a16(gemm,h,WDEQ,A,O,m,n,k)
            def fused16():gemm16(d,fs["gemm_w4a16_fused"],A,QW,SW,O,m,n,k)
            def gemm44_fn():gemm44(d,fs["gemm_w4a4_sm75"],QA,QW,SA,SW,O,m,n,k)
            def fused_down():
                kernel(d,fs["fused_quantize_lora_down"],groups,m,64,
                       [U64(A),U64(L1),U64(QA),U64(SA),U64(PARTIAL),U32(m),U32(k),U32(r)])
                launch1(d,fs["reduce_lora_down"],m*r,[U64(PARTIAL),U64(DOWN),U32(m),U32(groups),U32(r)])
            def separate_down():
                qactivation();cublas_down(gemm,h,L1,A,DOWN,m,k,r)
            def lora_up():
                launch1(d,fs["half_to_float_kernel"],n*r,[U64(L2),U64(L2F),U32(n*r)])
                cublas_up(sgemm,h,L2F,DOWN,LORA,m,n,r)
            def add_lora():launch1(d,fs["add_kernel"],m*n,[U64(O),U64(LORA),U32(m*n)])
            def full_svd_fused():
                fused_down();gemm44_fn();lora_up();add_lora()
            def full_svd_separate():
                separate_down();gemm44_fn();lora_up();add_lora()
            if track=="pack":
                for phase,variant in enumerate(("quantize_a","quantize_w","dequantize_w","dequantize_a")*2):
                    if variant=="quantize_a":fn=qactivation;refbytes,refdata=m*k//2,fixture["qa"]
                    elif variant=="quantize_w":fn=qweight;refbytes,refdata=n*k//2,fixture["qw"]
                    elif variant=="dequantize_w":fn=dequant_weight;refbytes,refdata=n*k*2,wdeq_ref
                    else:fn=lambda:dequant(d,fs["dequantize_w4"],QA,SA,WDEQ,m,k);refbytes,refdata=m*k*2,dequant_reference(fixture["qa"],fixture["sa"],m,k)
                    fn();d.sync()
                    target=QA if variant=="quantize_a" else QW if variant=="quantize_w" else WDEQ
                    if read(d,target,refbytes)!=refdata:raise RuntimeError(f"{variant} full output mismatch")
                    t=hot_measure(d,fn,warm_s=.20,inner=8,batch=4)
                    rows.append(dict(name=variant,phase=phase,shape=[m,n,k],full_correct=True,
                                     checked_elements=(m if variant.endswith("_a") else n)*k,
                                     output_sha256=SHA(refdata),**t))
            elif track=="w4a16":
                for phase,variant in enumerate(("baseline_gemm","fused_w4a16","fused_w4a16","baseline_gemm")):
                    fn=baseline16 if variant=="baseline_gemm" else fused16
                    fn();d.sync();metrics=compare(read(d,O,out_bytes),fixture["ref16"])
                    if not metrics["full_correct"]:raise RuntimeError(f"{variant} numeric mismatch: {metrics}")
                    t=hot_measure(d,fn,warm_s=.20,inner=8,batch=4)
                    rows.append(dict(name=variant,phase=phase,shape=[m,n,k],dequantized_weight_bytes=n*k*2,
                                     **metrics,**t))
                for phase,variant in enumerate(("dequant_plus_gemm","fused_w4a16","fused_w4a16","dequant_plus_gemm")):
                    fn=(lambda:(dequant_weight(),baseline16())) if variant=="dequant_plus_gemm" else fused16
                    fn();d.sync();metrics=compare(read(d,O,out_bytes),fixture["ref16"])
                    if not metrics["full_correct"]:raise RuntimeError(f"{variant} chain mismatch: {metrics}")
                    t=hot_measure(d,fn,warm_s=.20,inner=8,batch=4)
                    rows.append(dict(name=variant+"_full_chain",phase=phase,shape=[m,n,k],
                                     **metrics,**t))
            elif track=="w4a4":
                qactivation();d.sync()
                if read(d,QA,qa_bytes)!=fixture["qa"] or read(d,SA,m*groups*4)!=fixture["sa"]:
                    raise RuntimeError("full activation quantization mismatch")
                variants=("w4a4_gemm","w4a4_gemm","quant_a_plus_gemm","quant_a_plus_gemm")
                for phase,variant in enumerate(variants):
                    fn=gemm44_fn if variant=="w4a4_gemm" else lambda:(qactivation(),gemm44_fn())
                    fn();d.sync();metrics=compare(read(d,O,out_bytes),fixture["ref44"],ATOL4,RTOL4)
                    if not metrics["full_correct"]:raise RuntimeError(f"{variant} mismatch: {metrics}")
                    if variant=="quant_a_plus_gemm" and (read(d,QA,qa_bytes)!=fixture["qa"] or read(d,SA,m*groups*4)!=fixture["sa"]):
                        raise RuntimeError("full activation quantization mismatch")
                    t=hot_measure(d,fn,warm_s=.20,inner=8,batch=4)
                    rows.append(dict(name=variant,phase=phase,shape=[m,n,k],**metrics,**t))
            elif track=="svd_lora":
                for phase,variant in enumerate(("separate_quant_down","fused_quant_down","fused_quant_down","separate_quant_down")):
                    fn=separate_down if variant=="separate_quant_down" else fused_down
                    fn();d.sync();metrics=compare(read(d,DOWN,down_bytes),fixture["refdown"],.001,.01)
                    if not metrics["full_correct"]:raise RuntimeError(f"{variant} down mismatch: {metrics}")
                    if read(d,QA,qa_bytes)!=fixture["qa"] or read(d,SA,m*groups*4)!=fixture["sa"]:
                        raise RuntimeError("fused SVD activation quantization mismatch")
                    t=hot_measure(d,fn,warm_s=.20,inner=4,batch=4)
                    rows.append(dict(name=variant,phase=phase,shape=[m,n,k],rank=r,**metrics,**t))
                for phase,variant in enumerate(("svd_separate","svd_fused","svd_fused","svd_separate")):
                    fn=full_svd_separate if variant=="svd_separate" else full_svd_fused
                    fn();d.sync();metrics=compare(read(d,O,out_bytes),fixture["refsvd"],.003,.015)
                    if not metrics["full_correct"]:raise RuntimeError(f"{variant} full chain mismatch: {metrics}")
                    t=hot_measure(d,fn,warm_s=.20,inner=4,batch=4)
                    rows.append(dict(name=variant,phase=phase,shape=[m,n,k],rank=r,**metrics,**t))
            else:raise ValueError(track)
            for row in rows:
                if row.get("shape")==[m,n,k]:
                    row.update(fixture_sha256=record["fixture_sha256"],a_sha256=record["a_sha256"],
                               w_sha256=record["w_sha256"],cubin_sha256=cubin_sha,
                               gpu_shape=[m,n,k],group_size=64)
    finally:destroy(h)
    return rows

def run(track,cubin,reference_binary,records):
    cubin=as_bytes(cubin)
    reference_binary=as_bytes(reference_binary)
    if track not in TRACKS or not cubin or not reference_binary or not records:raise ValueError("missing M11 CPU artifacts")
    start=time.time();d=Driver();before=telemetry();measured_start=time.time();rows=[]
    try:
        names=["quantize_rows","dequantize_w4","gemm_w4a4_sm75","gemm_w4a16_fused",
               "fused_quantize_lora_down","reduce_lora_down","half_to_float_kernel","add_kernel"]
        with tempfile.TemporaryDirectory() as tmp,module(d,cubin,names) as fs:
            exe=Path(tmp)/"reference";exe.write_bytes(reference_binary);exe.chmod(0o700)
            for record in records:
                raw=subprocess.run([str(exe),*map(str,record["case"])],capture_output=True,check=True,timeout=25).stdout
                if SHA(raw)!=record["fixture_sha256"]:raise RuntimeError("reference fixture digest mismatch")
                fixture=parse_fixture(raw)
                rows.extend(run_track(d,fs,track,record,fixture,SHA(cubin)))
        return dict(track=track,started_unix=start,measured_start_unix=measured_start,
                    measured_end_unix=time.time(),task_id=os.getenv("MODAL_TASK_ID"),
                    telemetry_before=before,telemetry_after=telemetry(),**d.props,rows=rows)
    finally:d.close()

