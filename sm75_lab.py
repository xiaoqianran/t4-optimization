"""M08: controlled SM75 mechanism probes, using the existing Driver API."""
import array
import ctypes as C
import json
import os
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager, nullcontext

from native_lab import Driver, bind, P, I, U32, U64, SZ

MMA = {
    "fp16": ((16, 8, 8), 4, "f32.f16.f16.f32", 16),
    "int8": ((8, 8, 16), 2, "satfinite.s32.s8.s8.s32", 8),
    "int4": ((8, 8, 32), 2, "satfinite.s32.s4.s4.s32", 4),
}
M08_TRACKS = ("mma_fp16", "mma_int8", "mma_int4", "gemm_layout", "fusion")
HOT_TRACKS = ("hot_mma_fp16", "hot_mma_int8", "hot_mma_int4", "transpose_cost")
TRACKS = M08_TRACKS + HOT_TRACKS
HEADER = ".version 7.0\n.target sm_75\n.address_size 64\n"

def packed(values, bits):
    if bits == 16:
        return struct.unpack("<I", struct.pack("<2e", *values))[0]
    return sum((v & ((1 << bits) - 1)) << (i * bits) for i, v in enumerate(values))

def patterns(bits):
    return {
        16: [([1, 2], [2, 3]), ([-2, 3], [1, -2])],
        8: [([1, -2, 3, 4], [2, 3, -1, 1]), ([-3, 1, -2, 4], [2, -1, 3, 1])],
        4: [([1, -2, 3, -4, 2, -1, 4, -3], [2, 3, -1, 1, -2, 4, -3, -1]),
            ([-3, 1, -2, 4, 3, 2, -4, 1], [2, -1, 3, 1, -2, -3, 1, 2])],
    }[bits]

def mma_ptx(dtype, chains):
    """Eight instructions per loop, with 1 or 4 independent accumulators."""
    if chains not in (1, 4):
        raise ValueError(chains)
    shape, nr, suffix, bits = MMA[dtype]
    typ = "f32" if bits == 16 else "s32"
    num = nr * chains
    groups = ["{" + ",".join(f"%c{j}" for j in range(i*nr, (i+1)*nr)) + "}" for i in range(chains)]
    # All lanes take the same branch and provide packed, runtime-loaded operands.
    aa = "{%a,%a}" if bits == 16 else "{%a}"
    instr = [f"mma.sync.aligned.m{shape[0]}n{shape[1]}k{shape[2]}.row.col.{suffix} {groups[i%chains]},{aa},{{%b}},{groups[i%chains]};" for i in range(8)]
    zero = "0f00000000" if bits == 16 else "0"
    init = [f"mov.{typ} %c{i},{zero};" for i in range(num)]
    stores = [f"st.global.{typ} [%addr+{4*i}],%c{i};" for i in range(num)]
    return HEADER + "\n".join([
        ".visible .entry probe(.param .u64 out,.param .b32 a,.param .b32 b,.param .u32 loops) {",
        ".reg .pred %p; .reg .b32 %r<6>,%a,%b; .reg .b64 %d,%addr;",
        f".reg .{typ} %c<{num}>;",
        "ld.param.b32 %a,[a]; ld.param.b32 %b,[b]; ld.param.u32 %r0,[loops];",
        *init, "LOOP:", *instr, "sub.u32 %r0,%r0,1; setp.ne.u32 %p,%r0,0; @%p bra LOOP;",
        "mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ntid.x; mov.u32 %r3,%tid.x;",
        "mad.lo.u32 %r4,%r1,%r2,%r3;",
        f"mul.wide.u32 %d,%r4,{4*num}; ld.param.u64 %addr,[out]; add.u64 %addr,%addr,%d;",
        *stores, "ret; }"])

@contextmanager
def module(d, code, names):
    m=P()
    d.moduleload(C.byref(m), C.create_string_buffer(code.encode() if isinstance(code,str) else code))
    try:
        fs={}
        for name in names:
            f=P();d.moduleget(C.byref(f),m,name.encode());fs[name]=f
        yield fs
    finally:
        d.moduleunload(m)

@contextmanager
def buffers(d, *sizes):
    ptrs=[]
    try:
        for size in sizes:
            ptrs.append(d.mem(size))
        yield ptrs
    finally:
        for ptr in reversed(ptrs):
            d.free(ptr)

def launch(d,f,blocks,threads,args):
    params=(P*len(args))(*(C.cast(C.byref(x),P) for x in args))
    d.launch(f,blocks,1,1,threads,1,1,0,None,params,None)

def read(d,ptr,size):
    b=C.create_string_buffer(size)
    d.dtoh(b,ptr,size)
    return b.raw

def upload(d,ptr,raw):
    h2d=bind(C.CDLL("libcuda.so.1"),"cuMemcpyHtoD_v2",[U64,P,SZ])
    h2d(ptr,C.create_string_buffer(raw),len(raw))

def attribute(f, attr):
    value=I()
    bind(C.CDLL("libcuda.so.1"),"cuFuncGetAttribute",[C.POINTER(I),I,P])(C.byref(value),attr,f)
    return value.value

def hot_measure(d,fn,warm_s=2.0,inner=128,batch=32):
    """Sustained, same-card warm-up without clock or power forcing."""
    proc=None
    fields="timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,pstate"
    with tempfile.TemporaryFile() as log:
        try:
            proc=subprocess.Popen(["nvidia-smi","--query-gpu="+fields,
                                   "--format=csv,noheader,nounits","--loop-ms=100"],
                                   stdout=log,stderr=subprocess.DEVNULL)
        except OSError:
            pass
        start=time.monotonic()
        started_unix=time.time()
        launches=0
        try:
            while time.monotonic()-start < warm_s:
                for _ in range(batch): fn()
                d.sync();launches+=batch
            warm_elapsed=time.monotonic()-start
            measurement_start=time.time()
            r=d.measure(fn,inner=inner)
            measurement_end=time.time()
        finally:
            if proc is not None:
                if proc.poll() is None: proc.terminate()
                try:proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill();proc.wait()
        log.seek(0)
        samples=log.read().decode(errors="replace").splitlines()
    return dict(**r,warmup_s=warm_elapsed,warmup_launches=launches,
                warm_started_unix=started_unix,measurement_start_unix=measurement_start,
                measurement_end_unix=measurement_end,telemetry_fields=fields.split(","),
                in_window_telemetry=samples)

def mma(d,dtype,hot=False):
    shape,nr,_,bits=MMA[dtype]
    blocks,threads,loops=320,128,512
    rows=[]
    # ABBA on the same GPU; both variants do exactly eight MMA per loop.
    for phase,chains in enumerate((1,4,4,1)):
        num=nr*chains; total=blocks*threads*num
        with module(d,mma_ptx(dtype,chains),["probe"]) as fs, buffers(d,total*4) as (out,):
            f=fs["probe"]
            expected_list=[]
            for a,b in patterns(bits):
                va,vb=packed(a,bits),packed(b,bits)
                dot=sum(x*y for x,y in zip(a,b))*(shape[2]//len(a))
                expected=dot*loops*8//chains
                args=[U64(out),U32(va),U32(vb),U32(loops)]
                fn=lambda:launch(d,f,blocks,threads,args)
                fn();d.sync()
                pattern=struct.pack("<f" if bits==16 else "<i",expected)
                if read(d,out,total*4)!=pattern*total:
                    raise RuntimeError(f"{dtype} chain={chains} full fragment check failed, expected {expected}")
                expected_list.append(expected)
            short=d.measure(fn,inner=4)
            r=hot_measure(d,fn) if hot else short
            ops=blocks*(threads//32)*loops*8*2*shape[0]*shape[1]*shape[2]
            rows.append(dict(name="register_mma",dtype=dtype,phase=phase,chains=chains,
                             tile=shape,blocks=blocks,threads=threads,loops=loops,
                             logical_ops=ops,tera_ops=ops/(r["ms"]*1e9),
                             full_correct=True,sampled_correct=True,checked_elements=total*2,
                             expected=expected_list,registers_per_thread=attribute(f,4),
                             local_bytes_per_thread=attribute(f,3),
                             short_probe_ms=short["ms"],short_probe_tera_ops=ops/(short["ms"]*1e9),
                             hot=hot,**r))
    return rows

def gemm_inputs(m,n,k,dtype,transa):
    pack=(lambda x:struct.pack("<e",x)) if dtype=="fp16" else (lambda x:struct.pack("b",x))
    av=[i%7-3 for i in range(m)]
    bv=[j%5-2 for j in range(n)]
    a=b"".join(pack(v)*k for v in av) if transa else b"".join(pack(v) for v in av)*k
    b=b"".join(pack(v)*k for v in bv)
    t="f" if dtype=="fp16" else "i"
    cols={v:array.array(t,[k*x*v for x in av]).tobytes() for v in set(bv)}
    return a,b,b"".join(cols[v] for v in bv)

def transpose_ptx():
    # src col-major MxK; dst row-major MxK (TN's transposed physical A).
    return HEADER + """
.visible .entry transpose_i8(.param .u64 dst,.param .u64 src,.param .u32 n,
.param .u32 m,.param .u32 logk,.param .u32 kmask) {
.reg .pred %p; .reg .b32 %r<13>; .reg .b64 %a,%b,%d;
ld.param.u32 %r0,[n]; mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ntid.x; mov.u32 %r3,%tid.x;
mad.lo.u32 %r4,%r1,%r2,%r3; setp.ge.u32 %p,%r4,%r0; @%p bra DONE;
ld.param.u32 %r5,[m]; ld.param.u32 %r6,[logk]; ld.param.u32 %r7,[kmask];
shr.u32 %r8,%r4,%r6; and.b32 %r9,%r4,%r7; mad.lo.u32 %r10,%r9,%r5,%r8;
ld.param.u64 %a,[src]; ld.param.u64 %b,[dst];
cvt.u64.u32 %d,%r10; add.u64 %a,%a,%d; cvt.u64.u32 %d,%r4; add.u64 %b,%b,%d;
ld.global.u8 %r11,[%a]; st.global.u8 [%b],%r11;
DONE: ret; }
"""

def gemm_layout(d,dynamic=False,shapes=None,tiled_ptx=None):
    lib=C.CDLL("libcublas.so.12")
    create=bind(lib,"cublasCreate_v2",[C.POINTER(P)])
    destroy=bind(lib,"cublasDestroy_v2",[P])
    gemm=bind(lib,"cublasGemmEx",[P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I])
    h=P();create(C.byref(h))
    rows=[]
    try:
        code=transpose_ptx()
        names=["transpose_i8"]
        if tiled_ptx:
            code+=tiled_ptx.removeprefix(HEADER)
            names.append("transpose_pad")
        with (module(d,code,names) if dynamic else nullcontext({})) as fs:
            for m,n,k in shapes or ((32,4096,4096),(256,4096,4096),(2048,2048,2048)):
                for dtype,bits,ctype,typ,comp,outtyp in (("fp16",16,C.c_float,2,68,0),("int8",8,I,3,72,10)):
                    if dynamic and dtype!="int8":continue
                    sizes=[m*k*bits//8,k*n*bits//8,m*n*4]+([m*k] if dynamic else [])
                    with buffers(d,*sizes) as ptrs:
                        a,b,c=ptrs[:3]
                        alpha,beta=ctype(1),ctype(0)
                        variants=("NN","TN","TN+copy","TN+pad","TN+pad","TN+copy","TN","NN") if tiled_ptx else (
                            ("NN","TN","TN+copy","TN+copy","TN","NN") if dynamic else ("NN","TN","TN","NN"))
                        for phase,variant in enumerate(variants):
                            transa=int(variant!="NN")
                            a0,b0,expected=gemm_inputs(m,n,k,dtype,transa)
                            upload(d,a,a0);upload(d,b,b0)
                            lda=k if transa else m
                            copy_included=variant in ("TN+copy","TN+pad")
                            if copy_included:
                                assert k&(k-1)==0
                                raw_nn,_,_=gemm_inputs(m,n,k,dtype,0)
                                upload(d,ptrs[3],raw_nn)
                                def convert():
                                    if variant=="TN+pad":
                                        launch(d,fs["transpose_pad"],m*k//1024,256,[U64(a),U64(ptrs[3]),U32(m),
                                               U32(k),U32(k.bit_length()-1),U32(k-1)])
                                    else:
                                        d.kernel(fs["transpose_i8"],m*k,[U64(a),U64(ptrs[3]),U32(m*k),
                                                 U32(m),U32(k.bit_length()-1),U32(k-1)])
                            def multiply():
                                gemm(h,transa,0,m,n,k,C.byref(alpha),P(a),typ,lda,P(b),typ,k,C.byref(beta),P(c),outtyp,m,comp,99)
                            def fn():
                                if copy_included:convert()
                                multiply()
                            try:
                                fn();d.sync()
                                if copy_included and read(d,a,m*k)!=a0:
                                    raise RuntimeError("transpose full output mismatch")
                                ac,ref=array.array("f" if dtype=="fp16" else "i"),array.array("f" if dtype=="fp16" else "i")
                                ac.frombytes(read(d,c,m*n*4));ref.frombytes(expected)
                                if ac!=ref:raise RuntimeError("nonuniform full GEMM output mismatch")
                                r=hot_measure(d,fn,warm_s=.35,inner=8) if tiled_ptx else d.measure(fn,inner=4)
                                rows.append(dict(name="cublas_gemmex_layout",dtype=dtype,shape=[m,n,k],
                                                 phase=phase,layout=variant,algorithm=99,
                                                 lda=lda,ldb=k,ldc=m,full_correct=True,sampled_correct=True,
                                                 checked_elements=m*n+(m*k if copy_included else 0),
                                                 includes_dynamic_transpose=copy_included,
                                                 tera_ops=2*m*n*k/(r["ms"]*1e9),**r))
                            except Exception as exc:
                                rows.append(dict(name="cublas_gemmex_layout",dtype=dtype,shape=[m,n,k],
                                                 phase=phase,layout=variant,error=str(exc)))
    finally:destroy(h)
    return rows

def transpose_cost(d):
    return gemm_layout(d,dynamic=True)

# A minimal exact-valued FP32 chain: bias -> ReLU -> scale.
FUSION_OPS = {
    "bias": ["add.rn.f32 %x,%x,0f40400000;"],
    "relu": ["max.f32 %x,%x,0f00000000;"],
    "scale": ["mul.rn.f32 %x,%x,0f40000000;"],
}
def fusion_ptx():
    def kernel(name,ops):
        return "\n".join([
            f".visible .entry {name}(.param .u64 dst,.param .u64 src,.param .u32 n) {{",
            ".reg .pred %p; .reg .b32 %r<5>; .reg .b64 %a,%b,%off; .reg .f32 %x;",
            "ld.param.u32 %r0,[n]; mov.u32 %r1,%ctaid.x; mov.u32 %r2,%ntid.x; mov.u32 %r3,%tid.x;",
            "mad.lo.u32 %r4,%r1,%r2,%r3; setp.ge.u32 %p,%r4,%r0; @%p bra DONE;",
            "mul.wide.u32 %off,%r4,4; ld.param.u64 %a,[src]; ld.param.u64 %b,[dst];",
            "add.u64 %a,%a,%off; add.u64 %b,%b,%off; ld.global.f32 %x,[%a];",
            *ops,"st.global.f32 [%b],%x; DONE: ret; }"])
    return HEADER+"\n".join([kernel(n,ops) for n,ops in FUSION_OPS.items()]+
                             [kernel("fused",sum(FUSION_OPS.values(),[]))])

def fusion(d):
    rows=[]
    with module(d,fusion_ptx(),[*FUSION_OPS,"fused"]) as fs:
        for mib in (1,16,64):
            size=mib*1024*1024;n=size//4
            with buffers(d,size,size,size,size) as (x,y,z,out):
                pattern=array.array("f",range(-128,128)).tobytes()
                expected=array.array("f",(max(v+3,0)*2 for v in range(-128,128))).tobytes()*(n//256)
                upload(d,x,pattern*(n//256))
                def step(name,src,dst):
                    d.kernel(fs[name],n,[U64(dst),U64(src),U32(n)])
                def separate():
                    step("bias",x,y);step("relu",y,z);step("scale",z,out)
                def fused():step("fused",x,out)
                for phase,variant in enumerate(("separate","fused","fused","separate")):
                    fn=separate if variant=="separate" else fused
                    fn();d.sync()
                    if read(d,out,size)!=expected:raise RuntimeError("fusion full output mismatch")
                    r=d.measure(fn,inner=4)
                    rows.append(dict(name="bias_relu_scale",mib=mib,phase=phase,variant=variant,
                                     logical_bytes=size*(6 if variant=="separate" else 2),
                                     full_correct=True,sampled_correct=True,checked_elements=n,**r))
    return rows

def telemetry():
    try:
        return subprocess.check_output(["nvidia-smi","--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit","--format=csv,noheader,nounits"],text=True,timeout=4).strip()
    except Exception as exc:return f"unavailable:{type(exc).__name__}"

def run(track):
    if track not in TRACKS:raise ValueError(track)
    started=time.time()
    d=Driver()
    before=telemetry()
    measured_start=time.time()
    try:
        if track.startswith("hot_mma_"):
            rows=mma(d,track.rsplit("_",1)[1],hot=True)
        elif track.startswith("mma_"):
            rows=mma(d,track.split("_",1)[1])
        else:
            rows=globals()[track](d)
        measured_end=time.time()
        return dict(track=track,started_unix=started,measured_start_unix=measured_start,
                    measured_end_unix=measured_end,ended_unix=time.time(),task_id=os.getenv("MODAL_TASK_ID"),
                    telemetry_before=before,telemetry_after=telemetry(),**d.props,rows=rows)
    finally:d.close()

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--track",choices=TRACKS,required=True)
    print(json.dumps(run(p.parse_args().track),indent=2))

