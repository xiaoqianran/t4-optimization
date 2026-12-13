"""Portable SM75 probes; no network or model download."""
import argparse,json,os,statistics,subprocess,time
from lab_config import TRACKS

def telemetry():
    try:
        return subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit","--format=csv,noheader,nounits"],text=True,timeout=5).strip()
    except Exception as e: return type(e).__name__

def measure(t,fn,repeats=5,inner=8):
    for _ in range(2): fn()
    t.cuda.synchronize()
    samples,wall=[],[]
    for _ in range(repeats):
        a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        start=time.perf_counter();a.record()
        for _ in range(inner): fn()
        b.record();b.synchronize()
        samples.append(a.elapsed_time(b)/inner)
        wall.append((time.perf_counter()-start)*1000/inner)
    med=statistics.median(samples)
    return dict(ms=med,samples_ms=samples,wall_ms=statistics.median(wall),spread_pct=100*(max(samples)-min(samples))/med if med else None)

def check(t,got,ref,rtol=.015,atol=.03):
    t.testing.assert_close(got.float(),ref.float(),rtol=rtol,atol=atol)
    return float((got.float()-ref.float()).abs().max().item())

def trial(rows,name,fn):
    try: rows.append(dict(name=name,status="pass",**fn()))
    except Exception as e: rows.append(dict(name=name,status="unsupported_or_failed",error=f"{type(e).__name__}: {str(e)[:1500]}"))

def compute(t,rows):
    for m,n,k in [(1,4096,4096),(32,4096,4096),(256,4096,4096),(1024,4096,4096),(2048,2048,2048)]:
        def one():
            a=t.randn((m,k),device="cuda",dtype=t.float16)*.25
            b=t.randn((k,n),device="cuda",dtype=t.float16)*.25
            f=lambda:a@b
            err=check(t,f()[:min(m,16),:64],a[:min(m,16)].float()@b[:,:64].float(),.01,.025)
            r=measure(t,f)
            return dict(shape=[m,n,k],max_abs_error_sample=err,tflops=2*m*n*k/(r["ms"]*1e9),**r)
        trial(rows,f"fp16_gemm_{m}_{n}_{k}",one)
    for m,n,k in [(32,4096,4096),(256,4096,4096),(1024,2048,2048)]:
        def one():
            a=t.randint(-8,8,(m,k),device="cuda",dtype=t.int8)
            b=t.randint(-8,8,(n,k),device="cuda",dtype=t.int8).T
            f=lambda:t._int_mm(a,b)
            ref=(a[:min(m,16)].float()@b[:,:64].float()).to(t.int32)
            t.testing.assert_close(f()[:min(m,16),:64],ref,rtol=0,atol=0)
            r=measure(t,f)
            return dict(shape=[m,n,k],exact_sample=True,tops=2*m*n*k/(r["ms"]*1e9),**r)
        trial(rows,f"torch_int8_mm_{m}_{n}_{k}",one)

def memory(t,rows):
    for mib in (1,16,128,256):
        def one():
            x=t.arange(mib*1024*1024//4,device="cuda",dtype=t.float32);y=t.empty_like(x)
            f=lambda:y.copy_(x)
            f();t.testing.assert_close(x,y,rtol=0,atol=0)
            r=measure(t,f)
            return dict(mib=mib,effective_read_write_gbs=2*mib*1024**2/(r["ms"]*1e6),**r)
        trial(rows,f"copy_{mib}MiB",one)
    def layout():
        x=t.randn((4096,4096),device="cuda");a=t.empty_like(x);b=t.empty_like(x)
        fa=lambda:a.copy_(x);fb=lambda:b.copy_(x.T)
        fa();fb();t.testing.assert_close(a,x);t.testing.assert_close(b,x.T)
        return dict(contiguous=measure(t,fa),transposed_source=measure(t,fb))
    trial(rows,"layout_copy",layout)

def quant(t,rows):
    for m,k,n in [(1,4096,4096),(64,4096,4096),(256,2048,2048)]:
        def one():
            w=t.randint(-8,8,(k,n),device="cuda",dtype=t.int8)
            packed=(w[0::2]+8).to(t.uint8)|((w[1::2]+8).to(t.uint8)<<4)
            def unpack():
                return t.stack(((packed&15).to(t.int8)-8,(packed>>4).to(t.int8)-8),dim=1).reshape(k,n)
            t.testing.assert_close(unpack(),w,rtol=0,atol=0)
            x=t.randn((m,k),device="cuda",dtype=t.float16)*.25
            dense=w.to(t.float16)*.0625
            fa=lambda:x@dense;fb=lambda:x@(unpack().to(t.float16)*.0625)
            err=check(t,fb(),fa(),0,0);a=measure(t,fa);b=measure(t,fb)
            return dict(shape=[m,n,k],packed_bytes=packed.numel(),fp16_bytes=dense.numel()*2,max_abs_error=err,predequantized=a,unpack_then_gemm=b,speedup=a["ms"]/b["ms"],note="unfused W4A16 reference; not native INT4")
        trial(rows,f"w4a16_unpack_{m}_{n}_{k}",one)

def attention(t,rows):
    for h,l,d in [(8,1024,64),(8,4096,128),(16,8192,128)]:
        def one():
            q=t.randn((h,1,d),device="cuda",dtype=t.float16)
            k=t.randn((h,l,d),device="cuda",dtype=t.float16);v=t.randn_like(k);scale=d**-.5
            def base(): return t.softmax((q@k.transpose(-1,-2)).float()*scale,dim=-1).to(t.float16)@v
            def split():
                kk=k.reshape(h,l//512,512,d);vv=v.reshape(h,l//512,512,d)
                s=(q[:,None]@kk.transpose(-1,-2)).float()*scale
                mx=s.amax(-1,keepdim=True);p=(s-mx).exp();mass=p.sum(-1,keepdim=True)
                local=p.to(t.float16)@vv;weights=(mx-mx.amax(1,keepdim=True)).exp()
                return ((local.float()*weights).sum(1)/(mass*weights).sum(1)).to(t.float16)
            ref=t.softmax(q.float()@k.float().transpose(-1,-2)*scale,dim=-1)@v.float()
            ea=check(t,base(),ref,.03,.015);eb=check(t,split(),ref,.03,.015)
            a=measure(t,base);b=measure(t,split)
            return dict(heads=h,length=l,head_dim=d,baseline_error=ea,split_error=eb,materialized=a,split_reference=b,speedup=a["ms"]/b["ms"],note="reference math, no fused/paged kernel")
        trial(rows,f"split_kv_ref_{h}_{l}_{d}",one)

def compiler(t,rows):
    def one():
        import triton
        import triton.language as tl
        @triton.jit
        def matmul16(A,B,C):
            i=tl.arange(0,16)
            a=tl.load(A+i[:,None]*16+i[None,:])
            b=tl.load(B+i[:,None]*16+i[None,:])
            c=tl.dot(a,b)
            tl.store(C+i[:,None]*16+i[None,:],c)
        a=t.randn((16,16),device="cuda",dtype=t.float16);b=t.randn_like(a)
        c=t.empty((16,16),device="cuda",dtype=t.float32)
        compiled=matmul16[(1,)](a,b,c,num_warps=4)
        err=check(t,c,a.float()@b.float(),.01,.015)
        mma=[x.strip() for x in compiled.asm.get("ptx","").splitlines() if "mma.sync" in x]
        return dict(triton_version=triton.__version__,mma_instructions=mma[:8],mma_found=bool(mma),max_abs_error=err,**measure(t,lambda:matmul16[(1,)](a,b,c,num_warps=4)))
    trial(rows,"triton_fp16_mma_probe",one)

def execution(t,rows):
    def one():
        x=t.randn((1024,1024),device="cuda",dtype=t.float16);y=t.empty_like(x)
        def sequence():
            for _ in range(16): t.add(x,1,out=y)
        s=t.cuda.Stream();s.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(s): sequence()
        t.cuda.current_stream().wait_stream(s);t.cuda.synchronize()
        g=t.cuda.CUDAGraph()
        with t.cuda.graph(g): sequence()
        g.replay();check(t,y,x+1,0,0)
        a=measure(t,sequence);b=measure(t,g.replay)
        return dict(ops_per_sequence=16,eager=a,graph=b,device_speedup=a["ms"]/b["ms"],wall_speedup=a["wall_ms"]/b["wall_ms"])
    trial(rows,"cuda_graph_add16",one)
    def streams():
        x=t.randn((2048,2048),device="cuda",dtype=t.float16);y=t.randn_like(x);z=t.empty_like(x);w=t.empty_like(x)
        s1=t.cuda.Stream();s2=t.cuda.Stream()
        def serial(): t.add(x,1,out=z);t.mul(y,2,out=w)
        def concurrent():
            current=t.cuda.current_stream();s1.wait_stream(current);s2.wait_stream(current)
            with t.cuda.stream(s1): t.add(x,1,out=z)
            with t.cuda.stream(s2): t.mul(y,2,out=w)
            current.wait_stream(s1);current.wait_stream(s2)
        concurrent();t.cuda.synchronize();check(t,z,x+1,0,0);check(t,w,y*2,0,0)
        a=measure(t,serial);b=measure(t,concurrent)
        return dict(serial=a,two_streams=b,speedup=a["ms"]/b["ms"])
    trial(rows,"stream_memory_overlap",streams)

def run(track):
    if track not in TRACKS: raise ValueError(track)
    import torch as t
    if not t.cuda.is_available() or t.cuda.device_count()!=1: raise RuntimeError("exactly one GPU required")
    p=t.cuda.get_device_properties(0)
    if (p.major,p.minor)!=(7,5) or "T4" not in p.name: raise RuntimeError(f"expected T4 SM75, got {p.name}")
    t.manual_seed(75);before=telemetry();started=time.time();rows=[]
    globals()[track](t,rows);t.cuda.synchronize()
    return dict(track=track,gpu=p.name,sm=[p.major,p.minor],torch=t.__version__,cuda=t.version.cuda,task_id=os.getenv("MODAL_TASK_ID"),started_unix=started,ended_unix=time.time(),telemetry_before=before,telemetry_after=telemetry(),rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--track",choices=TRACKS,required=True)
    print(json.dumps(run(p.parse_args().track),indent=2))
