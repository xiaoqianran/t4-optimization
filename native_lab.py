"""Dependency-light native SM75 screening using CUDA Driver API and cuBLAS."""
import ctypes as C
import json
import statistics
import time

U32=C.c_uint32
U64=C.c_uint64
I=C.c_int
P=C.c_void_p
SZ=C.c_size_t

PTX=r"""
.version 7.0
.target sm_75
.address_size 64
.visible .entry init(.param .u64 dst,.param .u32 n) {
.reg .pred p;
.reg .b32 r<5>;
.reg .b64 d<3>;
ld.param.u64 d0,[dst];
ld.param.u32 r0,[n];
mov.u32 r1,%ctaid.x;
mov.u32 r2,%ntid.x;
mov.u32 r3,%tid.x;
mad.lo.u32 r4,r1,r2,r3;
setp.ge.u32 p,r4,r0;
@p bra DONE;
mul.wide.u32 d1,r4,4;
add.u64 d2,d0,d1;
st.global.u32 [d2],r4;
DONE: ret;
}
.visible .entry gather(.param .u64 dst,.param .u64 src,.param .u32 n,.param .u32 stride) {
.reg .pred p;
.reg .b32 r<9>;
.reg .b64 d<6>;
ld.param.u64 d0,[dst];
ld.param.u64 d1,[src];
ld.param.u32 r0,[n];
ld.param.u32 r5,[stride];
mov.u32 r1,%ctaid.x;
mov.u32 r2,%ntid.x;
mov.u32 r3,%tid.x;
mad.lo.u32 r4,r1,r2,r3;
setp.ge.u32 p,r4,r0;
@p bra DONE;
sub.u32 r6,r0,1;
mul.lo.u32 r7,r4,r5;
and.b32 r7,r7,r6;
mul.wide.u32 d2,r4,4;
mul.wide.u32 d3,r7,4;
add.u64 d4,d0,d2;
add.u64 d5,d1,d3;
ld.global.u32 r8,[d5];
st.global.u32 [d4],r8;
DONE: ret;
}
"""

def bind(lib,name,args):
    f=getattr(lib,name)
    f.argtypes=args
    f.restype=I
    def call(*xs):
        rc=f(*xs)
        if rc: raise RuntimeError(f"{name} status={rc}")
    return call

class Driver:
    def __init__(self):
        l=C.CDLL("libcuda.so.1")
        self.init=bind(l,"cuInit",[C.c_uint])
        self.init(0)
        self.device=I()
        bind(l,"cuDeviceGet",[C.POINTER(I),I])(C.byref(self.device),0)
        self.attr=bind(l,"cuDeviceGetAttribute",[C.POINTER(I),I,I])
        def attr(a):
            v=I();self.attr(C.byref(v),a,self.device);return v.value
        self.props={"sm":[attr(75),attr(76)],"multiprocessors":attr(16),"memory_bus_bits":attr(37),"memory_clock_khz":attr(36)}
        name=C.create_string_buffer(128)
        bind(l,"cuDeviceGetName",[P,I,I])(name,len(name),self.device)
        self.props["gpu"]=name.value.decode()
        if self.props["sm"]!=[7,5] or "T4" not in self.props["gpu"]:
            raise RuntimeError(f"not T4 SM75: {self.props}")
        self.ctx=P()
        bind(l,"cuCtxCreate_v2",[C.POINTER(P),C.c_uint,I])(C.byref(self.ctx),0,self.device)
        self.destroy=bind(l,"cuCtxDestroy_v2",[P])
        self.alloc=bind(l,"cuMemAlloc_v2",[C.POINTER(U64),SZ])
        self.free=bind(l,"cuMemFree_v2",[U64])
        self.memset=bind(l,"cuMemsetD32_v2",[U64,U32,SZ])
        self.dtoh=bind(l,"cuMemcpyDtoH_v2",[P,U64,SZ])
        self.copy=bind(l,"cuMemcpyDtoDAsync_v2",[U64,U64,SZ,P])
        self.sync=bind(l,"cuCtxSynchronize",[])
        self.ecreate=bind(l,"cuEventCreate",[C.POINTER(P),C.c_uint])
        self.erecord=bind(l,"cuEventRecord",[P,P])
        self.esync=bind(l,"cuEventSynchronize",[P])
        self.etime=bind(l,"cuEventElapsedTime",[C.POINTER(C.c_float),P,P])
        self.edestroy=bind(l,"cuEventDestroy_v2",[P])
        self.moduleload=bind(l,"cuModuleLoadData",[C.POINTER(P),P])
        self.moduleget=bind(l,"cuModuleGetFunction",[C.POINTER(P),P,C.c_char_p])
        self.moduleunload=bind(l,"cuModuleUnload",[P])
        self.launch=bind(l,"cuLaunchKernel",[P,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,P,C.POINTER(P),C.POINTER(P)])
    def mem(self,n):
        p=U64();self.alloc(C.byref(p),n);return p.value
    def value(self,p,ctype=U32):
        x=ctype();self.dtoh(C.byref(x),p,C.sizeof(x));return x.value
    def kernel(self,fn,n,args):
        params=(P*len(args))(*(C.cast(C.byref(x),P) for x in args))
        self.launch(fn,(n+255)//256,1,1,256,1,1,0,None,params,None)
    def measure(self,fn,inner=8):
        for _ in range(2):fn()
        self.sync()
        a,b=P(),P()
        self.ecreate(C.byref(a),0);self.ecreate(C.byref(b),0)
        samples=[]
        try:
            for _ in range(5):
                self.erecord(a,None)
                for _ in range(inner):fn()
                self.erecord(b,None);self.esync(b)
                x=C.c_float();self.etime(C.byref(x),a,b)
                samples.append(x.value/inner)
        finally:
            self.edestroy(a);self.edestroy(b)
        med=statistics.median(samples)
        if med<=0:raise RuntimeError("nonpositive timing")
        return {"ms":med,"samples_ms":samples,"spread_pct":100*(max(samples)-min(samples))/med}
    def close(self):self.destroy(self.ctx)

def memory(d):
    module=P();src=C.create_string_buffer(PTX.encode())
    d.moduleload(C.byref(module),src)
    init,gather=P(),P()
    d.moduleget(C.byref(init),module,b"init");d.moduleget(C.byref(gather),module,b"gather")
    rows=[]
    try:
        for mib in (1,16,128):
            count=mib*1024*1024//4
            a,b=d.mem(count*4),d.mem(count*4)
            try:
                d.kernel(init,count,[U64(a),U32(count)]);d.sync()
                for stride in (1,3,33):
                    fn=lambda:d.kernel(gather,count,[U64(b),U64(a),U32(count),U32(stride)])
                    fn();d.sync()
                    samples=(0,1,31,255,4095,count-1)
                    if any(d.value(b+4*i)!=(i*stride)&(count-1) for i in samples):
                        raise RuntimeError("gather sample mismatch")
                    r=d.measure(fn)
                    rows.append(dict(name="sm_gather",mib=mib,stride=stride,sampled_correct=True,effective_gbs=2*count*4/(r["ms"]*1e6),**r))
                fn=lambda:d.copy(b,a,count*4,None)
                fn();d.sync()
                if d.value(b+4*(count-1))!=count-1:raise RuntimeError("copy mismatch")
                r=d.measure(fn)
                rows.append(dict(name="driver_d2d",mib=mib,sampled_correct=True,effective_gbs=2*count*4/(r["ms"]*1e6),**r))
            finally:
                d.free(a);d.free(b)
    finally:d.moduleunload(module)
    return rows

def compute(d):
    lib=C.CDLL("libcublas.so.12")
    create=bind(lib,"cublasCreate_v2",[C.POINTER(P)])
    destroy=bind(lib,"cublasDestroy_v2",[P])
    gemm=bind(lib,"cublasGemmEx",[P,I,I,I,I,I,P,P,I,I,P,I,I,P,P,I,I,I,I])
    h=P();create(C.byref(h));rows=[]
    try:
        for m,n,k in ((32,4096,4096),(256,4096,4096),(2048,2048,2048)):
            for dtype,bits,pattern,ctype,typ,comp in (("fp16",16,0x3c003c00,C.c_float,2,68),("int8",8,0x01010101,I,3,72)):
                a,b,c=d.mem(m*k*bits//8),d.mem(k*n*bits//8),d.mem(m*n*4)
                try:
                    d.memset(a,pattern,m*k*bits//32);d.memset(b,pattern,k*n*bits//32)
                    alpha,beta=ctype(1),ctype(0)
                    out=0 if dtype=="fp16" else 10
                    # Column-major A[M,K], B[K,N], C[M,N]; uniform exact inputs.
                    fn=lambda:gemm(h,0,0,m,n,k,C.byref(alpha),P(a),typ,m,P(b),typ,k,C.byref(beta),P(c),out,m,comp,99)
                    fn();d.sync()
                    if any(d.value(c+4*i,ctype)!=k for i in (0,m-1,m*n//2,m*n-1)):raise RuntimeError("GEMM sample mismatch")
                    r=d.measure(fn)
                    rows.append(dict(name="cublas_gemmex",dtype=dtype,shape=[m,n,k],sampled_correct=True,tera_ops=2*m*n*k/(r["ms"]*1e9),**r))
                except Exception as e:
                    rows.append(dict(name="cublas_gemmex",dtype=dtype,shape=[m,n,k],error=str(e)))
                finally:
                    d.free(a);d.free(b);d.free(c)
    finally:destroy(h)
    return rows

def run(track):
    if track not in ("memory","compute"):raise ValueError(track)
    d=Driver();start=time.time()
    try:
        rows=globals()[track](d)
        return dict(track=track,started_unix=start,ended_unix=time.time(),**d.props,rows=rows)
    finally:d.close()

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--track",choices=("memory","compute"),required=True)
    print(json.dumps(run(p.parse_args().track),indent=2))
