"""M09: bank conflicts, coalesced transpose and SM75 warp matrix loads."""
import argparse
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

from native_lab import Driver, U32, U64
from sm75_lab import HEADER, module, buffers, launch, read, upload, attribute, hot_measure, telemetry, gemm_layout

TRACKS = ("bank", "transpose_i8", "transpose_u32", "ldmatrix")
BANK_PTX = HEADER + """
.visible .entry bank(.param .u64 out,.param .u32 stride,.param .u32 loops) {
.shared .align 16 .b8 smem[8704];
.reg .pred %p,%q; .reg .b32 %r<12>; .reg .b64 %d,%a;
ld.param.u32 %r0,[stride]; ld.param.u32 %r1,[loops];
mov.u32 %r2,%tid.x; and.b32 %r3,%r2,31;
mov.u32 %r4,smem;
mul.lo.u32 %r5,%r3,%r0; shl.b32 %r5,%r5,2;
add.u32 %r6,%r4,%r5; add.u32 %r7,%r6,4352;
setp.ge.u32 %p,%r2,32; @%p bra BARRIER;
setp.eq.u32 %p,%r0,0; setp.ne.u32 %q,%r2,0; and.pred %p,%p,%q; @%p bra BARRIER;
st.shared.u32 [%r6],%r7; st.shared.u32 [%r7],%r6;
BARRIER: bar.sync 0;
LOOP:
""" + "\n".join(["ld.volatile.shared.u32 %r6,[%r6];"]*8) + """
sub.u32 %r1,%r1,1; setp.ne.u32 %p,%r1,0; @%p bra LOOP;
sub.u32 %r6,%r6,%r4;
mov.u32 %r8,%ctaid.x; mov.u32 %r9,%ntid.x;
mad.lo.u32 %r10,%r8,%r9,%r2; mul.wide.u32 %d,%r10,4;
ld.param.u64 %a,[out]; add.u64 %a,%a,%d;
st.global.u32 [%a],%r6; ret; }
"""

def bank(d):
    blocks,threads,loops=320,128,128
    order=(1,32,2,4,8,16,33,0,0,33,16,8,4,2,32,1)
    rows=[]
    with module(d,BANK_PTX,["bank"]) as f, buffers(d,blocks*threads*4) as (out,):
        for phase,stride in enumerate(order):
            fn=lambda:launch(d,f["bank"],blocks,threads,[U64(out),U32(stride),U32(loops)])
            expected=struct.pack("<32I",*(lane*stride*4 for lane in range(32)))*(blocks*threads//32)
            fn();d.sync()
            if read(d,out,len(expected))!=expected:raise RuntimeError("shared pointer chase mismatch")
            r=hot_measure(d,fn,warm_s=.35,inner=8)
            rows.append(dict(name="dependent_shared_load",phase=phase,stride_words=stride,
                             predicted_conflict=math.gcd(stride,32) if stride else 1,broadcast=stride==0,
                             blocks=blocks,threads=threads,loads_per_thread=loops*8,
                             logical_load_bytes=blocks*threads*loops*8*4,shared_bytes=attribute(f["bank"],1),
                             full_correct=True,sampled_correct=True,checked_elements=blocks*threads,**r))
    return rows

VARIANTS=("direct","tile","pad","xor")

def shared_index(row,col,item,variant):
    if variant=="pad":return row*(33 if item==4 else 36)+col
    if variant=="xor":col^=row if item==4 else ((row>>2)<<2)
    return row*32+col

def shared_address(item,variant,row,col):
    pitch=(33 if item==4 else 36) if variant=="pad" else 32
    lines=[]
    if variant=="xor":
        if item==4:lines.append(f"xor.b32 %sx,{col},{row};")
        else:lines += [f"shr.u32 %sx,{row},2;","shl.b32 %sx,%sx,2;",f"xor.b32 %sx,%sx,{col};"]
        col="%sx"
    lines += [f"mad.lo.u32 %si,{row},{pitch},{col};",f"mad.lo.u32 %sa,%si,{item},%sb;"]
    return lines

def transpose_ptx(item):
    typ="u8" if item==1 else "u32"
    out=[HEADER, f"""
.visible .entry transpose_direct(.param .u64 dst,.param .u64 src,.param .u32 m,.param .u32 k,.param .u32 logk,.param .u32 kmask) {{
.reg .b32 %r<12>; .reg .b64 %a,%b,%d;
mov.u32 %r0,%ctaid.x; mov.u32 %r1,%ntid.x; mov.u32 %r2,%tid.x;
mad.lo.u32 %r3,%r0,%r1,%r2; ld.param.u32 %r4,[m]; ld.param.u32 %r5,[k];
ld.param.u32 %r10,[logk]; ld.param.u32 %r11,[kmask]; shr.u32 %r6,%r3,%r10; and.b32 %r7,%r3,%r11; mad.lo.u32 %r8,%r7,%r4,%r6;
ld.param.u64 %a,[src]; ld.param.u64 %b,[dst];
mul.wide.u32 %d,%r8,{item}; add.u64 %a,%a,%d;
mul.wide.u32 %d,%r3,{item}; add.u64 %b,%b,%d;
ld.global.{typ} %r9,[%a]; st.global.{typ} [%b],%r9; ret; }}
"""]
    for v in VARIANTS[1:]:
        shared=32*(33*4 if item==4 else 36)
        lines=[f".visible .entry transpose_{v}(.param .u64 dst,.param .u64 src,.param .u32 m,.param .u32 k,.param .u32 logk,.param .u32 kmask) {{",
            f".shared .align 16 .b8 smem[{shared}];",
            ".reg .b32 %tx,%ty,%tidv,%m,%k,%ntx,%bi,%bx,%by,%row,%col,%idx,%sx,%si,%sb,%sa,%value;",
            ".reg .b64 %a,%b,%off,%ptr;",
            "ld.param.u64 %a,[src]; ld.param.u64 %b,[dst]; ld.param.u32 %m,[m]; ld.param.u32 %k,[k];",
            "mov.u32 %tidv,%tid.x; and.b32 %tx,%tidv,31; shr.u32 %ty,%tidv,5;",
            "mov.u32 %bi,%ctaid.x; shr.u32 %ntx,%m,5; rem.u32 %bx,%bi,%ntx; div.u32 %by,%bi,%ntx;",
            "shl.b32 %bx,%bx,5; shl.b32 %by,%by,5; mov.u32 %sb,smem;"]
        for j in range(0,32,8):
            lines += [f"add.u32 %row,%ty,{j};",*shared_address(item,v,"%row","%tx"),
                      "add.u32 %row,%row,%by; add.u32 %col,%bx,%tx;",
                      "mad.lo.u32 %idx,%row,%m,%col;",
                      f"mul.wide.u32 %off,%idx,{item}; add.u64 %ptr,%a,%off; ld.global.{typ} %value,[%ptr];",
                      f"st.shared.{typ} [%sa],%value;"]
        lines += ["bar.sync 0;"]
        for j in range(0,32,8):
            lines += [f"add.u32 %col,%ty,{j};",*shared_address(item,v,"%tx","%col"),
                      f"ld.shared.{typ} %value,[%sa];",
                      "add.u32 %row,%bx,%col; add.u32 %col,%by,%tx;",
                      "mad.lo.u32 %idx,%row,%k,%col;",
                      f"mul.wide.u32 %off,%idx,{item}; add.u64 %ptr,%b,%off; st.global.{typ} [%ptr],%value;"]
        out.append("\n".join(lines+["ret; }"]))
    return "\n".join(out)

def transpose_ref(raw,m,k,item):
    # Source KxM row-major; target MxK row-major, exact byte permutation.
    out=bytearray(len(raw))
    for i in range(m):
        for byte in range(item):
            out[i*k*item+byte:(i+1)*k*item:item]=raw[i*item+byte::m*item]
    return bytes(out)

def transpose(d,item):
    shapes=((32,4096),(256,4096),(2048,2048)) if item==1 else ((1024,1024),(2048,2048))
    rows=[]
    with module(d,transpose_ptx(item),["transpose_"+v for v in VARIANTS]) as fs:
        for m,k in shapes:
            size=m*k*item
            raw=random.Random(75+m+k+item).randbytes(size)
            ref=transpose_ref(raw,m,k,item)
            with buffers(d,size,size) as (src,dst):
                upload(d,src,raw)
                args=[U64(dst),U64(src),U32(m),U32(k),U32(k.bit_length()-1),U32(k-1)]
                for phase,v in enumerate(VARIANTS+VARIANTS[::-1]):
                    f=fs['transpose_'+v]
                    blocks=m*k//(256 if v=="direct" else 1024)
                    fn=lambda:launch(d,f,blocks,256,args)
                    fn();d.sync()
                    if read(d,dst,size)!=ref:raise RuntimeError(f"transpose {v} mismatch")
                    r=hot_measure(d,fn,warm_s=.35,inner=12)
                    rows.append(dict(name="transpose",phase=phase,shape=[m,k],item_bytes=item,variant=v,
                                     logical_bytes=2*size,effective_gbs=2*size/(r["ms"]*1e6),
                                     shared_bytes=attribute(f,1),registers_per_thread=attribute(f,4),
                                     full_correct=True,sampled_correct=True,checked_elements=m*k,**r))
    return rows

# Four 8x8 b16 matrices. Layouts differ only in aligned shared row addresses.
LDS_LAYOUTS={"compact":16,"conflict":64,"pad":80,"swizzle":64}
LDS_CASES=(("scalar","compact"),("x1","compact"),("x2","compact"),("x4","compact"),
           ("x4","conflict"),("x4","pad"),("x4","swizzle"),("trans","compact"))

def lds_offset(matrix,row,pair,layout):
    return matrix*640+row*LDS_LAYOUTS[layout]+(row>>1)*16*(layout=="swizzle")+pair*4

def lds_address(layout,matrix,row,pair=None,copy=False):
    lines=[f"mul.lo.u32 %sidx,{matrix},640;",f"mad.lo.u32 %sidx,{row},{LDS_LAYOUTS[layout]},%sidx;"]
    if layout=="swizzle":
        lines += [f"shr.u32 %tmp,{row},1;","mad.lo.u32 %sidx,%tmp,16,%sidx;"]
    if pair is not None:lines.append(f"mad.lo.u32 %sidx,{pair},4,%sidx;")
    if copy:lines.append("mad.lo.u32 %sidx,%state,2560,%sidx;")
    return lines+["add.u32 %addr,%base,%sidx;"]

def lds_ptx():
    out=[HEADER]
    for mode,layout in LDS_CASES:
        name=mode+"_"+layout
        lines=[f".visible .entry {name}(.param .u64 out,.param .u64 inp,.param .u32 loops) {{",
               ".shared .align 16 .b8 smem[5120];",
               ".reg .pred %p; .reg .b32 %tidv,%lane,%mat,%row,%pair,%base,%sidx,%tmp,%addr,%state,%n,%value,%g,%v<4>,%acc<4>;",
               ".reg .b64 %a,%b,%off;",
               "mov.u32 %tidv,%tid.x; and.b32 %lane,%tidv,31; mov.u32 %base,smem;",
               "shr.u32 %mat,%tidv,5; shr.u32 %row,%lane,2; and.b32 %pair,%lane,3;",
               *lds_address(layout,"%mat","%row","%pair"),
               "ld.param.u64 %a,[inp]; mul.wide.u32 %off,%tidv,4; add.u64 %a,%a,%off; ld.global.u32 %value,[%a];",
               "st.shared.u32 [%addr],%value; st.shared.u32 [%addr+2560],%value; bar.sync 0;",
               "mov.u32 %state,0; ld.param.u32 %n,[loops];"]
        lines += [f"mov.u32 %acc{i},0;" for i in range(4)]+["LOOP:"]
        if mode=="scalar":
            lines += ["shr.u32 %row,%lane,2; and.b32 %pair,%lane,3;"]
            for i in range(4):
                lines += [*lds_address(layout,str(i),"%row","%pair",True),f"ld.volatile.shared.u32 %v{i},[%addr];"]
        else:
            width={"x1":1,"x2":2,"x4":4,"trans":4}[mode]
            lines += ["and.b32 %row,%lane,7; shr.u32 %mat,%lane,3;"]
            for i in range(0,4,width):
                # All 32 lanes pass an aligned, in-bounds row address (SM75 rule).
                lines += [f"and.b32 %mat,%mat,{width-1};",f"add.u32 %mat,%mat,{i};",
                          *lds_address(layout,"%mat","%row",copy=True)]
                dst="{"+",".join(f"%v{j}" for j in range(i,i+width))+"}"
                lines += [f"ldmatrix.sync.aligned.m8n8.x{width}{'.trans' if mode=='trans' else ''}.shared.b16 {dst},[%addr];"]
                lines += ["shr.u32 %mat,%lane,3;"]
        lines += [f"add.u32 %acc{i},%acc{i},%v{i};" for i in range(4)]
        lines += ["and.b32 %tmp,%v0,1; xor.b32 %state,%state,%tmp;",
                  "sub.u32 %n,%n,1; setp.ne.u32 %p,%n,0; @%p bra LOOP;",
                  "mov.u32 %g,%ctaid.x; mad.lo.u32 %g,%g,128,%tidv;",
                  "mul.wide.u32 %off,%g,16; ld.param.u64 %b,[out]; add.u64 %b,%b,%off;"]
        lines += [f"st.global.u32 [%b+{i*4}],%acc{i};" for i in range(4)]
        out.append("\n".join(lines+["ret; }"]))
    return "\n".join(out)

def lds_ref(values,loops,trans=False):
    words=[]
    for lane in range(32):
        row,pair=divmod(lane,4)
        for m in range(4):
            a,b=(values[m*64+(pair*2)*8+row],values[m*64+(pair*2+1)*8+row]) if trans else (
                values[m*64+row*8+pair*2],values[m*64+row*8+pair*2+1])
            words.append(((a|(b<<16))*loops)&0xffffffff)
    return struct.pack("<128I",*words)

def ldmatrix(d):
    blocks,threads,loops=320,128,128
    names=[a+"_"+b for a,b in LDS_CASES]
    # Distinct 16-bit elements; use odd/even values so data-dependent address selector is exercised.
    vals=[1+((i*37+13)%65521) for i in range(256)]
    inp=struct.pack("<256H",*vals)
    rows=[]
    with module(d,lds_ptx(),names) as fs, buffers(d,len(inp),blocks*threads*16) as (src,out):
        upload(d,src,inp)
        for phase,(mode,layout) in enumerate(LDS_CASES+LDS_CASES[::-1]):
            f=fs[mode+"_"+layout]
            fn=lambda:launch(d,f,blocks,threads,[U64(out),U64(src),U32(loops)])
            ref=lds_ref(vals,loops,mode=="trans")*(blocks*threads//32)
            fn();d.sync()
            if read(d,out,len(ref))!=ref:raise RuntimeError(f"ldmatrix {mode}/{layout} fragment mismatch")
            r=hot_measure(d,fn,warm_s=.35,inner=8)
            rows.append(dict(name="matrix_load",phase=phase,mode=mode,layout=layout,row_pitch_bytes=LDS_LAYOUTS[layout],
                             blocks=blocks,threads=threads,loops=loops,logical_bytes=blocks*threads*16*loops,
                             shared_bytes=attribute(f,1),registers_per_thread=attribute(f,4),
                             full_correct=True,sampled_correct=True,checked_elements=blocks*threads*4,**r))
    return rows

# Two A fragments (16x8), one B fragment (8x8, physically B^T).
CHAIN_CASES=(("scalar","compact"),("ldsm","compact"),("ldsm","conflict"),("ldsm","pad"),("ldsm","swizzle"))
CHAIN_SHAPES={"chain_m32":(32,4096,4096),"chain_m256":(256,4096,4096),"chain_m2048":(2048,2048,2048)}
CHAIN_TRACKS=tuple(CHAIN_SHAPES)+("ldmatrix_mma",)

def lds_mma_ptx():
    out=[HEADER]
    for mode,layout in CHAIN_CASES:
        name="mma_"+mode+"_"+layout
        lines=[f".visible .entry {name}(.param .u64 out,.param .u64 inp,.param .u32 loops) {{",
               ".shared .align 16 .b8 smem[5120];",
               ".reg .pred %p; .reg .b32 %tidv,%lane,%mat,%row,%pair,%base,%sidx,%tmp,%addr,%state,%n,%value,%g,%v<3>;",
               ".reg .f32 %c<4>; .reg .b64 %a,%b,%off;",
               "mov.u32 %tidv,%tid.x; and.b32 %lane,%tidv,31; mov.u32 %base,smem;",
               "shr.u32 %mat,%tidv,5; shr.u32 %row,%lane,2; and.b32 %pair,%lane,3;",
               *lds_address(layout,"%mat","%row","%pair"),
               "ld.param.u64 %a,[inp]; mul.wide.u32 %off,%tidv,4; add.u64 %a,%a,%off; ld.global.u32 %value,[%a];",
               "st.shared.u32 [%addr],%value; st.shared.u32 [%addr+2560],%value; bar.sync 0;",
               "mov.u32 %state,0; ld.param.u32 %n,[loops];"]
        lines += [f"mov.f32 %c{i},0f00000000;" for i in range(4)]+["LOOP:"]
        if mode=="scalar":
            lines += ["shr.u32 %row,%lane,2; and.b32 %pair,%lane,3;"]
            for i in range(3):
                lines += [*lds_address(layout,str(i),"%row","%pair",True),f"ld.volatile.shared.u32 %v{i},[%addr];"]
        else:
            lines += ["and.b32 %row,%lane,7; shr.u32 %mat,%lane,3; and.b32 %mat,%mat,1;",
                      *lds_address(layout,"%mat","%row",copy=True),
                      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%v0,%v1},[%addr];",
                      *lds_address(layout,"2","%row",copy=True),
                      "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%v2},[%addr];"]
        lines += ["mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%c0,%c1,%c2,%c3},{%v0,%v1},{%v2},{%c0,%c1,%c2,%c3};",
                  "mov.b32 %tmp,%c0; shr.u32 %tmp,%tmp,23; and.b32 %tmp,%tmp,1; xor.b32 %state,%state,%tmp;",
                  "sub.u32 %n,%n,1; setp.ne.u32 %p,%n,0; @%p bra LOOP;",
                  "mov.u32 %g,%ctaid.x; mad.lo.u32 %g,%g,128,%tidv;",
                  "mul.wide.u32 %off,%g,16; ld.param.u64 %b,[out]; add.u64 %b,%b,%off;"]
        lines += [f"st.global.f32 [%b+{i*4}],%c{i};" for i in range(4)]
        out.append("\n".join(lines+["ret; }"]))
    return "\n".join(out)

def mma_chain_inputs(seed,loops):
    rng=random.Random(seed)
    a=[[rng.randint(-3,3) for _ in range(8)] for _ in range(16)]
    bt=[[rng.randint(-3,3) for _ in range(8)] for _ in range(8)]
    inp=struct.pack("<256e",*sum(a+bt,[]),*([0]*64))
    c=[[sum(x*y for x,y in zip(ar,br))*loops for br in bt] for ar in a]
    ref=[]
    for lane in range(32):
        row,col=divmod(lane,4)
        ref.extend([c[row][2*col],c[row][2*col+1],c[row+8][2*col],c[row+8][2*col+1]])
    return inp,struct.pack("<128f",*ref)

def ldmatrix_mma(d,cubin):
    if not cubin:raise RuntimeError("missing CPU-compiled and disassembled cubin")
    blocks,threads,loops=320,128,128
    names=["mma_"+mode+"_"+layout for mode,layout in CHAIN_CASES]
    rows=[]
    with module(d,cubin,names) as fs,buffers(d,512,blocks*threads*16) as (src,out):
        for phase,(mode,layout) in enumerate(CHAIN_CASES+CHAIN_CASES[::-1]):
            f=fs["mma_"+mode+"_"+layout]
            fn=lambda:launch(d,f,blocks,threads,[U64(out),U64(src),U32(loops)])
            for seed in (75,96):
                inp,ref=mma_chain_inputs(seed,loops)
                upload(d,src,inp);fn();d.sync()
                # Exact integer-valued float outputs; normalize signed zero via float comparison.
                got=read(d,out,blocks*threads*16)
                expected=ref*(blocks*threads//32)
                if got!=expected:
                    import array
                    x=array.array("f");y=array.array("f");x.frombytes(got);y.frombytes(expected)
                    if x!=y:raise RuntimeError(f"ldsm MMA {mode}/{layout} full fragment mismatch")
            r=hot_measure(d,fn,warm_s=.35,inner=8)
            ops=blocks*(threads//32)*loops*2*16*8*8
            rows.append(dict(name="ldsm_mma",phase=phase,mode=mode,layout=layout,
                             logical_ops=ops,tera_ops=ops/(r["ms"]*1e9),loaded_cubin_sha256=hashlib.sha256(cubin).hexdigest(),
                             blocks=blocks,threads=threads,loops=loops,shared_bytes=attribute(f,1),
                             registers_per_thread=attribute(f,4),full_correct=True,sampled_correct=True,
                             checked_elements=blocks*threads*4*2,**r))
    return rows

def cpu_preflight(chain=False):
    """Compile generated PTX offline when the pinned image has the toolchain; no installs."""
    tool=shutil.which("ptxas")
    if not tool:
        # Fail closed: without offline ptxas there is no CPU compile evidence,
        # and GPU JIT must not be discovered after allocating a T4.
        raise RuntimeError("M09 CPU preflight requires ptxas for offline SM75 compilation")
    sources={"bank":BANK_PTX,"transpose_i8":transpose_ptx(1),"transpose_u32":transpose_ptx(4),"ldmatrix":lds_ptx()}
    if chain:sources={"ldmatrix_mma":lds_mma_ptx(),"transpose_i8":transpose_ptx(1)}
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        for name,code in sources.items():
            p=Path(tmp)/"test.ptx";b=Path(tmp)/"test.cubin";p.write_text(code)
            r=subprocess.run([tool,"-arch=sm_75",str(p),"-o",str(b)],capture_output=True,text=True,timeout=5)
            if r.returncode:raise RuntimeError(f"CPU ptxas {name}: {r.stderr[-2000:]}")
            results[name]={"compiled":True}
            if shutil.which("cuobjdump"):
                q=subprocess.run(["cuobjdump","--dump-sass",str(b)],capture_output=True,text=True,timeout=3)
                if q.returncode==0:
                    results[name]["offline_sass_ldsm_count"]=q.stdout.count("LDSM")
                    results[name]["offline_sass_lds_count"]=q.stdout.count("LDS.")
                    results[name]["offline_sass_hmma_count"]=q.stdout.count("HMMA")
            if chain and name=="ldmatrix_mma":
                if not results[name].get("offline_sass_ldsm_count") or not results[name].get("offline_sass_hmma_count"):
                    raise RuntimeError("missing LDSM/HMMA disassembly")
                results[name]["cubin"]=b.read_bytes()
                results[name]["cubin_sha256"]=hashlib.sha256(results[name]["cubin"]).hexdigest()
    return {"status":"compiled_exact_cubin_for_mma_chain" if chain else "compiled_offline_not_gpu_jit_trace","modules":results}

def run(track,cubin=None):
    if track not in TRACKS+CHAIN_TRACKS:raise ValueError(track)
    start=time.time();d=Driver();before=telemetry()
    measured_start=time.time()
    try:
        if track in CHAIN_SHAPES:
            rows=gemm_layout(d,dynamic=True,shapes=(CHAIN_SHAPES[track],),tiled_ptx=transpose_ptx(1))
        elif track=="ldmatrix_mma":
            rows=ldmatrix_mma(d,cubin)
        else:
            rows=transpose(d,1 if track=="transpose_i8" else 4) if track.startswith("transpose_") else globals()[track](d)
        return dict(track=track,started_unix=start,measured_start_unix=measured_start,
                    measured_end_unix=time.time(),task_id=os.getenv("MODAL_TASK_ID"),
                    telemetry_before=before,telemetry_after=telemetry(),**d.props,rows=rows)
    finally:d.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--track",choices=TRACKS,required=True)
    print(json.dumps(run(p.parse_args().track),indent=2))

