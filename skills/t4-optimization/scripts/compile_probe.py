"""CPU-only offline compile targeted SM75; run under official/fork environments separately."""
import argparse,json,re,traceback
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource, compile
from triton.backends.compiler import GPUTarget
@triton.jit
def fp16(A,B,C):
    i=tl.arange(0,32); k=tl.arange(0,32); j=tl.arange(0,32)
    a=tl.load(A+i[:,None]*32+k[None,:]); b=tl.load(B+k[:,None]*32+j[None,:])
    v=tl.dot(a,b,tl.full((32,32),0,tl.float32)); tl.store(C+i[:,None]*32+j[None,:],v)
@triton.jit
def int8(A,B,C):
    i=tl.arange(0,32); k=tl.arange(0,64); j=tl.arange(0,32)
    a=tl.load(A+i[:,None]*64+k[None,:]); b=tl.load(B+k[:,None]*32+j[None,:])
    v=tl.dot(a,b,tl.full((32,32),0,tl.int32)); tl.store(C+i[:,None]*32+j[None,:],v)
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,fn,d,o in [('fp16',fp16,'*fp16','*fp32'),('int8',int8,'*i8','*i32')]:
        row=dict(name=name,compiler=triton.__version__,compiler_path=triton.__file__,compile_ok=False)
        try:
            kernel=compile(ASTSource(fn,signature={'A':d,'B':d,'C':o}),target=GPUTarget('cuda',75,32),options={'num_warps':4,'num_stages':1})
            ptx=kernel.asm['ptx'];assert '.target sm_75' in ptx
            (args.output/(name+'.ptx')).write_text(ptx)
            (args.output/(name+'.cubin')).write_bytes(kernel.asm['cubin'])
            row.update(compile_ok=True,mma=len(re.findall(r'\b(?:mma\.sync|wmma\.mma)',ptx)),fma=len(re.findall(r'\b(?:fma|mad)\.',ptx)),shared=kernel.metadata.shared)
        except Exception as e:
            (args.output/(name+'.error.txt')).write_text(traceback.format_exc());row['error']=str(e)
        rows.append(row);print(json.dumps(row),flush=True)
    (args.output/'results.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
