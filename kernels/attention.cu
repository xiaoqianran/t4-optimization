// M10 mechanism implementation: SM75 WMMA prefill and scalar split-KV decode.
// FP16 Q/K/V, FP32 scores/state/output. WMMA PV rounds unnormalized P to FP16.
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
using namespace nvcuda;
__device__ __forceinline__ float warp_sum(float x) {
    for(int t=16;t;t>>=1) x+=__shfl_down_sync(0xffffffff,x,t);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
    for(int t=16;t;t>>=1) x=fmaxf(x,__shfl_down_sync(0xffffffff,x,t));
    return x;
}
__device__ __forceinline__ int round16(int x){return (x+15)&~15;}
__device__ __forceinline__ int visible_keys(int qi,int q,int k,int causal) {
    return causal?min(k,k-q+qi+1):k;
}
// Input is scaled FP32 QK, output FP16 normalized P.
extern "C" __global__ void material_softmax(const float* scores,half* p,int q,int k,int h,int causal) {
    int qi=blockIdx.x%q, row=blockIdx.x, t=threadIdx.x, lane=t&31, warp=t>>5;
    int valid=visible_keys(qi,q,k,causal);
    __shared__ float scratch[4],m,l;
    float a=-CUDART_INF_F;
    for(int j=t;j<valid;j+=128) a=fmaxf(a,scores[(size_t)row*k+j]);
    a=warp_max(a); if(lane==0)scratch[warp]=a; __syncthreads();
    if(t==0){m=fmaxf(fmaxf(scratch[0],scratch[1]),fmaxf(scratch[2],scratch[3]));} __syncthreads();
    a=0;
    for(int j=t;j<valid;j+=128)a+=expf(scores[(size_t)row*k+j]-m);
    a=warp_sum(a); if(lane==0)scratch[warp]=a; __syncthreads();
    if(t==0)l=scratch[0]+scratch[1]+scratch[2]+scratch[3]; __syncthreads();
    for(int j=t;j<k;j+=128)p[(size_t)row*k+j]=__float2half_rn(j<valid?expf(scores[(size_t)row*k+j]-m)/l:0.0f);
}
// 1 warp / CTA / 16 query rows. Keep Q fragments in registers. Score/P and
// accumulated O occupy shared memory. Explicit O rescaling preserves online state.
// No global score matrix. This is a readable WMMA reference, not a production FlashAttention port.
template<int D> __device__ void online_wmma_body(const half* Q,const half* K,const half* V,float* O,
                                                int q,int k,int h,int g,int causal,float scale) {
    int lane=threadIdx.x, qt=blockIdx.x, head=blockIdx.y, qi0=qt*16;
    int qp=round16(q),kp=round16(k),kh=head/(h/g);
    const half* qq=Q+(size_t)head*qp*D+qi0*D;
    const half* kk=K+(size_t)kh*kp*D;
    const half* vv=V+(size_t)kh*kp*D;
    __shared__ __align__(32) float scores[16*16],out[16*D];
    __shared__ __align__(32) half probs[16*16];
    __shared__ float m[16],l[16],alpha[16];
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> qa[D/16];
    #pragma unroll
    for(int b=0;b<D/16;++b)wmma::load_matrix_sync(qa[b],qq+b*16,D);
    for(int i=lane;i<16*D;i+=32)out[i]=0;
    if(lane<16){m[lane]=-CUDART_INF_F;l[lane]=0;alpha[lane]=1;}
    __syncwarp();
    int limit=causal?visible_keys(min(q-1,qi0+15),q,k,1):k;
    for(int kt=0;kt<limit;kt+=16) {
        wmma::fragment<wmma::accumulator,16,16,16,float> s;
        wmma::fill_fragment(s,0.0f);
        #pragma unroll
        for(int b=0;b<D/16;++b) {
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> kb;
            wmma::load_matrix_sync(kb,kk+(size_t)kt*D+b*16,D);
            wmma::mma_sync(s,qa[b],kb,s);
        }
        wmma::store_matrix_sync(scores,s,16,wmma::mem_row_major);
        __syncwarp();
        if(lane<16) {
            int qi=qi0+lane, valid=qi<q?min(16,max(0,visible_keys(qi,q,k,causal)-kt)):0;
            float next=m[lane],sum=0.0f;
            for(int j=0;j<valid;++j)next=fmaxf(next,scores[lane*16+j]*scale);
            float a=valid?(l[lane]>0?expf(m[lane]-next):0.0f):1.0f;
            for(int j=0;j<16;++j){
                float p=j<valid?expf(scores[lane*16+j]*scale-next):0.0f;
                sum+=p;probs[lane*16+j]=__float2half_rn(p);
            }
            l[lane]=l[lane]*a+sum; m[lane]=next; alpha[lane]=a;
        }
        __syncwarp();
        for(int i=lane;i<16*D;i+=32)out[i]*=alpha[i/D];
        __syncwarp();
        wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> pa;
        wmma::load_matrix_sync(pa,probs,16);
        #pragma unroll
        for(int b=0;b<D/16;++b){
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> vb;
            wmma::fragment<wmma::accumulator,16,16,16,float> c;
            wmma::load_matrix_sync(vb,vv+(size_t)kt*D+b*16,D);
            wmma::load_matrix_sync(c,out+b*16,D,wmma::mem_row_major);
            wmma::mma_sync(c,pa,vb,c);
            wmma::store_matrix_sync(out+b*16,c,D,wmma::mem_row_major);
        }
        __syncwarp();
    }
    for(int i=lane;i<16*D;i+=32){
        int r=i/D, c=i%D;
        if(qi0+r<q)O[((size_t)head*q+qi0+r)*D+c]=out[i]/l[r];
    }
}
#define WMMA(D) extern "C" __global__ void online_wmma_##D(const half* q,const half* k,const half* v,float* o,int nq,int nk,int h,int g,int causal,float scale){online_wmma_body<D>(q,k,v,o,nq,nk,h,g,causal,scale);}
WMMA(64)
WMMA(96)
WMMA(128)

// Decode: partition KV into contiguous 32-token tiles. Four warps compute QK;
// 128 threads update vector numerator, FP32 probabilities. Split=1 has no merge.
extern "C" __global__ void decode_tile(const half* Q,const half* K,const half* V,float* O,float* partial,
                                       int q,int k,int d,int h,int g,int causal,int splits,float scale) {
    int row=blockIdx.x, part=blockIdx.y, qi=row%q, head=row/q,kh=head/(h/g);
    int t=threadIdx.x,lane=t&31,warp=t>>5,valid=visible_keys(qi,q,k,causal);
    int tiles=(valid+31)/32, per=(tiles+splits-1)/splits;
    int begin=part*per*32,end=min(valid,(part+1)*per*32);
    const half* qq=Q+((size_t)head*round16(q)+qi)*d;
    const half* kk=K+(size_t)kh*round16(k)*d;
    const half* vv=V+(size_t)kh*round16(k)*d;
    __shared__ float scores[32],weights[32],m,l,alpha;
    float acc=0.0f;
    if(t==0){m=-CUDART_INF_F;l=0;}
    __syncthreads();
    float qv[4]={0,0,0,0};
    #pragma unroll
    for(int x=0;x<4;++x)if(lane+32*x<d)qv[x]=__half2float(qq[lane+32*x]);
    for(int start=begin;start<end;start+=32){
        #pragma unroll
        for(int group=0;group<8;++group){
            int j=group*4+warp,idx=start+j;
            float s=0.0f;
            if(idx<end){
                #pragma unroll
                for(int x=0;x<4;++x)if(lane+32*x<d)s+=qv[x]*__half2float(kk[(size_t)idx*d+lane+32*x]);
            }
            s=warp_sum(s);
            if(lane==0)scores[j]=idx<end?s*scale:-CUDART_INF_F;
        }
        __syncthreads();
        if(t<32){
            float mx=__shfl_sync(0xffffffff,warp_max(scores[t]),0);
            float next=fmaxf(m,mx),a=l>0?expf(m-next):0.0f;
            float p=expf(scores[t]-next);
            weights[t]=p;
            float sum=__shfl_sync(0xffffffff,warp_sum(p),0);
            if(t==0){l=l*a+sum;m=next;alpha=a;}
        }
        __syncthreads();
        if(t<d){
            acc*=alpha;
            for(int j=0;j<32&&start+j<end;++j)acc+=weights[j]*__half2float(vv[(size_t)(start+j)*d+t]);
        }
        __syncthreads();
    }
    if(splits==1){
        if(t<d)O[(size_t)row*d+t]=acc/l;
    }else{
        float* p=partial+((size_t)row*splits+part)*(d+2);
        if(t<d)p[t]=acc;
        if(t==0){p[d]=m;p[d+1]=l;}
    }
}
extern "C" __global__ void decode_merge(const float* partial,float* O,int d,int splits){
    int row=blockIdx.x,t=threadIdx.x;
    const float* p=partial+(size_t)row*splits*(d+2);
    __shared__ float scales[64],denom;
    if(t==0){
        float m=-CUDART_INF_F,l=0;
        for(int j=0;j<splits;++j)m=fmaxf(m,p[j*(d+2)+d]);
        for(int j=0;j<splits;++j){float a=expf(p[j*(d+2)+d]-m);scales[j]=a;l+=a*p[j*(d+2)+d+1];}
        denom=l;
    }
    __syncthreads();
    if(t<d){
        float acc=0;
        for(int j=0;j<splits;++j)acc+=scales[j]*p[j*(d+2)+t];
        O[(size_t)row*d+t]=acc/denom;
    }
}


// Register-resident SM75 variant: 16x8x8 MMA, four-lane row softmax,
// shared V laid out as compact 8-column tiles for LDSM.trans.
__device__ __forceinline__ unsigned pack2(float a,float b){
    return unsigned(__half_as_ushort(__float2half_rn(a))) |
           (unsigned(__half_as_ushort(__float2half_rn(b)))<<16);
}
__device__ __forceinline__ unsigned read2(const half* p){
    return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ void mma75(float *c,unsigned a0,unsigned a1,unsigned b){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a0),"r"(a1),"r"(b));
}
__device__ __forceinline__ float max4(float x){
    x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,1,4));
    return fmaxf(x,__shfl_xor_sync(0xffffffff,x,2,4));
}
__device__ __forceinline__ float sum4(float x){
    x+=__shfl_xor_sync(0xffffffff,x,1,4);
    return x+__shfl_xor_sync(0xffffffff,x,2,4);
}
__device__ __forceinline__ void online_row(float *s,float &m,float &l,float &a,unsigned &p0,unsigned &p1){
    float nm=fmaxf(m,max4(fmaxf(fmaxf(s[0],s[1]),fmaxf(s[2],s[3]))));
    a=isfinite(nm)?(l>0?expf(m-nm):0.0f):1.0f;
    float p[4];
    #pragma unroll
    for(int j=0;j<4;++j)p[j]=isfinite(s[j])?expf(s[j]-nm):0.0f;
    l=l*a+sum4(p[0]+p[1]+p[2]+p[3]);m=nm;
    p0=pack2(p[0],p[1]);p1=pack2(p[2],p[3]);
}
template<int D> __device__ void register_attention(const half* Q,const half* K,const half* V,float* O,
                                                  int q,int k,int h,int g,int causal,float scale){
    int lane=threadIdx.x, group=lane>>2, pair=lane&3, qi0=blockIdx.x*16, head=blockIdx.y;
    int qp=round16(q),kp=round16(k),kh=head/(h/g);
    const half* qq=Q+((size_t)head*qp+qi0)*D;
    const half* kk=K+(size_t)kh*kp*D;
    const half* vv=V+(size_t)kh*kp*D;
    __shared__ __align__(16) half vt[16*D];
    unsigned qa[D/8][2];
    float accum[D/8][4];
    #pragma unroll
    for(int b=0;b<D/8;++b){
        qa[b][0]=read2(qq+group*D+b*8+pair*2);
        qa[b][1]=read2(qq+(group+8)*D+b*8+pair*2);
        #pragma unroll
        for(int j=0;j<4;++j)accum[b][j]=0;
    }
    float m0=-CUDART_INF_F,m1=-CUDART_INF_F,l0=0,l1=0;
    int limit=causal?visible_keys(min(q-1,qi0+15),q,k,1):k;
    int valid0=qi0+group<q?visible_keys(qi0+group,q,k,causal):0;
    int valid1=qi0+group+8<q?visible_keys(qi0+group+8,q,k,causal):0;
    for(int kt=0;kt<limit;kt+=16){
        float c0[4]={0,0,0,0},c1[4]={0,0,0,0};
        #pragma unroll
        for(int b=0;b<D/8;++b){
            unsigned kb0=read2(kk+(size_t)(kt+group)*D+b*8+pair*2);
            unsigned kb1=read2(kk+(size_t)(kt+group+8)*D+b*8+pair*2);
            mma75(c0,qa[b][0],qa[b][1],kb0);
            mma75(c1,qa[b][0],qa[b][1],kb1);
        }
        float s0[4],s1[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            int key=kt+pair*2+(j&1)+(j>=2?8:0);
            float a=j<2?c0[j]:c1[j-2];
            float b=j<2?c0[j+2]:c1[j];
            s0[j]=key<valid0?a*scale:-CUDART_INF_F;
            s1[j]=key<valid1?b*scale:-CUDART_INF_F;
        }
        float a0,a1;unsigned p00,p01,p10,p11;
        online_row(s0,m0,l0,a0,p00,p01);
        online_row(s1,m1,l1,a1,p10,p11);
        // Coalesced half2 global loads; per-8-column shared tiles are 16x8.
        for(int i=2*lane;i<16*D;i+=64){
            int row=i/D,col=i%D;
            *reinterpret_cast<unsigned*>(vt+(col/8)*128+row*8+col%8)=read2(vv+(size_t)(kt+row)*D+col);
        }
        __syncwarp();
        #pragma unroll
        for(int b=0;b<D/8;++b){
            unsigned vb0,vb1;
            unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(vt+b*128+((lane>>3)&1)*64+(lane&7)*8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(vb0),"=r"(vb1):"r"(addr));
            accum[b][0]*=a0;accum[b][1]*=a0;accum[b][2]*=a1;accum[b][3]*=a1;
            mma75(accum[b],p00,p10,vb0);
            mma75(accum[b],p01,p11,vb1);
        }
        __syncwarp();
    }
    #pragma unroll
    for(int b=0;b<D/8;++b){
        int col=b*8+pair*2;
        if(qi0+group<q){
            float* o=O+((size_t)head*q+qi0+group)*D+col;
            o[0]=accum[b][0]/l0;o[1]=accum[b][1]/l0;
        }
        if(qi0+group+8<q){
            float* o=O+((size_t)head*q+qi0+group+8)*D+col;
            o[0]=accum[b][2]/l1;o[1]=accum[b][3]/l1;
        }
    }
}
#define MMA75(D) extern "C" __global__ void online_mma_##D(const half* q,const half* k,const half* v,float* o,int nq,int nk,int h,int g,int causal,float scale){register_attention<D>(q,k,v,o,nq,nk,h,g,causal,scale);}
MMA75(64)
MMA75(96)
MMA75(128)

