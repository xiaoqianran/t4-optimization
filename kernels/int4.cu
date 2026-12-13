#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ int s4(uint32_t x) {
    int v=int(x&15u);
    return (v^8)-8;
}
__device__ __forceinline__ int q4(float x,float scale) {
    int v=__float2int_rn(x/scale);
    return max(-7,min(7,v));
}
__device__ __forceinline__ uint32_t pack_half2(half a,half b) {
    return uint32_t(__half_as_ushort(a)) | (uint32_t(__half_as_ushort(b))<<16);
}

extern "C" __global__ void quantize_rows(
    const half* __restrict__ input,uint8_t* __restrict__ packed,float* __restrict__ scales,
    int rows,int k) {
    __shared__ float mx[64];
    int tid=threadIdx.x,row=blockIdx.y,group=blockIdx.x;
    int idx=row*k+group*64+tid;
    float v=__half2float(input[idx]);
    mx[tid]=fabsf(v);
    __syncthreads();
    for(int step=32;step;step>>=1) {
        if(tid<step)mx[tid]=fmaxf(mx[tid],mx[tid+step]);
        __syncthreads();
    }
    float scale=mx[0]/7.0f;
    if(scale==0.0f)scale=1.0f;
    if(tid==0)scales[row*(k/64)+group]=scale;
    if(tid<32) {
        int i0=row*k+group*64+tid*2;
        int q0=q4(__half2float(input[i0]),scale);
        int q1=q4(__half2float(input[i0+1]),scale);
        packed[row*(k/2)+group*32+tid]=uint8_t((q0&15)|((q1&15)<<4));
    }
}

extern "C" __global__ void dequantize_w4(
    const uint8_t* __restrict__ packed,const float* __restrict__ scales,half* __restrict__ output,
    int rows,int k) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int total=rows*k;
    if(i>=total)return;
    int row=i/k,kk=i%k;
    uint8_t byte=packed[row*(k/2)+kk/2];
    int q=s4((kk&1)?(byte>>4):byte);
    float v=float(q)*scales[row*(k/64)+kk/64];
    output[i]=__float2half_rn(v);
}

extern "C" __global__ void gemm_w4a4_sm75(
    const uint8_t* __restrict__ ap,const uint8_t* __restrict__ wp,
    const float* __restrict__ as,const float* __restrict__ ws,float* __restrict__ out,
    int m,int n,int k) {
    int lane=threadIdx.x,group=lane>>2,pair=lane&3;
    int row=blockIdx.x*8+group;
    int col0=blockIdx.y*8+pair*2;
    int groups=k/64;
    float out0=0.0f,out1=0.0f;
    #pragma unroll 1
    for(int g=0;g<groups;++g) {
        int c0=0,c1=0;
        #pragma unroll
        for(int chunk=0;chunk<2;++chunk) {
            int kb=g*64+chunk*32+pair*8;
            uint32_t a=*reinterpret_cast<const uint32_t*>(ap+row*(k/2)+kb/2);
            uint32_t b=*reinterpret_cast<const uint32_t*>(wp+(blockIdx.y*8+group)*(k/2)+kb/2);
            asm volatile(
                "mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 "
                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                : "+r"(c0),"+r"(c1) : "r"(a),"r"(b));
        }
        float sa=as[row*groups+g];
        float sw0=ws[col0*groups+g];
        float sw1=ws[(col0+1)*groups+g];
        out0+=float(c0)*(sa*sw0);
        out1+=float(c1)*(sa*sw1);
    }
    if(row<m && col0+1<n) {
        out[row*n+col0]=out0;
        out[row*n+col0+1]=out1;
    }
}

extern "C" __global__ void gemm_w4a16_fused(
    const half* __restrict__ a,const uint8_t* __restrict__ wp,const float* __restrict__ ws,
    float* __restrict__ out,int m,int n,int k) {
    int lane=threadIdx.x,group=lane>>2,pair=lane&3;
    int row0=blockIdx.x*16+group,row1=row0+8;
    int col=blockIdx.y*8+group,col0=blockIdx.y*8+pair*2;
    float c0=0,c1=0,c2=0,c3=0;
    int groups=k/64;
    for(int kb=0;kb<k;kb+=8) {
        uint32_t a0=*reinterpret_cast<const uint32_t*>(a+row0*k+kb+pair*2);
        uint32_t a1=*reinterpret_cast<const uint32_t*>(a+row1*k+kb+pair*2);
        uint8_t byte=wp[col*(k/2)+(kb+pair*2)/2];
        int q0=s4(uint32_t(byte)&15u),q1=s4(uint32_t(byte)>>4);
        float scale=ws[col*groups+kb/64];
        half w0=__float2half_rn(float(q0)*scale);
        half w1=__float2half_rn(float(q1)*scale);
        uint32_t b=pack_half2(w0,w1);
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
            : "r"(a0),"r"(a1),"r"(b));
    }
    if(row0<m && col0+1<n) {
        out[row0*n+col0]=c0;out[row0*n+col0+1]=c1;
        if(row1<m){out[row1*n+col0]=c2;out[row1*n+col0+1]=c3;}
    }
}

extern "C" __global__ void fused_quantize_lora_down(
    const half* __restrict__ input,const half* __restrict__ l1,
    uint8_t* __restrict__ packed,float* __restrict__ scales,
    float* __restrict__ partial,int rows,int k,int rank) {
    __shared__ float mx[64];
    int tid=threadIdx.x,row=blockIdx.y,group=blockIdx.x;
    int base=row*k+group*64;
    mx[tid]=fabsf(__half2float(input[base+tid]));
    __syncthreads();
    for(int step=32;step;step>>=1){
        if(tid<step)mx[tid]=fmaxf(mx[tid],mx[tid+step]);
        __syncthreads();
    }
    float scale=mx[0]/7.0f;if(scale==0.0f)scale=1.0f;
    if(tid==0)scales[row*(k/64)+group]=scale;
    if(tid<32){
        int q0=q4(__half2float(input[base+tid*2]),scale);
        int q1=q4(__half2float(input[base+tid*2+1]),scale);
        packed[row*(k/2)+group*32+tid]=uint8_t((q0&15)|((q1&15)<<4));
        float sum=0.0f;
        #pragma unroll 1
        for(int i=0;i<64;++i)
            sum+=__half2float(input[base+i])*__half2float(l1[(group*64+i)*rank+tid]);
        partial[(row*(k/64)+group)*rank+tid]=sum;
    }
}

extern "C" __global__ void reduce_lora_down(
    const float* __restrict__ partial,float* __restrict__ down,int rows,int groups,int rank) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,total=rows*rank;
    if(i>=total)return;
    int row=i/rank,r=i%rank;float sum=0.0f;
    for(int g=0;g<groups;++g)sum+=partial[(row*groups+g)*rank+r];
    down[i]=sum;
}

extern "C" __global__ void half_to_float_kernel(const half* __restrict__ in,float* __restrict__ out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__half2float(in[i]);
}
extern "C" __global__ void add_kernel(float* __restrict__ out,const float* __restrict__ x,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]+=x[i];
}

