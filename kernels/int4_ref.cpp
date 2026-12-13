#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_f16(float f) {
    uint32_t x;std::memcpy(&x,&f,4);
    uint32_t sign=(x>>16)&0x8000,exp=(x>>23)&255,mant=x&0x7fffff;
    if(exp==255)return uint16_t(sign|0x7c00|(mant?0x200:0));
    int e=int(exp)-127+15;
    if(e>=31)return uint16_t(sign|0x7c00);
    if(e<=0) {
        if(e<-10)return uint16_t(sign);
        mant|=0x800000;int shift=14-e;
        uint32_t v=mant>>shift,rem=mant&((1u<<shift)-1),half=1u<<(shift-1);
        if(rem>half||(rem==half&&(v&1)))++v;
        return uint16_t(sign|v);
    }
    uint32_t v=mant>>13,rem=mant&0x1fff;
    if(rem>0x1000||(rem==0x1000&&(v&1))) {
        ++v;if(v==0x400){v=0;++e;if(e>=31)return uint16_t(sign|0x7c00);}
    }
    return uint16_t(sign|(uint32_t(e)<<10)|v);
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign=uint32_t(h&0x8000)<<16,exp=(h>>10)&31,mant=h&1023,x;
    if(exp==0) {
        if(!mant)x=sign;
        else {int e=-14;while((mant&1024)==0){mant<<=1;--e;}mant&=1023;x=sign|(uint32_t(e+127)<<23)|(mant<<13);}
    } else if(exp==31)x=sign|0x7f800000|(mant<<13);
    else x=sign|((exp-15+127)<<23)|(mant<<13);
    float f;std::memcpy(&f,&x,4);return f;
}
static uint16_t half(float f){return f32_to_f16(f);}
static int q4(float v,float scale){int q=int(std::nearbyintf(v/scale));return std::max(-7,std::min(7,q));}
static void quant(const std::vector<uint16_t>& in,int rows,int k,std::vector<uint8_t>& packed,std::vector<float>& scales){
    int groups=k/64;packed.assign(size_t(rows)*k/2,0);scales.assign(size_t(rows)*groups,1);
    for(int r=0;r<rows;++r)for(int g=0;g<groups;++g){
        float mx=0;for(int i=0;i<64;++i)mx=std::max(mx,std::abs(f16_to_f32(in[size_t(r)*k+g*64+i])));
        float s=mx==0?1.0f:mx/7.0f;scales[size_t(r)*groups+g]=s;
        for(int i=0;i<64;i+=2){
            int a=q4(f16_to_f32(in[size_t(r)*k+g*64+i]),s);
            int b=q4(f16_to_f32(in[size_t(r)*k+g*64+i+1]),s);
            packed[size_t(r)*k/2+g*32+i/2]=uint8_t((a&15)|((b&15)<<4));
        }
    }
}
static int unpack(uint8_t x,int high){int q=high?(x>>4):(x&15);return (q^8)-8;}
int main(int argc,char**argv){
    if(argc!=5)return 2;
    int m=atoi(argv[1]),n=atoi(argv[2]),k=atoi(argv[3]),seed=atoi(argv[4]),rank=32;
    if(m<16||m%16||n<8||n%8||k<64||k%64)return 3;
    int groups=k/64;
    std::mt19937 rng(seed);std::uniform_int_distribution<int> dist(-31,31),ldist(-7,7);
    std::vector<uint16_t>A(size_t(m)*k),W(size_t(n)*k),L1(size_t(k)*rank),L2(size_t(n)*rank);
    for(auto&x:A)x=half(float(dist(rng))/32.0f);
    for(auto&x:W)x=half(float(dist(rng))/32.0f);
    for(auto&x:L1)x=half(float(ldist(rng))/256.0f);
    for(auto&x:L2)x=half(float(ldist(rng))/256.0f);
    std::vector<uint8_t>QA,QW;std::vector<float>SA,SW;
    quant(A,m,k,QA,SA);quant(W,n,k,QW,SW);
    std::vector<float>r16(size_t(m)*n),r44(size_t(m)*n),down(size_t(m)*rank),svd(size_t(m)*n);
    std::vector<float>wd(size_t(n)*k);
    for(int j=0;j<n;++j)for(int kk=0;kk<k;++kk){
        uint8_t b=QW[size_t(j)*k/2+kk/2];int q=unpack(b,kk&1);
        wd[size_t(j)*k+kk]=f16_to_f32(half(float(q)*SW[size_t(j)*groups+kk/64]));
    }
    for(int i=0;i<m;++i)for(int j=0;j<n;++j){
        double s16=0,s44=0;
        for(int g=0;g<groups;++g){
            int isum=0;for(int z=0;z<64;++z){
                int kk=g*64+z;
                double av=f16_to_f32(A[size_t(i)*k+kk]);
                s16+=av*wd[size_t(j)*k+kk];
                uint8_t ab=QA[size_t(i)*k/2+kk/2],wb=QW[size_t(j)*k/2+kk/2];
                isum+=unpack(ab,kk&1)*unpack(wb,kk&1);
            }
            s44+=double(isum)*SA[size_t(i)*groups+g]*SW[size_t(j)*groups+g];
        }
        r16[size_t(i)*n+j]=float(s16);r44[size_t(i)*n+j]=float(s44);
    }
    for(int i=0;i<m;++i)for(int r=0;r<rank;++r){
        double s=0;for(int kk=0;kk<k;++kk)s+=f16_to_f32(A[size_t(i)*k+kk])*f16_to_f32(L1[size_t(kk)*rank+r]);
        down[size_t(i)*rank+r]=float(s);
    }
    for(int i=0;i<m;++i)for(int j=0;j<n;++j){
        double s=r44[size_t(i)*n+j];
        for(int r=0;r<rank;++r)s+=double(down[size_t(i)*rank+r])*f16_to_f32(L2[size_t(j)*rank+r]);
        svd[size_t(i)*n+j]=float(s);
    }
    const char magic[8]={'T','4','M','1','1','V','1','\0'};
    uint32_t header[5]={uint32_t(m),uint32_t(n),uint32_t(k),uint32_t(rank),uint32_t(seed)};
    auto write=[&](const void*p,size_t z){return fwrite(p,1,z,stdout)==z;};
    if(!write(magic,8)||!write(header,sizeof(header)))return 4;
    if(!write(A.data(),A.size()*2)||!write(W.data(),W.size()*2)||!write(L1.data(),L1.size()*2)||!write(L2.data(),L2.size()*2))return 5;
    if(!write(QA.data(),QA.size())||!write(QW.data(),QW.size()))return 6;
    if(!write(SA.data(),SA.size()*4)||!write(SW.data(),SW.size()*4))return 7;
    if(!write(r16.data(),r16.size()*4)||!write(r44.data(),r44.size()*4)||!write(down.data(),down.size()*4)||!write(svd.data(),svd.size()*4))return 8;
    return 0;
}

