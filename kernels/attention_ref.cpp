// Independent dense CPU reference. Reads padded binary16 Q/K/V; writes FP32 O.
// Does not share the GPU softmax, tile recurrence, fragment layout or probability rounding.
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
static double fp16(uint16_t x){
    int e=(x>>10)&31,m=x&1023;
    double v=e?std::ldexp(1.0+m/1024.0,e-15):std::ldexp(double(m),-24);
    return x&32768?-v:v;
}
int main(int argc,char** argv){
    if(argc!=7)return 2;
    int q=atoi(argv[1]),k=atoi(argv[2]),d=atoi(argv[3]),h=atoi(argv[4]),g=atoi(argv[5]),causal=atoi(argv[6]);
    if(q<1||k<q&&causal||d<1||h<1||g<1||h%g)return 3;
    int qp=(q+15)&~15,kp=(k+15)&~15;
    size_t nq=(size_t)h*qp*d,nk=(size_t)g*kp*d,n=nq+2*nk;
    std::vector<uint16_t> raw(n);if(fread(raw.data(),2,n,stdin)!=n)return 4;
    std::vector<double> data(n);for(size_t i=0;i<n;++i)data[i]=fp16(raw[i]);
    auto Q=data.data(),K=Q+nq,V=K+nk;
    std::vector<double> scores(k),acc(d);
    std::vector<float> out((size_t)h*q*d);
    double scale=1.0/std::sqrt(double(d));
    for(int head=0;head<h;++head){
        int kh=head/(h/g);
        const double* kk=K+(size_t)kh*kp*d;
        const double* vv=V+(size_t)kh*kp*d;
        for(int i=0;i<q;++i){
            const double* qq=Q+((size_t)head*qp+i)*d;
            int visible=causal?std::min(k,k-q+i+1):k;
            double mx=-INFINITY;
            for(int j=0;j<visible;++j){
                double dot=0;const double* key=kk+(size_t)j*d;
                #pragma omp simd reduction(+:dot)
                for(int x=0;x<d;++x)dot+=qq[x]*key[x];
                scores[j]=dot*scale;mx=std::max(mx,scores[j]);
            }
            std::fill(acc.begin(),acc.end(),0.0);double sum=0;
            for(int j=0;j<visible;++j){
                double p=std::exp(scores[j]-mx);sum+=p;const double* val=vv+(size_t)j*d;
                #pragma omp simd
                for(int x=0;x<d;++x)acc[x]+=p*val[x];
            }
            for(int x=0;x<d;++x)out[((size_t)head*q+i)*d+x]=float(acc[x]/sum);
        }
    }
    return fwrite(out.data(),4,out.size(),stdout)==out.size()?0:5;
}

