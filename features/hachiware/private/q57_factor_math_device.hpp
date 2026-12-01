#pragma once
#include <hip/hip_runtime.h>
namespace herd::hachiware::sage::q57_factor_math_device {
inline constexpr unsigned rows=8,width=256;
__device__ inline double reduce(double x,double* work,unsigned c) {
    work[c]=x;
    __syncthreads();
    for(unsigned step=width/2;step;step/=2) {
        if(c<step) work[c]+=work[c+step];
        __syncthreads();
    }
    const auto r=work[0];
    __syncthreads(); // every thread reads before next use of this scratch
    return r;
}
template<class Factors, class Output>
__device__ void run_block(const Factors& s,const float* query,const float* self_key,
                          const float* self_value,unsigned query_position,Output& out) {
    __shared__ double cc[width/2], ss[width/2], frequency[width/2], tmp[width], weight[rows+1];
    __shared__ double beta,self_weight;
    __shared__ unsigned bad;

    const unsigned c=threadIdx.x;
    if(c==0) {
        bad = query_position<rows || s.rotary_dimensions<2 || s.rotary_dimensions>width || s.rotary_dimensions%2 ||
              !isfinite(s.theta_scale) || s.theta_scale<=0 || s.theta_scale>1;
    }
    __syncthreads();
    if(!isfinite(query[c]) || !isfinite(self_key[c]) || !isfinite(self_value[c]) ||
       !isfinite(s.key_basis[c]) || !isfinite(s.value_basis[c])) atomicOr(&bad,1u);
    if(c<rows && (s.positions[c]!=query_position-rows+c || !isfinite(s.key_coefficient[c]) ||
       !isfinite(s.value_coefficient[c]))) atomicOr(&bad,1u);
    __syncthreads();
    if(bad) {if(c==0) out.status=2; return;}

    const auto half=s.rotary_dimensions/2;
    if(c<half) {
        const double q0=query[c],q1=query[c+half],k0=s.key_basis[c],k1=s.key_basis[c+half];
        cc[c]=q0*k0+q1*k1; ss[c]=q1*k0-q0*k1;
        frequency[c]=pow(double(s.theta_scale),double(c));
    }
    const double tail=reduce(c>=s.rotary_dimensions ? double(query[c])*s.key_basis[c] : 0.,tmp,c);
    for(unsigned i=0;i<rows;++i) {
        double pair=0;
        if(c<half) {
            const double theta=double(s.positions[i])*frequency[c];
            pair=cc[c]*cos(theta)+ss[c]*sin(theta);
        }
        const auto rotated=reduce(pair,tmp,c);
        if(c==0) weight[i]=s.key_coefficient[i]*(tail+rotated)/16.;
    }
    const auto new_score=reduce(double(query[c])*self_key[c],tmp,c);
    if(c==0) {
        weight[rows]=new_score/16.;
        double maximum=weight[0],sum=0;
        for(auto& a:weight) {
            if(!isfinite(a)) bad=1;
            maximum=fmax(maximum,a);
        }
        if(!bad) {
            for(auto& a:weight) {a=exp(a-maximum);sum+=a;}
            beta=0;
            for(unsigned i=0;i<rows;++i)beta+=weight[i]*s.value_coefficient[i];
            beta/=sum;
            self_weight=weight[rows]/sum;
            if(!isfinite(beta) || !isfinite(self_weight)) bad=1;
        }
    }
    __syncthreads();
    if(bad) {if(c==0) out.status=2; return;}
    const double x=beta*s.value_basis[c]+self_weight*self_value[c];
    if(isfinite(x)) out.values[c]=x; else atomicOr(&bad,1u);
    __syncthreads();
    if(c==0) out.status=bad ? 2 : 1;
}
} // namespace herd::hachiware::sage::q57_factor_math_device
