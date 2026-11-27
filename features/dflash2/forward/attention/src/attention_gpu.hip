#include <dflash2/attention_gpu.hpp>
#include <hip/hip_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace herd::dflash2::gpu {
namespace {
__device__ double normalized(const float* x, const float* w, int d, int dim, double inv) {
    return double(float(double(x[d]) * inv * w[d]));
}
__device__ double coord(const float* x, const float* w, int d, int dim, int rot,
                        double theta, int64_t pos, double inv) {
    if (d >= rot) return normalized(x,w,d,dim,inv);
    int half=rot/2, i=d%half;
    double a=normalized(x,w,i,dim,inv), b=normalized(x,w,i+half,dim,inv);
    double angle=double(pos)*pow(theta,-2.0*double(i)/rot);
    return double(float(d<half ? a*cos(angle)-b*sin(angle) : b*cos(angle)+a*sin(angle)));
}
__device__ double inverse_norm(const float* x, int dim, double eps) {
    double s=0; for(int d=0;d<dim;++d) s+=double(x[d])*x[d];
    double v=s/dim+eps;
    // Divide by the square root rather than calling rsqrt, so the source
    // expression is the one the CPU reference writes: 1.0/std::sqrt(v). rsqrt is
    // allowed several ulp of error and the scale multiplies the whole row, so its
    // error moves every normalized element and can push a coordinate across a
    // float midpoint, changing the Q8_1 code of its 32-element block downstream.
    // Writing the same expression is not proof of the same result: whether the
    // device square root and division round like the host's is not established,
    // and this build does not pin the compiler's floating-point flags.
    return v>0 ? 1.0/sqrt(v) : 0;
}
// Keep the running value sum in double, matching the CPU reference's final
// float conversion. Online and two-pass softmax, and host and device math,
// can still produce different results. The fixed array limits supported head
// dimensions to 256.
constexpr int kMaxDim = 256;
// One wave owns a query head row and each lane holds its slice of the head
// dimension in registers. The previous shape ran one thread per (row, head)
// with a 256-element accumulator in local memory: at most 64 threads in the
// whole grid, so roughly 1/60 of the device's lanes were busy, every key
// streamed 2 KiB of accumulator through local memory, and every multiply ran
// at the FP64 rate. Now a (row, head) pair is one wave and the accumulator
// slice stays in registers.
constexpr int kLanes = 32;
constexpr int kPerLane = (kMaxDim + kLanes - 1) / kLanes;

// Normalize and rotate each head once. A key is shared by many query heads;
// recomputing its rotary coordinates inside every dot product is redundant.
__global__ void prepare(const float* input, const float* weights, const int64_t* positions,
                        int rows, int heads, int dim, int rot, float theta, float eps,
                        float* output) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=rows*heads) return;
    const int64_t pos=positions[t/heads];
    if(pos<0) { __builtin_trap(); return; }
    const float* x=input+size_t(t)*dim;
    float* y=output+size_t(t)*dim;
    const double inv=inverse_norm(x,dim,eps);
    for(int d=0;d<dim;++d) y[d]=float(coord(x,weights,d,dim,rot,theta,pos,inv));
}

__global__ void compute(const float* q,const float* k,const float* v,int nq,int nk,int nh,int nkh,int dim,
                        const float* qw,const float* kw,const int64_t* qp,const int64_t* kp,
                        float eps,int rot,float theta,bool causal,int window,float* out) {
    const int h=blockIdx.x, r=blockIdx.y, lane=threadIdx.x, kh=h/(nh/nkh);
    const float* x=q+(size_t(r)*nh+h)*dim; float* y=out+(size_t(r)*nh+h)*dim;
    // Each lane owns dims lane, lane+kLanes, ... -- at most eight values for
    // a 256-wide head. The slice stays in registers, so a key costs no local
    // memory traffic at all.
    float xv[kPerLane];
    #pragma unroll
    for(int i=0;i<kPerLane;++i) { const int d=lane+kLanes*i; xv[i]=d<dim?x[d]:0.0f; }
    double acc[kPerLane];
    #pragma unroll
    for(int i=0;i<kPerLane;++i) acc[i]=0.0;
    __shared__ double red[kLanes];
    double mx=-INFINITY, sum=0;
    // The reference multiplies the dot product by the double reciprocal of
    // sqrt(dim); dividing by sqrt(dim) is not the same rounding. Compute the
    // reciprocal once so both sides form the same product of the same two
    // doubles.
    const double qscale=1.0/sqrt(double(dim));
    // NaN and negative infinity do not increase the CPU maximum; their
    // weights are zero. Positive infinity makes the maximum non-finite and
    // causes the CPU reference to zero the entire output row.
    bool poisoned=false;
    for(int j=0;j<nk;++j) {
        int64_t a=qp[r], b=kp[j];
        // A negative position is a caller error, not an invisible key. Skipping
        // it silently turns a masked-out row into an all-zero output that looks
        // like a valid answer; the CPU reference throws here. A kernel cannot
        // throw, so it traps and the next stream synchronization reports it.
        if(a<0 || b<0) { __builtin_trap(); return; }
        // Every lane of the wave reads the same a and b and, once the dot is
        // reduced, the same score, so these branches are wave-uniform and the
        // reductions below always meet the whole wave.
        if(causal && b>a) continue;
        if(window>0) { uint64_t dist=a>=b?uint64_t(a)-uint64_t(b):uint64_t(b)-uint64_t(a); if(dist>=uint64_t(window)) continue; }
        const float* z=k+(size_t(j)*nkh+kh)*dim;
        double dot=0;
        #pragma unroll
        for(int i=0;i<kPerLane;++i) { const int d=lane+kLanes*i; if(d<dim) dot+=double(xv[i])*double(z[d]); }
        // Tree-sum across the wave. This is the one rounding the change is
        // allowed to alter: the score's low bit. acc[d] below still rescales
        // and adds in ascending key order with the same double arithmetic, so
        // every output element keeps the old accumulation exactly.
        red[lane]=dot; __syncwarp();
        for(int off=kLanes/2;off>0;off>>=1) { if(lane<off) red[lane]+=red[lane+off]; __syncwarp(); }
        double score=red[0]*qscale;
        if(isnan(score) || score == -INFINITY) continue;
        if(score == INFINITY) { poisoned=true; continue; }
        double m=fmax(mx,score), old=isfinite(mx)?exp(mx-m):0, w=exp(score-m);
        sum=sum*old+w;
        // A key whose weight underflowed to zero contributes nothing, and the
        // CPU reference skips it outright. Accumulating it anyway forms
        // 0 * Inf = NaN whenever that key carries a non-finite value, which
        // poisons the whole output row while the reference stays finite. The
        // skip is not an approximation: a zero weight means the maximum did
        // not move, so old is exactly 1 and the rescale is the only surviving
        // effect.
        const float* vv=v+(size_t(j)*nkh+kh)*dim;
        // A new maximum can also make every prior contribution underflow.
        // Reset rather than multiply a potentially non-finite sum by zero.
        if(old==0.0) { for(int i=0;i<kPerLane;++i) acc[i]=0.0; }
        // old is exactly 1.0 whenever this key did not raise the running
        // maximum, and multiplying by 1.0 is the identity for every bit
        // pattern, infinities and NaN included. Skipping that multiplication
        // therefore changes no result, and a long prefix spends almost every
        // key in that branch.
        if(w==0.0) { if(old!=1.0) { for(int i=0;i<kPerLane;++i) acc[i]*=old; } }
        else if(old==1.0) { for(int i=0;i<kPerLane;++i) { const int d=lane+kLanes*i; if(d<dim) acc[i]+=w*double(vv[d]); } }
        else if(old==0.0) { for(int i=0;i<kPerLane;++i) { const int d=lane+kLanes*i; if(d<dim) acc[i]=w*double(vv[d]); } }
        else { for(int i=0;i<kPerLane;++i) { const int d=lane+kLanes*i; if(d<dim) acc[i]=acc[i]*old+w*double(vv[d]); } }
        mx=m;
    }
    // The CPU reference zeroes a row whose denominator is not positive. Match
    // it, so a non-finite sum cannot emit an unnormalized accumulation; a
    // poisoned row is zeroed for the same reason the reference's infinite
    // maximum zeroes it.
    for(int i=0;i<kPerLane;++i) {
        const int d=lane+kLanes*i;
        if(d<dim) y[d]=(!poisoned && sum>0)?float(acc[i]/sum):0.0f;
    }
}
}
void attention_with_workspace(const float* q,const float* k,const float* v,int nq,int nk,int nh,int nkh,int dim,
               const float* qw,const float* kw,const int64_t* qp,const int64_t* kp,
               float eps,int rot,float theta,bool causal,int window,float* out,void* stream,float* prepared) {
    if(nq<0 || nk<0 || nh<=0 || nkh<=0 || nh%nkh || dim<=0 || dim>kMaxDim || rot<0 || rot>dim || rot%2 ||
       !(eps>=0) || !std::isfinite(eps) || (rot && (!(theta>0)||!std::isfinite(theta))) ||
       !qw || !kw || (nq && (!q || !qp || !out)) || (nk && (!k || !v || !kp)) ||
       size_t(nq)*size_t(nh)>2147483647u)
        throw std::invalid_argument("DFlash2 GPU attention: invalid arguments");
    if(!nq) return;
    const int count=nq*nh;
    if(size_t(nk)*size_t(nkh)>2147483647u)
        throw std::invalid_argument("DFlash2 GPU attention: too many key heads");
    if(!prepared) throw std::invalid_argument("DFlash2 GPU attention: null workspace");
    const size_t qvalues=size_t(count)*dim;
    auto s=static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(prepare,dim3((count+127)/128),dim3(128),0,s,q,qw,qp,nq,nh,dim,rot,theta,eps,prepared);
    const int keys=nk*nkh;
    if(keys) hipLaunchKernelGGL(prepare,dim3((keys+127)/128),dim3(128),0,s,k,kw,kp,nk,nkh,dim,rot,theta,eps,prepared+qvalues);
    hipLaunchKernelGGL(compute,dim3(nh,nq),dim3(kLanes),0,s,
                       prepared,prepared+qvalues,v,nq,nk,nh,nkh,dim,qw,kw,qp,kp,eps,rot,theta,causal,window,out);
    const hipError_t err=hipGetLastError();
    if(err!=hipSuccess) throw std::runtime_error(std::string("DFlash2 GPU attention: ")+hipGetErrorString(err));
}
void attention(const float* q,const float* k,const float* v,int nq,int nk,int nh,int nkh,int dim,
               const float* qw,const float* kw,const int64_t* qp,const int64_t* kp,
               float eps,int rot,float theta,bool causal,int window,float* out,void* stream) {
    if(nq<0 || nk<0 || nh<=0 || nkh<=0 || dim<=0 || dim>kMaxDim ||
       size_t(nq)*size_t(nh)>2147483647u || size_t(nk)*size_t(nkh)>2147483647u)
        throw std::invalid_argument("DFlash2 GPU attention: invalid dimensions");
    if(!nq) {
        attention_with_workspace(q,k,v,nq,nk,nh,nkh,dim,qw,kw,qp,kp,eps,rot,theta,causal,window,out,stream,nullptr);
        return;
    }
    const size_t values=(size_t(nq)*nh+size_t(nk)*nkh)*size_t(dim);
    float* prepared=nullptr;
    hipError_t err=hipMalloc(&prepared,values*sizeof(float));
    if(err!=hipSuccess) throw std::runtime_error(std::string("DFlash2 GPU attention allocation: ")+hipGetErrorString(err));
    try {
        attention_with_workspace(q,k,v,nq,nk,nh,nkh,dim,qw,kw,qp,kp,eps,rot,theta,causal,window,out,stream,prepared);
        err=hipStreamSynchronize(static_cast<hipStream_t>(stream));
    } catch (...) { (void)hipStreamSynchronize(static_cast<hipStream_t>(stream)); (void)hipFree(prepared); throw; }
    const hipError_t free_err=hipFree(prepared);
    if(err==hipSuccess) err=free_err;
    if(err!=hipSuccess) throw std::runtime_error(std::string("DFlash2 GPU attention: ")+hipGetErrorString(err));
}
}
