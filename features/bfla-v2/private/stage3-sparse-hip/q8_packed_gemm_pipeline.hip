// Fixed synthetic tile comparator, no model, production hook or runtime selection.
#include "q8_packed_gemm_pipeline.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

namespace herd::bfla_v2::stage3::packed_gemm {
namespace {
constexpr unsigned threads=256, qcols=tile_rows*q_heads;
__device__ float decoded(Plane p,Index row,unsigned j,int* bad) {
    const auto code=p.codes[row*code_stride+j];
    const auto s=p.scales[row*scale_stride+j/32];
    const unsigned e=(s>>10)&31;
    const float value=code*__half2float(__ushort_as_half(s));
    if (code==-128 || (s&0x8000) || e==31 || !::isfinite(value) || ::fabsf(value)>half_max) {
        atomicOr(bad,1); return 0.f;
    }
    return value;
}
__global__ void pack_kv(Backing b,const Index* ids,unsigned m, bool missing,
                        std::uint16_t* k,std::uint16_t* v,int* bad) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=m*kv_width) return;
    const auto row=i/kv_width, j=i%kv_width;
    const Index wanted=row+(missing && row>=128?128:0);
    const Index actual=ids[row];
    if (actual!=wanted || actual>=tile_end) {
        atomicOr(bad,1); k[i]=v[i]=0; return; // no bad pointer/NaN to BLAS
    }
    k[i]=__half_as_ushort(__float2half(decoded(b.key,actual,j,bad)));
    v[i]=__half_as_ushort(__float2half(decoded(b.value,actual,j,bad)));
}
__global__ void group_q(const float* q,std::uint16_t* packed,int* bad) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=qcols*width) return;
    const auto j=i%width, qh=i/width, h=qh%q_heads, t=qh/q_heads;
    float x=q[i];
    if (!::isfinite(x) || ::fabsf(x)>half_max) { atomicOr(bad,1); x=0; }
    packed[((h/per*tile_rows+t)*per+h%per)*width+j]=__half_as_ushort(__float2half(x));
}
__global__ void causal_weights(const float* scores,const Index* ids,unsigned m,
                               std::uint16_t* weights,float* mass,int* bad) {
    const auto col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=qcols) return;
    float peak=-INFINITY;
    const auto cutoff=tile_begin+(col%cols)/per+1;
    const auto* s=scores+col*m;
    auto* w=weights+col*m;
    for (unsigned i=0;i<m;++i) if (ids[i]<cutoff) {
        if (!::isfinite(s[i])) { atomicOr(bad,1); continue; }
        peak=::fmaxf(peak,s[i]);
    }
    float sum=0.f;
    for (unsigned i=0;i<m;++i) {
        // Do not load a logically future score to max or exp.
        const auto value=ids[i]<cutoff && ::isfinite(peak) && ::isfinite(s[i]) ? ::expf(s[i]-peak) : 0.f;
        const auto half=__float2half(value);
        w[i]=__half_as_ushort(half);
        sum+=__half2float(half);  // stock rounds unnormalized exp
    }
    if (!::isfinite(sum) || sum<1.f || sum>m) { atomicOr(bad,1); sum=1.f; }
    mass[col]=sum;
}
__global__ void finish_tile(const float* grouped,const float* mass,float* tentative,int* bad) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=qcols*width) return;
    const auto j=i%width, qh=i/width, h=qh%q_heads, t=qh/q_heads;
    const auto col=(h/per*tile_rows+t)*per+h%per;
    const float out=grouped[col*width+j]/mass[col]; // f32, never re-round to half
    if (!::isfinite(out)) { atomicOr(bad,1); tentative[i]=0.f; }
    else tentative[i]=out;
}
void ok(hipError_t e) { if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void queued() { ok(hipPeekAtLastError()); }
} // namespace
// This internal fixture owns every allocation separately. Not a foreign
// buffer/alias admission API. Host membership lives until stream drain.
bool publish_fixed(hipblasHandle_t h,hipStream_t s,const Backing& b,const float* q,bool missing,
                   const Scratch& w,float* out) {
    const auto& plan=missing?kept:full;
    if (!verify_plan(plan,missing) || b.ready_exclusive!=tile_end ||
        b.key.code_count!=tile_end*code_stride || b.value.code_count!=tile_end*code_stride ||
        b.key.scale_count!=tile_end*scale_stride || b.value.scale_count!=tile_end*scale_stride)
        throw std::invalid_argument("not fixed packed comparator fixture");
    hipStreamCaptureStatus capture{};
    ok(hipStreamIsCapturing(s,&capture));
    if (capture!=hipStreamCaptureStatusNone) throw std::logic_error("packed comparator forbids capture");
    try {
        const auto m=plan.packed_rows;
        ok(hipMemsetAsync(w.invalid,0,sizeof(int),s));
        ok(hipMemcpyAsync(w.absolute,plan.absolute.data(),m*sizeof(Index),hipMemcpyHostToDevice,s));
        pack_kv<<<m*kv_width/threads,threads,0,s>>>(b,w.absolute,m,missing,w.dk,w.dv,w.invalid);
        group_q<<<qcols*width/threads,threads,0,s>>>(q,w.dq,w.invalid);
        queued();
        scores(h,s,missing,w.dk,w.dq,w.score);
        causal_weights<<<qcols/threads,threads,0,s>>>(w.score,w.absolute,m,w.weights,w.mass,w.invalid);
        queued();
        weighted_values(h,s,missing,w.dv,w.weights,w.grouped);
        finish_tile<<<qcols*width/threads,threads,0,s>>>(w.grouped,w.mass,w.tentative,w.invalid);
        queued();
        ok(hipStreamSynchronize(s));
        int invalid=1; ok(hipMemcpy(&invalid,w.invalid,sizeof(int),hipMemcpyDeviceToHost));
        if (invalid) return false;
        ok(hipMemcpyAsync(out,w.tentative,plan.projected_f32_bytes,hipMemcpyDeviceToDevice,s));
        ok(hipStreamSynchronize(s));
        return true;
    } catch (...) {
        if (hipStreamSynchronize(s)!=hipSuccess) std::terminate();
        throw;
    }
}
}
