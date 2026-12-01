#pragma once
#include "saw/fine_key_gpu.hpp"
#include "herd_kv/long_g64_layout.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <limits>

namespace herd::kv::p1::device_merge {
namespace sg=herd::saw::gpu;
using herd::saw::diagnostic::PolyQ8ValueHead;
inline constexpr auto width=long_g64::Layout::channels;

struct Summary {
    double max,mass,weighted[width];
    std::uint64_t next;
    int error;
};
template<std::size_t tile_rows>
static __device__ __forceinline__ void merge_tile_body(Summary* all,const float* query,const std::uint16_t* keys,
        const sg::Status* statuses, PolyQ8ValueHead val,std::uint64_t start,
        unsigned count,unsigned end,double* dot,double& old_factor,double& new_factor,
        unsigned& bad) {
    const auto c=threadIdx.x;
    if (c==0) {
        if (all->error || all->next!=start || !count || start>=end || count>tile_rows ||
            count!=(end-start<tile_rows ? end-start : tile_rows))
            all->error=1;
    }
    __syncthreads();
    if (all->error) return;
    for (unsigned row=0;row<count;++row) {
        if (c==0) bad=0;
        __syncthreads();
        const bool key_ok=statuses[row]==sg::Status::ok;
        const auto v=herd::saw::diagnostic::load_poly_q8_value(val,row,c);
        const auto k=key_ok ? __half2float(__ushort_as_half(keys[row*width+c])) : 0.f;
        if (!key_ok || !v.valid || !isfinite(k) || !isfinite(query[c]) || !isfinite(v.value))
            atomicOr(&bad,1u);
        dot[c]=static_cast<double>(k)*query[c];
        __syncthreads();
        if (bad) {
            if (c==0) all->error=1;
            return;
        }
        for (unsigned stride=width/2;stride;stride/=2) {
            if (c<stride) dot[c]+=dot[c+stride];
            __syncthreads();
        }
        if (c==0) {
            const double score=dot[0]/16.;
            const auto m=all->mass ? fmax(score,all->max) : score;
            old_factor=all->mass ? exp(all->max-m) : 0.;
            new_factor=exp(score-m);
            all->max=m;
            all->mass=all->mass*old_factor+new_factor;
        }
        __syncthreads();
        all->weighted[c]=all->weighted[c]*old_factor+v.value*new_factor;
        __syncthreads();
    }
    if (c==0) all->next+=count;
}
template<std::size_t tile_rows>
static __global__ void merge_tile(Summary* all,const float* query,const std::uint16_t* keys,
        const sg::Status* statuses,PolyQ8ValueHead val,std::uint64_t start,
        unsigned count,unsigned end) {
    __shared__ double dot[width],old_factor,new_factor;
    __shared__ unsigned bad;
    merge_tile_body<tile_rows>(all,query,keys,statuses,val,start,count,end,dot,old_factor,new_factor,bad);
}
// Launch exactly eight blocks with width threads. Each block sees the
// same physical tile but owns its query, summary, and shared state.
template<std::size_t tile_rows>
static __global__ void merge_group8(Summary* first,const float* queries,const std::uint16_t* keys,
        const sg::Status* statuses,PolyQ8ValueHead val,std::uint64_t start,
        unsigned count,unsigned end) {
    if (blockIdx.x>=8) return;
    __shared__ double dot[width],old_factor,new_factor;
    __shared__ unsigned bad;
    const auto i=blockIdx.x;
    merge_tile_body<tile_rows>(first+i,queries+i*width,keys,statuses,val,start,count,end,
                              dot,old_factor,new_factor,bad);
}
static __global__ void normalize_candidate(Summary* all,unsigned end,float* candidate) {
    __shared__ bool ready;
    const auto c=threadIdx.x;
    if (c==0) {
        ready=!all->error && all->next==end && all->mass>0. && isfinite(all->mass);
        if (!ready) all->error=1;
    }
    __syncthreads();
    if (!ready) return;
    const auto value=all->weighted[c]/all->mass;
    if (!isfinite(value)) { atomicOr(&all->error,1); return; }
    constexpr double limit=std::numeric_limits<float>::max();
    candidate[c]=static_cast<float>(fmin(limit,fmax(-limit,value)));
}

} // namespace herd::kv::p1::device_merge
