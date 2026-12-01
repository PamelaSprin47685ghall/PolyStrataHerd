#pragma once
#include "native_saw_device_merge_kernel.hpp"

namespace herd::kv::p1::device_merge {

// Exactly eight 256-lane blocks, each holding its own Q summary. The
// decoder has already produced this whole bounded batch on this stream.
template<unsigned tiles_per_batch>
static __global__ void merge_multitile_group8(Summary* first,const float* queries,
        const std::uint16_t* keys,const sg::Status* statuses,PolyQ8ValueHead v,
        std::uint64_t start,unsigned count,unsigned end) {
    constexpr unsigned logical_tile=8;
    if (blockIdx.x>=8) return;
    __shared__ double dot[width],old_factor,new_factor;
    __shared__ unsigned bad;
    const auto i=blockIdx.x;
    auto* state=first+i;
    if (!count || count>tiles_per_batch*logical_tile || start>=end ||
        (start%logical_tile) || (count>end-start) || v.rows!=count ||
        (count%logical_tile && start+count!=end)) {
        if (threadIdx.x==0) state->error=1;
        return;
    }
    for (unsigned off=0;off<count;off+=logical_tile) {
        const unsigned n=count-off<logical_tile ? count-off : logical_tile;
        auto local=v;
        local.codes+=off*v.code_row_stride;
        local.scale_bits+=off*v.scale_row_stride;
        local.rows=n;
        merge_tile_body<logical_tile>(state,queries+i*width,keys+off*width,statuses+off,
            local,start+off,n,end,dot,old_factor,new_factor,bad);
        // Per-block sticky error: rejected descriptor never authorizes a
        // later tile. No block writes another query's state or decoded K.
        __syncthreads();
        if (state->error) return;
    }
}
} // namespace herd::kv::p1::device_merge
