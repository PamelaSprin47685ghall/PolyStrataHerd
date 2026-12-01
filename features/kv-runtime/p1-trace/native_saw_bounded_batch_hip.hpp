#pragma once
#include "native_saw_bounded_batch.hpp"
#include "native_saw_multitile_group_kernel.hpp"

namespace herd::kv::p1 {
namespace dm=device_merge;
namespace sg=herd::saw::gpu;

struct SawBoundedDecodeScratch {
    std::uint16_t keys[saw_batch_rows*dm::width];
    sg::Status statuses[saw_batch_rows];
};

// Called only as a consume callback of a live authorized layer walk, or in
// a separate synthetic witness. Only enqueue; same owner stream retains and
// drains all supplied backing. A partial failed enqueue still needs a drain.
inline hipError_t enqueue_native_saw_bound_batch(const SawPhysicalBatch& batch,
        unsigned end,dm::Summary* states,const float* queries,
        SawBoundedDecodeScratch* decode,hipStream_t stream) noexcept {
    constexpr std::array<std::size_t,4> stride{128,8,512,32},width{128,8,256,16};
    if (!states || !queries || !decode || !stream || batch.physical_head>=2 ||
        batch.layer<3 || batch.layer>=40 || batch.layer%4!=3 ||
        batch.stride!=stride || batch.width!=width || !batch.rows ||
        batch.rows>saw_batch_rows || batch.start%saw_tile_rows || batch.start>=end ||
        batch.rows>end-batch.start ||
        (batch.rows%saw_tile_rows && batch.start+batch.rows!=end) ||
        batch.tiles!=(batch.rows+saw_tile_rows-1)/saw_tile_rows)
        return hipErrorInvalidValue;
    const auto n=batch.rows;
    for (std::size_t i=0;i<stride.size();++i)
        if (!batch_detail::bounded(batch.planes[i],(n-1)*stride[i]+width[i],i%2 ? 2 : 1))
            return hipErrorInvalidValue;

    const auto plane=[&](std::size_t i) {return batch.planes[i].origin;};
    const sg::ConstFineKeyRows key{reinterpret_cast<const std::uint8_t*>(plane(0)),
        reinterpret_cast<const std::uint16_t*>(plane(1)),n};
    const dm::PolyQ8ValueHead value{reinterpret_cast<const std::int8_t*>(plane(2)),
        reinterpret_cast<const std::uint16_t*>(plane(3)),stride[2],stride[3]/2,n};
    auto result=sg::decode_fine_key_g64_native_f16(key,0,n,decode->keys,dm::width,
                                                  decode->statuses,stream);
    if (result!=hipSuccess) return result;
    const auto q0=batch.physical_head*8;
    hipLaunchKernelGGL((dm::merge_multitile_group8<saw_batch_tiles>),dim3(8),dim3(dm::width),0,stream,
        states+q0,queries+q0*dm::width,decode->keys,decode->statuses,value,
        batch.start,static_cast<unsigned>(n),end);
    return hipGetLastError();
}

} // namespace herd::kv::p1

namespace herd::kv::p1 {
using SawBatchMap = Status(*)(void*,const long_g64::ReadTile&,SawMappedTile&) noexcept;

// Bounded experimental launcher, not a publishing path. The caller binds
// actual mapped allocations, zeroes/owns all 16 summaries and retains all
// backing through its own end-of-operation drain and current-lease check.
Status enqueue_native_saw_batched_layer(const NativeSawCapture&,NativeCaptureOwner,
        const long_g64::Layout&,const long_g64::TiledRead&,const NativeSawCapture::LayerSelfRead&,
        int layer,std::uint64_t query_position,SawBatchMap,void* mapping,
        device_merge::Summary* states,const float* queries,SawBoundedDecodeScratch*,
        std::size_t& successfully_enqueued_batches) noexcept;

// Optional detached normalization after the complete authorized walk.
// Does not publish: the caller must confirm all sixteen terminal receipts.
hipError_t enqueue_native_saw_batched_normalize(device_merge::Summary*,unsigned end,
                                                float* detached,hipStream_t) noexcept;
} // namespace herd::kv::p1
