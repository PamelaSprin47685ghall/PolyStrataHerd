#include "native_saw_bounded_batch_hip.hpp"

namespace herd::kv::p1 {
Status enqueue_native_saw_batched_layer(const NativeSawCapture& capture,NativeCaptureOwner owner,
        const long_g64::Layout& layout,const long_g64::TiledRead& reader,
        const NativeSawCapture::LayerSelfRead& view,int layer,std::uint64_t query_position,
        SawBatchMap mapping_fn,void* mapping,device_merge::Summary* states,const float* queries,
        SawBoundedDecodeScratch* scratch,std::size_t& batches) noexcept {
    batches=0;
    int device=-1;
    hipStreamCaptureStatus mode{};
    auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(owner.stream));
    if (!states || !queries || !scratch || !mapping_fn || !stream ||
        query_position>=std::numeric_limits<unsigned>::max() ||
        hipGetDevice(&device)!=hipSuccess || device!=owner.device ||
        hipStreamIsCapturing(stream,&mode)!=hipSuccess || mode!=hipStreamCaptureStatusNone)
        return Status::invalid;
    const auto end=static_cast<unsigned>(query_position+1);
    for (std::size_t group:{0u,8u}) {
        const auto status=visit_native_saw_batches(capture,owner,layout,reader,view,layer,
            group,query_position,[&](const auto& t,auto& m){return mapping_fn(mapping,t,m);},
            [&](const auto& batch) {
                if (enqueue_native_saw_bound_batch(batch,end,states,queries,scratch,stream)!=hipSuccess)
                    return Status::invalid;
                ++batches;
                return Status::ok;
            });
        if (status!=Status::ok) return status;
    }
    return Status::ok;
}

hipError_t enqueue_native_saw_batched_normalize(device_merge::Summary* states,unsigned end,
                                                float* detached,hipStream_t stream) noexcept {
    if (!states || !end || !detached || !stream) return hipErrorInvalidValue;
    for (std::size_t i=0;i<long_g64::TiledRead::query_heads;++i) {
        hipLaunchKernelGGL(device_merge::normalize_candidate,dim3(1),dim3(device_merge::width),
                           0,stream,states+i,end,detached+i*device_merge::width);
        if (auto launched=hipGetLastError();launched!=hipSuccess) return launched;
    }
    return hipSuccess;
}
} // namespace herd::kv::p1
