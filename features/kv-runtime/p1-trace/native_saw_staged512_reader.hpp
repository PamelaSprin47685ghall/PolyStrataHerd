#pragma once
#include "native_saw_capture.hpp"

namespace herd::kv::p1 {
struct SawStaged512Read {
    std::array<float,16*256> pre_gate{};
    std::size_t physical_batches=0;
};
std::size_t saw_staged512_workspace_bytes() noexcept;

// Detached reader only. Caller is the exact current original projection
// adapter and holds all private backing and the owner stream exclusively.
Status read_staged512_layer(const NativeSawCapture&,NativeCaptureOwner,SeqKey,Epoch,
       const long_g64::Layout&,const void* arena,std::size_t arena_bytes,
       const float* native_query,int layer,std::uint64_t position,
       void* workspace,std::size_t workspace_bytes,SawStaged512Read&) noexcept;
} // namespace herd::kv::p1
