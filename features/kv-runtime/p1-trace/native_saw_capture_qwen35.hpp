#pragma once
#include "native_saw_capture.hpp"
#include "saw/gpu.hpp"
#include <qwen35.hpp>

namespace herd::kv::p1 {
// Compile with pinned private layout access. Must be called by the owner
// immediately AFTER original Qwen35::attn_store for this exact block.
Status qwen35_capture_view(strata::poly::Qwen35&, const strata::poly::Qwen35::Block&,
    SeqKey, int layer, std::int64_t pos, int count, NativeF32Capture& out) noexcept;
Status qwen35_capture_endpoint(strata::poly::Qwen35&, SeqKey, NativeAcceptedEndpoint& out) noexcept;
NativeShadowEncodeReceipt qwen35_encode_capture(const NativeF32Capture&, const long_g64::Layout&,
    void* arena, std::size_t arena_bytes, float* stage, std::size_t stage_floats,
    saw::gpu::Status* statuses, std::size_t status_count) noexcept;

// Separate private 512-resident profile; append and scratch stay at <=128.
Status qwen35_capture_view_staged512(strata::poly::Qwen35&,const strata::poly::Qwen35::Block&,
    SeqKey,int layer,std::int64_t pos,int count,NativeF32Capture&) noexcept;
Status qwen35_capture_endpoint_staged512(strata::poly::Qwen35&,SeqKey,NativeAcceptedEndpoint&) noexcept;
NativeShadowEncodeReceipt qwen35_encode_capture_staged512(const NativeF32Capture&,const long_g64::Layout&,
    void* arena,std::size_t arena_bytes,float* stage,std::size_t stage_floats,
    saw::gpu::Status*,std::size_t status_count) noexcept;
Status qwen35_capture_view_formal640(strata::poly::Qwen35&,const strata::poly::Qwen35::Block&,
    SeqKey,int layer,std::int64_t pos,int count,NativeF32Capture&) noexcept;
Status qwen35_capture_endpoint_formal640(strata::poly::Qwen35&,SeqKey,NativeAcceptedEndpoint&) noexcept;
NativeShadowEncodeReceipt qwen35_encode_capture_formal640(const NativeF32Capture&,const long_g64::Layout&,
    void* arena,std::size_t arena_bytes,float* stage,std::size_t stage_floats,
    saw::gpu::Status*,std::size_t status_count) noexcept;
} // namespace herd::kv::p1
