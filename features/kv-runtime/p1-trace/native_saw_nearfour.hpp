#pragma once

#include "native_saw_capture.hpp"

namespace herd::kv::p1::nearfour {

inline constexpr unsigned max_prefix=640;
inline constexpr unsigned partition_rows=32;

// Zero outside the qualified fixed bound. Scratch belongs to the caller
// and stays allocated, exclusive and on the exact owner's device/stream.
std::size_t workspace_bytes(unsigned prefix) noexcept;

// Two HIP kernel launches. The owner must hold a live serialized borrow
// of one canonical *flat* arena; paged, holed, and noncanonical arenas
// are unsupported. Query and detached output are each 16x256 device F32.
// No stock-buffer write. On failure the detached scratch is unreadable to
// downstream consumers. A successful return includes actual stream drain
// and complete/finite receipts from all 16 heads. Unknown drain aborts.
Status submit(const NativeSawCapture&,NativeCaptureOwner,const long_g64::Layout&,
              const NativeSawCapture::LayerSelfRead&,int layer,unsigned position,
              const void* arena,std::size_t arena_bytes,const float* queries,
              float* detached,void* workspace,std::size_t bytes) noexcept;

} // namespace herd::kv::p1::nearfour
