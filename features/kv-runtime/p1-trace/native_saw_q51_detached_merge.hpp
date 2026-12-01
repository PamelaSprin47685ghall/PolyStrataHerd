#pragma once
#include "native_saw_capture.hpp"

namespace herd::kv::p1 {

struct Q51DetachedOutputs {
    long_g64::TiledVector prefix48, prefix52;
};

// Private only. Caller proves the accepted ledger epoch, canonical
// committed descriptors, external serialization and a live borrow of the
// arena and stream until return. Read-only arena, no new engine authority.
// Yields neither output on failure. Unknown HIP drain terminates without
// releasing borrowed backing or private scratch.
Status merge_q51_detached(const long_g64::Layout&, const void* arena,
                         std::size_t arena_bytes, NativeCaptureOwner, Epoch,
                         const std::array<long_g64::ReadTile,7>&,
                         const long_g64::TiledVector& q15, Q51DetachedOutputs&) noexcept;

} // namespace herd::kv::p1
