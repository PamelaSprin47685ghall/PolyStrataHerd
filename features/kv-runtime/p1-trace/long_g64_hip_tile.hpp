#pragma once

#include "herd_kv/long_g64_tiled_read.hpp"

#include <hip/hip_runtime_api.h>

namespace herd::kv::long_g64 {

// Exactly one bounded tile. No engine state or stream ownership is acquired.
struct HipTileScratch {
    std::size_t rows = 0, half_k = 0, k_status = 0, decoded_k = 0, decoded_v = 0, bytes = 0;
};

inline Status hip_tile_scratch(std::size_t rows, HipTileScratch& out) noexcept {
    if (!rows || rows > TiledRead::max_tile_rows) return Status::limit;
    // Bounded rows and fixed 256-wide vectors; every offset is 4B aligned.
    const auto half = rows * Layout::channels * sizeof(std::uint16_t);
    const auto decoded = rows * Layout::channels * sizeof(float);
    const auto k = half + rows * sizeof(std::uint32_t);
    out = {rows, 0, half, k, k + decoded, k + 2 * decoded};
    return Status::ok;
}

inline Status canonical_tile(const Layout& layout, const ReadTile& t,
                             const HipTileScratch& ws) noexcept {
    if (!t.rows.count || t.rows.count > ws.rows) return Status::limit;
    constexpr Layout::Plane kinds[]{Layout::Plane::key_codes, Layout::Plane::key_scales,
                                     Layout::Plane::value_codes, Layout::Plane::value_scales};
    for (std::size_t i = 0; i < t.planes.size(); ++i) {
        Layout::Slice want{};
        const auto result = layout.slice(t.layer, t.kv_head, kinds[i], t.rows, want);
        if (result != Status::ok) return result;
        const auto& got = t.planes[i];
        if (got.offset != want.offset || got.stride != want.stride ||
            got.row_bytes != want.row_bytes || got.count != want.count ||
            got.extent != want.extent) return Status::invalid;
    }
    return Status::ok;
}

// Trusted PRIVATE caller supplies the actual layout arena and a disjoint
// device allocation. Invoke only as the synchronous loader of TiledRead,
// with externally serialized owner/stream use and no graph capture. The
// loader itself grants no authority to read a tile; the CPU prepared or
// committed path must authorize it. H16 inverse produces native F16 K,
// then K and V are converted to FP32 and merged by the CPU reference.
class HipTileLoader final {
public:
    HipTileLoader(Layout layout, const void* arena, std::size_t arena_bytes,
                  void* scratch, std::size_t scratch_bytes, std::size_t tile_rows,
                  hipStream_t stream) noexcept;
    HipTileLoader(const HipTileLoader&) = delete;
    HipTileLoader& operator=(const HipTileLoader&) = delete;

    Status operator()(const ReadTile& tile, float* host_k, float* host_v) noexcept;
    hipError_t last_hip_error() const noexcept { return last_; }

private:
    Layout layout_;
    const std::byte* arena_;
    std::byte* scratch_;
    HipTileScratch plan_{};
    hipStream_t stream_;
    int device_ = -1;
    Status ready_ = Status::invalid;
    hipError_t last_ = hipSuccess;
};
} // namespace herd::kv::long_g64
