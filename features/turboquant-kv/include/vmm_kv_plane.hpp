#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace herd::vmm {

// Contiguous GPU VA backed by independently mapped chunks using the device's
// recommended allocation granularity (2 MiB on RX 6800). Row offsets are exact
// bytes: rows may straddle chunks and only wholly dead chunks can be punched.
class VmmKvPlane {
public:
    VmmKvPlane() = default;
    ~VmmKvPlane() noexcept;

    VmmKvPlane(const VmmKvPlane&) = delete;
    VmmKvPlane& operator=(const VmmKvPlane&) = delete;

    VmmKvPlane(VmmKvPlane&& other) noexcept;
    VmmKvPlane& operator=(VmmKvPlane&& other) noexcept;

    // Query device VMM support and reserve contiguous VA for `max_rows * row_bytes`
    // rounded up to chunk granularity. On CUDA `stream` must be the stream the
    // owner uses for this plane; reservation is refused while it is capturing.
    // Returns false if VMM is unsupported or reservation fails.
    bool reserve(std::size_t max_rows, std::size_t row_bytes, int device = 0, void* stream = nullptr);

    // Ensure every chunk overlapping [first_row, end_row) is physically mapped,
    // page-table settled, and zero-initialized on `stream` when newly mapped.
    // Re-maps chunks previously punched by punch_hole(), so a sealed prefix can be
    // reconstructed in place; a whole remapped chunk is defined-zero, so a later
    // partial unseal never decodes stale VRAM. Returns true on success (including
    // empty range), false on OOM/error.
    bool ensure_mapped(std::size_t first_row, std::size_t end_row, void* stream);

    // Same operation for several planes on one device; settle the page tables
    // once after all new mappings and before any GPU clear.
    static bool ensure_mapped(VmmKvPlane* const* planes, std::size_t count,
                              std::size_t first_row, std::size_t end_row, void* stream);
    struct Range {
        VmmKvPlane* plane;
        std::size_t first, end;
    };
    // Same device and at most one range per plane. Commit before the first clear.
    static bool ensure_ranges(const Range* ranges, std::size_t count, void* stream);

    // Unmap and release all chunks STRICTLY contained inside [first_row, end_row).
    // Boundary chunks partially shared with live rows outside [first_row, end_row)
    // are never touched. Reservation padding past max_rows() is not live.
    // Returns physical bytes freed in this call.
    //
    // `already_synced` defaults to false: `stream` is synchronized first, unless
    // the caller already quiesced every prior use of these rows on it. Passing
    // true lets a multi-layer seal hoist one sync instead of one per layer.
    // Pass defer_settle only when no survivor is read before settle_mappings().
    std::size_t punch_hole(std::size_t first_row, std::size_t end_row, void* stream,
                           bool already_synced = false, bool defer_settle = false);

    // Physical bytes that punch_hole would release, excluding holes and any
    // chunk shared with a live row outside the range.
    std::size_t punchable_bytes(std::size_t first_row, std::size_t end_row) const noexcept;

    // Physical bytes that ensure_mapped would allocate for the same range.
    std::size_t missing_bytes(std::size_t first_row, std::size_t end_row) const noexcept;

    // True iff every chunk overlapping [first_row, end_row) is currently mapped.
    // Empty range returns true; out-of-bounds or unreserved returns false.
    bool is_range_mapped(std::size_t first_row, std::size_t end_row) const noexcept;

    // Highest exclusive row boundary, at most max_rows(), such that every chunk
    // overlapping [start_row, result) is mapped. Returns start_row when the chunk
    // covering it is unmapped, max_rows() when the mapped run reaches the end, and
    // 0 for an unreserved plane. Exposes the exact first row of an unmapped 2 MiB
    // chunk frontier for post-seal decode and HIP Graph replay safety.
    std::size_t mapped_end_row_from(std::size_t start_row) const noexcept;

    // True iff any chunk overlapping [0, end_row) is currently unmapped. Empty
    // range returns false; an unreserved plane returns true.
    bool has_hole_before(std::size_t end_row) const noexcept;

    // Mirror the mapped topology of `src` over [0, end_row) into `this`: map the
    // dst chunks `src` has, unmap the dst chunks `src` lacks, then device-copy each
    // shared chunk, clipped to the committed row interval. Newly mapped dst
    // chunks are zero-filled before the copy. Dst chunks at or beyond
    // end_row are released so no stale tail keeps physical memory. Never touches
    // unmapped VA.
    bool copy_mapped_from(const VmmKvPlane& src, std::size_t end_row, void* stream);

    // Unmap and release all mapped handles and free the VA reservation. Idempotent.
    void release() noexcept;

    void* data() const noexcept { return va_; }
    bool valid() const noexcept { return va_ != nullptr; }
    int device() const noexcept { return device_; }

    std::size_t mapped_bytes() const noexcept { return mapped_chunks_ * chunk_bytes_; }
    std::size_t total_punched_bytes() const noexcept { return total_punched_bytes_; }
    std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::size_t chunk_bytes() const noexcept { return chunk_bytes_; }
    std::size_t row_bytes() const noexcept { return row_bytes_; }
    std::size_t max_rows() const noexcept { return max_rows_; }
    std::size_t mapped_chunks() const noexcept { return mapped_chunks_; }
    std::size_t punched_chunks() const noexcept { return punched_chunks_; }

private:
    void punch_indices(std::size_t first_row, std::size_t end_row,
                       std::size_t& first, std::size_t& end) const noexcept;
    struct Mapping {
        VmmKvPlane* plane;
        std::size_t index;
    };
    static bool map_chunks(const std::vector<Mapping>& missing, void* stream);

    void* va_ = nullptr;
    int device_ = 0;
    std::size_t max_rows_ = 0;
    std::size_t row_bytes_ = 0;
    std::size_t chunk_bytes_ = 0;
    std::size_t reserved_bytes_ = 0;
    std::size_t mapped_chunks_ = 0;
    std::size_t punched_chunks_ = 0;
    std::size_t total_punched_bytes_ = 0;
    // Encodes hipMemGenericAllocationHandle_t (0 == unmapped).
    std::vector<std::uint64_t> handles_;
};

// Settle queued page-table updates before any device access to a new mapping.
void settle_mappings(int device) noexcept;

// A single VMM allocation, unlike the independently punchable KV planes.
class VmmBlock {
public:
    VmmBlock() = default;
    ~VmmBlock() noexcept;
    VmmBlock(const VmmBlock&) = delete;
    VmmBlock& operator=(const VmmBlock&) = delete;

    bool allocate(std::size_t bytes, int device);
    void* data() const noexcept { return va_; }
    std::size_t bytes() const noexcept { return bytes_; }

private:
    void* va_ = nullptr;
    std::size_t bytes_ = 0;
    std::uint64_t handle_ = 0;
    int device_ = 0;
};

struct SealBudget {
    std::size_t released = 0;
    std::size_t tail = 0;
    bool uses_vmm = false;

    bool admits(std::size_t bank) const noexcept {
        return released > tail && released - tail > bank;
    }
};

// Plan the physical change for a prefix punch and the adjacent live tail.
// Non-VMM pointers contribute nothing; lookup is only used on the seal path.
SealBudget seal_budget(const void* const* bases, std::size_t count,
                       std::size_t seal_end, std::size_t tail_rows);

// Returns true iff `device` supports HIP VMM. The legacy output parameter
// receives the recommended allocation granularity (minimum only as fallback).
bool query_vmm_support(int device = 0, std::size_t* out_min_granularity = nullptr) noexcept;

}  // namespace herd::vmm
