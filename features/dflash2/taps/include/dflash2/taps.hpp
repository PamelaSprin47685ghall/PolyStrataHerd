#pragma once

#include <cstdint>

namespace herd::dflash2 {

constexpr int kTapLayers = 8;
constexpr int kTapWidth = 2048;
constexpr uint32_t kTapBadPosition = 1;
constexpr uint32_t kTapBadOrder = 2;

// Valid only if both position and epoch match the consumer's committed row.
// The owner initializes tags to an invalid epoch before first use and owns the
// storage until the stream (including captured graphs) has finished.
struct TapTag {
    int64_t position;
    uint64_t epoch;
};

// The GGUF lists hidden_states ordinals (embedding occupies ordinal zero),
// not Qwen35 layer indices. Conversion to an engine layer is ordinal - 1;
// callers must verify the target model's indexing convention before use.
int tap_index(int hidden_state_ordinal) noexcept;

// Capture rows [nrows,2048] to storage [capacity,8,2048] and tags [capacity,8].
// Device positions are read at positions[row*position_stride] when supplied;
// otherwise rows start at host position. Each position must be non-negative,
// strictly increasing, and the batch span must be smaller than capacity.
// An invalid device batch sets status bits and writes no rows or tags. Status
// is a device uint32_t initialized to zero by the caller before the operation;
// nonzero status suppresses writes. The caller must inspect it before consuming
// results, including after graph replay. device_epoch overrides epoch when set;
// a zero device epoch disables all writes, including status updates.
// Rejects invalid host arguments with std::invalid_argument and immediate HIP
// launch errors with std::runtime_error. Enqueues on stream, no allocation or
// host synchronization. Calls targeting the same storage must be ordered on one
// stream; multiple sequences require disjoint storage, tags and status.
void capture_tap(const float* rows, float* storage, TapTag* tags, int capacity,
                 int hidden_state_ordinal, int64_t position, const int64_t* positions,
                 int position_stride, int nrows, uint64_t epoch,
                 const uint64_t* device_epoch, uint32_t* status, void* stream);

} // namespace herd::dflash2
