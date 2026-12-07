#pragma once

#include <cstdint>

namespace herd::turbo3 {

// Device buffers contain rows of width floats and width/128 50-byte blocks.
// at, when non-null, is a device pointer to the first destination position.
// ring wraps store positions only; gather reads consecutive physical positions.
// Calls enqueue on the supplied HIP stream and abort on invalid host arguments
// or immediate launch errors. Buffer bounds are caller-owned.
// K rows contain width int8 codes followed by width/32 FP16 scales.
void store_key(const float* input, void* cache, int width, int64_t pos, int rows,
               const long long* at, int ring, void* stream);

void store(const float* input, void* cache, int width, int64_t pos, int rows,
           const long long* at, int ring, void* stream);
void store_inkling(const float* input, void* cache, int width, int64_t pos, int rows,
                    const long long* at, void* stream);
void gather(const void* cache, float* output, int width, int64_t first, int rows,
            void* stream);

// Destination V caches of up to kMax sequences, matching RowCaches::kMax in the
// engine so one call can serve every row of a batched step.
struct Turbo3RowCaches {
    static constexpr int kMax = 32;
    void* blocks[kMax] = {};
};

// Multi-sequence V store in one launch. input is [rows, width] and at[2 * r] is
// sequence r's first destination position (the engine's pairing), so the result
// is byte-identical to store() applied to each sequence's rows in turn.
void store_rows(const float* input, const Turbo3RowCaches& caches, int width,
                int rows, const long long* at, void* stream);

// Inverse-rotates rows consecutive rows of width floats each, once per row
// rather than once per key. Exact because the forward rotation is orthogonal
// and the softmax weights a caller accumulates with are per-key scalars.
void inverse_wht_rows(float* x, int width, int rows, void* stream);

}  // namespace herd::turbo3
