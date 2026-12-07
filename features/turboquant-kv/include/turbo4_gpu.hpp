#pragma once

#include <cstdint>

namespace herd::turbo4 {

// Device buffers contain rows of width floats and width/128 blocks of
// kBlockBytes. at, when non-null, is a device pointer to the first destination
// position. Calls enqueue on the supplied HIP stream and abort on invalid host
// arguments or immediate launch errors. Buffer bounds are caller-owned.
//
// A K row is width/128 blocks of {FP16 least-squares scale, 64 bytes of 4-bit
// indices}, low nibble first. 512 wide => 4 blocks => 264 bytes a row, against
// 544 for the upstream Q8_0 row.
constexpr int kBlockValues = 128;
constexpr int kBlockBytes = 66;

// Rows start on a two-byte boundary because kBlockBytes is even, so the FP16
// scale is always legally aligned; 16-byte vector loads are not available.
void store_key(const float* input, void* cache, int width, int64_t pos, int rows,
               const long long* at, void* stream);

void store_key_inkling(const float* input, void* cache, int width, int64_t pos, int rows,
                        const long long* at, void* stream);

// Destination K caches of up to kMax sequences, matching RowCaches::kMax in the
// engine so one call can serve every row of a batched step.
struct Turbo4RowCaches {
    static constexpr int kMax = 32;
    void* blocks[kMax] = {};
};

// Multi-sequence K store in one launch. input is [rows, width] and at[2 * r] is
// sequence r's first destination position (the engine's pairing), so the result
// is byte-identical to store_key() applied to each sequence's row in turn.
void store_key_rows(const float* input, const Turbo4RowCaches& caches, int width,
                    int rows, const long long* at, void* stream);

// Applies the analysis operator T^T = kUnit * D_s2 * H * D_s1 to rows
// consecutive rows of width floats, in place. T is the encoder's rotation and
// is orthogonal, so (T^T q) . (T^T k) == q . k: a query rotated once here meets
// keys that stay in the rotated domain, and no key is ever inverse-rotated.
// Exact match for turbo4_reference::wht(x, false) / analyze_128.
void rotate_query(float* x, int width, int rows, void* stream);

// Dequantizes rows rows starting at physical position first, inverse-rotating
// them into the caller's frame. Reference path for tests.
void gather(const void* cache, float* output, int width, int64_t first, int rows,
            void* stream);

}  // namespace herd::turbo4
