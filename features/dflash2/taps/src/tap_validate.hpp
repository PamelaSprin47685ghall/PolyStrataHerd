#pragma once

// One source of truth for the capture position rule, shared by the GPU kernel
// and by the host-side exhaustive test (tests/tap_validate_test.cpp). The HIP
// attributes below are empty in a plain C++ translation unit, which is how the
// test and the engine adapter compile this header.
#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define HERD_TAP_HD __host__ __device__
#else
#define HERD_TAP_HD
#endif

#include <dflash2/taps.hpp>

#include <cstdint>

namespace herd::dflash2 {
namespace detail {

// Error bits for one capture launch. Row i is positions[i * stride], or
// position + i when positions is null.
//
// The rule is whole-batch on purpose: strictly increasing non-negative
// positions with a span smaller than capacity occupy pairwise distinct ring
// slots, so two rows of one launch can never write the same slot. Every block
// of the capture kernel calls this with identical arguments, which makes the
// result launch-uniform; a block may therefore never write while another block
// would reject the batch.
HERD_TAP_HD inline uint32_t tap_batch_error(const int64_t* positions, int position_stride,
                                            int nrows, int64_t position, int capacity) {
    uint32_t err = 0;
    int64_t first = 0;
    int64_t previous = 0;
    for (int i = 0; i < nrows; ++i) {
        const int64_t p = positions ? positions[int64_t(i) * position_stride] : position + i;
        if (p < 0 || p == INT64_MAX) err |= kTapBadPosition;
        if (i == 0) first = p;
        else {
            if (p <= previous) err |= kTapBadOrder;
            // Negative p is already invalid. Subtraction is safe only once both
            // operands are non-negative and strictly ordered.
            if (first >= 0 && p >= 0 && p > first && uint64_t(p - first) >= uint64_t(capacity))
                err |= kTapBadOrder;
        }
        previous = p;
    }
    return err;
}

} // namespace detail
} // namespace herd::dflash2
