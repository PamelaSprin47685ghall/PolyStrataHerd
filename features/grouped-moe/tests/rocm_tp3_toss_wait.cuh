#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include <herd_rocm_compat.cuh>
#include <rocm_tp3_toss_production.inc>
#include "rocm_tp3_toss_protocol.hpp"

namespace tp3_toss {

namespace source = herd::grouped_moe;

struct alignas(64) Line { uint32_t value; };
static_assert(sizeof(Line) == 64);

// First probes are not free even when both flags already match. The two
// bits identify missing peers in cyclic order (rank + 1, rank + 2).
struct Probe {
    uint64_t ticks, first_ticks;
    uint32_t first_miss, retries;
};

namespace detail {

// First four bits distinguish timeout/overrun on the two incoming edges.
template<bool Trace>
__device__ __forceinline__ uint32_t await_pair(Line& a, Line& b, uint32_t expected,
                                               uint64_t limit, Probe& probe) {
    const uint64_t start = wall_clock64();
    for (;;) {
        const uint32_t x = source::sym_tp3_load_flag_acq(&a.value);
        const uint32_t y = source::sym_tp3_load_flag_acq(&b.value);
        const uint64_t elapsed = wall_clock64() - start;
        if constexpr (Trace) {
            if (!probe.retries) {
                probe.first_miss = uint32_t(x < expected) | (uint32_t(y < expected) << 1);
                probe.first_ticks = elapsed;
            }
            probe.ticks = elapsed;
        }
        const Poll left = poll(x, expected, elapsed, limit);
        const Poll right = poll(y, expected, elapsed, limit);
        if (left == Poll::match && right == Poll::match) return 0;
        const uint32_t code = (left == Poll::timeout ? 1u : left == Poll::ahead ? 2u : 0u) |
                              (right == Poll::timeout ? 4u : right == Poll::ahead ? 8u : 0u);
        if (code) return code;
        if constexpr (Trace) ++probe.retries;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(1);
#endif
    }
}

} // namespace detail
} // namespace tp3_toss
