#pragma once

#include <cstdint>

#ifdef __HIPCC__
#define TP3_R8_HD __host__ __device__
#else
#define TP3_R8_HD
#endif

namespace tp3_r8 {

// A nonempty bucket consumes at least one slot for its first task and
// 128 for each subsequent one. One rank owns at most 86 of 256 experts.
constexpr int slice_rows = 128;
constexpr int max_slots = 1024 * 8;
constexpr int capacity = 86 + (max_slots - 86) / slice_rows;
static_assert(capacity == 149 && slice_rows % 8 == 0);

struct Task {
    int expert, start, end;
};

struct Plan {
    uint32_t count;
    uint32_t words[capacity];
};
static_assert(sizeof(Plan) == 600);

// One inclusive scan gives both prefixes. At most 8192 slots contribute,
// so the low half cannot carry into the task count.
TP3_R8_HD constexpr uint32_t contribution(int count) {
    return uint32_t(count) | (((uint32_t(count) + slice_rows - 1) / slice_rows) << 16);
}

TP3_R8_HD constexpr uint32_t encode(Task t) {
    return uint32_t(t.expert) | (uint32_t(t.start) << 8) | (uint32_t(t.end - t.start - 1) << 21);
}

TP3_R8_HD constexpr Task decode(uint32_t word) {
    const int first = int((word >> 8) & 8191);
    return {int(word & 255), first, first + int((word >> 21) & 127) + 1};
}

// One thread per expert. No two experts write the same task. The last
// scan thread publishes count, independently of these descriptor stores.
TP3_R8_HD constexpr bool emit(Plan& plan, int expert, uint32_t prefix, uint32_t val) {
    const int first = int(prefix & 65535), count = int(val & 65535);
    const unsigned index = prefix >> 16;
    if (unsigned(expert) >= 256 || count > 1024 || first + count > max_slots ||
        val != contribution(count) || index + (val >> 16) > capacity) return false;
    for (int i = 0; i < count; i += slice_rows) {
        const int stop = i + slice_rows < count ? i + slice_rows : count;
        plan.words[index + i / slice_rows] = encode({expert, first + i, first + stop});
    }
    return true;
}

inline constexpr bool valid(const Plan& plan, const int32_t* offsets, int rows, int rem) {
    if (!offsets || rows < 1 || rows > 1024 || unsigned(rem) >= 3 || offsets[0] || plan.count > capacity)
        return false;
    unsigned next = 0;
    for (int e = 0; e < 256; ++e) {
        const int first = offsets[e], end = offsets[e + 1];
        if (end < first || end > rows * 8 || end - first > rows || (e % 3 != rem && end != first)) return false;
        for (int pos = first; pos < end; pos += slice_rows) {
            if (next == plan.count) return false;
            const int stop = pos + slice_rows < end ? pos + slice_rows : end;
            if (plan.words[next++] != encode({e, pos, stop})) return false;
        }
    }
    return next == plan.count;
}

} // namespace tp3_r8

#undef TP3_R8_HD
