#pragma once

#include <cstdint>

namespace herd::grouped_moe {

// Four rows, four streams of 2048 values. Attention publishes ao in place;
// MoE publishes a local combination and never reads a negative expert slot.
struct RocmTp3GrU8 {
    int rank = -1;
    bool moe = false;
    bool run_shared = false;
    float* ao = nullptr;
    const float* fo = nullptr;
    const float* sg = nullptr;
    const float* d = nullptr;
    const float* w = nullptr;
    const int32_t* ids = nullptr;
    int n_used = 0;
    float* r_io = nullptr;
    const float* inject = nullptr;
    const float* w_norm = nullptr;
    float* gr_xn = nullptr;
    uint32_t* seg_u32 = nullptr;  // [4][8][512], only rows 0..3 of each stream
    float* seg_sc = nullptr;      // [4][8]
    uint32_t* seg_su = nullptr;   // [4][8], biased code sums
    float eps = 0.f;
};

// A false return guarantees that nothing has been published on this stream.
bool try_rocm_tp3_gr_u8(const RocmTp3GrU8& p, void* stream);
// After all three ranks have published the corresponding head results.
void check_rocm_tp3_gr_u8();

}  // namespace herd::grouped_moe
