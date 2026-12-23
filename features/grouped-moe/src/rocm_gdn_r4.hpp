#pragma once

#include "imma_u4_experts.hpp"

namespace herd::grouped_moe {

// Four rows in two ordered pairs. A non-null snapshot receives the state
// after the first row; the live buffer always receives the second.
struct RocmGdnR4 {
    const ImmaU4DenseMeta* wqkv = nullptr;
    const ImmaU8Meta* ba = nullptr;
    const ImmaU4DenseMeta* wo = nullptr;
    float qkv_scale = 1.f, ba_scale = 1.f, wo_scale = 1.f;
    int v_heads = 0;
    float eps = 0.f;
    const float* xn = nullptr;
    const float* conv = nullptr;
    const float* dt = nullptr;
    const float* a = nullptr;
    const float* o_norm = nullptr;
    float* past[2]{};
    float* past_snap[2]{};
    float* state[2]{};
    float* state_snap[2]{};
    float* qkv = nullptr;       // [4][2*D], post-convolution, normalized in place
    float* qkv_gate = nullptr;  // Z starts at 2*D, row stride 3*D; D = v_heads*128
    float* alpha = nullptr;     // [4][v_heads], activated
    float* beta = nullptr;
    float* gated = nullptr;     // [4][D], state output before norm and gating
    float* ao = nullptr;        // [4][2048]
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    void* stream = nullptr;
};

// Internal stages: caller checks eligibility, scratch capacity and launch errors.
void rocm_gdn_r4_front(const RocmGdnR4& p, const ImmaCompactX& input);
void rocm_gdn_r4_state(const RocmGdnR4& p);
void rocm_gdn_r4_pack(const RocmGdnR4& p, ImmaCompactX& output);

// False is possible only before the first launch.
bool try_rocm_gdn_r4(const RocmGdnR4& p);

}  // namespace herd::grouped_moe
