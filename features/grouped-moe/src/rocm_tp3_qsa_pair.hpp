#pragma once

#include <cstdint>

namespace herd::grouped_moe {

// Four rows in two consecutive pairs. Each slot has a distinct pool and KV cache.
// All pointers address device memory. at contains four (position, turn) pairs.
struct RocmQsaPair {
    const long long* at;
    const float* pool[2];
    uint16_t* keys[2];
    uint16_t* vals[2];
    const float *k, *v, *idx_q, *q;
    float *score, *att;
    int32_t *ids, *count;
    int heads, kv_heads, idx_heads;
    float scale;
};

// The caller checks all stages before the first write. Never retry a failed launch.
void rocm_qsa_pair_store(const RocmQsaPair& p, void* stream);
void rocm_qsa_pair_score(const RocmQsaPair& p, void* stream);
void rocm_qsa_pair_topk(const RocmQsaPair& p, void* stream);
void rocm_qsa_pair_attend(const RocmQsaPair& p, void* stream);

}  // namespace herd::grouped_moe
