#pragma once

#include "qwen4_kernels.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#endif

namespace herd::grouped_moe {

// False means that no kernel was launched. After a launch, the caller must
// not retry on the same buffers or consume a partially written selection.
bool try_rocm_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                       int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at);

bool try_rocm_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals,
                         strata::poly::Kvq8 kq8, strata::poly::Kvq8 vq8,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);

#if defined(__HIPCC__)
inline void check_qsa_launch(const char* operation) {
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(error));
    }
}
#endif

}  // namespace herd::grouped_moe
