#pragma once

#include "rocm_tp3_r8_slice.hpp"

#if defined(STRATA_USE_HIP)
#include <imma_u4_experts.hpp>

namespace tp3_r8 {

// Standalone replay only. The caller validates rank ownership before
// enqueue and checks the plan and all scatters after the stream drains.
// A false return is possible only before the first launch.
bool launch(const herd::grouped_moe::ImmaU4ExpertLayer& info,
            const void* const* slots, const int32_t* ids, const float* xn, float* hx, float* dx,
            void* mq, size_t mq_bytes, void* mq2, size_t mq2_bytes, int32_t* tab, size_t tab_ints,
            int n, int n_used, float clamp_limit, void* stream, int rem, int stride, Plan* plan);

} // namespace tp3_r8
#endif
