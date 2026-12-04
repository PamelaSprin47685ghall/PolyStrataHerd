#pragma once

#include <strata/poly/kernels.hpp>

namespace herd::grouped_moe {

// The profiled FP32 router and shared gate have the same K and native K tree.
constexpr int fp32_k = 2048;
void fp32(const float* w, const float* x, float* y, int n, int rows, void* stream,
          const float* w2 = nullptr, float* y2 = nullptr, int n2 = 0);

// Also produce the shared gate's sigmoid for the down projection epilogue.
void shared_swiglu_q8(const float* gate, const float* up, void* q, int width, int rows,
                      float limit, void* stream, const float* gate_weights,
                      const float* x, float* sigmoid_gate);
void routed_swiglu_q8(const float* gate_up, float* activation, void* q, int width, int count,
                      float limit, const strata::poly::ExpertScales& scales, void* stream);
void route_groups(const float* logits, int experts, int rows, int32_t* ids, float* weights,
                  void* groups, void* stream);
void gated_down(const void* w, const void* x, float* y, int n, int rows, const float* gate, void* stream);

} // namespace herd::grouped_moe
