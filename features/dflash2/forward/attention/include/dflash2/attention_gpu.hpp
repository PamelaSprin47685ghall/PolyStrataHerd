#pragma once
#include <cstdint>
namespace herd::dflash2::gpu {
// All array pointers are device pointers; positions must be nonnegative.
// Output must not overlap the inputs. Enqueues work on stream.
void attention(const float* q, const float* k, const float* v, int q_len, int key_len,
               int q_heads, int kv_heads, int dim, const float* qw, const float* kw,
               const int64_t* qp, const int64_t* kp, float eps, int rotary_dim,
               float theta, bool causal, int window, float* output, void* stream);
// Caller-owned scratch has (q_len*q_heads + key_len*kv_heads)*dim floats.
// It must not overlap any input or output and must live until stream completion.
void attention_with_workspace(const float* q, const float* k, const float* v, int q_len, int key_len,
               int q_heads, int kv_heads, int dim, const float* qw, const float* kw,
               const int64_t* qp, const int64_t* kp, float eps, int rotary_dim,
               float theta, bool causal, int window, float* output, void* stream, float* scratch);
}
