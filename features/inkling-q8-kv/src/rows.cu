// Q8 instantiations of the native Inkling row kernels. The pinned upstream
// scalar windows and prefill keep owning their existing Q8 implementation.
// Derived from PolyStrata engine/src/poly/inkling2.cu (license below).
/*
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 VecSzn and the PolyStrata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "rows.hpp"
#include "strata/kernels/pdl.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace herd::inkling_q8 {
using namespace strata::poly;
namespace {
using strata::kernels::launch_pdl;
using strata::kernels::pdl_wait;
using strata::kernels::pdl_trigger;
inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }
void launched(const char* what) {
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int WARP = 32;   // the lanes a shuffle spans: a warp, or half of a 64-lane wavefront

// The warp's sum of x, in every lane.
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

// The block's sum of x, the same in every thread: the warps' sums added in their order.  blockDim.x is a multiple
// of 32, and `part` has a float a warp.
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();   // part is free again
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ size_t kvq8_row(int n_kv, int dim) { return (size_t) n_kv * dim + (size_t) n_kv * dim / 16; }
__device__ __forceinline__ const uint16_t* kvq8_scales(const uint8_t* row, int n_kv, int dim) {
    return reinterpret_cast<const uint16_t*>(row + (size_t) n_kv * dim);
}

// kv8_store() for a Q8_0 cache.  A block's 32 values are one warp's in one pass (dim and blockDim.x multiples of 32),
// so a warp finds its block's largest magnitude by itself.
__device__ void kvq8_store(const float* v, uint8_t* cache, long long cell, int n_kv, int dim, int h) {
    uint8_t* row = cache + (size_t) cell * kvq8_row(n_kv, dim);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float x = v[i];
        float a = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o, 32));
        const float d = a / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        reinterpret_cast<int8_t*>(row)[(size_t) h * dim + i] = (int8_t) roundf(x * id);
        if ((i & 31) == 0)
            reinterpret_cast<uint16_t*>(row + (size_t) n_kv * dim)[((size_t) h * dim + i) >> 5] =
                __half_as_ushort(__float2half(d));
    }
}

__device__ __forceinline__ float conv_value(const float* x, const float* state, const float* __restrict__ w,
                                            const float* dyn, int channels,
                                            int heads, int taps, int t, int c, float norm) {
    float past[8];   // past[k]: the input k tokens back
    for (int k = 0; k < taps; ++k) {
        const int u = t - k;
        past[k] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(taps - 1 + u) * channels + c];
    }
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[size_t(c) * taps + j];
    if (dyn) {
        const int head = c / (channels / heads);
        const float* d = dyn + (size_t(t) * heads + head) * taps;
        for (int lag = 0; lag < taps; ++lag) acc += past[lag] * d[lag];
    }
    return (past[0] + acc) * norm;
}

// Channel c's state after a call of `rows` tokens: the last taps - 1 inputs, oldest first.
__device__ __forceinline__ void conv_state_at(const float* x, float* state, int channels, int taps,
                                              int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        state[size_t(k) * channels + c] =
            u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

// One head's clip (ink_clip()), the whole block taking part; p is the token's position.
__device__ __forceinline__ void clip_head(float* v, const float* __restrict__ sc, float thr, int dim, float alpha,
                                          float floor_, long long p, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float y = sc ? v[i] * sc[i] : v[i];
        ss += y * y;
    }
    const float tot = block_sum(ss, part);
    float f = fminf(thr / (sqrtf(tot) + 1e-6f), 1.0f);
    if (alpha > 0.0f) f *= 1.0f + alpha * logf(fmaxf(1.0f, (float) (p + 1) / floor_));
    for (int i = tid; i < dim; i += blockDim.x) v[i] = (sc ? v[i] * sc[i] : v[i]) * f;
}

// One head's RMS (ink_head_rms()), the whole block taking part.
__device__ __forceinline__ void rms_head(float* v, int dim, float eps, float* part) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) ss += v[i] * v[i];
    const float f = 1.0f / sqrtf(block_sum(ss, part) / (float) dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) v[i] *= f;
}

struct QkvArgs {
    InkQkv a;
    float k_norm, v_norm;
};

// ink_qkv(): blocks [0, n_head) Q's heads, then K's n_kv, V's n_kv, and the relative positions' n_head; 128 threads.
__device__ __forceinline__ void qkv_block(const InkQkv& a, float k_norm, float v_norm, float* part) {
    const long long p = a.at ? a.at[0] : (long long) a.pos;
    int b = blockIdx.x;
    if (b < a.n_head) {
        clip_head(a.q + size_t(b) * a.dim, a.q_scale ? a.q_scale + size_t(b) * a.dim : nullptr, a.qk_thr, a.dim,
                  a.alpha, a.floor, p, part);
        return;
    }
    b -= a.n_head;
    if (b < 2 * a.n_kv) {
        const bool is_v = b >= a.n_kv;
        const int h = is_v ? b - a.n_kv : b, channels = a.n_kv * a.dim, i = threadIdx.x;
        const float* x = is_v ? a.vraw : a.kraw;
        float* state = is_v ? a.vstate : a.kstate;
        float* out = is_v ? a.v : a.k;
        if (i < a.dim) {
            const int c = h * a.dim + i;
            out[c] = conv_value(x, state, is_v ? a.vw : a.kw, is_v ? a.vdyn : a.kdyn, channels, a.n_kv, a.taps, 0, c,
                                is_v ? v_norm : k_norm);
            conv_state_at(x, state, channels, a.taps, 1, c);
        }
        float* head = out + size_t(h) * a.dim;
        if (is_v) rms_head(head, a.dim, a.eps, part);
        else clip_head(head, nullptr, a.qk_thr, a.dim, 0.0f, 1.0f, p, part);
        const long long row = a.ring > 0 ? p % a.ring : p;
        kvq8_store(head, reinterpret_cast<uint8_t*>(is_v ? a.vals : a.keys), row, a.n_kv, a.dim, h);
        return;
    }
    b -= 2 * a.n_kv;
    clip_head(a.r + size_t(b) * a.n_rel, a.r_scale ? a.r_scale + size_t(b) * a.n_rel : nullptr, a.rel_thr, a.n_rel,
              a.alpha, a.floor, p, part);
}

// ink_qkv_rows(): token blockIdx.y's blocks, its rows of the products and outputs, its states, caches and position
__global__ void ink_qkv_rows_kernel(QkvArgs g, InkQkvRows r) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[128 / WARP];
    const int t = blockIdx.y;
    InkQkv a = g.a;
    const size_t kv = size_t(a.n_kv) * a.dim, dyn = size_t(a.taps) * a.n_kv;
    a.q += size_t(t) * a.n_head * a.dim;
    a.r += size_t(t) * a.n_head * a.n_rel;
    a.kraw += t * kv;
    a.vraw += t * kv;
    if (a.kdyn) a.kdyn += t * dyn;
    if (a.vdyn) a.vdyn += t * dyn;
    a.k += t * kv;
    a.v += t * kv;
    a.kstate = r.kstate[t];
    a.vstate = r.vstate[t];
    a.keys = r.keys[t];
    a.vals = r.vals[t];
    a.at += 2 * t;
    qkv_block(a, g.k_norm, g.v_norm, part);
}

constexpr int kAttnThreads = 1024;   // a block of the softmax kernel
constexpr int kMaxPer = 4;           // the most query heads on one key head
constexpr int kLaneHalves = 4;       // the most halves of a cache row's head a lane holds: heads of up to 128 values
constexpr int kScoreWarps = 8;       // a block of the score kernel
constexpr int kScoreKeys = 4;        // the keys a warp of it takes, one after the other
constexpr int kValueKeys = 8;        // the same for the value kernel: a lane has a weight of the warp's each
constexpr size_t kValueShared = size_t(48) << 10;   // the shared memory a block has without asking for more
static_assert(kMaxPer * kValueKeys <= 32, "a warp's weights are a lane each");

// lane_halves() of a Q8_0 cache: row `row`'s head g, its codes times their block's scale (a lane's n values lie in
// one block)
__device__ __forceinline__ void lane_q8(const void* cache, long long row, int n_kv, int dim, int g, int lane, int n,
                                        float* out) {
    const uint8_t* r = (const uint8_t*) cache + (size_t) row * kvq8_row(n_kv, dim);
    const size_t at = (size_t) g * dim + lane * n;
    const float d = __half2float(__ushort_as_half(kvq8_scales(r, n_kv, dim)[at >> 5]));
    const int8_t* p = reinterpret_cast<const int8_t*>(r) + at;
#pragma unroll
    for (int c = 0; c < kLaneHalves; ++c) out[c] = c < n ? (float) p[c] * d : 0.0f;
}

// The scores of a token's heads on one key head (blockIdx.x) against a block of keys (blockIdx.y).  A warp has
// kScoreKeys keys, one at a time: its lanes read the key side by side, once for all of the group's heads, and
// their products with the queries are summed across the warp.  The bias's products are the first n_rel lanes'.
// t0 is the launch's first token among the call's, nk_max the scores a head has room for.  ink_attend_rows()'s path
// (ink_score_rows_kernel); ink_attend() takes ink_score_kernel below, the same bits a key in fewer instructions.
__device__ __forceinline__ void score_block(const InkAttn& a, const void* keys, int t0, int nk_max) {
    __shared__ float qs[kMaxPer * 128];
    __shared__ float rs[kMaxPer * 32];
    __shared__ float sinks[kMaxPer];
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int tt = blockIdx.x / a.n_kv, g = blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    if ((int) (blockIdx.y * kScoreWarps * kScoreKeys) >= nk) return;   // (the whole block)
    const size_t head0 = size_t(t) * a.n_head + size_t(g) * per;       // the group's heads lie together
    for (int i = tid; i < per * a.dim; i += blockDim.x) qs[i] = a.q[head0 * a.dim + i] * a.scale;
    for (int i = tid; i < per * a.n_rel; i += blockDim.x) rs[i] = a.r[head0 * a.n_rel + i];
    if (tid < per) sinks[tid] = a.sink[head0 + tid];
    __syncthreads();
    const int j0 = (blockIdx.y * kScoreWarps + warp) * kScoreKeys, j1 = j0 + kScoreKeys < nk ? j0 + kScoreKeys : nk;
    if (j0 >= nk) return;   // (a whole warp)
    float q[kMaxPer][kLaneHalves], r[kMaxPer];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) q[hp][c] = hp < per && c < lh ? qs[hp * a.dim + lane * lh + c] : 0.0f;
        r[hp] = hp < per && lane < a.n_rel ? rs[hp * a.n_rel + lane] : 0.0f;
    }
    float* s = a.score + (size_t(tt) * a.n_head + size_t(g) * per) * nk_max;
    // the warp's keys and their bias values first, so that their reads are on their way together (the scores'
    // stores between them could be to the same memory, as far as the compiler knows)
    float k[kScoreKeys][kLaneHalves], rb[kScoreKeys];
    long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
#pragma unroll
    for (int u = 0; u < kScoreKeys; ++u) {
        if (j0 + u < j1) {
            lane_q8(keys, row, a.n_kv, a.dim, g, lane, lh, k[u]);
            const long long dist = p - (lo + j0 + u);
            rb[u] = lane < a.n_rel && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + lane] : 0.0f;
            if (++row == a.ring) row = 0;
        }
    }
#pragma unroll
    for (int u = 0; u < kScoreKeys; ++u) {
        if (j0 + u < j1) {
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    float d = rb[u] * r[hp];
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) d += q[hp][c] * k[u][c];
                    d = warp_sum(d);
                    if (lane == 0) s[size_t(hp) * nk_max + j0 + u] = d - sinks[hp];
                }
            }
        }
    }
}

// ink_attend_rows(): the score kernel's blocks of token t0 + blockIdx.x / n_kv over that token's own keys
__global__ void ink_score_rows_kernel(InkAttn a, int t0, int nk_max, InkAttnRows c) {
    pdl_trigger();
    pdl_wait();
    score_block(a, c.keys[t0 + blockIdx.x / a.n_kv], t0, nk_max);
}

// A token's head a block: the scores' softmax with its extra term of score 0.  The scores become the weights'
// numerators (exp against the largest), and norm gets what they are divided by, a token's head each.
__global__ void ink_softmax_kernel(InkAttn a, int t0, int nk_max, float* norm) {
    pdl_trigger();   // PDL (pdl.hpp): the launch after this one may start
    pdl_wait();
    __shared__ float part[kAttnThreads / WARP];
    const int tt = blockIdx.x / a.n_head, h = blockIdx.x % a.n_head, t = t0 + tt, tid = threadIdx.x;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    float* s = a.score + (size_t(tt) * a.n_head + h) * nk_max;
    float m = -INFINITY;
    for (int j = tid; j < nk; j += blockDim.x) m = fmaxf(m, s[j]);
    m = fmaxf(block_max(m, part), 0.0f);
    float sum = 0.0f;
    for (int j = tid; j < nk; j += blockDim.x) {
        s[j] = expf(s[j] - m);
        sum += s[j];
    }
    sum = block_sum(sum, part);
    if (tid == 0) norm[blockIdx.x] = sum + expf(-m);
}

// The values' sums under the weights for a token's heads on one key head (blockIdx.x), a block of keys
// (blockIdx.y), into parts: `dim` values a head and a block.  A warp has kValueKeys values, one at a time, read
// as the score kernel reads a key; a lane holds one of the warp's weights, a head and a key each.  The warps'
// sums are added in their order.  value_warps() launches up to 32 warps, so the registers must fit 1,024 threads on
// every card: sm_86 and sm_89 gave this kernel 66 a thread without the bound, and the launch failed there.
__device__ __forceinline__ void value_block(const InkAttn& a, const void* vals, int t0, int nk_max, float* parts,
                                            int n_parts) {
    extern __shared__ float sums[];   // a warp's, a head of the group: dim
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int tt = blockIdx.x / a.n_kv, g = blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x / 32;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    const int j0 = (blockIdx.y * warps + warp) * kValueKeys, j1 = j0 + kValueKeys < nk ? j0 + kValueKeys : nk;
    const size_t head0 = size_t(tt) * a.n_head + size_t(g) * per;
    const float* s = a.score + head0 * nk_max;
    const int mine = j0 + lane % kValueKeys;   // the key of this lane's weight, for head lane / kValueKeys
    const float weight = lane < per * kValueKeys && mine < nk ? s[size_t(lane / kValueKeys) * nk_max + mine] : 0.0f;
    float acc[kMaxPer][kLaneHalves];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] = 0.0f;
    }
    // the warp's values first, so that their reads are on their way together; then each in its turn
    long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
    float v[kValueKeys][kLaneHalves];
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
            lane_q8(vals, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            if (++row == a.ring) row = 0;
        }
    }
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    const float w = __shfl_sync(0xffffffff, weight, hp * kValueKeys + u, WARP);
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] += w * v[u][c];
                }
            }
        }
    }
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) {
            if (hp < per && c < lh) sums[(size_t(warp) * per + hp) * a.dim + lane * lh + c] = acc[hp][c];
        }
    }
    __syncthreads();
    for (int e = tid; e < per * a.dim; e += blockDim.x) {   // value e % dim of head e / dim
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += sums[size_t(w) * per * a.dim + e];
        parts[((head0 + e / a.dim) * n_parts + blockIdx.y) * a.dim + e % a.dim] = total;
    }
}

// ink_attend_rows(): the value kernel's blocks of token t0 + blockIdx.x / n_kv over that token's own values
__global__ void __launch_bounds__(1024) ink_value_rows_kernel(InkAttn a, int t0, int nk_max, float* parts, int n_parts,
                                                              InkAttnRows c) {
    pdl_trigger();
    pdl_wait();
    value_block(a, c.vals[t0 + blockIdx.x / a.n_kv], t0, nk_max, parts, n_parts);
}

// A token's head a block: its first `mine` parts added in their order (of n_parts a head in parts), over its
// softmax's norm.
__device__ __forceinline__ void join_block(const InkAttn& a, int t0, const float* parts, int n_parts, int mine,
                                           const float* norm) {
    const int tt = blockIdx.x / a.n_head, h = blockIdx.x % a.n_head, t = t0 + tt;
    const float inv = 1.0f / norm[blockIdx.x];
    const float* pt = parts + size_t(blockIdx.x) * n_parts * a.dim;
    for (int i = threadIdx.x; i < a.dim; i += blockDim.x) {
        float total = 0.0f;
        for (int k = 0; k < mine; ++k) total += pt[size_t(k) * a.dim + i];
        const size_t at = (size_t(t) * a.n_head + h) * a.dim + i;
        float v = total * inv;
        if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at]));   // ink_mul_sigmoid_kernel's
        a.out[at] = v;
    }
}

// ink_attend_rows(): a token's head adds the parts it has alone (InkAttnRows::parts)
__global__ void ink_join_rows_kernel(InkAttn a, int t0, const float* parts, int n_parts, const float* norm,
                                     InkAttnRows c) {
    pdl_trigger();
    pdl_wait();
    join_block(a, t0, parts, n_parts, c.parts[t0 + blockIdx.x / a.n_head], norm);
}

// The warps of a block of the value kernel: as many as have their sums in a block's shared memory.
static int value_warps(int n_head, int n_kv, int dim) {
    return (int) std::min<size_t>(32, kValueShared / ((size_t) (n_head / n_kv) * dim * sizeof(float)));
}

}  // namespace

void store_rows(const InkQkv& a, const InkQkvRows& r, int rows, void* stream) {
    if (!a.at || rows < 1 || rows > kInkRows || a.dim > 128 || a.dim % 32 ||
        a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1)
        throw std::invalid_argument("inkling-q8-kv: invalid writer rows");
    const QkvArgs g{a, 1.0f / std::sqrt(float((a.kdyn ? 2 : 1) * a.taps + 1)),
                      1.0f / std::sqrt(float((a.vdyn ? 2 : 1) * a.taps + 1))};
    launch_pdl(ink_qkv_rows_kernel, dim3(2 * a.n_head + 2 * a.n_kv, rows), dim3(128), 0, cs(stream), g, r);
    launched("inkling-q8-kv store_rows");
}

void attend_rows(const InkAttn& a, const InkAttnRows& r, void* stream) {
    if (!a.at || a.rows < 1 || a.rows > kInkRows || a.q8 || a.room < 1 || a.n_kv < 1 ||
        a.n_head % a.n_kv || a.n_head / a.n_kv > kMaxPer || (a.dim != 64 && a.dim != 128) ||
        a.n_rel < 1 || a.n_rel > 32)
        throw std::invalid_argument("inkling-q8-kv: invalid attention rows");
    const int nk = a.window > 0 ? std::min(a.window, a.room) : a.room;
    const int group = a.n_head / a.n_kv, warps = value_warps(a.n_head, a.n_kv, a.dim);
    const int block = warps * kValueKeys;
    const int parts = (nk + block - 1) / block;
    for (int i = 0; i < a.rows; ++i)
        if (r.parts[i] < 1 || r.parts[i] > parts)
            throw std::invalid_argument("inkling-q8-kv: a row's parts exceed the launch room");
    const size_t per = size_t(a.n_head) * (size_t(nk) + 1 + size_t(parts) * a.dim);
    if (a.score_n < per) throw std::logic_error("inkling-q8-kv: one row exceeds attention scratch");
    const int chunk = int(std::min<size_t>(a.rows, a.score_n / per));
    float* norm = a.score + size_t(chunk) * a.n_head * nk;
    float* sums = norm + size_t(chunk) * a.n_head;
    const int keys = kScoreWarps * kScoreKeys;
    const size_t smem = size_t(warps) * group * a.dim * sizeof(float);
    const auto st = cs(stream);
    for (int first = 0; first < a.rows; first += chunk) {
        const int n = std::min(chunk, a.rows - first);
        launch_pdl(ink_score_rows_kernel, dim3(n * a.n_kv, (nk + keys - 1) / keys), dim3(kScoreWarps * 32),
                   0, st, a, first, nk, r);
        launch_pdl(ink_softmax_kernel, dim3(n * a.n_head), dim3(kAttnThreads), 0, st, a, first, nk, norm);
        launch_pdl(ink_value_rows_kernel, dim3(n * a.n_kv, parts), dim3(warps * 32), smem, st, a, first, nk, sums,
                   parts, r);
        launch_pdl(ink_join_rows_kernel, dim3(n * a.n_head), dim3(128), 0, st, a, first, sums, parts, norm, r);
        launched("inkling-q8-kv attend_rows");
    }
}
}  // namespace herd::inkling_q8
