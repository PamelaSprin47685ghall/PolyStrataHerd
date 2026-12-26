#include "rocm_gdn_r4.hpp"

#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>

namespace herd::grouped_moe {
namespace {

void checked(const char* stage) {
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        throw std::runtime_error(std::string("GDN R4 ") + stage + ": " + hipGetErrorString(err));
    }
}

__device__ __forceinline__ float sum32(float x) {
#pragma unroll
    for (int step = 16; step; step >>= 1) x += __shfl_xor(x, step, 32);
    return x;
}

// gfx1030 contracts the local square into the first XOR add in gdn_norm_kernel.
// Only the partner's square is rounded first, so publish lane zero, not an arbitrary lane.
__device__ __forceinline__ float squares32(float x) {
    float s = fmaf(x, x, __shfl_xor(__fmul_rn(x, x), 16, 32));
#pragma unroll
    for (int step = 8; step; step >>= 1) s += __shfl_xor(s, step, 32);
    return s;
}

__global__ void rocm_gdn_r4_norm_kernel(float* qkv, int heads, float eps) {
    __shared__ float qs[4], ks[4];
    const int tid = threadIdx.x;
    const int qidx = (blockIdx.x / heads * 4 * heads + blockIdx.x % heads) * 128 + tid;
    const int kidx = qidx + heads * 128;
    const float q = qkv[qidx], k = qkv[kidx];
    const float qw = squares32(q), kw = squares32(k);
    if (!(tid & 31)) {
        qs[tid / 32] = qw;
        ks[tid / 32] = kw;
    }
    __syncthreads();
    float q2 = 0.f, k2 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        q2 += qs[w];
        k2 += ks[w];
    }
    qkv[qidx] = q / sqrtf(q2 + eps) * (1.f / sqrtf(128.f));
    qkv[kidx] = k / sqrtf(k2 + eps);
}

// The upstream state kernel is TU-private. Keep its FP32 register order: each
// wave carries one column across both tokens before committing the live state.
__global__ void __launch_bounds__(1024) rocm_gdn_r4_state_kernel(
    const float* __restrict__ qkv, const float* __restrict__ alpha, const float* __restrict__ beta,
    float* state0, float* state1, float* snap0, float* snap1, float* __restrict__ out, int heads) {
    const int slot = blockIdx.y;
    const int h = blockIdx.x / 4;
    const int col = (blockIdx.x % 4) * 32 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int d = heads * 128;
    const int offset = (h * 128 + col) * 128 + lane;
    float* live = slot ? state1 : state0;
    float* snap = slot ? snap1 : snap0;
    float c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = live[offset + i * 32];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = slot * 2 + j;
        const float* x = qkv + row * 2 * d;
        const float* q = x + (h % (heads / 2)) * 128 + lane;
        const float* k = q + d / 2;
        const float decay = alpha[row * heads + h];
        float pred = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) pred = fmaf(__fmul_rn(decay, c[i]), k[32 * i], pred);
        const float delta = __fmul_rn(__fsub_rn(x[d + h * 128 + col], sum32(pred)), beta[row * heads + h]);
        float value = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            c[i] = fmaf(decay, c[i], __fmul_rn(k[32 * i], delta));
            value = fmaf(c[i], q[32 * i], value);
            if (!j && snap) snap[offset + 32 * i] = c[i];
        }
        value = sum32(value);
        if (!lane) out[row * d + h * 128 + col] = value;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) live[offset + 32 * i] = c[i];
}

bool valid_u4(const ImmaU4DenseMeta* w, int in, int out) {
    return w && w->base && !(reinterpret_cast<uintptr_t>(w->base) & 15u) &&
           !w->asym_group && !w->smooth_off && !w->is_u3 && w->n_in == in && w->n_out == out &&
           (!w->n_out_padded || w->n_out_padded == out);
}

bool independent(float* const* live, float* const* snap) {
    return live[0] && live[1] && live[0] != live[1] && (!snap[0] || snap[0] != snap[1]) &&
           live[0] != snap[0] && live[0] != snap[1] && live[1] != snap[0] && live[1] != snap[1];
}

}  // namespace

void rocm_gdn_r4_state(const RocmGdnR4& p) {
    const auto st = static_cast<hipStream_t>(p.stream);
    const int k_heads = p.v_heads / 2;
    rocm_gdn_r4_norm_kernel<<<4 * k_heads, 128, 0, st>>>(p.qkv, k_heads, p.eps);
    checked("norm");
    rocm_gdn_r4_state_kernel<<<dim3(p.v_heads * 4, 2), 1024, 0, st>>>(
        p.qkv, p.alpha, p.beta, p.state[0], p.state[1], p.state_snap[0], p.state_snap[1], p.gated, p.v_heads);
    checked("state");
}

bool try_rocm_gdn_r4(const RocmGdnR4& p) {
    if ((p.v_heads != 10 && p.v_heads != 12 && p.v_heads != 32) || !p.stream || !p.scratch ||
        !p.xn || !p.conv || !p.dt || !p.a || !p.o_norm ||
        !p.qkv_gate || !p.qkv || !p.alpha || !p.beta || !p.gated || !p.ao ||
        !independent(p.past, p.past_snap) || !independent(p.state, p.state_snap)) return false;
    const int d = p.v_heads * 128;
    const int max_in = d > 2048 ? d : 2048;
    if (p.scratch_bytes < imma_compact_x_bytes(max_in, 4)) return false;
    if (!valid_u4(p.wqkv, 2048, 3 * d) || !valid_u4(p.wo, d, 2048) ||
        !p.ba || !p.ba->base || p.ba->n_in != 2048 || p.ba->n_out != p.v_heads * 2 || p.ba->n_out_padded != 64 ||
        ((reinterpret_cast<uintptr_t>(p.scratch) | reinterpret_cast<uintptr_t>(p.ba->base) |
          reinterpret_cast<uintptr_t>(p.conv)) & 15u)) return false;

    ImmaCompactX input{}, output{};
    if (!imma_quant_compact_u8(p.xn, nullptr, 2048, 4, p.scratch, p.scratch_bytes, p.stream, &input)) return false;
    checked("input");
    rocm_gdn_r4_front(p, input);
    checked("projections");
    rocm_gdn_r4_state(p);
    // The earlier projection has consumed input before this stream reuses the same scratch.
    rocm_gdn_r4_pack(p, output);
    checked("gate");
    if (!imma_u4_dense_decode_prequant(*p.wo, output, p.ao, p.stream, p.wo_scale)) {
        throw std::runtime_error("GDN R4 output projection rejected after state update");
    }
    checked("output");
    return true;
}

}  // namespace herd::grouped_moe
