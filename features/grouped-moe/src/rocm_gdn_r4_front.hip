#include "rocm_gdn_r4.hpp"
#include "herd_rocm_compat.cuh"

namespace herd::grouped_moe {
namespace {

struct Projection {
    const uint4* codes;
    const float* scales;
    const uint32_t* sums;
    float multiplier;
};

template<class Matrix>
Projection projection(const Matrix& w, float multiplier) {
    const auto* base = static_cast<const uint8_t*>(w.base);
    return {static_cast<const uint4*>(w.base), reinterpret_cast<const float*>(base + w.scales_off),
            reinterpret_cast<const uint32_t*>(base + w.wsums_off), multiplier};
}

struct RowPair {
    float* past;
    float* snap;
};

// Four lanes reduce one column. Four waves cover K, and each set of four
// waves handles one sequence. U4 uses K128 tiles; U8 uses K64 tiles.
template<bool U4>
__device__ __forceinline__ void project_pair(const uint4* codes, int tile, const uint32_t* sx,
                                              uint32_t (*partial)[32]) {
    constexpr int words = U4 ? 32 : 16;
    constexpr int steps = 512 / (4 * words);
    const int tid = threadIdx.x;
    const int kt = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int row = (tid >> 7) * 2;
    const int k4 = lane & 3;
    const uint4* wp = codes + (tile >> 3) * 4096 + (tile & 7) * 32 + lane + kt * 256;
    const uint32_t* xp = sx + row * 512 + kt * words + k4;
    uint32_t a = 0, b = 0;
    uint4 packed = wp[0];
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        uint4 next{};
        if (step + 1 < steps) next = wp[(step + 1) * 1024];
        const uint32_t* x = xp + step * 4 * words;
        auto dot = [&](uint32_t w, int offset) {
            a = __dp4a(w, x[offset], a);
            b = __dp4a(w, x[512 + offset], b);
        };
        auto consume = [&](uint32_t w, int i) {
            if constexpr (U4) {
                dot(w & 0x0f0f0f0fu, i * 8);
                dot((w >> 4) & 0x0f0f0f0fu, i * 8 + 4);
            } else {
                dot(w, i * 4);
            }
        };
        consume(packed.x, 0);
        consume(packed.y, 1);
        consume(packed.z, 2);
        consume(packed.w, 3);
        packed = next;
    }
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
    if (!k4) {
        const int index = kt * 8 + lane / 4;
        partial[row][index] = a;
        partial[row + 1][index] = b;
    }
}

__device__ __forceinline__ uint32_t sum_k(const uint32_t* p) {
    return p[0] + p[8] + p[16] + p[24];
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float conv_silu(float x0, float x1, float x2, float x3, float4 w) {
    // The pinned gfx1030 conv4_silu_seqs rounds the second product first.
    float y = fmaf(w.x, x0, __fmul_rn(w.y, x1));
    y = fmaf(w.z, x2, y);
    y = fmaf(w.w, x3, y);
    return y * sigmoid(y);
}

__global__ void __launch_bounds__(256, 4) rocm_gdn_r4_front_kernel(
    Projection qkvz, Projection ba, ImmaCompactX input, int heads,
    const float* conv, const float* dt, const float* a, RowPair first, RowPair second,
    float* qkv, float* qkv_gate, float* alpha, float* beta) {
    __shared__ __align__(16) uint32_t sx[2048];
    __shared__ uint32_t partial[4][32];
    const int tid = threadIdx.x;
    const int block = blockIdx.x;
    const int gate_tiles = (2 * heads + 7) / 8;  // 3 for 10/12 heads (TP3), 8 for 32 heads (single-card).
    auto* dst = reinterpret_cast<uint4*>(sx);
    const auto* src = reinterpret_cast<const uint4*>(input.x_u32);
    dst[tid] = src[tid];
    dst[tid + 256] = src[tid + 256];
    __syncthreads();

    if (block < gate_tiles) {
        project_pair<false>(ba.codes, block, sx, partial);
        __syncthreads();
        const int c = block * 8 + (tid & 7);
        if (tid >= 32 || c >= 2 * heads) return;
        const int r = tid / 8;
        const uint32_t dot = sum_k(&partial[r][tid & 7]);
        const int32_t centered = int32_t(dot - ((ba.sums[c] + input.x_sums[r]) << 7) + (2048u << 14));
        const float scale = (ba.scales[c] * ba.multiplier) * input.x_scales[r];
        // Preserve the FP32 store between the original projection and the dt addition.
        const float v = __fmul_rn(float(centered), scale);
        if (c < heads) {
            beta[r * heads + c] = sigmoid(v);
        } else {
            const int h = c - heads;
            const float g = __fadd_rn(v, dt[h]);
            alpha[r * heads + h] = expf((g > 20.f ? g : logf(1.f + expf(g))) * a[h]);
        }
        return;
    }

    const int tile = block - gate_tiles;
    project_pair<true>(qkvz.codes, tile, sx, partial);
    __syncthreads();
    if (tid >= 16) return;
    const int col = tid & 7;
    const int c = tile * 8 + col;
    const int row = (tid >> 3) * 2;
    const int channels = heads * 256;
    const float ws = qkvz.scales[c] * qkvz.multiplier;
    const uint32_t bias = (2048u << 10) - (qkvz.sums[c] << 7);
    auto value = [&](int r) {
        const uint32_t dot = sum_k(&partial[r][col]);
        const int32_t centered = int32_t(dot + bias - (input.x_sums[r] << 3));
        return __fmul_rn(float(centered), ws * input.x_scales[r]);
    };
    const float v0 = value(row);
    const float v1 = value(row + 1);
    if (c >= channels) {
        const int stride = heads * 384;
        qkv_gate[row * stride + c] = v0;
        qkv_gate[(row + 1) * stride + c] = v1;
        return;
    }

    const RowPair pair = row == 0 ? first : second;
    float* past = pair.past + c * 3;
    const float s0 = past[0], s1 = past[1], s2 = past[2];
    const float4 w = reinterpret_cast<const float4*>(conv)[c];
    qkv[row * channels + c] = conv_silu(s0, s1, s2, v0, w);
    qkv[(row + 1) * channels + c] = conv_silu(s1, s2, v0, v1, w);
    if (pair.snap) {
        float* snap = pair.snap + c * 3;
        snap[0] = s1;
        snap[1] = s2;
        snap[2] = v0;
    }
    past[0] = s2;
    past[1] = v0;
    past[2] = v1;
}

}  // namespace

void rocm_gdn_r4_front(const RocmGdnR4& p, const ImmaCompactX& input) {
    const int gate_tiles = (2 * p.v_heads + 7) / 8;
    const int blocks = gate_tiles + p.v_heads * 384 / 8;
    rocm_gdn_r4_front_kernel<<<blocks, 256, 0, static_cast<hipStream_t>(p.stream)>>>(
        projection(*p.wqkv, p.qkv_scale), projection(*p.ba, p.ba_scale), input, p.v_heads,
        p.conv, p.dt, p.a, RowPair{p.past[0], p.past_snap[0]}, RowPair{p.past[1], p.past_snap[1]},
        p.qkv, p.qkv_gate, p.alpha, p.beta);
}

}  // namespace herd::grouped_moe
