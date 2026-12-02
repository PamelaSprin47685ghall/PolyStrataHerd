#include "leapquant/gdn_leap_gpu.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::leapquant {

namespace {

inline hipStream_t as_stream(void* stream) noexcept {
    return reinterpret_cast<hipStream_t>(stream);
}

// Fail-closed on every HIP error.  Nothing in this file throws: the patched
// upstream Qwen35::gdn / gdn_block_pass / save_layer / recurrent_floats do not catch
// exceptions, so a throw here would reach std::terminate through an upstream ABI.
inline void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "leapquant %s: %s\n", what, hipGetErrorString(err));
        std::abort();
    }
}

inline void require_arg(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "leapquant: %s\n", what);
        std::abort();
    }
}

inline unsigned grid_div(int n, int block) noexcept {
    return static_cast<unsigned>((n + block - 1) / block);
}

bool parse_int_env(const char* name, int lo, int hi, int& out) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || *end != '\0' || v < lo || v > hi) {
        std::fprintf(stderr, "leapquant: invalid %s='%s' (expected integer in [%d, %d])\n",
                     name, raw, lo, hi);
        std::abort();
    }
    out = static_cast<int>(v);
    return true;
}

__device__ __forceinline__ float dev_half_bits(std::uint16_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ std::uint16_t dev_bits_half(float v) {
    return static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(v)));
}

// Header self-consistency: a slot carrying kPackMagic must have a journal count and a
// rank that this build can decode.  A mismatch is corruption, never a silent clamp.
__device__ __forceinline__ bool head_header_ok(const PackedHead* ph) {
    return ph->hdr.j_count <= static_cast<std::uint32_t>(kMaxWindow) &&
           ph->hdr.rank <= static_cast<std::uint32_t>(kMaxRank);
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float block_sum_128(float v, float* part) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int warp = threadIdx.x / warpSize;
    const int nwarps = kHeadDim / warpSize;
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, warpSize);
    }
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nwarps) ? part[lane] : 0.0f;
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            t += __shfl_xor(t, off, warpSize);
        }
        if (lane == 0) part[0] = t;
    }
    __syncthreads();
    const float ans = part[0];
    __syncthreads();
    return ans;
}
// Reduce the key and query products together, sharing the cross-wave barriers.
__device__ __forceinline__ void block_sum_pair_128(float& a, float& b, float* part_a, float* part_b) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int warp = threadIdx.x / warpSize;
    const int nwarps = kHeadDim / warpSize;
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        a += __shfl_xor(a, off, warpSize);
        b += __shfl_xor(b, off, warpSize);
    }
    if (lane == 0) { part_a[warp] = a; part_b[warp] = b; }
    __syncthreads();
    if (warp == 0) {
        float x = lane < nwarps ? part_a[lane] : 0.0f;
        float y = lane < nwarps ? part_b[lane] : 0.0f;
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            x += __shfl_xor(x, off, warpSize);
            y += __shfl_xor(y, off, warpSize);
        }
        if (lane == 0) { part_a[0] = x; part_b[0] = y; }
    }
    __syncthreads();
    a = part_a[0];
    b = part_b[0];
    __syncthreads();
}


__device__ __forceinline__ int block_any_128(int flag, int* s_flag) {
    if (threadIdx.x == 0) *s_flag = 0;
    __syncthreads();
    if (flag) atomicOr(s_flag, 1);
    __syncthreads();
    const int ans = *s_flag;
    __syncthreads();
    return ans;
}

// Deterministic block-wide argmax over per-thread scores (Design §8.2).  Ties resolve to
// the lowest thread index (== row id).  Returns kHeadDim when every score is non-positive
// or non-finite, so the caller can fall back to a zero start vector without OOB work.
__device__ __forceinline__ int block_argmax_row(float score, float* s_maxnorm, int* s_argrow) {
    if (threadIdx.x == 0) {
        *s_maxnorm = 0.0f;
        *s_argrow = kHeadDim;
    }
    __syncthreads();
    if (score > 0.0f && isfinite(score)) {
        atomicMax(reinterpret_cast<unsigned*>(s_maxnorm), __float_as_uint(score));
    }
    __syncthreads();
    if (score > 0.0f && isfinite(score) && score == *s_maxnorm) {
        atomicMin(s_argrow, static_cast<int>(threadIdx.x));
    }
    __syncthreads();
    return *s_argrow;
}

// Mirrors upstream kernels.cu:2910 snap_of verbatim.
__device__ __forceinline__ float* leap_snap_of(float* snap, std::size_t stride, unsigned snaps, int row) {
    return row < 32 && ((snaps >> row) & 1u)
               ? snap + std::size_t(__popc(snaps & ((1u << row) - 1u))) * stride
               : nullptr;
}

// Mirrors upstream gdn_norm_kernel verbatim (dim == 128).
__global__ void leap_gdn_norm_kernel(float* __restrict__ qkv, int k_heads, std::size_t row_n, float norm_eps) {
    __shared__ float part[4];
    const int hk = blockIdx.x % k_heads;
    const int j = threadIdx.x;
    float* x = qkv + std::size_t(blockIdx.x / k_heads) * row_n;
    float* qp = x + std::size_t(hk) * kHeadDim + j;
    float* kp = x + std::size_t(kHeadDim) * k_heads + std::size_t(hk) * kHeadDim + j;
    const float q = *qp;
    const float k = *kp;
    const float qs = block_sum_128(q * q, part);
    const float ks = block_sum_128(k * k, part);
    *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
    *kp = k / sqrtf(ks + norm_eps);
}

// Mirrors upstream gdn_gates_kernel verbatim.
__global__ void leap_gdn_gates_kernel(float* __restrict__ alpha, float* __restrict__ beta,
                                      const float* __restrict__ dt, const float* __restrict__ a,
                                      int n_head, int n) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    const int h = at % n_head;
    const float g = alpha[at] + dt[h];
    alpha[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
    beta[at] = dev_sigmoid(beta[at]);
}

// Mirrors upstream gdn_out_kernel verbatim (dim == 128).
__global__ void leap_gdn_out_kernel(float* __restrict__ out, const float* __restrict__ z,
                                    const float* __restrict__ o_norm, float norm_eps) {
    __shared__ float part[4];
    const std::size_t at = std::size_t(blockIdx.x) * kHeadDim + threadIdx.x;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float gate = z[at];
    out[at] = o / sqrtf(os / float(kHeadDim) + norm_eps) * o_norm[threadIdx.x] * (gate * dev_sigmoid(gate));
}

// Compute suffix decay products p[0..m] where p[m] = 1 and p[t] = p[t+1] * journal[t].decay.
__device__ __forceinline__ void compute_suffix_decays(const PackedHead* ph, std::uint32_t m, float* s_p) {
    if (threadIdx.x == 0) {
        s_p[m] = 1.0f;
        for (int t = int(m) - 1; t >= 0; --t) {
            s_p[t] = s_p[t + 1] * ph->journal[t].decay;
        }
    }
    __syncthreads();
}

// Sum over all 128 elements of row `tid` of scale*code*v, i.e. the (tid) row of B*v.
__device__ __forceinline__ float row_residual_dot(const PackedHead* ph, int tid, const float* v) {
    const std::uint32_t* res_u32 = reinterpret_cast<const std::uint32_t*>(ph->residual[tid]);
    float acc = 0.0f;
    for (int w = 0; w < 32; ++w) {
        const std::uint32_t word = res_u32[w];
        const int base = w * 4;
        const float sc = dev_half_bits(ph->group_scale[tid][w]);
        const float seg = float(static_cast<std::int8_t>(word & 0xFFu)) * v[base + 0] +
                          float(static_cast<std::int8_t>((word >> 8) & 0xFFu)) * v[base + 1] +
                          float(static_cast<std::int8_t>((word >> 16) & 0xFFu)) * v[base + 2] +
                          float(static_cast<std::int8_t>((word >> 24) & 0xFFu)) * v[base + 3];
        acc += sc * seg;
    }
    return acc;
}

// Upgrade a fresh zero-initialized compact head slot (exact kPackedHeadFloats words)
// to a valid LQV5HEAD header + unit group scales.  Returns false if any word in the
// compact slot is non-zero without carrying kPackMagic (fail-closed against corruption).
//
// NOTE: __forceinline__ is REQUIRED on gfx1030/ROCm 7.17 (AMD clang 24) to avoid
// nested fastcc __shared__ miscompilation at -O2/-O3.
__device__ __forceinline__ bool init_zero_compact_head(float* head_slot, int target_rank, int* s_flag) {
    const int tid = threadIdx.x;
    const int active_rank = (target_rank < 0) ? 0 : (target_rank > kMaxRank ? kMaxRank : target_rank);
    const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(head_slot);
    int nz = 0;
    for (std::size_t idx = static_cast<std::size_t>(tid); idx < kPackedHeadFloats; idx += kHeadDim) {
        if (words[idx] != 0u) {
            nz = 1;
            break;
        }
    }
    if (block_any_128(nz, s_flag) != 0) {
        return false;
    }

    PackedHead* ph = reinterpret_cast<PackedHead*>(head_slot);
    const std::uint16_t one = dev_bits_half(1.0f);
    for (int g = 0; g < kGroupsPerRow; ++g) {
        ph->group_scale[tid][g] = one;
    }
    if (tid == 0) {
        ph->hdr.magic = kPackMagic;
        ph->hdr.j_count = 0u;
        ph->hdr.rank = static_cast<std::uint32_t>(active_rank);
    }
    __syncthreads();
    return true;
}

// Compress a full 128x128 FP32 matrix (raw[j*128+i]) into a separate compact PackedHead
// buffer (`ph`).  `raw` and `ph` must not alias.
// __forceinline__ guards against ROCm 7.17 / clang 24 gfx1030 nested-fastcc miscompile.
__device__ __forceinline__ void upgrade_fp32_head_to_compact(const float* __restrict__ raw,
                                                             PackedHead* __restrict__ ph,
                                                             int target_rank,
                                                             float* s_u, float* s_v,
                                                             float (*s_new_u)[kHeadDim],
                                                             float (*s_new_v)[kHeadDim],
                                                             float* s_part, int* s_flag,
                                                             float* s_maxnorm, int* s_argrow) {
    const int tid = threadIdx.x;
    const int active_rank = (target_rank < 0) ? 0 : (target_rank > kMaxRank ? kMaxRank : target_rank);

    int nz = 0;
    const float* my_row = raw + std::size_t(tid) * kHeadDim;
    for (int i = 0; i < kHeadDim; ++i) {
        if (my_row[i] != 0.0f) {
            nz = 1;
            break;
        }
    }
    const int any_nz = block_any_128(nz, s_flag);

    if (!any_nz) {
        const std::uint16_t one = dev_bits_half(1.0f);
        for (int g = 0; g < kGroupsPerRow; ++g) ph->group_scale[tid][g] = one;
        std::uint32_t* dst_res = reinterpret_cast<std::uint32_t*>(ph->residual[tid]);
        for (int w = 0; w < 32; ++w) dst_res[w] = 0u;
        for (int r = 0; r < kMaxRank; ++r) {
            ph->comp_u[r][tid] = 0.0f;
            ph->comp_v[r][tid] = 0.0f;
        }
        std::uint32_t* raw_dst = reinterpret_cast<std::uint32_t*>(ph);
        const std::size_t j_begin = offsetof(PackedHead, journal) / sizeof(std::uint32_t);
        for (std::size_t idx = j_begin + static_cast<std::size_t>(tid); idx < kPackedHeadFloats; idx += kHeadDim) {
            raw_dst[idx] = 0u;
        }
        if (tid == 0) {
            ph->hdr.magic = kPackMagic;
            ph->hdr.j_count = 0u;
            ph->hdr.rank = static_cast<std::uint32_t>(active_rank);
        }
        __syncthreads();
        return;
    }

    for (int r = 0; r < kMaxRank; ++r) {
        s_new_u[r][tid] = 0.0f;
        s_new_v[r][tid] = 0.0f;
    }
    __syncthreads();

    for (int r = 0; r < active_rank; ++r) {
        // Design §8.2: deterministic max-norm-row start tightens the 4-step power iteration.
        float row_res_norm = 0.0f;
        bool finite_row = true;
        for (int i = 0; i < kHeadDim; ++i) {
            float approx = 0.0f;
            for (int q = 0; q < r; ++q) approx += s_new_u[q][tid] * s_new_v[q][i];
            const float res = my_row[i] - approx;
            if (!isfinite(res)) {
                finite_row = false;
                break;
            }
            row_res_norm += res * res;
        }
        if (!finite_row) row_res_norm = 0.0f;
        const int jstar = block_argmax_row(row_res_norm, s_maxnorm, s_argrow);
        if (jstar < kHeadDim) {
            float approx = 0.0f;
            for (int q = 0; q < r; ++q) approx += s_new_u[q][jstar] * s_new_v[q][tid];
            const float rj = raw[std::size_t(jstar) * kHeadDim + tid] - approx;
            s_v[tid] = isfinite(rj) ? rj : 0.0f;
        } else {
            s_v[tid] = 0.0f;
        }
        __syncthreads();
        for (int q = 0; q < r; ++q) {
            const float proj = block_sum_128(s_v[tid] * s_new_v[q][tid], s_part);
            s_v[tid] -= proj * s_new_v[q][tid];
            __syncthreads();
        }
        const float vn0 = sqrtf(block_sum_128(s_v[tid] * s_v[tid], s_part));
        if (vn0 <= 1e-12f) continue;
        s_v[tid] /= vn0;
        __syncthreads();

        bool degenerate = false;
        for (int it = 0; it < 4; ++it) {
            float dots[kMaxRank];
            for (int q = 0; q < r; ++q) {
                dots[q] = block_sum_128(s_new_v[q][tid] * s_v[tid], s_part);
            }
            float u_val = 0.0f;
            for (int i = 0; i < kHeadDim; ++i) u_val += my_row[i] * s_v[i];
            for (int q = 0; q < r; ++q) u_val -= s_new_u[q][tid] * dots[q];
            const float un = sqrtf(block_sum_128(u_val * u_val, s_part));
            if (un <= 1e-12f || !isfinite(un)) {
                degenerate = true;
                break;
            }
            s_u[tid] = u_val / un;
            __syncthreads();

            float udots[kMaxRank];
            for (int q = 0; q < r; ++q) {
                udots[q] = block_sum_128(s_new_u[q][tid] * s_u[tid], s_part);
            }
            float v_val = 0.0f;
            for (int j = 0; j < kHeadDim; ++j) v_val += raw[std::size_t(j) * kHeadDim + tid] * s_u[j];
            for (int q = 0; q < r; ++q) v_val -= s_new_v[q][tid] * udots[q];
            const float vn = sqrtf(block_sum_128(v_val * v_val, s_part));
            if (vn <= 1e-12f || !isfinite(vn)) {
                degenerate = true;
                break;
            }
            s_v[tid] = v_val / vn;
            __syncthreads();
        }

        if (!degenerate) {
            float dots[kMaxRank];
            for (int q = 0; q < r; ++q) {
                dots[q] = block_sum_128(s_new_v[q][tid] * s_v[tid], s_part);
            }
            float u_final = 0.0f;
            for (int i = 0; i < kHeadDim; ++i) u_final += my_row[i] * s_v[i];
            for (int q = 0; q < r; ++q) u_final -= s_new_u[q][tid] * dots[q];
            s_new_u[r][tid] = isfinite(u_final) ? u_final : 0.0f;
            s_new_v[r][tid] = isfinite(s_v[tid]) ? s_v[tid] : 0.0f;
            __syncthreads();
        }
    }

    float gmax[kGroupsPerRow];
    int gbad[kGroupsPerRow];
    for (int g = 0; g < kGroupsPerRow; ++g) {
        gmax[g] = 0.0f;
        gbad[g] = 0;
    }
    for (int i = 0; i < kHeadDim; ++i) {
        float approx = 0.0f;
        for (int r = 0; r < kMaxRank; ++r) approx += s_new_u[r][tid] * s_new_v[r][i];
        const float res = my_row[i] - approx;
        const int g = i >> 2;
        if (!isfinite(res)) {
            gbad[g] = 1;
        } else {
            const float a = fabsf(res);
            if (a > gmax[g]) gmax[g] = a;
        }
    }

    float ginv[kGroupsPerRow];
    std::uint16_t gbits[kGroupsPerRow];
    for (int g = 0; g < kGroupsPerRow; ++g) {
        if (gbad[g]) {
            gbits[g] = kHalfNanBits;
            ginv[g] = 0.0f;
        } else {
            const float sc = (gmax[g] > 0.0f) ? (gmax[g] / 127.0f) : 1.0f;
            gbits[g] = dev_bits_half(sc);
            if (gbits[g] == 0u) gbits[g] = 1u;  // Smallest positive FP16 subnormal.
            const float stored = dev_half_bits(gbits[g]);
            ginv[g] = (stored == 0.0f) ? 0.0f : (1.0f / stored);
        }
    }

    std::uint32_t* dst_res = reinterpret_cast<std::uint32_t*>(ph->residual[tid]);
    for (int w = 0; w < 32; ++w) {
        std::uint32_t word = 0u;
        const int base = w * 4;
        const int g = w;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int i = base + b;
            float approx = 0.0f;
            for (int r = 0; r < kMaxRank; ++r) approx += s_new_u[r][tid] * s_new_v[r][i];
            const float res = my_row[i] - approx;
            int q = 0;
            if (gbad[g] == 0 && isfinite(res)) {
                float f = rintf(res * ginv[g]);
                if (f > 127.0f) f = 127.0f;
                if (f < -127.0f) f = -127.0f;
                q = static_cast<int>(f);
            }
            word |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << (b * 8);
        }
        dst_res[w] = word;
    }
    for (int g = 0; g < kGroupsPerRow; ++g) ph->group_scale[tid][g] = gbits[g];
    for (int r = 0; r < kMaxRank; ++r) {
        ph->comp_u[r][tid] = s_new_u[r][tid];
        ph->comp_v[r][tid] = s_new_v[r][tid];
    }
    std::uint32_t* raw_dst = reinterpret_cast<std::uint32_t*>(ph);
    const std::size_t j_begin = offsetof(PackedHead, journal) / sizeof(std::uint32_t);
    for (std::size_t idx = j_begin + static_cast<std::size_t>(tid); idx < kPackedHeadFloats; idx += kHeadDim) {
        raw_dst[idx] = 0u;
    }
    if (tid == 0) {
        ph->hdr.magic = kPackMagic;
        ph->hdr.j_count = 0u;
        ph->hdr.rank = static_cast<std::uint32_t>(active_rank);
    }
    __syncthreads();
}

// Commit active window journal[0..m-1] into Boundary in place inside the 41,024 B slot.
// __forceinline__ avoids gfx1030 nested-fastcc backend miscompilation at -O2/-O3.
__device__ __forceinline__ bool commit_window_head_inplace(PackedHead* ph, std::uint32_t m, int target_rank,
                                           float* s_u, float* s_v, float* s_su,
                                           float (*s_new_u)[kHeadDim], float (*s_new_v)[kHeadDim],
                                           float* s_p, float* s_jdot, float* s_old_dot, float* s_part,
                                           float* s_maxnorm, int* s_argrow) {
    (void)s_su;
    const int tid = threadIdx.x;
    if (!head_header_ok(ph)) {
        return false;
    }
    const std::uint32_t old_rank = ph->hdr.rank;
    const int active_rank = (target_rank < 0) ? 0 : (target_rank > kMaxRank ? kMaxRank : target_rank);

    compute_suffix_decays(ph, m, s_p);

    for (int r = 0; r < kMaxRank; ++r) {
        s_new_u[r][tid] = 0.0f;
        s_new_v[r][tid] = 0.0f;
    }
    __syncthreads();

    const float p0 = s_p[0];

    // One residual evaluator shared by the Design §8.2 max-norm-row start and the final
    // quantization, so both see bit-identical residuals.
    auto eval_residual_row = [&](int row, int i) -> float {
        const std::uint32_t* res_u32 = reinterpret_cast<const std::uint32_t*>(ph->residual[row]);
        const std::uint32_t word = res_u32[i >> 2];
        const std::int8_t old_q = static_cast<std::int8_t>((word >> ((i & 3) * 8)) & 0xFFu);
        const float sc = dev_half_bits(ph->group_scale[row][i >> 2]);
        float val = p0 * sc * float(old_q);
        for (std::uint32_t rr = 0; rr < old_rank; ++rr)
            val += p0 * ph->comp_u[rr][row] * ph->comp_v[rr][i];
        for (std::uint32_t t = 0; t < m; ++t)
            val += s_p[t + 1] * ph->journal[t].d[row] * ph->journal[t].k[i];
        for (int rr = 0; rr < kMaxRank; ++rr)
            val -= s_new_u[rr][row] * s_new_v[rr][i];
        return val;
    };

    auto matvec_Mv = [&](int cur_r) -> float {
        for (std::uint32_t rr = 0; rr < old_rank; ++rr) {
            const float d = block_sum_128(ph->comp_v[rr][tid] * s_v[tid], s_part);
            if (tid == 0) s_old_dot[rr] = d;
        }
        for (std::uint32_t t = 0; t < m; ++t) {
            const float d = block_sum_128(ph->journal[t].k[tid] * s_v[tid], s_part);
            if (tid == 0) s_jdot[t] = d;
        }
        float defl[kMaxRank];
        for (int q = 0; q < cur_r; ++q) {
            defl[q] = block_sum_128(s_new_v[q][tid] * s_v[tid], s_part);
        }
        __syncthreads();

        const float bv = row_residual_dot(ph, tid, s_v);
        float acc = p0 * bv;
        for (std::uint32_t rr = 0; rr < old_rank; ++rr) acc += p0 * ph->comp_u[rr][tid] * s_old_dot[rr];
        for (std::uint32_t t = 0; t < m; ++t) {
            acc += s_p[t + 1] * s_jdot[t] * ph->journal[t].d[tid];
        }
        for (int q = 0; q < cur_r; ++q) acc -= s_new_u[q][tid] * defl[q];
        return acc;
    };

    auto matvec_MTu = [&](int cur_r) -> float {
        for (std::uint32_t rr = 0; rr < old_rank; ++rr) {
            const float d = block_sum_128(ph->comp_u[rr][tid] * s_u[tid], s_part);
            if (tid == 0) s_old_dot[rr] = d;
        }
        for (std::uint32_t t = 0; t < m; ++t) {
            const float d = block_sum_128(ph->journal[t].d[tid] * s_u[tid], s_part);
            if (tid == 0) s_jdot[t] = d;
        }
        float defl[kMaxRank];
        for (int q = 0; q < cur_r; ++q) {
            defl[q] = block_sum_128(s_new_u[q][tid] * s_u[tid], s_part);
        }
        __syncthreads();

        const int gt = tid >> 2;
        float btu = 0.0f;
        for (int j = 0; j < kHeadDim; ++j) {
            const float sc = dev_half_bits(ph->group_scale[j][gt]);
            btu += s_u[j] * sc * float(ph->residual[j][tid]);
        }
        float acc = p0 * btu;
        for (std::uint32_t rr = 0; rr < old_rank; ++rr) acc += p0 * s_old_dot[rr] * ph->comp_v[rr][tid];
        for (std::uint32_t t = 0; t < m; ++t) {
            acc += s_p[t + 1] * s_jdot[t] * ph->journal[t].k[tid];
        }
        for (int q = 0; q < cur_r; ++q) acc -= s_new_v[q][tid] * defl[q];
        return acc;
    };

    for (int r = 0; r < active_rank; ++r) {
        // Design §8.2: deterministic max-norm-row start from the current residual.
        float row_res_norm = 0.0f;
        bool finite_row = true;
        for (int i = 0; i < kHeadDim; ++i) {
            const float res = eval_residual_row(tid, i);
            if (!isfinite(res)) {
                finite_row = false;
                break;
            }
            row_res_norm += res * res;
        }
        if (!finite_row) row_res_norm = 0.0f;
        const int jstar = block_argmax_row(row_res_norm, s_maxnorm, s_argrow);
        if (jstar < kHeadDim) {
            const float rj = eval_residual_row(jstar, tid);
            s_v[tid] = isfinite(rj) ? rj : 0.0f;
        } else {
            s_v[tid] = 0.0f;
        }
        __syncthreads();
        for (int q = 0; q < r; ++q) {
            const float proj = block_sum_128(s_v[tid] * s_new_v[q][tid], s_part);
            s_v[tid] -= proj * s_new_v[q][tid];
            __syncthreads();
        }
        const float vn0 = sqrtf(block_sum_128(s_v[tid] * s_v[tid], s_part));
        if (vn0 <= 1e-12f) continue;
        s_v[tid] /= vn0;
        __syncthreads();

        bool degenerate = false;
        for (int it = 0; it < 4; ++it) {
            const float u_val = matvec_Mv(r);
            const float un = sqrtf(block_sum_128(u_val * u_val, s_part));
            if (un <= 1e-12f || !isfinite(un)) {
                degenerate = true;
                break;
            }
            s_u[tid] = u_val / un;
            __syncthreads();

            const float v_val = matvec_MTu(r);
            const float vn = sqrtf(block_sum_128(v_val * v_val, s_part));
            if (vn <= 1e-12f || !isfinite(vn)) {
                degenerate = true;
                break;
            }
            s_v[tid] = v_val / vn;
            __syncthreads();
        }

        if (!degenerate) {
            const float u_final = matvec_Mv(r);
            s_new_u[r][tid] = isfinite(u_final) ? u_final : 0.0f;
            s_new_v[r][tid] = isfinite(s_v[tid]) ? s_v[tid] : 0.0f;
            __syncthreads();
        }
    }

    // Residuals now come from eval_residual_row (defined above), shared by the
    // Design §8.2 max-norm-row start and the quantization fill below.

    float gmax[kGroupsPerRow];
    int gbad[kGroupsPerRow];
    for (int g = 0; g < kGroupsPerRow; ++g) {
        gmax[g] = 0.0f;
        gbad[g] = 0;
    }
    for (int i = 0; i < kHeadDim; ++i) {
        const float res = eval_residual_row(tid, i);
        const int g = i >> 2;
        if (!isfinite(res)) {
            gbad[g] = 1;
        } else {
            const float a = fabsf(res);
            if (a > gmax[g]) gmax[g] = a;
        }
    }

    float ginv[kGroupsPerRow];
    std::uint16_t gbits[kGroupsPerRow];
    for (int g = 0; g < kGroupsPerRow; ++g) {
        if (gbad[g]) {
            gbits[g] = kHalfNanBits;
            ginv[g] = 0.0f;
        } else {
            const float sc = (gmax[g] > 0.0f) ? (gmax[g] / 127.0f) : 1.0f;
            gbits[g] = dev_bits_half(sc);
            if (gbits[g] == 0u) gbits[g] = 1u;  // Preserve representable tiny residuals.
            const float stored = dev_half_bits(gbits[g]);
            ginv[g] = (stored == 0.0f) ? 0.0f : (1.0f / stored);
        }
    }

    std::uint32_t packed[32];
    for (int w = 0; w < 32; ++w) {
        const int base = w * 4;
        const int g = w;
        std::uint32_t out_w = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float res = eval_residual_row(tid, base + b);
            int q = 0;
            if (gbad[g] == 0 && isfinite(res)) {
                float f = rintf(res * ginv[g]);
                if (f > 127.0f) f = 127.0f;
                if (f < -127.0f) f = -127.0f;
                q = static_cast<int>(f);
            }
            out_w |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << (b * 8);
        }
        packed[w] = out_w;
    }

    __syncthreads();

    std::uint32_t* dst_res = reinterpret_cast<std::uint32_t*>(ph->residual[tid]);
    for (int w = 0; w < 32; ++w) dst_res[w] = packed[w];
    for (int g = 0; g < kGroupsPerRow; ++g) ph->group_scale[tid][g] = gbits[g];
    for (int r = 0; r < kMaxRank; ++r) {
        ph->comp_u[r][tid] = s_new_u[r][tid];
        ph->comp_v[r][tid] = s_new_v[r][tid];
    }
    if (tid == 0) {
        ph->hdr.magic = kPackMagic;
        ph->hdr.j_count = 0u;
        ph->hdr.rank = static_cast<std::uint32_t>(active_rank);
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ void leap_gdn_state_head_body(const float* __restrict__ qkv,
                                         const float* __restrict__ decay,
                                         const float* __restrict__ share,
                                         float* __restrict__ s_layer,
                                         float* __restrict__ out,
                                         int h, int n_head, int k_heads, int rows,
                                         float* __restrict__ snap, std::size_t stride, unsigned snaps,
                                         int window, int target_rank) {
    __shared__ float s_kn[kHeadDim];
    __shared__ float s_qn[kHeadDim];
    __shared__ float s_u[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_su[kHeadDim];
    __shared__ float s_new_u[kMaxRank][kHeadDim];
    __shared__ float s_new_v[kMaxRank][kHeadDim];
    __shared__ float s_p[kMaxWindow + 1];
    __shared__ float s_jdot_k[kMaxWindow];
    __shared__ float s_jdot_q[kMaxWindow];
    __shared__ float s_cv_k[kMaxRank];
    __shared__ float s_cv_q[kMaxRank];
    __shared__ float s_part[4];
    __shared__ float s_part_q[4];
    __shared__ int s_flag;
    __shared__ float s_maxnorm;
    __shared__ int s_argrow;

    const int tid = threadIdx.x;  // 0..127 = value/output dimension j
    const int hk = h % k_heads;
    const std::size_t keys = std::size_t(kHeadDim) * static_cast<std::size_t>(k_heads);
    const std::size_t d_inner = std::size_t(kHeadDim) * static_cast<std::size_t>(n_head);
    const std::size_t row_n = 2 * keys + d_inner;

    float* head_slot = s_layer + std::size_t(h) * kPackedHeadFloats;
    PackedHead* ph = reinterpret_cast<PackedHead*>(head_slot);

    // Compact head slots are allocated at kPackedHeadBytes (41,024 B): a zero-initialized
    // slot upgrades cleanly in place; a non-zero slot lacking kPackMagic is corrupt and
    // fails closed without ever reading past kPackedHeadFloats.
    if (ph->hdr.magic != kPackMagic) {
        if (!init_zero_compact_head(head_slot, target_rank, &s_flag)) {
            for (int row = 0; row < rows; ++row) {
                out[std::size_t(row) * d_inner + std::size_t(h) * kHeadDim + tid] = __int_as_float(0x7fc00000);
            }
            return;
        }
    }
    if (!head_header_ok(ph)) {
        for (int row = 0; row < rows; ++row) {
            out[std::size_t(row) * d_inner + std::size_t(h) * kHeadDim + tid] = __int_as_float(0x7fc00000);
        }
        return;
    }

    std::uint32_t m = ph->hdr.j_count;
    if (m >= static_cast<std::uint32_t>(window)) {
        if (!commit_window_head_inplace(ph, m, target_rank, s_u, s_v, s_su, s_new_u, s_new_v,
                                        s_p, s_jdot_k, s_cv_k, s_part, &s_maxnorm, &s_argrow)) {
            for (int row = 0; row < rows; ++row) {
                out[std::size_t(row) * d_inner + std::size_t(h) * kHeadDim + tid] = __int_as_float(0x7fc00000);
            }
            return;
        }
        m = 0u;
    }

    for (int row = 0; row < rows; ++row) {
        const float* x = qkv + std::size_t(row) * row_n;
        s_qn[tid] = x[std::size_t(hk) * kHeadDim + tid];
        s_kn[tid] = x[keys + std::size_t(hk) * kHeadDim + tid];
        const float v_j = x[2 * keys + std::size_t(h) * kHeadDim + tid];
        const float dc = decay[std::size_t(row) * n_head + h];
        const float be = share[std::size_t(row) * n_head + h];
        __syncthreads();

        const std::uint32_t active_rank = ph->hdr.rank;
        compute_suffix_decays(ph, m, s_p);

        for (std::uint32_t r = 0; r < active_rank; ++r) {
            float dk = ph->comp_v[r][tid] * s_kn[tid];
            float dq = ph->comp_v[r][tid] * s_qn[tid];
            block_sum_pair_128(dk, dq, s_part, s_part_q);
            if (tid == 0) {
                s_cv_k[r] = dk;
                s_cv_q[r] = dq;
            }
        }
        for (std::uint32_t t = 0; t < m; ++t) {
            float dk = ph->journal[t].k[tid] * s_kn[tid];
            float dq = ph->journal[t].k[tid] * s_qn[tid];
            block_sum_pair_128(dk, dq, s_part, s_part_q);
            if (tid == 0) {
                s_jdot_k[t] = dk;
                s_jdot_q[t] = dq;
            }
        }
        const float kn_dot_qn = block_sum_128(s_kn[tid] * s_qn[tid], s_part);
        __syncthreads();

        const std::uint32_t* res_u32 = reinterpret_cast<const std::uint32_t*>(ph->residual[tid]);
        float bk = 0.0f;
        float bq = 0.0f;
        for (int w = 0; w < 32; ++w) {
            const std::uint32_t word = res_u32[w];
            const int base = w * 4;
            const float sc = dev_half_bits(ph->group_scale[tid][w]);
            const float q0 = float(static_cast<std::int8_t>(word & 0xFFu));
            const float q1 = float(static_cast<std::int8_t>((word >> 8) & 0xFFu));
            const float q2 = float(static_cast<std::int8_t>((word >> 16) & 0xFFu));
            const float q3 = float(static_cast<std::int8_t>((word >> 24) & 0xFFu));
            const float segk = q0 * s_kn[base + 0] + q1 * s_kn[base + 1] + q2 * s_kn[base + 2] + q3 * s_kn[base + 3];
            const float segq = q0 * s_qn[base + 0] + q1 * s_qn[base + 1] + q2 * s_qn[base + 2] + q3 * s_qn[base + 3];
            bk += sc * segk;
            bq += sc * segq;
        }
        for (std::uint32_t r = 0; r < active_rank; ++r) {
            const float cu = ph->comp_u[r][tid];
            bk += cu * s_cv_k[r];
            bq += cu * s_cv_q[r];
        }

        const float p0 = s_p[0];
        float mk = p0 * bk;
        float mq = p0 * bq;
        for (std::uint32_t t = 0; t < m; ++t) {
            const float dj = s_p[t + 1] * ph->journal[t].d[tid];
            mk += dj * s_jdot_k[t];
            mq += dj * s_jdot_q[t];
        }

        const float sk = dc * mk;
        const float d_j = (v_j - sk) * be;
        const float out_j = dc * mq + kn_dot_qn * d_j;
        out[std::size_t(row) * d_inner + std::size_t(h) * kHeadDim + tid] = out_j;

        ph->journal[m].k[tid] = s_kn[tid];
        ph->journal[m].d[tid] = d_j;
        if (tid == 0) {
            ph->journal[m].decay = dc;
        }
        ++m;
        __syncthreads();

        if (m >= static_cast<std::uint32_t>(window)) {
            if (!commit_window_head_inplace(ph, m, target_rank, s_u, s_v, s_su, s_new_u, s_new_v,
                                            s_p, s_jdot_k, s_cv_k, s_part, &s_maxnorm, &s_argrow)) {
                for (int rr = row; rr < rows; ++rr) {
                    out[std::size_t(rr) * d_inner + std::size_t(h) * kHeadDim + tid] = __int_as_float(0x7fc00000);
                }
                return;
            }
            m = 0u;
        }

        float* snap_layer = leap_snap_of(snap, stride, snaps, row);
        if (snap_layer != nullptr) {
            if (tid == 0) ph->hdr.j_count = m;
            __syncthreads();
            const std::uint32_t* src_u32 = reinterpret_cast<const std::uint32_t*>(head_slot);
            std::uint32_t* dst_u32 = reinterpret_cast<std::uint32_t*>(
                snap_layer + std::size_t(h) * kPackedHeadFloats);
            for (std::size_t idx = static_cast<std::size_t>(tid); idx < kPackedHeadFloats; idx += kHeadDim) {
                dst_u32[idx] = src_u32[idx];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        ph->hdr.j_count = m;
    }
    __syncthreads();
}

__global__ void leap_gdn_state_kernel(const float* __restrict__ qkv,
                                      const float* __restrict__ decay,
                                      const float* __restrict__ share,
                                      float* __restrict__ s,
                                      float* __restrict__ out,
                                      int n_head, int k_heads, int rows,
                                      float* __restrict__ snap, std::size_t stride, unsigned snaps,
                                      int window, int target_rank) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    leap_gdn_state_head_body(qkv, decay, share, s, out, h, n_head, k_heads, rows,
                             snap, stride, snaps, window, target_rank);
}

__global__ void leap_gdn_state_seqs_kernel(const float* __restrict__ qkv,
                                           const float* __restrict__ decay,
                                           const float* __restrict__ share,
                                           const SeqBatch seqs,
                                           float* __restrict__ out,
                                           int n_head, int k_heads,
                                           int window, int target_rank) {
    const int h = blockIdx.x;
    const int k = blockIdx.y;
    if (h >= n_head || k >= seqs.n) return;
    const std::size_t row0 = static_cast<std::size_t>(seqs.first[k]);
    const std::size_t keys = std::size_t(kHeadDim) * static_cast<std::size_t>(k_heads);
    const std::size_t d_inner = std::size_t(kHeadDim) * static_cast<std::size_t>(n_head);
    const std::size_t row_n = 2 * keys + d_inner;
    const float* q = qkv + row0 * row_n;
    const float* dc = decay + row0 * n_head;
    const float* sh = share + row0 * n_head;
    float* o = out + row0 * d_inner;
    const unsigned sn = seqs.snap[k] ? 1u : 0u;
    leap_gdn_state_head_body(q, dc, sh, seqs.state[k], o, h, n_head, k_heads, seqs.rows[k],
                             seqs.snap[k], 0u, sn, window, target_rank);
}

__global__ void leap_upgrade_from_fp32_kernel(const float* __restrict__ src_fp32,
                                              float* __restrict__ dst_compact,
                                              int v_heads, int target_rank) {
    __shared__ float s_u[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_new_u[kMaxRank][kHeadDim];
    __shared__ float s_new_v[kMaxRank][kHeadDim];
    __shared__ float s_part[4];
    __shared__ int s_flag;
    __shared__ float s_maxnorm;
    __shared__ int s_argrow;

    const int h = blockIdx.x;
    if (h >= v_heads) return;
    const float* raw = src_fp32 + std::size_t(h) * kFp32HeadFloats;
    PackedHead* ph = reinterpret_cast<PackedHead*>(dst_compact + std::size_t(h) * kPackedHeadFloats);
    upgrade_fp32_head_to_compact(raw, ph, target_rank, s_u, s_v, s_new_u, s_new_v, s_part, &s_flag,
                                 &s_maxnorm, &s_argrow);
}

__global__ void leap_materialize_kernel(const float* __restrict__ src_compact,
                                        float* __restrict__ dst_fp32,
                                        int v_heads) {
    __shared__ float s_p[kMaxWindow + 1];
    __shared__ int s_flag;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= v_heads) return;

    const float* src_head = src_compact + std::size_t(h) * kPackedHeadFloats;
    float* dst_head = dst_fp32 + std::size_t(h) * kFp32HeadFloats;
    const PackedHead* ph = reinterpret_cast<const PackedHead*>(src_head);
    float* dst_row = dst_head + std::size_t(tid) * kHeadDim;

    if (ph->hdr.magic != kPackMagic) {
        // Fresh zero-initialized compact slot materializes to all zeros; non-zero
        // uninitialized slot without magic fails closed with NaN.
        const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(src_head);
        int nz = 0;
        for (std::size_t idx = static_cast<std::size_t>(tid); idx < kPackedHeadFloats; idx += kHeadDim) {
            if (words[idx] != 0u) {
                nz = 1;
                break;
            }
        }
        const float fill = (block_any_128(nz, &s_flag) == 0) ? 0.0f : __int_as_float(0x7fc00000);
        for (int i = 0; i < kHeadDim; ++i) dst_row[i] = fill;
        return;
    }
    if (!head_header_ok(ph)) {
        for (int i = 0; i < kHeadDim; ++i) dst_row[i] = __int_as_float(0x7fc00000);
        return;
    }

    const std::uint32_t m = ph->hdr.j_count;
    const std::uint32_t rank = ph->hdr.rank;
    compute_suffix_decays(ph, m, s_p);

    const float p0 = s_p[0];
    float cu[kMaxRank];
    for (int r = 0; r < kMaxRank; ++r) {
        cu[r] = (static_cast<std::uint32_t>(r) < rank) ? (p0 * ph->comp_u[r][tid]) : 0.0f;
    }
    float jd[kMaxWindow];
    for (std::uint32_t t = 0; t < m; ++t) {
        jd[t] = s_p[t + 1] * ph->journal[t].d[tid];
    }

    const std::uint32_t* res_u32 = reinterpret_cast<const std::uint32_t*>(ph->residual[tid]);
    for (int w = 0; w < 32; ++w) {
        const std::uint32_t word = res_u32[w];
        const int base = w * 4;
        const float sc = dev_half_bits(ph->group_scale[tid][w]);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int i = base + b;
            const std::int8_t q = static_cast<std::int8_t>((word >> (b * 8)) & 0xFFu);
            float val = p0 * sc * float(q);
            for (std::uint32_t r = 0; r < rank; ++r) val += cu[r] * ph->comp_v[r][i];
            for (std::uint32_t t = 0; t < m; ++t) val += jd[t] * ph->journal[t].k[i];
            dst_row[i] = val;
        }
    }
}

// Persistent 2 MiB FP32 scratch buffer for Qwen35::gdn_block_pass, guarded by a
// trivially-initialized atomic spinlock (Chesterton fence #4: zero std::mutex).
std::atomic<bool> g_fp32_scratch_lock{false};
std::atomic<std::uintptr_t> g_fp32_scratch_owner{0};
float* g_fp32_scratch_buf = nullptr;
std::size_t g_fp32_scratch_bytes = 0;
void* g_fp32_scratch_last_stream = nullptr;
bool g_fp32_scratch_pinned_by_graph = false;

}  // namespace

Config parse_config_from_env() {
    Config cfg{};
    const char* raw = std::getenv("HERD_LEAP");
    if (!raw || raw[0] == '\0' || std::strcmp(raw, "0") == 0 ||
        std::strcmp(raw, "off") == 0 || std::strcmp(raw, "none") == 0) {
        cfg.enabled = false;
    } else if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0) {
        cfg.enabled = true;
    } else {
        std::fprintf(stderr, "leapquant: invalid HERD_LEAP='%s' (expected none|off|0|on|1)\n", raw);
        std::abort();
    }
    parse_int_env("HERD_LEAP_WINDOW", 1, kMaxWindow, cfg.window);
    parse_int_env("HERD_LEAP_RANK", 0, kMaxRank, cfg.rank);
    return cfg;
}

void leap_gdn_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* s,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps,
    const Config& cfg) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_step: requires dim == 128");
    require_arg(n_head > 0 && k_heads > 0, "leap_gdn_step: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const int gates = rows * n_head;
    const unsigned sn = snap ? snaps : 0u;
    const hipStream_t st = as_stream(stream);

    leap_gdn_norm_kernel<<<static_cast<unsigned>(rows * k_heads), kHeadDim, 0, st>>>(
        qkv, k_heads, row_n, norm_eps);
    leap_gdn_gates_kernel<<<grid_div(gates, 256), 256, 0, st>>>(alpha, beta, dt, a, n_head, gates);
    leap_gdn_state_kernel<<<static_cast<unsigned>(n_head), kHeadDim, 0, st>>>(
        qkv, alpha, beta, s, out, n_head, k_heads, rows, snap, stride, sn, window, rank);
    leap_gdn_out_kernel<<<static_cast<unsigned>(rows * n_head), kHeadDim, 0, st>>>(
        out, z, o_norm, norm_eps);
    check_hip(hipGetLastError(), "leap_gdn_step");
}

void leap_gdn_step_seqs(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    const Config& cfg) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_step_seqs: requires dim == 128");
    require_arg(seqs.n >= 1 && seqs.n <= SeqBatch::kMax, "leap_gdn_step_seqs: 1 to 32 sequences");
    require_arg(n_head > 0 && k_heads > 0, "leap_gdn_step_seqs: n_head and k_heads must be positive");
    const int window = std::max(1, std::min(kMaxWindow, cfg.window));
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(n_head)) * std::size_t(kHeadDim);
    const int gates = rows * n_head;
    const hipStream_t st = as_stream(stream);

    leap_gdn_norm_kernel<<<static_cast<unsigned>(rows * k_heads), kHeadDim, 0, st>>>(
        qkv, k_heads, row_n, norm_eps);
    leap_gdn_gates_kernel<<<grid_div(gates, 256), 256, 0, st>>>(alpha, beta, dt, a, n_head, gates);
    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(seqs.n));
    leap_gdn_state_seqs_kernel<<<grid, kHeadDim, 0, st>>>(
        qkv, alpha, beta, seqs, out, n_head, k_heads, window, rank);
    leap_gdn_out_kernel<<<static_cast<unsigned>(rows * n_head), kHeadDim, 0, st>>>(
        out, z, o_norm, norm_eps);
    check_hip(hipGetLastError(), "leap_gdn_step_seqs");
}

void leap_gdn_materialize(
    const float* src_compact,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_materialize: requires dim == 128");
    require_arg(src_compact != nullptr && dst_fp32 != nullptr && src_compact != dst_fp32,
                "leap_gdn_materialize: requires non-null non-aliasing src_compact and dst_fp32");
    const hipStream_t st = as_stream(stream);
    leap_materialize_kernel<<<static_cast<unsigned>(v_heads), kHeadDim, 0, st>>>(src_compact, dst_fp32, v_heads);
    check_hip(hipGetLastError(), "leap_gdn_materialize");
}

void leap_gdn_upgrade_from_fp32(
    const float* src_fp32,
    float* dst_compact,
    int v_heads,
    int dim,
    const Config& cfg,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_upgrade_from_fp32: requires dim == 128");
    require_arg(src_fp32 != nullptr && dst_compact != nullptr && src_fp32 != dst_compact,
                "leap_gdn_upgrade_from_fp32: requires non-null non-aliasing src_fp32 and dst_compact");
    const int rank = std::max(0, std::min(kMaxRank, cfg.rank));
    const hipStream_t st = as_stream(stream);
    leap_upgrade_from_fp32_kernel<<<static_cast<unsigned>(v_heads), kHeadDim, 0, st>>>(
        src_fp32, dst_compact, v_heads, rank);
    check_hip(hipGetLastError(), "leap_gdn_upgrade_from_fp32");
}

bool leap_gdn_stream_is_capturing(void* stream) {
    if (!stream) return false;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(as_stream(stream), &cap), "leap_gdn capture query");
    return cap != hipStreamCaptureStatusNone;
}

float* leap_gdn_fp32_scratch_acquire(int v_heads, int dim, void* stream) {
    require_arg(v_heads > 0 && dim == kHeadDim, "leap_gdn_fp32_scratch_acquire: invalid geometry");
    const std::uintptr_t self = reinterpret_cast<std::uintptr_t>(pthread_self());
    // An atomic spinlock that cannot tell a recursive acquire from a concurrent one
    // self-deadlocks; record the owner so a re-entrant acquire fails closed instead.
    if (g_fp32_scratch_owner.load(std::memory_order_relaxed) == self) {
        std::fprintf(stderr, "leapquant: recursive fp32 scratch acquire on one thread (bug)\n");
        std::abort();
    }
    while (g_fp32_scratch_lock.exchange(true, std::memory_order_acquire)) {
        if (g_fp32_scratch_owner.load(std::memory_order_relaxed) == self) {
            std::fprintf(stderr, "leapquant: recursive fp32 scratch acquire would self-deadlock\n");
            std::abort();
        }
    }
    g_fp32_scratch_owner.store(self, std::memory_order_release);
    const std::size_t bytes = static_cast<std::size_t>(v_heads) * kFp32HeadBytes;
    const bool capturing = leap_gdn_stream_is_capturing(stream);
    if ((capturing && (!g_fp32_scratch_buf || bytes > g_fp32_scratch_bytes ||
                       stream != g_fp32_scratch_last_stream)) ||
        (g_fp32_scratch_pinned_by_graph &&
         (bytes > g_fp32_scratch_bytes || stream != g_fp32_scratch_last_stream))) {
        std::fprintf(stderr, "leapquant: graph-pinned fp32 scratch cannot be reallocated or moved to another stream\n");
        std::abort();
    }
    if (capturing) g_fp32_scratch_pinned_by_graph = true;
    if (g_fp32_scratch_last_stream &&
        (g_fp32_scratch_last_stream != stream || bytes > g_fp32_scratch_bytes)) {
        check_hip(hipStreamSynchronize(as_stream(g_fp32_scratch_last_stream)),
                  "leap_gdn_fp32_scratch handoff sync");
        g_fp32_scratch_last_stream = nullptr;
    }
    if (g_fp32_scratch_bytes < bytes) {
        if (g_fp32_scratch_buf != nullptr) {
            check_hip(hipFree(g_fp32_scratch_buf), "leap_gdn_fp32_scratch free");
            g_fp32_scratch_buf = nullptr;
            g_fp32_scratch_bytes = 0;
        }
        check_hip(hipMalloc(&g_fp32_scratch_buf, bytes), "leap_gdn_fp32_scratch alloc");
        g_fp32_scratch_bytes = bytes;
    }
    return g_fp32_scratch_buf;
}

void leap_gdn_fp32_scratch_release(void* stream) {
    const std::uintptr_t self = reinterpret_cast<std::uintptr_t>(pthread_self());
    if (g_fp32_scratch_owner.load(std::memory_order_relaxed) != self) {
        std::fprintf(stderr, "leapquant: fp32 scratch release without a matching acquire\n");
        std::abort();
    }
    if (stream == nullptr) {
        check_hip(hipStreamSynchronize(nullptr), "leap_gdn_fp32_scratch default stream sync");
    }
    g_fp32_scratch_last_stream = stream;
    g_fp32_scratch_owner.store(0, std::memory_order_release);
    g_fp32_scratch_lock.store(false, std::memory_order_release);
}

void leap_gdn_d2h_async(void* dst_host, const void* src_dev, std::size_t bytes, void* stream) {
    if (bytes == 0) return;
    check_hip(hipMemcpyAsync(dst_host, src_dev, bytes, hipMemcpyDeviceToHost, as_stream(stream)),
              "leap_gdn_d2h_async");
}

void leap_gdn_stream_sync(void* stream) {
    const hipStream_t st = as_stream(stream);
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (st != nullptr) {
        check_hip(hipStreamIsCapturing(st, &cap), "leap_gdn_stream_sync capture query");
    }
    if (st != nullptr && cap != hipStreamCaptureStatusNone) {
        std::fprintf(stderr, "leapquant: save-layer sync requested while capturing a stream\n");
        std::abort();
    }
    check_hip(hipStreamSynchronize(st), "leap_gdn_stream_sync");
}

}  // namespace herd::leapquant
