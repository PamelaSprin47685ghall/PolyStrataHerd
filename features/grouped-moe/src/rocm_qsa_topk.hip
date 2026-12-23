#include "rocm_qsa.hpp"
#include "rocm_tp3_qsa_pair.hpp"

namespace herd::grouped_moe {
namespace {
constexpr int threads = 256;
constexpr int wave = 32;
constexpr int waves = threads / wave;
constexpr int keys_per_lane = 4;
constexpr int stride = threads * keys_per_lane;
constexpr int keep = 512;
constexpr int cells = 4;
constexpr int capacity = keep * cells + cells - 1;

__device__ __forceinline__ uint32_t score_key(float score) {
    // Match q4_qsa_topk: both zeros tie, all NaNs sort below -infinity.
    const uint32_t bits = __float_as_uint(score);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0;
    if (!magnitude) return 0x80000000u;
    return bits >> 31 ? ~bits : bits | 0x80000000u;
}

template<int Width>
__device__ __forceinline__ uint32_t inclusive_sum(uint32_t x, int lane) {
#pragma unroll
    for (int step = 1; step < Width; step *= 2) {
        const uint32_t prev = __shfl_up(x, step, wave);
        if (lane >= step) x += prev;
    }
    return x;
}

// Each wave computes the eight wave prefixes itself. The caller must fence
// further writes to totals until all waves have read the current round.
__device__ __forceinline__ uint32_t exclusive_sum(uint32_t x, uint32_t* totals) {
    const int lane = threadIdx.x % wave;
    const int group = threadIdx.x / wave;
    const uint32_t local = inclusive_sum<wave>(x, lane);
    if (lane == wave - 1) totals[group] = local;
    __syncthreads();
    const uint32_t before = lane > 0 && lane < waves ? totals[lane - 1] : 0;
    const uint32_t offset = inclusive_sum<waves>(before, lane);
    return __shfl(offset, group, wave) + local - x;
}

template<bool Pair>
__device__ __forceinline__ void select_row(const float* __restrict__ scores, int32_t* __restrict__ ids,
                                           int32_t* __restrict__ counts, int64_t pos, const long long* at) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    // Only the position is slot-local. Scores, IDs and counts span all four rows.
    const int length = Pair ? int(at[4 * (row >> 1)] + (row & 1) + 1)
                            : int((at ? at[0] : pos) + row + 1);
    const int blocks = length / cells;
    int32_t* out = ids + row * capacity;
    if (blocks <= keep) {
        if (!tid) counts[row] = length;
        for (int i = tid; i < length; i += threads) out[i] = i;
        return;
    }

    const int base = tid * keys_per_lane;
    uint32_t keys[keys_per_lane];
#pragma unroll
    for (int i = 0; i < keys_per_lane; ++i)
        keys[i] = base + i < blocks ? score_key(scores[row * stride + base + i]) : 0;

    __shared__ uint32_t histogram[256], totals[waves], selected;
    uint32_t prefix = 0, mask = 0, above = 0;
#pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < keys_per_lane; ++i) {
            if (base + i < blocks && (keys[i] & mask) == prefix)
                atomicAdd(&histogram[(keys[i] >> shift) & 255u], 1u);
        }
        __syncthreads();
        const uint32_t digit = 255 - tid;
        const uint32_t freq = histogram[digit];
        const uint32_t higher = above + exclusive_sum(freq, totals);
        // Exactly one bucket contains the 512th key. Read its result before
        // the next histogram barrier, which also protects selected reuse.
        if (higher < keep && higher + freq >= keep) selected = (higher << 8) | digit;
        __syncthreads();
        const uint32_t winner = selected;
        prefix |= (winner & 255u) << shift;
        mask |= 255u << shift;
        above = winner >> 8;
    }

    // Scan (strictly greater, equal) as two 16-bit counters. Neither can
    // exceed 1024. Contiguous lane ranges make this a stable compaction.
    uint32_t pair = 0;
#pragma unroll
    for (int i = 0; i < keys_per_lane; ++i)
        if (base + i < blocks) pair += keys[i] > prefix ? 1u : keys[i] == prefix ? 65536u : 0u;
    const uint32_t prior = exclusive_sum(pair, totals);
    const uint32_t ties = min(prior >> 16, keep - above);
    uint32_t left = keep - above - ties;
    // Stage block numbers, then write consecutive scalar cells. A direct
    // four-cell store per selected block would misalign the second row.
    __shared__ int chosen[keep];
    int dst = int((prior & 65535u) + ties);
#pragma unroll
    for (int i = 0; i < keys_per_lane; ++i) {
        if (base + i >= blocks || keys[i] < prefix) continue;
        if (keys[i] == prefix) {
            if (!left) continue;
            --left;
        }
        chosen[dst++] = base + i;
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < keep * cells; i += threads) out[i] = chosen[i / cells] * cells + i % cells;
    if (tid < length % cells) out[keep * cells + tid] = blocks * cells + tid;
    if (!tid) counts[row] = keep * cells + length % cells;
}

__global__ void __launch_bounds__(threads)
rocm_qsa_topk_kernel(const float* __restrict__ scores, int32_t* __restrict__ ids,
                     int32_t* __restrict__ counts, int64_t pos, const long long* at) {
    select_row<false>(scores, ids, counts, pos, at);
}

__global__ void __launch_bounds__(threads)
rocm_qsa_pair_topk_kernel(const float* __restrict__ scores, int32_t* __restrict__ ids,
                          int32_t* __restrict__ counts, const long long* at) {
    select_row<true>(scores, ids, counts, 0, at);
}
}  // namespace

void rocm_qsa_pair_topk(const RocmQsaPair& p, void* stream) {
    rocm_qsa_pair_topk_kernel<<<4, threads, 0, static_cast<hipStream_t>(stream)>>>(p.score, p.ids, p.count, p.at);
    check_qsa_launch("rocm_qsa_pair_topk");
}

bool try_rocm_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                       int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (!score || !sel_ids || !sel_count || score_stride != stride || sel_cap != capacity ||
        top_blocks != keep || idx_block != cells || rows < 1 || rows > 2 ||
        (!at && (pos < 0 || pos > stride * cells - rows))) return false;
    rocm_qsa_topk_kernel<<<rows, threads, 0, static_cast<hipStream_t>(stream)>>>(score, sel_ids, sel_count, pos, at);
    check_qsa_launch("rocm_qsa_topk");
    return true;
}
}  // namespace herd::grouped_moe
