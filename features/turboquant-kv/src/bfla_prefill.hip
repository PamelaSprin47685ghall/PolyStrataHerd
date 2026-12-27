#include "bfla_prefill.hpp"
#include "softopt_proto_kernels.hpp"
#include <herd_gpu/runtime.hpp>
#include <cstdint>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace herd::bfla {
namespace {
constexpr int kDim = 256;
constexpr int kInitialBlocks = 32;
// Eight coefficients for one score lane are adjacent; the prototype plane
// still uses exactly 260 bytes per head and keeps the original lane reduction.
struct Prototype { uint32_t code[kDim / 4]; float step; };
__device__ __forceinline__ void load_prototype(const Prototype& p, int lane, float (&code)[8]) {
    // Odd prototypes are only four-byte aligned (sizeof(Prototype) == 260).
    const auto lo = p.code[2 * lane], hi = p.code[2 * lane + 1];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        code[j] = float(int8_t(lo >> (8 * j)));
        code[j + 4] = float(int8_t(hi >> (8 * j)));
    }
}
static_assert(sizeof(Prototype) == kPrototypeBytes);
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("BFLA HIP: ") + hipGetErrorString(e));
}
[[noreturn]] void bad_env(const char* name) {
    std::fprintf(stderr, "BFLA: invalid %s\n", name);
    std::abort();
}
int env_int(const char* name, int current, int min_value) {
    const char* s = std::getenv(name);
    if (!s || !*s) return current;
    errno = 0;
    char* end = nullptr;
    long value = std::strtol(s, &end, 10);
    if (errno || end == s || *end || value < min_value || value > std::numeric_limits<int>::max()) bad_env(name);
    return static_cast<int>(value);
}
bool valid_config(const Config& c) {
    return std::isfinite(c.ratio) && c.ratio > 0 && c.ratio <= 1 && c.min_keys >= 0 &&
        c.sink_blocks >= 0 && c.recent_blocks >= 0 && c.protected_tail >= 0;
}
// Reallocate the prototype plane and carry the completed prototypes forward.
void grow_means(LayerIndex& idx, int blocks, hipStream_t stream) {
    if (blocks <= idx.cap_blocks || idx.kv_heads <= 0) return;
    const size_t stride = size_t(kSubBlocksPerBlock) * idx.kv_heads * sizeof(Prototype);
    void* next = nullptr;
    try {
        check(hipMalloc(&next, size_t(blocks) * stride));
        if (idx.d_sub_means && idx.indexed_rows >= kSubBlockSize) {
            const size_t used = size_t(idx.indexed_rows / kSubBlockSize) * idx.kv_heads * sizeof(Prototype);
            check(hipMemcpyAsync(next, idx.d_sub_means, used, hipMemcpyDeviceToDevice, stream));
            check(hipStreamSynchronize(stream));
        }
    } catch (...) {
        if (next) (void)hipFree(next);
        throw;
    }
    if (idx.d_sub_means) (void)hipFree(idx.d_sub_means);
    idx.d_sub_means = next;
    idx.cap_blocks = blocks;
}
// A workgroup owns a full prototype. Partial sums remain FP32 until all 32
// rows arrive, so splitting an append does not change the stored quantization.
__device__ __forceinline__ void write_prototype(Prototype& dst, float mean, int d) {
    const int lane = d & 31;
    float peak = isfinite(mean) ? fabsf(mean) : INFINITY;
#if defined(__MUSA_BUILD__)
    __shared__ float s_peak[kDim];
    s_peak[d] = peak;
    __syncthreads();
    for (int stride = kDim / 2; stride > 0; stride >>= 1) {
        if (d < stride) s_peak[d] = fmaxf(s_peak[d], s_peak[d + stride]);
        __syncthreads();
    }
    peak = s_peak[0];
#else
    __shared__ float peaks[kDim / 32];
    for (int stride = 16; stride; stride >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, stride, 32));
    if (!lane) peaks[d / 32] = peak;
    __syncthreads();
    peak = peaks[0];
    for (int wave = 1; wave < kDim / 32; ++wave) peak = fmaxf(peak, peaks[wave]);
#endif
    const float step = peak / 127.0f;
    if (d == 0) dst.step = step;
    reinterpret_cast<int8_t*>(dst.code)[lane * (kDim / 32) + d / 32] =
        (step > 0.0f && isfinite(step))
        ? static_cast<int8_t>(rintf(fminf(127.0f, fmaxf(-127.0f, mean / step)))) : 0;
}

__global__ void gather_q8_kernel(const int8_t* codes, const __half* scales, float* out,
                                 int first, size_t width, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const size_t src = size_t(first) * width + i;
        out[i] = float(codes[src]) * __half2float(scales[src / 32]);
    }
}

__global__ void update_full(Prototype* means, const float* keys, int pos, int heads, int first_sub) {
    const int d = threadIdx.x, h = blockIdx.x % heads;
    const int sub = first_sub + blockIdx.x / heads;
    const int rel = sub * kSubBlockSize - pos;
    const float* kp = keys + (size_t(rel) * heads + h) * kDim + d;
    float sum = 0.0f;
    for (int p = 0; p < kSubBlockSize; ++p) sum += kp[size_t(p) * heads * kDim];
    write_prototype(means[size_t(sub) * heads + h], sum / kSubBlockSize, d);
}

__global__ void update_edge(Prototype* means, float* active, const float* keys, int pos,
                            int heads, int sub, int lo, int hi, bool carry) {
    const int d = threadIdx.x, h = blockIdx.x;
    const size_t slot = size_t(h) * kDim + d;
    const int sub_rel = sub * kSubBlockSize - pos;
    float sum = carry ? active[slot] : 0.0f;
    for (int r = lo; r < hi; ++r) sum += keys[(size_t(r) * heads + h) * kDim + d];
    if (hi - sub_rel == kSubBlockSize)
        write_prototype(means[size_t(sub) * heads + h], sum / kSubBlockSize, d);
    else
        active[slot] = sum;
}
struct TileSpec {
    int end, prefix, sink, recent, selected, padded, q_offset, q_win;
    int adaptive = 0;
    float min_mass = 0.98f;
};

// Eq.8 score: S_{h,b} = logsumexp_{q in [0,q_win), s in {0,1}}(attn_scale * dot(q_h, proto_{b,s}))
// attn_scale = 1/sqrt(head_dim) = 1/sqrt(256) = 1/16, matching the attention kernel.
// One output row per (h, b): scores[h * num_prefix_blocks + b].
__global__ void score_means(const Prototype* means, const float* queries, float* scores,
                            int heads, int kv_heads, TileSpec tile, const float* prior) {
    const int num_prefix_blocks = tile.prefix;
    const int q_win = tile.q_win;
    constexpr int warp_size = 32;
    constexpr int warps_per_block = 8;
    const int lane = int(threadIdx.x) % warp_size;
    const int warp = int(threadIdx.x) / warp_size;
    const size_t i = size_t(blockIdx.x) * warps_per_block + warp;
#if defined(__MUSA_BUILD__)
    __shared__ float s_acc[warps_per_block][warp_size];
    const bool active = i < size_t(num_prefix_blocks) * heads;
    const int b = active ? int(i % num_prefix_blocks) : 0;
    const int h = active ? int(i / num_prefix_blocks) : 0;
#else
    if (i >= size_t(num_prefix_blocks) * heads) return;
    const int b = int(i % num_prefix_blocks);
    const int h = int(i / num_prefix_blocks);
#endif
    const int kh = h / (heads / kv_heads);
    float vals[4][kSubBlocksPerBlock];
    float max_raw = -INFINITY;
    bool bad = false;
#pragma unroll
    for (int sub = 0; sub < kSubBlocksPerBlock; ++sub) {
        float code[kDim / warp_size];
        float step = 0.f;
#if defined(__MUSA_BUILD__)
        if (active) {
            const auto& proto = means[(size_t(b) * kSubBlocksPerBlock + sub) * kv_heads + kh];
            load_prototype(proto, lane, code);
            step = proto.step;
        }
#else
        const auto& proto = means[(size_t(b) * kSubBlocksPerBlock + sub) * kv_heads + kh];
        load_prototype(proto, lane, code);
        step = proto.step;
#endif
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            float value = -INFINITY;
            float acc = 0.f;
#if defined(__MUSA_BUILD__)
            if (active && qi < q_win) {
#else
            if (qi < q_win) {
#endif
                const int t = tile.q_offset + qi;
                const float* source = t < 0 ? prior : queries;
                const int row = t < 0 ? 3 + t : t;
                const float* q = source + (size_t(row) * heads + h) * kDim + lane;
#pragma unroll
                for (int d = 0; d < kDim / warp_size; ++d) acc += q[d * warp_size] * code[d];
            }
#if defined(__MUSA_BUILD__)
            s_acc[warp][lane] = (active && qi < q_win) ? acc : 0.f;
            __syncthreads();
            for (int off = 16; off > 0; off >>= 1) {
                if (lane < off) s_acc[warp][lane] += s_acc[warp][lane + off];
                __syncthreads();
            }
            if (active && qi < q_win) {
                value = (s_acc[warp][0] * 0.0625f) * step;
                bad |= !isfinite(value);
                max_raw = fmaxf(max_raw, value);
            }
#else
            if (qi < q_win) {
                for (int off = 16; off > 0; off /= 2) acc += __shfl_xor(acc, off, warp_size);
                value = (acc * 0.0625f) * step;
                bad |= !isfinite(value);
                max_raw = fmaxf(max_raw, value);
            }
#endif
            vals[qi][sub] = value;
        }
    }
#if defined(__MUSA_BUILD__)
    if (!active) return;
#endif
    if (lane == 0) {
        if (bad) { scores[i] = NAN; return; }
        float sum_exp = 0.f;
#pragma unroll
        for (int qi = 0; qi < 4; ++qi)
#pragma unroll
            for (int sub = 0; sub < kSubBlocksPerBlock; ++sub)
                sum_exp += expf(vals[qi][sub] - max_raw);
        scores[i] = max_raw + logf(sum_exp);
    }
}

struct HeadStats { double lse; int best; };
struct BlockRank { float max_logp, sum_p, sum_logp; };

__global__ void normalize_heads(const float* scores, HeadStats* stats, int prefix) {
    __shared__ float peak[128];
    __shared__ int arg[128];
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ float wsums[4];
#else
    __shared__ double sums[128];
#endif
    const int t = threadIdx.x;
    const float* s = scores + size_t(blockIdx.x) * prefix;
    float best = -INFINITY;
    int bbest = prefix;
    bool bad = false;
    for (int b = t; b < prefix; b += 128) {
        const float v = s[b];
        bad |= !isfinite(v);
        if (v > best) { best = v; bbest = b; }
    }
    peak[t] = bad ? INFINITY : best;
    arg[t] = bbest;
    __syncthreads();
    for (int d = 64; d; d >>= 1) {
        if (t < d && (peak[t + d] > peak[t] ||
                         (peak[t + d] == peak[t] && arg[t + d] < arg[t]))) {
            peak[t] = peak[t + d];
            arg[t] = arg[t + d];
        }
        __syncthreads();
    }
    if (!isfinite(peak[0])) {
        if (t == 0) stats[blockIdx.x] = {0.0, -1};
        return;
    }
#if defined(__HIP_PLATFORM_AMD__)
    const float p0 = peak[0];
    float sum = 0.0f;
    for (int b = t; b < prefix; b += 128) sum += expf(s[b] - p0);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((t & 31) == 0) wsums[t >> 5] = sum;
    __syncthreads();
    if (t == 0) {
        const float tot = (wsums[0] + wsums[1]) + (wsums[2] + wsums[3]);
        stats[blockIdx.x] = {double(p0 + logf(tot)), arg[0]};
    }
#else
    double sum = 0;
    for (int b = t; b < prefix; b += 128) sum += exp(double(s[b]) - peak[0]);
    sums[t] = sum;
    __syncthreads();
    for (int d = 64; d; d >>= 1) {
        if (t < d) sums[t] += sums[t + d];
        __syncthreads();
    }
    if (t == 0) stats[blockIdx.x] = {double(peak[0]) + log(sums[0]), arg[0]};
#endif
}

template<bool Grouped>
__global__ void select_rows(const float* scores, const HeadStats* stats, BlockRank* ranks,
                            int* row_count, int* rows, int heads, int per, TileSpec tile,
                            GroupRoute* route = nullptr, int* support = nullptr) {
    if constexpr (Grouped) {
        if (threadIdx.x < kQueryGroup / 64) route->dense_rows[threadIdx.x] = 0;
    }
    const auto [end, prefix, sink, recent, selected, padded, query_offset, q_win, adaptive, min_mass] = tile;
    extern __shared__ int scratch[];
    int16_t* order = reinterpret_cast<int16_t*>(scratch);
    uint8_t* scan = reinterpret_cast<uint8_t*>(order + padded);
    __shared__ int remaining, bad, offset, keep;
    const int t = threadIdx.x;
    const int blocks = (end - 1) / kBlockSize + 1;
    if (t == 0) {
        bad = 0;
        for (int h = 0; h < heads; ++h) bad |= stats[h].best < 0;
    }
    __syncthreads();
    if (bad) {
        if constexpr (Grouped) {
            for (int b = t; b < blocks; b += blockDim.x) rows[b] = b;
            if (t == 0) *row_count = end;
        } else {
            for (int r = t; r < end; r += blockDim.x) rows[r] = r;
            if (t == 0) *row_count = end;
        }
        return;
    }
    for (int b = t; b < padded; b += blockDim.x) scan[b] = b < sink || b >= recent;
    __syncthreads();
    if (t == 0) {
        remaining = selected - (sink + blocks - recent);
        for (int g = 0; g < per && remaining; ++g) {
            for (int h = g; h < heads && remaining; h += per) {
                const int b = stats[h].best;
                if (!scan[b]) { scan[b] = 1; --remaining; }
            }
        }
        offset = 0;
        keep = selected;
    }
    __syncthreads();
    if (remaining) {
        for (int b = t; b < padded; b += blockDim.x) {
            order[b] = int16_t(scan[b] ? -1 : b);
            if (scan[b]) continue;
            BlockRank rank{-INFINITY, 0.f, 0.f};
            for (int h = 0; h < heads; ++h) {
                const float lp = scores[size_t(h) * prefix + b] - static_cast<float>(stats[h].lse);
                rank.max_logp = fmaxf(rank.max_logp, lp);
                rank.sum_p += expf(lp);
                rank.sum_logp += lp;
            }
            ranks[b] = rank;
        }
        __syncthreads();
        // In the small stages a comparator stays inside a 32-lane wave.
        // Carry the rank alongside the ID and exchange each comparator's
        // operands with shuffles instead of synchronizing the whole CTA.
#if defined(__MUSA_BUILD__)
        const int small = 1;
#else
        const int small = min(padded, 32);
        for (int base = 0; base < padded; base += blockDim.x) {
            const int i = base + t;
            const bool valid = i < padded;
            int x = valid ? int(order[i]) : -1;
            BlockRank u = x >= 0 ? ranks[x] : BlockRank{};
            for (int size = 2; size <= small; size <<= 1) {
                for (int step = size / 2; step; step >>= 1) {
                    const int y = __shfl_xor(x, step, 32);
                    const float a = __shfl_xor(u.max_logp, step, 32);
                    const float b = __shfl_xor(u.sum_p, step, 32);
                    const float c = __shfl_xor(u.sum_logp, step, 32);
                    const bool before = x >= 0 && (y < 0 || (u.max_logp != a ? u.max_logp > a :
                        u.sum_p != b ? u.sum_p > b : u.sum_logp != c ? u.sum_logp > c : x < y));
                    const bool want_first = ((i & step) == 0) == ((i & size) == 0);
                    if (x != y && before != want_first) {
                        x = y;
                        u = {a, b, c};
                    }
                }
            }
            if (valid) order[i] = int16_t(x);
        }
        __syncthreads();
#endif
        for (int size = 2 * small; size <= padded; size <<= 1) {
            for (int step = size / 2; step; step >>= 1) {
                for (int i = t; i < padded / 2; i += blockDim.x) {
                    const int a = (i / step) * (2 * step) + (i % step), b = a + step;
                    const int x = order[a], y = order[b];
                    bool before = x >= 0;
                    if (x >= 0 && y >= 0) {
                        const auto u = ranks[x], v = ranks[y];
                        before = u.max_logp != v.max_logp ? u.max_logp > v.max_logp :
                                 u.sum_p != v.sum_p ? u.sum_p > v.sum_p :
                                 u.sum_logp != v.sum_logp ? u.sum_logp > v.sum_logp : x < y;
                    }
                    if (before == ((a & size) != 0)) { order[a] = int16_t(y); order[b] = int16_t(x); }
                }
                __syncthreads();
            }
        }
        int marked = 0;
        if constexpr (Grouped) {
            // Keep the mandatory and head-interleaved winners even when the
            // nominal plan can be tightened. Flat heads fail the peak bound
            // without sampling the candidate support.
            const int tight = adaptive - (selected - remaining);
            if (tight >= 0 && tight < remaining) {
                if (t == 0) {
                    keep = adaptive;
                    for (int h = 0; h < heads; ++h) {
                        const float peak = scores[size_t(h) * prefix + stats[h].best] - static_cast<float>(stats[h].lse);
                        if (adaptive * expf(peak) < min_mass) { keep = selected; break; }
                    }
                }
                __syncthreads();
                if (keep != selected) {
                    marked = tight;
                    for (int i = t; i < tight; i += blockDim.x) scan[order[i]] = 1;
                    __syncthreads();
                    const int lane = t & 31;
#if defined(__MUSA_BUILD__)
                    __shared__ float s_mass[256];
                    __shared__ int s_bad_lane[8];
                    const int wave = t >> 5;
                    if (t < 8) s_bad_lane[t] = 0;
                    __syncthreads();
                    for (int h_base = 0; h_base < heads; h_base += 8) {
                        const int h = h_base + wave;
                        float mass = 0.f;
                        if (h < heads) {
                            for (int b = lane; b < prefix; b += 32)
                                if (scan[b]) mass += expf(scores[size_t(h) * prefix + b] - static_cast<float>(stats[h].lse));
                        }
                        s_mass[t] = mass;
                        __syncthreads();
                        for (int d = 16; d; d >>= 1) {
                            if (lane < d) s_mass[t] += s_mass[t + d];
                            __syncthreads();
                        }
                        if (!lane && h < heads && s_mass[t] < min_mass) s_bad_lane[wave] = 1;
                    }
                    __syncthreads();
                    if (t == 0) {
                        for (int w = 0; w < 8; ++w) bad |= s_bad_lane[w];
                    }
#else
                    for (int h = t / 32; h < heads; h += 8) {
                        float mass = 0.f;
                        for (int b = lane; b < prefix; b += 32)
                            if (scan[b]) mass += expf(scores[size_t(h) * prefix + b] - static_cast<float>(stats[h].lse));
                        for (int d = 16; d; d >>= 1) mass += __shfl_xor(mass, d, 32);
                        if (!lane && mass < min_mass) atomicOr(&bad, 1);
                    }
#endif
                    __syncthreads();
                    if (!bad) marked = remaining;
                    else if (t == 0) keep = selected;
                }
            }
        }
        for (int i = marked + t; i < remaining; i += blockDim.x) scan[order[i]] = 1;
        __syncthreads();
    }
    if constexpr (Grouped)
        for (int b = t; b < prefix; b += blockDim.x) support[b] = scan[b];
    // SMEM prefix compaction of kept blocks in order. Only the legacy
    // row-map backend needs to expand each block to individual key IDs.
    // (Replaces warp ballots: on mp_21 a ballot expands to a 16-256BB
    // serial branch tree, CF-07. Static SMEM unchanged: 1056 B.)
    __shared__ int wave_counts[8], starts[256];
    const int lane = t & 31, wave = t >> 5;
    for (int first = 0; first < blocks; first += 256) {
        const int b = first + t;
        const bool kept = b < blocks && scan[b];
#if !defined(__HIP_PLATFORM_AMD__)
        // Exclusive warp-local prefix and warp total from scan[]; identical
        // values to the old ballot popcounts (short-circuit keeps the
        // scan[] read in bounds for bb beyond the last block).
        int rank = 0, tot = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int bb = first + wave * 32 + i;
            const int k = (bb < blocks && scan[bb]) ? 1 : 0;
            tot += k;
            rank += (i < lane) ? k : 0;
        }
#else
        const unsigned long long raw_mask = __ballot(kept);
        const uint32_t mask32 = static_cast<uint32_t>(raw_mask >> ((warpSize == 64) ? (t & 32) : 0));
        const int rank = __popc(mask32 & ((1u << lane) - 1u));
        const int tot = __popc(mask32);
#endif
        if (lane == 0) wave_counts[wave] = tot;
        __syncthreads();
        int index = offset + rank;
        for (int w = 0; w < wave; ++w) index += wave_counts[w];
        if (kept) {
            if constexpr (Grouped) rows[index] = b;
            else starts[index - offset] = b * kBlockSize;
        }
        __syncthreads();
        int n = 0;
        for (int w = 0; w < 8; ++w) n += wave_counts[w];
        if constexpr (!Grouped) for (int i = t; i < n * kBlockSize; i += 256) {
            const int r = starts[i / kBlockSize] + i % kBlockSize;
            if (r < end) rows[offset * kBlockSize + i] = r;
        }
        __syncthreads();
        if (t == 0) offset += n;
        __syncthreads();
    }
    const int count = keep * kBlockSize - (blocks * kBlockSize - end);
    // The non-SAW GEMMs use the bounded launch size and zero padded weights.
    if constexpr (!Grouped)
        for (int r = count + t; r < end; r += blockDim.x) rows[r] = end - 1;
    if (t == 0) *row_count = count;
}

// Each wave scores one 32-key prototype against eight consuming queries.
// Compare the strongest selected and omitted prototypes in the actual
// attention score domain. A four-logit lead (e^4 odds) is a strong retrieval
// mismatch, not just ordinary query variation. This is not a mass bound.
constexpr int kDriftRows = 4, kDriftBlocks = 32;
struct DriftPeaks { float selected, omitted; };
__global__ void __launch_bounds__(256, 3) score_drift_tiles(const Prototype* means, const float* query, int heads,
    int kv_heads, TileSpec tile, int n, const int* support, const GroupRoute* route,
    DriftPeaks* peaks) {
    if (route->keys == tile.end) return;
    const int first = int(blockIdx.x) * kDriftBlocks;
    const int h = blockIdx.y, kh = h / (heads / kv_heads);
    const int r0 = int(blockIdx.z) * kDriftRows + 1;
    const int t = threadIdx.x, lane = t & 31, wave = t / 32;
    __shared__ DriftPeaks part[8][kDriftRows];
#if defined(__MUSA_BUILD__)
    __shared__ float s_dot[8][32];
#endif
    // Each wave walks several prototypes, keeping the consuming queries in
    // registers rather than rereading the same LDS slices for every score.
    float q[kDriftRows][kDim / 32];
#pragma unroll
    for (int r = 0; r < kDriftRows; ++r) {
        const float* row = query + (size_t(r0 + r) * heads + h) * kDim + lane;
#pragma unroll
        for (int d = 0; d < kDim / 32; ++d)
            q[r][d] = r0 + r < n ? row[d * 32] : 0.f;
    }
    DriftPeaks local[kDriftRows];
#pragma unroll
    for (int r = 0; r < kDriftRows; ++r) local[r] = {-INFINITY, -INFINITY};
    for (int p = wave; p < kDriftBlocks * kSubBlocksPerBlock; p += 8) {
        const int b = first + p / kSubBlocksPerBlock;
#if defined(__MUSA_BUILD__)
        const bool valid_p = b < tile.prefix;
        const bool kept = valid_p ? (support[b] != 0) : false;
        float k[kDim / 32];
        float proto_step = 0.f;
        if (valid_p) {
            const auto& proto = means[(size_t(first) * kSubBlocksPerBlock + p) * kv_heads + kh];
            load_prototype(proto, lane, k);
            proto_step = proto.step;
        }
#else
        if (b >= tile.prefix) break;
        const bool kept = support[b];
        const auto& proto = means[(size_t(first) * kSubBlocksPerBlock + p) * kv_heads + kh];
        float k[kDim / 32];
        load_prototype(proto, lane, k);
        const float proto_step = proto.step;
#endif
#pragma unroll
        for (int r = 0; r < kDriftRows; ++r) {
            float dot = 0.f;
#if defined(__MUSA_BUILD__)
            if (valid_p) {
#pragma unroll
                for (int d = 0; d < kDim / 32; ++d) dot = fmaf(q[r][d], k[d], dot);
            }
            s_dot[wave][lane] = dot;
            __syncthreads();
            for (int off = 16; off; off >>= 1) {
                if (lane < off) s_dot[wave][lane] += s_dot[wave][lane + off];
                __syncthreads();
            }
            if (valid_p) {
                const float score = s_dot[wave][0] * (0.0625f * proto_step);
                const float finite = isfinite(score) ? score : INFINITY;
                local[r].selected = fmaxf(local[r].selected, kept ? finite : -INFINITY);
                local[r].omitted = fmaxf(local[r].omitted, kept ? -INFINITY : finite);
            }
#else
#pragma unroll
            for (int d = 0; d < kDim / 32; ++d) dot = fmaf(q[r][d], k[d], dot);
            // Only lane zero consumes the result. Down-shuffles retain its
            // original tree, including the floating-point addition order.
#pragma unroll
            for (int off = 16; off; off >>= 1) dot += __shfl_down(dot, off, 32);
            const float score = dot * (0.0625f * proto_step);
            const float finite = isfinite(score) ? score : INFINITY;
            local[r].selected = fmaxf(local[r].selected, kept ? finite : -INFINITY);
            local[r].omitted = fmaxf(local[r].omitted, kept ? -INFINITY : finite);
#endif
        }
    }
    if (!lane)
        for (int r = 0; r < kDriftRows; ++r) part[wave][r] = local[r];
    __syncthreads();
    if (t < kDriftRows && r0 + t < n) {
        DriftPeaks best = part[0][t];
        for (int w = 1; w < 8; ++w) {
            best.selected = fmaxf(best.selected, part[w][t].selected);
            best.omitted = fmaxf(best.omitted, part[w][t].omitted);
        }
        peaks[(size_t(r0 + t - 1) * heads + h) * gridDim.x + blockIdx.x] = best;
    }
}

#if defined(__MUSA_BUILD__)
__global__ void detect_query_drift(const DriftPeaks* peaks, int tiles, int heads, int end,
                                  GroupRoute* route, int consumers) {
    if (route->keys == end) return;
    const int word = int(blockIdx.x);
    const int bit = int(threadIdx.x);
    const int row = word * 64 + bit;
    __shared__ unsigned long long s_mask[64];
    unsigned long long my_bit = 0ull;
    if (row >= 1 && row <= consumers) {
        for (int h = 0; h < heads; ++h) {
            const auto* src = peaks + (size_t(row - 1) * heads + h) * tiles;
            DriftPeaks best{-INFINITY, -INFINITY};
            for (int i = 0; i < tiles; ++i) {
                best.selected = fmaxf(best.selected, src[i].selected);
                best.omitted = fmaxf(best.omitted, src[i].omitted);
            }
            if (best.selected == INFINITY || best.omitted == INFINITY ||
                best.omitted > best.selected + 4.f) {
                my_bit = 1ull << bit;
                break;
            }
        }
    }
    s_mask[bit] = my_bit;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (bit < stride) s_mask[bit] |= s_mask[bit + stride];
        __syncthreads();
    }
    if (bit == 0 && s_mask[0]) route->dense_rows[word] |= s_mask[0];
}
#else
__global__ void detect_query_drift(const DriftPeaks* peaks, int tiles, int heads, int end,
                                  GroupRoute* route) {
    if (route->keys == end) return;
    const int row = blockIdx.x + 1;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const auto* src = peaks + (size_t(row - 1) * heads + h) * tiles;
    DriftPeaks best{-INFINITY, -INFINITY};
    for (int i = lane; i < tiles; i += 32) {
        best.selected = fmaxf(best.selected, src[i].selected);
        best.omitted = fmaxf(best.omitted, src[i].omitted);
    }
    for (int off = 16; off; off >>= 1) {
        best.selected = fmaxf(best.selected, __shfl_xor(best.selected, off, 32));
        best.omitted = fmaxf(best.omitted, __shfl_xor(best.omitted, off, 32));
    }
    if (lane == 0 && (best.selected == INFINITY || best.omitted == INFINITY ||
                      best.omitted > best.selected + 4.f))
        atomicOr(&route->dense_rows[row / 64], 1ull << (row % 64));
}
#endif

bool sparse_tile(const LayerIndex& idx, const Config& cfg, int anchor, TileSpec& tile) {
    constexpr int kMaxRankBlocks = 16384;
    static_assert(kMaxRankBlocks <= 32767, "select_rows order[] uses int16_t");
    const int blocks = (tile.end - 1) / kBlockSize + 1;
    const int prefix = anchor / kBlockSize;
    if (anchor < cfg.min_keys || anchor > idx.indexed_rows || !prefix || prefix > idx.cap_blocks ||
        int64_t(prefix) * kBlockSize > idx.indexed_rows || blocks > kMaxRankBlocks) return false;
    const double eff_ratio = cfg.rd_comp
        ? double(cfg.ratio) * (0.5 + 0.5 * double(cfg.rd_tau))
        : double(cfg.ratio);
    const int budget = std::min(anchor, std::max(cfg.min_keys,
        std::min(kMaxKeys, int(std::ceil(eff_ratio * anchor)))));
    tile.sink = std::min(cfg.sink_blocks, blocks);
    tile.recent = std::max(tile.sink, prefix - cfg.recent_blocks);
    tile.selected = std::max(tile.sink + blocks - tile.recent, (budget + kBlockSize - 1) / kBlockSize);
    if (tile.selected * 100 >= blocks * cfg.dense_pct) return false;
    tile.prefix = prefix;
    tile.padded = 1;
    while (tile.padded < blocks) tile.padded *= 2;
    tile.min_mass = cfg.rd_comp ? cfg.rd_tau : 0.98f;
    return true;
}

void launch_plan(const LayerIndex& idx, const float* queries, float* scores, HeadStats* stats,
                 int heads, int kv_heads, TileSpec tile, hipStream_t stream, const float* prior) {
    const size_t count = size_t(heads) * tile.prefix;
    score_means<<<(count + 7) / 8, 256, 0, stream>>>(
        static_cast<const Prototype*>(idx.d_sub_means), queries, scores, heads, kv_heads, tile, prior);
    normalize_heads<<<heads, 128, 0, stream>>>(scores, stats, tile.prefix);
}

template<bool Grouped>
void launch_select_rows(const float* scores, const HeadStats* stats, BlockRank* ranks,
                        int* row_count, int* rows, int heads, int per, TileSpec tile,
                        hipStream_t stream, GroupRoute* route = nullptr, int* support = nullptr) {
    const size_t smem = size_t(tile.padded) * (sizeof(int16_t) + sizeof(uint8_t));
#if defined(__HIP_PLATFORM_AMD__)
    static int max_dyn_smem = 0;
    if (smem > 32768u && int(smem) > max_dyn_smem) {
        check(hipFuncSetAttribute(reinterpret_cast<const void*>(select_rows<Grouped>),
                                  hipFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
        max_dyn_smem = int(smem);
    }
#endif
    select_rows<Grouped><<<1, 256, smem, stream>>>(scores, stats, ranks,
        row_count, rows, heads, per, tile, route, support);
}
}
Config parse_config_from_env() {
    Config c;
    const char* s = std::getenv("HERD_BFLA");
    if (s && *s && std::strcmp(s,"0") && std::strcmp(s,"off") && std::strcmp(s,"none")) {
        if (std::strcmp(s,"1") && std::strcmp(s,"on")) bad_env("HERD_BFLA");
        c.enabled = true;
    }
    s = std::getenv("HERD_BFLA_RATIO");
    if (s && *s) {
        errno = 0; char* end = nullptr; float value = std::strtof(s, &end);
        if (errno || end == s || *end || !std::isfinite(value) || value <= 0 || value > 1) bad_env("HERD_BFLA_RATIO");
        c.ratio = value;
    }
    c.min_keys = env_int("HERD_BFLA_MIN_KEYS", c.min_keys, 256);
    c.sink_blocks = env_int("HERD_BFLA_SINK", c.sink_blocks, 0);
    c.recent_blocks = env_int("HERD_BFLA_RECENT", c.recent_blocks, 0);
    c.protected_tail = env_int("HERD_BFLA_TAIL", c.protected_tail, 0);
    c.dense_pct = env_int("HERD_BFLA_DENSE_PCT", c.dense_pct, 50);
    if (c.dense_pct > 95) bad_env("HERD_BFLA_DENSE_PCT");
    c.rd_comp = herd::softopt_proto::parse_env_bool_onoff_failclosed("HERD_BFLA_RD_COMP");
    c.rd_tau = herd::softopt_proto::parse_env_tau_failclosed("HERD_BFLA_RD_TAU", c.rd_tau);
    return c;
}
LayerIndex::~LayerIndex() {
    if (d_sub_means) (void)hipFree(d_sub_means);
    if (d_active_sum) (void)hipFree(d_active_sum);
    if (d_query_tail) (void)hipFree(d_query_tail);
}
LayerIndex::LayerIndex(LayerIndex&& o) noexcept { *this = std::move(o); }
LayerIndex& LayerIndex::operator=(LayerIndex&& o) noexcept {
    if (this != &o) {
        if (d_sub_means) (void)hipFree(d_sub_means);
        if (d_active_sum) (void)hipFree(d_active_sum);
        if (d_query_tail) (void)hipFree(d_query_tail);
        d_query_tail = std::exchange(o.d_query_tail, nullptr);
        query_tail_end = std::exchange(o.query_tail_end, -1);
        query_tail_rows = std::exchange(o.query_tail_rows, 0);
        query_heads = std::exchange(o.query_heads, 0);
        d_sub_means = std::exchange(o.d_sub_means, nullptr);
        d_active_sum = std::exchange(o.d_active_sum, nullptr);
        cap_blocks = std::exchange(o.cap_blocks, 0);
        max_blocks = std::exchange(o.max_blocks, 0);
        kv_heads = std::exchange(o.kv_heads, 0);
        indexed_rows = std::exchange(o.indexed_rows, 0);
    }
    return *this;
}
void LayerIndex::reset() {
    indexed_rows = 0;
    query_tail_end = -1;
}
// Interleaved copies would overlap for a short append; one lane owns each
// column through the left shift and append.
__global__ void append_query_tail(float* tail, const float* query, int rows, int keep, size_t width) {
    const size_t d = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= width) return;
    for (int i = 3 - rows - keep; i < 3 - rows; ++i) tail[i * width + d] = tail[(i + rows) * width + d];
    for (int i = 0; i < rows; ++i) tail[(3 - rows + i) * width + d] = query[i * width + d];
}
void LayerIndex::remember_queries(const float* query, int end, int rows, int heads, void* stream) {
    const size_t width = size_t(heads) * kDim;
    if (!d_query_tail) {
        check(hipMalloc(reinterpret_cast<void**>(&d_query_tail), 3 * width * sizeof(float)));
        query_heads = heads;
    }
    const auto s = reinterpret_cast<hipStream_t>(stream);
    if (rows >= 3) {
        check(hipMemcpyAsync(d_query_tail, query + size_t(rows - 3) * width, 3 * width * sizeof(float),
                             hipMemcpyDeviceToDevice, s));
        query_tail_rows = 3;
    } else {
        const int keep = query_tail_end == end - rows ? std::min(query_tail_rows, 3 - rows) : 0;
        append_query_tail<<<(width + 255) / 256, 256, 0, s>>>(d_query_tail, query, rows, keep, width);
        check(hipGetLastError());
        query_tail_rows = keep + rows;
    }
    query_tail_end = end;
}
void LayerIndex::invalidate_from(int pos) {
    // A partial sum that includes discarded rows cannot be subtracted back
    // exactly. Keep all complete prototypes and rebuild just the clipped edge.
    if (pos < query_tail_end) query_tail_end = -1;
    if (pos < indexed_rows) indexed_rows = pos > 0 ? pos - pos % kSubBlockSize : 0;
}
size_t LayerIndex::allocated_bytes() const {
    return size_t(cap_blocks) * kSubBlocksPerBlock * kv_heads * sizeof(Prototype) +
        (d_active_sum ? size_t(kv_heads) * kDim * sizeof(float) : 0) +
        size_t(3) * query_heads * kDim * sizeof(float);
}
void LayerIndex::ensure_capacity(int max_context, int h) {
    if (max_context <= 0 || h <= 0) throw std::invalid_argument("BFLA: invalid capacity");
    if (h != kv_heads) {
        *this = LayerIndex{};
        kv_heads = h;
    }
    max_blocks = (max_context - 1) / kBlockSize + 1;
}
void LayerIndex::reserve_rows(int end, void* stream) {
    if (!end) return;
    const int blocks = (end - 1) / kBlockSize + 1;
    if (blocks > max_blocks) throw std::invalid_argument("BFLA: index exceeds context capacity");
    if (blocks <= cap_blocks) return;
    const int grown = std::min(max_blocks, std::max(kInitialBlocks, cap_blocks * 2));
    grow_means(*this, std::max(blocks, grown), reinterpret_cast<hipStream_t>(stream));
}
void update_index_f32(LayerIndex& idx, const float* input, int pos, int rows, int heads, int dim, void* stream) {
    if (!input || heads <= 0 || heads != idx.kv_heads || dim != kDim ||
        pos < 0 || rows < 0 || rows > std::numeric_limits<int>::max() - pos ||
        pos > idx.indexed_rows || (pos < idx.indexed_rows && pos % kSubBlockSize)) {
        idx.indexed_rows = 0;
        return;
    }
    idx.indexed_rows = pos;
    if (!rows) return;
    const int need = pos + rows;
    idx.reserve_rows(need, stream);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int lead = (pos % kSubBlockSize) ? std::min(rows, kSubBlockSize - pos % kSubBlockSize) : 0;
    const int mid_begin = pos + lead;
    const int full_subs = (rows - lead) / kSubBlockSize;
    const int tail_begin = mid_begin + full_subs * kSubBlockSize;
    if ((lead || tail_begin < need) && !idx.d_active_sum)
        check(hipMalloc(reinterpret_cast<void**>(&idx.d_active_sum), size_t(heads) * kDim * sizeof(float)));
    try {
        if (lead) {
            hipLaunchKernelGGL(update_edge, dim3(heads), dim3(kDim), 0, s,
                static_cast<Prototype*>(idx.d_sub_means), idx.d_active_sum, input, pos, heads,
                pos / kSubBlockSize, 0, lead, 1);
            check(hipGetLastError());
        }
        if (full_subs) {
            hipLaunchKernelGGL(update_full, dim3(size_t(full_subs) * heads), dim3(kDim), 0, s,
                static_cast<Prototype*>(idx.d_sub_means), input, pos, heads, mid_begin / kSubBlockSize);
            check(hipGetLastError());
        }
        if (tail_begin < pos + rows) {
            hipLaunchKernelGGL(update_edge, dim3(heads), dim3(kDim), 0, s,
                static_cast<Prototype*>(idx.d_sub_means), idx.d_active_sum, input, pos, heads,
                tail_begin / kSubBlockSize, tail_begin - pos, rows, 0);
            check(hipGetLastError());
        }
    } catch (...) { idx.indexed_rows = 0; throw; }
    idx.indexed_rows = pos + rows;
}
void gather_q8_keys(const int8_t* codes, const uint16_t* scales, float* out,
                    int first, int rows, int heads, void* stream) {
    const size_t width = size_t(heads) * kDim, count = size_t(rows) * width;
    gather_q8_kernel<<<(count + 255) / 256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        codes, reinterpret_cast<const __half*>(scales), out, first, width, count);
    check(hipGetLastError());
}

size_t plan_workspace_words(int visible_rows, int heads) {
    const size_t blocks = size_t(visible_rows) / kBlockSize;
    return size_t(visible_rows) + 4 + size_t(heads) * blocks +
        (size_t(heads) * sizeof(HeadStats) + blocks * sizeof(BlockRank)) / sizeof(int);
}

bool plan_prefill_rows_f32(const LayerIndex& idx, const Config& cfg, const float* queries,
        int q_start_pos, int q_anchor_pos, int q_chunk_end, int heads, int kv_heads, int dim,
        int prompt_end, int* workspace, size_t workspace_words, DevicePlan& plan, void* stream,
        bool continue_query_tail) {
    plan = {};
    // Strict past-4 causality: window [max(q_start_pos, anchor-3), anchor]; never read > anchor.
    if (!valid_config(cfg) || !cfg.enabled || !queries || q_anchor_pos < 0 || q_anchor_pos % kQueryAlign ||
        q_start_pos < 0 || q_start_pos > q_anchor_pos || q_anchor_pos - q_start_pos > 3 ||
        q_chunk_end <= q_anchor_pos || q_chunk_end - q_anchor_pos > kQueryAlign ||
        q_anchor_pos > idx.indexed_rows || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        kv_heads != idx.kv_heads || dim != kDim || !idx.d_sub_means ||
        q_anchor_pos < cfg.min_keys) return false;
    if (!workspace || prompt_end < q_chunk_end || prompt_end - q_chunk_end < cfg.protected_tail)
        return false;
    const float* prior = continue_query_tail && idx.query_tail_end == q_start_pos ? idx.d_query_tail : nullptr;
    const int first = std::max(prior ? q_start_pos - idx.query_tail_rows : q_start_pos, q_anchor_pos - 3);
    TileSpec tile{q_chunk_end, 0, 0, 0, 0, 0, first - q_start_pos, q_anchor_pos - first + 1};
    if (!sparse_tile(idx, cfg, q_anchor_pos, tile)) return false;
    const int end_block = (q_chunk_end - 1) / kBlockSize + 1;
    const size_t score_count = size_t(heads) * tile.prefix;
    const size_t align_words = (reinterpret_cast<uintptr_t>(workspace) / sizeof(int)) & size_t(3);
    const size_t stats_word =
        ((align_words + size_t(q_chunk_end) + 1 + score_count + 3) & ~size_t(3)) - align_words;
    const size_t rank_word = stats_word + size_t(heads) * sizeof(HeadStats) / sizeof(int);
    if (workspace_words < rank_word + size_t(tile.prefix) * sizeof(BlockRank) / sizeof(int))
        return false;
    auto* scores = reinterpret_cast<float*>(workspace + 1 + q_chunk_end);
    auto* stats = reinterpret_cast<HeadStats*>(workspace + stats_word);
    auto* ranks = reinterpret_cast<BlockRank*>(workspace + rank_word);
    const int sparse_rows = tile.selected * kBlockSize - (end_block * kBlockSize - q_chunk_end);
    plan = {workspace, workspace + 1, q_chunk_end, sparse_rows};
    const auto s = reinterpret_cast<hipStream_t>(stream);
    launch_plan(idx, queries, scores, stats, heads, kv_heads, tile, s, prior);
    launch_select_rows<false>(scores, stats, ranks, plan.count, plan.rows, heads, heads / kv_heads, tile, s);
    check(hipGetLastError());
    return true;
}

size_t group_plan_words(int end) { return size_t((end - 1) / kBlockSize + 1); }

size_t group_workspace_words(int end, int heads) {
    const size_t blocks = group_plan_words(end);
    const size_t selection = ((size_t(heads) * blocks + 3) & ~size_t(3)) +
        (size_t(heads) * sizeof(HeadStats) + blocks * sizeof(BlockRank)) / sizeof(int);
    const size_t drift = size_t(kQueryGroup - 1) * heads * ((blocks + kDriftBlocks - 1) / kDriftBlocks) *
        (sizeof(DriftPeaks) / sizeof(int));
    return blocks + 3 + std::max(selection, drift);
}

bool plan_prefill_group(const LayerIndex& idx, const Config& cfg, const float* query,
    int query_pos, int anchor, int end, int heads, int kv_heads, int prompt_end,
    int* plan, GroupRoute* route, int* workspace, size_t workspace_words, void* stream) {
    if (!cfg.enabled || !valid_config(cfg) || !idx.d_sub_means || idx.kv_heads != kv_heads ||
        !query || query_pos < 0 || query_pos > anchor || anchor % kQueryAlign ||
        end <= anchor || end - anchor > kQueryGroup || prompt_end < end ||
        prompt_end - end < cfg.protected_tail || kv_heads <= 0 || heads <= 0 || heads % kv_heads ||
        !plan || !route || !workspace || workspace_words < group_workspace_words(end, heads)) return false;
    const float* prior = idx.query_tail_end == query_pos ? idx.d_query_tail : nullptr;
    const int first = std::max(prior ? query_pos - idx.query_tail_rows : query_pos, anchor - 3);
    TileSpec tile{end, 0, 0, 0, 0, 0, first - query_pos, anchor - first + 1};
    // Rank only with the first query and available past queries. Subsequent
    // queries may not change earlier rows' support; self keys are masked by
    // position in attention, not admitted early by the block selector.
    if (!sparse_tile(idx, cfg, anchor, tile)) return false;
    // A nominal 64K prompt can be a partial final block once protocol
    // framing is removed (e.g. 65,527 usable tokens).
    if (prompt_end > 65536 - kBlockSize || cfg.rd_comp) {
        const int minimum = std::min<int64_t>(tile.selected, (cfg.min_keys + int64_t(kBlockSize) - 1) / kBlockSize);
        tile.adaptive = std::max(minimum, tile.selected * 3 / 4);
    }
    const size_t base_pad = (size_t(4) - ((reinterpret_cast<uintptr_t>(workspace) / sizeof(int)) & size_t(3))) & size_t(3);
    int* aligned_ws = workspace + base_pad;
    const size_t score_words = (size_t(heads) * tile.prefix + 3) & ~size_t(3);
    auto* support = workspace + group_workspace_words(end, heads) - group_plan_words(end);
    auto* scores = reinterpret_cast<float*>(aligned_ws);
    auto* stats = reinterpret_cast<HeadStats*>(aligned_ws + score_words);
    auto* ranks = reinterpret_cast<BlockRank*>(stats + heads);
    const auto s = reinterpret_cast<hipStream_t>(stream);
    launch_plan(idx, query, scores, stats, heads, kv_heads, tile, s, prior);
    launch_select_rows<true>(scores, stats, ranks, &route->keys, plan, heads, heads / kv_heads, tile, s, route, support);
    const int consumers = end - anchor - 1;
    if (consumers) {
        const int tiles = (tile.prefix + kDriftBlocks - 1) / kDriftBlocks;
        auto* peaks = reinterpret_cast<DriftPeaks*>(aligned_ws);
        score_drift_tiles<<<dim3(tiles, heads, (consumers + kDriftRows - 1) / kDriftRows), 256, 0, s>>>(
            static_cast<const Prototype*>(idx.d_sub_means), query + size_t(anchor - query_pos) * heads * kDim,
            heads, kv_heads, tile, end - anchor, support, route, peaks);
#if defined(__MUSA_BUILD__)
        detect_query_drift<<<(consumers + 64) / 64, 64, 0, s>>>(peaks, tiles, heads, end, route, consumers);
#else
        detect_query_drift<<<dim3(consumers, heads), 32, 0, s>>>(peaks, tiles, heads, end, route);
#endif
    }
    check(hipGetLastError());
    return true;
}
}
