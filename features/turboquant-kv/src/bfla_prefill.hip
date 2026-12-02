#include "bfla_prefill.hpp"
#include <hip/hip_runtime.h>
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
#include <vector>

namespace herd::bfla {
namespace {
constexpr int kDim = 256;
constexpr int kInitialBlocks = 32;
struct Prototype { float step; int8_t code[kDim]; };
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
        if (idx.d_sub_means && idx.indexed > 0) {
            const size_t used = size_t(idx.indexed / kSubBlockSize) * idx.kv_heads * sizeof(Prototype);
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
    __shared__ float peak[kDim];
    peak[d] = isfinite(mean) ? fabsf(mean) : INFINITY;
    __syncthreads();
    for (int step = kDim / 2; step; step /= 2) {
        if (d < step) peak[d] = fmaxf(peak[d], peak[d + step]);
        __syncthreads();
    }
    const float step = peak[0] / 127.0f;
    if (d == 0) dst.step = step;
    dst.code[d] = (step > 0.0f && isfinite(step))
        ? static_cast<int8_t>(rintf(fminf(127.0f, fmaxf(-127.0f, mean / step)))) : 0;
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
// Eq.8 score: S_{h,b} = logsumexp_{q in [0,q_win), s in {0,1}}(attn_scale * dot(q_h, proto_{b,s}))
// attn_scale = 1/sqrt(head_dim) = 1/sqrt(256) = 1/16, matching the attention kernel.
// One output row per (h, b): scores[h * num_prefix_blocks + b].
__global__ void score_means(const Prototype* means, const float* queries, float* scores,
                            int num_prefix_blocks, int heads, int kv_heads, int q_win) {
    constexpr int warp_size = 32;
    constexpr int warps_per_block = 8;
    const int lane = int(threadIdx.x) % warp_size;
    const size_t i = size_t(blockIdx.x) * warps_per_block + threadIdx.x / warp_size;
    if (i >= size_t(num_prefix_blocks) * heads) return;
    const int b = int(i % num_prefix_blocks);
    const int h = int(i / num_prefix_blocks);
    const int kh = h / (heads / kv_heads);
    float vals[4 * kSubBlocksPerBlock];
    int count = 0;
    float max_raw = -INFINITY;
    bool bad = false;
    for (int qi = 0; qi < q_win; ++qi) {
        const float* query = queries + size_t(qi) * heads * kDim + size_t(h) * kDim;
        for (int sub = 0; sub < kSubBlocksPerBlock; ++sub) {
            const auto& proto = means[(size_t(b) * kSubBlocksPerBlock + sub) * kv_heads + kh];
            float acc = 0.0f;
            const float step = proto.step;
            for (int d = lane; d < kDim; d += warp_size)
                acc += query[d] * float(proto.code[d]);
            for (int offset = warp_size / 2; offset > 0; offset /= 2)
                acc += __shfl_xor(acc, offset, warp_size);
            if (lane == 0) {
                const float value = (acc * 0.0625f) * step;
                vals[count++] = value;
                bad |= !isfinite(value);
                max_raw = fmaxf(max_raw, value);
            }
        }
    }
    if (lane == 0) {
        if (bad || !isfinite(max_raw)) { scores[i] = NAN; return; }
        float sum_exp = 0.0f;
        for (int j = 0; j < count; ++j) sum_exp += expf(vals[j] - max_raw);
        scores[i] = max_raw + logf(sum_exp);
    }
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
    return c;
}
LayerIndex::~LayerIndex() {
    if (d_sub_means) (void)hipFree(d_sub_means);
    if (d_active_sum) (void)hipFree(d_active_sum);
    if (d_scores) (void)hipFree(d_scores);
}
LayerIndex::LayerIndex(LayerIndex&& o) noexcept { *this = std::move(o); }
LayerIndex& LayerIndex::operator=(LayerIndex&& o) noexcept {
    if (this != &o) {
        if (d_sub_means) (void)hipFree(d_sub_means);
        if (d_active_sum) (void)hipFree(d_active_sum);
        if (d_scores) (void)hipFree(d_scores);
        d_sub_means = std::exchange(o.d_sub_means, nullptr);
        d_active_sum = std::exchange(o.d_active_sum, nullptr);
        d_scores = std::exchange(o.d_scores, nullptr);
        cap_blocks = std::exchange(o.cap_blocks, 0);
        kv_heads = std::exchange(o.kv_heads, 0);
        indexed = std::exchange(o.indexed, 0);
        cap_scores = std::exchange(o.cap_scores, 0);
    }
    return *this;
}
void LayerIndex::reset() { indexed = 0; }
void LayerIndex::invalidate_from(int pos) {
    if (pos < 0 || pos > indexed || pos % kBlockSize) indexed = 0;
    else indexed = pos;
}
size_t LayerIndex::allocated_bytes() const {
    return size_t(cap_blocks) * kSubBlocksPerBlock * kv_heads * sizeof(Prototype) +
        (d_active_sum ? size_t(kv_heads) * kDim * sizeof(float) : 0) + size_t(cap_scores) * sizeof(float);
}
void LayerIndex::ensure_capacity(int max_context, int h) {
    if (max_context <= 0 || h <= 0) throw std::invalid_argument("BFLA: invalid capacity");
    if (h == kv_heads) return;
    *this = LayerIndex{};
    kv_heads = h;
}
void update_index_f32(LayerIndex& idx, const float* input, int pos, int rows, int heads, int dim, void* stream) {
    if (!input || heads <= 0 || heads != idx.kv_heads || dim != kDim ||
        pos < 0 || rows < 0 || rows > std::numeric_limits<int>::max() - pos ||
        pos > idx.indexed || (pos < idx.indexed && pos % kSubBlockSize)) {
        idx.indexed = 0;
        return;
    }
    idx.indexed = pos;
    const long long need = static_cast<long long>(pos) + rows;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (need > static_cast<long long>(idx.cap_blocks) * kBlockSize) {
        const int blocks = int((need + kBlockSize - 1) / kBlockSize);
        grow_means(idx, std::max(blocks, std::max(kInitialBlocks, idx.cap_blocks * 2)), s);
    }
    if (!rows) return;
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
    } catch (...) { idx.indexed = 0; throw; }
    idx.indexed = pos + rows;
}
bool plan_prefill_spans_f32(const LayerIndex& idx, const Config& cfg, const float* queries,
        int q_start_pos, int q_anchor_pos, int q_chunk_end, int heads, int kv_heads, int dim,
        std::vector<KeySpan>& out, int* kept_out, int* total_out, void* stream) {
    out.clear();
    if (kept_out) *kept_out = 0;
    if (total_out) *total_out = 0;
    // Strict past-4 causality: window [max(q_start_pos, anchor-3), anchor]; never read > anchor.
    if (!valid_config(cfg) || !cfg.enabled || !queries || q_anchor_pos < 0 || q_anchor_pos % kQueryAlign ||
        q_start_pos < 0 || q_start_pos > q_anchor_pos || q_anchor_pos - q_start_pos > 3 ||
        q_chunk_end <= q_anchor_pos || q_chunk_end - q_anchor_pos > kQueryAlign ||
        q_anchor_pos > idx.indexed || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        kv_heads != idx.kv_heads || dim != kDim || !idx.d_sub_means ||
        q_anchor_pos < cfg.min_keys) return false;
    const int q_win = q_anchor_pos - q_start_pos + 1;
    const int num_prefix_blocks = q_anchor_pos / kBlockSize;
    const int end_block = int((static_cast<long long>(q_chunk_end) + kBlockSize - 1) / kBlockSize);
    // score_means only reads completed prefix prototypes [0, num_prefix_blocks)
    // from d_means; the current block [num_prefix_blocks, end_block) has no
    // prototype yet and is only marked mandatory in `kept` (sized end_block).
    // Guarding on end_block would wrongly reject the (cap_blocks)th anchor.
    if (!num_prefix_blocks || num_prefix_blocks > idx.cap_blocks ||
        static_cast<long long>(num_prefix_blocks) * kBlockSize > idx.indexed) return false;
    // Eq.9-10: K_nom = min(V_m, max(K_min, min(K_max, ceil(eta * V_m)))); k_m = ceil(K_nom / 64).
    const long long v_m = q_anchor_pos;
    long long k_nom = static_cast<long long>(std::ceil(double(cfg.ratio) * double(v_m)));
    if (k_nom < cfg.min_keys) k_nom = cfg.min_keys;
    if (k_nom > kMaxKeys) k_nom = kMaxKeys;
    if (k_nom > v_m) k_nom = v_m;
    const int k_m = int((k_nom + kBlockSize - 1) / kBlockSize);
    const int sink_end = std::min(cfg.sink_blocks, end_block);
    const int recent_start = std::max(sink_end, num_prefix_blocks - cfg.recent_blocks);
    const int mandatory = sink_end + end_block - recent_start;
    const int selected = std::max(mandatory, k_m);
    if (kept_out) *kept_out = selected;
    if (total_out) *total_out = end_block;
    // Budgets that already imply dense attention need no scoring or readback.
    if (int64_t(selected) * 10 >= int64_t(end_block) * 9) return false;
    const int remaining = selected - mandatory;
    std::vector<unsigned char> kept(end_block, 0);
    std::fill_n(kept.begin(), sink_end, 1);
    std::fill(kept.begin() + recent_start, kept.end(), 1);
    // score_means writes one S_{h,b} per (h, b) after logsumexp over the q_win
    // past-4 rows and both sub-prototypes: transient buffer = heads * num_prefix_blocks.
    const size_t score_count = size_t(heads) * size_t(num_prefix_blocks);
    if (score_count > size_t(std::numeric_limits<int>::max())) return false;
    if (int(score_count) > idx.cap_scores) {
        const size_t new_cap = std::min(size_t(std::numeric_limits<int>::max()),
            std::max(score_count, std::max(size_t(idx.cap_scores) * 2, size_t(heads) * 256)));
        float* next = nullptr;
        check(hipMalloc(reinterpret_cast<void**>(&next), new_cap * sizeof(float)));
        if (idx.d_scores) (void)hipFree(idx.d_scores);
        idx.d_scores = next;
        idx.cap_scores = int(new_cap);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(score_means, dim3((score_count + 7) / 8), dim3(256), 0, s,
        static_cast<const Prototype*>(idx.d_sub_means), queries, idx.d_scores,
        num_prefix_blocks, heads, kv_heads, q_win);
    check(hipGetLastError());
    std::vector<float> scores(score_count);
    check(hipMemcpyAsync(scores.data(), idx.d_scores, score_count * sizeof(float), hipMemcpyDeviceToHost, s));
    check(hipStreamSynchronize(s));
    // S_{h,b} is already the Eq.8 logsumexp over the past-4 window and both
    // sub-prototypes (score_means walks qi inside the kernel).
    auto S = [&](int h, int b) -> float {
        return scores[size_t(h) * num_prefix_blocks + b];
    };
    // Precompute per-head log-softmax: lse_h = best_h + log(Z_h) (double).
    // p_h(b) = exp(S_hb - lse_h) is monotone in log_p = S_hb - lse_h, but the
    // latter never underflows (<= 0), so neutral (log_p ~ -log(n)) stays
    // strictly above a negative-evidence distractor (log_p << 0) even when
    // exp() would collapse both to 0 in FP32.
    std::vector<double> head_lse(heads, 0.0);
    std::vector<int> head_best(heads, 0);
    for (int h = 0; h < heads; ++h) {
        double z = 0.0;
        float best = -INFINITY;
        for (int b = 0; b < num_prefix_blocks; ++b) {
            const float v = S(h, b);
            if (!std::isfinite(v)) return false;  // fail-closed: dense
            if (v > best) { best = v; head_best[h] = b; }
        }
        for (int b = 0; b < num_prefix_blocks; ++b)
            z += std::exp(double(S(h, b)) - best);
        head_lse[h] = double(best) + std::log(z);
    }
    const int per_head = heads / kv_heads;
    int chosen = 0;
    for (int g = 0; g < per_head && chosen < remaining; ++g) {
        for (int kh = 0; kh < kv_heads && chosen < remaining; ++kh) {
            const int b = head_best[kh * per_head + g];
            if (!kept[b]) { kept[b] = 1; ++chosen; }
        }
    }
    if (chosen < remaining) {
        struct BlockRank { int b; double max_logp, sum_p, sum_logp; };
        std::vector<BlockRank> order;
        order.reserve(recent_start - sink_end - chosen);
        for (int b = sink_end; b < recent_start; ++b) {
            if (kept[b]) continue;
            BlockRank rank{b, -INFINITY, 0., 0.};
            for (int h = 0; h < heads; ++h) {
                const double lp = double(S(h, b)) - head_lse[h];
                rank.max_logp = std::max(rank.max_logp, lp);
                rank.sum_p += std::exp(lp);
                rank.sum_logp += lp;
            }
            order.push_back(rank);
        }
        const auto middle = order.begin() + (remaining - chosen);
        if (middle != order.end()) {
            std::nth_element(order.begin(), middle, order.end(), [](const BlockRank& a, const BlockRank& b) {
                if (a.max_logp != b.max_logp) return a.max_logp > b.max_logp;
                if (a.sum_p != b.sum_p) return a.sum_p > b.sum_p;
                if (a.sum_logp != b.sum_logp) return a.sum_logp > b.sum_logp;
                return a.b < b.b;
            });
        }
        for (auto it = order.begin(); it != middle; ++it) kept[it->b] = 1;
    }
    for (int b = 0; b < end_block;) {
        if (!kept[b]) { ++b; continue; }
        int first = b;
        while (b < end_block && kept[b]) ++b;
        int start = first * kBlockSize;
        out.push_back({start, int(std::min<int64_t>(q_chunk_end, int64_t(b) * kBlockSize) - start)});
    }
    return true;
}
}
