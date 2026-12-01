#include "bfla_prefill.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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
// Prototypes are grown on demand: 32 blocks == 2048 tokens == 32 KiB per layer.
constexpr int kInitialBlocks = 32;
constexpr size_t kHalfBytes = 2;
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
void grow_means(LayerIndex& idx, int blocks) {
    if (blocks <= idx.cap_blocks || idx.kv_heads <= 0) return;
    size_t elements = size_t(blocks) * kSubBlocksPerBlock * size_t(idx.kv_heads) * kDim;
    void* next = nullptr;
    try {
        check(hipMalloc(&next, elements * kHalfBytes));
        if (idx.d_sub_means && idx.indexed > 0) {
            size_t used = size_t((idx.indexed + kSubBlockSize - 1) / kSubBlockSize) *
                size_t(idx.kv_heads) * kDim;
            check(hipMemcpy(next, idx.d_sub_means, used * kHalfBytes, hipMemcpyDeviceToDevice));
        }
    } catch (...) {
        if (next) (void)hipFree(next);
        throw;
    }
    if (idx.d_sub_means) (void)hipFree(idx.d_sub_means);
    idx.d_sub_means = next;
    idx.cap_blocks = blocks;
}
// Completed sub-blocks: the 32-row sum lives in registers only.
__global__ void update_full(__half* means, const float* keys, int pos, int heads, int first_sub, int sub_count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(sub_count) * heads * kDim;
    if (i >= total) return;
    const int d = int(i % kDim);
    const int h = int((i / kDim) % heads);
    const int sub = first_sub + int(i / (size_t(heads) * kDim));
    const size_t dst = (size_t(sub) * heads + h) * kDim + d;
    const int rel = sub * kSubBlockSize - pos;
    const float* kp = keys + (size_t(rel) * heads + h) * kDim + d;
    float sum = 0.0f;
    for (int p = 0; p < kSubBlockSize; ++p) sum += kp[size_t(p) * heads * kDim];
    means[dst] = __float2half_rn(sum / float(kSubBlockSize));
}
// Leading (carry in) or trailing (carry out) partial sub-block, one per call.
__global__ void update_edge(__half* means, float* active, const float* keys, int pos,
                            int heads, int sub, int lo, int hi, int carry) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(heads) * kDim;
    if (i >= total) return;
    const int d = int(i % kDim), h = int(i / kDim);
    const size_t slot = size_t(h) * kDim + d;
    const int sub_rel = sub * kSubBlockSize - pos;
    float sum = carry ? active[slot] : 0.0f;
    for (int r = max(lo, sub_rel); r < hi; ++r) sum += keys[(size_t(r) * heads + h) * kDim + d];
    const int covered = hi - sub_rel;
    const size_t dst = (size_t(sub) * heads + h) * kDim + d;
    if (covered == kSubBlockSize) {
        means[dst] = __float2half_rn(sum / float(kSubBlockSize));
        if (carry) active[slot] = 0.0f;
    } else {
        active[slot] = sum;
        means[dst] = __float2half_rn(sum / float(covered));
    }
}
// Eq.8 score: S_{h,b} = logsumexp_{q in [0,q_win), s in {0,1}}(attn_scale * dot(q_h, proto_{b,s}))
// attn_scale = 1/sqrt(head_dim) = 1/sqrt(256) = 1/16, matching the attention kernel.
// One output row per (h, b): scores[h * num_prefix_blocks + b].
__global__ void score_means(const __half* means, const float* queries, float* scores,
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
            const size_t base = ((size_t(b) * kSubBlocksPerBlock + sub) * kv_heads + kh) * kDim;
            float acc = 0.0f;
            int local_bad = 0;
            for (int d = lane; d < kDim; d += warp_size) {
                const float q = query[d];
                const float m = __half2float(means[base + d]);
                local_bad |= !isfinite(q) || !isfinite(m);
                acc += q * m;
            }
            for (int offset = warp_size / 2; offset > 0; offset /= 2) {
                acc += __shfl_xor(acc, offset, warp_size);
                local_bad |= __shfl_xor(local_bad, offset, warp_size);
            }
            if (lane == 0) {
                const float value = acc * 0.0625f;
                vals[count++] = value;
                bad |= local_bad || !isfinite(acc);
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
    return size_t(cap_blocks) * kSubBlocksPerBlock * size_t(kv_heads) * kDim * kHalfBytes +
        size_t(kv_heads) * kDim * sizeof(float) + size_t(cap_scores) * sizeof(float);
}
void LayerIndex::ensure_capacity(int max_context, int h) {
    if (max_context <= 0 || h <= 0) throw std::invalid_argument("BFLA: invalid capacity");
    long long wanted = (static_cast<long long>(max_context) + kBlockSize - 1) / kBlockSize;
    int blocks = int(std::min<long long>(std::max<long long>(wanted, 1), kInitialBlocks));
    if (h != kv_heads) {
        if (d_active_sum) (void)hipFree(d_active_sum);
        d_active_sum = nullptr;
        // The score buffer was sized for the old (heads, prefix-block) shape;
        // free it now so cap_scores = 0 cannot leave a stale-but-live pointer
        // whose next reallocation path would otherwise skip a free.
        if (d_scores) (void)hipFree(d_scores);
        d_scores = nullptr;
        kv_heads = h;
        indexed = 0;
        cap_blocks = 0;
        cap_scores = 0;
        check(hipMalloc(reinterpret_cast<void**>(&d_active_sum), size_t(h) * kDim * sizeof(float)));
        check(hipMemset(d_active_sum, 0, size_t(h) * kDim * sizeof(float)));
        grow_means(*this, blocks);
        return;
    }
    if (!d_active_sum) {
        check(hipMalloc(reinterpret_cast<void**>(&d_active_sum), size_t(h) * kDim * sizeof(float)));
        check(hipMemset(d_active_sum, 0, size_t(h) * kDim * sizeof(float)));
    }
    grow_means(*this, blocks);
}
void update_index_f32(LayerIndex& idx, const float* input, int pos, int rows, int heads, int dim, void* stream) {
    if (!input || !idx.d_sub_means || !idx.d_active_sum || heads != idx.kv_heads || dim != kDim ||
        pos < 0 || rows < 0) { idx.indexed = 0; return; }
    const long long need = static_cast<long long>(pos) + rows;
    if (need > static_cast<long long>(idx.cap_blocks) * kBlockSize) {
        int blocks = int((need + kBlockSize - 1) / kBlockSize);
        grow_means(idx, std::max(blocks, std::max(kInitialBlocks, idx.cap_blocks * 2)));
    }
    if (pos > idx.indexed || (pos < idx.indexed && pos % kBlockSize)) { idx.indexed = 0; return; }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (pos < idx.indexed) {
        idx.indexed = pos;
        try { check(hipMemsetAsync(idx.d_active_sum, 0, size_t(idx.kv_heads) * kDim * sizeof(float), s)); }
        catch (...) { idx.indexed = 0; throw; }
    }
    if (!rows) return;
    const int lead = (pos % kSubBlockSize) ? std::min(rows, kSubBlockSize - pos % kSubBlockSize) : 0;
    const int mid_begin = pos + lead;
    const int full_subs = (rows - lead) / kSubBlockSize;
    const int tail_begin = mid_begin + full_subs * kSubBlockSize;
    const size_t edge_threads = size_t(heads) * kDim;
    try {
        if (lead) {
            hipLaunchKernelGGL(update_edge, dim3((edge_threads + 127) / 128), dim3(128), 0, s,
                static_cast<__half*>(idx.d_sub_means), idx.d_active_sum, input, pos, heads,
                pos / kSubBlockSize, 0, lead, 1);
            check(hipGetLastError());
        }
        if (full_subs) {
            size_t total = size_t(full_subs) * heads * kDim;
            hipLaunchKernelGGL(update_full, dim3((total + 127) / 128), dim3(128), 0, s,
                static_cast<__half*>(idx.d_sub_means), input, pos, heads,
                mid_begin / kSubBlockSize, full_subs);
            check(hipGetLastError());
        }
        if (tail_begin < pos + rows) {
            hipLaunchKernelGGL(update_edge, dim3((edge_threads + 127) / 128), dim3(128), 0, s,
                static_cast<__half*>(idx.d_sub_means), idx.d_active_sum, input, pos, heads,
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
    // score_means writes one S_{h,b} per (h, b) after logsumexp over the q_win
    // past-4 rows and both sub-prototypes: transient buffer = heads * num_prefix_blocks.
    const size_t score_count = size_t(heads) * size_t(num_prefix_blocks);
    if (score_count > size_t(std::numeric_limits<int>::max())) return false;
    if (int(score_count) > idx.cap_scores) {
        const size_t new_cap = std::max(score_count, std::max(size_t(idx.cap_scores) * 2, size_t(heads) * 256));
        float* next = nullptr;
        check(hipMalloc(reinterpret_cast<void**>(&next), new_cap * sizeof(float)));
        if (idx.d_scores) (void)hipFree(idx.d_scores);
        idx.d_scores = next;
        idx.cap_scores = int(new_cap);
    }
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(score_means, dim3((score_count + 7) / 8), dim3(256), 0, s,
        static_cast<const __half*>(idx.d_sub_means), queries, idx.d_scores,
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
    std::vector<float> prob(size_t(heads) * num_prefix_blocks, 0.0f);
    std::vector<double> head_lse(heads, 0.0);
    std::vector<int> head_best(heads, 0);
    std::vector<float> head_best_val(heads, -INFINITY);
    for (int h = 0; h < heads; ++h) {
        double z = 0.0;
        for (int b = 0; b < num_prefix_blocks; ++b) {
            const float v = S(h, b);
            if (!std::isfinite(v)) return false;  // fail-closed: dense
            if (v > head_best_val[h]) { head_best_val[h] = v; head_best[h] = b; }
        }
        for (int b = 0; b < num_prefix_blocks; ++b)
            z += std::exp(double(S(h, b) - head_best_val[h]));
        if (z <= 0.0 || !std::isfinite(z)) return false;
        head_lse[h] = double(head_best_val[h]) + std::log(z);
        for (int b = 0; b < num_prefix_blocks; ++b)
            prob[size_t(h) * num_prefix_blocks + b] = float(std::exp(double(S(h, b)) - head_lse[h]));
    }
    // Mandatory blocks INSIDE k_m: sink (4 x 64), recent (8 x 64), current.
    std::vector<unsigned char> kept(end_block, 0);
    int mandatory = 0;
    auto mark = [&](int b) { if (b >= 0 && b < end_block && !kept[b]) { kept[b] = 1; ++mandatory; } };
    for (int b = 0; b < std::min(cfg.sink_blocks, end_block); ++b) mark(b);
    for (int b = std::max(0, num_prefix_blocks - cfg.recent_blocks); b < end_block; ++b) mark(b);
    mark(end_block - 1);  // current block
    const int remaining = std::max(0, k_m - mandatory);
    // Per-head top-1 guarantee, kv_head-interleaved across kv_heads so the
    // whole budget can never be spent on query heads 0..(per-1) belonging to
    // kv_head 0 while kv_head 1 starves (R1 starvation fix).
    const int per_head = heads / kv_heads;
    std::vector<int> head_order;
    head_order.reserve(heads);
    // g (query-head lane within a kv head) is the OUTER loop and kh the inner
    // loop, so the order is 0, per_head, 1, per_head+1, ... (kv_head truly
    // interleaved). The previous kh-outer/g-inner order emitted plain 0..heads-1,
    // which spent a small budget on kv_head 0 only and starved kv_head 1.
    for (int g = 0; g < per_head; ++g)
        for (int kh = 0; kh < kv_heads; ++kh)
            head_order.push_back(kh * per_head + g);
    std::vector<unsigned char> optional(num_prefix_blocks, 0);
    int chosen = 0;
    for (int h : head_order) {
        if (chosen >= remaining) break;
        const int b = head_best[h];
        if (!optional[b] && !kept[b]) { optional[b] = 1; ++chosen; }
    }
    // Remaining budget by descending max_h log_p_h(b) (exactly monotone with
    // max_h p_h(b), but never underflows), tie-break descending sum_h p_h(b)
    // (epsilon 1e-12), tie-break descending sum_h log_p_h(b) (strictly
    // separates neutral vs negative-evidence blocks even when every p_h
    // underflows to 0), then ascending block index (deterministic).
    struct BlockRank {
        int b;
        float max_logp;
        float sum_p;
        double sum_logp;
    };
    std::vector<BlockRank> order;
    order.reserve(num_prefix_blocks);
    for (int b = 0; b < num_prefix_blocks; ++b) {
        float max_lp = -INFINITY;
        float sum_p = 0.0f;
        double sum_logp = 0.0;
        for (int h = 0; h < heads; ++h) {
            const double lp = double(S(h, b)) - head_lse[h];
            max_lp = std::max(max_lp, float(lp));
            sum_p += prob[size_t(h) * num_prefix_blocks + b];
            sum_logp += lp;
        }
        order.push_back(BlockRank{b, max_lp, sum_p, sum_logp});
    }
    std::sort(order.begin(), order.end(), [](const BlockRank& a, const BlockRank& b) {
        if (a.max_logp != b.max_logp) return a.max_logp > b.max_logp;
        if (std::fabs(a.sum_p - b.sum_p) > 1e-12f) return a.sum_p > b.sum_p;
        if (a.sum_logp != b.sum_logp) return a.sum_logp > b.sum_logp;
        return a.b < b.b;
    });
    for (const BlockRank& rank : order) {
        const int b = rank.b;
        if (chosen >= remaining) break;
        if (!optional[b] && !kept[b]) { optional[b] = 1; ++chosen; }
    }
    for (int b = 0; b < num_prefix_blocks; ++b) if (optional[b]) kept[b] = 1;
    int selected = 0;
    for (int b = 0; b < end_block; ++b) selected += kept[b];
    if (kept_out) *kept_out = selected;
    if (total_out) *total_out = end_block;
    if (selected == 0 || static_cast<long long>(selected) * 10 >= static_cast<long long>(end_block) * 9)
        return false;
    for (int b = 0; b < end_block;) {
        if (!kept[b]) { ++b; continue; }
        int first = b;
        while (b < end_block && kept[b]) ++b;
        int start = first * kBlockSize;
        out.push_back({start, std::min(q_chunk_end, b * kBlockSize) - start});
    }
    return true;
}
}
