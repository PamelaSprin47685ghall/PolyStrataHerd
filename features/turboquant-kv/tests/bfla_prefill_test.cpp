#include "../include/bfla_prefill.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
using namespace herd::bfla;
void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
void check(hipError_t e) {
    if (e != hipSuccess) { std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e)); std::exit(1); }
}
struct Device {
    float* p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(float))); }
    ~Device() { if (p) (void)hipFree(p); }
};
bool same(const std::vector<KeySpan>& a, const std::vector<KeySpan>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].k0 != b[i].k0 || a[i].m != b[i].m) return false;
    return true;
}
bool contains(const std::vector<KeySpan>& spans, int block) {
    int pos = block * kBlockSize;
    for (const auto& span : spans) if (span.k0 <= pos && pos < span.k0 + span.m) return true;
    return false;
}
void run() {
    constexpr int heads = 2, kv = 2, dim = 256, anchor = 4096, end = 4096 + 16;
    constexpr size_t stride = kv * dim;
    // query buffer: past-4 window, 4 rows x heads x dim layout.
    constexpr int q_win = 4;
    std::vector<float> keys(size_t(end) * stride, 0.0f);
    std::vector<float> queries(size_t(q_win) * heads * dim, 0.0f);
    // A needle with alternating signs has zero mean, but a large true dot product.
    // The high-norm distractor has negative dot product: signed prototypes must reject it.
    for (int d = 0; d < dim; ++d) {
        float sign = d % 2 ? -1.f : 1.f;
        for (int qi = 0; qi < q_win; ++qi) {
            queries[(size_t(qi) * heads + 0) * dim + d] = sign * 10.f;
            queries[(size_t(qi) * heads + 1) * dim + d] = sign;
        }
        // block 7 -> positions 448..511 (64 tokens)
        for (int t = 7 * kBlockSize; t < 8 * kBlockSize; ++t) keys[size_t(t) * stride + d] = sign;
        // block 20 -> positions 1280..1343
        for (int t = 20 * kBlockSize; t < 21 * kBlockSize; ++t) keys[size_t(t) * stride + dim + d] = sign;
        // block 12 -> positions 768..831 distractor
        for (int t = 12 * kBlockSize; t < 13 * kBlockSize; ++t) keys[size_t(t) * stride + d] = -5.f * sign;
    }
    Device dk(keys.size()), dq(queries.size());
    check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dq.p, queries.data(), queries.size() * sizeof(float), hipMemcpyHostToDevice));
    Config cfg; cfg.enabled = true; cfg.ratio = 0.10f; cfg.min_keys = 2048;
    cfg.sink_blocks = 4; cfg.recent_blocks = 8; cfg.protected_tail = 128;
    LayerIndex idx; idx.ensure_capacity(end, kv);
    update_index_f32(idx, dk.p, 0, end, kv, dim, nullptr);
    std::vector<KeySpan> spans;
    int kept = 0, total = 0;
    const int q_start = anchor - 3;
    require(plan_prefill_spans_f32(idx, cfg, dq.p, q_start, anchor, end, heads, kv, dim, spans, &kept, &total, nullptr), "sparse selection");
    require(contains(spans, 7), "alternating-sign needle retained");
    // kv_head=1 anti-starvation: the block-20 needle lives only on kv_head 1 and
    // must survive the head-interleaved top-1 guarantee even at small budget.
    require(contains(spans, 20), "low-magnitude head needle retained");
    require(!contains(spans, 12), "opposite-sign high-norm distractor rejected");
    require(contains(spans, 0) && contains(spans, anchor / kBlockSize), "sink and self retained");
    require(kept < total, "real sparse selection");

    // Different appended keys never affect the complete blocks before anchor.
    for (int t = anchor; t < end; ++t)
        for (size_t d = 0; d < stride; ++d) keys[size_t(t) * stride + d] = 10000.f;
    check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
    LayerIndex other; other.ensure_capacity(end, kv);
    update_index_f32(other, dk.p, 0, end, kv, dim, nullptr);
    std::vector<KeySpan> changed;
    require(plan_prefill_spans_f32(other, cfg, dq.p, q_start, anchor, end, heads, kv, dim, changed, nullptr, nullptr, nullptr), "suffix selection");
    require(same(spans, changed), "future keys change prefix support");

    // The fifth query lies after the anchor. Poisoning it must not affect
    // the plan or force a non-finite fallback.
    auto future_queries = queries;
    future_queries.resize(size_t(q_win + 1) * heads * dim, std::numeric_limits<float>::quiet_NaN());
    Device dq_future(future_queries.size());
    check(hipMemcpy(dq_future.p, future_queries.data(), future_queries.size() * sizeof(float), hipMemcpyHostToDevice));
    require(plan_prefill_spans_f32(idx, cfg, dq_future.p, q_start, anchor, end, heads, kv, dim,
            changed, nullptr, nullptr, nullptr) && same(spans, changed), "future query changed prefix support");

    // At anchor+16, a poisoned key in the current, partially visible block
    // must not enter ranking. It is not a completed prefix block.
    keys[size_t(anchor) * stride] = std::numeric_limits<float>::quiet_NaN();
    check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
    other.reset();
    update_index_f32(other, dk.p, 0, end, kv, dim, nullptr);
    require(plan_prefill_spans_f32(other, cfg, dq.p, end, end, end + 1, heads, kv, dim,
            changed, nullptr, nullptr, nullptr), "partial current block excluded from ranking");
    require(!changed.empty() && changed.back().k0 + changed.back().m == end + 1,
            "one-row segment cannot retain future rows");
    keys[size_t(anchor) * stride] = 10000.f;

    // Make the last sparse segment straddle the protected-tail boundary.
    constexpr int sparse_end = anchor + 7;
    require(anchor + sparse_prompt_rows(135, cfg.protected_tail) == sparse_end &&
            sparse_prompt_rows(127, cfg.protected_tail) == 0, "protected suffix boundary");
    require(plan_prefill_spans_f32(idx, cfg, dq.p, q_start, anchor, sparse_end, heads, kv, dim,
            changed, nullptr, nullptr, nullptr), "short final sparse segment");
    require(changed.back().k0 + changed.back().m == sparse_end,
            "support ends before protected queries");

    // A nonconstant partial sub-block straddles the incremental split at row 3001.
    for (int t = 2976; t < 3008; ++t)
        keys[size_t(t) * stride + 1] = float((t * 17) % 31 - 15) / 13.f;
    check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
    // Rebuild the single-shot reference for the nonconstant input.
    other.reset();
    update_index_f32(other, dk.p, 0, end, kv, dim, nullptr);
    require(plan_prefill_spans_f32(other, cfg, dq.p, q_start, anchor, end, heads, kv, dim, changed, nullptr, nullptr, nullptr), "textured reference selection");
    // Partial-block incremental append, capacity growth, and aligned rewind.
    LayerIndex incremental; incremental.ensure_capacity(3001, kv);
    update_index_f32(incremental, dk.p, 0, 3001, kv, dim, nullptr);
    incremental.ensure_capacity(end, kv);
    update_index_f32(incremental, dk.p + size_t(3001) * stride, 3001, end - 3001, kv, dim, nullptr);
    std::vector<KeySpan> inc;
    require(plan_prefill_spans_f32(incremental, cfg, dq.p, q_start, anchor, end, heads, kv, dim, inc, nullptr, nullptr, nullptr), "incremental selection");
    require(same(changed, inc), "incremental differs from single-shot");
    const size_t prototype_bytes = size_t(end / kSubBlockSize) * kv * kPrototypeBytes;
    std::vector<std::uint8_t> whole_means(prototype_bytes), chunked_means(prototype_bytes);
    check(hipMemcpy(whole_means.data(), other.d_sub_means, prototype_bytes, hipMemcpyDeviceToHost));
    check(hipMemcpy(chunked_means.data(), incremental.d_sub_means, prototype_bytes, hipMemcpyDeviceToHost));
    require(whole_means == chunked_means, "incremental prototype differs from single-shot");
    incremental.invalidate_from(2048);
    require(!plan_prefill_spans_f32(incremental, cfg, dq.p, q_start, anchor, end, heads, kv, dim, inc, nullptr, nullptr, nullptr), "rewind must fail closed");
    update_index_f32(incremental, dk.p + size_t(2048) * stride, 2048, end - 2048, kv, dim, nullptr);
    require(plan_prefill_spans_f32(incremental, cfg, dq.p, q_start, anchor, end, heads, kv, dim, inc, nullptr, nullptr, nullptr), "rebuild after rewind");
    require(same(changed, inc), "rewind rebuild differs");

    // Verify actual allocation accounting, independent of the quantized data.
    const size_t active_bytes = size_t(kv) * dim * sizeof(float);
    const size_t score_bytes = size_t(incremental.cap_scores) * sizeof(float);
    const size_t bytes = incremental.allocated_bytes();
    require(incremental.cap_blocks > 0, "index capacity is allocated");
    const size_t per_block_head = (bytes - active_bytes - score_bytes) /
        (size_t(incremental.cap_blocks) * size_t(kv));
    require(per_block_head == size_t(kSubBlocksPerBlock) * (dim + sizeof(float)),
            "one signed byte per dimension and one FP32 step per prototype");

    // --- Ratio-K budget regression: sink 4x64 + recent 8x64 sit INSIDE k_m ---
    {
        Config tight; tight.enabled = true; tight.ratio = 1.0f / 3.0f;
        tight.min_keys = 2048; tight.sink_blocks = 4; tight.recent_blocks = 8;
        LayerIndex budget_idx; budget_idx.ensure_capacity(16384, kv);
        std::vector<float> bkeys(size_t(16384) * stride, 0.01f);
        Device bdk(bkeys.size());
        check(hipMemcpy(bdk.p, bkeys.data(), bkeys.size() * sizeof(float), hipMemcpyHostToDevice));
        update_index_f32(budget_idx, bdk.p, 0, 16384, kv, dim, nullptr);
        std::vector<KeySpan> bspans;
        int bkept = 0, btotal = 0;
        // q_win = 1 at anchor 16384
        Device bq(size_t(heads) * dim);
        std::vector<float> q1(size_t(heads) * dim, 0.1f);
        check(hipMemcpy(bq.p, q1.data(), q1.size() * sizeof(float), hipMemcpyHostToDevice));
        require(plan_prefill_spans_f32(budget_idx, tight, bq.p, 16384, 16384, 16384 + 16, heads, kv, dim, bspans, &bkept, &btotal, nullptr), "budget plan");
        // V_m = 16384, eta = 1/3 -> ceil(5461.33) = 5462, clamp [2048, 32768] = 5462,
        // k_m = ceil(5462 / 64) = 86 blocks. Mandatory sink 4 + recent 8 + current = 13 <= 86.
        require(btotal == 257, "total blocks = ceil(16400/64)");
        const int k_m_expect = 86;
        require(bkept == k_m_expect, "kept blocks must equal ceil(K_nom/64) with mandatory inside");
    }

    // --- Discriminative kv_head=1 anti-starvation (per_head=8, budget<per_head) ---
    // With heads=16 / kv=2 (per_head=8) a tight budget exposes the loop order.
    // kv_head 0 heads 0,1,2 point at distinct blocks 4,5,6; kv_head 1 head 8
    // points at needle block 10. k_m = ceil(min_keys/64) = 4 with only the
    // current block mandatory -> remaining = 3. Sequential head order 0,1,2
    // spends the whole budget on kv_head 0 and drops block 10; the interleaved
    // order 0,8,1 keeps head 8's needle. This case FAILS under the old
    // kh-outer/g-inner order and PASSES only with true kv_head interleaving.
    {
        constexpr int H = 16, KV = 2, A = 1024, E = A + 16;
        constexpr size_t S = size_t(KV) * dim;  // 512
        std::vector<float> k2(size_t(E) * S, 0.0f);
        std::vector<float> q2(size_t(q_win) * H * dim, 0.0f);
        auto set_block = [&](int block, int kvoff, int d0, int d1, float amp) {
            for (int t = block * kBlockSize; t < (block + 1) * kBlockSize; ++t)
                for (int d = d0; d < d1; ++d)
                    k2[size_t(t) * S + kvoff + d] = amp * ((d & 1) ? -1.f : 1.f);
        };
        set_block(4, 0, 0, 32, 0.1f);            // kv_head 0, head 0
        set_block(5, 0, 32, 64, 0.1f);           // kv_head 0, head 1
        set_block(6, 0, 64, 96, 0.1f);           // kv_head 0, head 2
        set_block(10, dim, 0, 32, 0.1f);         // kv_head 1 needle, head 8
        auto set_q = [&](int head, int d0, int d1, float amp) {
            for (int qi = 0; qi < q_win; ++qi)
                for (int d = d0; d < d1; ++d)
                    q2[(size_t(qi) * H + head) * dim + d] = amp * ((d & 1) ? -1.f : 1.f);
        };
        set_q(0, 0, 32, 10.f);
        set_q(1, 32, 64, 10.f);
        set_q(2, 64, 96, 10.f);
        set_q(8, 0, 32, 10.f);                   // head 8 = kv_head 1 lane
        Device dk2(k2.size()), dq3(q2.size());
        check(hipMemcpy(dk2.p, k2.data(), k2.size() * sizeof(float), hipMemcpyHostToDevice));
        check(hipMemcpy(dq3.p, q2.data(), q2.size() * sizeof(float), hipMemcpyHostToDevice));
        Config star; star.enabled = true; star.ratio = 0.01f; star.min_keys = 256;
        star.sink_blocks = 0; star.recent_blocks = 0; star.protected_tail = 0;
        LayerIndex sidx; sidx.ensure_capacity(E, KV);
        update_index_f32(sidx, dk2.p, 0, E, KV, dim, nullptr);
        std::vector<KeySpan> sspans;
        int skept = 0, stotal = 0;
        require(plan_prefill_spans_f32(sidx, star, dq3.p, A - 3, A, E, H, KV, dim,
                sspans, &skept, &stotal, nullptr), "starvation-plain plan");
        require(contains(sspans, 10), "kv_head 1 needle retained under tight budget");
        require(contains(sspans, 4) && contains(sspans, 5), "kv_head 0 top blocks retained");
    }

    // Non-finite fail-closed: NaN key poisons its block prototype score.
    keys[size_t(7 * kBlockSize) * stride] = std::numeric_limits<float>::quiet_NaN();
    check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
    LayerIndex bad; bad.ensure_capacity(end, kv);
    update_index_f32(bad, dk.p, 0, end, kv, dim, nullptr);
    require(!plan_prefill_spans_f32(bad, cfg, dq.p, q_start, anchor, end, heads, kv, dim, inc, nullptr, nullptr, nullptr), "non-finite key must fall back");
    require(inc.empty(), "fallback must emit no spans");
    // Non-finite query poisons the score buffer -> dense fallback.
    queries[0] = std::numeric_limits<float>::infinity();
    check(hipMemcpy(dq.p, queries.data(), queries.size() * sizeof(float), hipMemcpyHostToDevice));
    require(!plan_prefill_spans_f32(other, cfg, dq.p, q_start, anchor, end, heads, kv, dim, inc, nullptr, nullptr, nullptr), "non-finite query must fall back");
}
}
int main() {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) { std::fprintf(stderr, "no HIP device\n"); return 1; }
    run();
    std::puts("bfla v5 causal index tests passed");
}
