#include "../include/bfla_prefill.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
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
struct KeySpan { int k0, m; };

// Test adapter: only the test downloads the completed plan, not the planner.
bool plan_prefill_spans_f32(const LayerIndex& idx, Config cfg, const float* q,
        int first, int anchor, int end, int heads, int kv, int dim,
        std::vector<KeySpan>& spans, int* kept, int* total, void* stream) {
    spans.clear();
    const auto words = plan_workspace_words(end, heads);
    Device work(words);
    DevicePlan plan;
    if (!plan_prefill_rows_f32(idx, cfg, q, first, anchor, end, heads, kv, dim,
            end + cfg.protected_tail, reinterpret_cast<int*>(work.p), words, plan, stream)) return false;
    int rows = 0;
    check(hipMemcpy(&rows, plan.count, sizeof(rows), hipMemcpyDeviceToHost));
    std::vector<int> map(rows);
    check(hipMemcpy(map.data(), plan.rows, map.size() * sizeof(int), hipMemcpyDeviceToHost));
    if (rows == end) {
        for (int i = 0; i < end; ++i) require(map[i] == i, "dense numerical fallback map");
        return false;
    }
    for (int r : map) {
        require(r >= 0 && r < end && (spans.empty() || r >= spans.back().k0 + spans.back().m),
                "packed rows must be sorted, unique and visible");
        if (!spans.empty() && r == spans.back().k0 + spans.back().m) ++spans.back().m;
        else spans.push_back({r, 1});
    }
    if (kept) *kept = (rows + kBlockSize - 1) / kBlockSize;
    if (total) *total = (end + kBlockSize - 1) / kBlockSize;
    return true;
}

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
void check_chunked_reuse() {
    constexpr int heads = 16, kv = 2, dim = 256, chunk = 1024, end = 16384;
    constexpr int anchor = end - 144;
    constexpr size_t stride = kv * dim;
    std::vector<float> keys(size_t(end) * stride, 0.f);
    std::vector<float> queries(size_t(4) * heads * dim, 1.f);
    Device dk(keys.size()), dq(queries.size());
    check(hipMemcpy(dq.p, queries.data(), queries.size() * sizeof(float), hipMemcpyHostToDevice));
    Config cfg;
    cfg.enabled = true;
    LayerIndex index;
    index.ensure_capacity(524288, kv);
    require(index.allocated_bytes() == 0, "admission must not allocate the context-sized index");
    for (int turn = 0; turn < 2; ++turn) {
        index.reset();
        const int needle = turn ? 181 : 173;
        if (turn) std::fill_n(keys.data() + size_t(173 * kBlockSize) * stride, kBlockSize * stride, -4.f);
        std::fill_n(keys.data() + size_t(needle * kBlockSize) * stride, kBlockSize * stride, 4.f);
        check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
        for (int pos = 0; pos < end; pos += chunk)
            update_index_f32(index, dk.p + size_t(pos) * stride, pos, chunk, kv, dim, nullptr);
        require(index.allocated_bytes() <= size_t(end / kSubBlockSize) * kv * kPrototypeBytes,
                "index storage must follow retained rows, not configured maximum context");
        std::vector<KeySpan> tiled, full;
        require(plan_prefill_spans_f32(index, cfg, dq.p, anchor - 3, anchor, anchor + 16,
                heads, kv, dim, tiled, nullptr, nullptr, nullptr), "16K chunked sparse support");
        LayerIndex reference;
        reference.ensure_capacity(end, kv);
        update_index_f32(reference, dk.p, 0, end, kv, dim, nullptr);
        require(plan_prefill_spans_f32(reference, cfg, dq.p, anchor - 3, anchor, anchor + 16,
                heads, kv, dim, full, nullptr, nullptr, nullptr), "16K complete sparse support");
        require(same(tiled, full), "16K chunked support must not depend on allocation growth or previous history");
        require(contains(tiled, needle) && (!turn || !contains(tiled, 173)),
                "reused prototype allocation must rank the current conversation");
    }
}
void check_grouped_terminus() {
    constexpr int heads = 2, dim = 256, width = heads * dim;
    constexpr int anchor = 4096, terminus = anchor + 2 * kQueryGroup + 117;
    constexpr int needle = 41;
    Config cfg;
    cfg.enabled = true;
    std::vector<float> keys(size_t(terminus) * width, 0.f);
    for (int t = needle * kBlockSize; t < (needle + 1) * kBlockSize; ++t)
        for (int h = 0; h < heads; ++h) keys[size_t(t) * width + h * dim] = 4.f;
    std::vector<float> queries(size_t(terminus - anchor + 3) * width, 0.f);
    for (int t = 0; t < 3; ++t)
        for (int h = 0; h < heads; ++h) queries[size_t(t) * width + h * dim] = 80.f;
    Device dk(keys.size()), dq(queries.size());
    check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dq.p, queries.data(), queries.size() * sizeof(float), hipMemcpyHostToDevice));
    LayerIndex index;
    index.ensure_capacity(terminus, heads);
    update_index_f32(index, dk.p, 0, terminus, heads, dim, nullptr);
    Device scratch(group_workspace_words(terminus, heads)), compact(group_plan_words(terminus));
    Device routing(sizeof(GroupRoute) / sizeof(float));
    GroupRoute route{};
    auto plan = [&](int pos, int end) {
        const float* current = dq.p + size_t(pos - anchor + 3) * width;
        require(plan_prefill_group(index, cfg, current, pos, pos, end, heads, heads, terminus,
                    reinterpret_cast<int*>(compact.p), reinterpret_cast<GroupRoute*>(routing.p),
                    reinterpret_cast<int*>(scratch.p), group_workspace_words(terminus, heads), nullptr),
                "the request terminus keeps intermediate reads sparse");
        check(hipMemcpy(&route, routing.p, sizeof(route), hipMemcpyDeviceToHost));
        std::vector<int> blocks((route.keys + kBlockSize - 1) / kBlockSize);
        check(hipMemcpy(blocks.data(), compact.p, blocks.size() * sizeof(int), hipMemcpyDeviceToHost));
        return blocks;
    };
    // Model resumed slices of 1 and 2 rows before the first full group.
    index.remember_queries(dq.p, anchor - 2, 1, heads, nullptr);
    index.remember_queries(dq.p + width, anchor, 2, heads, nullptr);
    const auto selected = plan(anchor, anchor + kQueryGroup);
    require(std::is_sorted(selected.begin(), selected.end()) &&
            std::adjacent_find(selected.begin(), selected.end()) == selected.end(), "sorted unique physical blocks");
    require(selected.size() == 32 && selected.back() == (anchor + kQueryGroup - 1) / kBlockSize,
            "one budget retains the causal self block and does not union four supports");
    require(std::binary_search(selected.begin(), selected.end(), needle),
            "the first anchor can rank with queries from the previous slice");
    // Held-out queries never participate in ranking. Use the same FP64 scores
    // and values for dense and selected attention, isolating omitted mass.
    for (int q : {anchor, anchor + 17, anchor + 63, anchor + 64, anchor + 127}) {
        double dense_mass = 0, kept_mass = 0, dense_value = 0, kept_value = 0;
        for (int k = 0; k <= q; ++k) {
            const double score = keys[size_t(k) * width] * (64.0 + 0.125 * (q - anchor)) / 16.0;
            const double value = k / kBlockSize == needle ? 1.0 : (k % 17 - 8) / 8.0;
            const double w = std::exp(score - 16.0);
            dense_mass += w;
            dense_value += w * value;
            if (std::binary_search(selected.begin(), selected.end(), k / kBlockSize)) {
                kept_mass += w;
                kept_value += w * value;
            }
        }
        require((dense_mass - kept_mass) / dense_mass < 1e-4 &&
                std::abs(dense_value / dense_mass - kept_value / kept_mass) < 1e-4,
                "shared support preserves held-out causal attention when scoring history identifies the needle");
    }
    queries[4 * width] = std::numeric_limits<float>::quiet_NaN();
    queries[(3 + 64) * width] = std::numeric_limits<float>::quiet_NaN();
    check(hipMemcpy(dq.p, queries.data(), queries.size() * sizeof(float), hipMemcpyHostToDevice));
    require(plan(anchor, anchor + kQueryGroup) == selected, "future query cannot affect shared support");
    require(route.dense_rows[0] == (1ull << 1) && route.dense_rows[1] == 1, "a non-finite query escapes independently of coherent rows");
    index.reset();
    update_index_f32(index, dk.p, 0, terminus, heads, dim, nullptr);
    const auto without_history = plan(anchor, anchor + kQueryGroup);
    require(!std::binary_search(without_history.begin(), without_history.end(), needle),
            "a reset must not inherit ranking history from the prior session");
    // The strongest block alone exceeds the cheap peak bound, but a
    // shortened support still cannot keep 98% of the diffuse tail.
    cfg.min_keys = 256;
    for (int h = 0; h < heads; ++h) queries[3 * width + h * dim] = 20.f;
    check(hipMemcpy(dq.p, queries.data(), queries.size() * sizeof(float), hipMemcpyHostToDevice));
    const auto nominal = plan(anchor, anchor + kQueryGroup);
    require(plan_prefill_group(index, cfg, dq.p + 3 * width, anchor, anchor, anchor + kQueryGroup,
                heads, heads, 65536, reinterpret_cast<int*>(compact.p),
                reinterpret_cast<GroupRoute*>(routing.p), reinterpret_cast<int*>(scratch.p),
                group_workspace_words(terminus, heads), nullptr), "construct diffuse long-prompt support");
    check(hipMemcpy(&route, routing.p, sizeof(route), hipMemcpyDeviceToHost));
    std::vector<int> long_flat((route.keys + kBlockSize - 1) / kBlockSize);
    check(hipMemcpy(long_flat.data(), compact.p, long_flat.size() * sizeof(int), hipMemcpyDeviceToHost));
    require(long_flat == nominal, "insufficient prototype mass keeps the nominal support intact");

    PromptFrontier frontier;
    frontier.admit(anchor, terminus, 8192);
    for (int p : {anchor, anchor + 23, anchor + 64})
        require(frontier.terminus(p, p + 19) == terminus, "each in-request partial read shares the terminus");
    require(sparse_prompt_end(terminus - 140, terminus - 115, frontier.terminus(terminus - 140, terminus - 115), 128)
                == terminus - 128, "only the true protected suffix is dense across a short read");
    require(frontier.terminus(terminus, terminus + 1) == terminus + 1,
            "decode after admission uses its own extent");
    frontier.admit(terminus - 9, terminus + 511, 8192);
    require(frontier.terminus(terminus - 9, terminus + 7) == terminus + 511 &&
            frontier.terminus(anchor, anchor + 64) == anchor + 64,
            "resumed continuation replaces the previous admission without granting authority over earlier rows");
    frontier.reset();
    require(frontier.terminus(terminus - 9, terminus + 7) == terminus + 7,
            "restore/copy/reset clear the absolute end before the next admission");
}
void check_decode_gap() {
    constexpr int heads = 2, dim = 256, width = heads * dim;
    constexpr int prompt = 2027, continuation = 2117, end = 2304, batch = 43;
    constexpr int rewind = 2101;
    std::vector<float> fresh(size_t(end) * width), decoded(fresh.size());
    std::vector<int8_t> codes(fresh.size());
    std::vector<uint16_t> scales(fresh.size() / 32);
    for (size_t g = 0; g < scales.size(); ++g) {
        const int exponent = int(g % 5);
        scales[g] = uint16_t(0x2000 + exponent * 0x400); // 2^(-7 + exponent)
        for (size_t d = 0; d < 32; ++d) {
            const size_t i = g * 32 + d;
            codes[i] = d == 0 ? 127 : int8_t(int((g * 23 + d * 59 + g / 73) % 253) - 126);
            decoded[i] = std::ldexp(float(codes[i]), exponent - 7);
            // Exactly representable Q8 scale, with a quarter-step residual
            // on other lanes. Q8_0(a_max / 127) maps these inputs to codes[i].
            fresh[i] = decoded[i] + (d == 0 ? 0.f : std::ldexp(1.f, exponent - 9));
        }
    }
    Device dfresh(fresh.size()), ddecoded(decoded.size()), scratch(size_t(batch) * width);
    Device dc((codes.size() + 3) / 4), ds((scales.size() + 1) / 2);
    check(hipMemcpy(dfresh.p, fresh.data(), fresh.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(ddecoded.p, decoded.data(), decoded.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dc.p, codes.data(), codes.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(ds.p, scales.data(), scales.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    auto append = [&](LayerIndex& idx, const float* keys, int from, int to) {
        update_index_f32(idx, keys + size_t(from) * width, from, to - from, heads, dim, nullptr);
    };
    auto catch_up = [&](LayerIndex& idx, int pos, bool resident) {
        catch_up_index(idx, pos, end, batch, heads, dim, nullptr, [&](int first, int rows) {
            if (!resident) return dfresh.p + size_t(first) * width;
            gather_q8_keys(reinterpret_cast<const int8_t*>(dc.p),
                           reinterpret_cast<const uint16_t*>(ds.p), scratch.p, first, rows, heads, nullptr);
            return scratch.p;
        });
    };
    auto prototypes = [&](const LayerIndex& idx) {
        const size_t bytes = size_t(end / kSubBlockSize) * heads * kPrototypeBytes;
        std::vector<uint8_t> result(bytes);
        check(hipMemcpy(result.data(), idx.d_sub_means, bytes, hipMemcpyDeviceToHost));
        return result;
    };
    LayerIndex original, delayed_fp32, eager, deferred;
    for (LayerIndex* idx : {&original, &delayed_fp32, &eager, &deferred}) {
        idx->ensure_capacity(end, heads);
        append(*idx, dfresh.p, 0, prompt);
    }
    for (int p = prompt; p < continuation; ++p) {
        append(original, dfresh.p, p, p + 1);
        append(eager, ddecoded.p, p, p + 1);
    }
    catch_up(delayed_fp32, continuation, false);
    catch_up(deferred, continuation, true);
    for (LayerIndex* idx : {&original, &delayed_fp32, &eager, &deferred})
        append(*idx, dfresh.p, continuation, end);
    const auto expected = prototypes(original);
    require(expected == prototypes(delayed_fp32), "deferred append must preserve the order of the original FP32 sums");
    const auto resident = prototypes(deferred);
    require(expected != resident, "lossy resident catch-up must not be mistaken for original-FP32 parity");
    require(prototypes(eager) == resident, "resident catch-up must match eager append of resident keys bit for bit");

    // Rewind into a completed sub-block, then replace the old continuation.
    // The clipped sub-block's retained rows are cache-decoded as in production.
    append(eager, ddecoded.p, rewind - rewind % kSubBlockSize, rewind);
    catch_up(deferred, rewind, true);
    append(eager, ddecoded.p, rewind, end);
    append(deferred, ddecoded.p, rewind, end);
    require(prototypes(eager) == prototypes(deferred), "rewind must not retain old completed or partial prototypes");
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
    require(sparse_prompt_end(anchor, anchor + 135, anchor + 135, cfg.protected_tail) == sparse_end &&
            sparse_prompt_end(anchor, anchor + 127, anchor + 127, cfg.protected_tail) == anchor,
            "protected suffix boundary");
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
    const size_t bytes = incremental.allocated_bytes();
    require(incremental.cap_blocks > 0, "index capacity is allocated");
    const size_t per_block_head = (bytes - active_bytes) /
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

    // The planner must capture without a D2H copy or sync; replay must read
    // the current device queries and replace sparse support with dense fallback.
    const auto words = plan_workspace_words(end, heads);
    Device work(words);
    DevicePlan plan;
    require(!plan_prefill_rows_f32(idx, cfg, dq.p, q_start, anchor, end, heads, kv, dim,
            end + cfg.protected_tail - 1, reinterpret_cast<int*>(work.p), words, plan, nullptr),
            "a sparse tile must not overlap the protected prompt suffix");
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    require(plan_prefill_rows_f32(idx, cfg, dq.p, q_start, anchor, end, heads, kv, dim,
            end + cfg.protected_tail, reinterpret_cast<int*>(work.p), words, plan, stream), "record plan");
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    const float finite = 10.f;
    int rows = 0;
    check(hipMemcpyAsync(dq.p, &finite, sizeof(finite), hipMemcpyHostToDevice, stream));
    check(hipGraphLaunch(exec, stream));
    check(hipStreamSynchronize(stream));
    check(hipMemcpy(&rows, plan.count, sizeof(rows), hipMemcpyDeviceToHost));
    require(rows == plan.sparse_rows && rows < end, "recorded finite query selects its exact sparse budget");
    check(hipMemcpyAsync(dq.p, queries.data(), sizeof(float), hipMemcpyHostToDevice, stream));
    check(hipGraphLaunch(exec, stream));
    check(hipStreamSynchronize(stream));
    check(hipMemcpy(&rows, plan.count, sizeof(rows), hipMemcpyDeviceToHost));
    require(rows == end, "recorded non-finite query restores the dense prefix");
    check(hipGraphExecDestroy(exec));
    check(hipGraphDestroy(graph));
    check(hipStreamDestroy(stream));
}
}
int main() {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) { std::fprintf(stderr, "no HIP device\n"); return 1; }
    run();
    check_chunked_reuse();
    check_grouped_terminus();
    check_decode_gap();
    std::puts("bfla v5 causal index tests passed");
}
