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

void check_group_alignment_cct() {
    enum class WsAlign { aligned, odd_int };
    enum class QHist { same_anchor, prior1, slice_offset64 };
    enum class Regime { short_ok, short_fail_tail, long_conc, long_flat1 };
    enum class Fault { clean, drift_63_64, drift_nan_r1, anchor_nan };
    struct Case {
        const char* name;
        WsAlign ws_align;
        int anchor;
        int n;
        QHist q_hist;
        int heads;
        int kv_heads;
        Regime regime;
        Fault fault;
        bool expect_ok;
        bool expect_sparse;
        bool expect_tight;
        uint64_t expect_dense_lo;
        uint64_t expect_dense_hi;
        int expect_runs;
    };

    // Ordered N=6 Constrained Combinatorial Testing matrix (error-prone alignment/corner combos first).
    const Case cases[] = {
        // 1. Odd int* workspace (4B aligned, non-8B) + unaligned anchor % 64 == 48 + GQA 16:2 + drift across bit 63/64.
        {"odd_ws_m48_gqa16_drift63_64", WsAlign::odd_int, 4144, 128, QHist::same_anchor, 16, 2,
         Regime::short_ok, Fault::drift_63_64, true, true, false, 1ull << 63, (1ull << 0) | (1ull << 63), 4},
        // 2. Odd int* workspace + heads=1 + odd blocks (65) + long adaptive contraction.
        {"odd_ws_h1_oddblocks_long_conc", WsAlign::odd_int, 4096, 64, QHist::same_anchor, 1, 1,
         Regime::long_conc, Fault::clean, true, true, true, 0ull, 0ull, 1},
        // 3. Odd int* workspace + drift on r=1 with NaN + slice offset (query_pos = anchor - 64).
        {"odd_ws_slice64_nan_r1", WsAlign::odd_int, 4112, 65, QHist::slice_offset64, 16, 2,
         Regime::short_ok, Fault::drift_nan_r1, true, true, false, 1ull << 1, 0ull, 3},
        // 4. Unaligned anchor % 64 == 16 + n=65 + prior(rows=1) + long_conc across 65536-64+1 boundary.
        {"m16_n65_prior1_long_conc", WsAlign::aligned, 4112, 65, QHist::prior1, 16, 2,
         Regime::long_conc, Fault::clean, true, true, true, 0ull, 0ull, 1},
        // 5. Long prompt with 1 flat head (head = heads - 1) must abort adaptive tightening and keep nominal.
        {"m48_n128_gqa16_long_flat1", WsAlign::aligned, 4144, 128, QHist::same_anchor, 16, 2,
         Regime::long_flat1, Fault::clean, true, true, false, 0ull, 0ull, 1},
        // 6. Degenerate group n=1 (consumers == 0) + anchor % 64 == 32 + odd head=1.
        {"m32_n1_h1_consumers0", WsAlign::aligned, 4128, 1, QHist::same_anchor, 1, 1,
         Regime::short_ok, Fault::clean, true, true, false, 0ull, 0ull, 1},
        // 7. Anchor NaN + pre-poisoned stale GroupRoute must fall back dense and zero dense_rows.
        {"m0_n128_anchor_nan_stale_route", WsAlign::aligned, 4096, 128, QHist::same_anchor, 16, 2,
         Regime::short_ok, Fault::anchor_nan, true, false, false, 0ull, 0ull, 1},
        // 8. Protected tail boundary violation (prompt_end = end + protected_tail - 1) must fail closed.
        {"m16_tail_overlap_reject", WsAlign::aligned, 4112, 64, QHist::same_anchor, 16, 2,
         Regime::short_fail_tail, Fault::clean, false, false, false, 0ull, 0ull, 0},
        // 9. Slice offset (query_pos = anchor - 64) + n=128 + drift across bit 63/64.
        {"slice64_m0_n128_drift63_64", WsAlign::aligned, 4096, 128, QHist::slice_offset64, 16, 2,
         Regime::short_ok, Fault::drift_63_64, true, true, false, 1ull << 63, (1ull << 0) | (1ull << 63), 4},
        // 10. Baseline aligned symmetric heads=2, kv=2, clean.
        {"sym2_m0_n128_clean", WsAlign::aligned, 4096, 128, QHist::same_anchor, 2, 2,
         Regime::short_ok, Fault::clean, true, true, false, 0ull, 0ull, 1},
    };

    constexpr int dim = 256, needle_a = 10, needle_b = 20, canary_words = 16;
    constexpr uint32_t kCanary = 0x5a5a5a5au;
    for (const auto& tc : cases) {
        const int anchor = tc.anchor, end = anchor + tc.n, heads = tc.heads, kv = tc.kv_heads;
        const int width = kv * dim, qwidth = heads * dim;
        const int query_pos = tc.q_hist == QHist::slice_offset64 ? anchor - 64 :
                              tc.q_hist == QHist::prior1 ? anchor - 1 : anchor;
        const int prior_rows = tc.q_hist == QHist::prior1 ? 1 : 0;
        const int q_total = (end - query_pos) + prior_rows;

        Config cfg;
        cfg.enabled = true;
        cfg.ratio = 0.25f;
        cfg.min_keys = 256;
        cfg.sink_blocks = 2;
        cfg.recent_blocks = 2;
        cfg.protected_tail = 128;
        const int prompt_end = tc.regime == Regime::short_fail_tail ? end + cfg.protected_tail - 1 :
                               (tc.regime == Regime::long_conc || tc.regime == Regime::long_flat1) ? 65536 - kBlockSize + 1 :
                               end + cfg.protected_tail;

        std::vector<float> keys(size_t(end) * width, 0.f);
        for (int t = needle_a * kBlockSize; t < (needle_a + 1) * kBlockSize; ++t)
            for (int kh = 0; kh < kv; ++kh) keys[size_t(t) * width + size_t(kh) * dim + 0] = 4.f;
        for (int t = needle_b * kBlockSize; t < (needle_b + 1) * kBlockSize; ++t)
            for (int kh = 0; kh < kv; ++kh) keys[size_t(t) * width + size_t(kh) * dim + 1] = 4.f;

        std::vector<float> queries(size_t(q_total) * qwidth, 0.f);
        auto set_q = [&](int buf_row, int h, int d, float v) {
            queries[size_t(buf_row) * qwidth + size_t(h) * dim + d] = v;
        };
        const int anchor_buf = anchor - query_pos + prior_rows;
        if (tc.q_hist == QHist::prior1) {
            for (int h = 0; h < heads; ++h) set_q(0, h, 0, 64.f);
        } else if (tc.q_hist == QHist::slice_offset64) {
            for (int h = 0; h < heads; ++h) set_q(anchor_buf - 2, h, 0, 64.f);
        } else {
            for (int h = 0; h < heads; ++h)
                if (!(tc.regime == Regime::long_flat1 && h == heads - 1)) set_q(anchor_buf, h, 0, 64.f);
        }
        for (int r = 1; r < tc.n; ++r) {
            const bool drift = (tc.fault == Fault::drift_63_64 && (r == 63 || r == 64 || r == tc.n - 1));
            for (int h = 0; h < heads; ++h) {
                if (tc.regime == Regime::long_flat1 && h == heads - 1) continue;
                set_q(anchor_buf + r, h, drift ? 1 : 0, 64.f);
            }
        }
        if (tc.fault == Fault::drift_nan_r1 && tc.n > 1)
            set_q(anchor_buf + 1, 0, 0, std::numeric_limits<float>::quiet_NaN());
        if (tc.fault == Fault::anchor_nan)
            set_q(anchor_buf, 0, 0, std::numeric_limits<float>::quiet_NaN());

        Device dk(keys.size()), dq(queries.size());
        check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));
        check(hipMemcpy(dq.p, queries.data(), queries.size() * sizeof(float), hipMemcpyHostToDevice));

        LayerIndex idx;
        idx.ensure_capacity(end, kv);
        update_index_f32(idx, dk.p, 0, end, kv, dim, nullptr);
        if (prior_rows > 0) idx.remember_queries(dq.p, query_pos, prior_rows, heads, nullptr);

        const size_t pw = group_plan_words(end);
        const size_t ww = group_workspace_words(end, heads);
        const size_t ws_off = tc.ws_align == WsAlign::odd_int ? 1 : 0;
        Device plan_buf(canary_words + pw + canary_words);
        Device work_buf(canary_words + ws_off + ww + canary_words);
        std::vector<uint32_t> plan_init(canary_words + pw + canary_words, kCanary);
        std::vector<uint32_t> work_init(canary_words + ws_off + ww + canary_words, kCanary);
        check(hipMemcpy(plan_buf.p, plan_init.data(), plan_init.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        check(hipMemcpy(work_buf.p, work_init.data(), work_init.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

        Device routing((sizeof(GroupRoute) + sizeof(float) - 1) / sizeof(float));
        GroupRoute stale{{0xffffffffffffffffull, 0xffffffffffffffffull}, 12345};
        check(hipMemcpy(routing.p, &stale, sizeof(stale), hipMemcpyHostToDevice));

        const float* cur_q = dq.p + size_t(prior_rows) * qwidth;
        int* plan_ptr = reinterpret_cast<int*>(plan_buf.p) + canary_words;
        int* work_ptr = reinterpret_cast<int*>(work_buf.p) + canary_words + ws_off;
        const bool ok = plan_prefill_group(idx, cfg, cur_q, query_pos, anchor, end, heads, kv,
            prompt_end, plan_ptr, reinterpret_cast<GroupRoute*>(routing.p), work_ptr, ww, nullptr);
        require(ok == tc.expect_ok, tc.name);
        if (!ok) continue;

        GroupRoute route{};
        check(hipMemcpy(&route, routing.p, sizeof(route), hipMemcpyDeviceToHost));
        std::vector<uint32_t> plan_host(plan_init.size()), work_host(work_init.size());
        check(hipMemcpy(plan_host.data(), plan_buf.p, plan_host.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
        check(hipMemcpy(work_host.data(), work_buf.p, work_host.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for (int c = 0; c < canary_words; ++c) {
            require(plan_host[c] == kCanary && plan_host[canary_words + pw + c] == kCanary, tc.name);
            require(work_host[c] == kCanary && work_host[canary_words + ws_off + ww + c] == kCanary, tc.name);
        }
        if (ws_off) require(work_host[canary_words] == kCanary, tc.name);

        const int blocks = int(pw);
        const int budget = std::min(anchor, std::max(cfg.min_keys,
            std::min(kMaxKeys, int(std::ceil(double(cfg.ratio) * anchor)))));
        const int prefix = anchor / kBlockSize;
        const int sink = std::min(cfg.sink_blocks, blocks);
        const int recent = std::max(sink, prefix - cfg.recent_blocks);
        const int nominal_blocks = std::max(sink + blocks - recent, (budget + kBlockSize - 1) / kBlockSize);
        const int tight_blocks = std::max(std::min(nominal_blocks, (cfg.min_keys + kBlockSize - 1) / kBlockSize),
            nominal_blocks * 3 / 4);
        const int expected_keep_blocks = tc.expect_tight ? tight_blocks : nominal_blocks;
        const int expected_keys = tc.expect_sparse ?
            expected_keep_blocks * kBlockSize - (blocks * kBlockSize - end) : end;
        require(route.keys == expected_keys, tc.name);
        require(route.dense_rows[0] == tc.expect_dense_lo && route.dense_rows[1] == tc.expect_dense_hi, tc.name);

        const int kept_blocks = (route.keys + kBlockSize - 1) / kBlockSize;
        std::vector<int> ids(size_t(kept_blocks), -1);
        check(hipMemcpy(ids.data(), plan_ptr, size_t(kept_blocks) * sizeof(int), hipMemcpyDeviceToHost));
        require(std::is_sorted(ids.begin(), ids.end()) &&
                std::adjacent_find(ids.begin(), ids.end()) == ids.end(), tc.name);
        if (tc.expect_sparse) {
            require(kept_blocks == expected_keep_blocks, tc.name);
            require(ids.back() == blocks - 1 && std::binary_search(ids.begin(), ids.end(), needle_a), tc.name);
        } else {
            require(kept_blocks == blocks && ids.front() == 0 && ids.back() == blocks - 1, tc.name);
        }

        int runs = 0, covered = 0;
        attend_group_runs(route, plan_ptr, anchor, end, [&](int at, int rows, const GroupPlan* gp) {
            require(at == anchor + covered && rows > 0 && at + rows <= end, tc.name);
            if (!tc.expect_sparse) require(gp == nullptr, tc.name);
            else {
                const bool expect_dense = route.dense(at - anchor);
                require((gp == nullptr) == expect_dense, tc.name);
                if (gp) require(gp->blocks == plan_ptr && gp->keys == route.keys, tc.name);
            }
            covered += rows;
            ++runs;
        });
        require(covered == tc.n && runs == tc.expect_runs, tc.name);
    }
}

void check_rows_planner_cct() {
    enum class Align { aligned, odd_int };
    enum class Tail { off, cont_clean, cont_rebuilt_after_rewind };
    enum class Fault { clean, prior_nan, after_chunk_nan, anchor_nan };
    struct Case {
        const char* name;
        Align align;
        int anchor;
        int chunk_rows;
        Tail tail;
        Fault fault;
        bool expect_ok;
        bool expect_dense_fallback;
    };
    const Case cases[] = {
        {"odd_ws_cont_tail_short7_clean", Align::odd_int, 2048, 7, Tail::cont_clean, Fault::clean, true, false},
        {"odd_ws_rewind_remember_clean", Align::odd_int, 2048, 16, Tail::cont_rebuilt_after_rewind, Fault::clean, true, false},
        {"aligned_cont_prior_nan_fallback", Align::aligned, 2048, 16, Tail::cont_clean, Fault::prior_nan, true, true},
        {"aligned_future_nan_ignored", Align::aligned, 2048, 12, Tail::off, Fault::after_chunk_nan, true, false},
        {"aligned_anchor_nan_fallback", Align::aligned, 2048, 16, Tail::off, Fault::anchor_nan, true, true},
        {"odd_ws_unaligned_anchor_reject", Align::odd_int, 2052, 12, Tail::off, Fault::clean, false, false},
        {"aligned_below_min_keys_reject", Align::aligned, 1920, 16, Tail::off, Fault::clean, false, false},
    };
    constexpr int heads = 16, kv = 2, dim = 256, canary_words = 8;
    constexpr uint32_t kCanary = 0xa5a5a5a5u;
    for (const auto& tc : cases) {
        const int end = tc.anchor + tc.chunk_rows;
        const int width = kv * dim, qwidth = heads * dim;
        Config cfg;
        cfg.enabled = true;
        cfg.min_keys = 2048;
        cfg.ratio = 0.25f;
        cfg.sink_blocks = 2;
        cfg.recent_blocks = 2;
        cfg.protected_tail = 128;

        std::vector<float> keys(size_t(end) * width, 0.f);
        for (int t = 10 * kBlockSize; t < 11 * kBlockSize; ++t)
            for (int kh = 0; kh < kv; ++kh) keys[size_t(t) * width + size_t(kh) * dim] = 4.f;
        Device dk(keys.size());
        check(hipMemcpy(dk.p, keys.data(), keys.size() * sizeof(float), hipMemcpyHostToDevice));

        LayerIndex idx;
        idx.ensure_capacity(end, kv);
        update_index_f32(idx, dk.p, 0, end, kv, dim, nullptr);

        std::vector<float> prior_q(size_t(3) * qwidth, 0.f), cur_q(size_t(tc.chunk_rows + 1) * qwidth, 0.f);
        for (int h = 0; h < heads; ++h) {
            for (int r = 0; r < 3; ++r) prior_q[size_t(r) * qwidth + size_t(h) * dim] = 16.f;
            cur_q[size_t(h) * dim] = 16.f;
        }
        if (tc.fault == Fault::prior_nan) prior_q[0] = std::numeric_limits<float>::quiet_NaN();
        if (tc.fault == Fault::anchor_nan) cur_q[0] = std::numeric_limits<float>::quiet_NaN();
        if (tc.fault == Fault::after_chunk_nan)
            cur_q[size_t(tc.chunk_rows) * qwidth] = std::numeric_limits<float>::quiet_NaN();
        Device dprior(prior_q.size()), dcur(cur_q.size());
        check(hipMemcpy(dprior.p, prior_q.data(), prior_q.size() * sizeof(float), hipMemcpyHostToDevice));
        check(hipMemcpy(dcur.p, cur_q.data(), cur_q.size() * sizeof(float), hipMemcpyHostToDevice));

        if (tc.tail != Tail::off) {
            idx.remember_queries(dprior.p, tc.anchor, 3, heads, nullptr);
            if (tc.tail == Tail::cont_rebuilt_after_rewind) {
                idx.invalidate_from(tc.anchor - 17);
                require(idx.query_tail_end == -1, tc.name);
                update_index_f32(idx, dk.p + size_t(idx.indexed_rows) * width,
                                 idx.indexed_rows, end - idx.indexed_rows, kv, dim, nullptr);
                idx.remember_queries(dprior.p, tc.anchor, 3, heads, nullptr);
            }
        }
        const size_t ww = plan_workspace_words(end, heads);
        const size_t off = tc.align == Align::odd_int ? 1 : 0;
        Device ws(canary_words + off + ww + canary_words);
        std::vector<uint32_t> ws_init(canary_words + off + ww + canary_words, kCanary);
        check(hipMemcpy(ws.p, ws_init.data(), ws_init.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        int* ws_ptr = reinterpret_cast<int*>(ws.p) + canary_words + off;
        DevicePlan plan{};
        const bool ok = plan_prefill_rows_f32(idx, cfg, dcur.p, tc.anchor, tc.anchor, end,
            heads, kv, dim, end + cfg.protected_tail, ws_ptr, ww, plan, nullptr, tc.tail != Tail::off);
        require(ok == tc.expect_ok, tc.name);
        if (!ok) continue;

        std::vector<uint32_t> ws_host(ws_init.size());
        check(hipMemcpy(ws_host.data(), ws.p, ws_host.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for (int c = 0; c < canary_words; ++c)
            require(ws_host[c] == kCanary && ws_host[canary_words + off + ww + c] == kCanary, tc.name);
        if (off) require(ws_host[canary_words] == kCanary, tc.name);

        int rows = 0;
        check(hipMemcpy(&rows, plan.count, sizeof(rows), hipMemcpyDeviceToHost));
        require((rows == end) == tc.expect_dense_fallback, tc.name);
        if (!tc.expect_dense_fallback) require(rows == plan.sparse_rows && rows < end, tc.name);
    }
}
}
int main() {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) { std::fprintf(stderr, "no HIP device\n"); return 1; }
    run();
    check_chunked_reuse();
    check_grouped_terminus();
    check_decode_gap();
    check_group_alignment_cct();
    check_rows_planner_cct();
    std::puts("bfla v5 causal index tests passed");
}
