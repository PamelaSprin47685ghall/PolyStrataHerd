#include "decode.hpp"
#include "policy.hpp"

#include "qwen35.hpp"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result" // Pinned upstream HIP error helper.
#include "runtime.hpp"
#pragma GCC diagnostic pop
#include <leapquant/gdn_leap_gpu.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Optional sibling features remain independently selectable. These entry points
// report whether their corresponding seams are live, not just linked.
namespace herd::hachi {
void prepare_batch_step(strata::poly::Engine&, const int*, int, const int32_t*) __attribute__((weak));
void prepare_batch_step_v2(strata::poly::Engine&, const int*, int, uint32_t) __attribute__((weak));
bool multi_draft_active_v2(const strata::poly::Engine&) __attribute__((weak));
bool plan_batch_graph(strata::poly::Engine&, const strata::poly::Engine::Row*, int, int,
                      std::vector<int>&) __attribute__((weak));
void clear_batch_graph() __attribute__((weak));
}
namespace herd::leapquant {
bool batch_verifier_live() __attribute__((weak));
std::size_t leap_gdn_verify_bytes(int, int, int) __attribute__((weak));
std::size_t leap_gdn_verify_bytes_v2(int, int, int) __attribute__((weak));
void prepare_batch_verifier_v2(strata::poly::Qwen35&, VerifyBatch*, VerifyBatch*, const int*, int, uint32_t) __attribute__((weak));
void settle_batch_verifier_v2(strata::poly::Qwen35&, const int*, int, uint32_t, uint32_t) __attribute__((weak));
void settle_batch_verifier(strata::poly::Qwen35&, const int*, int, unsigned, unsigned) __attribute__((weak));
void prepare_batch_verifier(strata::poly::Qwen35&, VerifyBatch*, VerifyBatch*, const int*, int,
                            unsigned) __attribute__((weak));
void clear_batch_verifier() __attribute__((weak));
}

namespace herd::batch_copy {
using namespace strata::poly;
using herd::leapquant::VerifyBatch;

bool lean_decode(const Engine& e) {
    return e.opt_.batch > 0 && e.opt_.batch <= VerifyBatch::kMax && !e.draft_ && !e.block_guess_ &&
        !e.split_ && !e.opt_.kv_resident && !e.opt_.dump && e.opt_.prompt_batch >= e.opt_.batch &&
        dynamic_cast<const Qwen35*>(&e) &&
        leapquant::batch_verifier_live && leapquant::batch_verifier_live();
}

bool multi_decode(const Engine& e) {
    return multi_draft_enabled(e.opt_.batch,
        hachi::prepare_batch_step_v2 && hachi::multi_draft_active_v2,
        hachi::multi_draft_active_v2 && hachi::multi_draft_active_v2(e),
        leapquant::leap_gdn_verify_bytes_v2 && leapquant::prepare_batch_verifier_v2 &&
            leapquant::settle_batch_verifier_v2 && leapquant::clear_batch_verifier,
        leapquant::batch_verifier_live && leapquant::batch_verifier_live());
}

int cohort_capacity(const Engine& e) {
    // The pinned engine sizes GPU MoE scratch via card_rows(), not step_rows_alone().
    return draft_row_capacity(e.opt_.batch, e.rows_, e.step_rows_alone(),
                              e.card_rows() / std::max(e.n_used_, 1), multi_decode(e));
}

std::size_t verifier_bytes(const Engine& e) {
    const auto& q = static_cast<const Qwen35&>(e);
    if (multi_decode(e)) return leapquant::leap_gdn_verify_bytes_v2(q.n_gdn_, q.v_heads_, q.conv_dim_);
    return q.n_gdn_ * leapquant::leap_gdn_verify_bytes(e.opt_.batch, q.v_heads_, q.conv_dim_);
}

std::size_t verifier_positions(const Engine& e) {
    return 2 * size_t(std::max(e.opt_.window, cohort_capacity(e)));
}

namespace {
thread_local const Engine* active_cohort = nullptr;
constexpr int max_rows = 2 * VerifyBatch::kMax;

int64_t slot_position(const Engine& e, int s) {
    return s == e.bound_ ? e.pos_ : e.seqs_[s].pos;
}

void advance(Engine& e, int slot, int rows) {
    if (slot == e.bound_) {
        e.pos_ += rows;
        e.ahead_pos_ = -1;
    } else {
        e.seqs_[slot].pos += rows;
        e.seqs_[slot].ahead_pos = -1;
    }
    e.stats_.tokens += rows;
}
}

bool in_cohort(const Engine& e) { return active_cohort == &e; }

// Single-card Qwen35 step, with true causal rows and no MTP output or state copies.
// Native non-copy and non-Leap callers still own their regular Engine::step ABI.
void cohort_step(Engine& e, const int* seqs, const int32_t* tokens,
                 int n, const int32_t* guesses, const int* counts, bool picks) {
    if (!e.all_cached())
        throw std::runtime_error("batch verifier needs live GPU residency for all experts");
    const int home = e.bound();
    struct Restore { Engine& e; int slot; ~Restore() { e.hold(slot); } } restore{e, home};
    e.end_read();
    std::array<Engine::Row, max_rows> rows;
    std::array<int32_t, max_rows> feed;
    int r = 0;
    unsigned offers = 0, packed = 0;
    const bool multi = multi_decode(e);
    const int row_capacity = cohort_capacity(e);
    for (int i = 0; i < n; ++i) {
        const int offered = counts ? counts[i] : 0;
        offers |= unsigned(offered != 0) << i;
        packed |= unsigned(offered) << (2 * i);
        const int m = 1 + offered;
        if (offered < 0 || offered > (multi ? 3 : 1) || r + m > row_capacity)
            throw std::runtime_error("batch verifier row capacity exceeded");
        const int64_t pos = slot_position(e, seqs[i]);
        if (pos + m > e.max_context())
            throw std::runtime_error("the context is full");
        e.hold(seqs[i]);
        e.cover(pos + m);
        for (int j = 0; j < m; ++j) {
            rows[r] = {seqs[i], pos + j, nullptr};
            feed[r++] = j ? guesses[3 * i + j - 1] : tokens[i];
        }
    }
    e.hold(home);
    if (multi) hachi::prepare_batch_step_v2(e, seqs, n, packed);
    else if (hachi::prepare_batch_step) {
        std::array<int32_t, VerifyBatch::kMax> first;
        for (int i = 0; i < n; ++i) first[i] = counts && counts[i] ? guesses[3 * i] : -1;
        hachi::prepare_batch_step(e, seqs, n, counts ? first.data() : nullptr);
    }
    ++e.step_no_;
    struct Scope {
        Engine& e;
        ~Scope() {
            if (hachi::clear_batch_graph) hachi::clear_batch_graph();
            if (leapquant::clear_batch_verifier) leapquant::clear_batch_verifier();
            active_cohort = nullptr; e.in_step_ = false; e.rows_of_ = nullptr; e.tok_ = nullptr;
        }
    } scope{e};
    active_cohort = &e;
    e.in_step_ = true;
    e.graph_room();
    if (!e.all_cached() || !e.card_moe(r))
        throw std::runtime_error("batch verifier cannot route all rows on the GPU");
    e.picks_ = picks;
    e.windowed_ = false;
    e.snap_bits_ = 0;
    e.moe_left_ = false;
    e.moe_left_scale_ = nullptr;
    e.reset_call();
    const bool graphs = e.opt_.graphs && !e.prompt_scratch_;
    // Graph lookup consumes the key synchronously and keeps its own map key.
    // Retain capacity on this serving thread rather than allocating per step.
    thread_local std::vector<int> key;
    key.clear();
    if (graphs) {
        key.reserve(3 + 5 * size_t(e.hi_ - e.lo_));
        key.push_back(-r);
        key.push_back(int(picks));
    }
    const bool reusable = graphs && leapquant::prepare_batch_verifier && hachi::plan_batch_graph &&
        hachi::plan_batch_graph(e, rows.data(), r, n, key);
    if (graphs && !reusable) {
        key.resize(2);
        key.push_back(-1); // Distinguish legacy capture from a parameterized launch.
        key.reserve(3 + size_t(r) * (e.hi_ - e.lo_ + 1));
    }
    if (multi || reusable) {
        const auto offset = verifier_positions(e);
        auto* host = reinterpret_cast<VerifyBatch*>(e.h_at_ + offset);
        auto* device = reinterpret_cast<VerifyBatch*>(e.at_ + offset);
        if (multi) leapquant::prepare_batch_verifier_v2(static_cast<Qwen35&>(e), host, device, seqs, n, packed);
        else leapquant::prepare_batch_verifier(static_cast<Qwen35&>(e), host, device, seqs, n, offers);
    }
    const size_t width = e.n_embd_;
    const float scale = e.embed_scale();
    for (int i = 0; i < r; ++i) {
        const auto& row = rows[i];
        const int64_t at = row.pos;
        e.hold(row.seq);
        float* dst = e.h_r_ + i * width;
        if (!e.input(feed[i], at, dst) && scale != 1.f)
            for (size_t j = 0; j < width; ++j) dst[j] *= scale;
        e.h_at_[2 * i] = at;
        e.h_at_[2 * i + 1] = e.turn(at);
        if (graphs && !reusable) {
            key.push_back(row.seq);
            // head_key consults the bound slot's VMM coverage and seal state.
            const auto saved_pos = e.pos_;
            e.pos_ = at;
            for (int il = e.lo_; il < e.hi_; ++il) key.push_back(e.head_key(il, 1));
            e.pos_ = saved_pos;
        }
    }
    e.hold(home);
    e.tok_ = feed.data();
    copy2(e.h_r_, e.r_, r * int(width), e.h_at_, e.at_,
          r * 2 * int(sizeof(long long) / 4), e.st_);

    const auto work = [&] {
        for (int il = e.lo_; il < e.hi_; il = e.next_layer(il)) {
            auto& layer = e.layers_[il];
            e.rows_of_ = rows.data();
            e.n_rows_of_ = r;
            e.layer_head(layer, il, r);
            if (layer.moe) {
                e.moe_shared(layer, il, r);
                if (!e.moe_card(layer, il, r))
                    throw std::runtime_error("batch verifier found a layer without GPU expert kernels");
                e.layer_tail(layer, il, r);
            }
            e.rows_of_ = nullptr;
        }
        e.output_rows(0, r, e.xn_);
        e.lin(e.output_, e.xn_, e.wlogits_, r);
        e.finish_logits(e.wlogits_, r);
        if (picks) {
            likeliest_rows(e.wlogits_, e.n_vocab_, r, e.d_picks_, e.st_);
            ck(cudaMemcpyAsync(e.h_picks_, e.d_picks_, r * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(e.st_)),
               "cohort picks");
        } else {
            ck(cudaMemcpyAsync(e.h_wlogits_, e.wlogits_, size_t(r) * e.n_vocab_ * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(e.st_)), "cohort logits");
        }
    };
    if (graphs) {
        if (!e.step_cap_) e.step_cap_ = 32;
        static const bool trace_graph = [] {
            const char* v = std::getenv("HERD_BATCH_COPY_GRAPH_TRACE");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (trace_graph) {
            const auto prior = e.step_passes_.find(key);
            const bool hit = prior != e.step_passes_.end() && prior->second;
            const auto size = e.step_used_.size();
            const auto dropped = e.step_dropped_;
            const auto start = std::chrono::steady_clock::now();
            const bool replay = e.step_replay(e.step_passes_, key, work);
            const double us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count();
            const auto after = e.step_used_.size();
            std::string components;
            for (int part : key) {
                components += ',';
                components += std::to_string(part);
            }
            std::fprintf(stderr, "[herd-batch-graph] step=%llu active=%d offers=%02x %s us=%.3f cache=%zu->%zu evicted=%llu key=%s\n",
                         static_cast<unsigned long long>(e.step_no_), n, offers,
                         !replay ? "fallback" : hit ? "hit" : "miss", us,
                         size, after, static_cast<unsigned long long>(e.step_dropped_ - dropped),
                         components.c_str() + 1);
        } else {
            e.step_replay(e.step_passes_, key, work);
        }
    } else {
        work();
    }
    ck(cudaStreamSynchronize(cs(e.st_)), "cohort step");
    e.stats_.gpu_experts += int64_t(r) * e.n_used_ * e.n_moe_;
    if (!guesses)
        for (int i = 0; i < n; ++i) advance(e, seqs[i], 1);
}

void cohort_keep(Engine& e, const int* seqs, const int32_t* /*guesses*/,
                 const int* counts, int n, const int* kept) {
    unsigned offers = 0, accepted = 0;
    if (multi_decode(e)) {
        for (int i = 0; i < n; ++i) {
            offers |= unsigned(counts[i]) << (2 * i);
            accepted |= unsigned(kept[i] - 1) << (2 * i);
        }
        leapquant::settle_batch_verifier_v2(static_cast<Qwen35&>(e), seqs, n, offers, accepted);
    } else {
        for (int i = 0; i < n; ++i) {
            if (counts[i]) offers |= 1u << i;
            if (kept[i] == 2) accepted |= 1u << i;
        }
        leapquant::settle_batch_verifier(static_cast<Qwen35&>(e), seqs, n, offers, accepted);
    }
    for (int i = 0; i < n; ++i) advance(e, seqs[i], kept[i]);
}

} // namespace herd::batch_copy
