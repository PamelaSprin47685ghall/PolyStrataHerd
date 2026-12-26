// LeapQuant V4/V5: compact-stride GDN state for the pinned Qwen35 engine.
// recurrent_floats sizes the sequence and snapshot arenas. The shared Qwen35
// cache seam binds their compact layer offsets at allocation and slot switch;
// GDN, block-pass reads, verifier and serialization all consume those offsets.
// With HERD_LEAP unset no Leap seams are installed.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "qwen35.hpp"  // Qwen35/Engine/Block, Row, seq_state, lin, lin_pair, kernels (SeqStates)
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#include "gdn_mma.hpp"
namespace strata::poly {
bool gdn_mma_step(float*, float*, float*, const float*, const float*, float*,
                  const float*, const float*, float*, int, int, int, int, float, void*, bool)
    __attribute__((weak));
}
#endif
#include "runtime.hpp" // fp(const Dev&)
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <herd_kv/qwen35_cache_binding.hpp>

#include <leapquant/gdn_leap_gpu.hpp>

namespace herd::batch_copy {
bool in_cohort(const strata::poly::Engine&) __attribute__((weak));
}
namespace herd::leapquant {
void preflight_qwen4_seams();
int install_qwen4_seams();
int install_qwen35_cache_seam();
}

namespace {

using strata::poly::Qwen35;

// ---- configuration (parsed once, fail-closed on a bad value in preflight) ---------

const herd::leapquant::Config& leap_cfg() {
    static const herd::leapquant::Config cfg = herd::leapquant::parse_config_from_env();
    return cfg;
}

bool prefill_compact_forced() {
    static const bool forced = [] {
        const char* value = std::getenv("HERD_LEAP_PREFILL_COMPACT");
        if (!value || !*value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") == 0) return true;
        std::fprintf(stderr, "leapquant-v3: invalid HERD_LEAP_PREFILL_COMPACT='%s' (expected 0 or 1)\n", value);
        std::abort();
    }();
    return forced;
}

void preflight() {
    (void)leap_cfg();
    (void)prefill_compact_forced();
    herd::leapquant::preflight_qwen4_seams();
}

bool trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("HERD_SEAM_TRACE");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

std::atomic<std::uint64_t> g_gdn_hits{0};
std::atomic<std::uint64_t> g_fused_anchor_hits{0};
std::atomic<std::uint64_t> g_rec_hits{0};
bool verifier_live = false;

void trace_gdn(int n, bool batched, bool fused_anchors = false);

std::size_t compact_layer_s_floats(const Qwen35* e) {
    return static_cast<std::size_t>(e->v_heads_) * herd::leapquant::kPackedHeadFloats;
}

// ---- Qwen35::recurrent_floats -----------------------------------------------------

std::size_t recurrent_floats_leap(const Qwen35* e) {
    if (!e->n_gdn_) return 0;
    if (e->s_dim_ != herd::leapquant::kHeadDim) {
        std::fprintf(stderr, "leapquant-v3: recurrent_floats unsupported s_dim_=%d (requires %d)\n",
                     e->s_dim_, herd::leapquant::kHeadDim);
        std::abort();
    }
    const std::size_t past_n = std::size_t(3) * static_cast<std::size_t>(e->conv_dim_);
    const std::size_t compact_s_n = compact_layer_s_floats(e);
    const std::size_t native_s_n = herd::qwen35_cache::native_gdn_floats(*e);
    const std::size_t compact_rec = static_cast<std::size_t>(e->n_gdn_) * (past_n + compact_s_n);
    const std::size_t native_rec = static_cast<std::size_t>(e->n_gdn_) * (past_n + native_s_n);
    const std::uint64_t hit = g_rec_hits.fetch_add(1, std::memory_order_relaxed) + 1;
    if (hit == 1) {
        const double saved_mib = double(native_rec - compact_rec) * 4.0 / (1024.0 * 1024.0);
        std::fprintf(stderr,
                     "[herd-leapquant] compact stride active: head=%zuB (vs %zuB) rec_floats=%zu (vs %zu) "
                     "saved_per_copy=%.2fMiB\n",
                     herd::leapquant::kPackedHeadBytes, herd::leapquant::kFp32HeadBytes,
                     compact_rec, native_rec, saved_mib);
    }
    return compact_rec;
}

// ---- the delta-rule step, swapped for the compact compressed kernel ---------------

void gdn_step_leap(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s,
                   const float* z, const float* o_norm, float* out, int dim, int n_head, int k_heads,
                   int rows, float norm_eps, void* stream, float* snap, std::size_t stride,
                   unsigned snaps) {
    herd::leapquant::leap_gdn_step(qkv, alpha, beta, dt, a, s, z, o_norm, out, dim, n_head, k_heads,
                                   rows, norm_eps, stream, snap, stride, snaps, leap_cfg());
}

// ---- Qwen35::gdn ------------------------------------------------------------------

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
std::size_t workspace_floats(const Qwen35& e) {
    if (!e.n_gdn_) return 0;
    const bool wy = e.rows_ >= strata::poly::kStageRows && !prefill_compact_forced();
    if (!wy && !e.block_guess_) return 0;
    return herd::qwen35_cache::native_gdn_floats(e) +
           (wy ? herd::leapquant::leap_gdn_prefill_workspace_bytes(e.v_heads_) / sizeof(float) : 0);
}
#endif

void* gdn_orig = nullptr;
#if !defined(STRATA_GPU_METAL)
using herd::leapquant::VerifyBatch;
thread_local const VerifyBatch* graph_verifier = nullptr;
thread_local int graph_slots = 0;
thread_local int chain_rows = 0;  // zero selects the legacy arena stride
#endif

void gdn_leap(Qwen35* e, Qwen35::Block& B, int n) {
    const auto& cfg = leap_cfg();
    e->lin_pair(B.wqkv, B.wz, e->xn_, e->proj_, e->z_, n, e->xq_);
    e->lin_pair(B.alpha, B.beta, e->xn_, e->alpha_, e->beta_, n, e->xq_);
#if !defined(STRATA_GPU_METAL)
    if (chain_rows) {
        if (n != chain_rows) {
            std::fprintf(stderr, "leapquant-v3: v2 plan has %d rows, forward has %d\n", chain_rows, n);
            std::abort();
        }
        using namespace herd::leapquant;
        const size_t layer = (B.past - e->state_) / (size_t(3) * e->conv_dim_ + compact_layer_s_floats(e));
        const size_t stride = leap_gdn_verify_bytes(VerifyBatch::kMax, e->v_heads_, e->conv_dim_) / sizeof(float);
        float* records = e->step_snap_ + stride * layer;
        if (n == graph_slots) {
            // Anchor-only rounds already have their own row/slot-count graph key.
            leap_gdn_verify_layer_device(graph_verifier + layer, graph_slots, records,
                e->proj_, strata::poly::fp(B.conv), e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt),
                strata::poly::fp(B.a), e->z_, strata::poly::fp(B.o_norm), e->gated_,
                e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, cfg);
        } else {
            auto* virtual_heads = reinterpret_cast<PackedHead*>(e->step_snap_ + stride * e->n_gdn_);
            leap_gdn_verify_layer_device_v2(graph_verifier + layer, graph_slots, records, virtual_heads,
                e->proj_, strata::poly::fp(B.conv), e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt),
                strata::poly::fp(B.a), e->z_, strata::poly::fp(B.o_norm), e->gated_,
                e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, cfg);
        }
        e->lin(B.wo, e->gated_, e->ao_, n);
        trace_gdn(n, true);
        return;
    }
    if (herd::batch_copy::in_cohort && herd::batch_copy::in_cohort(*e)) {
        if (graph_verifier) {
            const size_t layer = (B.past - e->state_) / (size_t(3) * e->conv_dim_ + compact_layer_s_floats(e));
            const size_t stride = herd::leapquant::leap_gdn_verify_bytes(e->opt_.batch, e->v_heads_, e->conv_dim_) / sizeof(float);
            herd::leapquant::leap_gdn_verify_layer_device(graph_verifier + layer, graph_slots,
                e->step_snap_ + stride * layer, e->proj_, strata::poly::fp(B.conv),
                e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt), strata::poly::fp(B.a), e->z_,
                strata::poly::fp(B.o_norm), e->gated_, e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, cfg);
            e->lin(B.wo, e->gated_, e->ao_, n);
            trace_gdn(n, true);
            return;
        }
        herd::leapquant::VerifyBatch batch{};
        for (int i = 0; i < n;) {
            const int seq = e->rows_of_[i].seq;
            const bool paired = i + 1 < n && e->rows_of_[i + 1].seq == seq;
            if (batch.n == VerifyBatch::kMax ||
                (paired && i + 2 < n && e->rows_of_[i + 2].seq == seq)) {
                std::fprintf(stderr, "leapquant-v3: cohort verifier requires at most eight slots and one draft per slot\n");
                std::abort();
            }
            batch.past[batch.n] = e->seq_state(seq, B.past);
            batch.state[batch.n] = e->seq_state(seq, B.s);
            if (paired) batch.offers |= 1u << batch.n;
            ++batch.n;
            i += 1 + paired;
        }
        const size_t stride = batch.offers ? herd::leapquant::leap_gdn_verify_bytes(
            e->opt_.batch, e->v_heads_, e->conv_dim_) / sizeof(float) : 0;
        float* workspace = batch.offers ? e->step_snap_ + stride * ((B.past - e->state_) /
            (size_t(3) * e->conv_dim_ + compact_layer_s_floats(e))) : nullptr;
        herd::leapquant::leap_gdn_verify_layer(batch, workspace, e->proj_, strata::poly::fp(B.conv),
            e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt), strata::poly::fp(B.a), e->z_,
            strata::poly::fp(B.o_norm), e->gated_, e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, cfg);
        e->lin(B.wo, e->gated_, e->ao_, n);
        trace_gdn(n, true);
        return;
    }
#if !defined(STRATA_USE_HIP)
    if (e->rows_of_ && n <= VerifyBatch::kMax && cfg.window == herd::leapquant::kMaxWindow &&
        std::adjacent_find(e->rows_of_, e->rows_of_ + n,
            [](const auto& a, const auto& b) { return a.seq == b.seq; }) == e->rows_of_ + n) {
        // Independent anchors need neither a draft record nor a dense state walk.
        // Reuse the verifier's fused conv/QK preparation and sliced readout.
        VerifyBatch batch{n};
        for (int i = 0; i < n; ++i) {
            const int seq = e->rows_of_[i].seq;
            batch.past[i] = e->seq_state(seq, B.past);
            batch.state[i] = e->seq_state(seq, B.s);
        }
        herd::leapquant::leap_gdn_verify_layer(batch, nullptr, e->proj_, strata::poly::fp(B.conv),
            e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt), strata::poly::fp(B.a), e->z_,
            strata::poly::fp(B.o_norm), e->gated_, e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, cfg);
        e->lin(B.wo, e->gated_, e->ao_, n);
        trace_gdn(n, true, true);
        return;
    }
#endif
    if (e->rows_of_ && n <= strata::poly::SeqStates::kMax) {
        static_assert(strata::poly::SeqStates::kMax == herd::leapquant::SeqBatch::kMax);
        strata::poly::SeqStates conv;
        herd::leapquant::SeqBatch delta;
        for (int i = 0; i < n;) {
            const int s = e->rows_of_[i].seq;
            const int m = i + 1 < n && e->rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = m == 2 ? e->rows_of_[i].snap : nullptr;
            const int at = conv.n++;
            conv.first[at] = delta.first[at] = i;
            conv.rows[at] = delta.rows[at] = m;
            conv.state[at] = e->seq_state(s, B.past);
            conv.snap[at] = snap ? snap + (B.past - e->state_) : nullptr;
            delta.state[at] = e->seq_state(s, B.s);
            delta.snap[at] = snap ? snap + (B.s - e->state_) : nullptr;
            i += m;
        }
        delta.n = conv.n;
        strata::poly::conv4_silu_seqs(e->proj_, conv, strata::poly::fp(B.conv), e->qkv_, e->conv_dim_, e->st_);
        herd::leapquant::leap_gdn_step_seqs(e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt),
                                            strata::poly::fp(B.a), delta, e->z_, strata::poly::fp(B.o_norm),
                                            e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_,
                                            e->st_, cfg);
        e->lin(B.wo, e->gated_, e->ao_, n);
        trace_gdn(n, true);
        return;
    }
#endif
    if (e->rows_of_) {
        for (int i = 0, m; i < n; i += m) {
            const int s = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = e->rows_of_[i].snap;
            const std::size_t c = (std::size_t) i * e->conv_dim_, h = (std::size_t) i * e->v_heads_,
                                d = (std::size_t) i * e->d_inner_;
            strata::poly::conv4_silu(e->proj_ + c, e->seq_state(s, B.past), strata::poly::fp(B.conv), e->qkv_ + c,
                                     e->conv_dim_, m, e->st_, snap ? snap + (B.past - e->state_) : nullptr,
                                     e->rec_n_, snap ? 1u : 0u);
            gdn_step_leap(e->qkv_ + c, e->alpha_ + h, e->beta_ + h, strata::poly::fp(B.dt), strata::poly::fp(B.a),
                          e->seq_state(s, B.s), e->z_ + d, strata::poly::fp(B.o_norm), e->gated_ + d, e->s_dim_,
                          e->v_heads_, e->k_heads_, m, e->rms_eps_, e->st_, snap ? snap + (B.s - e->state_) : nullptr,
                          e->rec_n_, snap ? 1u : 0u);
        }
        trace_gdn(n, true);
    } else {
        strata::poly::conv4_silu(e->proj_, B.past, strata::poly::fp(B.conv), e->qkv_, e->conv_dim_, n, e->st_,
                                 e->snap_bits_ ? e->snap_at_ + (B.past - e->state_) : nullptr, e->rec_n_,
                                 e->snap_bits_);
        if (n >= strata::poly::kStageRows && !e->snap_bits_ && !e->recording_ && !prefill_compact_forced() &&
            !herd::leapquant::leap_gdn_stream_is_capturing(e->st_)) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
            using namespace herd::leapquant;
            using strata::poly::fp;
            float* matrix = e->score_ - workspace_floats(*e);
            leap_gdn_materialize(B.s, matrix, e->v_heads_, e->s_dim_, e->st_);
            if (!(e->gdn_mma_.enabled() && strata::poly::gdn_mma_step &&
                  strata::poly::gdn_mma_step(e->qkv_, e->alpha_, e->beta_, fp(B.dt), fp(B.a), matrix, e->z_,
                      fp(B.o_norm), e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, false))) {
                leap_gdn_prefill_fp32(e->qkv_, e->alpha_, e->beta_, fp(B.dt), fp(B.a), matrix, e->z_,
                    fp(B.o_norm), e->gated_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                    matrix + herd::qwen35_cache::native_gdn_floats(*e), cfg.output_sigmoid);
            }
            leap_gdn_upgrade_from_fp32(matrix, B.s, e->v_heads_, e->s_dim_, cfg, e->st_);
#else
            herd::leapquant::leap_gdn_prefill(e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt),
                strata::poly::fp(B.a), B.s, e->z_, strata::poly::fp(B.o_norm), e->gated_,
                e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, cfg);
#endif
        } else {
            // Keep all verify rows and the original snap mask in one state walk.
            gdn_step_leap(e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt), strata::poly::fp(B.a), B.s, e->z_,
                          strata::poly::fp(B.o_norm), e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_,
                          e->st_, e->snap_bits_ ? e->snap_at_ + (B.s - e->state_) : nullptr, e->rec_n_,
                          e->snap_bits_);
        }
        trace_gdn(n, false);
    }
    e->lin(B.wo, e->gated_, e->ao_, n);
}

// ---- Qwen35::gdn_block_pass -------------------------------------------------------
// On CUDA the Engine owns the shared WY/block-pass workspace alongside
// score_, so capture never allocates or borrows another engine's scratch,
// and B.s always points into the bound slot.
void* gdn_block_pass_orig = nullptr;

void gdn_block_pass_leap(Qwen35* e, Qwen35::Block& B, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    float* matrix = e->score_ - workspace_floats(*e);
#else
    float* matrix = herd::leapquant::leap_gdn_fp32_scratch_acquire(e->v_heads_, e->s_dim_, e->st_);
    struct Release {
        void* stream;
        ~Release() { herd::leapquant::leap_gdn_fp32_scratch_release(stream); }
    } release{e->st_};
#endif
    herd::leapquant::leap_gdn_materialize(B.s, matrix, e->v_heads_, e->s_dim_, e->st_);
    e->lin(B.wqkv, e->xn_, e->proj_, n, e->xq_);
    e->lin(B.wz, e->xn_, e->z_, n, e->xq_);
    e->lin(B.alpha, e->xn_, e->alpha_, n, e->xq_);
    using strata::poly::fp;
    strata::poly::conv4_block_silu(e->proj_, B.past, fp(B.conv), fp(B.conv_right), e->qkv_, e->conv_dim_, n, e->st_);
    strata::poly::gdn_block(e->qkv_, e->alpha_, e->beta_, fp(B.dt), fp(B.a), matrix, e->z_, fp(B.o_norm),
        fp(B.bd_scale), fp(B.bd_hist_b), fp(B.bd_hist_c), e->gated_, e->score_, e->s_dim_, e->v_heads_,
        e->k_heads_, n, e->rms_eps_, e->st_);
    e->lin(B.wo, e->gated_, e->ao_, n);
}

// ---- Qwen35::save_layer -----------------------------------------------------------
// Serialize the compact recurrent layer directly (past_n + v_heads * kPackedHeadFloats).
// Engine::load_state copies the whole compact state_ back via H2D, so SAVE/RESTORE
// round-trips compact layout verbatim, and conversations.hpp:592 automatically rejects
// incompatible state_bytes from `none` builds (fail-closed poka-yoke).

void (*save_layer_orig)(Qwen35*, int, std::int64_t, std::uint8_t*) = nullptr;

void save_layer_leap(Qwen35* e, int il, std::int64_t /*pos*/, std::uint8_t* dst) {
    const Qwen35::Block& B = e->blocks_[static_cast<std::size_t>(il)];
    if (!B.past) return;
    const std::size_t n = std::size_t(3) * static_cast<std::size_t>(e->conv_dim_) + compact_layer_s_floats(e);
    const std::size_t byte_ofs = static_cast<std::size_t>(B.past - e->state_) * sizeof(float);
    herd::leapquant::leap_gdn_d2h_async(dst + byte_ofs, B.past, n * sizeof(float), e->st_);
    // The pinned Engine orders and synchronizes the per-layer copies before
    // publishing the checkpoint, just as on the native save path.
}

}  // namespace

// ---- telemetry --------------------------------------------------------------------

namespace {
void trace_gdn(int n, bool batched, bool fused_anchors) {
    if (!trace_on()) return;
    auto& hits = fused_anchors ? g_fused_anchor_hits : g_gdn_hits;
    const std::uint64_t hit = hits.fetch_add(1, std::memory_order_relaxed) + 1;
    if (hit <= 5 || hit % 300 == 0)
        std::fprintf(stderr,
                     "[herd-leapquant] gdn hit #%llu: rows=%d batched=%d window=%d rank=%d head=%zuB%s\n",
                     (unsigned long long) hit, n, batched ? 1 : 0, leap_cfg().window, leap_cfg().rank,
                     herd::leapquant::kPackedHeadBytes, fused_anchors ? " path=fused-anchors" : "");
}
}  // namespace

// ---- seam install -----------------------------------------------------------------

namespace {

const char* const kNoRequires[] = {nullptr};

[[noreturn]] std::size_t inkling_recurrent_reject(const void*) {
    std::fprintf(stderr, "leapquant-v3: HERD_LEAP is incompatible with Inkling2: shortconv is not GDN state\n");
    std::abort();
}

int register_seams() {
    if (!leap_cfg().enabled) {
#if defined(STRATA_USE_HIP)
        const int q4_count = herd::leapquant::install_qwen4_seams();
        if (q4_count > 0) return q4_count;
#endif
        std::fprintf(stderr,
                     "[herd] leapquant-v3: HERD_LEAP unset; 0 seams live (upstream GDN unchanged)\n");
        return 0;
    }
    struct Entry {
        const char* name;
        const char* symbol;
        void* replacement;
        void** origin;
    };
    static void* rec_orig = nullptr;
    static void* inkling_orig = nullptr;
    const Entry entries[] = {
        {"leapquant-v3.recurrent_floats", "_ZNK6strata4poly6Qwen3516recurrent_floatsEv",
         herd::raw(&recurrent_floats_leap), &rec_orig},
        {"leapquant-v3.gdn", "_ZN6strata4poly6Qwen353gdnERNS1_5BlockEi", herd::raw(&gdn_leap),
         &gdn_orig},
        {"leapquant-v3.gdn_block_pass", "_ZN6strata4poly6Qwen3514gdn_block_passERNS1_5BlockEi",
         herd::raw(&gdn_block_pass_leap), &gdn_block_pass_orig},
        {"leapquant-v3.save_layer", "_ZN6strata4poly6Qwen3510save_layerEilPh", herd::raw(&save_layer_leap),
         reinterpret_cast<void**>(&save_layer_orig)},
        {"leapquant-v3.inkling2_reject", "_ZNK6strata4poly8Inkling216recurrent_floatsEv",
         herd::raw(&inkling_recurrent_reject), &inkling_orig},
    };
    int count = 0;
    for (const Entry& en : entries) {
        void* target = herd::resolve(en.symbol);
        if (!target) {
            std::fprintf(stderr,
                         "leapquant-v3: required symbol %s not found (strata-poly required)\n", en.symbol);
            std::abort();
        }
        (void)herd::add_for("leapquant-v3", en.name, target, en.replacement, en.origin, nullptr);
        ++count;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    herd::qwen35_cache::recurrent_workspace_floats = &workspace_floats;
#endif
    count += herd::leapquant::install_qwen35_cache_seam();
    count += herd::leapquant::install_qwen4_seams();
    verifier_live = true;
    if (trace_on())
        std::fprintf(stderr, "[herd] leapquant-v3: %d seams live (HERD_LEAP=1, window=%d rank=%d compact=%zuB/head)\n",
                     count, leap_cfg().window, leap_cfg().rank, herd::leapquant::kPackedHeadBytes);
    return count;
}

}  // namespace

namespace herd::leapquant {

namespace detail {
#if !defined(STRATA_GPU_METAL)
void set_batch_verifier_state(const VerifyBatch* device, int slots, int rows) {
    graph_verifier = device;
    graph_slots = slots;
    chain_rows = rows;
}
void get_batch_verifier_state(const VerifyBatch*& device, int& slots, int& rows) {
    device = graph_verifier;
    slots = graph_slots;
    rows = chain_rows;
}
#endif
} // namespace detail

#if defined(STRATA_USE_HIP)
bool rocm_gdn_quantized_state_active();
#endif

bool batch_verifier_live() {
#if defined(STRATA_USE_HIP)
    if (rocm_gdn_quantized_state_active()) return false;
#endif
    return verifier_live && leap_cfg().window == kMaxWindow;
}

#if !defined(STRATA_GPU_METAL)
void prepare_batch_verifier(Qwen35& e, VerifyBatch* host, VerifyBatch* device,
                            const int* seqs, int slots, unsigned offers) {
    const size_t layer_floats = size_t(3) * e.conv_dim_ + compact_layer_s_floats(&e);
    for (int il = e.lo_; il < e.hi_; ++il) {
        const auto& b = e.blocks_[il];
        if (!b.gdn) continue;
        auto& batch = host[(b.past - e.state_) / layer_floats];
        batch.n = slots;
        batch.offers = offers;
        for (int i = 0; i < slots; ++i) {
            batch.past[i] = e.seq_state(seqs[i], b.past);
            batch.state[i] = e.seq_state(seqs[i], b.s);
        }
    }
    strata::poly::copy2(host, device, e.n_gdn_ * int(sizeof(VerifyBatch) / 4), nullptr, nullptr, 0, e.st_);
    graph_verifier = device;
    graph_slots = slots;
}
void prepare_batch_verifier_v2(Qwen35& e, VerifyBatch* host, VerifyBatch* device,
    const int* slots, int count, std::uint32_t offers_packed) {
    if (count < 1 || count > VerifyBatch::kMax || (offers_packed >> (2 * count)) ||
        e.opt_.batch < 2 || !e.step_snap_) {
        std::fprintf(stderr, "leapquant-v3: invalid v2 verifier arena or plan\n");
        std::abort();
    }
    const int offers = __builtin_popcount(offers_packed & 0x5555u) +
                       2 * __builtin_popcount(offers_packed & 0xaaaau);
    if (offers > VerifyBatch::kMax) {
        std::fprintf(stderr, "leapquant-v3: v2 plan exceeds eight drafts\n");
        std::abort();
    }
    prepare_batch_verifier(e, host, device, slots, count, offers_packed);
    chain_rows = count + offers;
}

void clear_batch_verifier() {
    graph_verifier = nullptr;
    chain_rows = 0;
}
#endif

void settle_batch_verifier(strata::poly::Qwen35& e, const int* slots, int count,
                           unsigned offers, unsigned kept) {
    if (!kept) return;
    const size_t stride = leap_gdn_verify_bytes(e.opt_.batch, e.v_heads_, e.conv_dim_) / sizeof(float);
    const size_t layer_floats = size_t(3) * e.conv_dim_ + compact_layer_s_floats(&e);
    VerifyBatch batch{};
    batch.n = count;
    batch.offers = offers;
    int layers = 0;
    std::size_t first_layer = 0;
    for (int il = e.lo_; il < e.hi_; ++il) {
        const auto& b = e.blocks_[il];
        if (!b.gdn) continue;
        if (layers++ != 0) continue;
        first_layer = (b.past - e.state_) / layer_floats;
        for (int i = 0; i < count; ++i) {
            batch.past[i] = e.seq_state(slots[i], b.past);
            batch.state[i] = e.seq_state(slots[i], b.s);
        }
    }
    if (layers)
        leap_gdn_verify_keep_layers(batch, e.step_snap_ + stride * first_layer, kept,
            e.v_heads_, e.k_heads_, layers, layer_floats, stride, e.st_, leap_cfg());
}

void settle_batch_verifier_v2(Qwen35& e, const int* slots, int count,
    std::uint32_t offers_packed, std::uint32_t kept_packed) {
    if (!kept_packed) return;
    if (count < 1 || count > VerifyBatch::kMax || e.opt_.batch < 2 || !e.step_snap_) {
        std::fprintf(stderr, "leapquant-v3: invalid v2 verifier arena or slot count\n");
        std::abort();
    }
    const size_t stride = leap_gdn_verify_bytes(VerifyBatch::kMax, e.v_heads_, e.conv_dim_) / sizeof(float);
    const size_t layer_floats = size_t(3) * e.conv_dim_ + compact_layer_s_floats(&e);
    for (int il = e.lo_; il < e.hi_; ++il) {
        const auto& b = e.blocks_[il];
        if (!b.gdn) continue;
        VerifyBatch batch{count, offers_packed};
        const size_t first_layer = (b.past - e.state_) / layer_floats;
        for (int i = 0; i < count; ++i) {
            batch.past[i] = e.seq_state(slots[i], b.past);
            batch.state[i] = e.seq_state(slots[i], b.s);
        }
        float* records = e.step_snap_ + stride * first_layer;
        const int layers = e.n_gdn_ - first_layer;
        leap_gdn_verify_keep_layers_v2(batch, records, kept_packed,
            e.v_heads_, e.k_heads_, layers, layer_floats, stride, e.st_, leap_cfg());
        return;
    }
}

} // namespace herd::leapquant

// Requires set is empty and DEFAULT is OFF, matching features/leapquant-v3/CMakeLists.txt
// herd_declare_feature(leapquant-v3 ... DEFAULT OFF, no DEPENDS) for verify_modules.py.
HERD_MODULE(leapquant_v3, "leapquant-v3", "LeapQuant V4 compact-stride compressed GDN recurrence", kNoRequires,
            false, preflight, register_seams, nullptr)
