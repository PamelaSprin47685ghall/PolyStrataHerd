// LeapQuant V4/V5: compact-stride compressed GDN recurrence with REAL physical VRAM
// savings for the pinned PolyStrata Qwen35 engine (zero upstream source edits).
//
// Owns four disjoint qwen35.cpp seams (ZERO overlap with features/turboquant-kv):
//   1. Qwen35::recurrent_floats()  -- reports compact state size (41,024 B/head vs 65,536 B/head,
//                                     saving 26.21 MiB per copy -> 104.8 MiB @ batch 0, 157.3 MiB @ batch 2).
//   2. Qwen35::gdn()               -- rebinds B.past/B.s to compact offsets & runs compact recurrence.
//   3. Qwen35::gdn_block_pass()    -- rebinds pointers, decompresses into shared 2 MiB FP32 scratch,
//                                     runs original gdn_block_pass, re-compresses back into compact B.s.
//   4. Qwen35::save_layer()        -- rebinds pointers & copies compact layer bytes directly so
//                                     SAVE/RESTORE round-trips compact layout cleanly (conversations.hpp:592
//                                     fail-closes automatically on state_bytes mismatch vs none builds).
//
// Why we do NOT hook Qwen35::alloc_caches: features/turboquant-kv already owns alloc_caches.
// Upstream alloc_caches only writes B.past/B.s pointer arithmetic without dereferencing them,
// and B.past/B.s are ONLY dereferenced inside gdn, gdn_block_pass, and save_layer.  Rebinding
// them at entry of all three guarantees exact compact offsets after both Engine::alloc and
// Engine::take_bound replays with zero seam collision.
//
// Zero overhead when HERD_LEAP is unset: register_seams() installs 0 seams and returns.
// Unknown HERD_LEAP / *_WINDOW / *_RANK values abort in preflight() (fail-closed).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#include "qwen35.hpp"  // Qwen35/Engine/Block, Row, seq_state, lin, lin_pair, kernels (SeqStates)
#include "runtime.hpp" // fp(const Dev&)
#include <herd/module.hpp>
#include <herd/patch.hpp>

#include <leapquant/gdn_leap_gpu.hpp>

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
}

bool trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("HERD_SEAM_TRACE");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

std::atomic<std::uint64_t> g_gdn_hits{0};
std::atomic<std::uint64_t> g_rec_hits{0};

void trace_gdn(int n, bool batched);  // defined after the replacements below

// ---- compact pointer rebinding (covers Engine::alloc AND Engine::take_bound) ------

std::size_t compact_layer_s_floats(const Qwen35* e) {
    return static_cast<std::size_t>(e->v_heads_) * herd::leapquant::kPackedHeadFloats;
}

void rebind_compact_gdn_ptrs(Qwen35* e) {
    if (!e || !e->state_) return;
    if (e->s_dim_ != herd::leapquant::kHeadDim) {
        std::fprintf(stderr, "leapquant-v3: unsupported s_dim_=%d (requires %d)\n",
                     e->s_dim_, herd::leapquant::kHeadDim);
        std::abort();
    }
    const std::size_t past_n = std::size_t(3) * static_cast<std::size_t>(e->conv_dim_);
    const std::size_t s_n = compact_layer_s_floats(e);

    float* st = e->state_;
    bool need = false;
    for (int il = 0; il < static_cast<int>(e->blocks_.size()); ++il) {
        const Qwen35::Block& B = e->blocks_[static_cast<std::size_t>(il)];
        if (!e->runs(il) || !B.gdn) continue;
        if (B.past != st || B.s != st + past_n) {
            need = true;
            break;
        }
        st += past_n + s_n;
    }
    if (!need) return;

    st = e->state_;
    for (int il = 0; il < static_cast<int>(e->blocks_.size()); ++il) {
        Qwen35::Block& B = e->blocks_[static_cast<std::size_t>(il)];
        if (!e->runs(il) || !B.gdn) continue;
        B.past = st;
        st += past_n;
        B.s = st;
        st += s_n;
    }
}

// ---- Qwen35::recurrent_floats -----------------------------------------------------

std::size_t recurrent_floats_leap(const Qwen35* e) {
    if (e->s_dim_ != herd::leapquant::kHeadDim) {
        std::fprintf(stderr, "leapquant-v3: recurrent_floats unsupported s_dim_=%d (requires %d)\n",
                     e->s_dim_, herd::leapquant::kHeadDim);
        std::abort();
    }
    const std::size_t past_n = std::size_t(3) * static_cast<std::size_t>(e->conv_dim_);
    const std::size_t compact_s_n = compact_layer_s_floats(e);
    const std::size_t native_s_n = static_cast<std::size_t>(e->v_heads_) *
                                   static_cast<std::size_t>(e->s_dim_) *
                                   static_cast<std::size_t>(e->s_dim_);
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

herd::leapquant::SeqBatch to_batch(const strata::poly::SeqStates& q) {
    herd::leapquant::SeqBatch b;
    b.n = q.n;
    const int n = q.n < herd::leapquant::SeqBatch::kMax ? q.n : herd::leapquant::SeqBatch::kMax;
    for (int i = 0; i < n; ++i) {
        b.first[i] = q.first[i];
        b.rows[i] = q.rows[i];
        b.state[i] = q.state[i];
        b.snap[i] = q.snap[i];
    }
    return b;
}

// ---- Qwen35::gdn ------------------------------------------------------------------

void (*gdn_orig)(Qwen35*, Qwen35::Block&, int) = nullptr;

struct ScratchBinding {
    Qwen35::Block& block;
    float* compact;
    void* stream;
    float* scratch;

    ScratchBinding(Qwen35::Block& b, int heads, int dim, void* st)
        : block(b), compact(b.s), stream(st),
          scratch(herd::leapquant::leap_gdn_fp32_scratch_acquire(heads, dim, st)) {}
    ~ScratchBinding() {
        block.s = compact;
        herd::leapquant::leap_gdn_fp32_scratch_release(stream);
    }
    ScratchBinding(const ScratchBinding&) = delete;
    ScratchBinding& operator=(const ScratchBinding&) = delete;
};

void gdn_leap(Qwen35* e, Qwen35::Block& B, int n) {
    rebind_compact_gdn_ptrs(e);
    const auto& cfg = leap_cfg();
    if (n >= std::max(cfg.window, 16) && !e->rows_of_ && !e->snap_bits_ &&
        !e->recording_ && B.s && !prefill_compact_forced() &&
        !herd::leapquant::leap_gdn_stream_is_capturing(e->st_)) {
        if (!gdn_orig) {
            std::fprintf(stderr, "leapquant-v3: gdn seam installed without a resolved original\n");
            std::abort();
        }
        ScratchBinding binding(B, e->v_heads_, e->s_dim_, e->st_);
        herd::leapquant::leap_gdn_materialize(binding.compact, binding.scratch, e->v_heads_, e->s_dim_, e->st_);
        B.s = binding.scratch;
        gdn_orig(e, B, n);
        herd::leapquant::leap_gdn_upgrade_from_fp32(binding.scratch, binding.compact, e->v_heads_, e->s_dim_, cfg, e->st_);
        static std::atomic<bool> traced{false};
        if (trace_on() && !traced.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "[herd-leapquant] chunked FP32 prefill active (rows=%d)\n", n);
        return;
    }
    e->lin_pair(B.wqkv, B.wz, e->xn_, e->proj_, e->z_, n, e->xq_);
    e->lin_pair(B.alpha, B.beta, e->xn_, e->alpha_, e->beta_, n, e->xq_);
#if !defined(STRATA_GPU_METAL)
    if (e->rows_of_) {
        strata::poly::SeqStates conv, delta;
        for (int i = 0, m; i < n && conv.n < strata::poly::SeqStates::kMax; i += m) {
            const int s = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == s ? 2 : 1;
            float* snap = e->rows_of_[i].snap;
            for (strata::poly::SeqStates* q : {&conv, &delta}) {
                q->first[q->n] = i;
                q->rows[q->n] = m;
            }
            conv.state[conv.n] = e->seq_state(s, B.past);
            conv.snap[conv.n++] = snap ? snap + (B.past - e->state_) : nullptr;
            delta.state[delta.n] = e->seq_state(s, B.s);
            delta.snap[delta.n++] = snap ? snap + (B.s - e->state_) : nullptr;
        }
        if (n <= strata::poly::SeqStates::kMax) {
            strata::poly::conv4_silu_seqs(e->proj_, conv, strata::poly::fp(B.conv), e->qkv_, e->conv_dim_, e->st_);
            const herd::leapquant::SeqBatch sb = to_batch(delta);
            herd::leapquant::leap_gdn_step_seqs(e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt),
                                                strata::poly::fp(B.a), sb, e->z_, strata::poly::fp(B.o_norm),
                                                e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_,
                                                e->st_, leap_cfg());
            e->lin(B.wo, e->gated_, e->ao_, n);
            trace_gdn(n, true);
            return;
        }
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
        gdn_step_leap(e->qkv_, e->alpha_, e->beta_, strata::poly::fp(B.dt), strata::poly::fp(B.a), B.s, e->z_,
                      strata::poly::fp(B.o_norm), e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_,
                      e->st_, e->snap_bits_ ? e->snap_at_ + (B.s - e->state_) : nullptr, e->rec_n_,
                      e->snap_bits_);
        trace_gdn(n, false);
    }
    e->lin(B.wo, e->gated_, e->ao_, n);
}

// ---- Qwen35::gdn_block_pass -------------------------------------------------------
// Compact B.s is smaller than native 2 MiB FP32.  Decompress into a shared 2 MiB
// spinlock-guarded FP32 scratch buffer, temporarily bind B.s to it for the upstream
// gdn_block_pass, then re-compress back into compact B.s and restore B.s.

void (*gdn_block_pass_orig)(Qwen35*, Qwen35::Block&, int) = nullptr;

void gdn_block_pass_leap(Qwen35* e, Qwen35::Block& B, int n) {
    rebind_compact_gdn_ptrs(e);
    if (!gdn_block_pass_orig) {
        std::fprintf(stderr, "leapquant-v3: gdn_block_pass seam installed without a resolved original\n");
        std::abort();
    }
    if (!B.s) {
        gdn_block_pass_orig(e, B, n);
        return;
    }
    ScratchBinding binding(B, e->v_heads_, e->s_dim_, e->st_);
    herd::leapquant::leap_gdn_materialize(binding.compact, binding.scratch, e->v_heads_, e->s_dim_, e->st_);
    B.s = binding.scratch;
    gdn_block_pass_orig(e, B, n);
    // gdn_block() reads B.s without writing it, so do not re-quantize it.
}

// ---- Qwen35::save_layer -----------------------------------------------------------
// Serialize the compact recurrent layer directly (past_n + v_heads * kPackedHeadFloats).
// Engine::load_state copies the whole compact state_ back via H2D, so SAVE/RESTORE
// round-trips compact layout verbatim, and conversations.hpp:592 automatically rejects
// incompatible state_bytes from `none` builds (fail-closed poka-yoke).

void (*save_layer_orig)(Qwen35*, int, std::int64_t, std::uint8_t*) = nullptr;

void save_layer_leap(Qwen35* e, int il, std::int64_t /*pos*/, std::uint8_t* dst) {
    rebind_compact_gdn_ptrs(e);
    const Qwen35::Block& B = e->blocks_[static_cast<std::size_t>(il)];
    if (!B.past) return;
    const std::size_t n = std::size_t(3) * static_cast<std::size_t>(e->conv_dim_) + compact_layer_s_floats(e);
    const std::size_t byte_ofs = static_cast<std::size_t>(B.past - e->state_) * sizeof(float);
    herd::leapquant::leap_gdn_d2h_async(dst + byte_ofs, B.past, n * sizeof(float), e->st_);
    // P1-4: the host destination must be complete before this returns; sync the copy.
    herd::leapquant::leap_gdn_stream_sync(e->st_);
}

}  // namespace

// ---- telemetry --------------------------------------------------------------------

namespace {
void trace_gdn(int n, bool batched) {
    if (!trace_on()) return;
    const std::uint64_t hit = g_gdn_hits.fetch_add(1, std::memory_order_relaxed) + 1;
    if (hit <= 5 || hit % 300 == 0)
        std::fprintf(stderr,
                     "[herd-leapquant] gdn hit #%llu: rows=%d batched=%d window=%d rank=%d head=%zuB\n",
                     (unsigned long long) hit, n, batched ? 1 : 0, leap_cfg().window, leap_cfg().rank,
                     herd::leapquant::kPackedHeadBytes);
}
}  // namespace

// ---- seam install -----------------------------------------------------------------

namespace {

const char* const kNoRequires[] = {nullptr};

int register_seams() {
    if (!leap_cfg().enabled) {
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
    const Entry entries[] = {
        {"leapquant-v3.recurrent_floats", "_ZNK6strata4poly6Qwen3516recurrent_floatsEv",
         herd::raw(&recurrent_floats_leap), &rec_orig},
        {"leapquant-v3.gdn", "_ZN6strata4poly6Qwen353gdnERNS1_5BlockEi", herd::raw(&gdn_leap),
         reinterpret_cast<void**>(&gdn_orig)},
        {"leapquant-v3.gdn_block_pass", "_ZN6strata4poly6Qwen3514gdn_block_passERNS1_5BlockEi",
         herd::raw(&gdn_block_pass_leap), reinterpret_cast<void**>(&gdn_block_pass_orig)},
        {"leapquant-v3.save_layer", "_ZN6strata4poly6Qwen3510save_layerEilPh", herd::raw(&save_layer_leap),
         reinterpret_cast<void**>(&save_layer_orig)},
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
    if (trace_on())
        std::fprintf(stderr, "[herd] leapquant-v3: %d seams live (HERD_LEAP=1, window=%d rank=%d compact=%zuB/head)\n",
                     count, leap_cfg().window, leap_cfg().rank, herd::leapquant::kPackedHeadBytes);
    return count;
}

}  // namespace

// Requires set is empty and DEFAULT is OFF, matching features/leapquant-v3/CMakeLists.txt
// herd_declare_feature(leapquant-v3 ... DEFAULT OFF, no DEPENDS) for verify_modules.py.
HERD_MODULE(leapquant_v3, "leapquant-v3", "LeapQuant V4 compact-stride compressed GDN recurrence", kNoRequires,
            false, preflight, register_seams, nullptr)
