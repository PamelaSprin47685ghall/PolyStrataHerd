// Qwen4 compact GDN state port.  The codec and kernel are shared with Qwen35;
// only the architecture binding and the output gate differ (sigmoid vs SiLU).
#include "qwen4.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <leapquant/gdn_leap_gpu.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
using strata::poly::Qwen4;
using herd::leapquant::Config;
using herd::leapquant::kPackedHeadFloats;

Config qwen4_cfg() {
    Config cfg = herd::leapquant::parse_config_from_env();
    cfg.output_sigmoid = true;
    return cfg;
}

void rebind(Qwen4* e) {
    if (!e || !e->state_) return;
    if (e->s_dim_ != herd::leapquant::kHeadDim) {
        std::fprintf(stderr, "leapquant-v3: Qwen4 requires s_dim=128, got %d\n", e->s_dim_);
        std::abort();
    }
    const std::size_t past = std::size_t(3) * e->conv_dim_;
    const std::size_t compact = std::size_t(e->v_heads_) * kPackedHeadFloats;
    const std::size_t ple = e->has_ple_ && e->runs(e->ple_layer_)
        ? std::size_t(e->ple_hist_len_) * e->hc_dim_ : 0;
    float* st = e->state_;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il)) continue;
        if (b.has_ple) { b.ple_hist = st; st += ple; }
        if (b.gdn) { b.past = st; st += past; b.s = st; st += compact; }
    }
}

std::size_t recurrent(const Qwen4* e) {
    const std::size_t gdn = std::size_t(e->n_gdn_) *
        (std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * kPackedHeadFloats);
    const std::size_t ple = e->has_ple_ && e->runs(e->ple_layer_)
        ? std::size_t(e->ple_hist_len_) * e->hc_dim_ : 0;
    return gdn + ple;
}

void step(const float* qkv, const float* alpha, const float* beta, const float* dt,
          const float* a, float* state, const float* z, const float* norm, float* out,
          int dim, int heads, int keys, int rows, float eps, void* stream,
          float* snap = nullptr, std::size_t stride = 0, unsigned snaps = 0) {
    herd::leapquant::leap_gdn_step(const_cast<float*>(qkv), const_cast<float*>(alpha),
        const_cast<float*>(beta), dt, a, state, z, norm, out, dim, heads, keys, rows, eps,
        stream, snap, stride, snaps, qwen4_cfg());
}

void gdn(Qwen4* e, Qwen4::Block& b, int n) {
    rebind(e);
    const auto cfg = qwen4_cfg();
    float* proj = e->proj_;
    float* z = e->z_;
    if (b.wqkv_gate.p) {
        e->lin(b.wqkv_gate, e->xn_, e->qkv_gate_, n, e->xq_);
        if (n == 1) {
            proj = e->qkv_gate_;
            z = e->qkv_gate_ + e->conv_dim_;
        } else {
            strata::poly::q4_split_2d(e->qkv_gate_, e->proj_, e->z_, e->conv_dim_, e->d_inner_, n, e->st_);
        }
    } else {
        e->lin_pair(b.wqkv, b.wz, e->xn_, e->proj_, e->z_, n, e->xq_);
    }
    float* alpha = e->alpha_;
    float* beta = e->beta_;
    if (b.beta_alpha.p) {
        e->lin(b.beta_alpha, e->xn_, e->beta_alpha_, n, e->xq_);
        if (n == 1) {
            beta = e->beta_alpha_;
            alpha = e->beta_alpha_ + e->v_heads_;
        } else {
            strata::poly::q4_split_2d(e->beta_alpha_, e->beta_, e->alpha_, e->v_heads_, e->v_heads_, n, e->st_);
        }
    } else {
        e->lin_pair(b.alpha, b.beta, e->xn_, e->alpha_, e->beta_, n, e->xq_);
    }

    if (e->rows_of_) {
        strata::poly::SeqStates conv, delta;
        for (int i = 0, m; i < n && conv.n < strata::poly::SeqStates::kMax; i += m) {
            const int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            float* snap = e->rows_of_[i].snap;
            conv.first[conv.n] = delta.first[delta.n] = i;
            conv.rows[conv.n] = delta.rows[delta.n] = m;
            conv.state[conv.n] = e->seq_state(seq, b.past);
            conv.snap[conv.n] = snap ? snap + (b.past - e->state_) : nullptr;
            delta.state[delta.n] = e->seq_state(seq, b.s);
            delta.snap[delta.n] = snap ? snap + (b.s - e->state_) : nullptr;
            ++conv.n; ++delta.n;
        }
        if (n <= strata::poly::SeqStates::kMax) {
            herd::leapquant::SeqBatch batch;
            batch.n = conv.n;
            std::copy(conv.first, conv.first + conv.n, batch.first);
            std::copy(conv.rows, conv.rows + conv.n, batch.rows);
            std::copy(conv.state, conv.state + conv.n, batch.state);
            std::copy(conv.snap, conv.snap + conv.n, batch.snap);
            strata::poly::conv4_silu_seqs(proj, conv, strata::poly::fp(b.conv), e->qkv_, e->conv_dim_, e->st_);
            herd::leapquant::leap_gdn_step_seqs(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                strata::poly::fp(b.a), batch, z, strata::poly::fp(b.o_norm), e->gated_,
                e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, cfg);
            e->lin(b.wo, e->gated_, e->ao_, n);
            return;
        }
        for (int i = 0, m; i < n; i += m) {
            const int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            float* snap = e->rows_of_[i].snap;
            const std::size_t c = std::size_t(i) * e->conv_dim_, h = std::size_t(i) * e->v_heads_,
                               d = std::size_t(i) * e->d_inner_;
            strata::poly::conv4_silu(proj + c, e->seq_state(seq, b.past), strata::poly::fp(b.conv),
                e->qkv_ + c, e->conv_dim_, m, e->st_,
                snap ? snap + (b.past - e->state_) : nullptr, e->rec_n_, snap ? 1u : 0u);
            step(e->qkv_ + c, alpha + h, beta + h, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                e->seq_state(seq, b.s), z + d, strata::poly::fp(b.o_norm), e->gated_ + d,
                e->s_dim_, e->v_heads_, e->k_heads_, m, e->rms_eps_, e->st_,
                snap ? snap + (b.s - e->state_) : nullptr, e->rec_n_, snap ? 1u : 0u);
        }
    } else {
        strata::poly::conv4_silu(proj, b.past, strata::poly::fp(b.conv), e->qkv_, e->conv_dim_, n, e->st_,
            e->snap_bits_ ? e->snap_at_ + (b.past - e->state_) : nullptr, e->rec_n_, e->snap_bits_);
        if (n >= 32 && !e->snap_bits_ && !e->recording_ &&
            !herd::leapquant::leap_gdn_stream_is_capturing(e->st_)) {
            herd::leapquant::leap_gdn_prefill(e->qkv_, alpha, beta, strata::poly::fp(b.dt),
                strata::poly::fp(b.a), b.s, z, strata::poly::fp(b.o_norm), e->gated_,
                e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, cfg);
        } else {
            step(e->qkv_, alpha, beta, strata::poly::fp(b.dt), strata::poly::fp(b.a), b.s,
                z, strata::poly::fp(b.o_norm), e->gated_, e->s_dim_, e->v_heads_, e->k_heads_, n,
                e->rms_eps_, e->st_, e->snap_bits_ ? e->snap_at_ + (b.s - e->state_) : nullptr,
                e->rec_n_, e->snap_bits_);
        }
    }
    e->lin(b.wo, e->gated_, e->ao_, n);
}

void save(Qwen4* e, int il, std::int64_t pos, std::uint8_t* dst) {
    rebind(e);
    const auto& b = e->blocks_[il];
    if (b.has_ple && b.ple_hist) {
        const std::size_t ple_n = std::size_t(e->ple_hist_len_) * e->hc_dim_;
        herd::leapquant::leap_gdn_d2h_async(dst + std::size_t(b.ple_hist - e->state_) * sizeof(float),
            b.ple_hist, ple_n * sizeof(float), e->st_);
        const int n_prev = e->ple_ngram_ - 1;
        std::int32_t prev[8];
        const auto& rg = e->ple_ring_[std::size_t(e->bound_)];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = pos >= s + 1 ? rg[std::size_t((pos - (s + 1)) & (Qwen4::kPleRing - 1))] : e->ple_eos_;
        std::memcpy(dst + e->state_n_ * sizeof(float) + e->ple_extra_off_, prev,
                    std::size_t(n_prev) * sizeof(std::int32_t));
    }
    if (b.past) {
        const std::size_t floats = std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * kPackedHeadFloats;
        herd::leapquant::leap_gdn_d2h_async(dst + std::size_t(b.past - e->state_) * sizeof(float),
            b.past, floats * sizeof(float), e->st_);
    }
    if (!b.gdn && b.idx_block > 0 && b.idx_raw_ring) {
        auto* edst = dst + e->state_n_ * sizeof(float) + b.extra_off;
        const std::size_t row_b = std::size_t(e->idx_dim_) * sizeof(float);
        const int tail = int(pos % b.idx_block);
        std::memset(edst, 0, std::size_t(b.idx_block - 1) * row_b);
        for (int k = 0; k < tail; ++k) {
            const std::int64_t p = pos - tail + k;
            const int slot = int(p & (Qwen4::kIdxRawRing - 1));
            herd::leapquant::leap_gdn_d2h_async(edst + std::size_t(k) * row_b,
                b.idx_raw_ring + std::size_t(slot) * e->idx_dim_, row_b, e->st_);
        }
    }
    herd::leapquant::leap_gdn_stream_sync(e->st_);
}

std::size_t (*rec_orig)(const Qwen4*) = nullptr;
void (*gdn_orig)(Qwen4*, Qwen4::Block&, int) = nullptr;
void (*save_orig)(Qwen4*, int, std::int64_t, std::uint8_t*) = nullptr;
void (*alloc_orig)(Qwen4*) = nullptr;
std::atomic<unsigned long long> hits{0};

void alloc(Qwen4* e) {
    alloc_orig(e);
    rebind(e);
}
} // namespace

namespace herd::leapquant {
int install_qwen4_seams() {
    if (!herd::leapquant::parse_config_from_env().enabled) return 0;
    struct Entry { const char* symbol; void* replacement; void** origin; };
    const Entry entries[] = {
        {"_ZNK6strata4poly5Qwen416recurrent_floatsEv", reinterpret_cast<void*>(&recurrent), reinterpret_cast<void**>(&rec_orig)},
        {"_ZN6strata4poly5Qwen412alloc_cachesEv", reinterpret_cast<void*>(&alloc), reinterpret_cast<void**>(&alloc_orig)},
        {"_ZN6strata4poly5Qwen43gdnERNS1_5BlockEi", reinterpret_cast<void*>(&gdn), reinterpret_cast<void**>(&gdn_orig)},
        {"_ZN6strata4poly5Qwen410save_layerEilPh", reinterpret_cast<void*>(&save), reinterpret_cast<void**>(&save_orig)},
    };
    for (const auto& entry : entries) {
        void* target = herd::resolve(entry.symbol);
        if (!target) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 symbol missing: %s\n", entry.symbol);
            std::abort();
        }
        if (!herd::add_for("leapquant-v3", entry.symbol, target, entry.replacement, entry.origin, nullptr)) {
            std::fprintf(stderr, "leapquant-v3: Qwen4 seam registration failed\n");
            std::abort();
        }
    }
    (void)hits;
    std::fprintf(stderr, "[herd] leapquant-v3: Qwen4 sigmoid GDN compact state active (%zu B/head)\n",
                 herd::leapquant::kPackedHeadBytes);
    return 4;
}
} // namespace herd::leapquant
