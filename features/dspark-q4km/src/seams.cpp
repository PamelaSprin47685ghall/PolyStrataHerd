#include <herd/patch.hpp>
#include "inkling2.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>

extern "C" void herd_ds_transpose_k(const void*, float*, int, int, int, void*);

extern "C" void herd_ds_markov_input(const float*, const void*, const int32_t*, float*, int, void*);

extern "C" void herd_ds_expand_bf16(const void*, void*, int, int, void*);
extern "C" void herd_ds_markov_fused(const float*, const void*, const int32_t*, const uint16_t*,
                                    const float*, const float*, const float*, float*, float*, int, void*);

int herd_dspark_register_partial();

namespace {
using namespace strata;
using namespace strata::poly;
void (*original_load)(Inkling2*);
void (*original_markov)(const float*, const uint16_t*, const int32_t*, float*, int, void*);
void markov(const float* state, const uint16_t* w1, const int32_t* prev, float* in, int rank, void* stream) {
    const uintptr_t tagged = reinterpret_cast<uintptr_t>(w1);
    const unsigned tag = tagged & 3;
    if (!tag) return original_markov(state, w1, prev, in, rank, stream);
    if (rank != 256 || tag > 2) throw std::runtime_error("dspark-q4km: invalid Markov encoding");
    herd_ds_markov_input(state, reinterpret_cast<const void*>(tagged & ~uintptr_t(3)), prev, in, tag == 1 ? 12 : 14, stream);
    ck(cudaGetLastError(), "dspark-q4km Markov input");
}

void (*original_fused)(const float*, const uint16_t*, const int32_t*, const uint16_t*,
                       const float*, const float*, const float*, float*, float*, void*, int, void*);

void fused(const float* state, const uint16_t* w1, const int32_t* prev, const uint16_t* wsp,
           const float* h, const float* f, const float* bias, float* next, float* latent,
           void* lat_q8, int rank, void* stream) {
    const auto word = reinterpret_cast<uintptr_t>(w1);
    const unsigned tag = word & 3;
    if (!tag) return original_fused(state, w1, prev, wsp, h, f, bias, next, latent, lat_q8, rank, stream);
    if (rank != 256 || tag > 2) throw std::runtime_error("dspark-q4km: invalid fused Markov input");
    herd_ds_markov_fused(state, reinterpret_cast<const void*>(word & ~uintptr_t(3)), prev, wsp,
                         h, f, bias, next, latent, tag == 1 ? 12 : 14, stream);
    ck(cudaGetLastError(), "dspark-q4km fused Markov");
    if (lat_q8) kernels::native_quantize_q8_1(latent, lat_q8, rank, 1, stream);
}

void load(Inkling2* e) {
    if (e->ds2_ || e->ds_new_dspark_) return original_load(e);
    const Shards& f = *e->ds_file_;
    bool compact = false;
    f.each([&](const TensorInfo& t) { compact |= t.type == 12 || t.type == 14; });
    if (!compact) return original_load(e);
    const auto find = [&](const std::string& name, uint32_t type, uint64_t in, uint64_t out) {
        const TensorInfo* t = f.find(name);
        if (!t || t->type != type || t->shape.empty() || t->shape[0] != in || t->elements() != in * out)
            throw std::runtime_error(e->opt_.draft_model + ": invalid " + name);
        return t;
    };
    const auto upload = [&](const TensorInfo* t) {
        const size_t bytes = f.payload(*t);
        void* d = e->dmalloc(bytes, "the drafter");
        ck(cudaMemcpy(d, f.data(*t), bytes, cudaMemcpyHostToDevice), "the drafter");
        return d;
    };
    const auto f32 = [&](const std::string& n, uint64_t count) { return static_cast<float*>(upload(find(n, kTypeF32, count, 1))); };
    const auto mat = [&](const std::string& n, uint64_t in, uint64_t out) {
        const TensorInfo* t = f.find(n);
        if (!t || (t->type != kTypeBF16 && t->type != 8 && t->type != 12 && t->type != 14))
            throw std::runtime_error(e->opt_.draft_model + ": unsupported matrix " + n);
        if ((t->type == 12 || t->type == 14) && (t->shape.size() != 2 || in % 256 != 0))
            throw std::runtime_error(e->opt_.draft_model + ": invalid compact matrix shape " + n);
        find(n, t->type, in, out);
        return Dev{upload(t), t->type, int(in), int(out)};
    };
    const uint64_t E = e->n_embd_, hq = uint64_t(e->ds_heads_) * e->head_dim_, kv = uint64_t(e->n_kv_) * e->head_dim_;
    const uint64_t ff = e->ds_ff_, R = e->ds_rank_, V = e->n_vocab_;
    const size_t cell = kv * sizeof(uint16_t);
    for (size_t l = 0; l < e->ds_.size(); ++l) {
        auto& L = e->ds_[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        L.wq = mat(b + "attn_q.weight", E, hq); L.wk = mat(b + "attn_k.weight", E, kv);
        L.wv = mat(b + "attn_v.weight", E, kv); L.wo = mat(b + "attn_output.weight", hq, E);
        L.k_ctx = mat(b + "attn_k_ctx.weight", E, kv); L.v_ctx = mat(b + "attn_v_ctx.weight", E, kv);
        L.gate = mat(b + "ffn_gate.weight", E, ff); L.up = mat(b + "ffn_up.weight", E, ff);
        L.down = mat(b + "ffn_down.weight", ff, E);
        L.attn_norm = f32(b + "attn_norm.weight", E); L.ffn_norm = f32(b + "ffn_norm.weight", E);
        L.dflare = f32(b + "dflare_norm.weight", E); L.q_norm = f32(b + "attn_q_norm.weight", e->head_dim_);
        L.k_norm = f32(b + "attn_k_norm.weight", e->head_dim_); L.k_ctx_norm = f32(b + "attn_k_ctx_norm.weight", e->head_dim_);
        L.cap = L.swa ? int64_t(e->ds_window_) + 64 : L.keys ? int64_t(e->opt_.max_context) : int64_t(e->opt_.max_context) + 64;
        if (!L.keys) L.keys = static_cast<uint16_t*>(e->dmalloc(size_t(L.cap) * cell, "the drafter's caches"));
        if (!L.vals) L.vals = static_cast<uint16_t*>(e->dmalloc(size_t(L.cap) * cell, "the drafter's caches"));
        if (L.swa) {
            L.tags = static_cast<long long*>(e->dmalloc(size_t(L.cap) * sizeof(long long), "the drafter's caches"));
            ck(cudaMemset(L.tags, 0xff, size_t(L.cap) * sizeof(long long)), "the drafter's caches");
        }
    }
    const TensorInfo* fuse = find("dspark_fuse.weight", kTypeF32, 4, 4);
    f.payload(*fuse);
    const float* raw = reinterpret_cast<const float*>(f.data(*fuse));
    float al[16];
    for (int j = 0; j < 4; ++j) {
        double m = raw[j * 4], z = 0;
        for (int k = 1; k < 4; ++k) m = std::max(m, double(raw[j * 4 + k]));
        for (int k = 0; k < 4; ++k) z += std::exp(double(raw[j * 4 + k]) - m);
        for (int k = 0; k < 4; ++k) al[j * 4 + k] = float(std::exp(double(raw[j * 4 + k]) - m) / z);
    }
    e->ds_alpha_ = static_cast<float*>(e->dmalloc(sizeof(al), "the drafter"));
    ck(cudaMemcpy(e->ds_alpha_, al, sizeof(al), cudaMemcpyHostToDevice), "the drafter");
    e->ds_mask_ = f32("mask_embd.weight", E); e->ds_norm_ = f32("output_norm.weight", E);
    e->ds_mnorm_ = f32("dspark_norm.weight", E); e->ds_jb_ = f32("joint_proj.bias", 3 * R);
    e->ds_ob_ = f32("dspark_hidden_out.bias", E);
    {
        const TensorInfo* t = f.find("markov_w1.weight");
        if (!t || (t->type != kTypeBF16 && t->type != 12 && t->type != 14) ||
            (t->type != kTypeBF16 && R != 256))
            throw std::runtime_error(e->opt_.draft_model + ": unsupported markov_w1.weight");
        find("markov_w1.weight", t->type, R, V);
        uintptr_t p = reinterpret_cast<uintptr_t>(upload(t));
        e->ds_w1_ = reinterpret_cast<uint16_t*>(p | (t->type == 12 ? 1 : t->type == 14 ? 2 : 0));
    }
    {
        const uint64_t in = 2 * R + 2 * E;
        const TensorInfo* t = f.find("joint_proj.weight");
        if (!t || (t->type != kTypeBF16 && t->type != 12 && t->type != 14) ||
            (t->type != kTypeBF16 && (2 * R % 256 || E % 256)))
            throw std::runtime_error(e->opt_.draft_model + ": unsupported joint_proj.weight");
        find("joint_proj.weight", t->type, in, 3 * R);
        f.payload(*t);
        const size_t unit = t->type == kTypeBF16 ? 2 : (t->type == 12 ? 144 : 210);
        const auto bytes = [&](uint64_t n) { return t->type == kTypeBF16 ? size_t(n * unit) : size_t(n / 256 * unit); };
        const size_t sp_bytes = bytes(2 * R), e_bytes = bytes(E), row_bytes = bytes(in);
        const auto* w = reinterpret_cast<const uint8_t*>(f.data(*t));
        std::vector<uint8_t> sp(3 * R * sp_bytes), h(3 * R * e_bytes), c(3 * R * e_bytes);
        for (uint64_t o = 0; o < 3 * R; ++o) {
            std::memcpy(&sp[o * sp_bytes], w + o * row_bytes, sp_bytes);
            std::memcpy(&h[o * e_bytes], w + o * row_bytes + sp_bytes, e_bytes);
            std::memcpy(&c[o * e_bytes], w + o * row_bytes + sp_bytes + e_bytes, e_bytes);
        }
        const auto up = [&](const std::vector<uint8_t>& v, uint64_t n) {
            void* d = e->dmalloc(v.size(), "the drafter");
            ck(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice), "the drafter");
            return Dev{d, t->type, int(n), int(3 * R)};
        };
        if (t->type == kTypeBF16 || R != 256) {
            e->ds_wsp_ = up(sp, 2 * R);
        } else {
            const int count = 6 * R * R;
            // Expand only this 768 KiB hot projection; keep the vocabulary
            // table and the other projections compressed.
            const Dev packed = up(sp, 2 * R);
            auto* d = e->dmalloc(size_t(count) * sizeof(uint16_t), "the drafter's Markov projection");
            herd_ds_expand_bf16(packed.p, d, count, t->type, e->st_);
            ck(cudaGetLastError(), "dspark-q4km Markov projection");
            ck(cudaFree(packed.p), "the drafter's packed projection scratch");
            e->dev_allocs_.erase(std::find(e->dev_allocs_.begin(), e->dev_allocs_.end(), packed.p));
            e->ds_wsp_ = Dev{d, kTypeBF16, int(2 * R), int(3 * R)};
        }
        e->ds_wh_ = up(h, E);
        e->ds_wf_ = up(c, E);
    }
    {
        const TensorInfo* t = f.find("dspark_hidden_out.weight");
        if (!t || (t->type != kTypeBF16 && t->type != 12 && t->type != 14) ||
            (t->type != kTypeBF16 && R % 256))
            throw std::runtime_error(e->opt_.draft_model + ": unsupported dspark_hidden_out.weight");
        find("dspark_hidden_out.weight", t->type, R, E);
        e->ds_wt_ = static_cast<float*>(e->dmalloc(R * E * sizeof(float), "the drafter's fold scratch"));
        if (t->type == kTypeBF16) {
            f.payload(*t);
            const auto* w = reinterpret_cast<const uint16_t*>(f.data(*t));
            std::vector<float> wt(R * E);
            for (uint64_t i = 0; i < E; ++i) for (uint64_t r = 0; r < R; ++r) {
                const uint32_t bits = uint32_t(w[i * R + r]) << 16;
                std::memcpy(&wt[r * E + i], &bits, 4);
            }
            ck(cudaMemcpy(e->ds_wt_, wt.data(), wt.size() * sizeof(float), cudaMemcpyHostToDevice), "the drafter");
        } else {
            void* packed = upload(t);
            herd_ds_transpose_k(packed, e->ds_wt_, E, R, t->type, e->st_);
            ck(cudaGetLastError(), "dspark-q4km hidden_out transpose");
        }
    }
    e->ds_fold_ = Dev{e->dmalloc(V * (R / 32) * 34, "the drafter"), 8u, int(R), int(V)};
    e->ds_fold_b_ = static_cast<float*>(e->dmalloc(V * 4, "the drafter"));
    e->ds_ring_ = static_cast<float*>(e->dmalloc(size_t(Inkling2::kDsRing) * E * 4, "the drafter"));
    e->ds_prev_ = static_cast<int32_t*>(e->dmalloc(64, "the drafter"));
    e->ds_pick_ = static_cast<Likeliest*>(e->dmalloc(size_t(e->ds_block_) * sizeof(Likeliest), "the drafter"));
    e->ds_at_ = static_cast<long long*>(e->dmalloc((2 * Inkling2::kDsRows + 1) * sizeof(long long), "the drafter"));
    e->h_ds_row_ = static_cast<float*>(e->hmalloc(E * 4, "pinned memory"));
    e->h_ds_at_ = static_cast<long long*>(e->hmalloc((2 * Inkling2::kDsRows + 1) * sizeof(long long), "pinned memory"));
    e->ds_fold();
    const auto wt = std::find(e->dev_allocs_.begin(), e->dev_allocs_.end(), e->ds_wt_);
    if (wt == e->dev_allocs_.end()) throw std::runtime_error("dspark-q4km: fold scratch not owned");
    ck(cudaFree(e->ds_wt_), "the drafter's fold scratch");
    e->dev_allocs_.erase(wt);
    e->ds_wt_ = nullptr;
    if (const char* trace = std::getenv("HERD_DSPARK_TRACE"); trace && std::strcmp(trace, "1") == 0)
        std::fprintf(stderr, "[herd-dspark] compact=1\n");
    const bool screen_ok = (e->output_.type == 8u || e->output_.type == 12u || e->output_.type == 13u) &&
                           ds_screens(e->n_embd_, e->ds_rank_) && e->every_expert_fits();
    if (screen_ok) {
        const int64_t n = e->n_unpadded_;
        e->ds_head_sc_ = e->dmalloc(ds_screen_bytes(e->n_embd_, n), "the drafter");
        e->ds_fold_sc_ = e->dmalloc(ds_screen_bytes(e->ds_rank_, n), "the drafter");
        e->ds_fold_bp_ = static_cast<float*>(e->dmalloc(size_t(ds_screen_rows(n)) * 4, "the drafter"));
        ds_screen_pack(e->output_.p, e->n_embd_, n, e->ds_head_sc_, e->st_, e->output_.type);
        ds_screen_pack(e->ds_fold_.p, e->ds_rank_, n, e->ds_fold_sc_, e->st_, 8u);
        ds_screen_order(e->ds_fold_b_, n, e->ds_fold_bp_, e->st_);
        ck(cudaStreamSynchronize(cs(e->st_)), "the drafter's screen");
    }
}
int register_seams() {
    constexpr const char* symbol = "_ZN6strata4poly8Inkling27ds_loadEv";
    void* target = herd::resolve(symbol);
    if (!target) { std::fprintf(stderr, "[herd] dspark-q4km: missing %s\n", symbol); std::abort(); }
    (void)herd::add_for("dspark-q4km", "dspark-q4km.load", target, herd::raw(&load),
                        reinterpret_cast<void**>(&original_load), nullptr);
    constexpr const char* markov_symbol = "_ZN6strata4poly12ds_markov_inEPKfPKtPKiPfiPv";
    target = herd::resolve(markov_symbol);
    if (!target) { std::fprintf(stderr, "[herd] dspark-q4km: missing %s\n", markov_symbol); std::abort(); }
    (void)herd::add_for("dspark-q4km", "dspark-q4km.markov", target, herd::raw(&markov),
                        reinterpret_cast<void**>(&original_markov), nullptr);
    constexpr const char* fused_symbol = "_ZN6strata4poly15ds_markov_fusedEPKfPKtPKiS4_S2_S2_S2_PfS7_PviS8_";
    target = herd::resolve(fused_symbol);
    if (!target) { std::fprintf(stderr, "[herd] dspark-q4km: missing %s\n", fused_symbol); std::abort(); }
    (void)herd::add_for("dspark-q4km", "dspark-q4km.markov_fused", target, herd::raw(&fused),
                        reinterpret_cast<void**>(&original_fused), nullptr);
    return herd_dspark_register_partial();
}
}
HERD_MODULE(dspark_q4km, "dspark-q4km", "Compact K-quantized DSpark weights", nullptr, false, nullptr, register_seams, nullptr)
