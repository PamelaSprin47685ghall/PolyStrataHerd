#include <herd/patch.hpp>
#include "inkling2.hpp"
#include "runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strata;
using namespace strata::poly;
void (*original_load)(Inkling2*);

void load(Inkling2* e) {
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
    const uint64_t E = e->n_embd_, hq = uint64_t(e->n_head_) * e->head_dim_, kv = uint64_t(e->n_kv_) * e->head_dim_;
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
        L.cap = L.swa ? int64_t(e->ds_window_) + 64 : e->opt_.max_context + 64;
        L.keys = static_cast<uint16_t*>(e->dmalloc(size_t(L.cap) * cell, "the drafter's caches"));
        L.vals = static_cast<uint16_t*>(e->dmalloc(size_t(L.cap) * cell, "the drafter's caches"));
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
    e->ds_w1_ = static_cast<uint16_t*>(upload(find("markov_w1.weight", kTypeBF16, R, V)));
    {
        const uint64_t in = 2 * R + 2 * E;
        const TensorInfo* t = find("joint_proj.weight", kTypeBF16, in, 3 * R);
        f.payload(*t);
        const auto* w = reinterpret_cast<const uint16_t*>(f.data(*t));
        std::vector<uint16_t> sp(3 * R * 2 * R), h(3 * R * E), c(3 * R * E);
        for (uint64_t o = 0; o < 3 * R; ++o) {
            std::memcpy(&sp[o * 2 * R], w + o * in, 2 * R * 2);
            std::memcpy(&h[o * E], w + o * in + 2 * R, E * 2);
            std::memcpy(&c[o * E], w + o * in + 2 * R + E, E * 2);
        }
        const auto up = [&](const std::vector<uint16_t>& v, uint64_t n) {
            void* d = e->dmalloc(v.size() * 2, "the drafter");
            ck(cudaMemcpy(d, v.data(), v.size() * 2, cudaMemcpyHostToDevice), "the drafter");
            return Dev{d, kTypeBF16, int(n), int(3 * R)};
        };
        e->ds_wsp_ = up(sp, 2 * R); e->ds_wh_ = up(h, E); e->ds_wf_ = up(c, E);
    }
    {
        const TensorInfo* t = find("dspark_hidden_out.weight", kTypeBF16, R, E);
        f.payload(*t);
        const auto* w = reinterpret_cast<const uint16_t*>(f.data(*t));
        std::vector<float> wt(R * E);
        for (uint64_t i = 0; i < E; ++i) for (uint64_t r = 0; r < R; ++r) {
            const uint32_t bits = uint32_t(w[i * R + r]) << 16;
            std::memcpy(&wt[r * E + i], &bits, 4);
        }
        e->ds_wt_ = static_cast<float*>(e->dmalloc(wt.size() * 4, "the drafter"));
        ck(cudaMemcpy(e->ds_wt_, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice), "the drafter");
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
    return 1;
}
}
HERD_MODULE(dspark_q4km, "dspark-q4km", "Compact K-quantized DSpark weights", nullptr, false, nullptr, register_seams, nullptr)
