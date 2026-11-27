// Turbo3 integration for the pinned Qwen35 engine.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
#include <vector>
#include <strata/quant/fp16.hpp>
#endif
#include <herd/module.hpp>
#include <herd/patch.hpp>
#if defined(STRATA_USE_HIP)
#include <qwen35.hpp>
#include <runtime.hpp>
#include <turbo3_gpu.hpp>
#include <attention_gpu.hpp>

namespace {
using namespace strata::poly;
using Block = Qwen35::Block;
using Open = std::unique_ptr<Engine> (*)(const Options&);
Open original_open = nullptr;
std::unique_ptr<Engine> open_turbo(const Options& o) {
    if (o.kv_format != KvFmt::kQ8_0) throw std::runtime_error("turboquant-kv requires --kv q8_0");
    const Shards file(o.model);
    const auto* arch = file.get("general.architecture");
    if (!arch || arch->s != "qwen35moe")
        throw std::runtime_error("turboquant-kv supports only the qwen35moe architecture");
    auto engine = original_open(o);
    if (!dynamic_cast<Qwen35*>(engine.get())) throw std::runtime_error("turboquant-kv: engine is not Qwen35");
    return engine;
}
size_t key_row_size(const Qwen35* e) {
    const size_t width = size_t(e->n_kv_) * size_t(e->head_dim_);
    return width + width / 32 * sizeof(uint16_t);
}
bool diag_q8() {
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
    // Cache the selection: cache layout must not change during an engine's lifetime.
    static const bool enabled = [] {
        const char* value = std::getenv("HERD_TURBOQUANT_DIAG_Q8");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
#else
    return false;
#endif
}
bool value_q8(const Qwen35*, const Block&) { return diag_q8(); }
size_t value_row_size(const Qwen35* e, bool q8) { return q8 ? key_row_size(e) : size_t(e->n_kv_) * size_t(e->head_dim_) / 128 * 50; }
void store_value(const float* input, void* cache, int width, int64_t pos, int n,
                 const long long* at, void* stream, bool q8) {
    if (q8) herd::turbo3::store_key(input, cache, width, pos, n, at, 0, stream);
    else herd::turbo3::store(input, cache, width, pos, n, at, 0, stream);
}
void alloc_caches(Qwen35* e) {
    if (e->opt_.kv_format != KvFmt::kQ8_0) throw std::runtime_error("turboquant-kv requires --kv q8_0");
    if (e->head_dim_ != 256 || e->n_kv_ <= 0)
        throw std::runtime_error("turboquant-kv requires head_dim 256 and positive KV heads");
    if (e->n_head_ <= 0 || e->n_head_ % e->n_kv_)
        throw std::runtime_error("turboquant-kv requires positive attention heads divisible by KV heads");
    const size_t past = size_t(3) * e->conv_dim_, state = size_t(e->v_heads_) * e->s_dim_ * e->s_dim_;
    float* st = e->state_;
    for (int il = 0; il < (int)e->blocks_.size(); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il)) continue;
        if (b.gdn) { b.past = st; st += past; b.s = st; st += state; }
        else {
            b.k_codes = static_cast<int8_t*>(e->kv_alloc(key_row_size(e), 1));
            const size_t vr = value_row_size(e, value_q8(e, b));
            b.v_codes = static_cast<int8_t*>(e->kv_alloc(vr, 1));
            if (e->kv_ring() && !e->axes_) {
                b.h_k_codes = static_cast<int8_t*>(e->hmalloc(size_t(e->opt_.max_context) * key_row_size(e), "Q8 host keys"));
                b.h_v_codes = static_cast<int8_t*>(e->hmalloc(size_t(e->opt_.max_context) * vr, "host values"));
            }
        }
    }
    const size_t fewest = e->mask_ >= 0 ? std::min(e->opt_.window, e->rows_) : 1;
    // chunk_ shrinks with max_context while score_ grows with it: at 262144 the
    // upstream 16 Mi-float budget yields chunk_ = 4, so every launch covers four
    // tokens and all per-launch work repeats eight times more often than the
    // 32768 case (chunk_ = 32).  Two runs of the same 2000-token prompt measured
    // 650 vs 5030 resident_fused_split dispatches and prefill 1.152x vs 1.968x
    // of none.  Spend 128 Mi floats (512 MiB) to keep chunk_ = 32 at 262144.
    e->chunk_ = int(std::clamp<size_t>((size_t(128) << 20) / (size_t(e->n_head_) * e->opt_.max_context), fewest, size_t(e->rows_)));
    if (e->axes_) return;
    if (e->kv_ring()) {
        e->q4_stage_srows_ = e->kv_stage_rows();
        e->q4_stage_k_ = static_cast<block_q4_0*>(e->dmalloc(size_t(e->q4_stage_srows_) * key_row_size(e), "Q8 streamed key stage"));
        e->q4_stage_v_ = static_cast<block_q4_0*>(e->dmalloc(size_t(e->q4_stage_srows_) * value_row_size(e, diag_q8()), "streamed value stage"));
    }
    e->axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "a call's rotary positions"));
    e->h_axes_.resize(size_t(e->rows_) * 3);
}
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
// Test-only synchronous snapshot of the actual V input and the actual cache
// immediately after its store. Graph capture cannot accommodate host copies.
void diagnose_values(Qwen35* e, Block& b, int64_t pos, int n,
                     const float* input, const void* cache, int64_t physical, const long long* at, bool q8) {
    const char* enabled = std::getenv("HERD_TURBOQUANT_DIAG_V");
    if (!enabled || std::strcmp(enabled, "1") != 0 || n <= 0) return;
    if (e->recording_) {
        throw std::runtime_error("HERD_TURBOQUANT_DIAG_V=1 requires graphs disabled");
    }
    if (at) {
        long long actual;
        ck(cudaMemcpyAsync(&actual, at, sizeof(actual), cudaMemcpyDeviceToHost, cs(e->st_)),
           "turboquant V diagnostic position");
        ck(cudaStreamSynchronize(cs(e->st_)), "turboquant V diagnostic position synchronize");
        physical = pos = actual;
    }
    const int width = e->n_kv_ * e->head_dim_;
    const size_t bytes = size_t(width) * sizeof(float);
    float* decoded = nullptr;
    if (!q8) ck(cudaMalloc(reinterpret_cast<void**>(&decoded), bytes), "turboquant V diagnostic allocation");
    std::vector<float> src(width), dst(width);
    std::vector<uint8_t> packed(q8 ? key_row_size(e) : 0);
    // Limit output to the first row of every store, plus the last row when
    // different; this includes token zero even for multi-row prefill.
    for (int sample = 0; sample < (n > 1 ? 2 : 1); ++sample) {
        const int row = sample ? n - 1 : 0;
        ck(cudaMemcpyAsync(src.data(), input + size_t(row) * width, bytes,
                           cudaMemcpyDeviceToHost, cs(e->st_)), "turboquant V diagnostic input");
        if (q8) {
            const auto* p = static_cast<const uint8_t*>(cache) + size_t(physical + row) * packed.size();
            ck(cudaMemcpyAsync(packed.data(), p, packed.size(), cudaMemcpyDeviceToHost, cs(e->st_)),
               "turboquant V diagnostic output");
        } else {
            herd::turbo3::gather(cache, decoded, width, physical + row, 1, e->st_);
            ck(cudaMemcpyAsync(dst.data(), decoded, bytes, cudaMemcpyDeviceToHost, cs(e->st_)),
               "turboquant V diagnostic output");
        }
        ck(cudaStreamSynchronize(cs(e->st_)), "turboquant V diagnostic synchronize");
        if (q8) {
            for (int i = 0; i < width; ++i) {
                uint16_t scale;
                std::memcpy(&scale, packed.data() + width + size_t(i / 32) * sizeof(scale), sizeof(scale));
                dst[i] = static_cast<int8_t>(packed[i]) * strata::quant::fp16_to_fp32(scale);
            }
        }
        double in2 = 0, out2 = 0, err2 = 0, dot = 0;
        float inmax = 0, outmax = 0, errmax = 0;
        int nonfinite = 0;
        for (int i = 0; i < width; ++i) {
            const float x = src[i], y = dst[i];
            if (!std::isfinite(x) || !std::isfinite(y)) { ++nonfinite; continue; }
            const double d = double(y) - x;
            in2 += double(x) * x; out2 += double(y) * y; err2 += d * d; dot += double(x) * y;
            inmax = std::max(inmax, std::fabs(x)); outmax = std::max(outmax, std::fabs(y));
            errmax = std::max(errmax, float(std::fabs(d)));
        }
        const auto layer = &b - e->blocks_.data();
        std::fprintf(stderr, "turboquant-v format=%s layer=%td pos=%lld physical=%lld width=%d nonfinite=%d "
                     "input_rms=%.9g decoded_rms=%.9g error_rms=%.9g relative_l2=%.9g "
                     "cosine=%.9g input_max=%.9g decoded_max=%.9g error_max=%.9g\n",
                     q8 ? "q8" : "turbo3", layer, static_cast<long long>(pos + row), static_cast<long long>(physical + row),
                     width, nonfinite, std::sqrt(in2 / width), std::sqrt(out2 / width),
                     std::sqrt(err2 / width), in2 > 0 ? std::sqrt(err2 / in2) : (err2 ? INFINITY : 0.0),
                     in2 > 0 && out2 > 0 ? dot / std::sqrt(in2 * out2) : 0.0,
                     inmax, outmax, errmax);
    }
    if (decoded) ck(cudaFree(decoded), "turboquant V diagnostic free");
}
#else
void diagnose_values(Qwen35*, Block&, int64_t, int, const float*, const void*, int64_t, const long long*, bool) {}
#endif
void attn_store(Qwen35* e, Block& b, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    const int width = e->n_kv_ * e->head_dim_;
    const int ring = e->kv_ring();
    const bool q8 = value_q8(e, b);
    if (!ring) {
        herd::turbo3::store_key(e->k_, b.k_codes, width, pos, n, at, 0, e->st_);
        store_value(e->v_, b.v_codes, width, pos, n, at, e->st_, q8);
        diagnose_values(e, b, pos, n, e->v_, b.v_codes, pos, at, q8);
        return;
    }
    if (at) throw std::logic_error("turboquant-kv: streamed attention cannot be graph recorded");
    const size_t kr = key_row_size(e), vr = value_row_size(e, q8);
    for (int i = 0; i < n;) {
        const int slot = int((pos + i) % ring);
        const int m = std::min(n - i, ring - slot);
        herd::turbo3::store_key(e->k_ + size_t(i) * width, b.k_codes, width, slot, m, nullptr, 0, e->st_);
        store_value(e->v_ + size_t(i) * width, b.v_codes, width, slot, m, nullptr, e->st_, q8);
        diagnose_values(e, b, pos + i, m, e->v_ + size_t(i) * width, b.v_codes, slot, nullptr, q8);
        ck(cudaMemcpyAsync(b.h_k_codes + size_t(pos + i) * kr, b.k_codes + size_t(slot) * kr,
                           size_t(m) * kr, cudaMemcpyDeviceToHost, cs(e->st_)), "Q8 save ring keys");
        ck(cudaMemcpyAsync(b.h_v_codes + size_t(pos + i) * vr, b.v_codes + size_t(slot) * vr,
                           size_t(m) * vr, cudaMemcpyDeviceToHost, cs(e->st_)), "save ring values");
        i += m;
    }
}
void attn_rows(Qwen35* e, Block& b, int, int n) {
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    const size_t kv = size_t(e->n_kv_) * e->head_dim_, hq = size_t(e->n_head_) * e->head_dim_;
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    const bool q8 = value_q8(e, b);
    for (int i = 0, m; i < n; i += m) {
        const auto& r = e->rows_of_[i];
        m = i + 1 < n && e->rows_of_[i + 1].seq == r.seq ? 2 : 1;
        const long long* at = e->at_ + 2 * i;
        head_norm_rope(e->qg_ + 2 * i * hq, 2 * e->head_dim_, fp(b.q_norm), e->q_ + i * hq,
                       e->head_dim_, e->n_head_, e->n_rot_, e->theta_scale_, 0, m, e->rms_eps_, e->st_, nullptr, nullptr, e->sections_, at + 1);
        head_norm_rope(e->kraw_ + i * kv, e->head_dim_, fp(b.k_norm), e->k_ + i * kv,
                       e->head_dim_, e->n_kv_, e->n_rot_, e->theta_scale_, 0, m, e->rms_eps_, e->st_, nullptr, nullptr, e->sections_, at + 1);
        void* keys = e->seq_buf(r.seq, b.k_codes);
        void* vals = e->seq_buf(r.seq, b.v_codes);
        herd::turbo3::store_key(e->k_ + i * kv, keys, int(kv), r.pos, m, at, 0, e->st_);
        store_value(e->v_ + i * kv, vals, int(kv), r.pos, m, at, e->st_, q8);
        diagnose_values(e, b, r.pos, m, e->v_ + i * kv, vals, r.pos, at, q8);
        const int64_t keep = e->pos_; e->pos_ = r.pos;
        const int room = e->room(m); e->pos_ = keep;
        herd::turbo3::attend(e->q_ + i * hq, keys, vals, e->att_ + i * hq,
                             e->head_dim_, e->n_head_, e->n_kv_, r.pos, m, false, at, room, scale, e->st_, q8,
                             e->score_, e->chunk_, e->opt_.max_context);
    }
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}
void streamed_attn(Qwen35* e, Block& b, int64_t pos, int n, bool whole) {
    const int ring = e->kv_ring();
    const int64_t end = pos + n, cold = std::max<int64_t>(0, end - ring);
    const bool q8 = value_q8(e, b);
    const size_t kr = key_row_size(e), vr = value_row_size(e, q8);
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    bool first = true;
    for (int64_t p = 0; p < end;) {
        const void* keys;
        const void* vals;
        int count;
        if (p < cold) {
            count = int(std::min<int64_t>(cold - p, e->q4_stage_srows_));
            ck(cudaMemcpyAsync(e->q4_stage_k_, b.h_k_codes + size_t(p) * kr, size_t(count) * kr,
                               cudaMemcpyHostToDevice, cs(e->st_)), "Q8 stage keys");
            ck(cudaMemcpyAsync(e->q4_stage_v_, b.h_v_codes + size_t(p) * vr, size_t(count) * vr,
                               cudaMemcpyHostToDevice, cs(e->st_)), "stage values");
            keys = e->q4_stage_k_; vals = e->q4_stage_v_;
        } else {
            const int slot = int(p % ring);
            count = int(std::min<int64_t>(end - p, ring - slot));
            keys = b.k_codes + size_t(slot) * kr;
            vals = b.v_codes + size_t(slot) * vr;
        }
        herd::turbo3::attend_chunk(e->q_, keys, vals, e->att_, e->part_ml_, e->head_dim_, e->n_head_,
                                    e->n_kv_, pos, n, whole, p, count, first, p + count == end, scale, e->st_, q8);
        first = false;
        p += count;
    }
}
void run_attn(Qwen35* e, Block& b, int il, int64_t pos, int n, bool whole) {
    if (e->rows_of_) { attn_rows(e, b, il, n); return; }
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    head_norm_rope(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    attn_store(e, b, pos, n);
    if (e->kv_ring()) streamed_attn(e, b, pos, n, whole);
    else herd::turbo3::attend(e->q_, b.k_codes, b.v_codes, e->att_, e->head_dim_, e->n_head_, e->n_kv_,
                              pos, n, whole, at, at ? e->room(n) : 0, 1.f / std::sqrt(float(e->head_dim_)), e->st_, value_q8(e, b),
                              e->score_, e->chunk_, e->opt_.max_context);
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}
void attn(Qwen35* e, Block& b, int il, int64_t pos, int n) { run_attn(e, b, il, pos, n, false); }
void attn_block(Qwen35* e, Block& b, int il, int64_t pos, int n) { run_attn(e, b, il, pos, n, true); }
size_t card_row_bytes(const Qwen35* e) {
    size_t bytes = 0;
    for (size_t il = 0; il < e->blocks_.size(); ++il) {
        const auto& b = e->blocks_[il];
        if (!b.gdn && e->runs(int(il))) bytes += key_row_size(e) + value_row_size(e, value_q8(e, b));
    }
    return bytes;
}
void save_card_rows(Qwen35* e, int64_t first, int64_t n, uint8_t* dst) {
    if (diag_q8()) throw std::logic_error("turboquant-kv: Q8 diagnostic sessions cannot be saved");
    if (first < 0 || n < 0 || first > e->opt_.max_context || n > e->opt_.max_context - first)
        throw std::logic_error("turboquant-kv save_rows: rows outside context");
    ck(cudaStreamSynchronize(cs(e->st_)), "turboquant-kv save rows");
    const size_t kr = key_row_size(e), kb = size_t(n) * kr;
    if (!n) return;
    for (const auto& b : e->blocks_) if (b.k_codes) {
        const size_t vr = value_row_size(e, value_q8(e, b)), vb = size_t(n) * vr;
        if (e->kv_ring()) {
            std::memcpy(dst, b.h_k_codes + size_t(first) * kr, kb); dst += kb;
            std::memcpy(dst, b.h_v_codes + size_t(first) * vr, vb); dst += vb;
        } else {
            ck(cudaMemcpy(dst, b.k_codes + size_t(first) * kr, kb, cudaMemcpyDeviceToHost), "turboquant-kv save keys"); dst += kb;
            ck(cudaMemcpy(dst, b.v_codes + size_t(first) * vr, vb, cudaMemcpyDeviceToHost), "turboquant-kv save values"); dst += vb;
        }
    }
}
void sync_hot_ring(Qwen35* e, int64_t end) {
    const int ring = e->kv_ring();
    if (!ring || end <= 0) return;
    e->cover(end);
    const size_t kr = key_row_size(e);
    for (const auto& b : e->blocks_) if (b.k_codes) {
        const size_t vr = value_row_size(e, value_q8(e, b));
        for (int64_t p = std::max<int64_t>(0, end - ring); p < end;) {
            const int slot = int(p % ring);
            const int n = int(std::min<int64_t>(end - p, ring - slot));
            ck(cudaMemcpyAsync(b.k_codes + size_t(slot) * kr, b.h_k_codes + size_t(p) * kr,
                               size_t(n) * kr, cudaMemcpyHostToDevice, cs(e->st_)), "Q8 restore keys");
            ck(cudaMemcpyAsync(b.v_codes + size_t(slot) * vr, b.h_v_codes + size_t(p) * vr,
                               size_t(n) * vr, cudaMemcpyHostToDevice, cs(e->st_)), "restore values");
            p += n;
        }
    }
}
void load_extra(Qwen35* e, const uint8_t*, int64_t pos) { sync_hot_ring(e, pos); }
void prefetch_layer(Qwen35*, int, int) { /* Copies on the compute stream, never upstream Q8 staging. */ }
void load_card_rows(Qwen35* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (diag_q8()) throw std::logic_error("turboquant-kv: Q8 diagnostic sessions cannot be restored");
    if (from < 0 || count < 0 || first < from || n < 0 || first - from > count ||
        n > count - (first - from) || first > e->opt_.max_context || n > e->opt_.max_context - first)
        throw std::logic_error("turboquant-kv load_rows: rows outside saved range");
    e->cover(first + n);
    ck(cudaStreamSynchronize(cs(e->st_)), "turboquant-kv load rows");
    const size_t kr = key_row_size(e);
    const size_t kb = size_t(n) * kr, ks = size_t(first - from) * kr, ka = size_t(count) * kr;
    if (!n) return;
    for (const auto& b : e->blocks_) if (b.k_codes) {
        const size_t vr = value_row_size(e, value_q8(e, b));
        const size_t vb = size_t(n) * vr, vs = size_t(first - from) * vr, va = size_t(count) * vr;
        if (e->kv_ring()) {
            std::memcpy(b.h_k_codes + size_t(first) * kr, src + ks, kb); src += ka;
            std::memcpy(b.h_v_codes + size_t(first) * vr, src + vs, vb); src += va;
        } else {
            ck(cudaMemcpy(b.k_codes + size_t(first) * kr, src + ks, kb, cudaMemcpyHostToDevice), "turboquant-kv load keys"); src += ka;
            ck(cudaMemcpy(b.v_codes + size_t(first) * vr, src + vs, vb, cudaMemcpyHostToDevice), "turboquant-kv load values"); src += va;
        }
    }
    if (e->kv_ring()) sync_hot_ring(e, first + n);
}
void* origins[11] = {};
int register_seams() {
    struct Entry { const char* name; const char* symbol; void* replacement; };
    const Entry entries[] = {
        {"turboquant-kv.open", "_ZN6strata4poly6Engine4openERKNS0_7OptionsE", herd::raw(&open_turbo)},
        {"turboquant-kv.alloc_caches", "_ZN6strata4poly6Qwen3512alloc_cachesEv", herd::raw(&alloc_caches)},
        {"turboquant-kv.attn_store", "_ZN6strata4poly6Qwen3510attn_storeERNS1_5BlockEli", herd::raw(&attn_store)},
        {"turboquant-kv.attn", "_ZN6strata4poly6Qwen354attnERNS1_5BlockEili", herd::raw(&attn)},
        {"turboquant-kv.attn_block_pass", "_ZN6strata4poly6Qwen3515attn_block_passERNS1_5BlockEili", herd::raw(&attn_block)},
        {"turboquant-kv.attn_rows", "_ZN6strata4poly6Qwen359attn_rowsERNS1_5BlockEii", herd::raw(&attn_rows)},
        {"turboquant-kv.card_row_bytes", "_ZNK6strata4poly6Qwen3514card_row_bytesEv", herd::raw(&card_row_bytes)},
        {"turboquant-kv.save_card_rows", "_ZN6strata4poly6Qwen3514save_card_rowsEllPh", herd::raw(&save_card_rows)},
        {"turboquant-kv.load_card_rows", "_ZN6strata4poly6Qwen3514load_card_rowsEPKhllll", herd::raw(&load_card_rows)},
        {"turboquant-kv.load_extra", "_ZN6strata4poly6Qwen3510load_extraEPKhl", herd::raw(&load_extra)},
        {"turboquant-kv.prefetch_layer", "_ZN6strata4poly6Qwen3514prefetch_layerEii", herd::raw(&prefetch_layer)},
    };
    for (size_t i = 0; i < std::size(entries); ++i) {
        void* target = herd::resolve(entries[i].symbol);
        if (!target) { std::fprintf(stderr, "turboquant-kv: required symbol %s not found (strata-poly required)\n", entries[i].symbol); std::abort(); }
        void** origin = i == 0 ? reinterpret_cast<void**>(&original_open) : &origins[i];
        (void)herd::add_for("turboquant-kv", entries[i].name, target, entries[i].replacement, origin, nullptr);
    }
    return int(std::size(entries));
}
void preflight() {}
}
#else
namespace {
void preflight() { std::fprintf(stderr, "turboquant-kv requires a HIP build of strata-poly\n"); std::abort(); }
int register_seams() { return 0; }
}
#endif
HERD_MODULE(turboquant_kv, "turboquant-kv", "Q8 key and Turbo3 value Qwen35 KV cache", nullptr, false,
            preflight, register_seams, nullptr)
