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
#include <turbo4_gpu.hpp>
#include <attention_gpu.hpp>

namespace {
using namespace strata::poly;
using Block = Qwen35::Block;
using Open = std::unique_ptr<Engine> (*)(const Options&);
Open original_open = nullptr;

// Defined below with the HERD_TQ_KV accessors; declared here because the layout banner in
// open_turbo() prints which cache form is live before the engine is opened.
bool is_turbo4();

std::unique_ptr<Engine> open_turbo(const Options& o) {
    // --kv keeps its upstream meaning: the engine still sees q8_0 for its own checks.
    // HERD_TQ_KV, not --kv, selects the byte layout this module keeps in that cache.
    static const char* const kLayout = [] {
        std::fprintf(stderr, "[herd] turboquant-kv: HERD_TQ_KV=%s\n",
                     is_turbo4() ? "turbo4k3v (4-bit keys, 3-bit values)"
                                 : "turbo3v (q8 keys, 3-bit values)");
        return "";
    }();
    (void)kLayout;
    if (o.kv_format != KvFmt::kQ8_0)
        throw std::runtime_error("turboquant-kv requires --kv q8_0 (the layout comes from HERD_TQ_KV)");
    const Shards file(o.model);
    const auto* arch = file.get("general.architecture");
    if (!arch || arch->s != "qwen35moe")
        throw std::runtime_error("turboquant-kv supports only the qwen35moe architecture");
    auto engine = original_open(o);
    if (!dynamic_cast<Qwen35*>(engine.get())) throw std::runtime_error("turboquant-kv: engine is not Qwen35");
    return engine;
}

// The key cache is two arrays, as the engine's own Q8_0 cache is: codes_row bytes of
// int8 codes a row and scales_row bytes of FP16 scales a row.  A pair of them is what
// store_q8_at() writes and what Kvq8{codes, scales, 0, 0} reads, so every attention path
// that takes Kvq8 sees rs = ss = 0: neither strided, and both the FP32 gemm_q8 shape and
// the half path stay open.  One interleaved 544-byte row would close them both.
size_t codes_row(const Qwen35* e) { return size_t(e->n_kv_) * size_t(e->head_dim_); }
size_t scales_row(const Qwen35* e) {
    return size_t(e->n_kv_) * (size_t(e->head_dim_) / 32) * sizeof(uint16_t);
}
// Only the diagnostic Q8 value cache uses an interleaved row: store_key() writes
// width int8 codes followed by width/32 FP16 scales in the one row it is given.
size_t key_row_size(const Qwen35* e) { return codes_row(e) + scales_row(e); }

// HERD_TQ_KV names the cache layout, so --kv says what upstream says and nothing else.
//
//   unset / none  no seam at all: the binary is the unpatched engine, bit for bit
//   turbo3v       upstream-form Q8_0 keys + 3-bit V (what build-turbo measured)
//   turbo4k3v     4-bit keys in the rotated basis + 3-bit V
//
// An unrecognised value aborts in preflight(), before a seam is installed, so a typo
// can never fall back to a different layout silently.
enum class TqKv { kUnset, kTurbo3V, kTurbo4K3V };

TqKv tq_kv() {
    static const TqKv mode = [] {
        const char* v = std::getenv("HERD_TQ_KV");
        if (!v || !*v || std::strcmp(v, "none") == 0) return TqKv::kUnset;
        if (std::strcmp(v, "turbo3v") == 0) return TqKv::kTurbo3V;
        if (std::strcmp(v, "turbo4k3v") == 0) return TqKv::kTurbo4K3V;
        std::fprintf(stderr, "[herd] turboquant-kv: invalid HERD_TQ_KV='%s' (expected none|turbo3v|turbo4k3v)\n", v);
        std::abort();
    }();
    return mode;
}
bool is_turbo4() { return tq_kv() == TqKv::kTurbo4K3V; }

// Bytes of one layer's key row.  Turbo4 keys are width/128 blocks of 66 bytes with the
// block scale inside them, so the Q8 pair (codes + scales) becomes one array.
size_t key_row_bytes(const Qwen35* e) {
    return is_turbo4() ? size_t(e->n_kv_) * size_t(e->head_dim_) / 128 * herd::turbo4::kBlockBytes
                       : codes_row(e) + scales_row(e);
}

// No layout tag is written into a saved blob, because the row width already carries the
// layout and upstream compares it before a byte of payload is trusted: conversations.hpp
// read_start() rejects the file when Saved.row_bytes != Engine::row_bytes(), and main.cpp
// binds that same width into the file's expected values.  A row is 1088 bytes for native
// q8_0 keys, 744 for turbo3v (544 key pair + 200 value) and 464 for turbo4k3v (264 key
// blocks + 200 value), so a blob of one layout can never be restored under another.
//
// An in-band tag is not available: conversations.hpp allocates exactly per * row bytes and
// writes exactly m * row of them, so eight extra bytes must be either an overflow or a
// truncated tail.  The payload stays exactly n * card_row_bytes() and the width does the
// guarding.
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
// Turbo3 V rows are 50 bytes per 128 values, so n_kv * head_dim / 128 blocks a row.
size_t value_row_size(const Qwen35* e, bool q8) {
    return q8 ? key_row_size(e) : size_t(e->n_kv_) * size_t(e->head_dim_) / 128 * 50;
}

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
    // The streamed cache keeps one row of keys and one of values on the card and the rest in
    // pinned RAM, and its attention reads those staged rows.  The paths below (split key
    // arrays, the GEMM prompt batch, split-K decode) are not wired for it, and a silent
    // fallback would read the wrong rows, so refuse the combination outright.
    if (e->kv_ring() > 0)
        throw std::runtime_error("turboquant-kv does not support --kv-resident: use a resident cache");
    const size_t past = size_t(3) * e->conv_dim_, state = size_t(e->v_heads_) * e->s_dim_ * e->s_dim_;
    float* st = e->state_;
    for (int il = 0; il < (int)e->blocks_.size(); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il)) continue;
        if (b.gdn) { b.past = st; st += past; b.s = st; st += state; }
        else {
            if (is_turbo4()) {
                // One array of 4-bit blocks; the Q8 scale array does not exist, and every
                // reader of k_scales is behind is_turbo4() here.
                b.k_codes = static_cast<int8_t*>(e->kv_alloc(key_row_bytes(e), 1));
                b.k_scales = nullptr;
            } else {
                b.k_codes = static_cast<int8_t*>(e->kv_alloc(codes_row(e), 1));
                b.k_scales = static_cast<uint16_t*>(e->kv_alloc(scales_row(e), 1));
            }
            b.v_codes = static_cast<int8_t*>(e->kv_alloc(value_row_size(e, value_q8(e, b)), 1));
        }
    }
    const size_t fewest = e->mask_ >= 0 ? std::min(e->opt_.window, e->rows_) : 1;
    // 16 Mi floats, the engine's own budget: chunk_ = 4 at 262144, so score_ costs 64 MiB.
    // Raising it to 128 Mi floats to keep chunk_ = 32 bought a dispatch count (5030 -> 650)
    // measured at about 3 ms, and paid 438 MiB of the scratch arena, which is the expert
    // cache's arena too: 10179 resident experts became 9798, and the trace showed +142
    // Engine::moe_add() calls per 64 tokens (axpy in the eager section, each after a
    // 0.5 ms stall) for +0.91 ms/token.  The smaller budget is upstream's own and costs
    // only launches, so it stays.
    e->chunk_ = int(std::clamp<size_t>((size_t(16) << 20) / (size_t(e->n_head_) * e->opt_.max_context),
                                       fewest, size_t(e->rows_)));
    if (e->axes_) return;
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

// Two thin wrappers so the Turbo4 calls below read at their use sites without a second
// conditional each; both declare their arguments exactly as turbo4_gpu.hpp does.
void herdr_turbo4_slow_store(const float* input, int8_t* blocks, int width, int64_t pos, int rows,
                             const long long* at, void* stream) {
    herd::turbo4::store_key(input, blocks, width, pos, rows, at, stream);
}
void herdr_turbo4_rotate(float* x, int width, int rows, void* stream) {
    herd::turbo4::rotate_query(x, width, rows, stream);
}

// The key rows go through the engine's own Q8_0 store (the same call qwen35.cpp makes),
// so the codes and the scales land exactly where store_q8_at() and Kvq8 expect them.
void store_key_rows(const float* input, int8_t* codes, uint16_t* scales, int width, int64_t pos, int n,
                    const long long* at, void* stream, size_t rs) {
    if (at) store_q8_at(input, codes, scales, width, at, n, 0, stream, rs);
    else store_q8(input, codes, scales, width, pos, n, stream, rs);
}

void attn_store(Qwen35* e, Block& b, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    const int width = e->n_kv_ * e->head_dim_;
    const bool q8 = value_q8(e, b);
    if (is_turbo4()) herd::turbo4::store_key(e->k_, b.k_codes, width, pos, n, at, e->st_);
    else store_key_rows(e->k_, b.k_codes, b.k_scales, width, pos, n, at, e->st_, e->kv_rs_);
    store_value(e->v_, b.v_codes, width, pos, n, at, e->st_, q8);
    diagnose_values(e, b, pos, n, e->v_, b.v_codes, pos, at, q8);
}

// Floats one step row claims in the scratch: its split records, or the two score
// planes the short-context fast path stages when the visible cache is small enough
// for them.  One function so the pre-scan and the assignment cannot disagree.
static size_t row_floats(const Qwen35* e, int m, int keys) {
    const size_t heads = size_t(e->n_head_);
    const size_t records = size_t(m) * heads * size_t(herd::turbo3::split_record_floats(keys));
    if (keys > 4096) return records;
    int splits = (keys + 127) / 128;
    if (splits < 1) splits = 1;
    if (splits > 8) splits = 8;
    const size_t fast = size_t(2) * size_t(m) * heads * size_t(keys) +
                        size_t(m) * heads * size_t(splits * 258);
    return fast > records ? fast : records;
}

// A step's rows, each of its own sequence: every row's turn and store in one launch each
// (head_norm_rope_rows, store_q8_rows, turbo3::store_rows), then every sequence's attention
// in one launch (turbo3::attend_seqs_turbo3), as the engine does with attend_seqs().
void attn_rows(Qwen35* e, Block& b, int, int n) {
    const long long* at = e->at_;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    const size_t kv = size_t(e->n_kv_) * e->head_dim_, hq = size_t(e->n_head_) * e->head_dim_;
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    const bool q8 = value_q8(e, b);
    // The batched path needs one private split-record block a sequence; when the
    // scratch cannot hold them the per-sequence loop below still runs, only slower.
    const size_t score_floats = size_t(e->chunk_) * size_t(e->n_head_) * size_t(e->opt_.max_context);
    size_t score_need = 0;
    for (int i = 0, m; i < n; i += m) {
        const auto& r = e->rows_of_[i];
        m = i + 1 < n && e->rows_of_[i + 1].seq == r.seq ? 2 : 1;
        const int64_t keep = e->pos_;
        e->pos_ = r.pos;
        const int sized = e->room(m);
        e->pos_ = keep;
        // A token owns its own split records, so a step of m rows needs m of them.
        // The short-context fast path also stages two score planes, so the row is
        // sized for whichever of the two is larger and a path switch needs no copy.
        score_need += row_floats(e, m, sized);
    }
    if (!q8 && at && n <= RowCaches::kMax && score_need <= score_floats) {
        head_norm_rope_rows(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                            e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
        head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                            e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
        RowCaches keys;
        herd::turbo3::Turbo3RowCaches vals;
        herd::turbo4::Turbo4RowCaches keys4;
        for (int r = 0; r < n; ++r) {
            void* krow = e->seq_buf(e->rows_of_[r].seq, b.k_codes);
            keys4.blocks[r] = krow;
            if (!is_turbo4()) {
                keys.codes[r] = static_cast<int8_t*>(krow);
                keys.scales[r] = static_cast<uint16_t*>(e->seq_buf(e->rows_of_[r].seq, b.k_scales));
            }
            vals.blocks[r] = e->seq_buf(e->rows_of_[r].seq, b.v_codes);
        }
        if (is_turbo4()) {
            // One 4-bit block array a row, then one rotation of the whole grouped query:
            // every key is stored in the rotated basis the rotation moves the query into.
            herd::turbo4::store_key_rows(e->k_, keys4, (int)kv, n, at, e->st_);
            herd::turbo4::rotate_query(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        } else {
            store_q8_rows(e->k_, keys, (int)kv, at, n, e->st_);
        }
        herd::turbo3::store_rows(e->v_, vals, (int)kv, n, at, e->st_);
        herd::turbo3::Turbo3Seqs seqs;
        float* score_at = e->score_;
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = i + 1 < n && e->rows_of_[i + 1].seq == r.seq ? 2 : 1;
            const int64_t keep = e->pos_;
            e->pos_ = r.pos;
            const int sized = e->room(m);
            e->pos_ = keep;
            auto& row = seqs.row[seqs.n++];
            row.q = e->q_ + i * hq;
            row.out = e->att_ + i * hq;
            if (is_turbo4()) {
                row.k_codes = static_cast<const int8_t*>(keys4.blocks[i]);
                row.k_scales = nullptr;
                row.k_turbo4 = true;
            } else {
                row.k_codes = keys.codes[i];
                row.k_scales = keys.scales[i];
            }
            row.v_blocks = static_cast<const uint8_t*>(vals.blocks[i]);
            row.at = at + 2 * i;
            row.keys = sized;
            row.tokens = m;
            const size_t floats = row_floats(e, m, sized);
            row.score = score_at;
            row.wt = nullptr;
            row.score_stride = int(floats / size_t(e->n_head_));
            score_at += floats;
        }
        herd::turbo3::attend_seqs_turbo3(seqs, e->head_dim_, e->n_head_, e->n_kv_, scale, e->st_);
        mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
        e->lin(b.wo, e->att_, e->ao_, n);
        return;
    }
    // The diagnostic Q8 value cache, or more rows than RowCaches holds: a sequence at a time.
    for (int i = 0, m; i < n; i += m) {
        const auto& r = e->rows_of_[i];
        m = i + 1 < n && e->rows_of_[i + 1].seq == r.seq ? 2 : 1;
        const long long* ai = at + 2 * i;
        head_norm_rope(e->qg_ + 2 * i * hq, 2 * e->head_dim_, fp(b.q_norm), e->q_ + i * hq,
                       e->head_dim_, e->n_head_, e->n_rot_, e->theta_scale_, 0, m, e->rms_eps_, e->st_, nullptr,
                       nullptr, e->sections_, ai + 1);
        head_norm_rope(e->kraw_ + i * kv, e->head_dim_, fp(b.k_norm), e->k_ + i * kv,
                       e->head_dim_, e->n_kv_, e->n_rot_, e->theta_scale_, 0, m, e->rms_eps_, e->st_, nullptr,
                       nullptr, e->sections_, ai + 1);
        auto* kc = static_cast<int8_t*>(e->seq_buf(r.seq, b.k_codes));
        auto* ks = is_turbo4() ? nullptr : static_cast<uint16_t*>(e->seq_buf(r.seq, b.k_scales));
        void* vc = e->seq_buf(r.seq, b.v_codes);
        if (is_turbo4()) {
            herdr_turbo4_slow_store(e->k_ + i * kv, kc, (int)kv, r.pos, m, ai, e->st_);
            herdr_turbo4_rotate(e->q_ + i * hq, e->n_head_ * e->head_dim_, m, e->st_);
        } else {
            store_key_rows(e->k_ + i * kv, kc, ks, (int)kv, r.pos, m, ai, e->st_, e->kv_rs_);
        }
        store_value(e->v_ + i * kv, vc, (int)kv, r.pos, m, ai, e->st_, q8);
        diagnose_values(e, b, r.pos, m, e->v_ + i * kv, vc, r.pos, ai, q8);
        const int64_t keep = e->pos_;
        e->pos_ = r.pos;
        const int room = e->room(m);
        e->pos_ = keep;
        herd::turbo3::attend_split_k_decode(e->q_ + i * hq, kc, ks, static_cast<const uint8_t*>(vc),
                                            e->att_ + i * hq, e->head_dim_, e->n_head_, e->n_kv_, r.pos, m, false,
                                            scale, e->st_, q8, e->score_, 0, e->opt_.max_context, ai, room,
                                            is_turbo4());
    }
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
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
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    const size_t score_floats = size_t(e->chunk_) * size_t(e->n_head_) * size_t(e->opt_.max_context);
    const bool q8 = value_q8(e, b);
    if (n >= kStageRows) {
        // A prompt batch, through the FP32 gemm_q8 shape the engine's own own-path uses: the
        // keys are multiplied as codes (no dequantise step, no workspace) and the values as
        // centroids in the rotated basis, with one inverse rotation on the output.
        if (at) throw std::logic_error("turboquant-kv: a recorded prompt batch is not supported");
        if (q8) throw std::logic_error("turboquant-kv: the Q8 value diagnostic cannot run a prompt batch");
        herd::turbo3::attend_prefill_turbo3(e->q_, b.k_codes, b.k_scales, reinterpret_cast<const uint8_t*>(b.v_codes),
                                            e->att_, e->head_dim_, e->n_head_, e->n_kv_, pos, n, whole, scale,
                                            e->mask_ >= 0 ? e->opt_.window : 0, 0, false, e->blas_, e->score_,
                                            score_floats, nullptr, 0, e->st_, is_turbo4());
    } else {
        // The keys of a 4-bit cache live in the encoder's rotated basis, so the query has
        // to enter that basis before it meets them; T is orthogonal, so no key is
        // inverse-rotated.  This is unconditional on q8: the Q8 diagnostic changes only
        // the value format, and a 4-bit key row still needs a rotated query.
        if (is_turbo4())
            herd::turbo4::rotate_query(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        herd::turbo3::attend_split_k_decode(e->q_, b.k_codes, b.k_scales, reinterpret_cast<const uint8_t*>(b.v_codes),
                                            e->att_, e->head_dim_, e->n_head_, e->n_kv_, pos, n, whole, scale,
                                            e->st_, q8, e->score_, 0, e->opt_.max_context, at,
                                            at ? e->room(n) : 0, is_turbo4());
    }
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}
void attn(Qwen35* e, Block& b, int il, int64_t pos, int n) { run_attn(e, b, il, pos, n, false); }
void attn_block(Qwen35* e, Block& b, int il, int64_t pos, int n) { run_attn(e, b, il, pos, n, true); }

size_t card_row_bytes(const Qwen35* e) {
    size_t bytes = 0;
    for (size_t il = 0; il < e->blocks_.size(); ++il) {
        const auto& b = e->blocks_[il];
        // key_row_bytes() is the Q8 pair (544) for turbo3v and one 4-bit block array
        // (264) for turbo4k3v, so the reported size follows the layout that is live.
        if (!b.gdn && e->runs(int(il)))
            bytes += key_row_bytes(e) + value_row_size(e, value_q8(e, b));
    }
    return bytes;
}

void save_card_rows(Qwen35* e, int64_t first, int64_t n, uint8_t* dst) {
    if (diag_q8()) throw std::logic_error("turboquant-kv: Q8 diagnostic sessions cannot be saved");
    if (first < 0 || n < 0 || first > e->opt_.max_context || n > e->opt_.max_context - first)
        throw std::logic_error("turboquant-kv save_rows: rows outside context");
    ck(cudaStreamSynchronize(cs(e->st_)), "turboquant-kv save rows");
    // One row of a layer is key_row_bytes() plus its value row.  A 4-bit key row is one
    // block array with no scale array beside it, so the key copy takes that stride and
    // the scale copy is skipped rather than striding a null pointer.  The layer loop
    // takes the same condition card_row_bytes() sums with, so the blob's stride and the
    // size it reports upstream cannot disagree.
    const bool k4 = is_turbo4();
    const size_t kr = k4 ? key_row_bytes(e) : codes_row(e);
    const size_t sr = k4 ? 0 : scales_row(e);
    const size_t kb = size_t(n) * kr, sb = size_t(n) * sr;
    if (!n) return;
    for (size_t il = 0; il < e->blocks_.size(); ++il) {
        const auto& b = e->blocks_[il];
        if (b.gdn || !e->runs(int(il)) || !b.k_codes) continue;
        const size_t vr = value_row_size(e, value_q8(e, b)), vb = size_t(n) * vr;
        ck(cudaMemcpy(dst, b.k_codes + size_t(first) * kr, kb, cudaMemcpyDeviceToHost), "turboquant-kv save key rows"); dst += kb;
        if (!k4) {
            ck(cudaMemcpy(dst, b.k_scales + size_t(first) * (sr / sizeof(uint16_t)), sb, cudaMemcpyDeviceToHost), "turboquant-kv save key scales"); dst += sb;
        }
        ck(cudaMemcpy(dst, b.v_codes + size_t(first) * vr, vb, cudaMemcpyDeviceToHost), "turboquant-kv save values"); dst += vb;
    }
}

void load_extra(Qwen35*, const uint8_t*, int64_t) { /* a resident cache has nothing to stage */ }
void prefetch_layer(Qwen35*, int, int) { /* Copies on the compute stream, never upstream Q8 staging. */ }

void load_card_rows(Qwen35* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (diag_q8()) throw std::logic_error("turboquant-kv: Q8 diagnostic sessions cannot be restored");
    e->cover(first + n);
    ck(cudaStreamSynchronize(cs(e->st_)), "turboquant-kv load rows");
    // Mirrors save_card_rows(): a 4-bit key row is one block array of key_row_bytes()
    // with no scale array, so the key copy uses that stride and no scale copy happens.
    const bool k4 = is_turbo4();
    const size_t kr = k4 ? key_row_bytes(e) : codes_row(e);
    const size_t sr = k4 ? 0 : scales_row(e);
    const size_t kb = size_t(n) * kr, ks = size_t(first - from) * kr, ka = size_t(count) * kr;
    const size_t sb = size_t(n) * sr, ss = size_t(first - from) * sr, sa = size_t(count) * sr;
    if (!n) return;
    for (size_t il = 0; il < e->blocks_.size(); ++il) {
        const auto& b = e->blocks_[il];
        if (b.gdn || !e->runs(int(il)) || !b.k_codes) continue;
        const size_t vr = value_row_size(e, value_q8(e, b));
        const size_t vb = size_t(n) * vr, vs = size_t(first - from) * vr, va = size_t(count) * vr;
        ck(cudaMemcpy(b.k_codes + size_t(first) * kr, src + ks, kb, cudaMemcpyHostToDevice), "turboquant-kv load key rows"); src += ka;
        if (!k4) {
            ck(cudaMemcpy(b.k_scales + size_t(first) * (sr / sizeof(uint16_t)), src + ss, sb, cudaMemcpyHostToDevice), "turboquant-kv load key scales"); src += sa;
        }
        ck(cudaMemcpy(b.v_codes + size_t(first) * vr, src + vs, vb, cudaMemcpyHostToDevice), "turboquant-kv load values"); src += va;
    }
}

void* origins[11] = {};
int register_seams() {
    // No HERD_TQ_KV, no seam: the binary then is the unpatched engine, and --kv q8_0
    // means exactly what upstream means by it.
    if (tq_kv() == TqKv::kUnset) {
        std::fprintf(stderr, "[herd] turboquant-kv: HERD_TQ_KV unset; 0 seams live (upstream q8_0 unchanged)");
        std::fputc('\n', stderr);
        return 0;
    }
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
void preflight() {
    // Parse and validate before a single seam is installed, so a typo cannot
    // leave the process running one layout while the operator asked for another.
    (void)tq_kv();
}
}
#else
namespace {
void preflight() { std::fprintf(stderr, "turboquant-kv requires a HIP build of strata-poly\n"); std::abort(); }
int register_seams() { return 0; }
}
#endif
HERD_MODULE(turboquant_kv, "turboquant-kv", "Q8 key and Turbo3 value Qwen35 KV cache", nullptr, false,
            preflight, register_seams, nullptr)