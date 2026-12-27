#include "qwen4_hip.hpp"

#if defined(STRATA_USE_HIP)

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(STRATA_USE_HIP)
extern "C" bool herd_rocm_qsa_topk_try(const float*, int, int32_t*, int, int32_t*, int, int, int64_t, int, void*, const long long*) __attribute__((weak));
extern "C" bool herd_rocm_qsa_attend_fp16_try(const float*, const uint16_t*, const uint16_t*, const int32_t*, int, const int32_t*, float*, float*, size_t, int, int, int, int, float, void*) __attribute__((weak));
extern "C" bool herd_q4_attn_pair_try(void*, void*, int, int64_t, int) __attribute__((weak));
#endif
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <attention_gpu.hpp>
#include <b1_vmm_lease.hpp>
#include <bfla_prefill.hpp>
#include <hachi_gpu.hpp>
#include <herd/patch.hpp>
#include <herd_kv/qwen4_cache_binding.hpp>
#include <kv_storage_layout.hpp>
#include <mmq.hpp>
#include <qsa_fp16_musa.hpp>
#include <qwen4.hpp>
#include <qwen4_kernels.hpp>
#include <runtime.hpp>
#include <strata/hip_compat/cublas_v2.h>
#include <saw4_gpu.hpp>
#include <strata/kernels/native_mmvq.hpp>
#include <strata/poly/kernels.hpp>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>

#if defined(__HIP_PLATFORM_AMD__)
namespace herd::yarn {
const strata::poly::RopeYarn* active_rows_config() __attribute__((weak));
}
#endif

extern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept;
extern "C" __attribute__((weak)) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept;

namespace herd::turbo_kv::qwen4_hip {
namespace {

using namespace strata::poly;
using herd::turbo3::KvCodec;

Config g_cfg{};

// Chesterton fence #4: trivially-initialized atomic spinlock (never namespace std::mutex).
struct SpinLock {
    std::atomic<bool> locked{false};
    void lock() noexcept {
        while (locked.exchange(true, std::memory_order_acquire)) {
            while (locked.load(std::memory_order_relaxed)) {}
        }
    }
    void unlock() noexcept { locked.store(false, std::memory_order_release); }
};

struct SpinGuard {
    SpinLock& lock;
    explicit SpinGuard(SpinLock& l) noexcept : lock(l) { lock.lock(); }
    ~SpinGuard() { lock.unlock(); }
    SpinGuard(const SpinGuard&) = delete;
    SpinGuard& operator=(const SpinGuard&) = delete;
};

SpinLock g_lock;

struct SlotKey {
    const Engine* engine;
    int slot;
    bool operator==(const SlotKey& o) const noexcept { return engine == o.engine && slot == o.slot; }
};

struct SlotHash {
    std::size_t operator()(const SlotKey& k) const noexcept {
        return std::size_t(reinterpret_cast<std::uintptr_t>(k.engine)) ^
               (std::size_t(k.slot) * std::size_t(0x9e3779b97f4a7c15ull));
    }
};

struct ObsBuf {
    float* d_obs_q = nullptr;
    size_t cap_floats = 0;
    int count = 0;
    int64_t start_pos = -1;
    int64_t end_pos = -1;

    void clear_meta() noexcept {
        count = 0;
        start_pos = -1;
        end_pos = -1;
    }

    float* ensure(size_t need) {
        if (need <= cap_floats && d_obs_q) return d_obs_q;
        if (d_obs_q) {
            (void)cudaFree(d_obs_q);
            d_obs_q = nullptr;
            cap_floats = 0;
        }
        ck(cudaMalloc(&d_obs_q, need * sizeof(float)), "Qwen4 Hachi obs_q");
        cap_floats = need;
        return d_obs_q;
    }
};

struct BatchAttnLayer {
    herd::saw4::RowCaches k, v;
    herd::turbo3::Turbo3SeqsRow dense[8];
    herd::hachi::SkinnyCohort compact;
};

struct BatchAttnLaunch {
    int plan_index = 0;
    int dense_splits = 0;
    herd::hachi::SkinnyLaunch compact{};
    int compact_queries = 0;
};

struct BatchAttnGraph {
    BatchAttnLayer* host = nullptr;
    BatchAttnLayer* device = nullptr;
    std::vector<BatchAttnLaunch> launch;
    int slots = 0;
#if defined(__HIP_PLATFORM_AMD__)
    const strata::poly::RopeYarn* yarn = nullptr;
#endif
};

thread_local const BatchAttnGraph* batch_attn_graph = nullptr;

struct Q4SlotState {
    std::vector<herd::bfla::LayerIndex> bfla_layers;
    herd::bfla::PromptFrontier prompt;
    std::vector<std::shared_ptr<herd::hachi::LayerState>> hachi_layers;
    std::vector<ObsBuf> obs;
    std::vector<const void*> layer_keys;
    std::vector<herd::bfla::GroupRoute> group_routes;
    bool sealed_recordings_stale = false;
    int graph_epoch = 0;
    float* overflow_score = nullptr;
    size_t overflow_floats = 0;
    BatchAttnGraph batch_graph;
};

std::unordered_map<SlotKey, Q4SlotState*, SlotHash>& slot_table() {
    static auto* table = new std::unordered_map<SlotKey, Q4SlotState*, SlotHash>();
    return *table;
}

std::unordered_map<const Engine*, herd::hachi::SealProjectionStreams*>& proj_table() {
    static auto* table = new std::unordered_map<const Engine*, herd::hachi::SealProjectionStreams*>();
    return *table;
}

herd::hachi::SealProjectionStreams* proj_begin(const Engine* e) {
    SpinGuard guard(g_lock);
    auto& table = proj_table();
    auto it = table.find(e);
    if (it != table.end()) return it->second;
    auto* p = new herd::hachi::SealProjectionStreams();
    table.emplace(e, p);
    return p;
}

Q4SlotState& slot_begin(const Qwen4* e, int slot) {
    SpinGuard guard(g_lock);
    auto& table = slot_table();
    const SlotKey key{e, slot};
    auto it = table.find(key);
    Q4SlotState* st = nullptr;
    if (it == table.end()) {
        st = new Q4SlotState();
        table.emplace(key, st);
    } else {
        st = it->second;
    }
    const size_t n = e->blocks_.size();
    if (st->bfla_layers.size() != n) st->bfla_layers.resize(n);
    if (st->hachi_layers.size() != n) st->hachi_layers.resize(n);
    if (st->obs.size() != n) st->obs.resize(n);
    if (st->layer_keys.size() != n) st->layer_keys.resize(n, nullptr);
    return *st;
}

Q4SlotState* slot_find(const Qwen4* e, int slot) {
    SpinGuard guard(g_lock);
    auto& table = slot_table();
    auto it = table.find(SlotKey{e, slot});
    return it == table.end() ? nullptr : it->second;
}

void reset_slot_state(Q4SlotState& st) {
    st.prompt.reset();
    for (auto& idx : st.bfla_layers) idx.reset();
    for (auto& bank : st.hachi_layers) {
        if (bank && bank->sealed) st.sealed_recordings_stale = true;
        bank.reset();
    }
    for (auto& ob : st.obs) ob.clear_meta();
    std::fill(st.layer_keys.begin(), st.layer_keys.end(), nullptr);
}

void advance_hachi_epoch(const Qwen4* e) {
    auto& st = slot_begin(e, 0);
    if (st.graph_epoch >= (INT_MAX - 32) / 32) std::abort();
    ++st.graph_epoch;
}

void release_engine(const Engine* e) {
    std::vector<Q4SlotState*> dead;
    herd::hachi::SealProjectionStreams* dead_proj = nullptr;
    {
        SpinGuard guard(g_lock);
        auto& table = slot_table();
        for (auto it = table.begin(); it != table.end();) {
            if (it->first.engine == e) {
                if (it->second) dead.push_back(it->second);
                it = table.erase(it);
            } else {
                ++it;
            }
        }
        auto& pt = proj_table();
        if (auto pit = pt.find(e); pit != pt.end()) {
            dead_proj = pit->second;
            pt.erase(pit);
        }
    }
    delete dead_proj;
    for (auto* st : dead) {
        for (auto& ob : st->obs) {
            if (ob.d_obs_q) (void)cudaFree(ob.d_obs_q);
            ob.d_obs_q = nullptr;
            ob.cap_floats = 0;
        }
        delete st;
    }
}

const herd::bfla::Config& bfla_cfg() {
    static const herd::bfla::Config c = herd::bfla::parse_config_from_env();
    return c;
}

const herd::hachi::Config& hachi_cfg() {
    static const herd::hachi::Config c = [] {
        auto cfg = herd::hachi::parse_config_from_env();
        // Match Sage VMM batch sealing floor (>= 16384) unless the user/test explicitly sets
        // HERD_HACHI_MIN_KEYS. Below 4K keys, dense SAW4 fits in L2 (~0.67 MB @ 1280 keys) and
        // Hachi SVD + 3-stage decode is net negative while Qwen4 QSA takes over past 2048.
        const char* env_min = std::getenv("HERD_HACHI_MIN_KEYS");
        if (!env_min || !*env_min) cfg.min_seal_keys = std::max(16384, cfg.min_seal_keys);
        return cfg;
    }();
    return c;
}

bool trace_on() {
    static const bool on = std::getenv("HERD_SEAM_TRACE") != nullptr;
    return on;
}

bool is_saw4() noexcept { return g_cfg.mode == Mode::kSaw4K4V; }
bool is_turbo4() noexcept { return g_cfg.mode == Mode::kTurbo4K3V; }

const char* layout_name() noexcept {
    if (is_saw4()) return "saw4k4v";
    if (is_turbo4()) return "turbo4k3v";
    return "turbo3v";
}

KvCodec codec() noexcept {
    if (is_saw4()) return KvCodec::kSaw4K4V;
    if (is_turbo4()) return KvCodec::kTurbo4K3V;
    return KvCodec::kTurbo3V;
}

herd::turbo_kv::Planes planes(int width) {
    const size_t groups = size_t(width / 128);
    if (is_saw4()) return {64 * groups, 2 * groups, 64 * groups, 2 * groups};
    if (is_turbo4()) return {66 * groups, 0, 50 * groups, 0};
    return {size_t(width), 8 * groups, 50 * groups, 0};
}

[[noreturn]] void fail(const char* msg) {
    throw std::runtime_error(std::string("turboquant-kv: ") + msg);
}

bool q4compressed(const Qwen4* e) {
    return e->opt_.kv_format == KvFmt::kQ8_0 && !e->basinkv_on() && !e->kv_ring();
}

bool fp16_kv_active(const Qwen4* e) noexcept {
    return e && g_cfg.fp16_kv && q4compressed(e);
}

bool q4_prep_fp16_heads_ok(int n_head, int n_kv) noexcept {
    return (n_head == 16 && n_kv == 2) || (n_head == 8 && n_kv == 1) ||
           (n_head == 6 && n_kv == 1) || (n_head == 4 && n_kv == 2);
}
extern "C" void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept __attribute__((weak));

herd::turbo_kv::Planes q4_planes(const Qwen4* e) {
    const int width = e->n_kv_ * e->head_dim_;
    if (fp16_kv_active(e)) return {size_t(width) * 2u, 0, size_t(width) * 2u, 0};
    return planes(width);
}

void (*original_q4geometry)(Qwen4*) = nullptr;
void q4geometry(Qwen4* e) {
    original_q4geometry(e);
    if ((g_cfg.bfla || g_cfg.hachi) && !q4compressed(e))
        fail("Qwen4 (qwen4exp) BFLA/Hachi require resident compressed KV");
    if (g_cfg.hachi && e->n_kv_ != 1 && e->n_kv_ != 2)
        fail("Qwen4 (qwen4exp) Hachi requires one or two KV heads");
    if (!q4compressed(e)) {
        if (g_cfg.fp16_kv)
            fail("HERD_ROCM_QSA_FP16_KV=1 requires resident compressed Qwen4 KV (--kv q8_0 without BasinKV/ring)");
        if (trace_on())
            std::fprintf(stderr, "[herd] Qwen4 native KV (--kv is not q8_0, BasinKV, or streamed KV)\n");
        if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);
        return;
    }
    if (fp16_kv_active(e)) {
        if (e->head_dim_ != 256 || !q4_prep_fp16_heads_ok(e->n_head_, e->n_kv_))
            fail("HERD_ROCM_QSA_FP16_KV=1 requires Qwen4 head_dim=256 and (n_head,n_kv) in {(16,2),(8,1),(6,1),(4,2)}");
        if (g_cfg.bfla || g_cfg.hachi)
            fail("HERD_ROCM_QSA_FP16_KV=1 cannot run BFLA/Hachi compressed-KV kernels on raw FP16 KV buffers");
    }
    if (e->head_dim_ != 256 || e->n_head_ / e->n_kv_ > 8)
        fail("Qwen4 (qwen4exp) compressed KV requires 256-wide heads and at most eight query heads per KV head");
    const int window = std::max(2, e->opt_.window ? e->opt_.window : 8);
    for (size_t i = 0; i < e->compress_ratios_.size(); ++i) {
        const int ratio = e->compress_ratios_[i];
        if (ratio > 0 && !e->rec_layers_[i] &&
            (e->idx_dim_ < e->n_rot_ || ratio > Qwen4::kIdxRawRing - window ||
             ratio > e->idx_top_k_ || e->idx_top_k_ % ratio))
            fail("Qwen4 (qwen4exp) incompatible QSA indexer geometry");
    }
    if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);
}

struct Cache {
    int8_t* k;
    uint16_t* ks;
    int8_t* v;
    uint16_t* vs;
};

Cache q4cache(Qwen4* e, const Qwen4::Block& b, int seq) {
    if (seq == e->bound()) return {b.k_codes, b.k_scales, b.v_codes, b.v_scales};
    auto buf = [&](auto* p) { return p ? static_cast<decltype(p)>(e->seq_buf(seq, p)) : nullptr; };
    return {buf(b.k_codes), buf(b.k_scales), buf(b.v_codes), buf(b.v_scales)};
}

void store(Cache c, const float* k, const float* v, int width, int64_t pos, int n, const long long* at, void* st) {
    if (is_saw4()) {
        herd::saw4::store_key(k, c.k, c.ks, width, pos, n, at, st);
        herd::saw4::store_value(v, c.v, c.vs, width, pos, n, at, st);
    } else {
        if (is_turbo4()) herd::turbo4::store_key(k, c.k, width, pos, n, at, st);
        else herd::turbo3::store_key(k, c.k, width, pos, n, at, 0, st);
        herd::turbo3::store(v, c.v, width, pos, n, at, 0, st);
    }
}

void q4alloc(Qwen4* e) {
    if (!q4compressed(e)) {
        reinterpret_cast<herd::qwen4_cache::Allocate>(herd::qwen4_cache::original)(e);
        herd::qwen4_cache::bind_recurrent(*e);
        return;
    }
    herd::qwen4_cache::bind_recurrent(*e);
    const auto p = q4_planes(e);
    const size_t idx_bytes = size_t(e->idx_dim_) * sizeof(float);
    if (!e->axes_ && e->vmm_ && !e->opt_.kv_grow) {
        const int64_t cap_rows = e->opt_.kv_resident > 0
            ? std::min<int64_t>(e->opt_.max_context, e->opt_.kv_resident)
            : int64_t(e->opt_.max_context);
        size_t slot_kv_bytes = 0;
        for (int il = 0; il < int(e->blocks_.size()); ++il) {
            const auto& b = e->blocks_[il];
            if (!e->runs(il) || b.gdn) continue;
            slot_kv_bytes += size_t(cap_rows) * (p.key_codes + p.key_scales + p.value_codes + p.value_scales);
            if (b.idx_block > 0)
                slot_kv_bytes += size_t((cap_rows + b.idx_block - 1) / b.idx_block) * idx_bytes;
        }
        const size_t eager_kv_bytes = slot_kv_bytes * size_t(std::max(1, e->opt_.batch + 1));
        size_t free_b = 0, total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
        constexpr size_t kExpertAndRuntimeHeadroom = size_t(8) << 30;
        if (free_b == 0 || eager_kv_bytes + kExpertAndRuntimeHeadroom > free_b) {
            e->opt_.kv_grow = true;
            std::fprintf(stderr,
                         "[herd] turboquant-kv: auto-enabling VMM on-demand kv_grow on dev=%d "
                         "(max_context=%d batch=%d eager --kv-whole needs %zu MiB, free=%zu MiB)\n",
                         e->device_, e->opt_.max_context, e->opt_.batch,
                         eager_kv_bytes >> 20, free_b >> 20);
        }
    }
    int min_ratio = 0;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        b.k_codes = static_cast<int8_t*>(e->kv_alloc(p.key_codes, 1));
        b.k_scales = p.key_scales ? static_cast<uint16_t*>(e->kv_alloc(p.key_scales, 1)) : nullptr;
        b.v_codes = static_cast<int8_t*>(e->kv_alloc(p.value_codes, 1));
        b.v_scales = p.value_scales ? static_cast<uint16_t*>(e->kv_alloc(p.value_scales, 1)) : nullptr;
        if (b.idx_block > 0) {
            b.idx_raw_ring = static_cast<float*>(e->seq_alloc(Qwen4::kIdxRawRing * idx_bytes, "QSA indexer raw ring"));
            b.idx_pool = static_cast<float*>(e->kv_alloc(idx_bytes, b.idx_block));
            min_ratio = min_ratio ? std::min(min_ratio, b.idx_block) : b.idx_block;
        }
    }
    if (g_cfg.bfla || g_cfg.hachi) {
        (void)slot_begin(e, 0);
        (void)slot_begin(e, e->bound());
    }
    if (e->axes_) return;

    constexpr size_t budget = size_t(16) << 20;
    const size_t dense_per_row = size_t(e->n_head_) * e->opt_.max_context;
    e->chunk_ = int(std::clamp<size_t>(budget / dense_per_row, 1, e->rows_));
    const size_t dense = size_t(e->chunk_) * dense_per_row;
    const size_t split = size_t(e->n_head_) * herd::turbo3::split_record_floats(e->opt_.max_context);
    const size_t index = min_ratio
        ? std::max<size_t>(size_t(std::max(e->opt_.window, 2)), 64u) * (e->opt_.max_context / min_ratio)
        : 0;
    const size_t prefill_min = herd::turbo3::prefill_reserve_floats(e->n_head_, e->head_dim_) +
        std::max<size_t>(size_t(4) * e->n_head_, size_t(std::clamp(e->rows_, 1, 256)) * size_t(e->n_head_) * 512);
    const size_t fp16_min = fp16_kv_active(e)
        ? size_t(std::max(e->opt_.window, 2)) * size_t(e->n_head_) *
          size_t(herd::qsa_fp16::kFp16MaxSplits) * size_t(herd::qsa_fp16::kFp16RecordFloats)
        : 0;
    // On HIP, Qwen4::assign_scratch() allocates e->score_ = fbuf(e->score_floats_).
    e->score_floats_ = std::max({dense, split, index, prefill_min, fp16_min});

    if (g_cfg.hachi && is_saw4() && e->opt_.batch != 0)
        proj_begin(e)->reserve(herd::hachi::SealProjectionStreams::lanes);
    if (is_saw4() && !fp16_kv_active(e) && e->opt_.batch != 0 && e->n_head_ == 16 && e->n_kv_ == 2) {
        const size_t slice = size_t(2) * e->n_head_ * herd::turbo3::saw_record_floats(int(e->opt_.max_context));
        const size_t arena = e->score_floats_;
        if (8 * slice > arena && 7 * slice <= arena) {
            const size_t per = slice / e->n_head_;
            auto& home = slot_begin(e, 0);
            home.overflow_floats = (8 * slice - arena + per - 1) / per * per;
            home.overflow_score = static_cast<float*>(e->dmalloc(home.overflow_floats * sizeof(float),
                                                                "Qwen4 batched SAW split records"));
        }
    }

    e->axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "Qwen4 rotary positions"));
    e->blk_axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "Qwen4 indexer rotary positions"));
    e->h_axes_.resize(size_t(e->rows_) * 3);
    e->h_blk_axes_.resize(size_t(e->rows_) * 3);
    const size_t counters = sizeof(unsigned) * size_t(std::max({16, (e->hc_lr_ + 31) / 32, (e->n_embd_ + 31) / 32}));
    e->gr_q8_cnt_ = static_cast<unsigned*>(e->dmalloc(counters, "GR Q8_1 counters"));
    e->zero_vram(e->gr_q8_cnt_, counters);
    if (e->hc_lr_ % 32 == 0)
        e->gr_lo_q8_ = e->dmalloc(8 * strata::kernels::native_q8_1_bytes(e->hc_lr_), "GR lo Q8_1 scratch");
    if (e->has_ple_ && e->runs(e->ple_layer_)) {
        e->ple_ring_.assign(size_t(e->opt_.batch + 1), {});
        for (auto& ring : e->ple_ring_) ring.fill(e->ple_eos_);
        const size_t rows = size_t(e->rows_);
        e->ple_idx_.resize(rows * size_t(e->ple_n_heads_));
        e->h_ple_emb_ = static_cast<float*>(e->hmalloc(rows * size_t(e->ple_dim_) * sizeof(float), "pinned PLE embeddings"));
        cudaStream_t stream = nullptr;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "ple_stream");
        e->ple_stream_ = stream;
        cudaEvent_t event = nullptr;
        ck(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "ev_ple");
        e->ev_ple_ = event;
        e->start_ple_warmer();
    }
}

void (*original_q4store)(Qwen4*, Qwen4::Block&, int64_t, int, bool) = nullptr;
void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
    if (!q4compressed(e)) return original_q4store(e, b, pos, n, projected);
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    if (!projected) {
        const Dev* w[]{&b.wk, &b.wv};
        float* y[]{e->kraw_, e->v_};
        if (!e->lin_mixed(w, y, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    }
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    const auto c = q4cache(e, b, e->bound());
    if (fp16_kv_active(e)) {
        herd::qsa_fp16::store_fp16_musa(e->k_, e->v_, reinterpret_cast<uint16_t*>(c.k),
                                        reinterpret_cast<uint16_t*>(c.v), e->n_kv_ * e->head_dim_,
                                        pos, n, at, e->st_);
        return;
    }
    store(c, e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
}

using CanPerHead128WoFn = bool (*)(const void*, int, int, int) noexcept;
using ArmPendingPerHead128Fn = void (*)(const void*, void*, int, int, void*) noexcept;

CanPerHead128WoFn resolve_can_perhead128_wo() noexcept {
    static const CanPerHead128WoFn fn = []() noexcept -> CanPerHead128WoFn {
        if (&herd_imma_can_perhead128_wo != nullptr) return &herd_imma_can_perhead128_wo;
        return reinterpret_cast<CanPerHead128WoFn>(dlsym(RTLD_DEFAULT, "herd_imma_can_perhead128_wo"));
    }();
    return fn;
}

ArmPendingPerHead128Fn resolve_arm_pending_perhead128() noexcept {
    static const ArmPendingPerHead128Fn fn = []() noexcept -> ArmPendingPerHead128Fn {
        if (&herd_imma_arm_pending_perhead128 != nullptr) return &herd_imma_arm_pending_perhead128;
        return reinterpret_cast<ArmPendingPerHead128Fn>(dlsym(RTLD_DEFAULT, "herd_imma_arm_pending_perhead128"));
    }();
    return fn;
}

// Wave R18-B1: HIP PerHead128 eligibility for QSA wo (protects dump, U8 blk.40 Draft, n > 16, non-256 dim).
bool q4_can_perhead128_wo(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    if (!e || e->opt_.dump || !e->q8_ || !e->qg_ || !b.wo.p) return false;
    if (n < 1 || n > 16 || e->head_dim_ != 256) return false;
    if (e->n_head_ * e->head_dim_ != int(b.wo.n_in)) return false;
    const CanPerHead128WoFn can_ph128 = resolve_can_perhead128_wo();
    const ArmPendingPerHead128Fn arm_ph128 = resolve_arm_pending_perhead128();
    if (!can_ph128 || !arm_ph128) return false;
    return can_ph128(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n);
}

void q4project_out(Qwen4* e, const Qwen4::Block& b, int n) {
    const bool quant = b.wo.p && b.wo.type != kTypeF32 && b.wo.type != kTypeBF16 &&
        !(e->mmq_ && n >= kStageRows && Mmq::fits(int(b.wo.type), b.wo.n_out, b.wo.n_in)) &&
        ((e->n_head_ * e->head_dim_) % 32 == 0);
    if (quant) {
        q4_mul_sigmoid_q8_1(e->att_, e->qg_, e->q8_, e->head_dim_, e->n_head_, n, e->st_);
        e->lin(b.wo, e->att_, e->ao_, n, e->q8_);
    } else {
        mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
        e->lin(b.wo, e->att_, e->ao_, n);
    }
}

void q4trace(const char* path, int layer, int rows, bool indexed, bool batch = false) {
    if (!trace_on()) return;
    static thread_local unsigned hits[2][2][2]{};
    if (hits[indexed][batch][rows > 1]++ < 8)
        std::fprintf(stderr, "[herd] Qwen4 %s compressed write+%s layer=%d rows=%d%s\n",
                     layout_name(), path, layer, rows, batch ? " batch" : "");
}

void decode(float* q, Cache c, int64_t pos, int n, bool whole, const long long* at, int room,
            float* out, int dim, int heads, int kv_heads, float scale, void* stream,
            float* score, int score_stride) {
    herd::turbo3::attend_split_k_decode(q, c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), out,
        dim, heads, kv_heads, pos, n, whole, scale, stream, false, score, 0, score_stride,
        at, room, is_turbo4(), c.vs, codec());
}

size_t row_floats(const Qwen4* e, int m, int keys) {
    const size_t heads = size_t(e->n_head_);
    if ((is_saw4() || g_cfg.mode == Mode::kTurbo3V || g_cfg.mode == Mode::kTurbo4K3V) &&
        e->n_head_ == e->n_kv_ * 8 && (is_saw4() || keys > 4096))
        return size_t(m) * heads * herd::turbo3::saw_record_floats(keys);
    const size_t records = size_t(m) * heads * size_t(herd::turbo3::split_record_floats(keys));
    if (keys > 4096) return records;
    int splits = (keys + 127) / 128;
    if (splits < 1) splits = 1;
    if (splits > 8) splits = 8;
    const size_t fast = size_t(2) * size_t(m) * heads * size_t(keys) +
                        size_t(m) * heads * size_t(splits * 258);
    return fast > records ? fast : records;
}

int causal_rows(const Engine::Row* rows, int first, int count) {
    int end = first + 1;
    while (end < count && end - first < 4 && rows[end].seq == rows[first].seq &&
           rows[end].pos == rows[first].pos + (end - first)) ++end;
    return end - first;
}

void saw_rooms(Engine& e, herd::turbo3::Turbo3SeqsRow& row, int width) {
    row.keys = e.room(1);
    if (width > 1) {
        const int last = e.room(width);
        if (last != row.keys) {
            row.second_room = last;
            row.room_change = int(row.keys - e.pos_);
        }
    }
}

void sync_layer_key(Q4SlotState& st, size_t il, const void* k_ptr) {
    if (il < st.layer_keys.size() && st.layer_keys[il] != k_ptr) {
        st.layer_keys[il] = k_ptr;
        st.bfla_layers[il].reset();
        st.hachi_layers[il].reset();
        st.obs[il].clear_meta();
    }
}

void record_hachi_obs(Q4SlotState& st, size_t il, const float* q, int heads, int dim,
                      int64_t pos, int n, void* stream) {
    if (n <= 0 || !q || il >= st.obs.size()) return;
    if (st.hachi_layers[il] && st.hachi_layers[il]->sealed) return;
    const int obs_n = std::min(n, 16);
    const size_t hq = size_t(heads) * size_t(dim);
    const size_t cells = size_t(obs_n) * hq;
    auto& ob = st.obs[il];
    float* dst = ob.ensure(cells);
    ck(cudaMemcpyAsync(dst, q + size_t(n - obs_n) * hq, cells * sizeof(float),
                       cudaMemcpyDeviceToDevice, cs(stream)), "Qwen4 Hachi obs_q copy");
    if (is_saw4()) herd::saw4::rotate_query_h128(dst, int(hq), obs_n, stream);
    else if (is_turbo4()) herd::turbo4::rotate_query(dst, int(hq), obs_n, stream);
    ob.count = obs_n;
    ob.start_pos = pos + n - obs_n;
    ob.end_pos = pos + n;
}

void prefill_half_gemm(void* blas, bool transpose_a, int m, int n, int k,
                       float alpha, const void* a, int lda, int64_t stride_a,
                       const void* b, int ldb, int64_t stride_b,
                       float beta, float* c, int ldc, int64_t stride_c, int batches) {
    const auto status = cublasGemmStridedBatchedEx(static_cast<cublasHandle_t>(blas),
        transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
        a, CUDA_R_16F, lda, stride_a, b, CUDA_R_16F, ldb, stride_b,
        &beta, c, CUDA_R_32F, ldc, stride_c, batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("turboquant-kv: Qwen4 prefill GEMM failed: " + std::to_string(int(status)));
}

bool try_bfla_prefill(Qwen4* e, Q4SlotState& st, Cache c, int il, int64_t pos, int n,
                      float* q, float* out) {
    const auto& cfg = bfla_cfg();
    const size_t reserve = herd::turbo3::prefill_reserve_floats(e->n_head_, e->head_dim_) + size_t(4) * e->n_head_;
    if (e->score_floats_ < reserve) return false;
    const int first = int(pos);
    const int end = first + n;
    const int prompt_end = st.prompt.terminus(first, end);
    const int limit = herd::bfla::sparse_prompt_end(first, end, prompt_end, cfg.protected_tail);
    const int anchor = ((std::max(first, cfg.min_keys) + herd::bfla::kQueryAlign - 1) /
                        herd::bfla::kQueryAlign) * herd::bfla::kQueryAlign;

    const int width = e->n_kv_ * e->head_dim_;
    auto& idx = st.bfla_layers[size_t(il)];
    idx.ensure_capacity(e->opt_.max_context, e->n_kv_);
    if (!idx.cap_blocks) idx.reserve_rows(std::min(prompt_end, end + 16384), e->st_);
    herd::bfla::catch_up_index(idx, first, end, n, e->n_kv_, e->head_dim_, e->st_,
        [&](int from, int count) {
            if (is_saw4()) herd::saw4::gather_key(c.k, c.ks, e->kraw_, width, from, count, e->st_, true);
            else if (is_turbo4()) herd::turbo4::gather(c.k, e->kraw_, width, from, count, e->st_);
            else herd::bfla::gather_q8_keys(c.k, c.ks, e->kraw_, from, count, e->n_kv_, e->st_);
            return e->kraw_;
        });
    herd::bfla::update_index_f32(idx, e->k_, first, n, e->n_kv_, e->head_dim_, e->st_);
    idx.remember_queries(q, end, n, e->n_head_, e->st_);
    if (anchor >= limit) return false;

    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
    auto* v = reinterpret_cast<const uint8_t*>(c.v);
    const auto run_slice = [&](int from, int to, size_t scratch_reserve,
                               const herd::bfla::DevicePlan* plan,
                               const herd::bfla::GroupPlan* group_plan) {
        const size_t off = size_t(from - first) * hq;
        herd::turbo3::attend_prefill_turbo3(q + off, c.k, c.ks, v, out + off,
            e->head_dim_, e->n_head_, e->n_kv_, from, to - from, false, e->attn_scale_,
            0, 0, false, e->blas_, e->score_, e->score_floats_ - scratch_reserve, nullptr, 0, e->st_,
            is_turbo4(), c.vs, codec(), nullptr, 0, plan, prefill_half_gemm, group_plan);
    };

    if (is_saw4()) {
        constexpr int group_rows = herd::bfla::kQueryGroup;
        const int groups = (limit - anchor + group_rows - 1) / group_rows;
        const size_t plan_words = herd::bfla::group_plan_words(limit);
        const size_t work_words = herd::bfla::group_workspace_words(limit, e->n_head_);
        using herd::bfla::GroupRoute;
        const size_t route_bytes = size_t(groups) * sizeof(GroupRoute);
        const size_t route_words = ((route_bytes + sizeof(float) - 1) / sizeof(float) + 3) & ~size_t(3);
        const size_t maps_words = (plan_words * size_t(groups) + 3) & ~size_t(3);
        const size_t base_align = e->score_floats_ & 3;
        const size_t grouped_reserve = ((route_words + maps_words + work_words + 3) & ~size_t(3)) + base_align;
        if (e->score_floats_ >= reserve + grouped_reserve) {
            auto* routes = reinterpret_cast<GroupRoute*>(e->score_ + e->score_floats_ - grouped_reserve);
            auto* plans = reinterpret_cast<int*>(routes) + route_words;
            auto* workspace = plans + maps_words;
            st.group_routes.resize(size_t(groups));
            ck(cudaMemsetAsync(routes, 0, route_bytes, cs(e->st_)), "Qwen4 BFLA group routes");
            bool any_sparse = false;
            for (int i = 0; i < groups; ++i) {
                const int cur = anchor + i * group_rows;
                if (herd::bfla::plan_prefill_group(idx, cfg, q, first, cur,
                        std::min(limit, cur + group_rows), e->n_head_, e->n_kv_, prompt_end,
                        plans + size_t(i) * plan_words, routes + i, workspace, work_words, e->st_)) {
                    any_sparse = true;
                }
            }
            if (any_sparse) {
                ck(cudaMemcpyAsync(st.group_routes.data(), routes, route_bytes,
                                   cudaMemcpyDeviceToHost, cs(e->st_)), "Qwen4 BFLA grouped routes");
                ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 BFLA grouped routes");
                int dense = first;
                bool hit = false;
                for (int i = 0; i < groups; ++i) {
                    const auto route = st.group_routes[size_t(i)];
                    const int cur = anchor + i * group_rows;
                    const int stop = std::min(limit, cur + group_rows);
                    if (!route.keys || route.keys == stop) continue;
                    if (cur > dense) run_slice(dense, cur, grouped_reserve, nullptr, nullptr);
                    dense = stop;
                    herd::bfla::attend_group_runs(route, plans + size_t(i) * plan_words, cur, stop,
                        [&](int at, int rows, const herd::bfla::GroupPlan* group) {
                            run_slice(at, at + rows, grouped_reserve, nullptr, group);
                        });
                    hit = true;
                }
                if (hit) {
                    if (dense < end) run_slice(dense, end, grouped_reserve, nullptr, nullptr);
                    if (trace_on()) {
                        static thread_local unsigned bfla_hits = 0;
                        if (bfla_hits++ < 8)
                            std::fprintf(stderr, "[herd-bfla] HIP Qwen4 prefill hit (grouped) layer=%d pos=%lld rows=%d\n",
                                         il, static_cast<long long>(pos), n);
                    }
                    return true;
                }
            }
            return false;
        }
    }

    const size_t words = (herd::bfla::plan_workspace_words(limit, e->n_head_) + 3) & ~size_t(3);
    if (e->score_floats_ < reserve + words) return false;
    int* work = reinterpret_cast<int*>(e->score_ + e->score_floats_ - words);

    int cursor = first;
    bool hit = false;
    for (int cur = anchor; cur < limit; cur += herd::bfla::kQueryAlign) {
        const int to = std::min(cur + herd::bfla::kQueryAlign, limit);
        const int past = std::max(first, cur - 3);
        herd::bfla::DevicePlan plan{};
        if (!herd::bfla::plan_prefill_rows_f32(idx, cfg, q + size_t(past - first) * hq,
                past, cur, to, e->n_head_, e->n_kv_, e->head_dim_, prompt_end, work, words, plan, e->st_,
                past == first))
            continue;
        if (cursor < cur) run_slice(cursor, cur, words, nullptr, nullptr);
        run_slice(cur, to, words, &plan, nullptr);
        cursor = to;
        hit = true;
    }
    if (!hit) return false;
    if (cursor < end) run_slice(cursor, end, words, nullptr, nullptr);
    if (trace_on()) {
        static thread_local unsigned bfla_hits = 0;
        if (bfla_hits++ < 8)
            std::fprintf(stderr, "[herd-bfla] HIP Qwen4 prefill hit layer=%d pos=%lld rows=%d\n",
                         il, static_cast<long long>(pos), n);
    }
    return true;
}

void seal_qwen4_slots(Qwen4* e, const int* seqs, const int64_t* ends, int n_seqs) {
    const auto& cfg = hachi_cfg();
    const bool in_capture = e->recording_ && !e->direct_;
    if (!g_cfg.hachi || !cfg.enabled || in_capture || n_seqs <= 0) return;
    const herd::hachi::RoPEParams rope =
        (e->n_rot_ > 0 && e->n_rot_ <= e->head_dim_ && (e->n_rot_ % 2 == 0) &&
         e->theta_scale_ > 0.0f && e->theta_scale_ < 1.0f)
            ? herd::hachi::RoPEParams{e->n_rot_, e->theta_scale_}
            : herd::hachi::RoPEParams{};

    struct Candidate {
        size_t layer;
        std::shared_ptr<herd::hachi::LayerState> state;
    };
    struct SlotJob {
        Q4SlotState* st;
        int seq;
        int64_t seal_end;
        std::vector<Candidate> candidates;
        std::vector<herd::hachi::SealInput> inputs;
    };
    std::vector<SlotJob> work;
    work.reserve(size_t(n_seqs));
    for (int s = 0; s < n_seqs; ++s) {
        const int seq = seqs[s];
        const int64_t seal_end = ends[s];
        if (seal_end < cfg.min_seal_keys) continue;
        const bool has_images = seq == e->bound() ? !e->images_.empty() : !e->seqs_[size_t(seq)].images.empty();
        if (has_images) continue;
        auto& st = slot_begin(e, seq);
        SlotJob job{&st, seq, seal_end, {}, {}};
        for (size_t il = 0; il < e->blocks_.size(); ++il) {
            const auto& b = e->blocks_[il];
            if (il >= size_t(e->n_layer_) || !e->runs(int(il)) || b.gdn) continue;
            if (b.idx_block > 0 && seal_end > e->qsa_dense_limit(b.idx_block)) continue;
            const auto c = q4cache(e, b, seq);
            sync_layer_key(st, il, c.k);
            auto& bank = st.hachi_layers[il];
            if (bank && bank->sealed && seal_end < bank->seal_end) bank.reset();
            if (bank && bank->sealed) continue;
            if (!c.k || !c.v) continue;
            auto next = std::make_shared<herd::hachi::LayerState>();
            const auto& ob = st.obs[il];
            const bool use_cached = ob.count > 0 && ob.d_obs_q && ob.end_pos <= seal_end;
            const float* obs_q = use_cached ? ob.d_obs_q : nullptr;
            const int obs_n = use_cached ? ob.count : 0;
            const int obs_start = use_cached ? int(ob.start_pos) : -1;
            job.inputs.push_back({next.get(), c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), c.vs,
                                  rope, obs_q, obs_n, obs_start});
            job.candidates.push_back({il, std::move(next)});
        }
        if (!job.inputs.empty()) work.push_back(std::move(job));
    }
    if (work.empty()) return;

    std::vector<herd::hachi::SealSlot> slots;
    slots.reserve(work.size());
    for (auto& job : work) slots.push_back({job.inputs.data(), job.inputs.size(), job.seal_end});

    bool sealed_any = false;
    auto retire = [&](size_t i, size_t) {
        auto& job = work[i];
        for (size_t j = 0; j < job.candidates.size(); ++j) {
            if (!job.inputs[j].succeeded) continue;
            sealed_any = true;
            const size_t il = job.candidates[j].layer;
            job.st->hachi_layers[il] = std::move(job.candidates[j].state);
            if (trace_on()) {
                static thread_local unsigned seals = 0;
                if (seals++ < 16) {
                    const auto& bank = *job.st->hachi_layers[il];
                    std::fprintf(stderr,
                        "[herd-hachi] HIP Qwen4 sealed slot=%d layer=%zu pos=%lld rK=%d rV=%d eb=%d/%d obs=%d\n",
                        job.seq, il, static_cast<long long>(job.seal_end), bank.scb_rank_k, bank.scb_rank_v,
                        bank.eb_kept, bank.mid_len, job.inputs[j].obs_count);
                }
            }
        }
    };
    herd::hachi::seal_cohort(slots.data(), slots.size(), e->head_dim_, e->n_kv_, codec(), cfg, e->st_,
                             e->n_head_, e->attn_scale_,
                             [](void* ctx, size_t i, size_t bytes) {
                                 (*static_cast<decltype(retire)*>(ctx))(i, bytes);
                             },
                             &retire, e->score_, e->score_floats_, proj_begin(e), /*use_vmm=*/false);
    if (sealed_any) {
        if (e->opt_.batch != 0) {
            slot_begin(e, 0).sealed_recordings_stale = true;
            advance_hachi_epoch(e);
        } else if (e->opt_.graphs) {
            e->drop_recordings();
            e->trim_step_graphs(0, true);
        }
    }
    for (auto& job : work) {
        for (size_t j = 0; j < job.candidates.size(); ++j) {
            if (!job.inputs[j].succeeded) continue;
            auto& ob = job.st->obs[job.candidates[j].layer];
            if (ob.d_obs_q) {
                (void)cudaFree(ob.d_obs_q);
                ob.d_obs_q = nullptr;
                ob.cap_floats = 0;
            }
            ob.clear_meta();
        }
    }
}

bool try_hachi_decode(Qwen4* e, Q4SlotState& st, Cache c, int seq, int il, int64_t pos, int n,
                      const long long* at, int room, float* q, float* out) {
    const auto& cfg = hachi_cfg();
    const size_t idx_l = size_t(il);
    auto& bank = st.hachi_layers[idx_l];
    if (bank && bank->sealed && pos < bank->seal_end) bank.reset();
    if (!bank && pos >= cfg.min_seal_keys) seal_qwen4_slots(e, &seq, &pos, 1);
    if (!bank || !bank->sealed) return false;
    const herd::hachi::RoPEParams rope =
        (e->n_rot_ > 0 && e->n_rot_ <= e->head_dim_ && (e->n_rot_ % 2 == 0) &&
         e->theta_scale_ > 0.0f && e->theta_scale_ < 1.0f)
            ? herd::hachi::RoPEParams{e->n_rot_, e->theta_scale_}
            : herd::hachi::RoPEParams{};
    auto* v = reinterpret_cast<const uint8_t*>(c.v);
    if (!herd::hachi::decode_layer(*bank, q, c.k, c.ks, v, c.vs, out, e->head_dim_,
                                   e->n_head_, e->n_kv_, pos, n, false, e->attn_scale_,
                                   at, at ? room : 0, codec(), e->st_, rope))
        return false;
    if (trace_on()) {
        static thread_local unsigned hits = 0;
        if (hits++ < 8)
            std::fprintf(stderr, "[herd-hachi] HIP Qwen4 decode hit slot=%d layer=%d pos=%lld rows=%d\n",
                         seq, il, static_cast<long long>(pos), n);
    }
    return true;
}

void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row, int64_t pos, int n,
             const long long* at, int room, const float* idx_pool, bool sparse, bool batch, bool q_rotated = false) {
    const int dim = e->head_dim_, heads = e->n_head_, kv = e->n_kv_;
    const size_t hq = size_t(heads) * size_t(dim);
    float* q = e->q_ + size_t(row) * hq;
    float* out = e->att_ + size_t(row) * hq;
    if (fp16_kv_active(e)) {
        const auto* k_fp16 = reinterpret_cast<const uint16_t*>(c.k);
        const auto* v_fp16 = reinterpret_cast<const uint16_t*>(c.v);
        if (sparse) {
            const int max_blocks = std::max(1, int((at ? room : pos + n) / b.idx_block));
            const int chunk = at ? n : std::max(1, int(std::min<size_t>(size_t(n), e->score_floats_ / size_t(max_blocks))));
            const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
            for (int off = 0; off < n; off += chunk) {
                const int m = std::min(chunk, n - off);
                const auto* ai = at ? at + 2 * off : nullptr;
#if defined(__HIP_PLATFORM_AMD__)
                if (!herd::saw4::q4_qsa_score_prefill_rocm(
                        e->idx_q_ + size_t(row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                        e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, ai, e->st_))
#endif
                q4_qsa_score(e->idx_q_ + size_t(row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                             e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
#if defined(__HIP_PLATFORM_AMD__)
                bool topk_done = false;
#if defined(STRATA_USE_HIP)
                if (herd_rocm_qsa_topk_try)
                    topk_done = herd_rocm_qsa_topk_try(
                        e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                        e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
#endif
                if (!topk_done && !herd::saw4::q4_qsa_topk_wide_rocm(
                        e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                        e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, ai, e->st_))
#endif
                q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                            e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
                bool attend_done = false;
#if defined(STRATA_USE_HIP)
                if (herd_rocm_qsa_attend_fp16_try)
                    attend_done = herd_rocm_qsa_attend_fp16_try(
                        q + size_t(off) * hq, k_fp16, v_fp16,
                        e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                        out + size_t(off) * hq, e->score_, e->score_floats_,
                        dim, heads, kv, m, e->attn_scale_, e->st_);
#endif
                if (!attend_done)
                    herd::qsa_fp16::attend_fp16_selected_musa(
                        q + size_t(off) * hq, k_fp16, v_fp16,
                        e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
                        pos + off, m, ai, out + size_t(off) * hq,
                        heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_);
            }
            q4trace("fp16-qsa", il, n, true, batch);
            return;
        }
        if (!at && n >= kStageRows && e->awork_ != nullptr && e->blas_ != nullptr) {
            attend_batch(e->blas_, q, k_fp16, v_fp16, pos, n, e->score_, e->score_floats_,
                         e->awork_, out, dim, heads, kv, e->attn_scale_, e->st_, 0, 0, false);
            q4trace("fp16-prefill", il, n, false, batch);
            return;
        }
        herd::qsa_fp16::attend_fp16_dense_musa(
            q, k_fp16, v_fp16, out, heads, kv, pos, n, false,
            e->attn_scale_, e->st_, e->score_, int(e->score_floats_ / size_t(heads)), at, room);
        q4trace("fp16-decode", il, n, false, batch);
        return;
    }
    auto* v = reinterpret_cast<const uint8_t*>(c.v);
    if (sparse) {
        const int max_blocks = int((at ? room : pos + n) / b.idx_block);
        const int chunk = std::max(1, int(std::min<size_t>(size_t(n), e->score_floats_ / std::max(1, max_blocks))));
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        if (!q_rotated) {
            if (is_saw4()) herd::saw4::rotate_query_h128(q, int(hq), n, e->st_);
            else if (is_turbo4()) herd::turbo4::rotate_query(q, int(hq), n, e->st_);
        }
        for (int off = 0; off < n; off += chunk) {
            const int m = std::min(chunk, n - off);
            const auto* ai = at ? at + 2 * off : nullptr;
#if defined(__HIP_PLATFORM_AMD__)
            if (!herd::saw4::q4_qsa_score_prefill_rocm(
                    e->idx_q_ + size_t(row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                    e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, ai, e->st_))
#endif
            q4_qsa_score(e->idx_q_ + size_t(row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                         e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
#if defined(__HIP_PLATFORM_AMD__)
            bool topk_done = false;
#if defined(STRATA_USE_HIP)
            if (herd_rocm_qsa_topk_try)
                topk_done = herd_rocm_qsa_topk_try(
                    e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                    e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
#endif
            if (!topk_done && !herd::saw4::q4_qsa_topk_wide_rocm(
                    e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                    e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, ai, e->st_))
#endif
            q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                        e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
            herd::turbo3::attend_selected_turbo3(q + size_t(off) * hq, c.k, c.ks, v, c.vs, codec(),
                e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_, out + size_t(off) * hq,
                heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_);
        }
        q4trace("qsa", il, n, true, batch);
        return;
    }

    const bool has_images = seq == e->bound() ? !e->images_.empty() : !e->seqs_[size_t(seq)].images.empty();
    if (!at && n >= kStageRows && e->score_floats_ >=
        herd::turbo3::prefill_reserve_floats(heads, dim) + size_t(4) * size_t(heads)) {
        if ((g_cfg.bfla || g_cfg.hachi) && !has_images) {
            auto& st = slot_begin(e, seq);
            sync_layer_key(st, size_t(il), c.k);
            if (g_cfg.hachi) record_hachi_obs(st, size_t(il), q, heads, dim, pos, n, e->st_);
            if (g_cfg.bfla && try_bfla_prefill(e, st, c, il, pos, n, q, out)) {
                q4trace("bfla-prefill", il, n, false, batch);
                return;
            }
        }
        herd::turbo3::attend_prefill_turbo3(q, c.k, c.ks, v, out, dim, heads, kv, pos, n,
            false, e->attn_scale_, 0, 0, false, e->blas_, e->score_, e->score_floats_,
            nullptr, 0, e->st_, is_turbo4(), c.vs, codec(), nullptr, 0, nullptr, prefill_half_gemm, nullptr);
        q4trace("prefill", il, n, false, batch);
        return;
    }

    if (!q_rotated) {
        if (is_saw4()) herd::saw4::rotate_query_h128(q, int(hq), n, e->st_);
        else if (is_turbo4()) herd::turbo4::rotate_query(q, int(hq), n, e->st_);
    }

    if (g_cfg.hachi && !has_images) {
        auto& st = slot_begin(e, seq);
        sync_layer_key(st, size_t(il), c.k);
        if (try_hachi_decode(e, st, c, seq, il, pos, n, at, room, q, out)) {
            q4trace("hachi-decode", il, n, false, batch);
            return;
        }
    }
    decode(q, c, pos, n, false, at, room, out, dim, heads, kv, e->attn_scale_, e->st_,
           e->score_, int(e->score_floats_ / size_t(heads)));
    q4trace("decode", il, n, false, batch);
}

void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
    if (g_cfg.hachi && !batch_attn_graph && !(e->recording_ && !e->direct_) && n > 0) {
        std::vector<int> seal_seqs;
        std::vector<int64_t> seal_ends;
        const int64_t min_keys = hachi_cfg().min_seal_keys;
        for (int i = 0; i < n; ++i) {
            const auto& r = e->rows_of_[i];
            if (r.pos < min_keys) continue;
            if (b.idx_block > 0 && r.pos > e->qsa_dense_limit(b.idx_block)) continue;
            if (std::find(seal_seqs.begin(), seal_seqs.end(), r.seq) != seal_seqs.end()) continue;
            if (auto* st = slot_find(e, r.seq); st && size_t(il) < st->hachi_layers.size() &&
                st->hachi_layers[size_t(il)] && st->hachi_layers[size_t(il)]->sealed &&
                r.pos >= st->hachi_layers[size_t(il)]->seal_end)
                continue;
            seal_seqs.push_back(r.seq);
            seal_ends.push_back(r.pos);
        }
        if (!seal_seqs.empty()) seal_qwen4_slots(e, seal_seqs.data(), seal_ends.data(), int(seal_seqs.size()));
    }
    const auto* at = e->at_;
    const int dim = e->head_dim_, width = dim * e->n_kv_;
    const size_t kv = size_t(width), hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;
    bool rows_idx_done = false;
    bool rows_qkv_done = false;
    if (b.idx_block > 0) {
        const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
        float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
        if (e->lin_mixed(w5, y5, 5, n)) rows_idx_done = rows_qkv_done = true;
    }
    if (!rows_qkv_done) {
        const Dev* w3[]{&b.wq, &b.wk, &b.wv};
        float* y3[]{e->qg_, e->kraw_, e->v_};
        rows_qkv_done = e->lin_mixed(w3, y3, 3, n);
    }
    if (!rows_qkv_done) {
        e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
        e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    }

    bool any_sparse = false;
    constexpr int kMaxRowSparse =
        (RowCaches::kMax > herd::qsa_fp16::Fp16RowCaches::kMax) ? RowCaches::kMax
                                                                : herd::qsa_fp16::Fp16RowCaches::kMax;
    bool row_sparse[kMaxRowSparse]{};
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };
    bool pair_only_m2 = true;
    if (b.idx_block > 0) {
        if (!rows_idx_done) e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);
        for (int i = 0; i < n;) {
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (m_slot > 2) pair_only_m2 = false;
            bool slot_sparse = false;
            for (int j = 0; j < m_slot && !slot_sparse; j += 2) {
                const int m = std::min(2, m_slot - j);
                slot_sparse = row_room(r.pos + j, m) > e->qsa_dense_limit(b.idx_block);
            }
            if (slot_sparse) {
                any_sparse = true;
                if (i + m_slot <= kMaxRowSparse) {
                    for (int r_idx = i; r_idx < i + m_slot; ++r_idx) row_sparse[r_idx] = true;
                }
            }
            i += m_slot;
        }
    }
    const bool pair_only = pair_only_m2 && n <= Q4IdxSeqs::kMax;

    if (fp16_kv_active(e)) {
        const size_t score_floats = e->score_floats_;
        size_t score_need = 0;
        int dense_rows = 0;
        bool any_images = false;
        if (at && n <= herd::qsa_fp16::Fp16RowCaches::kMax) {
            for (int i = 0, m; i < n; i += m) {
                const auto& r = e->rows_of_[i];
                m = causal_rows(e->rows_of_, i, n);
                const bool has_img = r.seq == e->bound() ? !e->images_.empty() : !e->seqs_[size_t(r.seq)].images.empty();
                if (has_img) any_images = true;
                if (row_sparse[i]) continue;
                dense_rows += m;
                const int sized = row_room(r.pos, m);
                const int sp = herd::qsa_fp16::calc_fp16_splits(std::max(1, sized), herd::qsa_fp16::kFp16MaxSplits);
                score_need += size_t(m) * size_t(e->n_head_) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
            }
        }
        herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
        for (int r = 0; r < n && r < herd::qsa_fp16::Fp16RowCaches::kMax; ++r) {
            const auto c = q4cache(e, b, e->rows_of_[r].seq);
            fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
            fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
        }
        const bool use_fp16_prep_rows = pair_only_m2 && at && !any_images &&
            n >= 1 && n <= herd::qsa_fp16::Fp16RowCaches::kMax &&
            dim == 256 && q4_prep_fp16_heads_ok(e->n_head_, e->n_kv_) &&
            (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
        if (use_fp16_prep_rows) {
            herd::qsa_fp16::Fp16IdxRowPtrs idx_rows{};
            if (b.idx_block > 0) {
                for (int r = 0; r < n; ++r) {
                    const int seq = e->rows_of_[r].seq;
                    idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                    idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                }
            }
            const bool fuse_idx_q = (b.idx_block > 0 && any_sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
            herd::qsa_fp16::q4_prep_fp16_rows_host_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                fkc, fvc,
                b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0);
            if (any_sparse && !fuse_idx_q) {
                head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                    e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_,
                                    e->sections_, at + 1);
            }
        } else {
            const auto* at_turn = at ? (at + 1) : nullptr;
            if (b.idx_block > 0) {
                if (any_sparse) {
                    head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                        e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_,
                                        e->sections_, at_turn);
                }
                if (pair_only && at) {
                    Q4IdxSeqs seqs{};
                    for (int i = 0; i < n; ++i) {
                        const int seq = e->rows_of_[i].seq;
                        seqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                        seqs.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                    }
                    q4_idx_store_pool_seqs(e->idx_kraw_, fp(b.idx_k_norm), seqs, at, e->idx_dim_, b.idx_block,
                                           e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, e->st_);
                } else {
                    for (int i = 0; i < n;) {
                        const auto& r = e->rows_of_[i];
                        int m_slot = 1;
                        while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                        if (auto* pool = static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)))
                            q4_idx_store_pool(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                                static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                                e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                                r.pos, 0, m_slot, e->rms_eps_, e->st_, at ? (at + 2 * i) : nullptr);
                        i += m_slot;
                    }
                }
            }
            head_norm_rope_rows(e->qg_, 2 * dim, fp(b.q_norm), e->q_, dim, e->n_head_,
                                e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at_turn);
            head_norm_rope_rows(e->kraw_, dim, fp(b.k_norm), e->k_, dim, e->n_kv_,
                                e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at_turn);
            if (at && n <= herd::qsa_fp16::Fp16RowCaches::kMax) {
                herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, fkc, fvc, width, n, at, e->st_);
            } else {
                for (int i = 0; i < n;) {
                    const auto& r = e->rows_of_[i];
                    int m_slot = 1;
                    while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                    const auto c = q4cache(e, b, r.seq);
                    herd::qsa_fp16::store_fp16_musa(
                        e->k_ + size_t(i) * size_t(width), e->v_ + size_t(i) * size_t(width),
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        width, r.pos, m_slot, at ? (at + 2 * i) : nullptr, e->st_);
                    i += m_slot;
                }
            }
        }
        if (dense_rows > 0 && at && n <= herd::qsa_fp16::Fp16Seqs::kMax && score_need <= score_floats) {
            herd::qsa_fp16::Fp16Seqs fseqs{};
            float* score_at = e->score_;
            for (int i = 0, m; i < n; i += m) {
                const auto& r = e->rows_of_[i];
                m = causal_rows(e->rows_of_, i, n);
                if (row_sparse[i]) continue;
                const int64_t keep = e->pos_;
                e->pos_ = r.pos;
                const int keys1 = e->room(1);
                const int last_room = (m > 1) ? e->room(m) : keys1;
                e->pos_ = keep;
                auto& row = fseqs.row[fseqs.n++];
                row = {};
                row.q = e->q_ + size_t(i) * hq;
                row.out = e->att_ + size_t(i) * hq;
                row.k_fp16 = fkc.ptr[i];
                row.v_fp16 = fvc.ptr[i];
                row.at = at + 2 * i;
                row.keys = keys1;
                if (m > 1 && last_room != keys1) {
                    row.second_room = last_room;
                    row.room_change = int(keys1 - r.pos);
                }
                row.tokens = m;
                row.row_base = i;
                const int sp = herd::qsa_fp16::calc_fp16_splits(
                    std::max(1, row.max_room()), herd::qsa_fp16::kFp16MaxSplits);
                const size_t stride = size_t(m) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
                row.score = score_at;
                row.score_stride = int(stride);
                score_at += size_t(e->n_head_) * stride;
            }
            bool ph128_done = false;
            if (fseqs.n) {
                const bool use_ph128 = (!any_sparse && dense_rows == n && q4_can_perhead128_wo(e, b, n));
                herd::qsa_fp16::attend_fp16_seqs_musa(
                    fseqs, e->n_head_, e->n_kv_, scale, e->st_,
                    use_ph128 ? e->qg_ : nullptr,
                    use_ph128 ? e->q8_ : nullptr,
                    use_ph128 ? n : 0,
                    use_ph128 ? &ph128_done : nullptr);
            }
            if (any_sparse) {
                for (int i = 0; i < n;) {
                    const auto& r = e->rows_of_[i];
                    int m_slot = 1;
                    while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                    if (row_sparse[i]) {
                        auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                        const auto c = q4cache(e, b, r.seq);
                        for (int j = 0; j < m_slot; j += 2) {
                            const int row_i = i + j;
                            const int m = std::min(2, m_slot - j);
                            const auto* ai = at + 2 * row_i;
                            const int room = row_room(r.pos + j, m);
                            q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool, true, true);
                        }
                    }
                    i += m_slot;
                }
            }
            if (ph128_done) {
                resolve_arm_pending_perhead128()(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                e->lin(b.wo, e->att_, e->ao_, n);
            } else {
                q4project_out(e, b, n);
            }
            if (n > 1) q4trace(any_sparse ? "fp16-rows-mixed" : "fp16-rows-decode", il, n, b.idx_block > 0, true);
            return;
        }
        for (int i = 0; i < n;) {
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
            const auto c = q4cache(e, b, r.seq);
            for (int j = 0; j < m_slot; j += 2) {
                const int row_i = i + j;
                const int m = std::min(2, m_slot - j);
                const auto* ai = at ? (at + 2 * row_i) : nullptr;
                const int room = row_room(r.pos + j, m);
                q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                        pool && room > e->qsa_dense_limit(b.idx_block), true);
            }
            i += m_slot;
        }
        q4project_out(e, b, n);
        if (n > 1) q4trace("fp16-rows-decode", il, n, b.idx_block > 0, true);
        return;
    }

    if (b.idx_block > 0) {
        if (any_sparse)
            head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_,
                                e->sections_, at + 1);
        if (pair_only) {
            Q4IdxSeqs seqs{};
            for (int i = 0; i < n; ++i) {
                const int seq = e->rows_of_[i].seq;
                seqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                seqs.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
            }
            q4_idx_store_pool_seqs(e->idx_kraw_, fp(b.idx_k_norm), seqs, at, e->idx_dim_, b.idx_block,
                                   e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, e->st_);
        } else {
            for (int i = 0; i < n;) {
                const auto& r = e->rows_of_[i];
                int m_slot = 1;
                while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                if (auto* pool = static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)))
                    q4_idx_store_pool(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                        static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                        e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                        r.pos, 0, m_slot, e->rms_eps_, e->st_, at + 2 * i);
                i += m_slot;
            }
        }
    }

    if (!any_sparse && batch_attn_graph) {
        const auto& graph = *batch_attn_graph;
        const auto& shape = graph.launch[size_t(il)];
        const auto* plan = graph.device + shape.plan_index;
#if defined(__HIP_PLATFORM_AMD__)
        if (const auto* yarn = herd::saw4::capture_yarn(graph.yarn, e->recording_, e->direct_)) {
            herd::saw4::rotate_query_yarn_h128(e->qg_, fp(b.q_norm), e->q_, e->n_head_, e->n_rot_,
                                               e->theta_scale_, e->rms_eps_, n, at, *yarn, e->st_);
            head_norm_rope_rows(e->kraw_, dim, fp(b.k_norm), e->k_, dim, e->n_kv_, e->n_rot_,
                                e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            herd::saw4::store_kv_rows_device(e->k_, e->v_, &plan->k, &plan->v, int(kv), n, at, e->st_);
        } else
#endif
        {
            head_norm_rope_rows(e->qg_, 2 * dim, fp(b.q_norm), e->q_, dim, e->n_head_, e->n_rot_,
                                e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            head_norm_rope_rows(e->kraw_, dim, fp(b.k_norm), e->k_, dim, e->n_kv_, e->n_rot_,
                                e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
#if defined(__HIP_PLATFORM_AMD__)
            herd::saw4::store_kv_rows_device(e->k_, e->v_, &plan->k, &plan->v, int(kv), n, at, e->st_);
#else
            herd::saw4::store_rows_device(e->k_, &plan->k, int(kv), n, at, e->st_);
            herd::saw4::store_rows_device(e->v_, &plan->v, int(kv), n, at, e->st_);
#endif
            herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
        }
        if (shape.dense_splits)
            herd::turbo3::attend_saw4_device(plan->dense, graph.slots, std::min(4, n - graph.slots + 1),
                                             shape.dense_splits, e->n_kv_, scale, e->st_);
        if (shape.compact.splits[0] || shape.compact.splits[1] || shape.compact.splits[2])
            herd::hachi::decode_slots_device(&plan->compact, shape.compact_queries, shape.compact, scale, e->st_);
        q4project_out(e, b, n);
        if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
        return;
    }

    const auto norm = [&](const float* in, int stride, const Dev& nw, float* out, int d, int h) {
        head_norm_rope_rows(in, stride, fp(nw), out, d, h, e->n_rot_, e->theta_scale_, n, e->rms_eps_,
                            e->st_, e->sections_, at + 1);
    };
    norm(e->qg_, 2 * dim, b.q_norm, e->q_, dim, e->n_head_);
    norm(e->kraw_, dim, b.k_norm, e->k_, dim, e->n_kv_);

    const bool batch_hachi = g_cfg.hachi && hachi_cfg().enabled && e->opt_.batch != 0;
    const size_t score_floats = e->score_floats_;
    size_t score_need = 0, max_slice = 0;
    int overflow_row = -1, dense_rows = 0;
    const herd::hachi::LayerState* seals[RowCaches::kMax]{};
    bool any_images = false;
    if (at && n <= RowCaches::kMax) {
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = causal_rows(e->rows_of_, i, n);
            if (row_sparse[i]) continue;
            dense_rows += m;
            const int sized = row_room(r.pos, m);
            const bool has_img = r.seq == e->bound() ? !e->images_.empty() : !e->seqs_[size_t(r.seq)].images.empty();
            if (has_img) any_images = true;
            const auto* set = (batch_hachi && !has_img) ? slot_find(e, r.seq) : nullptr;
            const auto* bank = (set && size_t(il) < set->hachi_layers.size())
                ? set->hachi_layers[size_t(il)].get() : nullptr;
            if (bank && bank->sealed) {
                seals[i] = bank;
            } else {
                const size_t cells = row_floats(e, m, sized);
                score_need += cells;
                if (cells > max_slice) { max_slice = cells; overflow_row = i; }
            }
        }
    }
    const auto* home = is_saw4() && score_need > score_floats ? slot_find(e, 0) : nullptr;
    const size_t row_stride = max_slice / size_t(e->n_head_);
    const size_t tail_heads = home && row_stride ? (score_need - score_floats + row_stride - 1) / row_stride : 0;
    const bool overflow = home && home->overflow_score && tail_heads <= size_t(e->n_head_) &&
                          tail_heads * row_stride <= home->overflow_floats;
    if (dense_rows > 0 && !any_images && at && n <= RowCaches::kMax && (score_need <= score_floats || overflow)) {
        RowCaches keys;
        herd::turbo3::Turbo3RowCaches vals;
        herd::turbo4::Turbo4RowCaches keys4;
        herd::saw4::RowCaches skc, svc;
        for (int r = 0; r < n; ++r) {
            const int seq = e->rows_of_[r].seq;
            const auto c = q4cache(e, b, seq);
            keys4.blocks[r] = c.k;
            if (is_saw4()) {
                skc.codes[r] = c.k;
                skc.scales[r] = c.ks;
                svc.codes[r] = c.v;
                svc.scales[r] = c.vs;
            } else {
                if (!is_turbo4()) {
                    keys.codes[r] = c.k;
                    keys.scales[r] = c.ks;
                }
                vals.blocks[r] = c.v;
            }
        }
        if (is_turbo4()) {
            herd::turbo4::store_key_rows(e->k_, keys4, int(kv), n, at, e->st_);
            herd::turbo4::rotate_query(e->q_, int(hq), n, e->st_);
            herd::turbo3::store_rows(e->v_, vals, int(kv), n, at, e->st_);
        } else if (is_saw4()) {
            herd::saw4::store_key_rows(e->k_, skc, int(kv), n, at, e->st_);
            herd::saw4::store_value_rows(e->v_, svc, int(kv), n, at, e->st_);
            herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
        } else {
            store_q8_rows(e->k_, keys, int(kv), at, n, e->st_);
            herd::turbo3::store_rows(e->v_, vals, int(kv), n, at, e->st_);
        }
        herd::turbo3::Turbo3Seqs seqs{};
        herd::hachi::DecodeSlot compact[RowCaches::kMax];
        int compact_count = 0;
        float* score_at = e->score_;
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = causal_rows(e->rows_of_, i, n);
            if (row_sparse[i]) continue;
            const int64_t keep = e->pos_;
            e->pos_ = r.pos;
            const int sized = e->room(m);
            e->pos_ = keep;
            auto& row = seals[i] ? compact[compact_count].rows : seqs.row[seqs.n++];
            row = {};
            row.q = e->q_ + size_t(i) * hq;
            row.out = e->att_ + size_t(i) * hq;
            if (is_turbo4()) {
                row.k_codes = static_cast<const int8_t*>(keys4.blocks[i]);
                row.k_scales = nullptr;
                row.k_turbo4 = true;
                row.codec = herd::turbo3::KvCodec::kTurbo4K3V;
            } else if (is_saw4()) {
                row.k_codes = static_cast<const int8_t*>(skc.codes[i]);
                row.k_scales = skc.scales[i];
                row.v_scales = svc.scales[i];
                row.codec = herd::turbo3::KvCodec::kSaw4K4V;
            } else {
                row.k_codes = keys.codes[i];
                row.k_scales = keys.scales[i];
            }
            row.v_blocks = static_cast<const uint8_t*>(is_saw4() ? svc.codes[i] : vals.blocks[i]);
            row.at = at + 2 * i;
            row.keys = sized;
            if (is_saw4() && m > 1) {
                e->pos_ = r.pos;
                saw_rooms(*e, row, m);
                e->pos_ = keep;
            }
            row.tokens = m;
            if (seals[i]) {
                compact[compact_count++].seal = seals[i];
            } else {
                const size_t floats = row_floats(e, m, sized);
                row.score_stride = int(floats / size_t(e->n_head_));
                row.score = score_at;
                if (overflow && i == overflow_row) {
                    row.score_tail = home->overflow_score;
                    row.tail_heads = int(tail_heads);
                }
                score_at += floats - size_t(row.tail_heads) * size_t(row.score_stride);
            }
        }
        if (seqs.n) herd::turbo3::attend_seqs_turbo3(seqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
        if (compact_count && (e->n_head_ != 16 || e->n_kv_ != 2 ||
                             !herd::hachi::decode_slots(compact, compact_count, e->score_, score_floats, scale, e->st_))) {
            for (int k = 0; k < compact_count; ++k) {
                const auto& row = compact[k].rows;
                for (int t = 0; t < row.tokens; ++t) {
                    const int room = row.room(t);
                    if (!herd::hachi::decode_layer(*compact[k].seal, row.q + size_t(t) * hq, row.k_codes, row.k_scales,
                            row.v_blocks, row.v_scales, row.out + size_t(t) * hq, dim, e->n_head_, e->n_kv_,
                            0, 1, false, scale, row.at + 2 * t, room, row.codec, e->st_))
                        throw std::logic_error("herd-hachi: failed to decode published batch seal");
                }
            }
        }
        if (any_sparse) {
            for (int i = 0; i < n;) {
                const auto& r = e->rows_of_[i];
                int m_slot = 1;
                while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                if (row_sparse[i]) {
                    auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                    const auto c = q4cache(e, b, r.seq);
                    for (int j = 0; j < m_slot; j += 2) {
                        const int row_i = i + j;
                        const int m = std::min(2, m_slot - j);
                        const auto* ai = at + 2 * row_i;
                        const int room = row_room(r.pos + j, m);
                        q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool, true, true, true);
                    }
                }
                i += m_slot;
            }
        }
        q4project_out(e, b, n);
        if (n > 1) q4trace(any_sparse ? "rows-mixed" : "rows-decode", il, n, b.idx_block > 0, true);
        return;
    }

    for (int i = 0; i < n;) {
        const auto& r = e->rows_of_[i];
        int m_slot = 1;
        while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
        auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
        for (int j = 0; j < m_slot; j += 2) {
            const int row_i = i + j;
            const int m = std::min(2, m_slot - j);
            const auto* ai = at + 2 * row_i;
            const int room = row_room(r.pos + j, m);
            const auto c = q4cache(e, b, r.seq);
            store(c, e->k_ + size_t(row_i) * size_t(width), e->v_ + size_t(row_i) * size_t(width),
                  width, r.pos + j, m, ai, e->st_);
            q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                    pool && room > e->qsa_dense_limit(b.idx_block), true);
        }
        i += m_slot;
    }
    q4project_out(e, b, n);
    if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
}

void (*original_q4attn)(Qwen4*, Qwen4::Block&, int, int64_t, int) = nullptr;
void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (!q4compressed(e)) {
#if defined(STRATA_USE_HIP)
        if (herd_q4_attn_pair_try && herd_q4_attn_pair_try(e, &b, il, pos, n)) return;
#endif
        return original_q4attn(e, b, il, pos, n);
    }
    if (e->rows_of_) return q4rows(e, b, il, n);
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(n) : 0;
    const bool sparse = b.idx_block > 0 && (at ? room : pos + n) > e->qsa_dense_limit(b.idx_block);
    const bool use_fp16_prep = fp16_kv_active(e) && !axes && n >= 1 && n <= 8 &&
        e->head_dim_ == 256 && q4_prep_fp16_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
    bool projected = false;
    if (b.idx_block > 0) {
        if (sparse) {
            const Dev* w[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
            float* y[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
            projected = e->lin_mixed(w, y, 5, n);
        } else {
            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
            projected = e->lin_mixed(w4, y4, 4, n);
        }
        if (!projected) {
            if (sparse) e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, e->xq_);
            else e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, e->xq_);
        }
        if (!use_fp16_prep) {
            e->idx_store_pool(b, pos, n);
            if (sparse)
                head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_, e->idx_heads_,
                               e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes,
                               e->sections_, at ? at + 1 : nullptr);
        }
    }
    if (!projected) {
        const Dev* w[]{&b.wq, &b.wk, &b.wv};
        float* y[]{e->qg_, e->kraw_, e->v_};
        projected = e->lin_mixed(w, y, 3, n);
        if (!projected) {
            e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
            if (use_fp16_prep) {
                const Dev* wkv[]{&b.wk, &b.wv};
                float* ykv[]{e->kraw_, e->v_};
                if (!e->lin_mixed(wkv, ykv, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
            }
        }
    }
    if (use_fp16_prep) {
        const Cache c = q4cache(e, b, e->bound());
        const bool fuse_idx_q = (b.idx_block > 0 && sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
        if (n == 1) {
            herd::qsa_fp16::q4_prep_fp16_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                b.idx_block > 0 ? b.idx_pool : nullptr,
                b.idx_block, e->n_rot_, e->theta_scale_, pos, first, e->rms_eps_, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0);
        } else {
            herd::qsa_fp16::q4_prep_fp16_window_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                b.idx_block > 0 ? b.idx_pool : nullptr,
                b.idx_block, e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0, false);
        }
        if (sparse && !fuse_idx_q) {
            head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_, e->idx_heads_,
                           e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes,
                           e->sections_, at ? at + 1 : nullptr);
        }
        q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false);
        q4project_out(e, b, n);
        return;
    }
    head_norm_rope(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    q4store(e, b, pos, n, projected);
    q4apply(e, b, q4cache(e, b, e->bound()), e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false);
    q4project_out(e, b, n);
}

constexpr uint32_t q4_archive_version = 0x51340100u;
uint32_t layout_tag_bits(const Qwen4* e) noexcept {
    if (fp16_kv_active(e)) return 0x80u;
    return is_saw4() ? 3u : is_turbo4() ? 2u : 1u;
}

size_t (*original_q4row_bytes)(const Qwen4*) = nullptr;
void (*original_q4save)(Qwen4*, int64_t, int64_t, uint8_t*) = nullptr;
void (*original_q4load)(Qwen4*, const uint8_t*, int64_t, int64_t, int64_t, int64_t) = nullptr;

template<class Fn>
void q4planes(const Qwen4* e, Fn&& fn) {
    const auto p = q4_planes(e);
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        const auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        fn(b.k_codes, p.key_codes, 1);
        if (p.key_scales) fn(b.k_scales, p.key_scales, 1);
        fn(b.v_codes, p.value_codes, 1);
        if (p.value_scales) fn(b.v_scales, p.value_scales, 1);
        if (b.idx_block > 0 && b.idx_pool) fn(b.idx_pool, size_t(e->idx_dim_) * sizeof(float), b.idx_block);
    }
}

size_t q4row_bytes(const Qwen4* e) {
    if (!q4compressed(e)) return original_q4row_bytes(e);
    size_t size = sizeof(uint32_t);
    q4planes(e, [&](const void*, size_t bytes, int) { size += bytes; });
    return size;
}

void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
    if (!q4compressed(e)) return original_q4save(e, first, n, dst);
    herd::turbo_kv::Rows range;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context, first, n, first, n, sizeof(uint32_t), range))
        fail("Qwen4 save rows outside context");
    if (!n) return;
    const int src_seq = herd::turbo_kv::b1_vmm::save_source_seq(e, first, n);
    const uint32_t tag = q4_archive_version | layout_tag_bits(e);
    for (int64_t i = 0; i < n; ++i) std::memcpy(dst + size_t(i) * sizeof(tag), &tag, sizeof(tag));
    dst += range.copy_bytes;
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed save rows");
    q4planes(e, [&](const void* ptr, size_t width, int per) {
        const void* live_ptr = (src_seq == e->bound_) ? ptr : e->seq_buf(src_seq, const_cast<void*>(ptr));
        const auto* src = static_cast<const uint8_t*>(live_ptr);
        if (per == 1) {
            ck(cudaMemcpy(dst, src + size_t(first) * width, size_t(n) * width, cudaMemcpyDeviceToHost),
               "Qwen4 save KV plane");
        } else {
            const int64_t lo = first / per, hi = (first + n) / per;
            std::memset(dst, 0, size_t(n) * width);
            if (hi > lo) {
                const size_t count_b = size_t(hi - lo);
                std::vector<uint8_t> tmp(count_b * width);
                ck(cudaMemcpy(tmp.data(), src + size_t(lo) * width, count_b * width,
                              cudaMemcpyDeviceToHost), "Qwen4 save QSA pool");
                for (size_t b = 0; b < count_b; ++b) {
                    const size_t row = size_t((lo + int64_t(b)) * per + per - 1 - first);
                    std::memcpy(dst + row * width, tmp.data() + b * width, width);
                }
            }
        }
        dst += size_t(n) * width;
    });
}

void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (!q4compressed(e)) return original_q4load(e, src, from, count, first, n);
    herd::turbo_kv::Rows range;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context, from, count, first, n, sizeof(uint32_t), range))
        fail("Qwen4 load rows outside saved context");
    if (!n) return;
    const uint32_t expected_tag = q4_archive_version | layout_tag_bits(e);
    for (int64_t i = 0; i < n; ++i) {
        uint32_t tag = 0;
        std::memcpy(&tag, src + range.archive_offset + size_t(i) * sizeof(tag), sizeof(tag));
        if (tag != expected_tag) fail("Qwen4 archive layout/version mismatch");
    }
    src += range.archive_plane_bytes;
    e->cover(first + n);
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed load rows");
    q4planes(e, [&](void* ptr, size_t width, int per) {
        auto* dst = static_cast<uint8_t*>(ptr);
        if (per == 1) {
            ck(cudaMemcpyAsync(dst + size_t(first) * width, src + size_t(first - from) * width,
                               size_t(n) * width, cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load KV plane");
        } else {
            const int64_t lo = (first + per) / per - 1, hi = (first + n) / per;
            if (hi > lo) {
                const size_t count_b = size_t(hi - lo);
                std::vector<uint8_t> tmp(count_b * width);
                for (size_t b = 0; b < count_b; ++b) {
                    const size_t srow = size_t((lo + int64_t(b)) * per + per - 1 - from);
                    std::memcpy(tmp.data() + b * width, src + srow * width, width);
                }
                ck(cudaMemcpy(dst + size_t(lo) * width, tmp.data(), count_b * width,
                              cudaMemcpyHostToDevice), "Qwen4 load QSA pool");
            }
        }
        src += size_t(count) * width;
    });
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed load completion");
    if (auto* st = slot_find(e, e->bound())) {
        const bool had_sealed = std::any_of(st->hachi_layers.begin(), st->hachi_layers.end(),
            [](const auto& b) { return b && b->sealed; });
        reset_slot_state(*st);
        if (had_sealed && e->opt_.batch != 0 && g_cfg.hachi) {
            slot_begin(e, 0).sealed_recordings_stale = true;
            advance_hachi_epoch(e);
        }
        if (had_sealed && g_cfg.hachi && e->opt_.graphs) {
            e->drop_recordings();
            e->trim_step_graphs(0, true);
        }
    }
}

void (*original_keep)(Engine*, int) = nullptr;
void q4keep(Engine* base, int n) {
    const auto* q4 = dynamic_cast<Qwen4*>(base);
    if (!q4) return original_keep(base, n);
    const int64_t first = base->pos_;
    const int offered = base->win_;
    original_keep(base, n);
    if (n < offered && (g_cfg.bfla || g_cfg.hachi)) {
        if (auto* st = slot_find(q4, base->bound())) {
            const int64_t new_pos = first + n;
            st->prompt.reset();
            for (auto& idx : st->bfla_layers) idx.invalidate_from(int(new_pos));
            bool cleared_sealed = false;
            for (auto& bank : st->hachi_layers)
                if (bank && bank->sealed && new_pos < bank->seal_end) {
                    bank.reset();
                    cleared_sealed = true;
                }
            if (cleared_sealed) {
                if (base->opt_.batch != 0) {
                    slot_begin(q4, 0).sealed_recordings_stale = true;
                    advance_hachi_epoch(q4);
                }
                if (base->opt_.graphs) {
                    base->drop_recordings();
                    base->trim_step_graphs(0, true);
                }
            }
            for (auto& ob : st->obs)
                if (ob.end_pos > new_pos) ob.clear_meta();
        }
    }
}

int (*original_q4_head_key)(const Qwen4*, int, int) = nullptr;
int q4_head_key(const Qwen4* ce, int il, int n) {
    const int orig = original_q4_head_key(ce, il, n);
    auto* e = const_cast<Qwen4*>(ce);
    const auto& b = e->blocks_[size_t(il)];
    if (!g_cfg.hachi || !q4compressed(e) || b.gdn) return orig;
    if (e->opt_.batch != 0 && e->in_step_) {
        const auto* home = slot_find(e, 0);
        return orig + 32 * (home ? home->graph_epoch : 0);
    }
    if (e->recording_ && !e->direct_) {
        std::fprintf(stderr, "[herd-hachi] fatal: Qwen4 head_key called during graph capture\n");
        std::abort();
    }
    const int64_t pos = e->pos();
    bool sealed = false;
    auto* home = e->opt_.batch != 0 ? slot_find(e, 0) : nullptr;
    if (home && e->opt_.graphs && home->sealed_recordings_stale) {
        e->drop_recordings();
        home->sealed_recordings_stale = false;
    }
    if (auto* st = slot_find(e, e->bound()); st && size_t(il) < st->hachi_layers.size()) {
        auto& bank = st->hachi_layers[size_t(il)];
        if (bank && bank->sealed && pos < bank->seal_end) {
            bank.reset();
            if (e->opt_.batch != 0) {
                slot_begin(e, 0).sealed_recordings_stale = true;
                advance_hachi_epoch(e);
            }
            if (e->opt_.graphs) {
                e->drop_recordings();
                e->trim_step_graphs(0, true);
            }
        }
        sealed = bank && bank->sealed;
    }
    const bool has_images = !e->images_.empty();
    const bool sparse = b.idx_block > 0 && pos + n > e->qsa_dense_limit(b.idx_block);
    const bool pending = !e->in_step_ && !sealed && !sparse && !has_images &&
        n < kStageRows && e->kv_ring() == 0 && (e->n_kv_ == 1 || e->n_kv_ == 2) &&
        pos + n >= hachi_cfg().min_seal_keys;
    if (orig < 0 || orig > (INT_MAX - 2) / 3) fail("Qwen4 head_key graph key overflow");
    if (pending && e->opt_.graphs) e->rec_off_ = std::max(e->rec_off_, 1);
    return orig * 3 + (sealed ? 1 : pending ? 2 : 0);
}

void (*original_load_state)(Engine*, const uint8_t*, int64_t) = nullptr;
void q4load_state(Engine* base, const uint8_t* src, int64_t pos) {
    thread_local int load_state_depth = 0;
    const bool is_top = (load_state_depth == 0);
    if (is_top && base) {
        herd::turbo_kv::b1_vmm::reclaim_on_load_state(base, pos, [](Engine* cur) {
            on_vmm_swap(cur);
        });
        for (Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && pos < cur->pos_) {
                if (auto* st = slot_find(q4, cur->bound())) {
                    const bool had_sealed = std::any_of(st->hachi_layers.begin(), st->hachi_layers.end(),
                        [](const auto& b) { return b && b->sealed; });
                    reset_slot_state(*st);
                    if (had_sealed && cur->opt_.batch != 0 && g_cfg.hachi) {
                        slot_begin(q4, 0).sealed_recordings_stale = true;
                        advance_hachi_epoch(q4);
                    }
                    if (had_sealed && g_cfg.hachi && cur->opt_.graphs) {
                        herd::turbo_kv::b1_vmm::DeviceGuard dev(cur->device_);
                        cur->drop_recordings();
                        cur->trim_step_graphs(0, true);
                    }
                }
            }
        }
    }
    struct LoadStateDepthGuard {
        int& depth;
        ~LoadStateDepthGuard() { --depth; }
    } depth_guard{load_state_depth};
    ++load_state_depth;
    original_load_state(base, src, pos);
}

void* original_q4dtor = nullptr;
void q4dtor(Qwen4* e) {
    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) prev_dev = -1;
    if (e) {
        for (Engine* cur = e->next_.get(); cur != nullptr; cur = cur->next_.get()) {
            (void)cudaSetDevice(cur->device_);
            if (cur->st_) (void)cudaStreamSynchronize(cs(cur->st_));
        }
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(cs(e->st_));
        if (e->st_ && (!e->graphs_.empty() || !e->step_passes_.empty() || !e->rec_made_.empty())) {
            try {
                ++e->rec_call_;
                e->drop_recordings();
                e->trim_step_graphs(0, true);
            } catch (...) {
            }
            for (void* graph : e->graphs_)
                if (graph) (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph));
            e->graphs_.clear();
            e->step_passes_.clear();
            e->rec_made_.clear();
            (void)cudaGetLastError();
        }
        release_engine(e);
        herd::turbo_kv::b1_vmm::release_engine(e);
        if (prev_dev >= 0 && prev_dev != e->device_) (void)cudaSetDevice(prev_dev);
    }
    if (original_q4dtor) reinterpret_cast<void (*)(Qwen4*)>(original_q4dtor)(e);
}

}  // namespace

int register_seams(Config cfg) {
    g_cfg = cfg;
    if (cfg.mode == Mode::kUnset) return 0;

    int count = herd::qwen4_cache::register_allocator("turboquant-kv", &q4alloc);
    struct Seam {
        const char* name;
        const char* symbol;
        void* replacement;
        void** original;
    };
    const Seam seams[] = {
        {"turboquant-kv.qwen4_load_geometry", "_ZN6strata4poly5Qwen413load_geometryEv",
         herd::raw(&q4geometry), reinterpret_cast<void**>(&original_q4geometry)},
        {"turboquant-kv.qwen4_head_key", "_ZNK6strata4poly5Qwen48head_keyEii",
         herd::raw(&q4_head_key), reinterpret_cast<void**>(&original_q4_head_key)},
        {"turboquant-kv.qwen4_attn", "_ZN6strata4poly5Qwen44attnERNS1_5BlockEili",
         herd::raw(&q4attn), reinterpret_cast<void**>(&original_q4attn)},
        {"turboquant-kv.qwen4_attn_store", "_ZN6strata4poly5Qwen410attn_storeERNS1_5BlockElib",
         herd::raw(&q4store), reinterpret_cast<void**>(&original_q4store)},
        {"turboquant-kv.qwen4_card_row_bytes", "_ZNK6strata4poly5Qwen414card_row_bytesEv",
         herd::raw(&q4row_bytes), reinterpret_cast<void**>(&original_q4row_bytes)},
        {"turboquant-kv.qwen4_save_card_rows", "_ZN6strata4poly5Qwen414save_card_rowsEllPh",
         herd::raw(&q4save), reinterpret_cast<void**>(&original_q4save)},
        {"turboquant-kv.qwen4_load_card_rows", "_ZN6strata4poly5Qwen414load_card_rowsEPKhllll",
         herd::raw(&q4load), reinterpret_cast<void**>(&original_q4load)},
    };
    for (const auto& s : seams) {
        void* target = herd::resolve(s.symbol);
        if (!target) {
            std::fprintf(stderr, "turboquant-kv: required Qwen4 symbol %s not found\n", s.symbol);
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", s.name, target, s.replacement, s.original, nullptr);
        ++count;
    }

    {
        void* load_sym = herd::resolve("_ZN6strata4poly6Engine10load_stateEPKhl");
        void* dtor_sym = herd::resolve("_ZN6strata4poly5Qwen4D1Ev");
        if (!dtor_sym) dtor_sym = herd::resolve("_ZN6strata4poly5Qwen4D2Ev");
        if (!load_sym || !dtor_sym) {
            std::fprintf(stderr, "turboquant-kv: required Qwen4 lifecycle symbol not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.qwen4_load_state", load_sym,
                            herd::raw(&q4load_state), reinterpret_cast<void**>(&original_load_state), nullptr);
        (void)herd::add_for("turboquant-kv", "turboquant-kv.qwen4_dtor", dtor_sym,
                            herd::raw(&q4dtor), &original_q4dtor, nullptr);
        count += 2;
    }
    if (cfg.bfla || cfg.hachi) {
        void* keep_sym = herd::resolve("_ZN6strata4poly6Engine4keepEi");
        if (!keep_sym) {
            std::fprintf(stderr, "turboquant-kv: required Qwen4 keep symbol not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.qwen4_keep", keep_sym,
                            herd::raw(&q4keep), reinterpret_cast<void**>(&original_keep), nullptr);
        ++count;
    }
    return count;
}

void on_reset(Engine* base) {
    auto* e = dynamic_cast<Qwen4*>(base);
    if (!e) return;
    if (auto* st = slot_find(e, e->bound())) {
        const bool had_sealed = std::any_of(st->hachi_layers.begin(), st->hachi_layers.end(),
            [](const auto& b) { return b && b->sealed; });
        reset_slot_state(*st);
        if (had_sealed && base->opt_.batch != 0 && g_cfg.hachi) {
            slot_begin(e, 0).sealed_recordings_stale = true;
            advance_hachi_epoch(e);
        }
    }
    if (g_cfg.hachi && base->opt_.graphs) {
        base->drop_recordings();
        base->trim_step_graphs(0, true);
    }
}

bool multi_draft_active(const Engine& base) {
    const auto* e = dynamic_cast<const Qwen4*>(&base);
    return e && is_saw4() && g_cfg.hachi && hachi_cfg().enabled && q4compressed(e) &&
        e->opt_.batch && e->rows_ >= 4 && e->n_kv_ == 2 && e->n_head_ == 16 && e->head_dim_ == 256;
}

void prepare_hachi_batch_step(Engine& base, const int* slots, int count, std::uint32_t offers_packed) {
    auto* e = dynamic_cast<Qwen4*>(&base);
    if (!e || !q4compressed(e) || !g_cfg.hachi || !hachi_cfg().enabled || !e->opt_.batch) return;
    if (count < 1 || count > std::min({8, e->rows_, e->sequences()}) || !e->step_seqs_.empty()) return;
    if (e->recording_ && !e->direct_) throw std::logic_error("herd-hachi: step preflight during capture");
    int rows = count;
    for (int i = 0; i < count; ++i) {
        const int slot = slots[i];
        const int m = 1 + int((offers_packed >> (2 * i)) & 3u);
        if (slot < 0 || slot >= e->sequences() || std::count(slots, slots + i, slot)) return;
        const int64_t pos = slot == e->bound() ? e->pos_ : e->seqs_[size_t(slot)].pos;
        if (pos < 0 || pos > e->opt_.max_context - m) return;
        rows += m - 1;
    }
    if (rows > std::min(16, e->rows_) || rows - count > 8) return;
    e->end_read();
    std::vector<int> seal_seqs;
    std::vector<int64_t> seal_ends;
    seal_seqs.reserve(size_t(count));
    seal_ends.reserve(size_t(count));
    const int64_t min_keys = hachi_cfg().min_seal_keys;
    for (int i = 0; i < count; ++i) {
        const int seq = slots[i];
        const int64_t pos = seq == e->bound() ? e->pos_ : e->seqs_[size_t(seq)].pos;
        if (pos >= 16384) {
            if (auto* st = slot_find(e, seq)) {
                for (auto& idx : st->bfla_layers) idx.reset();
                st->prompt.reset();
            }
        }
        if (pos < min_keys) continue;
        seal_seqs.push_back(seq);
        seal_ends.push_back(pos);
    }
    if (!seal_seqs.empty()) seal_qwen4_slots(e, seal_seqs.data(), seal_ends.data(), int(seal_seqs.size()));
}

void on_vmm_swap(Engine* base) {
    auto* e = dynamic_cast<Qwen4*>(base);
    if (!e || !q4compressed(e)) return;
    for (int s = 0; s < e->sequences(); ++s) {
        auto* st = slot_find(e, s);
        if (!st) continue;
        if (st->layer_keys.size() != e->blocks_.size())
            st->layer_keys.resize(e->blocks_.size(), nullptr);
        for (size_t il = 0; il < e->blocks_.size(); ++il) {
            const auto& b = e->blocks_[il];
            st->layer_keys[il] = (!b.gdn && e->runs(int(il))) ? q4cache(e, b, s).k : nullptr;
        }
    }
}

void on_copy_seq(Engine* base, int from, int to) {
    auto* e = dynamic_cast<Qwen4*>(base);
    if (!e || from == to) return;
    const int64_t from_pos = from == base->bound_ ? base->pos_ : base->seqs_[size_t(from)].pos;
    auto* src = slot_find(e, from);
    auto& dst = slot_begin(e, to);
    const bool dst_had_sealed = std::any_of(dst.hachi_layers.begin(), dst.hachi_layers.end(),
        [](const auto& b) { return b && b->sealed; });
    bool changed_sealed = dst_had_sealed;
    dst.prompt.reset();
    for (auto& idx : dst.bfla_layers) idx.reset();
    bool copied_obs = false;
    for (size_t il = 0; il < e->blocks_.size(); ++il) {
        const auto& b = e->blocks_[il];
        if (src && il < src->layer_keys.size())
            src->layer_keys[il] = (!b.gdn && e->runs(int(il))) ? q4cache(e, b, from).k : nullptr;
        dst.layer_keys[il] = (!b.gdn && e->runs(int(il))) ? q4cache(e, b, to).k : nullptr;
        if (src && il < src->hachi_layers.size() && src->hachi_layers[il] &&
            src->hachi_layers[il]->sealed && src->hachi_layers[il]->seal_end <= from_pos) {
            dst.hachi_layers[il] = src->hachi_layers[il];
            dst.obs[il].clear_meta();
            changed_sealed = true;
        } else {
            dst.hachi_layers[il].reset();
            if (src && il < src->obs.size() && src->obs[il].count > 0 &&
                src->obs[il].d_obs_q && src->obs[il].end_pos <= from_pos) {
                const size_t cells = size_t(src->obs[il].count) * size_t(e->n_head_) * size_t(e->head_dim_);
                float* d_out = dst.obs[il].ensure(cells);
                ck(cudaMemcpyAsync(d_out, src->obs[il].d_obs_q, cells * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cs(e->st_)), "Qwen4 copy Hachi obs_q");
                dst.obs[il].count = src->obs[il].count;
                dst.obs[il].start_pos = src->obs[il].start_pos;
                dst.obs[il].end_pos = src->obs[il].end_pos;
                copied_obs = true;
            } else {
                dst.obs[il].clear_meta();
            }
        }
    }
    if (changed_sealed && base->opt_.batch != 0 && g_cfg.hachi) {
        slot_begin(e, 0).sealed_recordings_stale = true;
        advance_hachi_epoch(e);
    }
    if (copied_obs) ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 copy Hachi obs_q sync");
}

void on_trim_kv(Engine* base, int64_t end) {
    auto* e = dynamic_cast<Qwen4*>(base);
    if (!e || !g_cfg.bfla) return;
    auto& st = slot_begin(e, e->bound());
    st.prompt.admit(e->pos(), end, e->opt_.max_context);
}

bool plan_batch_graph(Qwen4& e, const Engine::Row* rows, int count, int slots, std::vector<int>& key) {
    if (!is_saw4() || !g_cfg.hachi || !hachi_cfg().enabled || !q4compressed(&e)) return false;
    if (e.n_kv_ != 2 || e.n_head_ != 16 || e.head_dim_ != 256 || slots < 1 || slots > 8 ||
        count < slots || count > std::min(e.rows_, std::min(16, slots + 8))) return false;
    int groups = 0;
    for (int i = 0; i < count; ++groups) i += causal_rows(rows, i, count);
    if (groups != slots) return false;
    auto* home = slot_find(&e, 0);
    if (!home) return false;
    auto& graph = home->batch_graph;
    if (!graph.host) {
        const size_t bytes = sizeof(BatchAttnLayer) * size_t(e.n_attn_);
        graph.host = static_cast<BatchAttnLayer*>(e.hmalloc(bytes, "Qwen4 cohort attention plans"));
        graph.device = static_cast<BatchAttnLayer*>(e.dmalloc(bytes, "Qwen4 cohort attention plans"));
        graph.launch.resize(e.blocks_.size());
    }
    const size_t score_cells = e.score_floats_;
    const size_t hq = size_t(e.n_head_) * size_t(e.head_dim_);
    graph.slots = slots;
    key.push_back(slots);
#if defined(__HIP_PLATFORM_AMD__)
    graph.yarn = nullptr;
    if (e.n_rot_ > 0 && e.n_rot_ <= e.head_dim_ && e.n_rot_ % 2 == 0 && herd::yarn::active_rows_config)
        graph.yarn = herd::yarn::active_rows_config();
    if (graph.yarn) {
        for (int i = 0; i < count; i += causal_rows(rows, i, count)) {
            const int seq = rows[i].seq;
            const auto& images = seq == e.bound() ? e.images_ : e.seqs_[size_t(seq)].images;
            if (!images.empty()) {
                graph.yarn = nullptr;
                break;
            }
        }
    }
    if (graph.yarn) key.back() += 8;
#endif
    int layers = 0;
    for (int il = e.lo_; il < e.hi_; ++il) {
        auto& b = e.blocks_[size_t(il)];
        if (!e.runs(il) || b.gdn) continue;
        auto& plan = graph.host[layers];
        auto& shape = graph.launch[size_t(il)];
        plan = {};
        shape = {};
        shape.plan_index = layers++;
        herd::hachi::DecodeSlot sealed[8];
        int compact_count = 0, max_room = 0;
        size_t dense_cells = 0, largest = 0;
        herd::turbo3::Turbo3SeqsRow* wide = nullptr;
        for (int i = 0, s = 0, m; i < count; i += m, ++s) {
            const auto& r = rows[i];
            m = causal_rows(rows, i, count);
            const auto pos = e.pos_;
            e.pos_ = r.pos;
            const int launch_room = e.room(4);
            e.pos_ = pos;
            if (b.idx_block > 0 && launch_room > e.qsa_dense_limit(b.idx_block)) return false;
            const auto kv = q4cache(&e, b, r.seq);
            for (int j = i; j < i + m; ++j) {
                plan.k.codes[j] = kv.k;
                plan.k.scales[j] = kv.ks;
                plan.v.codes[j] = kv.v;
                plan.v.scales[j] = kv.vs;
            }
            const auto* set = slot_find(&e, r.seq);
            const auto* bank = (set && size_t(il) < set->hachi_layers.size())
                ? set->hachi_layers[size_t(il)].get() : nullptr;
            auto& out = bank && bank->sealed ? sealed[compact_count++].rows : plan.dense[s];
            out = {};
            out.q = e.q_ + size_t(i) * hq;
            out.out = e.att_ + size_t(i) * hq;
            out.k_codes = kv.k;
            out.k_scales = kv.ks;
            out.v_blocks = reinterpret_cast<const uint8_t*>(kv.v);
            out.v_scales = kv.vs;
            out.at = e.at_ + 2 * i;
            out.tokens = m;
            e.pos_ = r.pos;
            saw_rooms(e, out, m);
            e.pos_ = pos;
            out.codec = herd::turbo3::KvCodec::kSaw4K4V;
            if (bank && bank->sealed) {
                sealed[compact_count - 1].seal = bank;
                continue;
            }
            if (out.keys <= 128) return false;
            const auto cells = row_floats(&e, m, out.max_room());
            out.score_stride = int(cells / size_t(e.n_head_));
            dense_cells += cells;
            if (cells > largest) { largest = cells; wide = &out; }
            max_room = std::max(max_room, launch_room);
        }
        if (dense_cells > score_cells) {
            const size_t stripe = size_t(wide->score_stride);
            const size_t tail = (dense_cells - score_cells + stripe - 1) / stripe;
            if (tail > size_t(e.n_head_) || tail * stripe > home->overflow_floats) return false;
            wide->score_tail = home->overflow_score;
            wide->tail_heads = int(tail);
        }
        float* score = e.score_;
        for (int s = 0; s < slots; ++s) {
            auto& row = plan.dense[s];
            if (!row.tokens) continue;
            row.score = score;
            score += size_t(e.n_head_ - row.tail_heads) * size_t(row.score_stride);
        }
        if (compact_count && !herd::hachi::plan_decode_slots(sealed, compact_count, e.score_, score_cells,
                                                              e.st_, plan.compact, shape.compact, shape.compact_queries))
            return false;
        shape.dense_splits = max_room ? herd::turbo3::saw_split_count(max_room) : 0;
        key.push_back(shape.dense_splits);
        for (const int splits : shape.compact.splits) key.push_back(splits);
    }
    ck(cudaMemcpyAsync(graph.device, graph.host, sizeof(BatchAttnLayer) * size_t(layers),
                       cudaMemcpyHostToDevice, cs(e.st_)), "Qwen4 cohort attention plan");
    batch_attn_graph = &graph;
    return true;
}

void clear_batch_graph() { batch_attn_graph = nullptr; }

// Wave R8-B: Multi-sequence batched KV store for blk.40 MTP commit (eliminates serial 1-row wk/wv weight re-reads).
extern "C" __attribute__((visibility("default"))) bool herd_q4_attn_store_rows(
    strata::poly::Qwen4* q, strata::poly::Qwen4::Block* B, int n, bool is_draft) {
    (void)is_draft;
    if (!q || !B || n < 1 || n > herd::qsa_fp16::Fp16RowCaches::kMax) return false;
    if (!q->rows_of_ || q->n_rows_of_ < n || !q->at_) return false;
    if (!fp16_kv_active(q)) return false;

    herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
    const int max_seqs = q->sequences();
    for (int r = 0; r < n; ++r) {
        const int seq = q->rows_of_[r].seq;
        if (seq < 0 || seq >= max_seqs) return false;
        const bool has_img = (seq == q->bound()) ? !q->images_.empty() : !q->seqs_[size_t(seq)].images.empty();
        if (has_img) return false;
        const auto c = q4cache(q, *B, seq);
        if (!c.k || !c.v) return false;
        fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
        fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
    }

    const Dev* ws[2] = {&B->wk, &B->wv};
    float* ys[2] = {q->kraw_, q->v_};
    if (!q->lin_mixed(ws, ys, 2, n)) {
        q->lin_pair(B->wk, B->wv, q->xn_, q->kraw_, q->v_, n, q->xq_);
    }
    const int dim = q->head_dim_;
    const int width = q->n_kv_ * dim;
    head_norm_rope_rows(q->kraw_, dim, fp(B->k_norm), q->k_, dim, q->n_kv_,
                        q->n_rot_, q->theta_scale_, n, q->rms_eps_, q->st_,
                        q->sections_, q->at_ + 1);
    herd::qsa_fp16::store_fp16_rows_musa(q->k_, q->v_, fkc, fvc, width, n, q->at_, q->st_);
    return true;
}

}  // namespace herd::turbo_kv::qwen4_hip

#endif  // STRATA_USE_HIP
