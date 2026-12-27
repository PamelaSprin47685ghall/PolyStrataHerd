// Turbo3 integration for the pinned Qwen35 engine.
#include <algorithm>
#include <cmath>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)
#include <vector>
#include <strata/quant/fp16.hpp>
#endif
#include <herd/module.hpp>
#include <herd/patch.hpp>
#if defined(STRATA_USE_HIP)
#include <qwen35.hpp>
#include <qwen4.hpp>
#include "qwen4_hip.hpp"
#include <runtime.hpp>
#include <strata/hip_compat/cublas_v2.h>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>
#include <saw4_gpu.hpp>
#include <attention_gpu.hpp>
#include <kv_storage_layout.hpp>
#include <herd_kv/qwen35_cache_binding.hpp>
#include <bfla_prefill.hpp>
#include "hachi_gpu.hpp"
#include "softopt_proto_kernels.hpp"
#include "saw_k6v2_plane.hpp"
#include "vmm_kv_plane.hpp"
#include "b1_vmm_lease.hpp"
#if defined(__HIP_PLATFORM_AMD__)
namespace herd::yarn {
// YaRN and TurboQuant remain independently selectable.
const strata::poly::RopeYarn* active_rows_config() __attribute__((weak));
}
#endif

namespace {
using namespace strata::poly;
using Block = Qwen35::Block;
using Open = std::unique_ptr<Engine> (*)(const Options&);
Open original_open = nullptr;
thread_local bool opening_turbo = false;

// Defined below with the HERD_TQ_KV accessors; declared here because the layout banner in
// open_turbo() prints which cache form is live before the engine is opened.
bool is_turbo4();
bool is_saw4();

std::unique_ptr<Engine> open_turbo(const Options& o) {
    // --kv keeps its upstream meaning: the engine still sees q8_0 for its own checks.
    // HERD_TQ_KV, not --kv, selects the byte layout this module keeps in that cache.
    static const char* const kLayout = [] {
        std::fprintf(stderr, "[herd] turboquant-kv: HERD_TQ_KV=%s\n",
                     is_saw4() ? "saw4k4v (H128+G128 K4+V4, 528 B/row, symmetric 128-pt Rademacher WHT)"
                     : is_turbo4() ? "turbo4k3v (4-bit keys, 3-bit values)"
                                   : "turbo3v (q8 keys, 3-bit values)");
        return "";
    }();
    (void)kLayout;
    if (o.kv_format != KvFmt::kQ8_0)
        throw std::runtime_error("turboquant-kv requires --kv q8_0 (the layout comes from HERD_TQ_KV)");
    if (o.basinkv)
        throw std::runtime_error("turboquant-kv does not support --basinkv: use resident TurboQuant KV");
    const Shards file(o.model);
    const auto* arch = file.get("general.architecture");
    if (!arch || (arch->s != "qwen35moe" && arch->s != "qwen4exp"))
        throw std::runtime_error("turboquant-kv supports only the qwen35moe and qwen4exp architectures");
    struct OpenScope {
        bool previous = std::exchange(opening_turbo, true);
        ~OpenScope() { opening_turbo = previous; }
    } opening;
    auto engine = original_open(o);
    if (!dynamic_cast<Qwen35*>(engine.get()) && !dynamic_cast<Qwen4*>(engine.get()))
        throw std::runtime_error("turboquant-kv: engine is not Qwen35 or Qwen4");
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
//   saw4k4v       H128+G128 4-bit K + 4-bit V (symmetric Rademacher WHT), 528 B/row
//
// An unrecognised value aborts in preflight(), before a seam is installed, so a typo
// can never fall back to a different layout silently.
enum class TqKv { kUnset, kTurbo3V, kTurbo4K3V, kSaw4K4V };

TqKv tq_kv() {
    static const TqKv mode = [] {
        const char* v = std::getenv("HERD_TQ_KV");
        if (!v || !*v || std::strcmp(v, "none") == 0) return TqKv::kUnset;
        if (std::strcmp(v, "turbo3v") == 0) return TqKv::kTurbo3V;
        if (std::strcmp(v, "turbo4k3v") == 0) return TqKv::kTurbo4K3V;
        if (std::strcmp(v, "saw4k4v") == 0) return TqKv::kSaw4K4V;
        std::fprintf(stderr, "[herd] turboquant-kv: invalid HERD_TQ_KV='%s' (expected none|turbo3v|turbo4k3v|saw4k4v)\n", v);
        std::abort();
    }();
    return mode;
}
bool is_turbo4() { return tq_kv() == TqKv::kTurbo4K3V; }
bool is_saw4() { return tq_kv() == TqKv::kSaw4K4V; }

bool rocm_qsa_fp16_kv() {
    static const bool on = [] {
        const char* v = std::getenv("HERD_ROCM_QSA_FP16_KV");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "[herd] turboquant-kv: invalid HERD_ROCM_QSA_FP16_KV='%s' (expected 0|1)\n", v);
        std::abort();
    }();
    return on;
}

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
SpinLock g_slot_lock;

// The opt-in BFLA post-RoPE prototype index is owned per bound sequence and
// full-attention layer. The engine teardown seam releases its device buffers.
const herd::bfla::Config& bfla_cfg() {
    static const herd::bfla::Config c = herd::bfla::parse_config_from_env();
    return c;
}
struct BflaIndexSet {
    std::vector<herd::bfla::LayerIndex> layers;
    herd::bfla::PromptFrontier prompt;
    std::vector<herd::bfla::GroupRoute> group_routes;
};
struct BflaSlotKey {
    const Engine* engine;
    int slot;
    bool operator==(const BflaSlotKey& o) const { return engine == o.engine && slot == o.slot; }
};
struct BflaSlotHash {
    std::size_t operator()(const BflaSlotKey& k) const noexcept {
        return std::size_t(reinterpret_cast<std::uintptr_t>(k.engine)) ^
               (std::size_t(k.slot) * std::size_t(0x9e3779b97f4a7c15ull));
    }
};
std::unordered_map<BflaSlotKey, BflaIndexSet*, BflaSlotHash>& bfla_table() {
    static auto* table = new std::unordered_map<BflaSlotKey, BflaIndexSet*, BflaSlotHash>();
    return *table;
}
// A cache (re)allocation for one bound sequence. take_bound() replays alloc_caches() with
// the engine pointed back at an already-allocated sequence; that sequence's index still
// matches its cache, so an existing set is kept and only a missing one is created. A fresh
// open (!e->axes_), position 0, copy_seq, and restore drop stale indices explicitly.
BflaIndexSet& bfla_begin(Qwen35* e, int slot) {
    SpinGuard guard(g_slot_lock);
    auto& table = bfla_table();
    const BflaSlotKey key{e, slot};
    auto it = table.find(key);
    if (it == table.end()) {
        auto* set = new BflaIndexSet();
        set->layers.resize(e->blocks_.size());
        table.emplace(key, set);
        return *set;
    }
    if (it->second->layers.size() != e->blocks_.size())
        it->second->layers.resize(e->blocks_.size());
    return *it->second;
}
BflaIndexSet& bfla_begin(Qwen35* e) { return bfla_begin(e, e->bound()); }
BflaIndexSet* bfla_find(Qwen35* e, int slot) {
    SpinGuard guard(g_slot_lock);
    auto& table = bfla_table();
    auto it = table.find(BflaSlotKey{e, slot});
    return it == table.end() ? nullptr : it->second;
}
BflaIndexSet* bfla_find(Qwen35* e) { return bfla_find(e, e->bound()); }

using TrimKv = size_t (*)(Engine*, int64_t);
TrimKv original_trim_kv = nullptr;
size_t trim_kv_turbo(Engine* first, int64_t end) {
    const size_t freed = original_trim_kv(first, end);
    // Session::generate hands trim_kv the entire prompt after resume, before
    // any read/eval slices. Do not recover it from KV reach (cover also grows
    // that value during decode). Each bound sequence has its own frontier.
    for (Engine* card = first; card; card = card->next_.get()) {
        if (auto* e = dynamic_cast<Qwen35*>(card)) {
            if (auto* set = bfla_find(e))
                set->prompt.admit(e->pos(), end, e->opt_.max_context);
        } else if (dynamic_cast<Qwen4*>(card)) {
            herd::turbo_kv::qwen4_hip::on_trim_kv(card, end);
        }
    }
    return freed;
}

// HachiWare: structural KV compression on the decode path, opt-in through HERD_HACHI.
// One LayerState + rolling prompt-end obs_q buffer per (engine, bound sequence,
// Full-Attention layer), keyed like BFLA and guarded by g_slot_lock.
// Solo resets preserve device pointers. Batched resets retire graph identities
// before releasing immutable banks, which may still be shared with another slot.
const herd::hachi::Config& hachi_cfg() {
    static const herd::hachi::Config c = herd::hachi::parse_config_from_env();
    return c;
}
struct HachiLayerObs {
    float* d_obs_q = nullptr;
    size_t cap_floats = 0;
    int count = 0;
    int64_t end_pos = 0;
    int64_t start_pos = 0;
    bool saw_multiaxis = false;
    bool punched = false;  // backing rows were replaced by compact-only storage
    herd::hachi::SealRetry seal_retry;
    void clear_meta() noexcept { count = 0; end_pos = 0; start_pos = 0; saw_multiaxis = false; }
};
struct BatchAttnLayer {
    herd::saw4::RowCaches k, v;
    herd::turbo3::Turbo3SeqsRow dense[8];
    herd::hachi::SkinnyCohort compact;
};
struct BatchAttnLaunch {
    int plan_index;
    int dense_splits;
    herd::hachi::SkinnyLaunch compact;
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

struct HachiSlotSet {
    // Shared only after publication. A batch copy carries this immutable
    // prefix together with the live VMM topology; the destination writes its
    // own tail. Single-sequence mode can rewind its private exact recent bank.
    std::vector<std::shared_ptr<herd::hachi::LayerState>> layers;
    std::vector<HachiLayerObs> obs;
    bool sealed_recordings_stale = false;
    int graph_epoch = 0;
    float* overflow_score = nullptr; // engine allocation, tracked by slot 0
    size_t overflow_floats = 0;
    BatchAttnGraph batch_graph; // only the service-sequence entry owns a plan
    herd::hachi::SealProjectionStreams seal_projection; // used by service sequence 0
};

bool value_q8(const Qwen35*, const Block&);
std::unordered_map<BflaSlotKey, HachiSlotSet*, BflaSlotHash>& hachi_table() {
    static auto* table = new std::unordered_map<BflaSlotKey, HachiSlotSet*, BflaSlotHash>();
    return *table;
}
HachiSlotSet& hachi_begin(Qwen35* e, int slot) {
    SpinGuard guard(g_slot_lock);
    auto& table = hachi_table();
    const BflaSlotKey key{e, slot};
    auto it = table.find(key);
    if (it == table.end()) {
        auto* set = new HachiSlotSet();
        set->layers.resize(e->blocks_.size());
        set->obs.resize(e->blocks_.size());
        table.emplace(key, set);
        return *set;
    }
    if (it->second->layers.size() != e->blocks_.size())
        it->second->layers.resize(e->blocks_.size());
    if (it->second->obs.size() != e->blocks_.size())
        it->second->obs.resize(e->blocks_.size());
    return *it->second;
}
HachiSlotSet& hachi_begin(Qwen35* e) { return hachi_begin(e, e->bound()); }
HachiSlotSet* hachi_find(Qwen35* e, int slot) {
    SpinGuard guard(g_slot_lock);
    auto& table = hachi_table();
    auto it = table.find(BflaSlotKey{e, slot});
    return it == table.end() ? nullptr : it->second;
}
HachiSlotSet* hachi_find(Qwen35* e) { return hachi_find(e, e->bound()); }
float* hachi_layer_obs_buf(HachiLayerObs& ho, size_t need_floats) {
    if (need_floats == 0) return nullptr;
    if (need_floats > ho.cap_floats) {
        if (ho.d_obs_q) {
            (void)cudaFree(ho.d_obs_q);
            ho.d_obs_q = nullptr;
            ho.cap_floats = 0;
        }
        ck(cudaMalloc(reinterpret_cast<void**>(&ho.d_obs_q), need_floats * sizeof(float)),
           "herd-hachi obs_q scratch alloc");
        ho.cap_floats = need_floats;
    }
    return ho.d_obs_q;
}
void hachi_reset_slot(HachiSlotSet& set, bool batched) {
    for (auto& hs : set.layers) if (hs && hs->sealed) {
        set.sealed_recordings_stale = true;
        if (batched) hs.reset();
        else hs->reset();
    }
    for (auto& ho : set.obs) {
        ho.clear_meta();
        ho.punched = false;
        ho.seal_retry = {};
    }
}

// L2 HIP VMM sparse KV planes, active ONLY when HERD_HACHI=1 and device VMM is supported.
// Keeps exact linear VA `base + row * row_bytes` while letting HachiWare physically unmap
// sealed mid-range chunks (2 MiB recommended BOs on RX 6800) and return VRAM to the driver.
bool vmm_active() {
    if (!hachi_cfg().enabled) return false;
    static const bool supported = [] {
        const bool ok = herd::vmm::query_vmm_support(0, nullptr);
        if (!ok) {
            std::fprintf(stderr,
                "[herd-hachi] HIP VMM unsupported on device 0; falling back to upstream kv_alloc (0 VMM reclaim)\n");
        }
        return ok;
    }();
    return supported;
}

bool vmm_engine_enabled(const Engine* e) {
    return (e->opt_.batch == 0 || is_saw4()) && vmm_active();
}

void on_engine_vmm_swap(Engine* cur);

using Cover = void (*)(Engine*, int64_t);
Cover original_cover = nullptr;
using VmmSettle = void (*)(Engine*);
VmmSettle original_vmm_settle = nullptr;
using VmmMap = void (*)(Engine*, Engine::Mapped&, size_t, size_t, const char*);
VmmMap original_vmm_map = nullptr;
thread_local Engine* covering_scales = nullptr;
thread_local bool defer_scale_fence = false;
thread_local bool cover_needs_settle = false;

void vmm_settle_turbo(Engine* e) {
    if (e == covering_scales && defer_scale_fence) cover_needs_settle = true;
    else original_vmm_settle(e);
}

void vmm_map_turbo(Engine* e, Engine::Mapped& map, size_t bytes, size_t piece, const char* what) {
    if (e != covering_scales || !std::any_of(e->kv_.begin(), e->kv_.end(),
            [&](const Engine::Kv& kv) { return &kv == &map; })) {
        original_vmm_map(e, map, bytes, piece, what);
        return;
    }
    struct Defer {
        Defer() { defer_scale_fence = true; }
        ~Defer() { defer_scale_fence = false; }
    } defer;
    original_vmm_map(e, map, bytes, piece, what);
}

void cover_turbo(Engine* e, int64_t end) {
    herd::turbo_kv::b1_vmm::reclaim_on_cover(e, [](Engine* cur) {
        on_engine_vmm_swap(cur);
    });
    // Native load() maps every reserved KV byte if it fits after expert fill.
    // On the sparse path that estimate includes only scales: codes are not
    // in Engine::kv_, and grow and reclaim independently. Mapping scales for
    // untouched rows commits thousands of tiny ROCm BOs and spends the
    // headroom the code pages will need. Keep native initial cover(1) and
    // all actual request growth; skip only the speculative full-context cover.
    if (opening_turbo && end == e->opt_.max_context && end > e->kv_rows_ &&
        e->kv_rows_ > 0 && !e->kv_.empty() && vmm_engine_enabled(e)) return;
    // Pool-backed maps enqueue clears of recycled pages inside vmm_map;
    // those need their native fence before each first use. Unpooled scales
    // do not touch the new pages until cover returns.
    if (!vmm_engine_enabled(e) || e->pool_on_ || end <= e->kv_rows_ || e->kv_.empty()) {
        original_cover(e, end);
        return;
    }
    struct ScaleCover {
        Engine* engine;
        explicit ScaleCover(Engine* e) : engine(e) { covering_scales = e; }
        ~ScaleCover() {
            covering_scales = nullptr;
            if (std::exchange(cover_needs_settle, false)) original_vmm_settle(engine);
        }
    } cover(e);
    original_cover(e, end);
}

struct VmmLayerPlanes {
    herd::vmm::VmmKvPlane k_codes;
    herd::vmm::VmmKvPlane k_scales;
    herd::vmm::VmmKvPlane v_codes;
    herd::vmm::VmmKvPlane v_scales;

    int64_t next_punch_end(size_t end) const noexcept {
        // No eligible boundary within the reservation means no retry on this prefix.
        int64_t next = INT64_MAX;
        for (const auto* p : {&k_codes, &k_scales, &v_codes, &v_scales}) {
            if (!p->valid()) continue;
            const size_t boundary = herd::hachi::next_punch_boundary(end, p->row_bytes(), p->chunk_bytes());
            if (boundary <= p->max_rows()) next = std::min(next, int64_t(boundary));
        }
        return next;
    }

    void release() noexcept {
        k_codes.release();
        k_scales.release();
        v_codes.release();
        v_scales.release();
    }
    bool ensure_mapped(size_t first_row, size_t end_row, void* stream) {
        herd::vmm::VmmKvPlane* planes[4];
        size_t count = 0;
        for (auto* plane : {&k_codes, &k_scales, &v_codes, &v_scales})
            if (plane->valid()) planes[count++] = plane;
        return herd::vmm::VmmKvPlane::ensure_mapped(planes, count, first_row, end_row, stream);
    }
    size_t punch_hole(size_t first_row, size_t end_row, void* stream, bool defer_settle = false) {
        size_t freed = 0;
        if (k_codes.valid()) freed += k_codes.punch_hole(first_row, end_row, stream, true, defer_settle);
        if (k_scales.valid()) freed += k_scales.punch_hole(first_row, end_row, stream, true, defer_settle);
        if (v_codes.valid()) freed += v_codes.punch_hole(first_row, end_row, stream, true, defer_settle);
        if (v_scales.valid()) freed += v_scales.punch_hole(first_row, end_row, stream, true, defer_settle);
        return freed;
    }
    bool is_range_mapped(size_t first_row, size_t end_row) const noexcept {
        if (k_codes.valid() && !k_codes.is_range_mapped(first_row, end_row)) return false;
        if (k_scales.valid() && !k_scales.is_range_mapped(first_row, end_row)) return false;
        if (v_codes.valid() && !v_codes.is_range_mapped(first_row, end_row)) return false;
        if (v_scales.valid() && !v_scales.is_range_mapped(first_row, end_row)) return false;
        return true;
    }
    bool copy_mapped_from(const VmmLayerPlanes& src, size_t end_row, void* stream) {
        if (k_codes.valid() && src.k_codes.valid() && !k_codes.copy_mapped_from(src.k_codes, end_row, stream)) return false;
        if (k_scales.valid() && src.k_scales.valid() && !k_scales.copy_mapped_from(src.k_scales, end_row, stream)) return false;
        if (v_codes.valid() && src.v_codes.valid() && !v_codes.copy_mapped_from(src.v_codes, end_row, stream)) return false;
        if (v_scales.valid() && src.v_scales.valid() && !v_scales.copy_mapped_from(src.v_scales, end_row, stream)) return false;
        return true;
    }
    size_t mapped_bytes() const noexcept {
        return k_codes.mapped_bytes() + k_scales.mapped_bytes() +
               v_codes.mapped_bytes() + v_scales.mapped_bytes();
    }
};
bool bfla_trace();

struct VmmSlotSet {
    std::vector<VmmLayerPlanes> layers;
    struct Parked {
        std::vector<herd::vmm::VmmKvPlane*> planes;
        size_t rows = 0;
        uint8_t* host = nullptr;
        size_t capacity = 0;
        void reserve(size_t bytes) {
            if (bytes <= capacity) return;
            if (host) ck(hipHostFree(std::exchange(host, nullptr)), "free parked KV codes");
            ck(hipHostMalloc(reinterpret_cast<void**>(&host), bytes, hipHostMallocDefault), "allocate pinned KV park");
            capacity = bytes;
        }
        void clear() {
            rows = 0;
            planes.clear();
        }
        ~Parked() { if (host) (void)hipHostFree(host); }
    } parked;
};
std::unordered_map<BflaSlotKey, VmmSlotSet*, BflaSlotHash>& vmm_table() {
    static auto* table = new std::unordered_map<BflaSlotKey, VmmSlotSet*, BflaSlotHash>();
    return *table;
}
VmmSlotSet& vmm_begin(Qwen35* e, int slot) {
    SpinGuard guard(g_slot_lock);
    auto& table = vmm_table();
    const BflaSlotKey key{e, slot};
    auto it = table.find(key);
    if (it == table.end()) {
        auto* set = new VmmSlotSet();
        set->layers.resize(e->blocks_.size());
        table.emplace(key, set);
        return *set;
    }
    if (it->second->layers.size() != e->blocks_.size())
        it->second->layers.resize(e->blocks_.size());
    return *it->second;
}
VmmSlotSet& vmm_begin(Qwen35* e) { return vmm_begin(e, e->bound()); }
VmmSlotSet* vmm_find(const Engine* e, int slot) {
    SpinGuard guard(g_slot_lock);
    auto& table = vmm_table();
    auto it = table.find(BflaSlotKey{e, slot});
    return it == table.end() ? nullptr : it->second;
}
void reset_qwen35_slot_state(Engine* cur, int seq) {
    auto* q = dynamic_cast<Qwen35*>(cur);
    if (!q) return;
    if (bfla_cfg().enabled) {
        if (auto* set = bfla_find(q, seq)) {
            set->prompt.reset();
            for (auto& idx : set->layers) idx.reset();
        }
    }
    if (hachi_cfg().enabled) {
        if (auto* set = hachi_find(q, seq)) hachi_reset_slot(*set, q->opt_.batch != 0);
    }
}
void b1_vmm_swap_planes(Engine* cur, int a, int b, bool unmap_target) {
    auto* q = dynamic_cast<Qwen35*>(cur);
    if (!q || !vmm_engine_enabled(q) || a < 0 || b < 0) return;
    auto& sa = vmm_begin(q, a);
    auto& sb = vmm_begin(q, b);
    if (unmap_target) {
        for (auto& lp : sb.layers) lp.release();
    }
    sa.parked.clear();
    sb.parked.clear();
    std::swap(sa.layers, sb.layers);
}
void b1_vmm_unmap_seq_planes(Engine* cur, int seq) {
    auto* q = dynamic_cast<Qwen35*>(cur);
    if (!q || !vmm_engine_enabled(q) || seq < 0) return;
    if (auto* vs = vmm_find(q, seq)) {
        for (auto& lp : vs->layers) lp.release();
        vs->parked.clear();
    }
}
void on_engine_vmm_swap(Engine* cur) {
    herd::turbo_kv::qwen4_hip::on_vmm_swap(cur);
    if (dynamic_cast<Qwen35*>(cur)) {
        reset_qwen35_slot_state(cur, 0);
        reset_qwen35_slot_state(cur, 1);
    }
}
void on_engine_b1_copy_seq(Engine* cur, int from, int to) {
    herd::turbo_kv::qwen4_hip::on_vmm_swap(cur);
    herd::turbo_kv::qwen4_hip::on_copy_seq(cur, from, to);
    if (dynamic_cast<Qwen35*>(cur)) {
        reset_qwen35_slot_state(cur, from);
        reset_qwen35_slot_state(cur, to);
    }
}
// Sequence 0 is the server's admission sequence. Its dense codes can be
// parked while other slots decode, but it remains a valid prefix source.
// Never park compact history, even if a particular code plane has no holes.
bool park_service_codes(Qwen35* e, VmmSlotSet& set, size_t pos) {
    auto& parked = set.parked;
    if (parked.rows || pos < 8192 || pos > 16384) return false;
    const auto* history = hachi_find(e, 0);
    if (std::any_of(history->layers.begin(), history->layers.end(),
                    [](const auto& bank) { return bank && bank->sealed; })) return false;
    size_t bytes = 0;
    for (auto& layer : set.layers)
        for (auto* p : {&layer.k_codes, &layer.v_codes}) {
            if (!p->valid()) continue;
            if (!p->is_range_mapped(0, pos)) {
                parked.planes.clear();
                return false;
            }
            parked.planes.push_back(p);
            bytes += pos * p->row_bytes();
        }
    if (parked.planes.empty()) return false;
    using Clock = std::chrono::steady_clock;
    const bool trace = bfla_trace();
    const auto start = trace ? Clock::now() : Clock::time_point{};
    parked.reserve(bytes);
    const auto transfer = trace ? Clock::now() : Clock::time_point{};
    parked.rows = pos;
    auto* out = parked.host;
    for (auto* p : parked.planes) {
        const size_t n = pos * p->row_bytes();
        ck(cudaMemcpyAsync(out, p->data(), n, cudaMemcpyDeviceToHost, cs(e->st_)), "park service KV codes");
        out += n;
    }
    ck(cudaStreamSynchronize(cs(e->st_)), "park service KV fence");
    const auto copied = trace ? Clock::now() : Clock::time_point{};
    size_t returned = 0;
    for (auto* p : parked.planes) returned += p->punch_hole(0, p->max_rows(), e->st_, true, true);
    if (trace) {
        using Ms = std::chrono::duration<double, std::milli>;
        std::fprintf(stderr, "[herd-hachi] parked service codes rows=%zu released=%zuB pinned_ms=%.3f d2h_ms=%.3f retire_ms=%.3f\n",
            pos, returned, Ms(transfer - start).count(), Ms(copied - transfer).count(), Ms(Clock::now() - copied).count());
    }
    return returned != 0;
}

void restore_parked_codes(Qwen35* e, VmmSlotSet& set, size_t rows) {
    auto& parked = set.parked;
    if (!parked.rows) return;
    if (rows) {
        if (rows > parked.rows || !herd::vmm::VmmKvPlane::ensure_mapped(
                parked.planes.data(), parked.planes.size(), 0, rows, e->st_))
            throw std::runtime_error("turboquant-kv: cannot restore parked service KV codes");
        const auto* in = parked.host;
        for (auto* p : parked.planes) {
            ck(cudaMemcpyAsync(p->data(), in, rows * p->row_bytes(), cudaMemcpyHostToDevice, cs(e->st_)),
                "restore service KV codes");
            in += parked.rows * p->row_bytes();
        }
        ck(cudaStreamSynchronize(cs(e->st_)), "restore service KV fence");
    }
    parked.clear();
}

void vmm_release_engine(const Engine* e) {
    std::vector<VmmSlotSet*> dead;
    {
        SpinGuard guard(g_slot_lock);
        auto& table = vmm_table();
        for (auto it = table.begin(); it != table.end(); ) {
            if (it->first.engine == e) {
                if (it->second) dead.push_back(it->second);
                it = table.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto* set : dead) {
        for (auto& lp : set->layers) lp.release();
        delete set;
    }
}
void release_engine_bfla_hachi(const Engine* e) {
    std::vector<BflaIndexSet*> dead_bfla;
    std::vector<HachiSlotSet*> dead_hachi;
    {
        SpinGuard guard(g_slot_lock);
        if (bfla_cfg().enabled) {
            auto& table = bfla_table();
            for (auto it = table.begin(); it != table.end(); ) {
                if (it->first.engine == e) {
                    if (it->second) dead_bfla.push_back(it->second);
                    it = table.erase(it);
                } else {
                    ++it;
                }
            }
        }
        {
            auto& table = hachi_table();
            for (auto it = table.begin(); it != table.end(); ) {
                if (it->first.engine == e) {
                    if (it->second) dead_hachi.push_back(it->second);
                    it = table.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    for (auto* s : dead_bfla) delete s;
    for (auto* s : dead_hachi) {
        for (auto& ho : s->obs) {
            if (ho.d_obs_q) (void)cudaFree(ho.d_obs_q);
            ho.d_obs_q = nullptr;
            ho.cap_floats = 0;
        }
        delete s;
    }
}
void vmm_ensure_layer_mapped(const Engine* e, int slot, size_t layer_idx,
                             size_t first_row, size_t end_row, void* stream) {
    if (!vmm_engine_enabled(e) || first_row >= end_row) return;
    auto* vset = vmm_find(e, slot);
    if (!vset || layer_idx >= vset->layers.size() ||
        !vset->layers[layer_idx].ensure_mapped(first_row, end_row, stream)) {
        std::fprintf(stderr, "turboquant-kv: VMM mapping failed or slot missing\n");
        std::abort();
    }
}
// A fresh request following a seal reopens a hole in the first chunk of
// each layer. Map them together before the first graph or eager store so
// the Linux page-table fence cannot synchronize separately for every plane.
bool vmm_map_slot_rows(VmmSlotSet& set, size_t first, size_t end, void* stream) {
    std::vector<herd::vmm::VmmKvPlane*> missing;
    for (auto& lp : set.layers)
        for (auto* p : {&lp.k_codes, &lp.k_scales, &lp.v_codes, &lp.v_scales})
            if (p->valid() && !p->is_range_mapped(first, end)) missing.push_back(p);
    if (!herd::vmm::VmmKvPlane::ensure_mapped(missing.data(), missing.size(), first, end, stream)) {
        std::fprintf(stderr, "turboquant-kv: VMM cohort layer mapping failed\n");
        std::abort();
    }
    return !missing.empty();
}

herd::hachi::RoPEParams sealed_rope(const herd::hachi::LayerState& hs) {
    return {hs.rope_n_rot, hs.rope_theta_scale};
}

void advance_hachi_epoch(Qwen35* e);
void hachi_rewind(Qwen35* e, Block& b, size_t il, int64_t pos, bool dense_prefill) {
    auto* set = hachi_find(e);
    if (!set || il >= set->layers.size()) return;
    auto& bank = set->layers[il];
    auto& obs = set->obs[il];
    if (pos == 0) obs.clear_meta();
    if (pos == 0 || dense_prefill) obs.seal_retry = {};
    if (pos > 0 && pos < obs.end_pos) {
        const bool multiaxis = obs.saw_multiaxis;
        obs.clear_meta();
        obs.saw_multiaxis = multiaxis;
    }
    if (!bank || !bank->sealed || pos < 0) return;
    auto& hs = *bank;
    if (e->opt_.batch != 0) {
        if (pos >= hs.seal_end) return;
        if (pos != 0)
            throw std::runtime_error("herd-hachi: cannot overwrite immutable batched compact history");
        ck(cudaStreamSynchronize(cs(e->st_)), "Hachi compact history reset");
        set->sealed_recordings_stale = true;
        advance_hachi_epoch(e);
        bank.reset();
        obs.punched = false;
        return;
    }
    if (!dense_prefill && pos >= hs.seal_end) return;
    const int64_t recent_start = hs.sink + hs.mid_len;
    if (pos > 0 && !dense_prefill && pos >= recent_start) {
        // Keep the recorded split geometry; update the compact/live boundary
        // before any graph can read a row that was reopened for writing.
        hs.rewind_recent(pos, e->st_);
        return;
    }
    // Dense keys use a distinct graph key. Retire the sealed graphs before
    // the next seal mutates routing, split geometry or buffer addresses.
    set->sealed_recordings_stale = true;
    if (pos > 0 && obs.punched) {
        const size_t restore_end = size_t(std::min(pos, hs.seal_end));
        vmm_ensure_layer_mapped(e, e->bound(), il, 0, restore_end, e->st_);
        if (!herd::hachi::unseal_layer(hs, b.k_codes, b.k_scales,
                reinterpret_cast<unsigned char*>(b.v_codes), b.v_scales,
                e->head_dim_, e->n_kv_, hs.codec, 0, restore_end, e->st_, sealed_rope(hs))) {
            throw std::runtime_error("herd-hachi: failed to restore retained KV rows");
        }
        if (bfla_cfg().enabled) {
            if (auto* indices = bfla_find(e)) indices->layers[il].reset();
        }
    }
    hs.reset();
    obs.punched = false;
}

using HeadKey = int (*)(const Qwen35*, int, int);
HeadKey original_head_key = nullptr;
int head_key_turbo(const Qwen35* ce, int il, int n) {
    const int orig = original_head_key(ce, il, n);
    auto* e = const_cast<Qwen35*>(ce);
    auto& b = e->blocks_[size_t(il)];
    if (b.gdn || (e->opt_.batch != 0 && !is_saw4())) return orig;
    if (e->opt_.batch != 0 && e->in_step_) {
        const auto* home = hachi_find(e, 0);
        return orig + 32 * home->graph_epoch;
    }
    if (e->recording_ && !e->direct_) {
        std::fprintf(stderr, "[herd-hachi] fatal: head_key called during graph capture\n");
        std::abort();
    }
    const int64_t pos = e->pos();
    if (pos < 0 || n < 0 || pos > e->opt_.max_context || n > e->opt_.max_context - pos) {
        std::fprintf(stderr, "[herd-hachi] fatal: invalid graph frontier\n");
        std::abort();
    }
    hachi_rewind(e, b, size_t(il), pos, n >= kStageRows);
    auto* set = hachi_find(e);
    const bool sealed = set && set->layers[size_t(il)] && set->layers[size_t(il)]->sealed;
    if (set && e->opt_.batch != 0 && e->opt_.graphs && set->sealed_recordings_stale) {
        e->drop_recordings();
        set->sealed_recordings_stale = false;
    }
    const bool pending = !e->in_step_ && !sealed && set && n < kStageRows && e->kv_ring() == 0 &&
        !value_q8(e, b) && e->n_kv_ == 2 && pos + n >= hachi_cfg().min_seal_keys &&
        set->obs[size_t(il)].seal_retry.ready(pos + n);
    if (orig < 0 || orig > (INT_MAX - 2) / 3) {
        std::fprintf(stderr, "[herd-hachi] fatal: graph key overflow\n");
        std::abort();
    }
    // Do not replay an existing dense recording on the call that must seal.
    if (pending && e->opt_.graphs) e->rec_off_ = std::max(e->rec_off_, 1);
    const int key = orig * 3 + (sealed ? 1 : pending ? 2 : 0);
    if (!vmm_engine_enabled(e)) return key;
    const int slot = e->bound();
    auto* vset = vmm_find(e, slot);
    if (!vset || size_t(il) >= vset->layers.size()) {
        std::fprintf(stderr, "[herd-hachi] fatal: missing VMM frontier\n");
        std::abort();
    }
    restore_parked_codes(e, *vset, size_t(pos));
    auto& lp = vset->layers[size_t(il)];
    const int64_t end = pos + n;
    const int64_t max_ctx = e->opt_.max_context;
    const size_t check_end = size_t(end + (e->opt_.batch ? 0 : std::min<int64_t>(512, max_ctx - end)));
    const size_t map_end = size_t(end + (e->opt_.batch ? 0 : std::min<int64_t>(4096, max_ctx - end)));
    const auto needs_map = [&](const herd::vmm::VmmKvPlane& p) {
        return p.valid() && p.mapped_end_row_from(size_t(pos)) < check_end;
    };
    if (needs_map(lp.k_codes) || needs_map(lp.k_scales) || needs_map(lp.v_codes) || needs_map(lp.v_scales)) {
        if (pos == 0 || e->opt_.batch) vmm_map_slot_rows(*vset, size_t(pos), map_end, e->st_);
        else vmm_ensure_layer_mapped(e, slot, size_t(il), size_t(pos), map_end, e->st_);
    }
    return key;
}

struct BatchKv {
    int8_t* k;
    uint16_t* ks;
    uint8_t* v;
    uint16_t* vs;
};

void* vmm_seq_plane_ptr(Qwen35* e, int seq, size_t layer_idx, int kind, void* fallback) {
    if (!vmm_engine_enabled(e)) return fallback ? e->seq_buf(seq, fallback) : nullptr;
    auto* vset = vmm_find(e, seq);
    if (!vset || layer_idx >= vset->layers.size()) {
        std::fprintf(stderr, "turboquant-kv: missing VMM slot set for sequence\n");
        std::abort();
    }
    const auto& lp = vset->layers[layer_idx];
    switch (kind) {
        case 0: return lp.k_codes.valid() ? lp.k_codes.data() : (fallback ? e->seq_buf(seq, fallback) : nullptr);
        case 1: return lp.k_scales.valid() ? lp.k_scales.data() : (fallback ? e->seq_buf(seq, fallback) : nullptr);
        case 2: return lp.v_codes.valid() ? lp.v_codes.data() : (fallback ? e->seq_buf(seq, fallback) : nullptr);
        case 3: return lp.v_scales.valid() ? lp.v_scales.data() : (fallback ? e->seq_buf(seq, fallback) : nullptr);
        default: return nullptr;
    }
}
BatchKv batch_kv(Qwen35* e, int slot, size_t il, const Block& b) {
    return {static_cast<int8_t*>(vmm_seq_plane_ptr(e, slot, il, 0, b.k_codes)),
            static_cast<uint16_t*>(vmm_seq_plane_ptr(e, slot, il, 1, b.k_scales)),
            static_cast<uint8_t*>(vmm_seq_plane_ptr(e, slot, il, 2, b.v_codes)),
            static_cast<uint16_t*>(vmm_seq_plane_ptr(e, slot, il, 3, b.v_scales))};
}

// Reset all slot entries for an Engine* on fresh open (defeats Engine* address reuse).
void reset_engine_slots(const Engine* e) {
    if (vmm_active()) vmm_release_engine(e);
    SpinGuard guard(g_slot_lock);
    if (bfla_cfg().enabled) {
        for (auto& kv : bfla_table()) {
            if (kv.first.engine == e && kv.second) {
                kv.second->prompt.reset();
                for (auto& idx : kv.second->layers) idx.reset();
            }
        }
    }
    if (hachi_cfg().enabled) {
        for (auto& kv : hachi_table()) {
            if (kv.first.engine == e && kv.second) hachi_reset_slot(*kv.second, e->opt_.batch != 0);
        }
    }
}
// The storage codec of the live layout, named the way attention_overhaul.hip does.
herd::turbo3::KvCodec eff_codec() {
    return is_saw4() ? herd::turbo3::KvCodec::kSaw4K4V
         : is_turbo4() ? herd::turbo3::KvCodec::kTurbo4K3V
                       : herd::turbo3::KvCodec::kTurbo3V;
}
std::atomic<std::uint64_t> g_hachi_hits{0};
// Position-only native head keys are used while Engine::step builds cohort
// graph keys. A fresh epoch on any publication/topology change makes all
// previous capture descriptors unreachable, including whole-step captures.
void advance_hachi_epoch(Qwen35* e) {
    auto& epoch = hachi_find(e, 0)->graph_epoch;
    if (epoch >= (INT_MAX - 32) / 32) std::abort();
    ++epoch;
}

// Qwen35 destructor seam for BFLA/Hachi releases all L2 VMM
// handles/VA reservations and per-engine BFLA/Hachi GPU buffers BEFORE ~Engine() tears
// down the stream, ensuring zero process-lifetime VRAM leaks.
void* original_qwen35_dtor = nullptr;
void qwen35_dtor_turbo(Qwen35* e) {
    if (!e) {
        if (original_qwen35_dtor)
            reinterpret_cast<void (*)(Qwen35*)>(original_qwen35_dtor)(e);
        return;
    }
    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) prev_dev = -1;
    for (Engine* cur = e->next_.get(); cur != nullptr; cur = cur->next_.get()) {
        (void)cudaSetDevice(cur->device_);
        if (cur->st_) (void)cudaStreamSynchronize(cs(cur->st_));
    }
    (void)cudaSetDevice(e->device_);
    if (e->st_) (void)cudaStreamSynchronize(cs(e->st_));
    // Retire all captured graphs before releasing VMM/BFLA/Hachi state, regardless of
    // batch mode or whether Hachi is currently enabled.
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
    herd::turbo_kv::b1_vmm::release_engine(e);
    vmm_release_engine(e);
    release_engine_bfla_hachi(e);
    for (auto& b : e->blocks_) {
        if (!b.gdn) {
            b.k_codes = nullptr;
            b.k_scales = nullptr;
            b.v_codes = nullptr;
            b.v_scales = nullptr;
        }
    }
    if (prev_dev >= 0 && prev_dev != e->device_) (void)cudaSetDevice(prev_dev);
    if (original_qwen35_dtor)
        reinterpret_cast<void (*)(Qwen35*)>(original_qwen35_dtor)(e);
}

using Reset = void (*)(Engine*);
Reset original_reset = nullptr;
void reset_turbo(Engine* base) {
    thread_local int reset_depth = 0;
    const bool is_top = (reset_depth == 0);
    if (is_top) {
        herd::turbo_kv::b1_vmm::release_on_reset(base, [](Engine* cur) {
            on_engine_vmm_swap(cur);
        });
    }
    struct ResetDepthGuard {
        int& depth;
        ~ResetDepthGuard() { --depth; }
    } depth_guard{reset_depth};
    ++reset_depth;
    auto* e = dynamic_cast<Qwen35*>(base);
    if (e && e->opt_.batch != 0 && is_saw4() && hachi_cfg().enabled) {
        if (auto* set = hachi_find(e); set && std::any_of(set->layers.begin(), set->layers.end(),
                [](const auto& bank) { return bank && bank->sealed; })) {
            ck(cudaStreamSynchronize(cs(e->st_)), "Hachi reset compact readers");
            advance_hachi_epoch(e);
        }
    }
    original_reset(base);
    if (!e) {
        if (is_top) {
            for (Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
                herd::turbo_kv::b1_vmm::DeviceGuard dev(cur->device_);
                herd::turbo_kv::qwen4_hip::on_reset(cur);
            }
        }
        return;
    }
    if (auto* vset = vmm_find(e, e->bound())) vset->parked.clear();
    if (bfla_cfg().enabled) {
        if (auto* set = bfla_find(e)) {
            set->prompt.reset();
            for (auto& idx : set->layers) idx.reset();
        }
    }
    if (hachi_cfg().enabled) {
        if (auto* set = hachi_find(e)) hachi_reset_slot(*set, e->opt_.batch != 0);
    }
}

// copy_seq (slot reuse / batch admission) overwrites the target slot's KV and state, so any
// BFLA index or HachiWare seal kept for that slot no longer matches the cache it describes.
// When L2 VMM planes are active, they live outside Engine::bufs_, so copy_seq_turbo also
// mirrors mapped chunks from `from` to `to` without ever touching punched holes.
void* original_copy_seq = nullptr;
void copy_seq_turbo(Engine* base, int from, int to) {
    thread_local int copy_seq_depth = 0;
    const bool is_top = (copy_seq_depth == 0);
    if (is_top && base && from != to && from >= 0 && to >= 0 &&
        from < base->sequences() && to < base->sequences()) {
        const bool moved = herd::turbo_kv::b1_vmm::try_copy_seq_move(
            base, from, to,
            [](Engine*, int, int64_t) {},
            [&](Engine* cur) {
                on_engine_b1_copy_seq(cur, from, to);
            });
        if (moved) return;
    }
    struct CopySeqDepthGuard {
        int& depth;
        ~CopySeqDepthGuard() { --depth; }
    } depth_guard{copy_seq_depth};
    ++copy_seq_depth;
    const auto copy = reinterpret_cast<void (*)(Engine*, int, int)>(original_copy_seq);
    auto* e = dynamic_cast<Qwen35*>(base);
    if (!e || from == to || from < 0 || to < 0 || from >= base->sequences() || to >= base->sequences()) {
        copy(base, from, to);
        if (is_top && base && from != to && from >= 0 && to >= 0 &&
            from < base->sequences() && to < base->sequences()) {
            for (Engine* cur = base; cur != nullptr; cur = cur->next_.get()) {
                herd::turbo_kv::b1_vmm::DeviceGuard dev(cur->device_);
                herd::turbo_kv::qwen4_hip::on_copy_seq(cur, from, to);
            }
        }
        return;
    }
    const bool batched = e->opt_.batch != 0 && is_saw4() && hachi_cfg().enabled;
    auto* hsrc = batched ? hachi_find(e, from) : nullptr;
    auto* hdst = hachi_cfg().enabled ? hachi_find(e, to) : nullptr;
    const size_t pos = size_t(from == base->bound_ ? base->pos_ : base->seqs_[size_t(from)].pos);
    const bool vmm = vmm_engine_enabled(base);
    auto* src = vmm ? vmm_find(base, from) : nullptr;
    auto* dst = vmm ? vmm_find(base, to) : nullptr;
    if (vmm && (!src || !dst)) throw std::logic_error("turboquant-kv: cannot copy missing VMM sequence");
    if (src) restore_parked_codes(e, *src, pos);
    bool dense = true;
    if (src) for (size_t il = 0; il < src->layers.size(); ++il) {
        const auto& layer = src->layers[il];
        if (!layer.k_codes.valid() || layer.is_range_mapped(0, pos)) continue;
        dense = false;
        const auto* bank = hsrc ? hsrc->layers[il].get() : nullptr;
        if (!bank || !herd::hachi::can_safely_punch(*bank, e->n_kv_) || pos < size_t(bank->seal_end) ||
            !layer.is_range_mapped(size_t(bank->seal_end), pos))
            throw std::logic_error("turboquant-kv: source has KV holes outside its compact prefix");
    }
    copy(base, from, to);
    if (src) {
        dst->parked.clear();
        if (dense) {
            // A recycled destination can still have lookahead BOs above the
            // incoming prompt. Retire all stale tails before starting D2D:
            // otherwise each plane drains its predecessor's copy and settles
            // the remapped survivor VAs separately.
            bool retired = false;
            for (auto& layer : dst->layers) {
                for (auto* p : {&layer.k_codes, &layer.k_scales, &layer.v_codes, &layer.v_scales}) {
                    if (!p->punchable_bytes(pos, p->max_rows())) continue;
                    if (!retired) ck(cudaStreamSynchronize(cs(base->st_)), "turboquant-kv retire copy tails");
                    retired = true;
                    p->punch_hole(pos, p->max_rows(), base->st_, true, true);
                }
            }
            // New mappings settle before their async clears; an unchanged
            // prefix may still need the single fence for remapped survivors.
            if (!vmm_map_slot_rows(*dst, 0, pos, base->st_) && retired)
                herd::vmm::settle_mappings(e->device_);
        }
        for (size_t il = 0; il < src->layers.size(); ++il)
            if (!dst->layers[il].copy_mapped_from(src->layers[il], pos, base->st_)) {
                std::fprintf(stderr, "turboquant-kv: copy_seq VMM copy failed\n");
                std::abort(); // upstream state has already been published
            }
        ck(cudaStreamSynchronize(cs(base->st_)), "turboquant-kv copy_seq VMM sync");
    }
    if (hdst) {
        const bool changed = batched && hdst->layers != hsrc->layers;
        if (changed) advance_hachi_epoch(e);
        hachi_reset_slot(*hdst, batched);
        if (batched && pos) {
            hdst->layers = hsrc->layers;
            hdst->sealed_recordings_stale |= changed;
            for (size_t il = 0; il < hdst->obs.size(); ++il) {
                const auto& in = hsrc->obs[il];
                auto& out = hdst->obs[il];
                out.saw_multiaxis = in.saw_multiaxis;
                out.punched = in.punched;
                if (!hdst->layers[il] && in.count > 0 && in.end_pos <= int64_t(pos)) {
                    const size_t cells = size_t(in.count) * e->n_head_ * e->head_dim_;
                    ck(cudaMemcpyAsync(hachi_layer_obs_buf(out, cells), in.d_obs_q, cells * sizeof(float),
                                       cudaMemcpyDeviceToDevice, cs(e->st_)), "Hachi copy observations");
                    out.count = in.count;
                    out.start_pos = in.start_pos;
                    out.end_pos = in.end_pos;
                }
            }
        }
    }
    SpinGuard guard(g_slot_lock);
    if (bfla_cfg().enabled) {
        auto& table = bfla_table();
        auto it = table.find(BflaSlotKey{base, to});
        if (it != table.end()) {
            it->second->prompt.reset();
            for (auto& idx : it->second->layers) idx.reset();
        }
    }
}

// Device-selected support is never read back for telemetry.
std::atomic<std::uint64_t> g_bfla_plans{0};
bool bfla_trace() {
    static const bool on = [] {
        const char* v = std::getenv("HERD_SEAM_TRACE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// No layout tag is written into a saved blob, because the row width already carries the
// layout and upstream compares it before a byte of payload is trusted: conversations.hpp
// read_start() rejects the file when Saved.row_bytes != Engine::row_bytes(), and main.cpp
// binds that same width into the file's expected values.  A row is 1088 bytes for native
// q8_0 keys, 744 for turbo3v (544 key pair + 200 value), 464 for turbo4k3v (264 key
// blocks + 200 value) and 528 for saw4k4v v2 (256 packed K + 8 K scales + 256 packed V +
// 8 V scales), so a blob of one layout can never be restored under another.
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
herd::turbo_kv::Layout storage_layout(const Qwen35* e) {
    using F=herd::turbo_kv::Format;
    const bool diagnostic=diag_q8();
    const auto f = is_saw4() ? F::saw_h128_g128_k4v4_f16_v2
                 : is_turbo4() ? (diagnostic?F::turbo4k_q8v_diagnostic:F::turbo4k_turbo3v_v1)
                               : (diagnostic?F::q8k_q8v_diagnostic:F::q8k_turbo3v_v1);
    const auto layout=herd::turbo_kv::describe(f,e->n_kv_,e->head_dim_);
    if (!layout) throw std::logic_error("turboquant-kv unsupported storage geometry");
    return *layout;
}

void store_value(const float* input, void* cache, int width, int64_t pos, int n,
                 const long long* at, void* stream, bool q8) {
    if (q8) herd::turbo3::store_key(input, cache, width, pos, n, at, 0, stream);
    else herd::turbo3::store(input, cache, width, pos, n, at, 0, stream);
}

void alloc_caches_kv(Qwen35* e) {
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
    if (e->basinkv_on())
        throw std::runtime_error("turboquant-kv does not support --basinkv: use a resident cache");
    // Fresh Engine open (!e->axes_): clear any stale slot entries (and stale VMM tables)
    // from a prior Engine at the same address. take_bound() replays with e->axes_ != nullptr
    // and preserves other live slots.
    if (!e->axes_ && (bfla_cfg().enabled || hachi_cfg().enabled)) reset_engine_slots(e);
    const auto planes=storage_layout(e).planes;
    const bool use_vmm = vmm_engine_enabled(e);
    VmmSlotSet* vset = use_vmm ? &vmm_begin(e) : nullptr;
    const size_t max_rows = size_t(e->opt_.max_context);
    auto reserve_plane = [&](herd::vmm::VmmKvPlane& p, size_t row_bytes) -> void* {
        if (row_bytes == 0) return nullptr;
        if (!p.valid() && !p.reserve(max_rows, row_bytes, 0, e->st_))
            throw std::runtime_error("turboquant-kv: VmmKvPlane::reserve failed");
        return p.data();
    };
    for (int il = 0; il < (int)e->blocks_.size(); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        if (use_vmm) {
            auto& lp = vset->layers[size_t(il)];
            // Only heavy code planes (>= 64 B/row, i.e. k_codes & v_codes) use 2 MiB VMM
            // planes so hole-punching returns full 2 MiB physical BOs with zero waste;
            // tiny scale planes (8-32 B/row) remain on lightweight upstream e->kv_alloc().
            b.k_codes = static_cast<int8_t*>(reserve_plane(lp.k_codes, planes.key_codes));
            b.k_scales = planes.key_scales
                ? static_cast<uint16_t*>(e->kv_alloc(planes.key_scales, 1)) : nullptr;
            b.v_codes = static_cast<int8_t*>(reserve_plane(lp.v_codes, planes.value_codes));
            b.v_scales = planes.value_scales
                ? static_cast<uint16_t*>(e->kv_alloc(planes.value_scales, 1)) : nullptr;
        } else {
            b.k_codes = static_cast<int8_t*>(e->kv_alloc(planes.key_codes, 1));
            b.k_scales = planes.key_scales
                ? static_cast<uint16_t*>(e->kv_alloc(planes.key_scales, 1)) : nullptr;
            b.v_codes = static_cast<int8_t*>(e->kv_alloc(planes.value_codes, 1));
            // SAW-K4V4 keeps V in codes plus a separate FP16 scale plane; every other
            // layout has value_scales == 0, so v_scales stays null and nothing changes.
            b.v_scales = planes.value_scales
                ? static_cast<uint16_t*>(e->kv_alloc(planes.value_scales, 1)) : nullptr;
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
    e->chunk_ = int(std::clamp<size_t>(
        (size_t(16) << 20) / (size_t(e->n_head_) * size_t(e->opt_.max_context)),
        fewest, size_t(e->rows_)));
    if (bfla_cfg().enabled) bfla_begin(e);
    auto* hachi = hachi_cfg().enabled ? &hachi_begin(e) : nullptr;
    if (e->axes_) return;
    // Create queues before the server admits work, not while live slots wait.
    if (hachi && use_vmm && is_saw4() && e->opt_.batch != 0)
        hachi->seal_projection.reserve(herd::hachi::SealProjectionStreams::lanes);
    // With a 512K reservation, 16 skinny rows at 256 splits need 512 KiB
    // beyond the 64 MiB score arena. Spill complete head records into a
    // disjoint slice so the cohort fits without changing the split tree.
    if (is_saw4() && e->opt_.batch >= 8 && e->n_head_ == 16 && e->n_kv_ == 2) {
        const size_t slice = size_t(2) * e->n_head_ * herd::turbo3::saw_record_floats(int(e->opt_.max_context));
        const size_t arena = size_t(e->chunk_) * e->n_head_ * size_t(e->opt_.max_context);
        if (8 * slice > arena && 7 * slice <= arena) {
            const size_t per = slice / e->n_head_;
            auto& home = hachi_begin(e, 0);
            home.overflow_floats = (8 * slice - arena + per - 1) / per * per;
            home.overflow_score = static_cast<float*>(e->dmalloc(home.overflow_floats * sizeof(float),
                                                                "batched SAW split records"));
        }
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

void attn_store(Qwen35* e, Block& b, int64_t pos, int n, bool prefill) {
    if (hachi_cfg().enabled && !e->recording_)
        hachi_rewind(e, b, size_t(&b - e->blocks_.data()), pos, prefill);
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    if (hachi_cfg().enabled && !at) {
        if (auto* set = hachi_find(e)) {
            const size_t il = size_t(&b - e->blocks_.data());
            if (il < set->obs.size() && axes) set->obs[il].saw_multiaxis = true;
        }
    }
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    const int width = e->n_kv_ * e->head_dim_;
    const bool q8 = value_q8(e, b);
    if (vmm_engine_enabled(e) && !at && pos >= 0 && n > 0) {
        auto* vset = vmm_find(e, e->bound());
        if (!vset) throw std::logic_error("turboquant-kv: missing VMM store slot");
        restore_parked_codes(e, *vset, size_t(pos));
        const size_t layer_idx = size_t(&b - e->blocks_.data());
        // Eager stores map every destination row before writing it.
        const size_t extra = e->opt_.graphs && !e->opt_.batch ? size_t(2048) : size_t(0);
        const size_t end_map = std::min(size_t(e->opt_.max_context), size_t(pos + n) + extra);
        if (!vset->layers[layer_idx].is_range_mapped(size_t(pos), end_map)) {
            if (pos == 0 || e->opt_.batch) vmm_map_slot_rows(*vset, size_t(pos), end_map, e->st_);
            else vmm_ensure_layer_mapped(e, e->bound(), layer_idx, size_t(pos), end_map, e->st_);
        }
    }
    if (is_saw4()) {
        // SAW v2: symmetric H128+G128 Rademacher WHT for both K and V, each with 2 FP16 scales/head.
        herd::saw4::store_key(e->k_, b.k_codes, b.k_scales, width, pos, n, at, e->st_);
        herd::saw4::store_value(e->v_, b.v_codes, b.v_scales, width, pos, n, at, e->st_);
    } else {
        if (is_turbo4()) herd::turbo4::store_key(e->k_, b.k_codes, width, pos, n, at, e->st_);
        else store_key_rows(e->k_, b.k_codes, b.k_scales, width, pos, n, at, e->st_, e->kv_rs_);
        store_value(e->v_, b.v_codes, width, pos, n, at, e->st_, q8);
    }
    // The V diagnostic decodes Turbo3/Q8 value rows; SAW rows have a different codec.
    if (!is_saw4()) diagnose_values(e, b, pos, n, e->v_, b.v_codes, pos, at, q8);
}

// Validate SAW v2 host rows before a restore: every half-head FP16 scale (2 per head) must
// be finite and strictly positive, and no 4-bit code may be the reserved -8 (nibble 0x8).
static bool validate_saw_rows(const void* codes, size_t codes_bytes,
                              const void* scales, size_t scales_bytes, int kv_heads, int rows) {
    if (rows <= 0) return true;
    const size_t code_row = size_t(kv_heads) * size_t(herd::saw4::kCodesBytesPerHead);
    const size_t scale_row = size_t(kv_heads) * size_t(herd::saw4::kScaleBytesPerHead);
    if (codes_bytes != code_row * size_t(rows)) return false;
    if (scales_bytes != scale_row * size_t(rows)) return false;
    return herd::saw4::validate_host_plane_bytes(static_cast<const uint8_t*>(codes),
                                                 static_cast<const uint8_t*>(scales),
                                                 kv_heads, rows);
}

// Floats one step row claims in the scratch: its split records, or the two score
// planes the short-context fast path stages when the visible cache is small enough
// for them.  One function so the pre-scan and the assignment cannot disagree.
static size_t row_floats(const Qwen35* e, int m, int keys) {
    const size_t heads = size_t(e->n_head_);
    if ((is_saw4() || tq_kv() == TqKv::kTurbo3V || tq_kv() == TqKv::kTurbo4K3V) &&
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

static int causal_rows(const Engine::Row* rows, int first, int count) {
    int end = first + 1;
    while (end < count && end - first < 4 && rows[end].seq == rows[first].seq &&
           rows[end].pos == rows[first].pos + (end - first)) ++end;
    return end - first;
}

static void saw_rooms(Engine& e, herd::turbo3::Turbo3SeqsRow& row, int width) {
    row.keys = e.room(1);
    if (width > 1) {
        const int last = e.room(width);
        if (last != row.keys) {
            row.second_room = last;
            row.room_change = int(row.keys - e.pos_);
        }
    }
}

// A step's rows, each of its own sequence: every row's turn and store in one launch each
// (head_norm_rope_rows, store_q8_rows, turbo3::store_rows), then every sequence's attention
// in one launch (turbo3::attend_seqs_turbo3), as the engine does with attend_seqs().
void attn_rows(Qwen35* e, Block& b, int il, int n) {
    const long long* at = e->at_;
    const bool batch_hachi = hachi_cfg().enabled && is_saw4() && e->opt_.batch != 0;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    const size_t kv = size_t(e->n_kv_) * e->head_dim_, hq = size_t(e->n_head_) * e->head_dim_;
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    if (batch_attn_graph) {
        const auto& graph = *batch_attn_graph;
        const auto& shape = graph.launch[il];
        const auto* plan = graph.device + shape.plan_index;
#if defined(__HIP_PLATFORM_AMD__)
        if (const auto* yarn = herd::saw4::capture_yarn(graph.yarn, e->recording_, e->direct_)) {
            herd::saw4::rotate_query_yarn_h128(e->qg_, fp(b.q_norm), e->q_, e->n_head_, e->n_rot_,
                                               e->theta_scale_, e->rms_eps_, n, at, *yarn, e->st_);
            head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                                e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            herd::saw4::store_kv_rows_device(e->k_, e->v_, &plan->k, &plan->v, int(kv), n, at, e->st_);
        } else
#endif
        {
            head_norm_rope_rows(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                                e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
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
            herd::hachi::decode_slots_device(&plan->compact, n, shape.compact, scale, e->st_);
        mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
        e->lin(b.wo, e->att_, e->ao_, n);
        return;
    }
    const bool q8 = value_q8(e, b);
    // The batched path needs one private split-record block a sequence; when the
    // scratch cannot hold them the per-sequence loop below still runs, only slower.
    const size_t score_floats = size_t(e->chunk_) * size_t(e->n_head_) * size_t(e->opt_.max_context);
    size_t score_need = 0, max_slice = 0;
    int overflow_row = -1;
    const herd::hachi::LayerState* seals[RowCaches::kMax]{};
    for (int i = 0, m; i < n; i += m) {
        const auto& r = e->rows_of_[i];
        m = causal_rows(e->rows_of_, i, n);
        const int64_t keep = e->pos_;
        e->pos_ = r.pos;
        const int sized = e->room(m);
        e->pos_ = keep;
        // A token owns its own split records, so a step of m rows needs m of them.
        // The short-context fast path also stages two score planes, so the row is
        // sized for whichever of the two is larger and a path switch needs no copy.
        const auto* set = batch_hachi ? hachi_find(e, r.seq) : nullptr;
        const auto* bank = set ? set->layers[size_t(il)].get() : nullptr;
        if (bank && bank->sealed) {
            if (n <= RowCaches::kMax) seals[i] = bank;
        } else {
            const size_t cells = row_floats(e, m, sized);
            score_need += cells;
            if (cells > max_slice) { max_slice = cells; overflow_row = i; }
        }
    }
    // Every resident layout batches here: each row's caches live in its own sequence buffer,
    // and the SAW-K4V4 row below carries its separate V scale plane and codec.
    const auto* home = is_saw4() && score_need > score_floats ? hachi_find(e, 0) : nullptr;
    const size_t row_stride = max_slice / size_t(e->n_head_);
    const size_t tail_heads = home && row_stride ? (score_need - score_floats + row_stride - 1) / row_stride : 0;
    const bool overflow = home && home->overflow_score && tail_heads <= size_t(e->n_head_) &&
                          tail_heads * row_stride <= home->overflow_floats;
    if (!q8 && at && n <= RowCaches::kMax && (score_need <= score_floats || overflow)) {
        head_norm_rope_rows(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                            e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
        head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                            e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
        RowCaches keys;
        herd::turbo3::Turbo3RowCaches vals;
        herd::turbo4::Turbo4RowCaches keys4;
        herd::saw4::RowCaches skc, svc;
        const size_t layer_idx = size_t(il);
        if (vmm_engine_enabled(e) && !e->recording_) {
            for (int r = 0; r < n; ++r) {
                const int64_t rpos = e->rows_of_[r].pos;
                if (rpos >= 0) {
                    vmm_ensure_layer_mapped(e, e->rows_of_[r].seq, layer_idx, size_t(rpos), size_t(rpos + 1), e->st_);
                }
            }
        }
        for (int r = 0; r < n; ++r) {
            const int seq = e->rows_of_[r].seq;
            void* krow = vmm_seq_plane_ptr(e, seq, layer_idx, 0, b.k_codes);
            keys4.blocks[r] = krow;
            if (is_saw4()) {
                // SAW keeps K codes + K scales and, separately, V codes + V scales.
                skc.codes[r] = krow;
                skc.scales[r] = static_cast<uint16_t*>(vmm_seq_plane_ptr(e, seq, layer_idx, 1, b.k_scales));
                svc.codes[r] = vmm_seq_plane_ptr(e, seq, layer_idx, 2, b.v_codes);
                svc.scales[r] = static_cast<uint16_t*>(vmm_seq_plane_ptr(e, seq, layer_idx, 3, b.v_scales));
            } else {
                if (!is_turbo4()) {
                    keys.codes[r] = static_cast<int8_t*>(krow);
                    keys.scales[r] = static_cast<uint16_t*>(vmm_seq_plane_ptr(e, seq, layer_idx, 1, b.k_scales));
                }
                vals.blocks[r] = vmm_seq_plane_ptr(e, seq, layer_idx, 2, b.v_codes);
            }
        }
        if (is_turbo4()) {
            // One 4-bit block array a row, then one rotation of the whole grouped query:
            // every key is stored in the rotated basis the rotation moves the query into.
            herd::turbo4::store_key_rows(e->k_, keys4, (int)kv, n, at, e->st_);
            herd::turbo4::rotate_query(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
            herd::turbo3::store_rows(e->v_, vals, (int)kv, n, at, e->st_);
        } else if (is_saw4()) {
            // SAW v2: symmetric H128+G128 Rademacher WHT for K, V, and Q.
            herd::saw4::store_key_rows(e->k_, skc, (int)kv, n, at, e->st_);
            herd::saw4::store_value_rows(e->v_, svc, (int)kv, n, at, e->st_);
            herd::saw4::rotate_query_h128(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        } else {
            store_q8_rows(e->k_, keys, (int)kv, at, n, e->st_);
            herd::turbo3::store_rows(e->v_, vals, (int)kv, n, at, e->st_);
        }
        herd::turbo3::Turbo3Seqs seqs{};
        herd::hachi::DecodeSlot compact[RowCaches::kMax];
        int compact_count = 0;
        float* score_at = e->score_;
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = causal_rows(e->rows_of_, i, n);
            const int64_t keep = e->pos_;
            e->pos_ = r.pos;
            const int sized = e->room(m);
            e->pos_ = keep;
            auto& row = seals[i] ? compact[compact_count].rows : seqs.row[seqs.n++];
            row = {};
            row.q = e->q_ + i * hq;
            row.out = e->att_ + i * hq;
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
                if (bfla_trace()) {
                    const auto hits = g_hachi_hits.fetch_add(1, std::memory_order_relaxed);
                    if (hits < 80 || hits % 1000 == 0)
                        std::fprintf(stderr, "[herd-hachi] batched hit slot=%d layer=%d pos=%lld rows=%d\n",
                                     r.seq, il, static_cast<long long>(r.pos), m);
                }
            } else {
                if (vmm_engine_enabled(e) && !vmm_find(e, r.seq)->layers[layer_idx].is_range_mapped(0, size_t(r.pos + m)))
                    throw std::logic_error("turboquant-kv: dense batch cannot read unmapped KV");
                const size_t floats = row_floats(e, m, sized);
                row.score_stride = int(floats / size_t(e->n_head_));
                row.score = score_at;
                if (overflow && i == overflow_row) {
                    row.score_tail = home->overflow_score;
                    row.tail_heads = int(tail_heads);
                }
                score_at += floats - size_t(row.tail_heads) * row.score_stride;
            }
        }
        if (seqs.n) herd::turbo3::attend_seqs_turbo3(seqs, e->head_dim_, e->n_head_, e->n_kv_, scale, e->st_);
        if (compact_count && (e->n_head_ != 16 || e->n_kv_ != 2 ||
                             !herd::hachi::decode_slots(compact, compact_count, e->score_, score_floats, scale, e->st_))) {
            // Other legal seal ranks or unusually large cohorts still use the
            // published bank, never the dense path across its former prefix.
            for (int k = 0; k < compact_count; ++k) {
                const auto& row = compact[k].rows;
                for (int t = 0; t < row.tokens; ++t) {
                    const int room = row.room(t);
                    if (!herd::hachi::decode_layer(*compact[k].seal, row.q + t * hq, row.k_codes, row.k_scales,
                            row.v_blocks, row.v_scales, row.out + t * hq, e->head_dim_, e->n_head_, e->n_kv_,
                            0, 1, false, scale, row.at + 2 * t, room, row.codec, e->st_))
                        throw std::logic_error("herd-hachi: failed to decode published batch seal");
                }
            }
        }
        mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
        e->lin(b.wo, e->att_, e->ao_, n);
        return;
    }
    // The diagnostic Q8 value cache, SAW-K4V4, or more rows than RowCaches holds: a
    // sequence at a time.
    for (int i = 0, m; i < n; i += m) {
        const auto& r = e->rows_of_[i];
        m = causal_rows(e->rows_of_, i, n);
        const long long* ai = at + 2 * i;
        head_norm_rope(e->qg_ + 2 * i * hq, 2 * e->head_dim_, fp(b.q_norm), e->q_ + i * hq,
                       e->head_dim_, e->n_head_, e->n_rot_, e->theta_scale_, 0, m, e->rms_eps_, e->st_, nullptr,
                       nullptr, e->sections_, ai + 1);
        head_norm_rope(e->kraw_ + i * kv, e->head_dim_, fp(b.k_norm), e->k_ + i * kv,
                       e->head_dim_, e->n_kv_, e->n_rot_, e->theta_scale_, 0, m, e->rms_eps_, e->st_, nullptr,
                       nullptr, e->sections_, ai + 1);
        const size_t layer_idx = size_t(il);
        if (vmm_engine_enabled(e) && !e->recording_ && r.pos >= 0) {
            const size_t extra = e->opt_.graphs ? size_t(512) : size_t(0);
            const size_t end_map = std::min(size_t(e->opt_.max_context), size_t(r.pos + m) + extra);
            vmm_ensure_layer_mapped(e, r.seq, layer_idx, size_t(r.pos), end_map, e->st_);
        }
        auto* kc = static_cast<int8_t*>(vmm_seq_plane_ptr(e, r.seq, layer_idx, 0, b.k_codes));
        auto* ks = static_cast<uint16_t*>(is_turbo4() ? nullptr : vmm_seq_plane_ptr(e, r.seq, layer_idx, 1, b.k_scales));
        auto* vs = static_cast<uint16_t*>(is_saw4() ? vmm_seq_plane_ptr(e, r.seq, layer_idx, 3, b.v_scales) : nullptr);
        void* vc = vmm_seq_plane_ptr(e, r.seq, layer_idx, 2, b.v_codes);
        if (is_saw4()) {
            herd::saw4::store_key(e->k_ + i * kv, kc, ks, (int)kv, r.pos, m, ai, e->st_);
            herd::saw4::rotate_query_h128(e->q_ + i * hq, e->n_head_ * e->head_dim_, m, e->st_);
            herd::saw4::store_value(e->v_ + i * kv, vc, vs, (int)kv, r.pos, m, ai, e->st_);
        } else {
            if (is_turbo4()) {
                herdr_turbo4_slow_store(e->k_ + i * kv, kc, (int)kv, r.pos, m, ai, e->st_);
                herdr_turbo4_rotate(e->q_ + i * hq, e->n_head_ * e->head_dim_, m, e->st_);
            } else {
                store_key_rows(e->k_ + i * kv, kc, ks, (int)kv, r.pos, m, ai, e->st_, e->kv_rs_);
            }
            store_value(e->v_ + i * kv, vc, (int)kv, r.pos, m, ai, e->st_, q8);
            diagnose_values(e, b, r.pos, m, e->v_ + i * kv, vc, r.pos, ai, q8);
        }
        const int64_t keep = e->pos_;
        e->pos_ = r.pos;
        int rooms[4];
        for (int t = 0; t < m; ++t) rooms[t] = e->room(t + 1);
        e->pos_ = keep;
        const auto* set = batch_hachi ? hachi_find(e, r.seq) : nullptr;
        const auto* bank = set ? set->layers[layer_idx].get() : nullptr;
        if (bank && bank->sealed) {
            for (int t = 0; t < m; ++t) {
                if (!herd::hachi::decode_layer(*bank, e->q_ + (i + t) * hq, kc, ks,
                        static_cast<const uint8_t*>(vc), vs, e->att_ + (i + t) * hq,
                        e->head_dim_, e->n_head_, e->n_kv_, r.pos + t, 1, false, scale,
                        ai ? ai + 2 * t : nullptr, rooms[t], eff_codec(), e->st_))
                    throw std::logic_error("herd-hachi: failed to decode published batch seal");
            }
            continue;
        }
        if (vmm_engine_enabled(e) && !vmm_find(e, r.seq)->layers[layer_idx].is_range_mapped(0, size_t(r.pos + m)))
            throw std::logic_error("turboquant-kv: dense batch cannot read unmapped KV");
        if (is_saw4()) {
            for (int t = 0; t < m; ++t)
                herd::turbo3::attend_split_k_decode(e->q_ + (i + t) * hq, kc, ks, static_cast<const uint8_t*>(vc),
                    e->att_ + (i + t) * hq, e->head_dim_, e->n_head_, e->n_kv_, r.pos + t, 1, false,
                    scale, e->st_, false, e->score_, 0, e->opt_.max_context, ai ? ai + 2 * t : nullptr,
                    rooms[t], false, vs, eff_codec());
        } else {
            herd::turbo3::attend_split_k_decode(e->q_ + i * hq, kc, ks, static_cast<const uint8_t*>(vc),
                e->att_ + i * hq, e->head_dim_, e->n_head_, e->n_kv_, r.pos, m, false,
                scale, e->st_, q8, e->score_, 0, e->opt_.max_context, ai, rooms[m - 1], is_turbo4(), vs, eff_codec());
        }
    }
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}

// HachiWare deferred prompt-end sealing:
// During prefill (n >= kStageRows), never seal mid-prompt (which would use stale early-chunk
// queries and miss later prompt tokens). Instead maintain a per-layer rolling buffer of the
// tail <= 16 prefill queries rotated into the cache K domain without mutating e->q_.
void hachi_record_prefill_obs(Qwen35* e, Block& b, size_t layer_idx, int64_t pos, int n) {
    if (!hachi_cfg().enabled || e->recording_ || e->kv_ring() != 0 || value_q8(e, b) || n <= 0)
        return;
    auto* set = hachi_find(e);
    if (!set || layer_idx >= set->layers.size() || layer_idx >= set->obs.size()) return;
    if (set->layers[layer_idx] && set->layers[layer_idx]->sealed) return;
    // Pin staging while admitting a long prompt, not while the full cohort
    // is waiting for its first decode. Keep the allocation across restores.
    if (e->opt_.batch && e->bound() == 0 && pos < 8192 && pos + n >= 8192 && pos + n <= 16384) {
        if (auto* vset = vmm_find(e, 0); vset && !vset->parked.capacity) {
            size_t bytes = 0;
            for (const auto& layer : vset->layers)
                bytes += 16384 * (layer.k_codes.row_bytes() + layer.v_codes.row_bytes());
            vset->parked.reserve(bytes);
        }
    }
    const int obs_n = std::min(n, 16);
    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);
    const size_t need = size_t(obs_n) * hq;
    auto& ho = set->obs[layer_idx];
    float* dst_q = hachi_layer_obs_buf(ho, need);
    const float* src_q = e->q_ + size_t(n - obs_n) * hq;
    ck(cudaMemcpyAsync(dst_q, src_q, need * sizeof(float), cudaMemcpyDeviceToDevice, cs(e->st_)),
       "herd-hachi obs_q copy");
    if (is_saw4())
        herd::saw4::rotate_query_h128(dst_q, int(hq), obs_n, e->st_);
    else if (is_turbo4())
        herd::turbo4::rotate_query(dst_q, int(hq), obs_n, e->st_);
    ho.count = obs_n;
    ho.start_pos = pos + n - obs_n;
    ho.end_pos = pos + n;
}

// Seal ONCE at the first non-capture decode step where (pos + n) >= min_seal_keys, covering
// the entire prompt [0, pos + n) (including the final prompt token just stored by attn_store).
// run_direct() uses the same position as its corresponding capture: Engine::run
// writes at_ from pos_, and shift_rows advances both for a sub-window. Only the
// capture itself forbids sealing and VMM operations.
void hachi_try_seal_decode(Qwen35* e, Block& b, size_t layer_idx, int64_t pos, int n, float scale) {
    const bool in_capture = e->recording_ && !e->direct_;
    if (!hachi_cfg().enabled || e->opt_.batch != 0 || in_capture || e->kv_ring() != 0 || value_q8(e, b)) return;
    auto* set = hachi_find(e);
    if (!set || layer_idx >= set->layers.size()) return;
    auto& bank = set->layers[layer_idx];
    if (bank && bank->sealed) return;
    const int64_t seal_end = pos + n;
    auto& ho = set->obs[layer_idx];
    if (seal_end < hachi_cfg().min_seal_keys || !ho.seal_retry.ready(seal_end)) return;
    // A dense reset can reuse dense recordings. Invalidate the old sealed
    // recordings only when a new seal is actually about to be built.
    if (e->opt_.graphs && set->sealed_recordings_stale) {
        e->drop_recordings();
        set->sealed_recordings_stale = false;
    }
    if (!bank) bank = std::make_shared<herd::hachi::LayerState>();
    auto& hs = *bank;
    const bool use_cached = ho.count > 0 && ho.end_pos == pos;
    const float* obs_q_rot = use_cached ? ho.d_obs_q : (n > 0 ? e->q_ : nullptr);
    const int obs_n = use_cached ? ho.count : std::min(n, 16);
    const auto rope = (!ho.saw_multiaxis && e->n_rot_ > 0 &&
                       e->n_rot_ <= e->head_dim_ && (e->n_rot_ % 2 == 0) &&
                       e->theta_scale_ > 0.0f && e->theta_scale_ < 1.0f)
        ? herd::hachi::RoPEParams{e->n_rot_, e->theta_scale_} : herd::hachi::RoPEParams{};
    herd::hachi::SealDecline declined;
    if (herd::hachi::seal_layer(hs, b.k_codes, b.k_scales,
                            reinterpret_cast<const uint8_t*>(b.v_codes), b.v_scales,
                            e->head_dim_, e->n_kv_, seal_end, eff_codec(), hachi_cfg(), e->st_,
                            obs_q_rot, obs_n, e->n_head_, scale, rope,
                            use_cached ? int(ho.start_pos) : int(pos), &declined)) {
        ho.seal_retry = {};
        // Keep obs_q capacity for the next prefill on this slot; resets invalidate
        // the cached history, not the backing storage.
        if (bfla_trace())
            std::fprintf(stderr,
                "[herd-hachi] sealed layer=%zu pos=%lld rK=%d rV=%d eb=%d/%d obs=%d cached=%d scb_h=%d eb_h=%d evK=%g evV=%g eb_mass=%g pre_rope=%d\n",
                layer_idx, static_cast<long long>(seal_end),
                hs.scb_rank_k, hs.scb_rank_v, hs.eb_kept, hs.mid_len, obs_n, use_cached ? 1 : 0,
                hs.scb_head, hs.eb_head, double(hs.ev_k), double(hs.ev_v), double(hs.eb_mass), hs.rope_n_rot != 0);
        // Physical VMM hole-punching: LayerState now self-contains the ENTIRE sealed prefix
        // [0, seal_end) (compact exact sink + INT8 SCB + compact EB + compact exact recent),
        // so original k_codes & v_codes planes in [0, seal_end) are 100% dead for BOTH heads!
        // Punch all complete 2 MiB chunks starting at chunk 0 right back to the GPU driver!
        if (vmm_engine_enabled(e) && herd::hachi::can_safely_punch(hs, e->n_kv_)) {
            if (auto* vset = vmm_find(e, e->bound()); vset && layer_idx < vset->layers.size()) {
                auto& lp = vset->layers[layer_idx];
                const bool trace = bfla_trace();
                const size_t seal_end = size_t(hs.seal_end);
                const size_t punched = lp.punch_hole(0, seal_end, e->st_);
                ho.punched = punched != 0;
                const size_t mapped_before_tail = trace ? lp.mapped_bytes() : 0;
                // Pre-map post-seal decode tail [seal_end, seal_end + tail_pad) for HIP Graph safety.
                const size_t tail_pad = 4096;
                const size_t tail_end = std::min(size_t(e->opt_.max_context), seal_end + tail_pad);
                if (seal_end < tail_end) {
                    if (!lp.ensure_mapped(seal_end, tail_end, e->st_))
                        { std::fprintf(stderr, "turboquant-kv: VmmKvPlane tail pre-map failed\n"); std::abort(); }
                }
                if (trace) {
                    const size_t mapped_after = lp.mapped_bytes();
                    const size_t tail_mapped = mapped_after - mapped_before_tail;
                    const size_t hachi_bytes = hs.allocated_bytes();
                    const long long net_saved = static_cast<long long>(punched) -
                        static_cast<long long>(hachi_bytes) - static_cast<long long>(tail_mapped);
                    std::fprintf(stderr,
                        "[herd-hachi] vmm punch layer=%zu range=[0,%zu) punched=%zuB tail=[%zu,%zu) tail_mapped=%zuB hachi=%zuB net_saved=%lldB mapped_after=%zuB\n",
                        layer_idx, seal_end, punched, seal_end, tail_end, tail_mapped,
                        hachi_bytes, net_saved, mapped_after);
                }
            }
        }
    } else if (declined == herd::hachi::SealDecline::VramBudget) {
        // A BO decline cannot turn into a gain until a whole new prefix BO
        // is punchable. Keep using the existing dense graph in the meantime.
        auto* vset = vmm_find(e, e->bound());
        ho.seal_retry.next_end = vset->layers[layer_idx].next_punch_end(size_t(seal_end));
    }
}

void prepare_hachi_step(Engine& base, const int* slots, int count, uint32_t offers_packed) {
    if (dynamic_cast<Qwen4*>(&base)) {
        herd::turbo_kv::qwen4_hip::prepare_hachi_batch_step(base, slots, count, offers_packed);
        return;
    }
    auto* e = dynamic_cast<Qwen35*>(&base);
    if (!e || !is_saw4() || !hachi_cfg().enabled || !e->opt_.batch) return;
    if (count < 1 || count > std::min({8, e->rows_, e->sequences()}) || !e->step_seqs_.empty()) return;
    if (e->recording_ && !e->direct_) throw std::logic_error("herd-hachi: step preflight during capture");
    const size_t cap = size_t(e->opt_.max_context);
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
    // Native step gives prompt scratch back before attention or graph lookup.
    e->end_read();
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    const bool use_vmm = vmm_engine_enabled(e);
    bool punched = false;
    if (use_vmm) {
        auto& service = *vmm_find(e, 0);
        const size_t service_pos = size_t(e->bound() == 0 ? e->pos_ : e->seqs_[0].pos);
        if (std::find(slots, slots + count, 0) != slots + count) {
            restore_parked_codes(e, service, service_pos);
        } else if (count == e->opt_.batch) {
            // A partial cohort can be ticking between prompt slices.
            punched = park_service_codes(e, service, service_pos);
        }
    }
    bool published = false;
    const bool trace = bfla_trace();
    struct Candidate {
        size_t layer;
        std::shared_ptr<herd::hachi::LayerState> state;
    };
    struct Seal {
        HachiSlotSet* state;
        VmmSlotSet* planes;
        int slot;
        size_t pos, lookahead;
        std::vector<Candidate> candidates;
        std::vector<herd::hachi::SealInput> inputs;
    };
    std::vector<Seal> work;
    std::vector<herd::vmm::VmmKvPlane::Range> tails;
    const auto& cfg = hachi_cfg();
    for (int i = 0; i < count; ++i) {
        const int slot = slots[i];
        const size_t pos = size_t(slot == e->bound() ? e->pos_ : e->seqs_[size_t(slot)].pos);
        const size_t end = pos + 1 + ((offers_packed >> (2 * i)) & 3u);
        const size_t lookahead = pos >= 16384 ? std::min(cap, pos + 4096) : end;
        auto& state = *hachi_find(e, slot);
        auto* vset = use_vmm ? vmm_find(e, slot) : nullptr;
        Seal seal{&state, vset, slot, pos, lookahead, {}, {}};
        const bool can_seal = e->n_kv_ == 2 && e->head_dim_ == 256 && e->n_head_ == 16 &&
            pos >= size_t(vset ? std::max(16384, cfg.min_seal_keys) : cfg.min_seal_keys);
        for (size_t il = 0; il < e->blocks_.size(); ++il) {
            auto& b = e->blocks_[il];
            if (b.gdn || !e->runs(int(il))) continue;
            const auto& bank = state.layers[il];
            auto& obs = state.obs[il];
            const size_t first = bank ? size_t(bank->seal_end) : 0;
            if (pos < first)
                throw std::logic_error("herd-hachi: batch step would overwrite compact history");
            auto* planes = vset ? &vset->layers[il] : nullptr;
            if (planes) {
                if (!planes->is_range_mapped(first, pos))
                    throw std::logic_error("herd-hachi: batch step has holes in its live KV prefix");
                // The seal reads only [0,pos). Commit the identical lookahead on
                // both arms, but only after returning dead prefix BOs.
                for (auto* plane : {&planes->k_codes, &planes->k_scales, &planes->v_codes, &planes->v_scales}) {
                    if (!plane->valid()) continue;
                    if (!plane->is_range_mapped(pos, lookahead)) tails.push_back({plane, pos, lookahead});
                }
            }
            // Draft layers need not contain the accepted target's history.
            if (!can_seal || bank || il >= size_t(e->n_layer_) || value_q8(e, b) || !obs.seal_retry.ready(pos))
                continue;
            if (planes && !planes->k_codes.punchable_bytes(0, pos) &&
                          !planes->v_codes.punchable_bytes(0, pos)) {
                obs.seal_retry.next_end = planes->next_punch_end(pos);
                continue;
            }
            const auto kv = batch_kv(e, slot, il, b);
            auto next = std::make_shared<herd::hachi::LayerState>();
            const int obs_n = obs.end_pos <= int64_t(pos) ? obs.count : 0;
            const auto rope = obs.saw_multiaxis ? herd::hachi::RoPEParams{} :
                herd::hachi::RoPEParams{e->n_rot_, e->theta_scale_};
            seal.inputs.push_back({next.get(), kv.k, kv.ks, kv.v, kv.vs, rope,
                              obs_n ? obs.d_obs_q : nullptr, obs_n, obs_n ? int(obs.start_pos) : -1});
            seal.candidates.push_back({il, std::move(next)});
        }
        // BFLA indices are consumed only in prompt prefill. Once the prompt
        // is complete, dispose of them before allocating the compact bank.
        if (pos >= 16384) {
            if (auto* index = bfla_find(e, slot)) {
                for (auto& layer : index->layers) layer = herd::bfla::LayerIndex{};
                index->prompt.reset();
            }
        }
        if (!seal.inputs.empty()) work.push_back(std::move(seal));
    }
    auto retire = [&](size_t i, size_t banks) {
        auto& seal = work[i];
        auto& state = *seal.state;
        const size_t pos = seal.pos;
        size_t gross = 0, workspace = 0;
        for (size_t j = 0; j < seal.candidates.size(); ++j) {
            auto& entry = seal.candidates[j];
            auto& obs = state.obs[entry.layer];
            auto* planes = seal.planes ? &seal.planes->layers[entry.layer] : nullptr;
            auto& in = seal.inputs[j];
            if (!in.succeeded) {
                obs.seal_retry.next_end = in.declined == herd::hachi::SealDecline::VramBudget && planes ?
                    planes->next_punch_end(pos) : INT64_MAX;
                continue;
            }
            if (!published) {
                advance_hachi_epoch(e);
                published = true;
            }
            auto& bank = state.layers[entry.layer];
            bank = std::move(entry.state);
            state.sealed_recordings_stale = true;
            if (planes && herd::hachi::can_safely_punch(*bank, e->n_kv_)) {
                // The next seal reads other VAs; settle surviving mappings
                // once after tail commit, not once per retired plane.
                const size_t freed = planes->punch_hole(0, pos, e->st_, true);
                obs.punched = freed > 0;
                gross += freed;
                punched |= freed != 0;
                if (trace) workspace = std::max(workspace, bank->decode_workspace_bytes());
            }
        }
        if (banks && trace)
            std::fprintf(stderr, "[herd-hachi] batched VMM slot=%d frontier=%zu layers=%zu released=%zuB slab=%zuB "
                         "shared_decode_workspace=%zuB tail_end=%zu net_before_shared_workspace=%lldB\n",
                         seal.slot, pos, seal.candidates.size(), gross, banks, workspace, seal.lookahead,
                         static_cast<long long>(gross) - static_cast<long long>(banks));
    };
    if (use_vmm && !work.empty()) {
        std::vector<herd::hachi::SealSlot> jobs;
        jobs.reserve(work.size());
        for (auto& seal : work) jobs.push_back({seal.inputs.data(), seal.inputs.size(), int64_t(seal.pos)});
        herd::hachi::seal_cohort(jobs.data(), jobs.size(), e->head_dim_, e->n_kv_, eff_codec(),
            cfg, e->st_, e->n_head_, scale,
            [](void* context, size_t i, size_t bytes) { (*static_cast<decltype(retire)*>(context))(i, bytes); },
            &retire, e->score_, size_t(e->chunk_) * e->n_head_ * e->opt_.max_context,
            &hachi_find(e, 0)->seal_projection);
    } else {
        for (size_t i = 0; i < work.size(); ++i) {
            auto& seal = work[i];
            for (auto& in : seal.inputs)
                in.succeeded = herd::hachi::seal_layer(*in.state, in.k, in.ks, in.v, in.vs,
                    e->head_dim_, e->n_kv_, seal.pos, eff_codec(), cfg, e->st_, in.obs, in.obs_count,
                    e->n_head_, scale, in.rope, in.obs_start, &in.declined);
            retire(i, 0);
        }
    }
    // hipFree can quiesce unrelated work. Keep retired observations until
    // all pipelined analysis has completed rather than draining it per slot.
    for (const auto& seal : work) for (size_t j = 0; j < seal.candidates.size(); ++j) {
        if (!seal.inputs[j].succeeded) continue;
        auto& obs = seal.state->obs[seal.candidates[j].layer];
        if (!obs.d_obs_q) continue;
        ck(cudaFree(obs.d_obs_q), "Hachi release seal observations");
        obs.d_obs_q = nullptr;
        obs.cap_floats = 0;
        obs.clear_meta();
    }
    // Commit lookahead after every eligible slot has punched its prefix, not
    // while the next slot is still carrying both a dense prefix and its slab.
    if (!herd::vmm::VmmKvPlane::ensure_ranges(tails.data(), tails.size(), e->st_))
        throw std::runtime_error("herd-hachi: batch step tail mapping failed");
    if (punched && tails.empty()) herd::vmm::settle_mappings(e->device_);
    if (trace && (punched || !tails.empty())) {
        size_t free = 0, total = 0;
        ck(cudaMemGetInfo(&free, &total), "Hachi live VRAM");
        std::fprintf(stderr, "[herd-hachi] batch ready free=%zuB total=%zuB resident_experts=%d\n",
                     free, total, e->cached_experts());
    }
}

using BatchStep = void (*)(Engine*, const int*, const int32_t*, int, const int32_t*);
BatchStep original_batch_step = nullptr;
void batch_step_turbo(Engine* e, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    herd::turbo_kv::b1_vmm::validate_batch_step(e, seqs, n);
    if (is_saw4() && hachi_cfg().enabled)
        herd::hachi::prepare_batch_step(*e, seqs, n, guesses);
    original_batch_step(e, seqs, tokens, n, guesses);
}

void prefill_half_gemm(void* blas, bool transpose_a, int m, int n, int k,
        float alpha, const void* a, int lda, int64_t stride_a, const void* b, int ldb,
        int64_t stride_b, float beta, float* c, int ldc, int64_t stride_c, int batches) {
    const auto status = cublasGemmStridedBatchedEx(static_cast<cublasHandle_t>(blas),
        transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
        a, CUDA_R_16F, lda, stride_a, b, CUDA_R_16F, ldb, stride_b,
        &beta, c, CUDA_R_32F, ldc, stride_c, batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("turboquant-kv: sparse prefill GEMM failed: " + std::to_string(int(status)));
}

void run_attn(Qwen35* e, Block& b, int il, int64_t pos, int n, bool whole) {
    if (e->rows_of_) { attn_rows(e, b, il, n); return; }
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    head_norm_rope(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    const auto& cfg = bfla_cfg();
    const size_t layer_idx = size_t(&b - e->blocks_.data());
    auto* hset = hachi_cfg().enabled ? hachi_find(e) : nullptr;
    const auto* inherited = hset && e->opt_.batch != 0 && pos != 0 ? hset->layers[layer_idx].get() : nullptr;
    const int end = int(pos + n);
    // Only admitted, eager prompt slices can use the short prefill branch.
    // The last prompt token and recorded/batched decode retain their path.
    auto* set = !at && cfg.enabled && e->mask_ < 0 && !whole && (n >= kStageRows || is_saw4())
        ? bfla_find(e) : nullptr;
    const int prompt_end = set ? set->prompt.terminus(int(pos), end) : end;
    const bool prefill = n >= kStageRows || end < prompt_end;
    attn_store(e, b, pos, n, prefill);
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    // Match graph and eager admission: only confirmed prefill contributes to
    // the seal. A trailing eager eval must not replace the prefill window
    // with one query when its recorded counterpart leaves it unchanged.
    if (prefill) hachi_record_prefill_obs(e, b, layer_idx, pos, n);
    const size_t score_floats = size_t(e->chunk_) * size_t(e->n_head_) * size_t(e->opt_.max_context);
    const bool q8 = value_q8(e, b);
    const auto codec = is_saw4() ? herd::turbo3::KvCodec::kSaw4K4V : herd::turbo3::KvCodec::kTurbo3V;
    if (prefill && !inherited) {
        if (vmm_engine_enabled(e) && pos > 0) {
            auto* vset = vmm_find(e, e->bound());
            if (!vset || layer_idx >= vset->layers.size() ||
                !vset->layers[layer_idx].is_range_mapped(0, size_t(pos + n))) {
                std::fprintf(stderr, "turboquant-kv: prefill cannot read a punched prefix\n");
                std::abort();
            }
        }
        if (at) throw std::logic_error("turboquant-kv: a recorded prompt batch is not supported");
        if (q8) throw std::logic_error("turboquant-kv: the Q8 value diagnostic cannot run a prompt batch");
        const int hq = e->n_head_ * e->head_dim_;
        const int win = e->mask_ >= 0 ? e->opt_.window : 0;
        auto attend = [&](int64_t sub_pos, int rows, const herd::bfla::DevicePlan* plan = nullptr,
                          size_t scratch = 0, const herd::bfla::GroupPlan* group = nullptr) {
            const size_t offset = size_t(sub_pos - pos) * hq;
            herd::turbo3::attend_prefill_turbo3(e->q_ + offset, b.k_codes, b.k_scales,
                reinterpret_cast<const uint8_t*>(b.v_codes), e->att_ + offset,
                e->head_dim_, e->n_head_, e->n_kv_, sub_pos, rows, whole,
                scale, win, 0, false, e->blas_, e->score_, score_floats - scratch,
                nullptr, 0, e->st_, is_turbo4(), b.v_scales, codec, nullptr, 0, plan,
                cfg.enabled ? prefill_half_gemm : nullptr, group);
        };
        constexpr int align = herd::bfla::kQueryAlign;
        const int first = ((std::max(int(pos), cfg.min_keys) + align - 1) / align) * align;
        // No index work or lookup in decode, eager or recorded. Prefill indexes
        // fresh FP32 keys even in dense early tiles so long prompts don't have
        // their entire leading context reconstructed from the quantized cache.
        auto* idx = set ? &set->layers[layer_idx] : nullptr;
        const int sparse_end = herd::bfla::sparse_prompt_end(int(pos), end, prompt_end, cfg.protected_tail);
        if (idx) {
            idx->ensure_capacity(e->opt_.max_context, e->n_kv_);
            // PromptFrontier is a confirmed prefill, not the context capacity.
            // Reserve at most a bounded amount ahead; short reads avoid a
            // sequence of GPU reallocations and survivor copies altogether.
            if (!idx->cap_blocks) idx->reserve_rows(std::min(prompt_end, end + 16384), e->st_);
            herd::bfla::catch_up_index(*idx, int(pos), end, n, e->n_kv_, e->head_dim_, e->st_,
                [&](int from, int count) {
                    // kraw_ is dead after the store, and has room for n key rows.
                    if (is_saw4())
                        herd::saw4::gather_key(b.k_codes, b.k_scales, e->kraw_,
                            e->n_kv_ * e->head_dim_, from, count, e->st_, true);
                    else if (is_turbo4())
                        herd::turbo4::gather(b.k_codes, e->kraw_, e->n_kv_ * e->head_dim_,
                                            from, count, e->st_);
                    else
                        herd::bfla::gather_q8_keys(b.k_codes, b.k_scales, e->kraw_,
                                                   from, count, e->n_kv_, e->st_);
                    return e->kraw_;
                });
            herd::bfla::update_index_f32(*idx, e->k_, int(pos), n, e->n_kv_, e->head_dim_, e->st_);
        }
        const bool grouped = [&] {
            if (!idx || first >= sparse_end) return false;
            constexpr int group_rows = herd::bfla::kQueryGroup;
            const int groups = (sparse_end - first + group_rows - 1) / group_rows;
            const size_t plan_words = herd::bfla::group_plan_words(sparse_end);
            const size_t work_words = herd::bfla::group_workspace_words(sparse_end, e->n_head_);
            using herd::bfla::GroupRoute;
            const size_t route_bytes = size_t(groups) * sizeof(GroupRoute);
            const size_t route_words = ((route_bytes + sizeof(float) - 1) / sizeof(float) + 3) & ~size_t(3);
            const size_t maps_words = (plan_words * groups + 3) & ~size_t(3);
            const size_t base_align = score_floats & 3;
            const size_t reserve = ((route_words + maps_words + work_words + 3) & ~size_t(3)) + base_align;
            if (score_floats <= reserve + size_t(group_rows) * e->n_head_ * (3 * e->head_dim_ + 16))
                return false;
            auto* routes = reinterpret_cast<GroupRoute*>(e->score_ + score_floats - reserve);
            auto* plans = reinterpret_cast<int*>(routes) + route_words;
            auto* workspace = plans + maps_words;
            auto& host_routes = set->group_routes;
            host_routes.resize(groups);
            ck(cudaMemsetAsync(routes, 0, route_bytes, cs(e->st_)), "BFLA group routes");
            bool any_sparse = false;
            if (cfg.rd_comp) {
                static std::atomic<bool> rd_traced{false};
                if (bfla_trace() && !rd_traced.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr,
                                 "[herd] turboquant-kv: BFLA RD-comp gate active tau=%.4f\n",
                                 cfg.rd_tau);
                }
            }
            for (int i = 0; i < groups; ++i) {
                const int cur = first + i * group_rows;
                if (herd::bfla::plan_prefill_group(*idx, cfg, e->q_, int(pos), cur,
                        std::min(sparse_end, cur + group_rows), e->n_head_, e->n_kv_, prompt_end,
                        plans + i * plan_words, routes + i, workspace, work_words, e->st_)) {
                    any_sparse = true;
                }
            }
            if (any_sparse) {
                // Read back just the sizing metadata, once per layer/call,
                // not the support itself or one scalar per logical tile.
                ck(cudaMemcpyAsync(host_routes.data(), routes, route_bytes,
                        cudaMemcpyDeviceToHost, cs(e->st_)), "BFLA grouped routes");
                ck(cudaStreamSynchronize(cs(e->st_)), "BFLA grouped routes");
                const bool trace = bfla_trace();
                int dense = int(pos), drift_rows = 0, grouped_rows = 0;
                for (int i = 0; i < groups; ++i) {
                    const auto route = host_routes[i];
                    const int cur = first + i * group_rows;
                    const int stop = std::min(sparse_end, cur + group_rows);
                    if (!route.keys || route.keys == stop) continue;
                    if (cur > dense) attend(dense, cur - dense, nullptr, reserve);
                    dense = stop;
                    herd::bfla::attend_group_runs(route, plans + i * plan_words, cur, stop,
                        [&](int at, int rows, const herd::bfla::GroupPlan* group) {
                            attend(at, rows, nullptr, reserve, group);
                        });
                    if (trace) {
                        for (auto mask : route.dense_rows) drift_rows += __builtin_popcountll(mask);
                        grouped_rows += stop - cur;
                        const auto id = g_bfla_plans.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (id <= 5 || id % 100 == 0)
                            std::fprintf(stderr, "[herd-bfla] group #%llu layer=%d anchor=%d rows=%d keys=%d/%d drift=%#llx:%016llx\n",
                                static_cast<unsigned long long>(id), il, cur, dense - cur, route.keys,
                                dense, route.dense_rows[1], route.dense_rows[0]);
                    }
                }
                if (dense < end) attend(dense, end - dense);
                if (trace && grouped_rows)
                    std::fprintf(stderr, "[herd-bfla] slice layer=%d pos=%lld drift_rows=%d/%d\n",
                        il, static_cast<long long>(pos), drift_rows, grouped_rows);
            } else {
                attend(pos, n);
            }
            return true;
        }();
        if (!grouped) {
            // Each legacy tile consumes its scratch before the next overwrites it.
            const size_t scratch = idx && first < sparse_end ?
                (herd::bfla::plan_workspace_words(int(sparse_end), e->n_head_) + 3) & ~size_t(3) : 0;
            if (scratch && score_floats >= (size_t(8) << 20) + scratch + size_t(e->n_head_) * align * 4) {
                if (first > pos) attend(pos, int(first - pos));
                for (int64_t cur = first; cur < sparse_end; cur += align) {
                    const int seg = int(std::min<int64_t>(sparse_end - cur, align));
                    const int64_t q_start = std::max(pos, cur - 3);
                    herd::bfla::DevicePlan plan;
                    if (herd::bfla::plan_prefill_rows_f32(*idx, cfg, e->q_ + size_t(q_start - pos) * hq,
                            int(q_start), int(cur), int(cur + seg), e->n_head_, e->n_kv_, e->head_dim_,
                            prompt_end, reinterpret_cast<int*>(e->score_ + score_floats - scratch),
                            scratch, plan, e->st_, q_start == pos)) {
                        attend(cur, seg, &plan, scratch);
                        if (bfla_trace()) {
                            const auto plans = g_bfla_plans.fetch_add(1, std::memory_order_relaxed) + 1;
                            if (plans <= 5 || plans % 100 == 0)
                                std::fprintf(stderr, "[herd-bfla] device plan #%llu layer=%d anchor=%lld rows=%d\n",
                                    static_cast<unsigned long long>(plans), il, static_cast<long long>(cur), seg);
                        }
                    } else {
                        attend(cur, seg);
                    }
                }
                if (sparse_end < end) attend(sparse_end, int(end - sparse_end));
            } else {
                attend(pos, n);
            }
        }
        if (idx && end < prompt_end - cfg.protected_tail)
            idx->remember_queries(e->q_, end, n, e->n_head_, e->st_);
    } else {
        // The keys of a 4-bit cache live in the encoder's 128-pt Rademacher WHT rotated
        // basis, so the query enters that basis before meeting them; T is orthogonal, so no
        // key is inverse-rotated. Both Turbo4K3V and SAW v2 use this exact 128-pt frame.
        if (is_saw4())
            herd::saw4::rotate_query_h128(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        else if (is_turbo4())
            herd::turbo4::rotate_query(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        // Seal after storing the final prompt row, then attend over the self-contained
        // prefix and any live tail.
        bool hachi_done = false;
        if (hachi_cfg().enabled && !q8 && e->kv_ring() == 0) {
            hachi_try_seal_decode(e, b, layer_idx, pos, n, scale);
            if (auto* set = hachi_find(e)) {
                if (layer_idx < set->layers.size()) {
                    const auto* bank = set->layers[layer_idx].get();
                    if (inherited && !at && n > 1 && !whole) {
                        const size_t hq = size_t(e->n_head_) * e->head_dim_;
                        for (int t = 0; t < n; ++t)
                            if (!herd::hachi::decode_layer(*inherited, e->q_ + t * hq, b.k_codes, b.k_scales,
                                    reinterpret_cast<const uint8_t*>(b.v_codes), b.v_scales, e->att_ + t * hq,
                                    e->head_dim_, e->n_head_, e->n_kv_, pos + t, 1, false, scale,
                                    nullptr, 0, eff_codec(), e->st_))
                                throw std::logic_error("herd-hachi: failed to extend a compact prefix");
                        hachi_done = true;
                    } else if (bank && bank->sealed &&
                        herd::hachi::decode_layer(*bank, e->q_, b.k_codes, b.k_scales,
                                                  reinterpret_cast<const uint8_t*>(b.v_codes), b.v_scales,
                                                  e->att_, e->head_dim_, e->n_head_, e->n_kv_, pos, n, whole, scale,
                                                  at, at ? e->room(n) : 0, eff_codec(), e->st_, sealed_rope(*bank))) {
                        const std::uint64_t hits = g_hachi_hits.fetch_add(1) + 1;
                        if (bfla_trace() && (hits <= 5 || hits % 200 == 0))
                            std::fprintf(stderr, "[herd-hachi] decode hit #%llu layer=%zu pos=%lld\n",
                                         static_cast<unsigned long long>(hits), layer_idx,
                                         static_cast<long long>(pos));
                        hachi_done = true;
                    }
                }
            }
        }
        if (!hachi_done && vmm_engine_enabled(e)) {
            auto* vset = vmm_find(e, e->bound());
            if (!vset || layer_idx >= vset->layers.size() ||
                !vset->layers[layer_idx].is_range_mapped(0, size_t(pos + n))) {
                std::fprintf(stderr, "turboquant-kv: dense attention cannot read a punched prefix\n");
                std::abort();
            }
        }
        if (!hachi_done)
            herd::turbo3::attend_split_k_decode(e->q_, b.k_codes, b.k_scales, reinterpret_cast<const uint8_t*>(b.v_codes),
                                                e->att_, e->head_dim_, e->n_head_, e->n_kv_, pos, n, whole, scale,
                                                e->st_, q8, e->score_, 0, e->opt_.max_context, at,
                                                at ? e->room(n) : 0, is_turbo4(), b.v_scales, codec);
    }
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}
void attn(Qwen35* e, Block& b, int il, int64_t pos, int n) { run_attn(e, b, il, pos, n, false); }
void attn_block(Qwen35* e, Block& b, int il, int64_t pos, int n) { run_attn(e, b, il, pos, n, true); }

size_t card_row_bytes(const Qwen35* e) {
    const auto row=storage_layout(e).planes.row_bytes();
    size_t bytes=0;
    for (size_t il=0;il<e->blocks_.size();++il)
        if (!e->blocks_[il].gdn && e->runs(int(il))) bytes+=row;
    return bytes;
}

void save_card_rows(Qwen35* e,int64_t first,int64_t n,uint8_t* dst) {
    const auto layout=storage_layout(e);
    if (!layout.native_saved) throw std::logic_error("turboquant-kv: this layout cannot use native Saved");
    // Precheck all intervals before touching the destination.
    const auto p=layout.planes;
    herd::turbo_kv::Rows k{},ks{},v{},vs{};
    const auto context=e->opt_.max_context;
    if (!herd::turbo_kv::row_slice(context,first,n,first,n,p.key_codes,k) ||
        !herd::turbo_kv::row_slice(context,first,n,first,n,p.key_scales,ks) ||
        !herd::turbo_kv::row_slice(context,first,n,first,n,p.value_codes,v) ||
        !herd::turbo_kv::row_slice(context,first,n,first,n,p.value_scales,vs) ||
        (n && !dst))
        throw std::logic_error("turboquant-kv save_rows: rows outside context");
    ck(cudaStreamSynchronize(cs(e->st_)), "turboquant-kv save rows");
    if (!n) return;
    const int src_seq = herd::turbo_kv::b1_vmm::save_source_seq(e, first, n);
    if (vmm_engine_enabled(e)) {
        auto* vset = vmm_find(e, src_seq);
        if (vset && vset->parked.rows && src_seq == e->bound())
            restore_parked_codes(e, *vset, vset->parked.rows);
        for (size_t il = 0; il < e->blocks_.size(); ++il) {
            const auto& b = e->blocks_[il];
            if (b.gdn || !e->runs(int(il)) || !b.k_codes) continue;
            if (!vset || il >= vset->layers.size() ||
                !vset->layers[il].is_range_mapped(size_t(first), size_t(first + n))) {
                std::fprintf(stderr,
                    "[herd-hachi] save_card_rows refused: layer=%zu range=[%lld,%lld) contains VMM-punched mid-range KV\n",
                    il, static_cast<long long>(first), static_cast<long long>(first + n));
                throw std::runtime_error("turboquant-kv: save_card_rows refused on VMM-punched HachiWare KV cache");
            }
        }
    }
    const auto copy=[&](const void* base,herd::turbo_kv::Rows r) {
        if (!r.copy_bytes) return;
        ck(cudaMemcpy(dst,static_cast<const uint8_t*>(base)+r.device_offset,
                      r.copy_bytes,cudaMemcpyDeviceToHost), "turboquant-kv save plane");
        dst+=r.archive_plane_bytes;
    };
    for (size_t il=0;il<e->blocks_.size();++il) {
        const auto& b=e->blocks_[il];
        if (b.gdn || !e->runs(int(il)) || !b.k_codes) continue;
        if (src_seq == e->bound()) {
            copy(b.k_codes,k); copy(b.k_scales,ks); copy(b.v_codes,v); copy(b.v_scales,vs);
        } else {
            const int8_t* kc = b.k_codes;
            const int8_t* vc = b.v_codes;
            if (vmm_engine_enabled(e)) {
                auto* vset = vmm_find(e, src_seq);
                if (!vset || il >= vset->layers.size()) throw std::logic_error("turboquant-kv save_rows: missing VMM source slot");
                kc = static_cast<const int8_t*>(vset->layers[il].k_codes.data());
                vc = static_cast<const int8_t*>(vset->layers[il].v_codes.data());
            }
            copy(kc, k);
            copy(b.k_scales ? e->seq_buf(src_seq, b.k_scales) : nullptr, ks);
            copy(vc, v);
            copy(b.v_scales ? e->seq_buf(src_seq, b.v_scales) : nullptr, vs);
        }
    }
}
void load_extra(Qwen35* e, const uint8_t*, int64_t pos) {
    // load_state() can rewind before decode (which deliberately never touches
    // BFLA). Clamp here, before new decode rows can overwrite indexed history.
    if (bfla_cfg().enabled) {
        if (auto* set = bfla_find(e)) {
            set->prompt.reset();
            for (auto& idx : set->layers) {
                idx.query_tail_end = -1;
                idx.invalidate_from(int(pos));
            }
        }
    }
}
void prefetch_layer(Qwen35*,int,int) { /* resident cache: never native Q8 staging */ }

void load_card_rows(Qwen35* e,const uint8_t* src,int64_t from,int64_t count,int64_t first,int64_t n) {
    const auto layout=storage_layout(e);
    if (!layout.native_saved) throw std::logic_error("turboquant-kv: this layout cannot use native Saved");
    const auto p=layout.planes;
    herd::turbo_kv::Rows k{},ks{},v{},vs{};
    const auto context=e->opt_.max_context;
    if (!herd::turbo_kv::row_slice(context,from,count,first,n,p.key_codes,k) ||
        !herd::turbo_kv::row_slice(context,from,count,first,n,p.key_scales,ks) ||
        !herd::turbo_kv::row_slice(context,from,count,first,n,p.value_codes,v) ||
        !herd::turbo_kv::row_slice(context,from,count,first,n,p.value_scales,vs) ||
        (n && !src))
        throw std::logic_error("turboquant-kv load_rows: invalid source or destination interval");
    // SAW-K4V4 restores into a 4-plane format whose identity is the row width, but a
    // corrupted host archive (zero/negative/non-finite scale, or the reserved 4-bit code)
    // must be rejected before a single byte reaches the device: validate every layer's
    // host planes here, ahead of cover() and any H2D copy.
    if (layout.format == herd::turbo_kv::Format::saw_h128_g128_k4v4_f16_v2 && n) {
        const int kv_heads = e->n_kv_;
        const uint8_t* q = src;
        const size_t plane_step = k.archive_plane_bytes + ks.archive_plane_bytes +
                                  v.archive_plane_bytes + vs.archive_plane_bytes;
        for (size_t il=0;il<e->blocks_.size();++il) {
            const auto& b=e->blocks_[il];
            if (b.gdn || !e->runs(int(il)) || !b.k_codes) continue;
            const uint8_t* kc = q + k.archive_offset;
            const uint8_t* ksc = q + k.archive_plane_bytes + ks.archive_offset;
            const uint8_t* vc = q + k.archive_plane_bytes + ks.archive_plane_bytes + v.archive_offset;
            const uint8_t* vsc = q + k.archive_plane_bytes + ks.archive_plane_bytes +
                                 v.archive_plane_bytes + vs.archive_offset;
            if (!validate_saw_rows(kc, k.copy_bytes, ksc, ks.copy_bytes, kv_heads, int(n)) ||
                !validate_saw_rows(vc, v.copy_bytes, vsc, vs.copy_bytes, kv_heads, int(n)))
                throw std::runtime_error("turboquant-kv: SAW archive corruption (scale or reserved code) before restore; 0 bytes copied");
            q += plane_step;
        }
    }
    if (n > 0) {
        herd::turbo_kv::b1_vmm::reclaim_on_load_state(e, first + n, [](Engine* cur) {
            on_engine_vmm_swap(cur);
        });
    }
    if (vmm_engine_enabled(e) && n > 0) {
        auto* set = vmm_find(e, e->bound());
        if (set) restore_parked_codes(e, *set, size_t(first));
        for (size_t il = 0; il < e->blocks_.size(); ++il) {
            const auto& b = e->blocks_[il];
            if (b.gdn || !e->runs(int(il)) || !b.k_codes) continue;
            auto* vset = vmm_find(e, e->bound());
            if (first > 0 && (!vset || il >= vset->layers.size() ||
                              !vset->layers[il].is_range_mapped(0, size_t(first))))
                throw std::runtime_error("turboquant-kv: restore cannot preserve a punched prefix");
            vmm_ensure_layer_mapped(e, e->bound(), il, size_t(first), size_t(first + n), e->st_);
        }
    }
    e->cover(first+n);
    ck(cudaStreamSynchronize(cs(e->st_)), "turboquant-kv load rows");
    if (!n) return;
    const auto copy=[&](void* base,herd::turbo_kv::Rows r) {
        if (!r.copy_bytes) return;
        ck(cudaMemcpy(static_cast<uint8_t*>(base)+r.device_offset,src+r.archive_offset,
                      r.copy_bytes,cudaMemcpyHostToDevice), "turboquant-kv load plane");
        src+=r.archive_plane_bytes;
    };
    for (size_t il=0;il<e->blocks_.size();++il) {
        const auto& b=e->blocks_[il];
        if (b.gdn || !e->runs(int(il)) || !b.k_codes) continue;
        copy(b.k_codes,k); copy(b.k_scales,ks); copy(b.v_codes,v); copy(b.v_scales,vs);
    }
    // A restored cache is different history: invalidate bank and graph identities.
    if (bfla_cfg().enabled) {
        if (auto* set = bfla_find(e)) {
            set->prompt.reset();
            for (auto& idx : set->layers) idx.reset();
        }
    }
    if (hachi_cfg().enabled) {
        if (auto* set = hachi_find(e)) {
            if (e->opt_.batch != 0 && std::any_of(set->layers.begin(), set->layers.end(),
                    [](const auto& bank) { return bank && bank->sealed; })) advance_hachi_epoch(e);
            hachi_reset_slot(*set, e->opt_.batch != 0);
        }
    }
}

void* origins[10] = {};
int register_seams() {
    // No HERD_TQ_KV, no seam: the binary then is the unpatched engine, and --kv q8_0
    // means exactly what upstream means by it.
    if (tq_kv() == TqKv::kUnset) {
        std::fprintf(stderr, "[herd] turboquant-kv: HERD_TQ_KV unset; 0 seams live (upstream q8_0 unchanged)");
        std::fputc('\n', stderr);
        return 0;
    }
    herd::turbo_kv::b1_vmm::set_vmm_plane_hooks(&b1_vmm_swap_planes, &b1_vmm_unmap_seq_planes);
    const int cache_seam = herd::qwen35_cache::register_allocator(
        "turboquant-kv", "turboquant-kv.alloc_caches", &alloc_caches_kv, true);
    struct Entry { const char* name; const char* symbol; void* replacement; };
    const Entry entries[] = {
        {"turboquant-kv.open", "_ZN6strata4poly6Engine4openERKNS0_7OptionsE", herd::raw(&open_turbo)},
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
    int count = cache_seam + int(std::size(entries));
    if (bfla_cfg().enabled) {
        void* trim = herd::resolve("_ZN6strata4poly6Engine7trim_kvEl");
        if (!trim) {
            std::fprintf(stderr, "turboquant-kv: required symbol Engine::trim_kv not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.trim_kv", trim,
                            herd::raw(&trim_kv_turbo), reinterpret_cast<void**>(&original_trim_kv), nullptr);
        ++count;
    }
    // Sequence lifecycle hooks (copy_seq, reset, cover, batch_step) are always
    // installed when compressed KV is active so --batch 1 single-owner VMM slab
    // leasing works even when BFLA/Hachi are disabled.
    {
        void* target = herd::resolve("_ZN6strata4poly6Engine8copy_seqEii");
        if (!target) {
            std::fprintf(stderr, "turboquant-kv: required symbol copy_seq not found (strata-poly required)\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.copy_seq", target,
                            herd::raw(&copy_seq_turbo), &original_copy_seq, nullptr);
        ++count;
        void* reset = herd::resolve("_ZN6strata4poly6Engine5resetEv");
        if (!reset) {
            std::fprintf(stderr, "turboquant-kv: required symbol Engine::reset not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.reset", reset,
                            herd::raw(&reset_turbo), reinterpret_cast<void**>(&original_reset), nullptr);
        ++count;
        void* cover = herd::resolve("_ZN6strata4poly6Engine5coverEl");
        if (!cover) {
            std::fprintf(stderr, "turboquant-kv: required symbol Engine::cover not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.cover", cover,
                            herd::raw(&cover_turbo), reinterpret_cast<void**>(&original_cover), nullptr);
        ++count;
        void* step = herd::resolve("_ZN6strata4poly6Engine4stepEPKiS3_iS3_");
        if (!step) {
            std::fprintf(stderr, "turboquant-kv: required four-argument Engine::step not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.batch_step", step,
                            herd::raw(&batch_step_turbo), reinterpret_cast<void**>(&original_batch_step), nullptr);
        ++count;
    }
    if (hachi_cfg().enabled) {
        void* settle = herd::resolve("_ZN6strata4poly6Engine10vmm_settleEv");
        if (!settle) {
            std::fprintf(stderr, "turboquant-kv: required symbol Engine::vmm_settle not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.vmm_settle", settle,
                            herd::raw(&vmm_settle_turbo), reinterpret_cast<void**>(&original_vmm_settle), nullptr);
        ++count;
        void* map = herd::resolve("_ZN6strata4poly6Engine7vmm_mapERNS1_6MappedEmmPKc");
        if (!map) {
            std::fprintf(stderr, "turboquant-kv: required symbol Engine::vmm_map not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.vmm_map", map,
                            herd::raw(&vmm_map_turbo), reinterpret_cast<void**>(&original_vmm_map), nullptr);
        ++count;
        void* head_key = herd::resolve("_ZNK6strata4poly6Qwen358head_keyEii");
        if (!head_key) {
            std::fprintf(stderr, "turboquant-kv: required symbol Qwen35::head_key not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.head_key", head_key,
                            herd::raw(&head_key_turbo), reinterpret_cast<void**>(&original_head_key), nullptr);
        ++count;
    }
    if (is_saw4() || bfla_cfg().enabled || hachi_cfg().enabled) {
        void* dtor = herd::resolve("_ZN6strata4poly6Qwen35D1Ev");
        if (!dtor) dtor = herd::resolve("_ZN6strata4poly6Qwen35D2Ev");
        if (!dtor) {
            std::fprintf(stderr, "turboquant-kv: required symbol Qwen35::~Qwen35 not found (strata-poly required)\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.qwen35_dtor", dtor,
                            herd::raw(&qwen35_dtor_turbo), &original_qwen35_dtor, nullptr);
        ++count;
    }
    const auto q4_mode = is_saw4() ? herd::turbo_kv::qwen4_hip::Mode::kSaw4K4V
                       : is_turbo4() ? herd::turbo_kv::qwen4_hip::Mode::kTurbo4K3V
                                     : herd::turbo_kv::qwen4_hip::Mode::kTurbo3V;
    count += herd::turbo_kv::qwen4_hip::register_seams(
        {q4_mode, bfla_cfg().enabled, hachi_cfg().enabled, rocm_qsa_fp16_kv()});
    return count;
}
void preflight() {
    // Parse and validate before a single seam is installed, so a typo cannot
    // leave the process running one layout while the operator asked for another.
    (void)tq_kv();
    // HERD_BFLA and its option variables abort on an invalid value, before any seam
    // installs, exactly as HERD_TQ_KV does.
    (void)bfla_cfg();
    // HERD_HACHI and its option variables likewise abort before any seam installs.
    (void)hachi_cfg();
    // HERD_B1_VMM_MOVE / HERD_ROCM_B1_VMM_MOVE abort on invalid values before seams install.
    (void)herd::turbo_kv::b1_vmm::enabled_by_env();
    // HERD_ROCM_QSA_FP16_KV likewise aborts on an invalid value or incompatible mode
    // before any seam installs.
    const bool fp16_kv = rocm_qsa_fp16_kv();
    // SAW-K4V4 and the Q8 value diagnostic are mutually exclusive: the diagnostic
    // rewrites the V plane in a layout SAW does not share.
    if (tq_kv() == TqKv::kSaw4K4V && diag_q8()) {
        std::fprintf(stderr, "[herd] turboquant-kv: HERD_TQ_KV=saw4k4v is incompatible with HERD_TURBOQUANT_DIAG_Q8=1\n");
        std::abort();
    }
    if (fp16_kv) {
        if (tq_kv() != TqKv::kSaw4K4V) {
            std::fprintf(stderr,
                         "[herd] turboquant-kv: HERD_ROCM_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v\n");
            std::abort();
        }
        if (bfla_cfg().enabled || hachi_cfg().enabled || diag_q8()) {
            std::fprintf(stderr,
                         "[herd] turboquant-kv: HERD_ROCM_QSA_FP16_KV=1 is incompatible with HERD_BFLA, HERD_HACHI, or HERD_TURBOQUANT_DIAG_Q8\n");
            std::abort();
        }
        std::fprintf(stderr, "[herd] turboquant-kv: HERD_ROCM_QSA_FP16_KV=1 enabled (FP16 KV cache)\n");
    }
    // Isolated 3-gate prototype switches (default OFF, fail-closed on invalid values).
    // Parse only the switches owned by this preflight; bfla_cfg() is the single
    // source for HERD_BFLA_RD_COMP/HERD_BFLA_RD_TAU above.
    const bool proto_k6v2 = herd::softopt_proto::parse_env_bool_failclosed("HERD_SAW_K6V2");
    (void)herd::softopt_proto::parse_env_bool_failclosed("HERD_GDN_INT8_EF_MP");
    if (proto_k6v2 && tq_kv() != TqKv::kSaw4K4V) {
        std::fprintf(stderr,
                     "[herd] turboquant-kv: HERD_SAW_K6V2=1 requires HERD_TQ_KV=saw4k4v\n");
        std::abort();
    }
    if (proto_k6v2 && fp16_kv) {
        std::fprintf(stderr,
                     "[herd] turboquant-kv: HERD_SAW_K6V2=1 is incompatible with HERD_ROCM_QSA_FP16_KV=1\n");
        std::abort();
    }
    if (proto_k6v2) {
        const auto k6v2_layout = herd::turbo_kv::describe(
            herd::turbo_kv::Format::saw_h128_k6v2_asym_g32_v1, 2, herd::turbo_kv::k6v2::kHeadDim);
        if (!k6v2_layout || k6v2_layout->planes.row_bytes() != herd::turbo_kv::k6v2::row_bytes(2)) {
            std::fprintf(stderr,
                         "[herd] turboquant-kv: K6V2 layout geometry mismatch (expected %zu B/row)\n",
                         herd::turbo_kv::k6v2::row_bytes(2));
            std::abort();
        }
        if (bfla_trace()) {
            std::fprintf(stderr,
                         "[herd] turboquant-kv: HERD_SAW_K6V2=1 independent plane %zu B/half %zu B/head %zu B/row\n",
                         herd::turbo_kv::k6v2::kHalfHeadBytes,
                         herd::turbo_kv::k6v2::kHeadBytes,
                         k6v2_layout->planes.row_bytes());
        }
    }
    if (bfla_cfg().rd_comp && !bfla_cfg().enabled) {
        std::fprintf(stderr,
                     "[herd] turboquant-kv: HERD_BFLA_RD_COMP=1 requires HERD_BFLA=1\n");
        std::abort();
    }
}
}

namespace herd::hachi {
bool plan_batch_graph(strata::poly::Engine& base, const strata::poly::Engine::Row* rows,
                      int count, int slots, std::vector<int>& key) {
    using namespace strata::poly;
    if (!original_batch_step || !is_saw4() || !hachi_cfg().enabled) return false;
    if (auto* q4 = dynamic_cast<Qwen4*>(&base))
        return herd::turbo_kv::qwen4_hip::plan_batch_graph(*q4, rows, count, slots, key);
    auto* q35 = dynamic_cast<Qwen35*>(&base);
    if (!q35) return false;
    auto& e = *q35;
    if (e.n_kv_ != 2 || e.n_head_ != 16 || e.head_dim_ != 256 || slots < 1 || slots > 8 ||
        count < slots || count > std::min(e.rows_, std::min(16, slots + 8))) return false;
    int groups = 0;
    for (int i = 0; i < count; ++groups) i += causal_rows(rows, i, count);
    if (groups != slots) return false;
    auto* home = hachi_find(&e, 0);
    if (!home) return false;
    auto& graph = home->batch_graph;
    if (!graph.host) {
        const size_t bytes = sizeof(BatchAttnLayer) * e.n_attn_;
        graph.host = static_cast<BatchAttnLayer*>(e.hmalloc(bytes, "cohort attention plans"));
        graph.device = static_cast<BatchAttnLayer*>(e.dmalloc(bytes, "cohort attention plans"));
        graph.launch.resize(e.blocks_.size());
    }
    const size_t score_cells = size_t(e.chunk_) * e.n_head_ * e.opt_.max_context;
    const size_t hq = size_t(e.n_head_) * e.head_dim_;
    const bool vmm = vmm_engine_enabled(&e);
    graph.slots = slots;
    key.push_back(slots);
#if defined(__HIP_PLATFORM_AMD__)
    graph.yarn = nullptr;
    if (e.n_rot_ > 0 && e.n_rot_ <= e.head_dim_ && e.n_rot_ % 2 == 0 && herd::yarn::active_rows_config)
        graph.yarn = herd::yarn::active_rows_config();
    if (graph.yarn) {
        for (int i = 0; i < count; i += causal_rows(rows, i, count)) {
            const int seq = rows[i].seq;
            const auto& images = seq == e.bound() ? e.images_ : e.seqs_[seq].images;
            if (!images.empty()) {
                graph.yarn = nullptr;
                break;
            }
        }
    }
    // These graphs are reused across cohorts. A text capture must not replay for an image cohort.
    // Reuse the slot-count field; 1..8 are unfused, 9..16 are fused, -1 is the legacy key.
    if (graph.yarn) key.back() += 8;
#endif
    int layers = 0;
    for (int il = e.lo_; il < e.hi_; ++il) {
        auto& b = e.blocks_[il];
        if (b.gdn) continue;
        if (value_q8(&e, b)) return false;
        auto& plan = graph.host[layers];
        auto& shape = graph.launch[il];
        plan = {};
        shape = {};
        shape.plan_index = layers++;
        DecodeSlot sealed[8];
        int compact_count = 0, max_room = 0;
        size_t dense_cells = 0, largest = 0;
        turbo3::Turbo3SeqsRow* wide = nullptr;
        for (int i = 0, s = 0, m; i < count; i += m, ++s) {
            const auto& r = rows[i];
            m = causal_rows(rows, i, count);
            const auto pos = e.pos_;
            e.pos_ = r.pos;
            const int launch_room = e.room(4); // fixed capacity, regardless of offered rows
            e.pos_ = pos;
            const auto kv = batch_kv(&e, r.seq, size_t(il), b);
            for (int j = i; j < i + m; ++j) {
                plan.k.codes[j] = kv.k; plan.k.scales[j] = kv.ks;
                plan.v.codes[j] = kv.v; plan.v.scales[j] = kv.vs;
            }
            const auto* set = hachi_find(&e, r.seq);
            const auto* bank = set ? set->layers[il].get() : nullptr;
            auto& out = bank && bank->sealed ? sealed[compact_count++].rows : plan.dense[s];
            out = {};
            out.q = e.q_ + i * hq; out.out = e.att_ + i * hq;
            out.k_codes = kv.k; out.k_scales = kv.ks; out.v_blocks = kv.v; out.v_scales = kv.vs;
            out.at = e.at_ + 2 * i; out.tokens = m;
            e.pos_ = r.pos;
            saw_rooms(e, out, m);
            e.pos_ = pos;
            out.codec = turbo3::KvCodec::kSaw4K4V;
            if (bank && bank->sealed) {
                sealed[compact_count - 1].seal = bank;
                continue;
            }
            if (vmm && !vmm_find(&e, r.seq)->layers[il].is_range_mapped(0, size_t(r.pos + m)))
                throw std::logic_error("turboquant-kv: dense batch cannot read unmapped KV");
            if (out.keys <= 128) return false;
            const auto cells = row_floats(&e, m, out.max_room());
            out.score_stride = int(cells / e.n_head_);
            dense_cells += cells;
            if (cells > largest) { largest = cells; wide = &out; }
            max_room = std::max(max_room, launch_room);
        }
        if (dense_cells > score_cells) {
            const size_t stripe = wide->score_stride;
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
            score += size_t(e.n_head_ - row.tail_heads) * row.score_stride;
        }
        int compact_queries;
        if (compact_count && !plan_decode_slots(sealed, compact_count, e.score_, score_cells,
                                                 e.st_, plan.compact, shape.compact, compact_queries)) return false;
        shape.dense_splits = max_room ? herd::turbo3::saw_split_count(max_room) : 0;
        // These are actual launch bounds, not sequence order, position, or offer bits.
        key.push_back(shape.dense_splits);
        for (const int splits : shape.compact.splits) key.push_back(splits);
        if (compact_count && bfla_trace()) {
            for (int j = 0; j < compact_count; ++j) {
                const auto hit = g_hachi_hits.fetch_add(1, std::memory_order_relaxed);
                if (hit < 80 || hit % 1000 == 0) {
                    const auto row = (sealed[j].rows.at - e.at_) / 2;
                    std::fprintf(stderr, "[herd-hachi] batched hit slot=%d layer=%d pos=%lld rows=%d\n",
                                 rows[row].seq, il, static_cast<long long>(rows[row].pos), sealed[j].rows.tokens);
                }
            }
        }
    }
    ck(cudaMemcpyAsync(graph.device, graph.host, sizeof(BatchAttnLayer) * layers,
                       cudaMemcpyHostToDevice, cs(e.st_)), "cohort attention plan");
    batch_attn_graph = &graph;
    return true;
}
void clear_batch_graph() {
    batch_attn_graph = nullptr;
    herd::turbo_kv::qwen4_hip::clear_batch_graph();
}

void prepare_batch_step(strata::poly::Engine& engine, const int* slots, int count, const int32_t* guesses) {
    uint32_t offers = 0;
    if (count < 1 || count > 8 || (guesses && !engine.steps_guesses())) return;
    if (guesses) for (int i = 0; i < count; ++i)
        if (guesses[i] >= 0) offers |= 1u << (2 * i);
    prepare_batch_step_v2(engine, slots, count, offers);
}
bool multi_draft_active_v2(const strata::poly::Engine& engine) {
    if (!original_batch_step || !is_saw4() || !hachi_cfg().enabled) return false;
    if (herd::turbo_kv::qwen4_hip::multi_draft_active(engine)) return true;
    const auto* e = dynamic_cast<const strata::poly::Qwen35*>(&engine);
    return e && e->opt_.batch && e->rows_ >= 4 &&
        e->n_kv_ == 2 && e->n_head_ == 16 && e->head_dim_ == 256;
}
void prepare_batch_step_v2(strata::poly::Engine& engine, const int* slots, int count, uint32_t offers_packed) {
    if (original_batch_step) prepare_hachi_step(engine, slots, count, offers_packed);
}
}
#else
namespace {
void preflight() { std::fprintf(stderr, "turboquant-kv requires a HIP build of strata-poly\n"); std::abort(); }
int register_seams() { return 0; }
}
#endif
HERD_MODULE(turboquant_kv, "turboquant-kv", "Compressed Qwen35 KV cache and long-context attention on HIP", nullptr, false,
            preflight, register_seams, nullptr)
