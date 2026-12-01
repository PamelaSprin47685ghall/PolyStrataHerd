// Turbo3 integration for the pinned Qwen35 engine.
#include <algorithm>
#include <cmath>
#include <climits>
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
#include <runtime.hpp>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>
#include <saw4_gpu.hpp>
#include <attention_gpu.hpp>
#include <kv_storage_layout.hpp>
#include <bfla_prefill.hpp>
#include "hachi_gpu.hpp"
#include "vmm_kv_plane.hpp"

namespace {
using namespace strata::poly;
using Block = Qwen35::Block;
using Open = std::unique_ptr<Engine> (*)(const Options&);
Open original_open = nullptr;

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

// BFLA V2 zero-copy prefill sparsity, opt-in through HERD_BFLA. The post-RoPE bounding-box
// block index is kept per (engine, bound sequence, Full-Attention layer) and is only built
// or read when enabled; with HERD_BFLA unset/off nothing is allocated and no path is entered.
// Tables are never destroyed on purpose (no engine-close hook; freeing GPU buffers from a
// static destructor after runtime teardown would crash). On a fresh engine open (!e->axes_),
// alloc_caches resets every slot entry matching that Engine* to defeat address reuse.
const herd::bfla::Config& bfla_cfg() {
    static const herd::bfla::Config c = herd::bfla::parse_config_from_env();
    return c;
}
struct BflaIndexSet { std::vector<herd::bfla::LayerIndex> layers; };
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

// HachiWare: structural KV compression on the decode path, opt-in through HERD_HACHI.
// One LayerState + rolling prompt-end obs_q buffer per (engine, bound sequence,
// Full-Attention layer), keyed like BFLA and guarded by g_slot_lock.
// LayerState::reset() and HachiLayerObs::clear_meta() preserve device pointers for
// HIP Graph safety (never call cudaFree on reset).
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
    void clear_meta() noexcept { count = 0; end_pos = 0; start_pos = 0; saw_multiaxis = false; }
};
struct HachiSlotSet {
    std::vector<herd::hachi::LayerState> layers;
    std::vector<HachiLayerObs> obs;
};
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
void hachi_reset_slot(HachiSlotSet& set) {
    for (auto& hs : set.layers) hs.reset();
    for (auto& ho : set.obs) ho.clear_meta();
}

// L2 HIP VMM sparse KV planes, active ONLY when HERD_HACHI=1 and device VMM is supported.
// Keeps exact linear VA `base + row * row_bytes` while letting HachiWare physically unmap
// sealed mid-range chunks (64 KiB granularity on RX 6800) and return real VRAM to the driver.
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
    return vmm_active() && e->opt_.batch == 0;
}

struct VmmLayerPlanes {
    herd::vmm::VmmKvPlane k_codes;
    herd::vmm::VmmKvPlane k_scales;
    herd::vmm::VmmKvPlane v_codes;
    herd::vmm::VmmKvPlane v_scales;

    void release() noexcept {
        k_codes.release();
        k_scales.release();
        v_codes.release();
        v_scales.release();
    }
    bool ensure_mapped(size_t first_row, size_t end_row, void* stream) {
        if (k_codes.valid() && !k_codes.ensure_mapped(first_row, end_row, stream)) return false;
        if (k_scales.valid() && !k_scales.ensure_mapped(first_row, end_row, stream)) return false;
        if (v_codes.valid() && !v_codes.ensure_mapped(first_row, end_row, stream)) return false;
        if (v_scales.valid() && !v_scales.ensure_mapped(first_row, end_row, stream)) return false;
        return true;
    }
    size_t punch_hole(size_t first_row, size_t end_row, void* stream) {
        ck(cudaStreamSynchronize(cs(stream)), "turboquant-kv VMM punch sync");
        size_t freed = 0;
        if (k_codes.valid()) freed += k_codes.punch_hole(first_row, end_row, stream, true);
        if (k_scales.valid()) freed += k_scales.punch_hole(first_row, end_row, stream, true);
        if (v_codes.valid()) freed += v_codes.punch_hole(first_row, end_row, stream, true);
        if (v_scales.valid()) freed += v_scales.punch_hole(first_row, end_row, stream, true);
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
struct VmmSlotSet {
    std::vector<VmmLayerPlanes> layers;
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
        if (hachi_cfg().enabled) {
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
herd::hachi::RoPEParams sealed_rope(const herd::hachi::LayerState& hs) {
    return {hs.rope_n_rot, hs.rope_theta_scale};
}

void hachi_rewind(Qwen35* e, Block& b, size_t il, int64_t pos) {
    auto* set = hachi_find(e);
    if (!set || il >= set->layers.size()) return;
    auto& hs = set->layers[il];
    if (!hs.sealed) return;
    if (pos == 0) { hs.reset(); return; }
    if (pos < 0 || pos >= hs.seal_end) return;
    if (pos > hs.sink) {
        std::fprintf(stderr, "[herd-hachi] fatal: cannot rewind into physically punched EB middle (sink=%d < pos=%lld < seal_end=%lld)\n",
                     hs.sink, static_cast<long long>(pos), static_cast<long long>(hs.seal_end));
        std::abort();
    }
    vmm_ensure_layer_mapped(e, e->bound(), il, 0, size_t(pos), e->st_);
    if (!herd::hachi::unseal_layer(hs, b.k_codes, b.k_scales,
            reinterpret_cast<unsigned char*>(b.v_codes), b.v_scales,
            e->head_dim_, e->n_kv_, hs.codec, 0, size_t(pos), e->st_, sealed_rope(hs))) {
        std::fprintf(stderr, "[herd-hachi] fatal: sink restoration failed\n");
        std::abort();
    }
    hs.reset();
    if (auto* indices = bfla_find(e)) {
        if (il < indices->layers.size()) indices->layers[il].reset();
    }
}

using HeadKey = int (*)(const Qwen35*, int, int);
HeadKey original_head_key = nullptr;
int head_key_turbo(const Qwen35* ce, int il, int n) {
    const int orig = original_head_key(ce, il, n);
    auto* e = const_cast<Qwen35*>(ce);
    auto& b = e->blocks_[size_t(il)];
    if (b.gdn || !vmm_engine_enabled(e)) return orig;
    if (e->recording_ && !e->direct_) {
        std::fprintf(stderr, "[herd-hachi] fatal: head_key called during graph capture\n");
        std::abort();
    }
    const int64_t pos = e->pos();
    if (pos < 0 || n < 0 || pos > e->opt_.max_context || n > e->opt_.max_context - pos) {
        std::fprintf(stderr, "[herd-hachi] fatal: invalid graph frontier\n");
        std::abort();
    }
    hachi_rewind(e, b, size_t(il), pos);
    auto* set = hachi_find(e, 0);
    const bool sealed = set && size_t(il) < set->layers.size() && set->layers[size_t(il)].sealed && pos > 0;
    auto* vset = vmm_find(e, 0);
    if (!vset || size_t(il) >= vset->layers.size()) {
        std::fprintf(stderr, "[herd-hachi] fatal: missing VMM frontier\n");
        std::abort();
    }
    auto& lp = vset->layers[size_t(il)];
    const int64_t end = pos + n;
    const int64_t max_ctx = e->opt_.max_context;
    const size_t check_end = size_t(end + std::min<int64_t>(512, max_ctx - end));
    const size_t map_end = size_t(end + std::min<int64_t>(4096, max_ctx - end));
    const auto needs_map = [&](const herd::vmm::VmmKvPlane& p) {
        return p.valid() && p.mapped_end_row_from(size_t(pos)) < check_end;
    };
    if (needs_map(lp.k_codes) || needs_map(lp.k_scales) || needs_map(lp.v_codes) || needs_map(lp.v_scales))
        vmm_ensure_layer_mapped(e, 0, size_t(il), size_t(pos), map_end, e->st_);
    if (orig < 0 || orig > (INT_MAX - 1) / 2) {
        std::fprintf(stderr, "[herd-hachi] fatal: graph key overflow\n");
        std::abort();
    }
    return orig * 2 + (sealed ? 1 : 0);
}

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
// Reset all slot entries for an Engine* on fresh open (defeats Engine* address reuse).
void reset_engine_slots(const Engine* e) {
    if (vmm_active()) vmm_release_engine(e);
    SpinGuard guard(g_slot_lock);
    if (bfla_cfg().enabled) {
        for (auto& kv : bfla_table()) {
            if (kv.first.engine == e && kv.second) {
                for (auto& idx : kv.second->layers) idx.reset();
            }
        }
    }
    if (hachi_cfg().enabled) {
        for (auto& kv : hachi_table()) {
            if (kv.first.engine == e && kv.second) hachi_reset_slot(*kv.second);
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
std::atomic<bool> g_batched_notice_printed{false};

// Qwen35 destructor seam (installed only when HERD_HACHI=1): releases all L2 VMM
// handles/VA reservations and per-engine BFLA/Hachi GPU buffers BEFORE ~Engine() tears
// down the stream, ensuring zero process-lifetime VRAM leaks.
void* original_qwen35_dtor = nullptr;
void qwen35_dtor_turbo(Qwen35* e) {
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
    if (original_qwen35_dtor)
        reinterpret_cast<void (*)(Qwen35*)>(original_qwen35_dtor)(e);
}

// copy_seq (slot reuse / batch admission) overwrites the target slot's KV and state, so any
// BFLA index or HachiWare seal kept for that slot no longer matches the cache it describes.
// When L2 VMM planes are active, they live outside Engine::bufs_, so copy_seq_turbo also
// mirrors mapped chunks from `from` to `to` without ever touching punched holes.
void* original_copy_seq = nullptr;
void copy_seq_turbo(Engine* base, int from, int to) {
    if (vmm_engine_enabled(base) && from != to && from >= 0 && to >= 0 &&
        from < base->sequences() && to < base->sequences()) {
        auto* src = vmm_find(base, from);
        auto* dst = vmm_find(base, to);
        if (!src || !dst) {
            std::fprintf(stderr, "turboquant-kv: cannot copy missing VMM sequence\n");
            std::abort();
        }
        const int64_t source_pos = (from == base->bound_) ? base->pos_ : base->seqs_[size_t(from)].pos;
        for (const auto& layer : src->layers) {
            if (source_pos > 0 && ((layer.k_codes.valid() && layer.k_codes.has_hole_before(size_t(source_pos))) ||
                (layer.v_codes.valid() && layer.v_codes.has_hole_before(size_t(source_pos))))) {
                std::fprintf(stderr, "turboquant-kv: cannot copy a punched VMM sequence\n");
                std::abort();
            }
        }
    }
    if (original_copy_seq)
        reinterpret_cast<void (*)(Engine*, int, int)>(original_copy_seq)(base, from, to);
    if (vmm_engine_enabled(base) && from != to && from >= 0 && to >= 0 &&
        from < base->sequences() && to < base->sequences()) {
        const int64_t copied_pos = (to == base->bound_) ? base->pos_ : base->seqs_[size_t(to)].pos;
        if (copied_pos > 0) {
            auto* src_set = vmm_find(base, from);
            auto* dst_set = vmm_find(base, to);
            if (src_set && dst_set) {
                const size_t nlayers = std::min(src_set->layers.size(), dst_set->layers.size());
                for (size_t il = 0; il < nlayers; ++il) {
                    if (!dst_set->layers[il].copy_mapped_from(src_set->layers[il],
                                                              size_t(copied_pos), base->st_)) {
                        std::fprintf(stderr, "turboquant-kv: copy_seq VMM copy failed\n");
                        std::abort();
                    }
                }
                ck(cudaStreamSynchronize(cs(base->st_)), "turboquant-kv copy_seq VMM sync");
            }
        }
    }
    SpinGuard guard(g_slot_lock);
    if (bfla_cfg().enabled) {
        auto& table = bfla_table();
        auto it = table.find(BflaSlotKey{base, to});
        if (it != table.end())
            for (auto& idx : it->second->layers) idx.reset();
    }
    if (hachi_cfg().enabled) {
        auto& table = hachi_table();
        auto it = table.find(BflaSlotKey{base, to});
        if (it != table.end()) hachi_reset_slot(*it->second);
    }
}

// Sparse-hit telemetry, opt-in through HERD_SEAM_TRACE=1. Cheap counters run always; the
// prints fire on the first hits and every hundredth, so a long run stays quiet yet an
// always-dense selection, or a sudden drop, shows up in the log at once.
std::atomic<std::uint64_t> g_bfla_hits{0}, g_bfla_fallbacks{0}, g_bfla_kept{0}, g_bfla_vis{0};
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
    // Fresh Engine open (!e->axes_): clear any stale slot entries (and stale VMM tables)
    // from a prior Engine at the same address. take_bound() replays with e->axes_ != nullptr
    // and preserves other live slots.
    if (!e->axes_ && (bfla_cfg().enabled || hachi_cfg().enabled)) reset_engine_slots(e);
    const auto planes=storage_layout(e).planes;
    const size_t past = size_t(3) * e->conv_dim_, state = size_t(e->v_heads_) * e->s_dim_ * e->s_dim_;
    const bool use_vmm = vmm_engine_enabled(e);
    VmmSlotSet* vset = use_vmm ? &vmm_begin(e) : nullptr;
    const size_t max_rows = size_t(e->opt_.max_context);
    auto reserve_plane = [&](herd::vmm::VmmKvPlane& p, size_t row_bytes) -> void* {
        if (row_bytes == 0) return nullptr;
        if (!p.valid() && !p.reserve(max_rows, row_bytes, 0))
            throw std::runtime_error("turboquant-kv: VmmKvPlane::reserve failed");
        return p.data();
    };
    float* st = e->state_;
    for (int il = 0; il < (int)e->blocks_.size(); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il)) continue;
        if (b.gdn) { b.past = st; st += past; b.s = st; st += state; }
        else if (use_vmm) {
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
    if (hachi_cfg().enabled) hachi_begin(e);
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
    if (vmm_engine_enabled(e) && !e->recording_)
        hachi_rewind(e, b, size_t(&b - e->blocks_.data()), pos);
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    if (hachi_cfg().enabled && !at) {
        if (auto* set = hachi_find(e)) {
            const size_t il = size_t(&b - e->blocks_.data());
            if (il < set->obs.size()) {
                if (pos == 0) set->obs[il].clear_meta();
                if (axes) set->obs[il].saw_multiaxis = true;
            }
        }
    }
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    const int width = e->n_kv_ * e->head_dim_;
    const bool q8 = value_q8(e, b);
    if (vmm_engine_enabled(e) && !at && pos >= 0 && n > 0) {
        const size_t layer_idx = size_t(&b - e->blocks_.data());
        // VMM is used only without graphs; map the rows before their store.
        const size_t extra = e->opt_.graphs ? size_t(2048) : size_t(0);
        const size_t end_map = std::min(size_t(e->opt_.max_context), size_t(pos + n) + extra);
        vmm_ensure_layer_mapped(e, e->bound(), layer_idx, size_t(pos), end_map, e->st_);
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
    // BFLA V2: maintain outward-rounded FP16 [k_min, k_max] boxes over post-RoPE K before
    // rotation/quantization. Skipped during HIP Graph recording (at != nullptr), which causes
    // subsequent prefill checks (idx.indexed < pos + n) to fall back to dense cleanly.
    if (bfla_cfg().enabled && !at) {
        if (auto* set = bfla_find(e)) {
            const size_t il = size_t(&b - e->blocks_.data());
            if (il < set->layers.size()) {
                auto& idx = set->layers[il];
                if (idx.cap_blocks == 0) idx.ensure_capacity(e->opt_.max_context, e->n_kv_);
                if (pos == 0 && idx.indexed > 0) idx.reset();
                else if (pos > 0 && pos < idx.indexed) idx.invalidate_from(int(pos));
                if (pos >= 0 && n > 0 && pos <= int64_t(INT32_MAX) - n) {
                    herd::bfla::update_index_f32(idx, e->k_, int(pos), n, e->n_kv_, e->head_dim_, e->st_);
                } else {
                    idx.reset();
                }
            }
        }
    }
    // HachiWare (B1/B2 fix): any non-graph store at pos == 0 OR overwriting inside a sealed
    // prefix [0, seal_end) or cached obs_q range invalidates metadata without freeing buffers.
    if (hachi_cfg().enabled && !at) {
        if (auto* set = hachi_find(e)) {
            const size_t il = size_t(&b - e->blocks_.data());
            if (il < set->layers.size()) {
                auto& hs = set->layers[il];
                if (pos == 0 || (hs.sealed && pos < hs.seal_end)) hs.reset();
            }
            if (il < set->obs.size()) {
                auto& ho = set->obs[il];
                if (ho.count > 0 && pos > 0 && pos < ho.end_pos) {
                    const bool saw_multiaxis = ho.saw_multiaxis;
                    ho.clear_meta();
                    ho.saw_multiaxis = saw_multiaxis;
                }
            }
        }
    }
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
void attn_rows(Qwen35* e, Block& b, int il, int n) {
    const long long* at = e->at_;
    // Batched decode (--batch > 0) runs dense multi-seq attention. Reset any BFLA/Hachi
    // per-slot state for written sequences so a mixed single/batched lifetime can never
    // reuse stale indices or sealed factors.
    if (bfla_cfg().enabled || hachi_cfg().enabled) {
        if (bfla_trace() && !g_batched_notice_printed.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                "[herd] turboquant-kv: attn_rows (--batch > 0) uses dense batched attention; "
                "resetting stale BFLA/Hachi slot state for written sequences\n");
        }
        const size_t layer_idx = size_t(il);
        for (int i = 0; i < n; ++i) {
            const int seq = e->rows_of_[i].seq;
            const int64_t rpos = e->rows_of_[i].pos;
            if (bfla_cfg().enabled) {
                if (auto* set = bfla_find(e, seq)) {
                    if (layer_idx < set->layers.size()) set->layers[layer_idx].reset();
                }
            }
            if (hachi_cfg().enabled) {
                if (auto* set = hachi_find(e, seq)) {
                    if (layer_idx < set->layers.size()) {
                        auto& hs = set->layers[layer_idx];
                        if (at || rpos == 0 || (hs.sealed && rpos < hs.seal_end)) hs.reset();
                    }
                    if (layer_idx < set->obs.size()) set->obs[layer_idx].clear_meta();
                }
            }
        }
    }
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
    // Every resident layout batches here: each row's caches live in its own sequence buffer,
    // and the SAW-K4V4 row below carries its separate V scale plane and codec.
    if (!q8 && at && n <= RowCaches::kMax && score_need <= score_floats) {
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
                    const size_t extra = e->opt_.graphs ? size_t(512) : size_t(0);
                    const size_t end_map = std::min(size_t(e->opt_.max_context), size_t(rpos + 2) + extra);
                    vmm_ensure_layer_mapped(e, e->rows_of_[r].seq, layer_idx, size_t(rpos), end_map, e->st_);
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
    // The diagnostic Q8 value cache, SAW-K4V4, or more rows than RowCaches holds: a
    // sequence at a time.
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
        const int room = e->room(m);
        e->pos_ = keep;
        herd::turbo3::attend_split_k_decode(e->q_ + i * hq, kc, ks, static_cast<const uint8_t*>(vc),
                                            e->att_ + i * hq, e->head_dim_, e->n_head_, e->n_kv_, r.pos, m, false,
                                            scale, e->st_, q8, e->score_, 0, e->opt_.max_context, ai, room,
                                            is_turbo4(), vs,
                                            is_saw4() ? herd::turbo3::KvCodec::kSaw4K4V
                                                      : herd::turbo3::KvCodec::kTurbo3V);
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
    if (set->layers[layer_idx].sealed) return;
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
    // Engine::graph_room() decrements rec_off_ at the start of run() BEFORE record() checks
    // (rec_off_ > 0), so rec_off_ = 2 skips exactly the first decode step's capture (letting
    // all 10 layers execute eagerly to seal + VMM hole-punch), then restores full HIP Graph
    // capture & replay on the very next decode step!
    if (e->opt_.graphs && (pos + n) >= hachi_cfg().min_seal_keys && e->rec_off_ < 2) {
        e->rec_off_ = 2;
    }
}

// Seal ONCE at the first non-capture decode step where (pos + n) >= min_seal_keys, covering
// the entire prompt [0, pos + n) (including the final prompt token just stored by attn_store).
// Note: when Engine::run_direct() runs (e.g. skipped capture via rec_off_ = 2), recording_ is
// true AND direct_ is true — the stream is NOT capturing, so sealing + VMM hole-punching are
// completely legal, and actual position lives in e->at_[0] (8-byte D2H readout).
void hachi_try_seal_decode(Qwen35* e, Block& b, size_t layer_idx, int64_t pos, int n, float scale) {
    const bool in_capture = e->recording_ && !e->direct_;
    if (!hachi_cfg().enabled || in_capture || e->kv_ring() != 0 || value_q8(e, b)) return;
    auto* set = hachi_find(e);
    if (!set || layer_idx >= set->layers.size()) return;
    auto& hs = set->layers[layer_idx];
    if (hs.sealed) return;
    int64_t actual_pos = pos;
    if (e->recording_ && e->direct_ && e->at_) {
        long long dev_pos = 0;
        ck(cudaMemcpyAsync(&dev_pos, e->at_, sizeof(dev_pos), cudaMemcpyDeviceToHost, cs(e->st_)),
           "herd-hachi direct pos");
        ck(cudaStreamSynchronize(cs(e->st_)), "herd-hachi direct pos sync");
        actual_pos = int64_t(dev_pos);
    }
    const int64_t seal_end = actual_pos + int64_t(n);
    if (seal_end < hachi_cfg().min_seal_keys) return;
    const HachiLayerObs* ho = layer_idx < set->obs.size() ? &set->obs[layer_idx] : nullptr;
    const bool use_cached = (ho && ho->count > 0 && ho->end_pos == actual_pos && ho->d_obs_q != nullptr);
    const float* obs_q_rot = use_cached ? ho->d_obs_q : (n > 0 ? e->q_ : nullptr);
    const int obs_n = use_cached ? ho->count : std::min(n, 16);
    const auto rope = (ho && !ho->saw_multiaxis && e->n_rot_ > 0 &&
                       e->n_rot_ <= e->head_dim_ && (e->n_rot_ % 2 == 0) &&
                       e->theta_scale_ > 0.0f && e->theta_scale_ < 1.0f)
        ? herd::hachi::RoPEParams{e->n_rot_, e->theta_scale_} : herd::hachi::RoPEParams{};
    herd::hachi::seal_layer(hs, b.k_codes, b.k_scales,
                            reinterpret_cast<const uint8_t*>(b.v_codes), b.v_scales,
                            e->head_dim_, e->n_kv_, seal_end, eff_codec(), hachi_cfg(), e->st_,
                            obs_q_rot, obs_n, e->n_head_, scale, rope,
                            use_cached ? int(ho->start_pos) : int(actual_pos));
    if (hs.sealed) {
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
                const size_t punched = lp.punch_hole(0, size_t(hs.seal_end), e->st_);
                // Pre-map post-seal decode tail [seal_end, seal_end + tail_pad) for HIP Graph safety.
                const size_t tail_pad = 4096;
                const size_t tail_end = std::min(size_t(e->opt_.max_context), size_t(hs.seal_end) + tail_pad);
                if (size_t(hs.seal_end) < tail_end) {
                    if (!lp.ensure_mapped(size_t(hs.seal_end), tail_end, e->st_))
                        { std::fprintf(stderr, "turboquant-kv: VmmKvPlane tail pre-map failed\n"); std::abort(); }
                }
                const size_t hachi_bytes = hs.allocated_bytes();
                const long long net_saved =
                    static_cast<long long>(punched) - static_cast<long long>(hachi_bytes);
                if (bfla_trace()) {
                    std::fprintf(stderr,
                        "[herd-hachi] vmm punch layer=%zu range=[0,%lld) punched=%zuB hachi=%zuB net_saved=%lldB mapped_after=%zuB\n",
                        layer_idx, static_cast<long long>(hs.seal_end), punched, hachi_bytes,
                        net_saved, lp.mapped_bytes());
                }
            }
        }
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
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    const size_t layer_idx = size_t(&b - e->blocks_.data());
    // HachiWare: record rolling tail obs_q during prefill (without mutating e->q_); actual
    // sealing is deferred to the first decode step so it covers the full prompt with true
    // prompt-end observation queries.
    if (n >= kStageRows) hachi_record_prefill_obs(e, b, layer_idx, pos, n);
    const size_t score_floats = size_t(e->chunk_) * size_t(e->n_head_) * size_t(e->opt_.max_context);
    const bool q8 = value_q8(e, b);
    const auto codec = is_saw4() ? herd::turbo3::KvCodec::kSaw4K4V : herd::turbo3::KvCodec::kTurbo3V;
    if (n >= kStageRows) {
        if (vmm_engine_enabled(e) && pos > 0) {
            auto* vset = vmm_find(e, e->bound());
            if (!vset || layer_idx >= vset->layers.size() ||
                !vset->layers[layer_idx].is_range_mapped(0, size_t(pos + n))) {
                std::fprintf(stderr, "turboquant-kv: prefill cannot read a punched prefix\n");
                std::abort();
            }
        }
        // A prompt batch, through the FP32 gemm_q8 shape the engine's own own-path uses: the
        // keys are multiplied as codes (no dequantise step, no workspace) and the values as
        // centroids in the rotated basis, with one inverse rotation on the output.
        if (at) throw std::logic_error("turboquant-kv: a recorded prompt batch is not supported");
        if (q8) throw std::logic_error("turboquant-kv: the Q8 value diagnostic cannot run a prompt batch");
        const int hq = e->n_head_ * e->head_dim_;
        const int win = e->mask_ >= 0 ? e->opt_.window : 0;
        auto attend = [&](const float* qptr, float* optr, int64_t sub_pos, int rows,
                          const herd::turbo3::KeySpan* spans, int nspans) {
            herd::turbo3::attend_prefill_turbo3(qptr, b.k_codes, b.k_scales,
                                                reinterpret_cast<const uint8_t*>(b.v_codes), optr,
                                                e->head_dim_, e->n_head_, e->n_kv_, sub_pos, rows, whole,
                                                scale, win, 0, false, e->blas_, e->score_, score_floats,
                                                nullptr, 0, e->st_, is_turbo4(), b.v_scales, codec, spans,
                                                nspans);
        };
        // BFLA V2: strict streaming-causal zero-copy block sparsity. Gated purely by
        // ABSOLUTE position cur >= bcfg.min_keys (rounded up to kQueryAlign), so with
        // protected_tail == 0 every token makes the exact same dense/sparse and span decision
        // regardless of prompt chunking or any appended suffix.
        bool sparse_done = false;
        const auto& bcfg = bfla_cfg();
        const int tail = std::min(n, std::max(bcfg.protected_tail, 0));
        const int n_sparse = n - tail;
        const int64_t sparse_end = pos + n_sparse;
        const int64_t align = herd::bfla::kQueryAlign;
        const int64_t min_keys = std::max<int64_t>(bcfg.min_keys, 0);
        const int64_t aligned_min = ((min_keys + align - 1) / align) * align;
        if (bcfg.enabled && e->mask_ < 0 && !whole && e->kv_ring() == 0 &&
            n_sparse > 0 && sparse_end > aligned_min) {
            if (auto* set = bfla_find(e)) {
                if (layer_idx < set->layers.size() && set->layers[layer_idx].cap_blocks &&
                    set->layers[layer_idx].indexed >= int(pos + n)) {
                    const auto& idx = set->layers[layer_idx];
                    std::vector<herd::bfla::KeySpan> picked;
                    std::vector<herd::turbo3::KeySpan> spans;
                    int64_t cur = pos;
                    bool any_sparse = false;
                    // Prefix below aligned_min is dense.
                    if (cur < aligned_min) {
                        const int pre = int(std::min<int64_t>(sparse_end - cur, aligned_min - cur));
                        attend(e->q_ + size_t(cur - pos) * hq, e->att_ + size_t(cur - pos) * hq,
                               cur, pre, nullptr, 0);
                        cur += pre;
                    }
                    // Unaligned prefix before the next absolute kQueryAlign boundary runs dense.
                    if (cur < sparse_end && (cur % align) != 0) {
                        const int pre = int(std::min<int64_t>(sparse_end - cur, align - (cur % align)));
                        attend(e->q_ + size_t(cur - pos) * hq, e->att_ + size_t(cur - pos) * hq,
                               cur, pre, nullptr, 0);
                        cur += pre;
                    }
                    while (cur < sparse_end) {
                        const int seg = int(std::min<int64_t>(sparse_end - cur, align));
                        const float* q_anchor = e->q_ + size_t(cur - pos) * hq;
                        float* out_seg = e->att_ + size_t(cur - pos) * hq;
                        int kept_blocks = 0, total_blocks = 0;
                        picked.clear();
                        const int64_t q_start = std::max(pos, cur - 3);
                        const float* q_window = e->q_ + size_t(q_start - pos) * hq;
                        if (herd::bfla::plan_prefill_spans_f32(idx, bcfg, q_window,
                                                               int(q_start), int(cur), int(cur + seg),
                                                               e->n_head_, e->n_kv_, e->head_dim_,
                                                               picked, &kept_blocks, &total_blocks,
                                                               e->st_) &&
                            !picked.empty()) {
                            spans.clear();
                            spans.reserve(picked.size());
                            std::size_t kept_rows = 0;
                            for (const auto& s : picked) {
                                spans.push_back(herd::turbo3::KeySpan{s.k0, s.m});
                                kept_rows += std::size_t(s.m);
                            }
                            attend(q_anchor, out_seg, cur, seg, spans.data(), int(spans.size()));
                            any_sparse = true;
                            const int vis_rows = int(cur + seg);
                            const std::uint64_t hits = g_bfla_hits.fetch_add(1) + 1;
                            g_bfla_kept.fetch_add(kept_rows);
                            g_bfla_vis.fetch_add(std::uint64_t(vis_rows));
                            if (bfla_trace() && (hits <= 5 || hits % 100 == 0))
                                std::fprintf(stderr,
                                    "[herd-bfla] sparse hit #%llu: layer=%zu anchor=%lld seg=%d spans=%zu kept=%zu/%d (%d/%d blks, %.1f%%)\n",
                                    static_cast<unsigned long long>(hits), layer_idx,
                                    static_cast<long long>(cur), seg, picked.size(), kept_rows, vis_rows,
                                    kept_blocks, total_blocks,
                                    vis_rows ? 100.0 * double(kept_rows) / double(vis_rows) : 0.0);
                        } else {
                            attend(q_anchor, out_seg, cur, seg, nullptr, 0);
                        }
                        cur += seg;
                    }
                    if (tail > 0)
                        attend(e->q_ + size_t(n_sparse) * hq,
                               e->att_ + size_t(n_sparse) * hq, sparse_end, tail,
                               nullptr, 0);
                    sparse_done = true;
                    if (!any_sparse) {
                        const std::uint64_t fb = g_bfla_fallbacks.fetch_add(1) + 1;
                        if (bfla_trace() && fb <= 3)
                            std::fprintf(stderr,
                                "[herd-bfla] dense fallback #%llu: layer=%zu pos=%lld n=%d (planner declined)\n",
                                static_cast<unsigned long long>(fb), layer_idx,
                                static_cast<long long>(pos), n);
                    }
                }
            }
        }
        if (bcfg.enabled && e->mask_ < 0 && !whole && e->kv_ring() == 0 && !sparse_done &&
            n_sparse > 0 && sparse_end > aligned_min) {
            const std::uint64_t fb = g_bfla_fallbacks.fetch_add(1) + 1;
            if (bfla_trace() && fb <= 3)
                std::fprintf(stderr,
                    "[herd-bfla] dense fallback #%llu: layer=%d pos=%lld n=%d sparse_end=%lld (index not ready)\n",
                    static_cast<unsigned long long>(fb), il, static_cast<long long>(pos), n,
                    static_cast<long long>(sparse_end));
        }
        if (!sparse_done) attend(e->q_, e->att_, pos, n, nullptr, 0);
    } else {
        // The keys of a 4-bit cache live in the encoder's 128-pt Rademacher WHT rotated
        // basis, so the query enters that basis before meeting them; T is orthogonal, so no
        // key is inverse-rotated. Both Turbo4K3V and SAW v2 use this exact 128-pt frame.
        if (is_saw4())
            herd::saw4::rotate_query_h128(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        else if (is_turbo4())
            herd::turbo4::rotate_query(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        // HachiWare: seal ONCE at the true prompt-end boundary (seal_end = pos) using the
        // cached prefill-end rotated obs_q (or rotated e->q_ fallback), then immediately
        // attend via sealed SCB/EB + exact sink/tail merged online softmax.
        bool hachi_done = false;
        if (hachi_cfg().enabled && !q8 && e->kv_ring() == 0) {
            hachi_try_seal_decode(e, b, layer_idx, pos, n, scale);
            if (auto* set = hachi_find(e)) {
                if (layer_idx < set->layers.size()) {
                    auto& hs = set->layers[layer_idx];
                    if (hs.sealed &&
                        herd::hachi::decode_layer(hs, e->q_, b.k_codes, b.k_scales,
                                                  reinterpret_cast<const uint8_t*>(b.v_codes), b.v_scales,
                                                  e->att_, e->head_dim_, e->n_head_, e->n_kv_, pos, n, whole, scale,
                                                  at, at ? e->room(n) : 0, eff_codec(), e->st_, sealed_rope(hs))) {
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
    if (vmm_engine_enabled(e)) {
        auto* vset = vmm_find(e, e->bound());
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
        copy(b.k_codes,k); copy(b.k_scales,ks); copy(b.v_codes,v); copy(b.v_scales,vs);
    }
}
void load_extra(Qwen35*,const uint8_t*,int64_t) { /* resident cache: nothing to stage */ }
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
    if (vmm_engine_enabled(e) && n > 0) {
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
    // A restored cache is different history: invalidate every BFLA index and HachiWare seal
    // via reset() (preserving HachiWare device buffers for HIP Graph safety).
    if (bfla_cfg().enabled) {
        if (auto* set = bfla_find(e)) for (auto& idx : set->layers) idx.reset();
    }
    if (hachi_cfg().enabled) {
        if (auto* set = hachi_find(e)) hachi_reset_slot(*set);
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
    int count = int(std::size(entries));
    // copy_seq is not part of the core seam set: it is only useful to keep the BFLA index
    // honest, so it installs solely when BFLA is on (the off path keeps exactly 11 seams).
    if (bfla_cfg().enabled || hachi_cfg().enabled) {
        void* target = herd::resolve("_ZN6strata4poly6Engine8copy_seqEii");
        if (!target) {
            std::fprintf(stderr, "turboquant-kv: required symbol copy_seq not found (strata-poly required)\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.copy_seq", target,
                            herd::raw(&copy_seq_turbo), &original_copy_seq, nullptr);
        ++count;
    }
    if (hachi_cfg().enabled) {
        void* head_key = herd::resolve("_ZNK6strata4poly6Qwen358head_keyEii");
        if (!head_key) {
            std::fprintf(stderr, "turboquant-kv: required symbol Qwen35::head_key not found\n");
            std::abort();
        }
        (void)herd::add_for("turboquant-kv", "turboquant-kv.head_key", head_key,
                            herd::raw(&head_key_turbo), reinterpret_cast<void**>(&original_head_key), nullptr);
        ++count;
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
    // SAW-K4V4 and the Q8 value diagnostic are mutually exclusive: the diagnostic
    // rewrites the V plane in a layout SAW does not share.
    if (tq_kv() == TqKv::kSaw4K4V && diag_q8()) {
        std::fprintf(stderr, "[herd] turboquant-kv: HERD_TQ_KV=saw4k4v is incompatible with HERD_TURBOQUANT_DIAG_Q8=1\n");
        std::abort();
    }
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
