#pragma once

#include <cstddef>
#include <stdexcept>

#include <herd/patch.hpp>
#include "qwen35.hpp"

namespace herd::qwen35_cache {

using strata::poly::Qwen35;
using Allocate = void (*)(Qwen35*);
using WorkspaceFloats = std::size_t (*)(const Qwen35&);

inline constexpr char kAllocSymbol[] = "_ZN6strata4poly6Qwen3512alloc_cachesEv";
inline Allocate native_kv = nullptr;
inline Allocate compressed_kv = nullptr;
inline void* original = nullptr;
inline WorkspaceFloats recurrent_workspace_floats = nullptr;

inline std::size_t native_gdn_floats(const Qwen35& e) {
    return std::size_t(e.v_heads_) * e.s_dim_ * e.s_dim_;
}

// Engine::alloc sizes every sequence and its snapshots using recurrent_floats().
// Bind from that same size on initial allocation and on every take_bound(),
// before either KV allocator or any extension callback can observe a block.
inline void bind_recurrent(Qwen35& e) {
    const std::size_t conv = std::size_t(3) * e.conv_dim_;
    const std::size_t stride = e.n_gdn_ ? e.rec_n_ / e.n_gdn_ : 0;
    if (e.n_gdn_ && (stride <= conv || e.rec_n_ % e.n_gdn_))
        throw std::logic_error("Qwen35: inconsistent recurrent state stride");
    std::size_t offset = 0;
    for (int il = 0; il < int(e.blocks_.size()); ++il) {
        auto& b = e.blocks_[il];
        if (!b.gdn) continue;
        if (!e.runs(il)) {
            b.past = b.s = nullptr;
            continue;
        }
        if (!stride || stride > e.rec_n_ - offset)
            throw std::logic_error("Qwen35: recurrent layer exceeds its sequence allocation");
        b.past = e.state_ + offset;
        b.s = b.past + conv;
        offset += stride;
    }
    if (offset != e.rec_n_)
        throw std::logic_error("Qwen35: recurrent layers do not fill their sequence allocation");
}

inline void allocate(Qwen35* e) {
    if (compressed_kv || e->n_gdn_) {
        bind_recurrent(*e);
        (compressed_kv ? compressed_kv : native_kv)(e);
    } else {
        reinterpret_cast<Allocate>(original)(e);
    }
}

// Both optional modules register a KV policy here; the first registers the
// one Dobby hook. Compressed KV takes precedence regardless of module order.
inline int register_allocator(const char* module, const char* name, Allocate kv, bool compressed) {
    (compressed ? compressed_kv : native_kv) = kv;
    if (compressed_kv && native_kv) return 0;
    void* target = herd::resolve(kAllocSymbol);
    if (!target) throw std::runtime_error("Qwen35: required alloc_caches symbol not found");
    (void)herd::add_for(module, name, target, herd::raw(&allocate), &original, nullptr);
    return 1;
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
inline float* allocate_scores(Qwen35& e, std::size_t floats) {
    const std::size_t scratch = recurrent_workspace_floats ? recurrent_workspace_floats(e) : 0;
    return static_cast<float*>(e.dmalloc((scratch + floats) * sizeof(float), "the attention's scores")) + scratch;
}
#endif

}  // namespace herd::qwen35_cache
