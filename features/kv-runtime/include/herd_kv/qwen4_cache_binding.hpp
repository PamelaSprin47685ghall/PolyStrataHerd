#pragma once

#include <cstddef>
#include <stdexcept>

#include <herd/patch.hpp>
#include "qwen4.hpp"

namespace herd::qwen4_cache {
using strata::poly::Qwen4;
using Allocate = void (*)(Qwen4*);

inline constexpr char kAllocSymbol[] = "_ZN6strata4poly5Qwen412alloc_cachesEv";
inline Allocate compressed = nullptr;
inline void* original = nullptr;

// Engine sizes each slot and its snapshots through the (possibly LeapQuant)
// recurrent_floats seam. PLE takes its native share before dividing the rest.
inline void bind_recurrent(Qwen4& e) {
    const size_t ple = e.has_ple_ && e.runs(e.ple_layer_) ? size_t(e.ple_hist_len_) * e.hc_dim_ : 0;
    const size_t conv = size_t(3) * e.conv_dim_;
    if (ple > e.rec_n_ || (e.n_gdn_ && (e.rec_n_ - ple) % e.n_gdn_))
        throw std::logic_error("Qwen4: inconsistent recurrent state allocation");
    const size_t stride = e.n_gdn_ ? (e.rec_n_ - ple) / e.n_gdn_ : 0;
    size_t off = 0;
    for (int il = 0; il < int(e.blocks_.size()); ++il) {
        if (!e.runs(il)) continue;
        auto& b = e.blocks_[il];
        if (b.has_ple) { b.ple_hist = e.state_ + off; off += ple; }
        if (b.gdn) {
            if (stride <= conv || off > e.rec_n_ || stride > e.rec_n_ - off)
                throw std::logic_error("Qwen4: recurrent layer exceeds its sequence allocation");
            b.past = e.state_ + off;
            b.s = b.past + conv;
            off += stride;
        }
    }
    if (off != e.rec_n_) throw std::logic_error("Qwen4: recurrent layers do not fill their sequence allocation");
}

inline void allocate(Qwen4* e) {
    if (compressed) compressed(e);
    else {
        reinterpret_cast<Allocate>(original)(e);
        bind_recurrent(*e);
    }
}

// Either module can own the one trampoline, independent of registration order.
// A compressed callback may delegate to the native allocator before binding.
inline int register_allocator(const char* module, Allocate kv = nullptr) {
    if (kv) compressed = kv;
    if (herd::find(kAllocSymbol)) return 0;
    void* target = herd::resolve(kAllocSymbol);
    if (!target) throw std::runtime_error("Qwen4: required alloc_caches symbol not found");
    if (!herd::add_for(module, kAllocSymbol, target, herd::raw(&allocate), &original, nullptr))
        throw std::runtime_error("Qwen4: alloc_caches registration failed");
    return 1;
}
} // namespace herd::qwen4_cache
