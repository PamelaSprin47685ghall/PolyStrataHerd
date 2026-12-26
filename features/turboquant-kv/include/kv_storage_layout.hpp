#pragma once

// SAW-K4V4 v2 (H128 Rademacher WHT / G128, 528 B/layer/token) is implemented in
// this owner: K and V each keep a packed 4-bit code plane plus a separate FP16
// scale plane (2 scales per 256-dim physical head, one per 128-dim half-head),
// and BOTH K and V rotate into the exact Turbo 128-pt Rademacher WHT frame
// T_fwd = (1/sqrt(128)) * D_s2 * H128 * D_s1. A restore validates every host
// plane (all positive, finite FP16 half-head scales; no reserved nibble 0x8)
// before a single byte is copied, and the unique 528 B row width is the layout
// identity (distinct from 1088/744/464/520), so a blob of another layout can
// never be restored here.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace herd::turbo_kv {

// Storage identity is immutable for the owner's lifetime. An equal total
// row width in another layout is not a compatible format.
enum class Format : unsigned {
    q8k_turbo3v_v1,
    turbo4k_turbo3v_v1,
    q8k_q8v_diagnostic,
    turbo4k_q8v_diagnostic,
    saw_h128_g128_k4v4_f16_v2,
    saw_h128_k6v2_asym_g32_v1
};
struct Planes {
    std::size_t key_codes;   // includes scales when the key codec interleaves
    std::size_t key_scales;
    std::size_t value_codes; // includes scales when the value codec interleaves
    std::size_t value_scales;

    constexpr std::size_t key_bytes() const noexcept { return key_codes+key_scales; }
    constexpr std::size_t value_bytes() const noexcept { return value_codes+value_scales; }
    constexpr std::size_t row_bytes() const noexcept { return key_bytes()+value_bytes(); }
};
struct Layout {
    Format format;
    Planes planes;
    bool native_saved; // upstream envelope, not a typed/versioned SAW archive
};
constexpr std::optional<Layout> describe(Format f,int kv_heads,int dim) noexcept {
    if (dim!=256 || kv_heads<=0 || static_cast<std::size_t>(kv_heads)>
        std::numeric_limits<std::size_t>::max()/1024) return std::nullopt;
    const auto h=static_cast<std::size_t>(kv_heads);
    switch (f) {
    case Format::q8k_turbo3v_v1: return Layout{f,{256*h,16*h,100*h,0},true};
    case Format::turbo4k_turbo3v_v1: return Layout{f,{132*h,0,100*h,0},true};
    case Format::q8k_q8v_diagnostic: return Layout{f,{256*h,16*h,272*h,0},false};
    case Format::turbo4k_q8v_diagnostic: return Layout{f,{132*h,0,272*h,0},false};
    case Format::saw_h128_g128_k4v4_f16_v2:
        if (kv_heads!=2) return std::nullopt;
        // K and V each have two 128-dim half-head FP16 scales (4 B/head) and
        // 128 B of packed 4-bit codes per physical head -> 528 B/layer/token.
        return Layout{f,{128*h,4*h,128*h,4*h},true};
    case Format::saw_h128_k6v2_asym_g32_v1:
        // Independent K6V2 plane: per 128-dim half-head = 98 B (96B K6 + 2B fp16 scale)
        // + 48 B (32B V2 + 16B for 4x g32 lo/scale fp16 pairs) = 146 B/half-head,
        // 292 B/physical head (584 B/layer/token at kv_heads=2).
        return Layout{f,{192*h,4*h,64*h,32*h},false};
    }
    return std::nullopt;
}

struct Rows {
    std::size_t archive_plane_bytes;
    std::size_t archive_offset;
    std::size_t device_offset;
    std::size_t copy_bytes;
};
// Plans one plane of the original native state at a checked offset. Negative
// or wrapping ranges are rejected before Engine::cover or any device write.
// Bounds of the source buffer itself are established by the native caller.
constexpr bool row_slice(std::int64_t context,std::int64_t from,std::int64_t count,
                         std::int64_t first,std::int64_t n,std::size_t width,Rows& out) noexcept {
    if (context<0 || from<0 || count<0 || first<from || n<0 || from>context ||
        count>context-from || first-from>count || n>count-(first-from) ||
        (width && static_cast<std::uint64_t>(context)>std::numeric_limits<std::size_t>::max()/width))
        return false;
    out={static_cast<std::size_t>(count)*width,static_cast<std::size_t>(first-from)*width,
         static_cast<std::size_t>(first)*width,static_cast<std::size_t>(n)*width};
    return true;
}
} // namespace herd::turbo_kv
