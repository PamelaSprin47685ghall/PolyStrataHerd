#pragma once

// TODO(SAW-K4V4): Implement real H16/G256 K4+V4 store and attention, then use
// this layout in the one native owner. Reject restore before copying bytes
// unless the saved codec identity matches; do not expose a selector until the
// ordinary engine's ON/OFF and restore/append behavior are verified.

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
    saw_h16_g256_k4v4_f16_v1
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
    case Format::saw_h16_g256_k4v4_f16_v1:
        if (kv_heads!=2) return std::nullopt;
        // K and V each have two independent H16/G256 physical rows per token.
        return Layout{f,{128*h,2*h,128*h,2*h},false};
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
