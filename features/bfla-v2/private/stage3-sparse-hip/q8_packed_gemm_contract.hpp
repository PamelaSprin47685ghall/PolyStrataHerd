#pragma once

#include "q8_sparse_tile.hpp"
#include <cstddef>
#include <limits>

namespace herd::bfla_v2::stage3::packed_gemm {
// One fixed 128-query layout; membership deliberately unchanged.
using hip_sparse_witness::tile_rows;
using hip_sparse_witness::tile_begin;
using hip_sparse_witness::tile_end;
constexpr std::size_t per=q_heads/kv_heads, cols=tile_rows*per, kv_width=kv_heads*width;
constexpr unsigned half_max=65504;
struct Plan {
    std::array<Index,tile_end> absolute{};
    std::array<Index,tile_rows> causal_exclusive{};
    std::size_t packed_rows=0;
    std::size_t kv_read_bytes=0, kv_half_write_bytes=0, grouped_q_half_bytes=0;
    std::size_t score_bytes=0, weight_half_bytes=0, projected_f32_bytes=0;
    std::size_t gemm_fmas_each=0, masked_score_cells=0, active_score_cells=0;
};
constexpr Plan make_plan(bool missing) {
    using namespace hip_sparse_witness;
    Plan out{};
    for (Index r=0;r<tile_end;++r)
        if (!missing || r<128 || r>=256) out.absolute[out.packed_rows++]=r;
    for (Index t=0;t<tile_rows;++t) {
        out.causal_exclusive[t]=tile_begin+t+1;
        out.active_score_cells+=(out.causal_exclusive[t]-(missing?128:0))*q_heads;
    }
    out.kv_read_bytes=out.packed_rows*2*(code_stride+sizeof(std::uint16_t)*scale_stride);
    out.kv_half_write_bytes=out.packed_rows*2*kv_width*sizeof(std::uint16_t);
    out.grouped_q_half_bytes=tile_rows*q_heads*width*sizeof(std::uint16_t);
    out.score_bytes=out.packed_rows*tile_rows*q_heads*sizeof(float);
    out.weight_half_bytes=out.packed_rows*tile_rows*q_heads*sizeof(std::uint16_t);
    out.projected_f32_bytes=tile_rows*q_heads*width*sizeof(float);
    out.gemm_fmas_each=out.packed_rows*cols*width*kv_heads;
    out.masked_score_cells=out.packed_rows*tile_rows*q_heads-out.active_score_cells;
    return out;
}
constexpr bool verify_plan(const Plan& p,bool missing) {
    using namespace hip_sparse_witness;
    const auto spans=fixed_tile_membership(missing);
    if (p.packed_rows!=(missing?384u:512u)) return false;
    std::size_t active=0;
    for (Index t=0;t<tile_rows;++t) {
        if (p.causal_exclusive[t]!=tile_begin+t+1) return false;
        Index packed=0;
        for (Index i=0;i<(missing?3u:4u);++i) {
            const auto b=spans[t*4+i];
            for (Index r=b.first;r<b.exclusive;++r) {
                if (packed>=p.packed_rows || p.absolute[packed++]!=r) return false;
            }
        }
        if (packed<p.packed_rows && p.absolute[packed]<p.causal_exclusive[t]) return false;
        active+=packed*q_heads;
    }
    return active==p.active_score_cells;
}
// Before FP16 conversion, require x finite and |x|<=65504. This is
// exact here: finite half scales times signed Q8 decode fit in FP32.
inline float checked_q8_half_input(std::int8_t code,std::uint16_t half_scale) {
    if (code==-128) throw std::invalid_argument("invalid packed Q8 code");
    const double v=code*scale_value(half_scale);
    if (std::abs(v)>half_max) throw std::overflow_error("Q8 dequant would overflow FP16");
    return static_cast<float>(v);
}
inline bool can_round_half(float x) { return std::isfinite(x) && std::abs(x)<=half_max; }

// Unscaled FP32 accumulation must also fit before multiplication by 1/16.
static_assert(double(width)*half_max*half_max<std::numeric_limits<float>::max());
static_assert(double(tile_end)*half_max<std::numeric_limits<float>::max());
constexpr auto full=make_plan(false), kept=make_plan(true);
static_assert(full.packed_rows==512 && kept.packed_rows==384 && cols==1024 && kv_width==512);
static_assert(full.kv_read_bytes==557056 && kept.kv_read_bytes==417792);
static_assert(full.gemm_fmas_each==268435456 && kept.gemm_fmas_each==201326592);
static_assert(full.masked_score_cells==130048 && kept.masked_score_cells==130048);
}
