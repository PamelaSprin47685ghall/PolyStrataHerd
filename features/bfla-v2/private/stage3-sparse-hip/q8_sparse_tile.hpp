#pragma once
#include "bfla_v2/stage3_q8_full.hpp"
namespace herd::bfla_v2::stage3::hip_sparse_witness {
constexpr Index tile_rows=128, tile_begin=384, tile_end=512;
using TileMembership=std::array<stage2::Occupancy,tile_rows*4>;
inline constexpr TileMembership fixed_tile_membership(bool missing) {
    TileMembership out{};
    for (Index t=0;t<tile_rows;++t) {
        unsigned dest=0;
        for (Index b=0;b<4;++b) {
            if (missing && b==1) continue; // fixed diagnostic, not a tuned policy
            out[t*4+dest++]={b,b*128,b==3?tile_begin+t+1:(b+1)*128};
        }
    }
    return out;
}
struct TileFootprint {
    Index query_row_pairs=0, unique_physical_rows=0;
    Index physical_kv_bytes=0, logical_code_loads=0, logical_scale_loads=0;
};
inline constexpr TileFootprint exact_tile_footprint(bool missing) {
    auto spans=fixed_tile_membership(missing);
    std::array<bool,tile_end> seen{};
    TileFootprint result;
    for (Index t=0;t<tile_rows;++t)
        for (unsigned i=0;i<(missing?3u:4u);++i) {
            auto b=spans[t*4+i];
            result.query_row_pairs+=b.exclusive-b.first;
            for (Index r=b.first;r<b.exclusive;++r) seen[r]=true;
        }
    for (auto present:seen) result.unique_physical_rows+=present;
    result.physical_kv_bytes=result.unique_physical_rows*2*(code_stride+scale_stride*sizeof(std::uint16_t));
    // Each component reads one code and its group scale per thread for K and V.
    result.logical_code_loads=result.logical_scale_loads=result.query_row_pairs*2*q_heads*width;
    return result;
}
}
