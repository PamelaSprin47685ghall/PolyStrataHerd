#pragma once

#include "q57_factor_contraction.hpp"
#include <cstdint>

namespace herd::hachiware::sage::q57_contract {

struct RankOnePacket {
    float query[width],self_key[width],self_value[width];
    double key_coefficient[rows],value_coefficient[rows];
    double key_basis[width],value_basis[width];
    TokenId positions[rows];
    std::uint32_t rotary_dimensions;
    float theta_scale;
};
static_assert(sizeof(RankOnePacket)==7336);

// Pure packer; custody, epoch and chronology must be checked by the
// calling Q57NextRead, not inferred from these payload fields.
inline std::optional<RankOnePacket> packet(const FactorPair& factor,
        const std::array<TokenId,rows>& positions,int rotary_dimensions,float theta_scale,
        const FloatHead& query,const FloatHead& self_key,const FloatHead& self_value) noexcept {
    if(factor.channels_per_head!=width || !good_factor(factor.keys) || !good_factor(factor.values) ||
       rotary_dimensions<2 || rotary_dimensions%2 || rotary_dimensions>int(width) ||
       !std::isfinite(theta_scale) || theta_scale<=0.f || theta_scale>1.f)
        return std::nullopt;
    for(std::size_t i=0;i<rows;++i) if(positions[i]!=49+i) return std::nullopt;
    const auto finite=[](const auto& xs){
        return std::all_of(xs.begin(),xs.end(),[](float x){return std::isfinite(x);});
    };
    if(!finite(query) || !finite(self_key) || !finite(self_value)) return std::nullopt;
    RankOnePacket out{};
    out.rotary_dimensions=static_cast<std::uint32_t>(rotary_dimensions);
    out.theta_scale=theta_scale;
    std::copy_n(query.begin(),width,out.query);
    std::copy_n(self_key.begin(),width,out.self_key);
    std::copy_n(self_value.begin(),width,out.self_value);
    std::copy_n(positions.begin(),rows,out.positions);
    std::copy_n(factor.keys.a.elements.begin(),rows,out.key_coefficient);
    std::copy_n(factor.values.a.elements.begin(),rows,out.value_coefficient);
    std::copy_n(factor.keys.b.elements.begin(),width,out.key_basis);
    std::copy_n(factor.values.b.elements.begin(),width,out.value_basis);
    return out;
}

} // namespace herd::hachiware::sage::q57_contract
