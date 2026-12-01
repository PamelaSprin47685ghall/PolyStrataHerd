#pragma once

#include "hachiware/reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace herd::hachiware::sage::q57_contract {

inline constexpr std::size_t width=256, rows=8, rank=1;
using FloatHead=std::array<float,width>;
using Output=std::array<long double,width>;

inline bool good_factor(const Factor& f) noexcept {
    const auto finite=[](const auto& xs) {
        return std::all_of(xs.begin(),xs.end(),[](double x){return std::isfinite(x);});
    };
    return f.a.rows==rows && f.a.cols==rank && f.a.elements.size()==rows*rank &&
           f.b.rows==rank && f.b.cols==width && f.b.elements.size()==rank*width &&
           finite(f.a.elements) && finite(f.b.elements);
}

// Pure arithmetic witness. It does not admit canonical source metadata or
// authorize retaining any state. The eventual provider must bind the exact
// fitted factors to the prior committed epoch and carry the independent live
// q57 self/owner/lease evidence from Q57NextRead.
inline std::optional<Output> contract(const FactorPair& factor,
        const std::array<TokenId,rows>& positions,int rotary_dimensions,float theta_scale,
        const FloatHead& query,const FloatHead& self_key,const FloatHead& self_value) noexcept {
    if(factor.channels_per_head!=width || !good_factor(factor.keys) || !good_factor(factor.values) ||
       rotary_dimensions<2 || rotary_dimensions%2 || rotary_dimensions>int(width) ||
       !std::isfinite(theta_scale) || theta_scale<=0.f || theta_scale>1.f)
        return std::nullopt;
    for(std::size_t i=0;i<rows;++i) if(positions[i]!=49+i) return std::nullopt;
    std::array<long double,width/2> cc{}, ss{}, inverse_step{};
    long double tail=0,self_score=0;
    const auto half=std::size_t(rotary_dimensions)/2;
    const auto& key=factor.keys.b.elements;
    for(std::size_t c=0;c<width;++c) {
        if(!std::isfinite(query[c]) || !std::isfinite(self_key[c]) ||
           !std::isfinite(self_value[c])) return std::nullopt;
        self_score+=static_cast<long double>(query[c])*self_key[c];
        if(c>=2*half) tail+=static_cast<long double>(query[c])*key[c];
    }
    for(std::size_t j=0;j<half;++j) {
        const long double q0=query[j], q1=query[j+half], k0=key[j], k1=key[j+half];
        cc[j]=q0*k0+q1*k1;
        ss[j]=q1*k0-q0*k1;
        inverse_step[j]=std::pow(static_cast<long double>(theta_scale),static_cast<long double>(j));
    }
    std::array<long double,rows+1> weights{};
    for(std::size_t i=0;i<rows;++i) {
        long double w=tail;
        for(std::size_t j=0;j<half;++j) {
            const auto angle=positions[i]*inverse_step[j];
            w+=std::cos(angle)*cc[j]+std::sin(angle)*ss[j];
        }
        weights[i]=factor.keys.a.elements[i]*w/16;
    }
    weights[rows]=self_score/16;
    if(!std::all_of(weights.begin(),weights.end(),[](auto x){return std::isfinite(x);}))
        return std::nullopt;
    const auto top=*std::max_element(weights.begin(),weights.end());
    long double mass=0, beta=0;
    for(auto& w:weights) {w=std::exp(w-top); mass+=w;}
    if(!std::isfinite(mass) || mass<=0) return std::nullopt;
    for(std::size_t i=0;i<rows;++i) beta+=weights[i]*factor.values.a.elements[i];
    beta/=mass;
    const long double self=weights[rows]/mass;
    Output out{};
    for(std::size_t c=0;c<width;++c) {
        out[c]=beta*factor.values.b.elements[c]+self*self_value[c];
        if(!std::isfinite(out[c])) return std::nullopt;
    }
    return out;
}

} // namespace herd::hachiware::sage::q57_contract
