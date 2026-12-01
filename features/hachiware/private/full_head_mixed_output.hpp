#pragma once
#include "full_head_row_gram.hpp"
#include <optional>

namespace herd::hachiware::sage::row_gram {

struct MixedInput {
    std::array<TokenId,max_rows> positions;
    std::array<double,max_rows> scores; // unscaled, post-rotation
    Matrix values;
};
struct MixedDifference {
    long double observed_weight_tv{}, max_abs{}, l2{};
    std::optional<std::size_t> first_max_channel;
};

// Diagnostic of observed CPU mixed outputs, not a numeric certificate or
// evidence of packed/native parity. Caller independently binds captured
// arrays to the same query, layer/head/rotary policy, and actual causal mask.
inline std::optional<MixedDifference> compare_mixed_head(const MixedInput& native,
        const MixedInput& fit, std::size_t n, TokenId query, double common_scale) {
    if (!n || n>max_rows || !std::isfinite(common_scale) || common_scale<=0) return std::nullopt;
    for(std::size_t i=0;i<n;++i)
        if(native.positions[i]!=fit.positions[i] || native.positions[i]>query ||
           (i && native.positions[i-1]>=native.positions[i])) return std::nullopt;
    const auto weights=[&](const auto& scores)->std::optional<std::array<long double,max_rows>> {
        for(std::size_t i=0;i<n;++i) if(!std::isfinite(scores[i])) return std::nullopt;
        const long double center=*std::max_element(scores.begin(),scores.begin()+n);
        std::array<long double,max_rows> result{};
        long double sum=0;
        for(std::size_t i=0;i<n;++i) {
            const auto shifted=(static_cast<long double>(scores[i])-center)*common_scale;
            if(!std::isfinite(shifted)) return std::nullopt;
            result[i]=std::exp(shifted);
            sum+=result[i];
        }
        for(std::size_t i=0;i<n;++i) result[i]/=sum; // centered maximum contributes 1
        return result;
    };
    const auto a=weights(native.scores), b=weights(fit.scores);
    if(!a || !b) return std::nullopt;
    MixedDifference out;
    for(std::size_t i=0;i<n;++i) out.observed_weight_tv+=std::abs((*a)[i]-(*b)[i])/2;
    for(std::size_t c=0;c<width;++c) {
        long double x=0,y=0;
        for(std::size_t i=0;i<n;++i) {
            const auto orig=native.values[i*width+c], reduced=fit.values[i*width+c];
            if(!std::isfinite(orig) || !std::isfinite(reduced)) return std::nullopt;
            x+=(*a)[i]*orig;
            y+=(*b)[i]*reduced;
        }
        const auto delta=std::abs(x-y);
        if(!std::isfinite(delta)) return std::nullopt;
        if(delta>out.max_abs) {
            out.max_abs=delta;
            out.first_max_channel=c;
        }
        out.l2=std::hypot(out.l2,delta);
    }
    if(!std::isfinite(out.l2)) return std::nullopt;
    return out;
}

} // namespace herd::hachiware::sage::row_gram
