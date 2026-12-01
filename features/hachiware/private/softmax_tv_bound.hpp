#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace herd::hachiware::sage {

struct CoordinateRow {
    std::uint64_t position;
    double unscaled_score;
    double value; // one V coordinate before attention mixing
};
struct CoordinateView {
    const CoordinateRow* rows;
    std::size_t count;
};
struct CoordinateBound {
    long double tv;
    long double max_value_error;
    long double attention_error;
};

// Numeric diagnostic only. The caller must have independently bound both
// inputs to their actual committed sources and query. This function checks
// identical ordered causal support, exact common scale and finite inputs;
// it is not an identity/authentication API or a production error gate.
inline std::optional<CoordinateBound> softmax_tv_coordinate_bound(
        CoordinateView native, CoordinateView rebuilt, std::uint64_t query_position,
        double native_scale, double rebuilt_scale) noexcept {
    if (!native.rows || !rebuilt.rows || !native.count || native.count!=rebuilt.count ||
        !std::isfinite(native_scale) || native_scale<=0 || native_scale!=rebuilt_scale)
        return std::nullopt;
    long double min4=0, max4=0, lo_v=0, hi_v=0, max_e=0;
    const auto scale=static_cast<long double>(native_scale);
    const auto gap4=[](long double x,long double zero) -> std::optional<long double> {
        const auto diff=x-zero;
        const auto quarter=std::isfinite(diff) ? diff/4 : x/4-zero/4;
        if (!std::isfinite(quarter) || (x!=zero && quarter==0)) return std::nullopt;
        return quarter;
    };
    for (std::size_t i=0;i<native.count;++i) {
        const auto& a=native.rows[i];
        const auto& b=rebuilt.rows[i];
        if (a.position!=b.position || a.position>query_position ||
            (i && native.rows[i-1].position>=a.position) ||
            !std::isfinite(a.unscaled_score) || !std::isfinite(b.unscaled_score) ||
            !std::isfinite(a.value) || !std::isfinite(b.value)) return std::nullopt;
        // Center each score vector independently before taking the
        // shift. Raw deltas could lose a small true oscillation behind
        // a huge constant translation of one whole arm.
        const auto ga=gap4(a.unscaled_score,native.rows[0].unscaled_score);
        const auto gb=gap4(b.unscaled_score,rebuilt.rows[0].unscaled_score);
        if (!ga || !gb) return std::nullopt;
        const auto delta4=scale*(*gb-*ga);
        if (*ga!=*gb && delta4==0) return std::nullopt;
        const auto value=static_cast<long double>(a.value);
        const auto err=std::abs(static_cast<long double>(b.value)-value);
        if (!std::isfinite(delta4) || !std::isfinite(err)) return std::nullopt;
        if (i==0) {min4=max4=delta4; lo_v=hi_v=value;}
        min4=std::min(min4,delta4);
        max4=std::max(max4,delta4);
        lo_v=std::min(lo_v,value);
        hi_v=std::max(hi_v,value);
        max_e=std::max(max_e,err);
    }
    const auto oscillation4=max4-min4;
    if (!std::isfinite(oscillation4)) return std::nullopt;
    const auto tv=std::tanh(oscillation4);
    const auto spread=tv==0 ? 0.L : hi_v-lo_v;
    // If the range subtraction overflows, multiplication first may fit.
    const auto mixing=std::isfinite(spread) ? spread*tv : hi_v*tv-lo_v*tv;
    const auto attention=max_e+mixing;
    if (!std::isfinite(attention) || (hi_v!=lo_v && tv>0 && mixing==0))
        return std::nullopt;
    return CoordinateBound{tv,max_e,attention};
}
} // namespace herd::hachiware::sage
