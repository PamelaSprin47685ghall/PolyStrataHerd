#pragma once
#include "q57_next_read.hpp"

namespace herd::hachiware::sage {

struct Q57SameSupport final {
    std::array<long double,channels> exact_retained_with_self{};
    std::array<long double,channels> factorized_retained_with_self{};
};

// Host-only independent comparison. Both arms use [49,58), the same
// post-RoPE Q9, and the exact same original K/V for pending row 57.
// Never emits a result on the production path or attests a device event.
inline std::optional<Q57SameSupport> compare_q57_same_support(const CaptureBridge& bridge,
        const FactorizedHeadBank& bank,const Q57NextRead& read) {
    if (!read.still_current(bridge,bank)) return std::nullopt;
    constexpr std::size_t retained=8, terms=retained+1;
    std::array<long double,terms> exact_score{}, factor_score{};
    std::array<std::array<float,channels>,retained> native_values{};
    const auto& kept=read.committed_rows();
    const auto& q=read.post_rope_query();
    for (std::size_t i=0;i<retained;++i) {
        KvRow native{};
        if (bridge.read(Q57NextRead::layer,kept.positions[i],native)!=kv::Status::ok)
            return std::nullopt;
        const auto base=Q57NextRead::kv_head*channels;
        for (std::size_t c=0;c<channels;++c) {
            exact_score[i]+=static_cast<long double>(q[c])*native.native_post_rope_k[base+c];
            factor_score[i]+=static_cast<long double>(q[c])*kept.keys[i*channels+c];
            native_values[i][c]=native.original_v[base+c];
        }
    }
    for (std::size_t c=0;c<channels;++c)
        exact_score[retained]+=static_cast<long double>(q[c])*read.self_k()[c];
    factor_score[retained]=exact_score[retained];
    const auto weights=[](auto& score) {
        if (!std::all_of(score.begin(),score.end(),[](auto x){return std::isfinite(x);}))
            return false;
        const auto center=*std::max_element(score.begin(),score.end());
        long double sum=0;
        for (auto& x:score) { x=std::exp((x-center)/16); sum+=x; }
        if (!std::isfinite(sum) || sum<=0.) return false;
        for (auto& x:score) x/=sum;
        return true;
    };
    if (!weights(exact_score) || !weights(factor_score)) return std::nullopt;
    Q57SameSupport out{};
    for (std::size_t c=0;c<channels;++c) {
        auto& a=out.exact_retained_with_self[c];
        auto& b=out.factorized_retained_with_self[c];
        a=exact_score[retained]*read.self_v()[c];
        b=factor_score[retained]*read.self_v()[c];
        for (std::size_t i=0;i<retained;++i) {
            a+=exact_score[i]*native_values[i][c];
            b+=factor_score[i]*kept.values[i*channels+c];
        }
        if (!std::isfinite(a) || !std::isfinite(b)) return std::nullopt;
    }
    return read.still_current(bridge,bank) ? std::optional(out) : std::nullopt;
}

} // namespace herd::hachiware::sage
