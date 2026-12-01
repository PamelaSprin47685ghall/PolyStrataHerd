#pragma once

#include "p19_stock_transfer.hpp"
#include <span>

namespace herd::leapquant::sage::probe {

// Compile-only private registrar + trial composition. A future dedicated
// image must supply an independently qualified engine/trajectory already
// at p19, prove exclusive hook ownership, then exit after the one trial.
class P19NativeTrial final {
public:
    // Only model-invariant static operands come from the frozen archive.
    // The accepted same-run original is the dynamic reference.
    using StaticWeights=std::array<std::span<const float>,4>;
    struct Receipt {
        P19StockCandidate::Receipt physical;
        p19_owning_dispatch::Dispatch::Loan old_host,new_host;
    };
    static Receipt run_once(Qwen35P19Observation::Qwen&,std::uint64_t native_generation,
                            std::uint64_t candidate_generation,
                            const P19StockTransfer::Qualified&,const StaticWeights&);
};

} // namespace herd::leapquant::sage::probe
