#pragma once

#include "p19_owning_dispatch.hpp"
#include "p19_stock_candidate.hpp"

namespace herd::leapquant::sage::probe {

// One private typed boundary between a sealed physical execution receipt
// and an ordinary host owning dispatch. Hook/driver qualification must
// be resolved independently; publishing here never switches native state.
class P19StockTransfer final {
public:
    struct Qualified {
        restore_admission::Pin experiment;
        std::uint64_t run;
        std::uintptr_t native_owner;
        std::int32_t token;
    };
    static p19_owning_dispatch::Decision publish(
        p19_owning_dispatch::Dispatch&,p19_owning_dispatch::Route,
        const p19_owning_dispatch::Dispatch::Loan&,const Qualified&,P19StockCandidate::Receipt);
};

} // namespace herd::leapquant::sage::probe
