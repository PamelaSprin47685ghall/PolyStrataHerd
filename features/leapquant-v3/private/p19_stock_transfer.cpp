#include "p19_stock_transfer.hpp"
#include <cstring>
#include <type_traits>

namespace herd::leapquant::sage::probe {
namespace d=p19_owning_dispatch;
namespace h=p19_restore_handoff;
using S=Qwen35P19Observation;
static_assert(!std::is_aggregate_v<S::Evidence> && !std::is_copy_constructible_v<S::Evidence>);
static_assert(!std::is_aggregate_v<P19StockCandidate::Evidence> &&
              !std::is_copy_constructible_v<P19StockCandidate::Evidence>);

d::Decision P19StockTransfer::publish(d::Dispatch& target,d::Route route,const d::Dispatch::Loan& base,
                                      const Qualified& approved,P19StockCandidate::Receipt receipt) {
    if (route!=d::Route::ordinary || !base || !receipt || !receipt->native)
        return d::Decision::unowned;
    const auto from=d::key(base.state());
    if (!target.resolve(route,from)) return d::Decision::stale;
    const auto& n=*receipt->native;
    if (!approved.native_owner || !approved.run || from.run!=approved.run ||
        from.experiment!=approved.experiment || n.owner!=approved.native_owner ||
        n.token!=approved.token || from.generation!=n.generation || from.stream!=n.stream ||
        from.device!=n.device || from.layer!=n.layer || from.frontier!=n.first ||
        n.layer!=0 || n.first!=19 || n.accepted!=20 || receipt->candidate_generation<=n.generation)
        return d::Decision::failed_outer_commit;

    // Inspect only the historical GPU domain. No historical pointer is
    // dereferenced and no physical event is associated with host regions.
    if (!receipt->import_recording || !receipt->terminal_recording ||
        receipt->import_recording==receipt->terminal_recording ||
        receipt->import_recording==n.source_recording || receipt->import_recording==n.terminal_recording ||
        receipt->terminal_recording==n.source_recording || receipt->terminal_recording==n.terminal_recording ||
        !h::room(receipt->candidate_past,d::r::past_bytes) ||
        !h::room(receipt->candidate_matrix,d::r::matrix_bytes) ||
        h::overlap(receipt->candidate_past,receipt->candidate_matrix))
        return d::Decision::rejected_handoff;

    constexpr auto P=S::lengths[S::start_past], M=S::lengths[S::start_matrix],
                   Row=S::lengths[S::gated], Pair=P+M, terminal=S::offset(S::end_past);
    if (n.packed.size()!=S::offset(S::count) || receipt->imported.size()!=Pair ||
        receipt->terminal.size()!=Pair+Row || base.past().size()!=P || base.matrix().size()!=M ||
        std::memcmp(base.past().data(),n.packed.data(),P*sizeof(float)) ||
        std::memcmp(base.matrix().data(),n.packed.data()+P,M*sizeof(float)) ||
        std::memcmp(receipt->imported.data(),n.packed.data(),Pair*sizeof(float)) ||
        std::memcmp(receipt->terminal.data(),n.packed.data()+terminal,(Pair+Row)*sizeof(float)))
        return d::Decision::rejected_handoff;

    // Rebind only logical ownership, never an allocation/event instance.
    auto to=from;
    to.frontier=n.accepted;
    to.generation=receipt->candidate_generation;
    return target.publish_stock_copy(route,base,{from,to,true},receipt->terminal);
}

} // namespace herd::leapquant::sage::probe
