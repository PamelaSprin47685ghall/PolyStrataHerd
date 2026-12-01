#pragma once

#include "qwen35_p19_observation.hpp"
#include "p19_restore_handoff.hpp"

namespace herd::leapquant::sage::probe {

// Private, synchronous and single-owner. The caller serializes this with
// native eval and keeps the qualified engine and original hooks alive.
// The returned fields are historical records; no candidate GPU pointer
// or live event may be used or rebound to native state.
class P19StockCandidate final {
public:
    using Source=Qwen35P19Observation;
    struct Evidence {
        Evidence(const Evidence&)=delete;
        Evidence& operator=(const Evidence&)=delete;
        Source::Loan native;
        std::uint64_t candidate_generation;
        std::uintptr_t import_recording,terminal_recording;
        p19_restore_handoff::Region candidate_past,candidate_matrix;
        // P/M then terminal P/M and readout. All copied by value.
        std::vector<float> imported,terminal;
    private:
        friend class P19StockCandidate;
        Evidence(Source::Loan source,std::uint64_t gen,std::uintptr_t in_ev,std::uintptr_t out_ev,
                 p19_restore_handoff::Region past,p19_restore_handoff::Region matrix,
                 const float* in_begin,const float* in_end,const float* out_begin,const float* out_end)
            :native(std::move(source)),candidate_generation(gen),import_recording(in_ev),
             terminal_recording(out_ev),candidate_past(past),candidate_matrix(matrix),
             imported(in_begin,in_end),terminal(out_begin,out_end) {}
    };
    using Receipt=std::shared_ptr<const Evidence>;
    static Receipt submit_once(Source&,Source::Loan,std::uint64_t candidate_generation);
};

} // namespace herd::leapquant::sage::probe
