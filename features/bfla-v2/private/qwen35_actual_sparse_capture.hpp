#pragma once

#include "qwen35_stage3_pregate.hpp"
#include "stage3_actual_sparse_shadow.hpp"
#include <functional>

namespace herd::bfla_v2::stage3::actual_sparse_shadow {
// A single selected native attention scope; instantiated only around layer 3
// in the admitted prompt tile. No installation, eval driver or GPU schedule.
class NativeCapture {
public:
    using Q=strata::poly::Qwen35;
    using B=Q::Block;
    NativeCapture(Q&,B&,int il,int pos,int n);
    NativeCapture(const NativeCapture&)=delete;
    NativeCapture& operator=(const NativeCapture&)=delete;

    // Pass through the original store, then consume the bounded capture while
    // Replay owns a live Stage1 lease. No Frame can escape the provider.
    void selected_store(Q&,B&,int pos,int n,Replay&,const std::function<void()>&);
    // Calls the original gate once iff the exact boundary/witness succeeds.
    // Any failure invalidates the private run; never claim fallback/output.
    void original_gate(const pregate::Gate&,Replay&,const std::function<void()>&);
    void finish();
private:
    void original_store(Q&,B&,int,int,const std::function<void()>&);
    void capture_after_store(const std::function<void(const d::Frame&)>&);
    struct HostKVs {
        std::vector<std::int8_t> kc,vc;
        std::vector<std::uint16_t> ks,vs;
        explicit HostKVs(Index end);
        Backing view(Index end) const;
        void read(const Backing&);
    };
    static pregate::Call checked(Q&,B&,int,int,int);
    const pregate::Call call_;
    pregate::Scope scope_;
    enum class State { fresh,stored,reading,captured,gated,failed };
    State state_=State::fresh;
};
} // namespace herd::bfla_v2::stage3::actual_sparse_shadow
