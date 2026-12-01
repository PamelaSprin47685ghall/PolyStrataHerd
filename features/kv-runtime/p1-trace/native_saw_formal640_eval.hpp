#pragma once
#include "native_saw_all_layer_selection.hpp"

namespace herd::kv::p1 {

// Private single-eval adapter. Backend callbacks bind to the real native
// invocation when linked; this adapter itself does not assert device work.
class NativeSawFormal640Eval final {
    using Gate=NativeSawAllLayerSelection;
public:
    struct GateReceipt {
        Gate::Operation op;
        Gate::Work work;
        bool full_finite_gated_row;
    };
    struct ProjectionReceipt {
        Gate::Operation op;
        bool retired;
    };
    struct Summary {
        Gate::Outcome outcome;
        unsigned candidate_mask;
    };

    NativeSawFormal640Eval(const NativeSawCapture& capture,const long_g64::Layout& layout,
                          NativeCaptureOwner owner,SeqKey seq,Epoch before) noexcept
        :gate_(capture,layout,owner,seq,before) {}

    // Contract: prepare may touch only the detached row/backing. The projection
    // callback calls the exact native projection once and returns its own
    // retirement, never the earlier gate receipt. A retired skip selects stock
    // on the CURRENT state: it does not undo earlier candidate projections.
    template<class Prepare,class Project>
    Status layer(int ordinal_layer,Gate::Binding binding,Prepare&& prepare,Project&& project) noexcept {
        if (sealed_) return Status::poisoned;
        std::optional<Gate::Operation> op;
        if (gate_.stage(ordinal_layer,binding,op)!=Status::ok) return stop();
        GateReceipt work{*op,Gate::Work::unknown,false};
        if (gate_.with_staged_view(*op,[&](const auto& view) noexcept {
            work=prepare(*op,view);
        })!=Status::ok || work.op!=*op) return stop();
        const auto selected=gate_.select(*op,work.work,work.full_finite_gated_row);
        if (selected.route==Gate::Route::terminal) return stop();
        const ProjectionReceipt done=project(*op,selected);
        if (gate_.retire_projection(done.op,done.retired)!=Status::ok) return stop();
        if (selected.route==Gate::Route::candidate) mask_|=1u<<((ordinal_layer-3)/4);
        return Status::ok;
    }

    Summary finish(NativeAcceptedEndpoint actual) noexcept {
        if (sealed_) return {Gate::Outcome::terminal,0};
        sealed_=true;
        const auto outcome=gate_.finish(actual);
        return {outcome,outcome==Gate::Outcome::terminal ? 0u : mask_};
    }
private:
    Status stop() noexcept { sealed_=true; return Status::poisoned; }
    Gate gate_;
    unsigned mask_=0;
    bool sealed_=false;
};
} // namespace herd::kv::p1
