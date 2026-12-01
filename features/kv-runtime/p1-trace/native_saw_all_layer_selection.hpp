#pragma once
#include "native_saw_capture.hpp"

namespace herd::kv::p1 {

// Narrow private future formal-shaped single profile. Not an engine config
// default, and not admission of a batched/non-singleton native call.
inline bool formal_single640_shape(std::uint64_t prompt,std::uint64_t generated,
                                  std::uint64_t resident,unsigned streams) noexcept {
    std::uint64_t consumed=0;
    return streams==1 && prompt==128 && generated==512 &&
           checked_add(prompt,generated,consumed) &&
           consumed==resident && resident==NativeSawCapture::formal_single_resident_limit;
}

class NativeSawAllLayerSelection final {
public:
    static constexpr auto q_cells=long_g64::TiledRead::query_heads*long_g64::Layout::channels;
    enum class Work { ready_retired, rejected_retired, unknown };
    enum class Route { native, candidate, terminal };
    enum class Outcome { all_candidate, all_stock, mixed, terminal };
    struct Span {
        const void* base;
        std::size_t bytes;
        friend bool operator==(Span,Span)=default;
    };
    struct Binding {
        const void* block;
        const void* wo;
        Span stock,gated,ao;
        friend bool operator==(const Binding&,const Binding&)=default;
    };
    struct Operation {
        NativeCaptureOwner owner;
        SeqKey seq;
        Epoch before;
        std::uint64_t lease;
        int layer;
        Binding binding;
        friend bool operator==(const Operation&,const Operation&)=default;
    };
    struct Selection { Route route; const float* input; };

    NativeSawAllLayerSelection(const NativeSawCapture& capture,const long_g64::Layout& layout,
            NativeCaptureOwner owner,SeqKey seq,Epoch before) noexcept
        :capture_(capture),layout_(layout),owner_(owner),seq_(seq),before_(before) {
        if (!owner.engine || !owner.stream || owner.device<0 || !seq.engine_generation ||
            !seq.sequence_generation || seq.slot || !before.layout_generation ||
            before.committed<128 || before.committed>=640 ||
            !(capture.ledger().seq()==seq) || !(capture.ledger().epoch()==before))
            phase_=Phase::terminal;
    }
    NativeSawAllLayerSelection(const NativeSawAllLayerSelection&)=delete;
    NativeSawAllLayerSelection& operator=(const NativeSawAllLayerSelection&)=delete;

    // A bound singleton's freshly ordered packed layer gives the ability
    // to prepare one candidate. No next layer may borrow shared staging
    // while the previous owner projection is pending retirement.
    Status stage(int layer,Binding binding,std::optional<Operation>& out) noexcept {
        out.reset();
        if (phase_!=Phase::next || visited_>=long_g64::Layout::layers)
            return Status::stale;
        if (layer!=3+4*static_cast<int>(visited_) || !valid(binding))
            return Status::invalid;
        std::uint64_t lease=0;
        const auto s=capture_.prepare_exact_layer_self_read(owner_,seq_,before_,layout_,layer,
            {before_.committed,1},view_,lease);
        if (s!=Status::ok) return s;
        if (lease_ && lease!=lease_) return hard_stop();
        lease_=lease;
        active_=Operation{owner_,seq_,before_,lease,layer,binding};
        phase_=Phase::staged;
        out=active_;
        return Status::ok;
    }

    // The callback gets the actual loan only while this exact operation is staged.
    // It must not retain the capability or launch from another stream.
    template<class F>
    Status with_staged_view(const Operation& observed,F&& read) const noexcept {
        if (phase_!=Phase::staged || !exact(observed)) return Status::stale;
        read(*view_);
        return Status::ok;
    }

    // The caller independently verifies the actual bound candidate gate
    // extent and retirement. Unknown/stale receipt never authorizes stock.
    // A chosen pointer may be invoked ONCE immediately by the exact native
    // wrapper. No fallback after this call permits the live projection.
    Selection select(const Operation& observed,Work result,bool complete_finite_row) noexcept {
        if (phase_!=Phase::staged || !exact(observed) || result==Work::unknown)
            return terminal_selection();
        if (result==Work::ready_retired && !complete_finite_row)
            return terminal_selection();
        phase_=Phase::projection_pending;
        const bool use=result==Work::ready_retired;
        if (use) ++candidate_;
        const auto* ptr=static_cast<const float*>(use ? observed.binding.gated.base : observed.binding.stock.base);
        return {use ? Route::candidate : Route::native,ptr};
    }

    // A new, exact native projection completion witness for THIS operation,
    // not the earlier gate fence. Even a stock choice marks the normal live
    // destination as consumed; failure cannot select or rerun another route.
    Status retire_projection(const Operation& observed,bool retired) noexcept {
        if (phase_!=Phase::projection_pending || !exact(observed) || !retired) return hard_stop();
        ++visited_; active_.reset(); view_.reset(); phase_=Phase::next;
        return Status::ok;
    }

    Outcome finish(NativeAcceptedEndpoint actual) noexcept {
        const auto scope=(phase_==Phase::next && visited_==long_g64::Layout::layers);
        phase_=Phase::terminal;
        if (!scope || !actual.completed || !(actual.owner==owner_) || !(actual.seq==seq_) ||
            actual.accepted!=before_.committed+1 ||
            before_.revision==std::numeric_limits<std::uint64_t>::max() ||
            capture_.ledger().epoch()!=Epoch{before_.layout_generation,before_.revision+1,actual.accepted})
            return Outcome::terminal;
        if (candidate_==long_g64::Layout::layers) return Outcome::all_candidate;
        return candidate_ ? Outcome::mixed : Outcome::all_stock;
    }

private:
    enum class Phase { next, staged, projection_pending, terminal };
    static bool disjoint(Span a,Span b) noexcept {
        auto x=reinterpret_cast<std::uintptr_t>(a.base),y=reinterpret_cast<std::uintptr_t>(b.base);
        return x<=y ? y-x>=a.bytes : x-y>=b.bytes;
    }
    static bool valid(const Binding& b) noexcept {
        if (!b.block || !b.wo || b.stock.bytes!=q_cells*sizeof(float) ||
            b.gated.bytes!=b.stock.bytes || !b.ao.bytes || b.ao.bytes%sizeof(float))
            return false;
        const std::array areas{b.stock,b.gated,b.ao};
        for (std::size_t i=0;i<areas.size();++i) {
            const auto at=reinterpret_cast<std::uintptr_t>(areas[i].base);
            if (!at || at%alignof(float) || areas[i].bytes>std::numeric_limits<std::uintptr_t>::max()-at)
                return false;
            for (std::size_t j=0;j<i;++j) if (!disjoint(areas[i],areas[j])) return false;
        }
        return true;
    }
    bool exact(const Operation& observed) const noexcept {
        return active_ && *active_==observed && view_ &&
               capture_.validate_layer_self_read(owner_,layout_,*view_,observed.layer)==Status::ok;
    }
    Status hard_stop() noexcept { phase_=Phase::terminal; return Status::poisoned; }
    Selection terminal_selection() noexcept { (void)hard_stop(); return {Route::terminal,nullptr}; }
    const NativeSawCapture& capture_;
    const long_g64::Layout& layout_;
    NativeCaptureOwner owner_;
    SeqKey seq_;
    Epoch before_;
    std::uint64_t lease_=0;
    std::size_t visited_=0,candidate_=0;
    std::optional<NativeSawCapture::LayerSelfRead> view_;
    std::optional<Operation> active_;
    Phase phase_=Phase::next;
};
} // namespace herd::kv::p1
