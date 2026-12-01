#pragma once
#include "native_saw_capture.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace herd::kv::p1 {

// Private host receipt only. Callers must establish real stream retirement
// and ownership before passing detached CPU views. This class never takes
// borrowed device pointers or makes a statement about event completion.
class Q51SourceCoverage final {
public:
    static constexpr std::size_t rows=52, channels=256;
    static constexpr int layer=39;
    static constexpr std::size_t head=1;
    using Plane=std::array<float,rows*channels>;
    struct Ready { const Plane& k; const Plane& v; SeqKey seq; Epoch epoch; };
    struct Span {
        NativeCaptureOwner owner;
        SeqKey seq;
        int layer;
        std::size_t head;
        Range range;
        std::span<const float> k,v;
    };

    Q51SourceCoverage(NativeCaptureOwner owner,SeqKey seq,std::uint64_t layout_generation)
        : owner_(owner),seq_(seq),epoch_{layout_generation,0,0},
          failed_(!owner.engine || !owner.stream || owner.device<0 || !seq.engine_generation ||
                  !seq.sequence_generation || seq.slot || !layout_generation) {}
    Q51SourceCoverage(const Q51SourceCoverage&)=delete;
    Q51SourceCoverage& operator=(const Q51SourceCoverage&)=delete;

    // Call after both owning-stream copies AND the native/ledger commit have
    // retired. Each source and geometry identity must be observed separately.
    Status append(const Span& span,NativeAcceptedEndpoint native,Epoch committed,
                  bool copies_submitted_and_retired) noexcept {
        if (failed_) return Status::poisoned;
        if (epoch_.committed==rows) return Status::limit;
        if (!copies_submitted_and_retired || !native.completed)
            return reject(Status::poisoned);
        if (!(span.owner==owner_) || !(native.owner==owner_) ||
            !(span.seq==seq_) || !(native.seq==seq_) ||
            committed.layout_generation!=epoch_.layout_generation ||
            committed.revision!=epoch_.revision+1 || span.range.first!=epoch_.committed)
            return reject(Status::stale);
        const auto want=epoch_.committed==0 ? 19u : 1u;
        if (native.accepted!=epoch_.committed+want || committed.committed!=native.accepted)
            return reject(Status::stale);
        if (span.layer!=layer || span.head!=head || span.range.count!=want ||
            span.k.size()!=want*channels || span.v.size()!=want*channels ||
            !disjoint(span.k,span.v) || !finite(span.k) || !finite(span.v))
            return reject(Status::invalid);
        const auto at=static_cast<std::size_t>(span.range.first)*channels;
        std::copy(span.k.begin(),span.k.end(),k_.begin()+at);
        std::copy(span.v.begin(),span.v.end(),v_.begin()+at);
        epoch_=committed;
        return Status::ok;
    }

    // The observer may re-check the independent current identity when
    // preparing its packed/device observation. No result on partial capture.
    std::optional<Ready> ready(NativeCaptureOwner owner,SeqKey seq,Epoch epoch) const noexcept {
        if (failed_ || !(owner==owner_) || !(seq==seq_) || !(epoch==epoch_) ||
            epoch_.committed!=rows) return std::nullopt;
        return Ready{k_,v_,seq_,epoch_};
    }

private:
    static bool finite(std::span<const float> values) noexcept {
        return std::all_of(values.begin(),values.end(),[](float f){return std::isfinite(f);});
    }
    static bool disjoint(std::span<const float> a,std::span<const float> b) noexcept {
        const auto x=reinterpret_cast<std::uintptr_t>(a.data());
        const auto y=reinterpret_cast<std::uintptr_t>(b.data());
        return x<=y ? y-x>=a.size_bytes() : x-y>=b.size_bytes();
    }
    Status reject(Status why) noexcept { failed_=true; return why; }
    NativeCaptureOwner owner_;
    SeqKey seq_;
    Epoch epoch_;
    bool failed_;
    Plane k_{},v_{};
};

} // namespace herd::kv::p1
