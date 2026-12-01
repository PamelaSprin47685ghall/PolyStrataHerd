#pragma once

// TODO(LeapQuant-integration): Bind an independently owned inactive native
// checkpoint and prove all aliases retired, or build recurrence consuming the
// packed state directly. The private splice does not own native checkpoints.

#include "cold_archive.hpp"
#include "cold_stock_splice_plan.hpp"

namespace herd::leapquant::sage::probe::cold_stock_splice {
namespace a=cold_archive;

// Single-threaded private owner. Producers must independently attest the
// inactive ownership and both expected pins; this does not infer ownership
// from the stock pointer, shape, or reference count. The external receipt
// must bind subject.source/trajectory and m.archive to this exact prefix_pin;
// independent checksums alone do not prove the encoder's provenance.
class Checkpoint final {
public:
    Checkpoint(const Checkpoint&)=delete;
    Checkpoint& operator=(const Checkpoint&)=delete;

    // Refusal or exception leaves the original intact. On success, the old
    // complete dense buffer is destroyed only after every check/allocation.
    static std::unique_ptr<const Checkpoint> replace(
        std::unique_ptr<const a::Bytes>& dense, const Snapshot& s, const Manifest& m,
        const a::Subject& subject, const c::Pin& prefix_pin, const c::Pin& past_pin,
        a::View frame, a::Digest sha, bool enabled=false) {
        if(!dense||choose_capture(s,m,enabled)!=Choice::one_layer_cold)
            return {};
        a::need(sha&&dense->size()==native_state_bytes&&subject.key==s.accepted,
                "wrong complete checkpoint authority");
        auto complete=a::View(*dense);
        auto prefix=complete.first(c::dense_bytes);
        auto tail=complete.subspan(c::dense_bytes);
        a::need(pin(prefix_pin)&&sha(complete)==m.dense&&sha(prefix)==prefix_pin&&
                sha(tail)==m.opaque_tail&&pin(past_pin)&&
                sha(prefix.first(c::exact_past))==past_pin,"checkpoint pins differ");
        {
            const auto decoded=a::decode(frame,subject,m.archive,past_pin,sha);
            a::need(std::equal(decoded.begin(),decoded.begin()+c::exact_past,prefix.begin()),
                    "checkpoint exact past differs");
        }
        std::unique_ptr<const Checkpoint> packed(new Checkpoint(
            s,m,subject,past_pin,a::Bytes(frame.begin(),frame.end()),
            a::Bytes(tail.begin(),tail.end()),sha));
        dense.reset();
        return packed;
    }

    // No active stock writes: caller gets a separate complete contiguous
    // buffer to import. Preserve the immutable cold snapshot even on failure.
    std::unique_ptr<const a::Bytes> materialize(c::Key target, Route route,
                                                bool enabled=false) const {
        if(route!=Route::explicit_inactive||
            choose_restore(snapshot_,manifest_,target,true,true,enabled)!=Choice::one_layer_cold)
            return {};
        a::need(sha_(tail_)==manifest_.opaque_tail,"retained opaque tail differs");
        auto prefix=a::decode(frame_,subject_,manifest_.archive,past_pin_,sha_);
        auto complete=std::make_unique<a::Bytes>(native_state_bytes);
        std::copy(prefix.begin(),prefix.end(),complete->begin());
        std::copy(tail_.begin(),tail_.end(),complete->begin()+c::dense_bytes);
        return complete;
    }

private:
    Checkpoint(Snapshot s,Manifest m,a::Subject subject,c::Pin past,
               a::Bytes frame,a::Bytes tail,a::Digest sha)
        :snapshot_(s),manifest_(m),subject_(subject),past_pin_(past),
         frame_(std::move(frame)),tail_(std::move(tail)),sha_(sha) {
        snapshot_.dense_present=false;
    }
    Snapshot snapshot_;
    const Manifest manifest_;
    const a::Subject subject_;
    const c::Pin past_pin_;
    const a::Bytes frame_,tail_;
    const a::Digest sha_;
};
} // namespace herd::leapquant::sage::probe::cold_stock_splice
