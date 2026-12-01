#pragma once

// Serialized CPU checkpoint-admission model, not an external save format,
// allocator, archive parser, hash implementation or runtime attachment.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace herd::leapquant::sage::probe::cold_retention {
using Pin=std::array<std::uint8_t,32>;
constexpr std::size_t header_bytes=256, exact_past=98304, encoded_matrix=688384;
constexpr std::size_t archive_bytes=header_bytes+exact_past+encoded_matrix;
constexpr std::size_t dense_bytes=exact_past+2097152;
enum class Status { ok, stale, unsupported, invalid, busy, poisoned };
struct Key {
    Pin model;
    std::uint64_t run,generation;
    std::uint32_t layer,position;
    friend bool operator==(const Key&,const Key&)=default;
};
struct Borrow { Key key; std::uint64_t serial; };
struct Seal {
    Key accepted;
    Pin digest;
    std::uint64_t recording;
    std::uint32_t window,rank,journal;
    bool smooth,retired,archive_verified,exact_past;
};
struct Restore {
    Key accepted;
    Pin source_digest;
    std::uint64_t recording;
    bool retired,decoded_verified,exact_past,canonical_fresh;
};

class Gate final {
    enum class Phase { active, draining, release_pending, cold, restoring, failed };
public:
    struct Artifact {
        const Key key;
        const Pin digest;
        const std::vector<std::uint8_t> bytes;
        Artifact(Key k,Pin p,const std::vector<std::uint8_t>& b):key(k),digest(p),bytes(b){}
    };
    using Loan=std::shared_ptr<const Artifact>;
    explicit Gate(Key key): key_(key),phase_(valid(key) ? Phase::active : Phase::failed) {}
    Gate(const Gate&)=delete;
    Gate& operator=(const Gate&)=delete;

    Status borrow(Key scope,Borrow& out) noexcept {
        if (phase_==Phase::failed) return Status::poisoned;
        if (phase_!=Phase::active) return Status::busy;
        if (!(key_==scope)) return Status::stale;
        auto i=std::find(readers_.begin(),readers_.end(),0);
        if (i==readers_.end() || next_==std::numeric_limits<std::uint64_t>::max()) return Status::busy;
        *i=++next_;
        out={key_,*i};
        return Status::ok;
    }
    Status retire(const Borrow& b,bool real_last_use_retired) noexcept {
        if (phase_==Phase::failed) return Status::poisoned;
        if (!(b.key==key_) || !b.serial) return Status::stale;
        auto i=std::find(readers_.begin(),readers_.end(),b.serial);
        if (i==readers_.end()) return Status::stale;
        if (!real_last_use_retired) return poison();
        *i=0;
        return Status::ok;
    }
    // Update only at the next completed and empty-journal W=2 boundary.
    // This host ledger does not authorize GPU work; the caller must hold
    // exclusive state access over the actual intervening eval.
    Status advance_boundary(Key accepted,std::uint64_t recording,bool stream_retired) noexcept {
        if (phase_==Phase::failed) return Status::poisoned;
        if (phase_!=Phase::active ||
            std::any_of(readers_.begin(),readers_.end(),[](auto x){return x!=0;}))
            return Status::busy;
        auto expected=key_;
        expected.position+=2;
        if (!valid(expected) || !(expected==accepted)) return Status::stale;
        if (!stream_retired || !recording || recording==last_recording_) return poison();
        key_=accepted;
        last_recording_=recording;
        return Status::ok;
    }
    Status seal(const Seal& s,const std::vector<std::uint8_t>& bytes) {
        if (phase_==Phase::failed) return Status::poisoned;
        if (phase_!=Phase::active) return Status::busy;
        if (!(key_==s.accepted)) return Status::stale;
        if (s.window!=2 || s.rank!=2 || !s.smooth || s.journal) return Status::unsupported;
        if (!s.retired || !s.archive_verified || !s.exact_past || !s.recording ||
            s.recording==last_recording_ ||
            !set(s.digest) || bytes.size()!=archive_bytes) return Status::invalid;
        if (archive_ && archive_.use_count()!=1) return Status::busy;
        // Copy, rather than adopting a still-writable producer buffer.
        auto frozen=std::make_shared<const Artifact>(key_,s.digest,bytes);
        archive_=std::move(frozen);
        last_recording_=s.recording;
        phase_=Phase::draining;
        return Status::ok;
    }
    Status permit_release() noexcept {
        if (phase_==Phase::failed) return Status::poisoned;
        if (phase_!=Phase::draining ||
            std::any_of(readers_.begin(),readers_.end(),[](auto x){return x!=0;}))
            return Status::busy;
        phase_=Phase::release_pending;
        return Status::ok;
    }
    Status release_complete(bool dense_storage_gone) noexcept {
        if (phase_==Phase::failed) return Status::poisoned;
        if (phase_!=Phase::release_pending) return Status::invalid;
        if (!dense_storage_gone) return poison();
        phase_=Phase::cold;
        return Status::ok;
    }
    Loan archive() const noexcept {
        return phase_==Phase::cold || phase_==Phase::restoring ? archive_ : Loan{};
    }
    std::size_t cold_bytes_advertisable() const noexcept {
        return phase_==Phase::cold ? archive_bytes : 0;
    }
    std::size_t retained_archive_bytes() const noexcept { return archive_ ? archive_bytes : 0; }
    Status start_restore(Key candidate) noexcept {
        if (phase_==Phase::failed) return Status::poisoned;
        if (phase_!=Phase::cold) return Status::busy;
        auto expected=key_;
        expected.generation=candidate.generation;
        if (!(expected==candidate) || candidate.generation<=key_.generation) return Status::stale;
        staged_=candidate;
        phase_=Phase::restoring;
        return Status::ok;
    }
    Status finish_restore(const Restore& r) noexcept {
        if (phase_==Phase::failed) return Status::poisoned;
        if (phase_!=Phase::restoring) return Status::busy;
        if (!(r.accepted==staged_) || r.source_digest!=archive_->digest || !r.recording ||
            r.recording==last_recording_ || !r.retired || !r.decoded_verified ||
            !r.exact_past || !r.canonical_fresh) return poison();
        key_=staged_;
        last_recording_=r.recording;
        phase_=Phase::active;
        return Status::ok;
    }
private:
    static bool set(const Pin& p) noexcept {
        return std::any_of(p.begin(),p.end(),[](auto b){return b!=0;});
    }
    static bool valid(const Key& k) noexcept {
        return set(k.model) && k.run && k.generation && k.layer==0 && k.position>=19 &&
            k.position<=127 && (k.position-19)%2==0;
    }
    Status poison() noexcept {phase_=Phase::failed;return Status::poisoned;}
    Key key_, staged_{};
    Phase phase_;
    std::array<std::uint64_t,8> readers_{};
    std::uint64_t next_=0,last_recording_=0;
    Loan archive_;
};
} // namespace herd::leapquant::sage::probe::cold_retention
