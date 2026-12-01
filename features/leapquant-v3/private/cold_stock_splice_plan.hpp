#pragma once

// Default-off manifest admission only. No Spill/Conversations hook, stock
// allocation, serializer, device access or bytes modified or discarded.
#include "cold_retention_gate.hpp"

namespace herd::leapquant::sage::probe::cold_stock_splice {
namespace c=cold_retention;
constexpr std::size_t native_state_bytes=30*c::dense_bytes;
constexpr std::size_t opaque_tail_bytes=29*c::dense_bytes;
constexpr std::size_t splice_manifest_bytes=256; // proposed outer manifest, not the inner archive header
constexpr std::size_t compact_checkpoint_bytes=splice_manifest_bytes+c::archive_bytes+opaque_tail_bytes;

enum class Route { unknown, explicit_inactive, shared_active, resident_pinned, kv_rows,
                   conversation_file, due_inside, speculative, batch_or_split };
enum class Choice { keep_dense, one_layer_cold, refuse };
struct Snapshot {
    Route route=Route::unknown;
    c::Key accepted{};
    std::uint64_t owner=0,recording=0;
    std::size_t bytes=0,layer_offset=0,layer_extent=0;
    bool one_engine=false,single_sequence=false,no_draft=false;
    bool accepted_retired=false,writer_quiescent=false,aliases_accounted=false,sole_inactive_owner=false;
    bool dense_present=false;
};
struct Manifest {
    c::Key source{};
    std::uint64_t owner=0,recording=0;
    c::Pin dense{},archive{},opaque_tail{};
    std::size_t native_bytes=0,codec_bytes=0,tail_bytes=0;
};

inline bool pin(const c::Pin& p) noexcept {
    for(auto x:p)if(x)return true;
    return false;
}
inline bool admitted(const Snapshot& s,const Manifest& m) noexcept {
    return s.route==Route::explicit_inactive && s.one_engine && s.single_sequence && s.no_draft &&
        s.accepted_retired && s.writer_quiescent && s.aliases_accounted && s.sole_inactive_owner &&
        s.owner && m.owner==s.owner && s.recording && m.recording==s.recording &&
        m.source==s.accepted && pin(s.accepted.model) && s.accepted.run && s.accepted.generation &&
        s.accepted.layer==0 && s.accepted.position>=19 && s.accepted.position<=127 &&
        (s.accepted.position-19)%2==0 && s.bytes==native_state_bytes &&
        s.layer_offset==0 && s.layer_extent==c::dense_bytes && m.native_bytes==native_state_bytes &&
        m.codec_bytes==c::archive_bytes && m.tail_bytes==opaque_tail_bytes &&
        pin(m.dense) && pin(m.archive) && pin(m.opaque_tail);
}
inline Choice choose_capture(const Snapshot& s,const Manifest& m,bool enabled=false) noexcept {
    if(!s.dense_present)return Choice::refuse;
    return enabled&&admitted(s,m)?Choice::one_layer_cold:Choice::keep_dense;
}
// A compact candidate is allowed only when its whole bound payload and
// distinct native target already verified. Do not invent dense fallback
// after the original was really released.
inline Choice choose_restore(const Snapshot& s,const Manifest& m,c::Key target,
                             bool payload_verified,bool fresh_stock_target,
                             bool enabled=false) noexcept {
    auto want=s.accepted;
    want.generation=target.generation;
    if(enabled && admitted(s,m) && payload_verified && fresh_stock_target &&
        want==target && target.generation>s.accepted.generation)
        return Choice::one_layer_cold;
    return s.dense_present?Choice::keep_dense:Choice::refuse;
}

} // namespace herd::leapquant::sage::probe::cold_stock_splice
