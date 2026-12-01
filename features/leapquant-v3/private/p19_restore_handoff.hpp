#pragma once

// Private host proof for the exact p19 restore followed by its first row.
// A trusted adapter supplies actual observations; nothing here launches a
// copy, verifies a physical fence, manages allocations or changes engine state.
#include "restore_admission.hpp"

namespace herd::leapquant::sage::probe::p19_restore_handoff {
namespace r = restore_admission;
inline constexpr std::size_t row_bytes=4096*4;

struct Region {
    std::uintptr_t start;
    std::size_t bytes;
    bool operator==(const Region& b) const noexcept {return start==b.start && bytes==b.bytes;}
};
struct State {
    r::Pin experiment;
    std::uint64_t run, generation, stream;
    std::uint32_t device, layer, frontier;
    Region past, matrix;
    bool operator==(const State& b) const noexcept {
        return experiment==b.experiment && run==b.run && generation==b.generation &&
            stream==b.stream && device==b.device && layer==b.layer && frontier==b.frontier &&
            past==b.past && matrix==b.matrix;
    }
};
struct Import {
    State at;
    std::uint64_t recording;
    r::Completion completion;
    r::ByteView past, matrix;
};
struct FirstRow {
    State from,to;
    std::uint64_t waited_import, recording;
    r::Completion completion;
    r::ByteView output;
};
enum class Status { verified, wrong_identity, invalid_region, not_completed, import_mismatch, row_mismatch };

inline bool room(Region a,std::size_t bytes) noexcept {
    return a.start && a.start%alignof(float)==0 && a.bytes==bytes &&
        bytes<=std::numeric_limits<std::uintptr_t>::max()-a.start;
}
inline bool overlap(Region a,Region b) noexcept {
    return a.start<=b.start ? b.start-a.start<a.bytes : a.start-b.start<b.bytes;
}
inline bool valid(const State& old,const State& draft) noexcept {
    bool pinned=false;
    for (auto b:old.experiment) pinned|=b!=0;
    return pinned && old.experiment==draft.experiment && old.run && old.run==draft.run &&
        old.generation && draft.generation>old.generation && old.stream && old.stream==draft.stream &&
        old.device==draft.device && old.layer==0 && draft.layer==old.layer &&
        old.frontier==19 && draft.frontier==19;
}

// expected* and the original authority are independent pins/snapshots.
// The caller must serialize this audit and any later private handle selection;
// success is not permission to expose a parallel or native engine route.
inline Status audit(const State& original,const State& draft,const State& still_original,
                    const Import& imported,const FirstRow& first,r::ByteView expected_past,
                    r::ByteView expected_matrix,r::ByteView expected_row) noexcept {
    auto next=draft;
    ++next.frontier; // valid() also fixes the only admitted pre-frontier at 19
    if (!valid(original,draft) || !(original==still_original) || !(imported.at==draft) ||
        !(first.from==draft) || !(first.to==next))
        return Status::wrong_identity;
    if (!imported.recording || !first.recording || first.recording==imported.recording ||
        first.waited_import!=imported.recording || imported.completion!=r::Completion::complete ||
        first.completion!=r::Completion::complete)
        return Status::not_completed;
    const std::array<Region,4> regions{original.past,original.matrix,draft.past,draft.matrix};
    for (std::size_t i=0;i<regions.size();++i) {
        if (!room(regions[i],i%2 ? r::matrix_bytes : r::past_bytes)) return Status::invalid_region;
        for (std::size_t j=0;j<i;++j)
            if (overlap(regions[i],regions[j])) return Status::invalid_region;
    }
    const std::array<r::ByteView,6> views{expected_past,expected_matrix,expected_row,
                                        imported.past,imported.matrix,first.output};
    constexpr std::array<std::size_t,3> sizes{r::past_bytes,r::matrix_bytes,row_bytes};
    std::array<r::AddressRange,6> ranges{};
    for (std::size_t i=0;i<views.size();++i) {
        if (!r::address(views[i],sizes[i%3],ranges[i])) return Status::invalid_region;
        for (std::size_t j=0;j<i;++j)
            if (ranges[j].start<ranges[i].end && ranges[i].start<ranges[j].end)
                return Status::invalid_region;
    }
    if (r::compare(expected_past,imported.past).mismatches ||
        r::compare(expected_matrix,imported.matrix).mismatches)
        return Status::import_mismatch;
    if (r::compare(expected_row,first.output).mismatches) return Status::row_mismatch;
    return Status::verified;
}

} // namespace herd::leapquant::sage::probe::p19_restore_handoff
