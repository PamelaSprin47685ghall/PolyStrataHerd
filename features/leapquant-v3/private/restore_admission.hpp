#pragma once

// Host-only receipt admission for one future isolated p57 restore. This
// function reads immutable buffers; it does not perform or authorize a
// native write, issue a device event, or certify any other layer/KV.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace herd::leapquant::sage::probe::restore_admission {
using Pin = std::array<std::uint8_t,32>;
inline constexpr std::size_t past_bytes = 24576 * 4, matrix_bytes = 524288 * 4;
enum class Role { whole_unmodified, split, restored_twin };
enum class Plane { past, matrix };
enum class Completion { unrecorded, pending, complete, failed };
enum class Status { verified, wrong_identity, not_completed, invalid_span, differing_bytes };

struct Endpoint {
    Pin experiment;
    Role role;
    std::uint64_t run, generation, stream, recording;
    std::uint32_t device, layer, position;
    friend bool operator==(const Endpoint& a,const Endpoint& b) noexcept {
        return a.experiment==b.experiment && a.role==b.role && a.run==b.run &&
            a.generation==b.generation && a.stream==b.stream && a.recording==b.recording &&
            a.device==b.device && a.layer==b.layer && a.position==b.position;
    }
};
struct ByteView { const std::uint8_t* data; std::size_t size; };
struct Span { Plane plane; Endpoint endpoint; ByteView bytes; };
struct Observation {
    Endpoint completion_endpoint;
    Completion completion;
    bool authorized_exact_boundary;
    Span past, matrix;
};
struct Request {
    Endpoint expected_whole, expected_twin;
    // Read from separately pinned whole-arm evidence, not a field copied
    // out of either observed receipt. Storage stays immutable during audit.
    ByteView whole_past_pin, whole_matrix_pin;
    Observation whole, twin_readback;
};

struct ByteCount { std::size_t compared = 0, mismatches = 0; };
struct Result {
    Status status;
    ByteCount whole_past{}, whole_matrix{}, twin_past{}, twin_matrix{};
    bool accepted() const noexcept { return status==Status::verified; }
};

inline bool valid(const Endpoint& p,Role role) noexcept {
    bool pinned=false;
    for (auto byte : p.experiment) pinned |= byte!=0;
    return pinned && p.role==role && p.run && p.generation && p.stream &&
        p.recording && p.position==57 && p.layer<40 && p.layer%4!=3;
}
inline bool identity(const Observation& o,const Endpoint& p) noexcept {
    return o.completion_endpoint==p && o.past.endpoint==p && o.matrix.endpoint==p &&
           o.past.plane==Plane::past && o.matrix.plane==Plane::matrix;
}
struct AddressRange { std::uintptr_t start, end; };
inline bool address(ByteView b,std::size_t n,AddressRange& out) noexcept {
    if (!b.data || b.size!=n) return false;
    const auto p=reinterpret_cast<std::uintptr_t>(b.data);
    if (n>std::numeric_limits<std::uintptr_t>::max()-p) return false;
    out={p,p+n};
    return true;
}
inline ByteCount compare(ByteView a,ByteView b) noexcept {
    ByteCount total{a.size,0};
    for (std::size_t i=0;i<a.size;++i)
        total.mismatches += a.data[i]!=b.data[i];
    return total;
}
inline Result audit(const Request& r) noexcept {
    const auto& w=r.expected_whole;
    const auto& t=r.expected_twin;
    if (!valid(w,Role::whole_unmodified) || !valid(t,Role::restored_twin) ||
        w.experiment!=t.experiment || w.run==t.run || w.layer!=t.layer ||
        w.device!=t.device ||
        !identity(r.whole,w) || !identity(r.twin_readback,t))
        return {Status::wrong_identity};
    if (r.whole.completion!=Completion::complete ||
        r.twin_readback.completion!=Completion::complete ||
        !r.whole.authorized_exact_boundary || !r.twin_readback.authorized_exact_boundary)
        return {Status::not_completed};
    // Every span must be complete and memory-independent before touching
    // any byte. In particular, a reused source pointer is not readback.
    const std::array<ByteView,6> b{r.whole_past_pin,r.whole_matrix_pin,
        r.whole.past.bytes,r.whole.matrix.bytes,r.twin_readback.past.bytes,r.twin_readback.matrix.bytes};
    std::array<AddressRange,6> ranges{};
    for (std::size_t i=0;i<b.size();++i) {
        if (!address(b[i],i%2 ? matrix_bytes : past_bytes,ranges[i]))
            return {Status::invalid_span};
        for (std::size_t j=0;j<i;++j)
            if (ranges[j].start<ranges[i].end && ranges[i].start<ranges[j].end)
                return {Status::invalid_span};
    }
    Result out{Status::verified,compare(b[0],b[2]),compare(b[1],b[3]),
               compare(b[0],b[4]),compare(b[1],b[5])};
    if (out.whole_past.mismatches || out.whole_matrix.mismatches ||
        out.twin_past.mismatches || out.twin_matrix.mismatches)
        out.status=Status::differing_bytes;
    return out;
}
}  // namespace herd::leapquant::sage::probe::restore_admission
