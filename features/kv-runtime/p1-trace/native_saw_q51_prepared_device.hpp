#pragma once
#include "native_saw_q51_prepared_projection.hpp"

namespace herd::kv::p1 {

struct Q51PreparedStage {
    using P=Q51PreparedProjection;
    struct Packed {
        std::array<std::byte,P::endpoint*128> key_codes{};
        std::array<std::byte,P::endpoint*8> key_scales{};
        std::array<std::byte,P::endpoint*256> value_codes{};
        std::array<std::byte,P::endpoint*16> value_scales{};
    };
    Q51PreparedProjection::Binding identity{};
    std::uint64_t lease_id=0;
    Q51PreparedProjection::Work work=Q51PreparedProjection::Work::not_submitted;
    std::array<Q51PreparedProjection::Head,Q51PreparedProjection::queries> heads{};
    std::array<float,P::input_cells> query{},gate{},pre_gate{},gated{};
    std::array<Packed,P::physical_heads> packed{};
    Q51PreparedProjection::Observed observed() const noexcept {
        return {identity,lease_id,work,heads,gated};
    }
};

// Private synchronous stage; validates device allocations and drains only on
// the single owner stream. The caller owns the exclusive prepared lease and
// the borrowed allocations, including the candidate backing through any
// later selected projection's actual last use. Never calls the projection or
// writes original att_, Q, gate, arena, or ao_. Check stage.observed() even
// after a failed status; only the projection gate decides whether to fall back.
Status stage_q51_prepared_device(Q51PreparedProjection&,const Q51PreparedProjection::Binding&,
                                std::uint64_t lease_id,Q51PreparedStage&) noexcept;

} // namespace herd::kv::p1
