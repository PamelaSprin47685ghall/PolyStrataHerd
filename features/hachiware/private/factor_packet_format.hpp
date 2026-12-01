#pragma once

#include <array>
#include <cstdint>

namespace herd::hachiware {

// Canonical KV row-byte identifiers for the formats this repository ships. A
// factor packet must name the exact layout it was built against, so a packet
// from a different KV representation can never be applied to a resident bank.
inline constexpr std::uint32_t kLayoutQ8Native = 1088;
inline constexpr std::uint32_t kLayoutTurbo3V = 744;
inline constexpr std::uint32_t kLayoutTurbo4K3V = 464;
inline constexpr std::uint32_t kLayoutSaw4K4V = 520;

enum class PacketReject {
    none,
    version,
    layout,
    model_digest,
    rotary_digest,
    channels,
    rank_k,
    rank_v
};

struct FactorPacketFormat {
    std::uint32_t version = 0;
    std::uint32_t layout_id = 0;
    std::array<std::uint8_t, 32> model_digest{};
    std::array<std::uint8_t, 32> rotary_digest{};
    std::uint32_t channels = 0;
    std::uint32_t rank_k = 0;
    std::uint32_t rank_v = 0;
};

struct ExpectedPacketFormat {
    std::uint32_t version = 0;
    std::uint32_t layout_id = 0;
    std::array<std::uint8_t, 32> model_digest{};
    std::array<std::uint8_t, 32> rotary_digest{};
    std::uint32_t channels = 0;
    std::uint32_t max_rank = 0;
};

// Read-only rejection. Returns the first mismatch so callers refuse a packet
// before mutating any resident bank (zero partial writes). A packet that
// passes every check returns PacketReject::none.
inline PacketReject validate_packet(const FactorPacketFormat& packet,
                                    const ExpectedPacketFormat& expected) {
    if (packet.version != expected.version) return PacketReject::version;
    if (packet.layout_id != expected.layout_id) return PacketReject::layout;
    if (packet.model_digest != expected.model_digest) return PacketReject::model_digest;
    if (packet.rotary_digest != expected.rotary_digest) return PacketReject::rotary_digest;
    if (packet.channels != expected.channels) return PacketReject::channels;
    if (packet.rank_k == 0 || packet.rank_k > expected.max_rank) return PacketReject::rank_k;
    if (packet.rank_v == 0 || packet.rank_v > expected.max_rank) return PacketReject::rank_v;
    return PacketReject::none;
}

} // namespace herd::hachiware
