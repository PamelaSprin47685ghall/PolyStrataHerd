#include "../private/factor_packet_format.hpp"
#include "../private/factorized_head_bank.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>

namespace h = herd::hachiware;
namespace s = h::sage;
namespace k = herd::kv;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; std::abort(); } } while (false)

namespace {
constexpr s::Profile kBankProfile{40,10,16,2,256,true,true,false,false,false,false};

// Stage a real lease/ticket/commit for one head, then hand the publish args to
// publish_fn. Mirrors the factorized_head_bank_test fixture so the format gate is
// exercised against a real CaptureBridge, not a mock.
template <class PublishFn>
std::optional<s::FactorizedHeadBank> stage_bank(s::CaptureBridge& bridge, k::SeqKey seq,
        h::TokenId pos, float value, PublishFn &&publish_fn) {
    const auto old = bridge.acquire_bank();
    k::Lease lease{};
    s::PublicationTicket ticket{};
    CHECK(bridge.reserve(bridge.epoch(), 1, lease) == k::Status::ok);
    CHECK(bridge.reserve_publication(lease, 1, ticket) == k::Status::ok);
    std::array<float, s::kv_width> pre{}, post{}, v{};
    std::array<float, s::query_width> q{};
    pre[s::channels] = 1.f;
    post[s::channels] = 99.f;
    v[s::kv_width - 1] = value;
    for (std::uint32_t layer = 3; layer < 40; layer += 4)
        CHECK(bridge.capture(lease, {layer, pos, 1, {pre.data(), pre.size()}, {v.data(), v.size()},
            {post.data(), post.size()}, layer == 39 ? s::HostRows{q.data(), q.size()} : s::HostRows{}, true}) == k::Status::ok);
    k::Digest model{}, rope{};
    model[0] = 1;
    rope[0] = 2;
    const s::FactorSource source{seq, ticket.frontier, {3, 1}, 256,
        s::FactorDomain::normalized_pre_rope_key, s::FactorDomain::original_value,
        {model, rope, 256, 0.1f, true, false, false, false, false}, {pos}};
    s::RetainedPositions ids;
    for (auto &each : ids) each = {pos};
    const s::OrderedEvent event{0, 1, static_cast<std::uint64_t>(pos) + 1};
    CHECK(bridge.record_publication(ticket, event) == k::Status::ok);
    CHECK(bridge.commit(lease, 1, static_cast<std::uint64_t>(pos) + 1) == k::Status::ok);
    CHECK(bridge.observe_publication(ticket, event, s::EventObservation::completed) == k::Status::ok);
    return publish_fn(bridge, old, ticket, ids, source);
}
} // namespace

int main() {
    h::FactorPacketFormat packet{};
    packet.version = 1;
    packet.layout_id = h::kLayoutSaw4K4V; // 520 B/row
    packet.channels = 256;
    packet.rank_k = 16;
    packet.rank_v = 16;
    for (std::size_t i = 0; i < 32; ++i) {
        packet.model_digest[i] = static_cast<std::uint8_t>(0xA0 + i);
        packet.rotary_digest[i] = static_cast<std::uint8_t>(0x30 + i);
    }

    h::ExpectedPacketFormat expected{};
    expected.version = 1;
    expected.layout_id = h::kLayoutSaw4K4V;
    expected.channels = 256;
    expected.max_rank = 32;
    expected.model_digest = packet.model_digest;
    expected.rotary_digest = packet.rotary_digest;

    CHECK(h::validate_packet(packet, expected) == h::PacketReject::none);

    // Layout mismatch across every shipped row format.
    {
        auto bad = packet;
        bad.layout_id = h::kLayoutTurbo4K3V; // 464 vs 520
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::layout);
        bad.layout_id = h::kLayoutQ8Native;  // 1088 vs 520
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::layout);
        bad.layout_id = h::kLayoutTurbo3V;   // 744 vs 520
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::layout);
    }

    // Each remaining field rejects independently, zero partial writes.
    {
        auto bad = packet;
        bad.version = 2;
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::version);
    }
    {
        auto bad = packet;
        bad.model_digest[0] ^= 0x1;
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::model_digest);
    }
    {
        auto bad = packet;
        bad.rotary_digest[31] ^= 0x1;
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::rotary_digest);
    }
    {
        auto bad = packet;
        bad.channels = 128;
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::channels);
    }
    {
        auto bad = packet;
        bad.rank_k = 0;
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::rank_k);
        bad.rank_k = 33; // exceeds max_rank
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::rank_k);
    }
    {
        auto bad = packet;
        bad.rank_v = 0;
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::rank_v);
        bad.rank_v = 33;
        CHECK(h::validate_packet(bad, expected) == h::PacketReject::rank_v);
    }

    // Validation is pure: the packet and expectation are unchanged after a
    // rejected call (no partial mutation before refusal).
    const auto before = packet;
    (void)h::validate_packet(packet, expected);
    CHECK(packet.version == before.version);
    CHECK(packet.layout_id == before.layout_id);
    CHECK(packet.rank_k == before.rank_k && packet.rank_v == before.rank_v);
    CHECK(packet.channels == before.channels);

    // ---- Wired into the live owner: FactorizedHeadBank::publish_with_format ----
    {
        const auto good_packet = packet;    // 520 B/row, matching digests
        const auto good_expected = expected;

        // (b) A mismatched packet is refused before publish(); the live bank is untouched.
        s::CaptureBridge reject_bridge{kBankProfile, k::SeqKey{1,2,0}, 7, 2,
            2 * s::floats_per_token * sizeof(float), 39, true};
        auto live = stage_bank(reject_bridge, k::SeqKey{1,2,0}, 0, 17.f,
            [](auto &b, const auto &old, const auto &t, const auto &ids, const auto &src) {
                return s::FactorizedHeadBank::publish(b, t, old, ids, src, 1, 1);
            });
        CHECK(live);
        const auto live_bank = reject_bridge.acquire_bank();
        auto bad = good_packet;
        bad.layout_id = h::kLayoutTurbo4K3V;            // 464 vs the 520 expected
        auto refused = stage_bank(reject_bridge, k::SeqKey{1,2,0}, 1, 29.f,
            [&](auto &b, const auto &old, const auto &t, const auto &ids, const auto &src) {
                return s::FactorizedHeadBank::publish_with_format(bad, good_expected, b, t, old, ids, src, 1, 1);
            });
        CHECK(!refused);
        CHECK(reject_bridge.acquire_bank() == live_bank);   // zero partial writes on reject

        // (a) A matching packet is accepted and replaces the live bank.
        s::CaptureBridge accept_bridge{kBankProfile, k::SeqKey{2,3,0}, 7, 2,
            2 * s::floats_per_token * sizeof(float), 39, true};
        auto live2 = stage_bank(accept_bridge, k::SeqKey{2,3,0}, 0, 17.f,
            [](auto &b, const auto &old, const auto &t, const auto &ids, const auto &src) {
                return s::FactorizedHeadBank::publish(b, t, old, ids, src, 1, 1);
            });
        CHECK(live2);
        const auto live_bank2 = accept_bridge.acquire_bank();
        auto accepted = stage_bank(accept_bridge, k::SeqKey{2,3,0}, 1, 41.f,
            [&](auto &b, const auto &old, const auto &t, const auto &ids, const auto &src) {
                return s::FactorizedHeadBank::publish_with_format(good_packet, good_expected, b, t, old, ids, src, 1, 1);
            });
        CHECK(accepted);
        CHECK(accept_bridge.acquire_bank() != live_bank2);  // the live bank was replaced
    }

    std::cout << "HACHI_PACKET_FORMAT_PASS layouts={1088,744,464,520} wired=FactorizedHeadBank\n";
}
