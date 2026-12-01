#include "hachiware/sage_capture_bridge.hpp"

#include <iostream>
#include <limits>

namespace h = herd::hachiware;
namespace s = h::sage;
namespace k = herd::kv;
#define CHECK(expr) do { if (!(expr)) { std::cerr << __LINE__ << ": " #expr "\n"; return 1; } } while (false)

h::ActiveBank bank(std::uint64_t generation, k::Epoch e) {
    h::ActiveBank b{generation, e.revision, e.committed, {}};
    for (std::uint32_t l = 3; l < 40; l += 4)
        for (std::uint32_t head = 0; head < 2; ++head)
            b.heads.push_back({{l, head}, 256, {0}, std::vector<double>(256), std::vector<double>(256)});
    return b;
}

int main() {
    s::Profile profile{40, 10, 16, 2, 256, true, true, false, false, false, false};
    constexpr auto payload = s::floats_per_token * sizeof(float);
    auto bad = profile;
    bad.graph = true;
    try { s::CaptureBridge reject(bad, {1, 2, 0}, 3, 4, 4 * payload, 7); CHECK(false); }
    catch (const std::invalid_argument&) {}
    try { s::CaptureBridge reject(profile, {1, 2, 0}, 3, 4, 4 * payload - 1, 7); CHECK(false); }
    catch (const std::length_error&) {}

    s::CaptureBridge bridge(profile, {1, 2, 0}, 3, 4, 4 * payload, 7);
    k::Lease trial{}, next{};
    CHECK(bridge.reserve(bridge.epoch(), 5, trial) == k::Status::limit);
    CHECK(bridge.reserve(bridge.epoch(), 2, trial) == k::Status::ok);
    CHECK(bridge.reserve(bridge.epoch(), 2, next) == k::Status::busy);
    s::KvRow out{};
    CHECK(bridge.read(3, 0, out) != k::Status::ok);
    CHECK(bridge.commit(trial, 1, 1) == k::Status::unvalidated);
    std::vector<float> kraw(2 * s::kv_width, 1), v(2 * s::kv_width, 2), knative(2 * s::kv_width, 3);
    std::vector<float> q(2 * s::query_width, 4);
    std::fill(q.begin() + s::query_width, q.end(), 55);
    auto make = [&](const k::Lease& l, std::uint32_t layer) {
        auto count = static_cast<std::size_t>(l.reserved.count);
        return s::LayerCapture{layer, l.reserved.first, count,
            {kraw.data(), count * s::kv_width}, {v.data(), count * s::kv_width},
            {knative.data(), count * s::kv_width},
            layer == 7 ? s::HostRows{q.data(), count * s::query_width} : s::HostRows{}, true};
    };
    auto bad_capture = make(trial, 3);
    bad_capture.stream_copy_complete = false;
    CHECK(bridge.capture(trial, bad_capture) == k::Status::unvalidated);
    bad_capture = make(trial, 3);
    ++bad_capture.first;
    CHECK(bridge.capture(trial, bad_capture) == k::Status::invalid);
    bad_capture = make(trial, 4);
    CHECK(bridge.capture(trial, bad_capture) == k::Status::invalid);
    bad_capture = make(trial, 7);
    --bad_capture.post_rope_anchor_q.count;
    CHECK(bridge.capture(trial, bad_capture) == k::Status::invalid);
    bad_capture = make(trial, 3);
    kraw.back() = std::numeric_limits<float>::infinity();
    CHECK(bridge.capture(trial, bad_capture) == k::Status::invalid);
    kraw.back() = 1;
    for (std::uint32_t l = 3; l < 40; l += 4)
        CHECK(bridge.capture(trial, make(trial, l)) == k::Status::ok);
    CHECK(bridge.capture(trial, make(trial, 7)) == k::Status::busy);
    CHECK(bridge.read(3, 0, out) != k::Status::ok);
    CHECK(bridge.commit(trial, 1, 2) == k::Status::invalid);
    CHECK(bridge.commit(trial, 1, 1) == k::Status::ok);
    CHECK(bridge.read(3, 0, out) == k::Status::ok);
    CHECK(out.normalized_pre_rope_k[0] == 1 && out.original_v[0] == 2 && out.native_post_rope_k[0] == 3);
    CHECK(bridge.read(3, 1, out) != k::Status::ok);
    std::array<float, s::query_width> anchor{};
    std::uint64_t pos = 10;
    CHECK(bridge.last_anchor_query(pos, anchor) == k::Status::ok && pos == 0 && anchor.back() == 4);
    CHECK(!bridge.initialize_bank(bank(5, bridge.epoch())));
    CHECK(bridge.initialize_bank(bank(2, bridge.epoch())));
    const auto previous = bridge.acquire_bank();
    CHECK(previous && previous->visible_exclusive == 1);

    CHECK(bridge.reserve(bridge.epoch(), 1, next) == k::Status::ok);
    CHECK(bridge.capture(trial, make(trial, 3)) == k::Status::stale);
    auto intended = k::Epoch{3, 2, 2};
    CHECK(!bridge.publish(previous, bank(2, intended)));
    CHECK(bridge.acquire_bank() == previous);
    kraw[0] = 9;
    for (std::uint32_t l = 3; l < 40; l += 4)
        CHECK(bridge.capture(next, make(next, l)) == k::Status::ok);
    CHECK(bridge.commit(next, 1, 2) == k::Status::ok);
    CHECK(bridge.read(3, 0, out) == k::Status::ok && out.normalized_pre_rope_k[0] == 1);
    CHECK(bridge.read(3, 1, out) == k::Status::ok && out.normalized_pre_rope_k[0] == 9);
    CHECK(!bridge.publish(previous, bank(4, intended)));
    CHECK(bridge.publish(previous, bank(2, intended)));
    CHECK(!bridge.publish(previous, bank(2, intended)));
    CHECK(previous->visible_exclusive == 1 && bridge.acquire_bank()->visible_exclusive == 2);
    CHECK(bridge.reserve(bridge.epoch(), 1, next) == k::Status::ok);
    CHECK(bridge.discard(next, true) == k::Status::ok);
    CHECK(bridge.read(3, 0, out) == k::Status::poisoned);
    CHECK(!bridge.acquire_bank() && bridge.reserve(bridge.epoch(), 1, trial) == k::Status::poisoned);
    return 0;
}
