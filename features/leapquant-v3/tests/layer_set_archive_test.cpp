#include "layer_set_archive.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace r = herd::leapquant::sage::probe::cold_retention;
namespace ca = herd::leapquant::sage::probe::cold_archive;
namespace la = herd::leapquant::sage::probe::layer_set_archive;

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " << #x << '\n'; std::abort(); } } while (false)

// Test-only deterministic 32-byte fold. Not cryptographic; the codec only
// needs encode and validate to agree on the same Digest function.
static r::Pin sha_test(la::View raw) {
    r::Pin out{};
    std::uint64_t h[4] = {0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full,
                          0x165667b19e3779f9ull, 0x85ebca77c2b2ae63ull};
    for (std::size_t i = 0; i < raw.size(); ++i) {
        h[i & 3] ^= raw[i];
        h[i & 3] *= 0x00000100000001b3ull;
        h[(i + 1) & 3] += h[i & 3] >> 7;
    }
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 8; ++j)
            out[static_cast<std::size_t>(k * 8 + j)] =
                static_cast<std::uint8_t>(h[k] >> (8 * j));
    return out;
}

static void fill_float(std::vector<std::uint8_t>& b, std::size_t at, float v) {
    std::memcpy(b.data() + at, &v, sizeof(float));
}

static la::LayerSubject make_subject(std::uint32_t layer) {
    la::LayerSubject s{};
    s.id.model.fill(0);
    s.id.model[0] = 0x42;
    s.id.model[1] = static_cast<std::uint8_t>(0x10 + layer);
    s.id.run = 1;
    s.id.generation = 1;
    s.id.layer = layer;
    s.id.position = 19;
    s.source.fill(0);
    s.source[0] = 0x51;
    s.source[1] = static_cast<std::uint8_t>(layer);
    s.trajectory.fill(0);
    s.trajectory[0] = 0x71;
    s.trajectory[1] = static_cast<std::uint8_t>(layer);
    return s;
}

// Exact past is finite arbitrary float data; the matrix block is all-zero so
// the per-head codec factorizes trivially and 30-layer encoding stays fast.
static la::Bytes make_dense() {
    la::Bytes d(ca::r::dense_bytes, 0);
    for (std::size_t i = 0; i < ca::r::exact_past; i += 4)
        fill_float(d, i, static_cast<float>(i % 7) * 0.25f);
    return d;
}

int main() {
    std::vector<la::LayerSubject> subjects;
    subjects.reserve(la::kGdnLayers);
    for (std::uint32_t i = 0; i < la::kGdnLayers; ++i)
        subjects.push_back(make_subject(i));
    la::require_full_layer_set(subjects);

    std::vector<la::Bytes> dense_layers;
    dense_layers.reserve(la::kGdnLayers);
    for (std::size_t i = 0; i < la::kGdnLayers; ++i)
        dense_layers.push_back(make_dense());

    auto frames = la::encode_layer_set(dense_layers, subjects, sha_test);
    CHECK(frames.size() == la::kGdnLayers);
    std::size_t total = 0;
    for (const auto& f : frames) {
        CHECK(f.size() == la::kLayerArchiveBytes);
        total += f.size();
    }
    CHECK(total == la::kLayerSetArchiveBytes);
    static_assert(la::kLayerSetDenseBytes == 30ull * 2195456ull);

    std::vector<r::Pin> archive_pins;
    std::vector<r::Pin> past_pins;
    archive_pins.reserve(la::kGdnLayers);
    past_pins.reserve(la::kGdnLayers);
    for (std::size_t i = 0; i < la::kGdnLayers; ++i) {
        archive_pins.push_back(sha_test(frames[i]));
        past_pins.push_back(sha_test(la::View(dense_layers[i]).first(ca::r::exact_past)));
    }

    std::vector<la::View> frame_views;
    frame_views.reserve(la::kGdnLayers);
    for (const auto& f : frames) frame_views.push_back(f);

    auto decoded = la::decode_layer_set(frame_views, subjects, archive_pins, past_pins, sha_test);
    CHECK(decoded.size() == la::kGdnLayers);
    for (std::size_t layer = 0; layer < la::kGdnLayers; ++layer) {
        CHECK(decoded[layer].size() == ca::r::dense_bytes);
        CHECK(std::equal(dense_layers[layer].begin(),
                         dense_layers[layer].begin() + ca::r::exact_past,
                         decoded[layer].begin()));
    }

    auto rejects = [&](auto&& fn) {
        try { fn(); } catch (const std::exception&) { return true; }
        return false;
    };

    // duplicate layer
    CHECK(rejects([&] {
        auto bad = subjects;
        bad[1].id.layer = 0;
        (void)la::encode_layer_set(dense_layers, bad, sha_test);
    }));
    // missing layer (short set)
    CHECK(rejects([&] {
        std::vector<la::LayerSubject> bad(subjects.begin(), subjects.end() - 1);
        (void)la::encode_layer_set(dense_layers, bad, sha_test);
    }));
    // out-of-range layer
    CHECK(rejects([&] {
        auto bad = subjects;
        bad[0].id.layer = static_cast<std::uint32_t>(la::kGdnLayers);
        (void)la::encode_layer_set(dense_layers, bad, sha_test);
    }));
    // run overflow guard
    CHECK(rejects([&] {
        auto bad = subjects;
        bad[0].id.run = UINT64_MAX;
        (void)la::encode_layer_set(dense_layers, bad, sha_test);
    }));
    // cross-layer swap: layer-1 frame decoded against layer-0 subject
    CHECK(rejects([&] {
        auto swapped = frame_views;
        std::swap(swapped[0], swapped[1]);
        (void)la::decode_layer_set(swapped, subjects, archive_pins, past_pins, sha_test);
    }));
    // single-bit header corruption
    CHECK(rejects([&] {
        auto corrupted = frames;
        corrupted[0][0] ^= 1;
        std::vector<la::View> views;
        for (const auto& f : corrupted) views.push_back(f);
        (void)la::decode_layer_set(views, subjects, archive_pins, past_pins, sha_test);
    }));
    // trailing byte truncation
    CHECK(rejects([&] {
        auto cut = frames;
        cut[0].pop_back();
        std::vector<la::View> views;
        for (const auto& f : cut) views.push_back(f);
        (void)la::decode_layer_set(views, subjects, archive_pins, past_pins, sha_test);
    }));
    // outer archive pin mismatch on one layer
    CHECK(rejects([&] {
        auto bad_pins = archive_pins;
        bad_pins[0][0] ^= 1;
        (void)la::decode_layer_set(frame_views, subjects, bad_pins, past_pins, sha_test);
    }));
    // independently accepted past differs from archive past
    CHECK(rejects([&] {
        auto bad_past = past_pins;
        bad_past[0][0] ^= 1;
        (void)la::decode_layer_set(frame_views, subjects, archive_pins, bad_past, sha_test);
    }));
    // reserved -128 residual code in head 0. Re-pin both the payload pin and
    // the outer archive pin so ONLY the internal syntax guard can reject it
    // (the outer digest path is exercised separately above).
    CHECK(rejects([&] {
        auto tampered = frames;
        const std::size_t codes0 = ca::r::header_bytes + ca::r::exact_past +
            8 /*quant_scale*/ + 128 * 8 /*row_scales*/ + 2 * 128 * 8 /*left*/ +
            2 * 128 * 8 /*right*/;
        tampered[0][codes0] = 128;
        ca::pin(tampered[0], 128,
                sha_test(la::View(tampered[0]).subspan(ca::r::header_bytes)));
        auto pins = archive_pins;
        pins[0] = sha_test(tampered[0]);
        std::vector<la::View> views;
        for (const auto& f : tampered) views.push_back(f);
        (void)la::decode_layer_set(views, subjects, pins, past_pins, sha_test);
    }));

    std::cout << "LEAP_LAYER_SET_ARCHIVE_PASS layers=" << la::kGdnLayers
              << " archive_bytes=" << la::kLayerSetArchiveBytes
              << " dense_bytes=" << la::kLayerSetDenseBytes
              << " rejects=9\n";
    return 0;
}
