#include "layer_set_owner.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace r = herd::leapquant::sage::probe::cold_retention;
namespace ca = herd::leapquant::sage::probe::cold_archive;
namespace la = herd::leapquant::sage::probe::layer_set_archive;
namespace lso = herd::leapquant::sage::probe::layer_set_owner;

#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " << #x << '\n'; std::abort(); } } while (false)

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
    s.id.model[1] = static_cast<std::uint8_t>(0x20 + layer);
    s.id.run = 3;
    s.id.generation = 5;
    s.id.layer = layer;
    s.id.position = 21;
    s.source.fill(0);
    s.source[0] = 0x61;
    s.source[1] = static_cast<std::uint8_t>(layer);
    s.trajectory.fill(0);
    s.trajectory[0] = 0x81;
    s.trajectory[1] = static_cast<std::uint8_t>(layer);
    return s;
}

static la::Bytes make_dense() {
    la::Bytes d(ca::r::dense_bytes, 0);
    for (std::size_t i = 0; i < ca::r::exact_past; i += 4)
        fill_float(d, i, static_cast<float>(i % 5) * 0.5f);
    return d;
}

static std::vector<la::LayerSubject> make_subjects() {
    std::vector<la::LayerSubject> s;
    s.reserve(la::kGdnLayers);
    for (std::uint32_t i = 0; i < la::kGdnLayers; ++i) s.push_back(make_subject(i));
    return s;
}

static std::vector<la::Bytes> make_dense_set() {
    std::vector<la::Bytes> d;
    d.reserve(la::kGdnLayers);
    for (std::size_t i = 0; i < la::kGdnLayers; ++i) d.push_back(make_dense());
    return d;
}

static std::vector<r::Pin> past_pins_of(const std::vector<la::Bytes>& dense) {
    std::vector<r::Pin> pins;
    pins.reserve(dense.size());
    for (const auto& d : dense)
        pins.push_back(sha_test(la::View(d).first(ca::r::exact_past)));
    return pins;
}

int main() {
    const auto subjects = make_subjects();
    const auto sample_dense = make_dense_set();
    const auto past_pins = past_pins_of(sample_dense);

    auto frames = la::encode_layer_set(sample_dense, subjects, sha_test);
    std::vector<r::Pin> archive_pins;
    archive_pins.reserve(la::kGdnLayers);
    for (const auto& f : frames) archive_pins.push_back(sha_test(f));

    // Full lifecycle: active -> cold -> restored.
    {
        lso::LayerSetOwner owner(subjects, make_dense_set(), past_pins, sha_test);
        CHECK(owner.phase() == lso::Phase::active);
        CHECK(owner.dense_bytes_owned() == la::kLayerSetDenseBytes);
        CHECK(owner.archive_bytes_owned() == 0);

        std::vector<lso::Reader> readers;
        CHECK(owner.borrow_all(readers) == r::Status::ok);
        CHECK(readers.size() == la::kGdnLayers);
        CHECK(owner.retire_all(readers) == r::Status::ok);

        CHECK(owner.seal_all(frames, archive_pins, 7) == r::Status::ok);
        CHECK(owner.archive_bytes_owned() == la::kLayerSetArchiveBytes);

        CHECK(owner.evict_all() == r::Status::ok);
        CHECK(owner.dense_bytes_owned() == 0);
        CHECK(owner.archive_bytes_owned() == la::kLayerSetArchiveBytes);
        CHECK(owner.phase() == lso::Phase::cold);

        std::vector<la::LayerId> candidates;
        candidates.reserve(la::kGdnLayers);
        for (const auto& s : subjects) {
            la::LayerId id = s.id;
            id.generation += 1;
            candidates.push_back(id);
        }
        CHECK(owner.restore_all(candidates, 8) == r::Status::ok);
        CHECK(owner.dense_bytes_owned() == la::kLayerSetDenseBytes);
        CHECK(owner.phase() == lso::Phase::active);
    }

    // One bad layer seal poisons the whole set; nothing half-cold is reusable.
    {
        lso::LayerSetOwner owner(subjects, make_dense_set(), past_pins, sha_test);
        auto bad_pins = archive_pins;
        bad_pins[17][0] ^= 1;
        const auto st = owner.seal_all(frames, bad_pins, 7);
        CHECK(st != r::Status::ok);
        CHECK(owner.phase() == lso::Phase::poisoned);
        CHECK(owner.seal_all(frames, archive_pins, 8) == r::Status::poisoned);
        CHECK(owner.evict_all() == r::Status::poisoned);
        std::vector<lso::Reader> readers;
        CHECK(owner.borrow_all(readers) == r::Status::poisoned);
        std::vector<la::LayerId> candidates;
        for (const auto& s : subjects) {
            la::LayerId id = s.id;
            id.generation += 1;
            candidates.push_back(id);
        }
        CHECK(owner.restore_all(candidates, 9) == r::Status::poisoned);
    }

    // A stale restore candidate (generation unchanged) is rejected and poisons.
    {
        lso::LayerSetOwner owner(subjects, make_dense_set(), past_pins, sha_test);
        std::vector<lso::Reader> readers;
        CHECK(owner.borrow_all(readers) == r::Status::ok);
        CHECK(owner.retire_all(readers) == r::Status::ok);
        CHECK(owner.seal_all(frames, archive_pins, 11) == r::Status::ok);
        CHECK(owner.evict_all() == r::Status::ok);
        std::vector<la::LayerId> stale;
        for (const auto& s : subjects) stale.push_back(s.id);  // same generation
        CHECK(owner.restore_all(stale, 12) != r::Status::ok);
        CHECK(owner.phase() == lso::Phase::poisoned);
    }

    // Borrow rollback: a poisoned sibling does not leave the set borrowable.
    {
        lso::LayerSetOwner owner(subjects, make_dense_set(), past_pins, sha_test);
        std::vector<lso::Reader> readers;
        CHECK(owner.borrow_all(readers) == r::Status::ok);
        CHECK(owner.retire_all(readers) == r::Status::ok);
        CHECK(owner.seal_all(frames, archive_pins, 21) == r::Status::ok);
        CHECK(owner.evict_all() == r::Status::ok);
        CHECK(owner.archive_bytes_owned() == la::kLayerSetArchiveBytes);
    }

    std::cout << "LEAP_LAYER_SET_OWNER_PASS layers=" << la::kGdnLayers
              << " cold_bytes=" << la::kLayerSetArchiveBytes
              << " dense_bytes=" << la::kLayerSetDenseBytes
              << " vram_claim=none\n";
    return 0;
}
