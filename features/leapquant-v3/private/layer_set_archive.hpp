#pragma once

// 30-layer GDN cold-archive aggregation over the single-layer cold_archive
// codec. Host-only: no GPU, no upstream edits, no strata-poly linkage.
//
// The single-layer codec pins geometry {1,256,0,32,128,128,3,2,2,1}; Sage-A1.5
// has 30 GDN layers, each holding H=32 recursive heads of D=128. This header
// reuses that codec per layer and adds cross-layer framing/validation:
//   * layer index in [0, kGdnLayers) is folded into the per-layer `run` so a
//     frame can only validate against the subject of its own layer (cross-layer
//     swap is rejected by the outer codec's endpoint check);
//   * duplicate / missing / out-of-range layers are rejected before encoding;
//   * every layer keeps an independent magic, geometry, payload pin and digest.
#include "cold_archive.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace herd::leapquant::sage::probe::layer_set_archive {

namespace r = cold_retention;
namespace ca = cold_archive;

inline constexpr std::size_t kGdnLayers = 30;
inline constexpr std::size_t kLayerArchiveBytes = r::archive_bytes;
inline constexpr std::size_t kLayerDenseBytes = r::dense_bytes;
inline constexpr std::size_t kLayerSetArchiveBytes = kGdnLayers * kLayerArchiveBytes;
inline constexpr std::size_t kLayerSetDenseBytes = kGdnLayers * kLayerDenseBytes;
static_assert(kLayerArchiveBytes == 786944);
static_assert(kLayerDenseBytes == 2195456);
static_assert(kLayerSetArchiveBytes == 30ull * 786944ull);   // 23,608,320 B
static_assert(kLayerSetDenseBytes == 30ull * 2195456ull);    // 65,863,680 B

using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;
using Digest = r::Pin (*)(View);

struct LayerId {
    r::Pin model{};
    std::uint64_t run = 0, generation = 0;
    std::uint32_t layer = 0;     // [0, kGdnLayers)
    std::uint32_t position = 0;  // [19, 127], even (codec endpoint window)
};

struct LayerSubject {
    LayerId id;
    r::Pin source{}, trajectory{};
};

inline bool nonzero_pin(const r::Pin& p) noexcept {
    return std::any_of(p.begin(), p.end(), [](auto x) { return x != 0; });
}

inline bool valid_layer(const LayerId& id) noexcept {
    return nonzero_pin(id.model) && id.run && id.generation &&
        id.layer < kGdnLayers && id.position >= 19 && id.position <= 127 &&
        (id.position - 19) % 2 == 0;
}

inline void validate_layer(const LayerSubject& s) {
    ca::need(valid_layer(s.id) && nonzero_pin(s.source) && nonzero_pin(s.trajectory),
             "unsupported layer-set archive subject");
    // to_single folds the layer index into run; require no overflow.
    ca::need(s.id.run <= (UINT64_MAX - (kGdnLayers - 1)) / kGdnLayers,
             "layer-set run overflow");
}

// Downgrade a 30-layer subject to the single-layer codec's endpoint shape.
// The layer index is folded into `run`: a frame encoded for layer L carries
// run = base*30 + L, so decoding it against another layer's subject fails the
// codec endpoint compare instead of silently applying the wrong history.
inline ca::Subject to_single(const LayerSubject& s) {
    validate_layer(s);
    ca::Subject t{};
    t.key.model = s.id.model;
    t.key.run = s.id.run * kGdnLayers + s.id.layer;
    t.key.generation = s.id.generation;
    t.key.layer = 0;
    t.key.position = s.id.position;
    t.source = s.source;
    t.trajectory = s.trajectory;
    return t;
}

inline Bytes encode_layer(View dense, const LayerSubject& subject, Digest sha) {
    return ca::encode(dense, to_single(subject), sha);
}

inline View validate_layer_frame(View frame, const LayerSubject& subject,
                                 const r::Pin& expected_archive, Digest sha) {
    return ca::validate_frame(frame, to_single(subject), expected_archive, sha);
}

inline Bytes decode_layer(View frame, const LayerSubject& subject,
                          const r::Pin& expected_archive, const r::Pin& expected_past,
                          Digest sha) {
    return ca::decode(frame, to_single(subject), expected_archive, expected_past, sha);
}

inline void require_full_layer_set(std::span<const LayerSubject> subjects) {
    ca::need(subjects.size() == kGdnLayers,
             "layer set must cover all GDN layers");
    std::array<bool, kGdnLayers> seen{};
    for (const auto& s : subjects) {
        validate_layer(s);
        ca::need(!seen[s.id.layer], "duplicate layer in layer set");
        seen[s.id.layer] = true;
    }
    ca::need(std::all_of(seen.begin(), seen.end(), [](bool x) { return x; }),
             "missing layer in layer set");
}

inline std::vector<Bytes> encode_layer_set(std::span<const Bytes> dense_layers,
                                           std::span<const LayerSubject> subjects,
                                           Digest sha) {
    require_full_layer_set(subjects);
    ca::need(dense_layers.size() == kGdnLayers,
             "layer set must supply all dense layers");
    std::vector<Bytes> frames;
    frames.reserve(kGdnLayers);
    for (std::size_t i = 0; i < kGdnLayers; ++i)
        frames.push_back(encode_layer(dense_layers[i], subjects[i], sha));
    return frames;
}

inline std::vector<Bytes> decode_layer_set(std::span<const View> frames,
                                           std::span<const LayerSubject> subjects,
                                           std::span<const r::Pin> archive_pins,
                                           std::span<const r::Pin> past_pins,
                                           Digest sha) {
    require_full_layer_set(subjects);
    ca::need(frames.size() == kGdnLayers && archive_pins.size() == kGdnLayers &&
                 past_pins.size() == kGdnLayers,
             "layer set must supply all frames and pins");
    std::vector<Bytes> dense;
    dense.reserve(kGdnLayers);
    for (std::size_t i = 0; i < kGdnLayers; ++i)
        dense.push_back(decode_layer(frames[i], subjects[i], archive_pins[i], past_pins[i], sha));
    return dense;
}

} // namespace herd::leapquant::sage::probe::layer_set_archive
