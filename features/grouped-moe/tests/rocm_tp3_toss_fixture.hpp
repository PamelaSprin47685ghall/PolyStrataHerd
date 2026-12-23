#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace tp3_toss::fixture {
constexpr int cards = 3, rows = 4, used = 8, channels = 4, dim = 2048;
constexpr int elements = rows * dim, streams = rows * channels, segments = 8 * channels;
constexpr uint32_t poison = 0xffc12345u;

inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class T> struct alignas(64) Guarded {
    uint32_t before[16];
    T value;
    uint32_t after[16];

    void initialize() {
        std::fill_n(before, 16, poison);
        std::fill_n(after, 16, poison);
    }
    void check() const {
        for (int i = 0; i < 16; ++i)
            require(before[i] == poison && after[i] == poison, "damaged guard");
    }
};

// Synthetic output of one joint R4 projection. All ranks use the same eight
// unfiltered IDs in each row. Filtering never packs the surviving slots.
struct Inputs {
    float d[elements * used], fo[elements], sg[rows], weights[rows * used];
    int32_t ids[rows * used];
    float injection[streams], norm[channels * dim];
};
struct Outputs {
    float residual[streams * dim], xn[streams * dim];
    uint32_t parts[streams * 320], codes[segments * dim / 4];
    float scales[segments];
    uint32_t sums[segments];
};
struct Frame {
    Guarded<Inputs> input;
    Guarded<Outputs> output;
};

// With zero shared gate logits, zero shared products and unit GR gates,
// the second row has an independent, CPU-reproducible FP16 reference.
inline float sentinel(int rank, int seed, int col) {
    constexpr float cases[3][3] = {
        {2048.f, -2048.f, 0x1p-14f}, {70000.f, -70000.f, 1.f}, {1.00048828125f, -1.00146484375f, 0.f}};
    if (col < 3)
        return cases[col][rank];
    return ((col * 337 + rank * 113 + 97 * seed) % 4093 - 2046) / 512.f;
}

inline _Float16 expected(int rank, int seed, int col) {
    return _Float16(std::clamp(sentinel(rank, seed, col), -65504.f, 65504.f));
}

inline void fill_frame(Frame &f, int rank, int seed, const unsigned char *mask) {
    f.input.initialize();
    f.output.initialize();
    auto &x = f.input.value;
    auto &y = f.output.value;
    // Leave the unused partial workspace and all padding poisoned.
    std::fill_n(y.parts, streams * 320, poison);
    std::fill_n(y.codes, segments * dim / 4, poison);
    std::fill_n(y.scales, segments, std::bit_cast<float>(poison));
    std::fill_n(y.sums, segments, poison);
    for (int r = 0; r < rows; ++r) {
        const bool edge = !mask && r < 2;
        x.sg[r] = rank == 2 ? NAN : edge ? 0.f : float(r + seed % 9 - 5) / 3.f;
        for (int i = 0; i < dim; ++i)
            x.fo[r * dim + i] = rank == 2 ? NAN : edge ? 0.f : ((i + seed + rank * 13) % 83 - 41) / 29.f;
        for (int k = 0; k < used; ++k) {
            const int a = r * used + k;
            // After joint DOWN the combiner reads D by slot, not by expert
            // ID. Preserve the recorded owner and position, not the ID.
            const int rem = (rank + 1) % cards;
            const int eid = mask ? cards * k + rem : r == 2 ? 3 * k + seed % 3 : (k + seed) % 240;
            const bool mine = mask ? (mask[r * cards + rank] & (1u << k)) != 0 : eid % cards == rem;
            x.ids[a] = mine ? eid : -1;
            x.weights[a] = mine ? (edge && r == 1 ? .125f : float(8 - k) / 36.f) : 0.f;
            for (int i = 0; i < dim; ++i) {
                float value = ((i * 71 + a * 173 + seed * 97) % 1031 - 515) / 243.f;
                if (edge && r == 0)
                    value = 0.f;
                if (edge && r == 1)
                    value = k < 3 ? 8.f * sentinel(rank, seed, i) : 0.f;
                x.d[a * dim + i] = mine ? value : NAN;
            }
        }
    }
    for (int i = 0; i < streams; ++i)
        x.injection[i] = !mask && i < 8 ? 0.f : float(i + seed % 7 - 12) / 4.f;
    for (int i = 0; i < channels * dim; ++i)
        x.norm[i] = ((i * 37 + seed) % 367 - 183) / 121.f;
    for (int i = 0; i < streams * dim; ++i) {
        y.xn[i] = std::bit_cast<float>(poison);
        y.residual[i] = !mask && i < 8 * dim ? 0.f : ((i * 7 + seed) % 251 - 125) / 83.f;
    }
}

inline void prepare(Frame &f, int rank, int seed) { fill_frame(f, rank, seed, nullptr); }

inline void prepare_masked(Frame &f, int rank, int seed, const unsigned char *mask) {
    require(mask && rank >= 0 && rank < cards, "invalid R4 route view");
    for (int r = 0; r < rows; ++r) {
        const auto *m = mask + r * cards;
        require((m[0] | m[1] | m[2]) == 255 && m[0] + m[1] + m[2] == 255, "invalid R4 ownership");
    }
    fill_frame(f, rank, seed, mask);
}

inline void verify(const Frame &f, int seed, bool recorded) {
    f.input.check();
    f.output.check();
    const auto &y = f.output.value;
    for (auto v : y.parts)
        require(v == poison, "partial workspace overwritten");
    for (int i = 0; i < streams * dim; ++i) {
        require(std::isfinite(y.residual[i]) && std::isfinite(y.xn[i]), "missing or nonfinite output");
        if (recorded) continue;
        if (i < 4 * dim)
            require(y.residual[i] == 0.f && y.xn[i] == 0.f, "nonzero first row");
        else if (i < 8 * dim) {
            const int c = i % dim;
            const float ref = (float(expected(0, seed, c)) + float(expected(1, seed, c))) + float(expected(2, seed, c));
            require(y.residual[i] == ref, "wrong FP16 reduction order, clamping or rounding");
        }
    }
    for (int s = 0; s < segments; ++s) {
        const int row = s % 8;
        const auto *code = y.codes + s * (dim / 4);
        if (row >= rows) {
            require(y.sums[s] == poison && std::bit_cast<uint32_t>(y.scales[s]) == poison, "metadata padding written");
            for (int i = 0; i < dim / 4; ++i)
                require(code[i] == poison, "code padding written");
            continue;
        }
        uint32_t sum = 0;
        for (int i = 0; i < dim; ++i) {
            const auto v = reinterpret_cast<const unsigned char *>(code)[i];
            require(v && (recorded || row || v == 128), "bad biased code");
            sum += v;
        }
        require(sum == y.sums[s] && std::isfinite(y.scales[s]) &&
                    (recorded || row ? y.scales[s] > 0 : y.scales[s] == 0),
                "bad scale or code sum");
    }
}
} // namespace tp3_toss::fixture
