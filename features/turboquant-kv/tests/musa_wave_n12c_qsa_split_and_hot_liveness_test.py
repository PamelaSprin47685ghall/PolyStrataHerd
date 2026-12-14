#!/usr/bin/env python3
"""Run the production QSA split scheduler and hot-tail scans on a host CTA."""

import hashlib
import json
import os
import pathlib
import re
import runpy
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "attention_overhaul.hip"
CTA = ROOT / "features/grouped-moe/tests/musa_wave_n9b_down_single_tile_test.py"
RANGE = "ov_saw_split_range"
SCAN = "ov_saw_regq_hottail_scan"
WIN = "ov_saw_skinny_window_hot"
PAIR = "ov_saw_skinny_window2_hot"
DOT_HALF = "ov_saw_dot_s4_f4_half"
HOT_V = "ov_saw_accum_hot_v8_f4"


SUPPORT = r'''
#define __MUSA_BUILD__ 1
#include <climits>

struct uint2 { uint32_t x, y; };
struct alignas(16) float4 { float x, y, z, w; };
static float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
static float2 make_float2(float a, float b) { return {a, b}; }
static __half __ushort_as_half(uint16_t x) { return x; }
static uint16_t __half_as_ushort(__half x) { return x; }
static __half __float2half_rn(float x) {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}
static uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
// Only declared: the tested split entry points do not execute fused merge.
uint32_t atomicAdd(uint32_t*, uint32_t);
void __threadfence();
template <class T>
static T __shfl_xor(T v, int off, int width) {
    require((width == 16 || width == 32) && off < width, "invalid QSA shuffle width");
    return __shfl_xor_sync(0xffffffffu, v, off);
}

struct Bank {
    uintptr_t base;
    size_t entry_bytes;
    std::vector<int> counts;

    template <class T> explicit Bank(const std::vector<T>& data)
        : base(reinterpret_cast<uintptr_t>(data.data())), entry_bytes(sizeof(T)), counts(data.size()) {}
    void mark(uintptr_t addr, size_t width) {
        if (addr < base || addr - base >= counts.size() * entry_bytes) return;
        require(width == entry_bytes && (addr - base) % entry_bytes == 0, "misaligned KV read");
        ++counts[(addr - base) / entry_bytes];
    }
};
static std::vector<Bank> banks;
static void record_u4(const uint4* src) {
    for (auto& b : banks) b.mark(reinterpret_cast<uintptr_t>(src), sizeof(*src));
}
static uint16_t scale_load(const uint16_t* src) {
    for (auto& b : banks) b.mark(reinterpret_cast<uintptr_t>(src), sizeof(*src));
    return *src;
}
'''


WITNESS = r'''
using Wide = __int128;
struct Bounds { int begin, end; };
static Bounds interval(int n, int tile, int split, int splits) {
    const Wide tiles = (Wide(n) + tile - 1) / tile;
    auto edge = [&](int i) { return int(std::min(Wide(n), tiles * i / splits * tile)); };
    return {edge(split), edge(split + 1)};
}

template <int Tile>
static void check_intervals(void (*slice)(int, int, int, int&, int&)) {
    for (const int n : {0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129,
                        1279, 1280, 1281, 4096, INT_MAX}) {
        for (const int splits : {1, 2, 3, 7, 16, 64, 256}) {
            int covered = 0;
            for (int split = 0; split < splits; ++split) {
                int begin = -1, end = -1;
                slice(n, split, splits, begin, end);
                const auto ref = interval(n, Tile, split, splits);
                require(begin == ref.begin && end == ref.end, "split boundary differs from wide oracle");
                require(begin == covered && end >= begin && end <= n, "split coverage gap or overlap");
                covered = end;
            }
            require(covered == n, "split stopped before n");
        }
    }
}

constexpr int kvh = 2, heads = kvh * 8, dim = 256;
constexpr float q_scale = 0.08275f, guard = -112233.7f;
enum class DataPattern { ordinary, dot_carry, cold_scale };
constexpr int cold_scale_key = 62, cold_scale_head = 4;

static uint32_t scramble(int bank, int r, int h, int d) {
    uint32_t x = unsigned(1 + bank) * 0x861d7a11u ^ unsigned(r) * 0xd8399421u ^
                 unsigned(h) * 0x7ae12431u ^ unsigned(d) * 0x975e1245u;
    x ^= x >> 15;
    return x * 0x7fd1e99du;
}
static int nibble(int bank, int r, int h, int d, DataPattern pattern = DataPattern::ordinary) {
    if (bank == 0 && pattern == DataPattern::dot_carry) return d == 0 || d == 8 || d == 9;
    if (bank == 0 && pattern == DataPattern::cold_scale) return r == cold_scale_key && d % 16 == 0;
    return int(scramble(bank, r, h, d) % 15u) - 7;
}
static uint16_t scale_bits(int bank, int r, int h, int half, DataPattern pattern = DataPattern::ordinary) {
    if (bank == 0 && pattern == DataPattern::dot_carry) return 0x3c00u;
    if (bank == 0 && pattern == DataPattern::cold_scale) return half == 0 ? 0x21d7u : 0x23a1u;
    return uint16_t(0x1e10u + scramble(bank, r, h, half) % 0x1400u);
}
static uint16_t hot_bits(int bank, int slot, int h, int d) {
    const uint32_t x = scramble(bank + 9, slot, h, d);
    // Include half subnormals, large/small normals and both signs. The second
    // half of every lane's key differs from the first.
    return uint16_t(((x & 1u) << 15) | (d % 11 == 0 ? x % 1023u : 0x2500u + x % 0x1c00u));
}
static float from_half(uint16_t bits) {
    _Float16 x;
    std::memcpy(&x, &bits, sizeof(x));
    return float(x);
}

struct Kv {
    std::vector<uint4> cold[2], hot[2];
    std::vector<uint16_t> scales[2];
    explicit Kv(int n, DataPattern pattern) {
        for (int b = 0; b < 2; ++b) {
            cold[b].resize(n * kvh * 8);
            hot[b].resize(128 * kvh * 32);
            scales[b].resize(n * kvh * 2);
            auto* bytes = reinterpret_cast<uint8_t*>(cold[b].data());
            auto* half = reinterpret_cast<uint16_t*>(hot[b].data());
            for (int p = 0; p < n; ++p) {
                for (int h = 0; h < kvh; ++h) {
                    const int row = p * kvh + h;
                    for (int j = 0; j < dim; j += 2) {
                        const unsigned lo = unsigned(nibble(b, p, h, j, pattern)) & 15u;
                        const unsigned hi = unsigned(nibble(b, p, h, j + 1, pattern)) & 15u;
                        bytes[row * 128 + j / 2] = uint8_t(lo | (hi << 4));
                    }
                    for (int j = 0; j < 2; ++j) scales[b][row * 2 + j] = scale_bits(b, p, h, j, pattern);
                }
            }
            for (int p = 0; p < 128; ++p) {
                for (int h = 0; h < kvh; ++h) {
                    for (int j = 0; j < dim; ++j) half[(p * kvh + h) * dim + j] = hot_bits(b, p, h, j);
                }
            }
        }
    }
    void track() const {
        banks.clear();
        for (int b = 0; b < 2; ++b) {
            banks.emplace_back(cold[b]); banks.emplace_back(scales[b]); banks.emplace_back(hot[b]);
        }
    }
};

static float xor_sum(float* x, int n) {
    // At every stage, each partner pair has the same mathematical sum. Keep
    // the lower half, which contains lane 0's exact addition tree.
    for (int d = n / 2; d != 0; d /= 2)
        for (int j = 0; j < d; ++j) x[j] = x[j] + x[j + d];
    return x[0];
}
// No packed words, offset corrections, DP4A or shuffle emulation here:
// take the signed 128-dimensional inner products in the model's order.
static float q16_score(const float* q, int p, int kh, float query_scale) {
    float partial[2]{};
    for (int half = 0; half < 2; ++half) {
        const int base = half * 128;
        float am = 0.f;
        for (int d = base; d < base + 128; ++d) am = std::max(am, std::abs(q[d]));
        if (am == 0.f) continue;
        const float inv = 32767.f / am;
        int64_t dot = 0;
        for (int d = base; d < base + 128; ++d) {
            const int z = int(std::nearbyint(q[d] * inv));
            dot += int64_t(std::clamp(z, -32767, 32767)) * nibble(0, p, kh, d);
        }
        const float qs = am * (1.f / 32767.f) * query_scale;
        partial[half] = float(dot) * (qs * from_half(scale_bits(0, p, kh, half)));
    }
    return partial[0] + partial[1];
}

static float kv_value(int bank, int p, int kh, int d, bool hot, bool selected,
                      DataPattern pattern = DataPattern::ordinary) {
    if (hot) return from_half(hot_bits(bank, p % 128, kh, d));
    const float code = float(nibble(bank, p, kh, d, pattern));
    if (!selected && bank == 0) return code;
    const float v = code * from_half(scale_bits(bank, p, kh, d / 128, pattern));
    // Selected cold rows first join the FP16 tile, unlike the dense cold path.
    return selected ? float(static_cast<_Float16>(v)) : v;
}

static float score_of(const float* q, int p, int kh, bool hot, DataPattern pattern,
                      float query_scale, bool fused_first_xor, bool selected = false) {
    float x[16]{};
    for (int group = 0; group < 16; ++group) {
        for (int i = 0; i < 16; ++i) {
            const int d = group * 16 + i;
            const float k = kv_value(0, p, kh, d, hot, selected, pattern);
            x[group] = std::fma(k, q[d] * query_scale, x[group]);
        }
    }
    if (hot || selected) return xor_sum(x, 16);
    // Lane 0's tree only consumes the lower eight results of the first exchange.
    const float lo = from_half(scale_bits(0, p, kh, 0, pattern));
    const float hi = from_half(scale_bits(0, p, kh, 1, pattern));
    for (int i = 0; i < 8; ++i) {
        const float peer = x[i + 8] * hi;
        x[i] = fused_first_xor ? std::fma(x[i], lo, peer) : x[i] * lo + peer;
    }
    return xor_sum(x, 8);
}
static void scan_ref(const float* q, int kh, int n, Bounds b, float* rec, DataPattern pattern,
                     float query_scale, bool dp4a, const int32_t* ids = nullptr) {
    rec[0] = -INFINITY;
    rec[1] = 0.f;
    // Only the dense scan short-circuits on empty intervals. The selected
    // path always emits its accumulator, including a zero-count selection.
    if (!ids && b.begin == b.end) return;
    std::fill_n(rec + 2, dim, 0.f);
    const int cold_end = n / 64 * 64;
    for (int base = b.begin; base < b.end;) {
        const int hi = std::min(b.end, ids || base >= cold_end ? base + 4 : std::min(cold_end, base + 16));
        float dot[16];
        float peak = rec[0];
        for (int p = base; p < hi; ++p) {
            const int key = ids ? ids[p] : p;
            const bool hot = key >= cold_end;
            dot[p - base] = key < 0 ? -INFINITY : (!ids && !hot && dp4a)
                ? q16_score(q, key, kh, query_scale)
                : score_of(q, key, kh, hot, pattern, query_scale, false, ids != nullptr);
            peak = std::max(peak, dot[p - base]);
        }
        float w[32]{};
        if (peak != -INFINITY)
            for (int p = base; p < hi; ++p) w[p - base] = expf(dot[p - base] - peak);
        const float factor = peak == -INFINITY ? 1.f : expf(rec[0] - peak);
        for (int d = 0; d < dim; ++d) {
            float out = rec[d + 2] * factor;
            for (int p = base; p < hi; ++p) {
                const int key = ids ? ids[p] : p;
                const float v = key < 0 ? 0.f : kv_value(1, key, kh, d, key >= cold_end, ids != nullptr);
                out = std::fma(w[p - base], v, out);
            }
            rec[d + 2] = out;
        }
        rec[0] = peak;
        rec[1] = std::fma(rec[1], factor, xor_sum(w, 32));
        base = hi;
    }
}

struct Case {
    const char* name;
    int n0, room, splits, split, first, pair, kh;
    bool whole, indirect;
    DataPattern pattern = DataPattern::ordinary;
    float query_scale() const { return pattern == DataPattern::ordinary ? q_scale : 0x1p-4f; }
};
constexpr Case cancellation{"carry_into_high_half", 128, 2048, 16, 7, 2, 1, 1, false, true, DataPattern::dot_carry};
constexpr Case cold_rounding{"cold_xor8_rounding", 127, 1024, 16, 7, 0, 0, 0, false, true, DataPattern::cold_scale};
constexpr Case cases[] = {
    {"63_to_archive",    63, 1024, 16, 15, 0, 0, 0, false, false},
    {"64_to_hot",        64, 1024, 16, 15, 1, 0, 0, false, false},
    {"127_to_archive",  127, 1024, 16, 15, 1, 1, 1, false, true},
    {"128_wrap",        128, 1024, 16, 15, 0, 0, 1, false, true},
    {"288_same_whole",  288, 1024, 16, 15, 0, 0, 0, true, false},
    {"288_causal",      288, 1024, 16, 15, 0, 0, 0, false, false},
    {"1280_mixed",     1280, 2048, 16, 15, 2, 1, 1, false, true},
    {"one_empty",       16, 2048, 16,  7, 0, 0, 1, false, true},
    {"second_empty",    32, 2048, 16,  7, 1, 1, 0, false, true},
    {"cold_first_split",1280, 2048, 16, 0, 2, 1, 1, false, true},
    {"both_empty",     100, 2048, 16,  0, 0, 1, 1, false, false},
    {"clamped",        128,  128,  2,  1, 0, 0, 0, false, true},
    {"64_to_mixed",      64, 1024,  1,  0, 2, 1, 1, false, true},
    {"65_hot_pair",      65, 1024,  2,  1, 0, 0, 0, false, true},
    {"64_new_cold",      64, 1024, 16,  3, 0, 0, 1, false, false},
};

static void checked_reads(const Case& c, int lo, int hi) {
    std::vector<std::vector<int>> expected;
    for (const auto& bank : banks) expected.emplace_back(bank.counts.size());
    for (int t = lo; t < hi; ++t) {
        const int n = std::min(c.room, c.n0 + (c.whole ? 0 : t & 1));
        const auto rng = interval(n, 16, c.split, c.splits);
        for (int p = rng.begin; p < rng.end; ++p) {
            const bool hot = p >= n / 64 * 64;
            const int row = (hot ? p % 128 : p) * kvh + c.kh;
            for (int b = 0; b < 2; ++b) {
                if (hot) std::fill_n(expected[b * 3 + 2].begin() + row * 32, 32, 1);
                else {
                    std::fill_n(expected[b * 3].begin() + row * 8, 8, 1);
                    std::fill_n(expected[b * 3 + 1].begin() + row * 2, 2, 1);
                }
            }
        }
    }
    for (size_t j = 0; j < banks.size(); ++j)
        require(banks[j].counts == expected[j], "KV load footprint differs from union of live rows");
}

struct Args {
    Case c;
    const Kv& kv;
    const std::vector<float>& query;
    float* rec;
    int tokens;
    int stride;
    long long pos;
};
static const Args* args;

template<bool Dp4a> static void launch128() {
    const auto& [c, kv, query, rec, tokens, stride, pos] = *args;
    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false, Dp4a>(
        query.data(), reinterpret_cast<const uint8_t*>(kv.cold[0].data()), kv.scales[0].data(),
        reinterpret_cast<const uint8_t*>(kv.cold[1].data()), kv.scales[1].data(),
        reinterpret_cast<const uint16_t*>(kv.hot[0].data()), reinterpret_cast<const uint16_t*>(kv.hot[1].data()),
        rec, heads, kvh, c.indirect ? 0 : pos, c.indirect ? &pos : nullptr,
        c.room, c.first, tokens, c.whole, c.query_scale(), c.splits, stride, nullptr, nullptr);
}

template <auto Kernel>
static void launch256() {
    const auto& [c, kv, query, rec, tokens, stride, pos] = *args;
    Kernel(query.data(), reinterpret_cast<const uint8_t*>(kv.cold[0].data()), kv.scales[0].data(),
           reinterpret_cast<const uint8_t*>(kv.cold[1].data()), kv.scales[1].data(),
           reinterpret_cast<const uint16_t*>(kv.hot[0].data()), reinterpret_cast<const uint16_t*>(kv.hot[1].data()),
           rec, heads, kvh, c.indirect ? 0 : pos, c.indirect ? &pos : nullptr,
           c.room, c.first, tokens, c.whole, c.query_scale(), c.splits, stride);
}

template<bool Dp4a = false>
static void check_scan(const Case& c, void (*run_pair)(), bool compare_single) {
    const Kv kv(c.n0 + 1, c.pattern);
    const int tokens = c.pair * 2 + 2, t0 = c.pair * 2;
    const int stride = c.splits * kRecord;
    const long long pos = c.n0 - c.first - (c.whole ? tokens : t0 + 1);
    std::vector<float> q((c.first + tokens) * heads * dim);
    for (int t = 0; t < c.first + tokens; ++t)
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < dim; ++d) {
                const int v = int(scramble(2, t, h, d) % 263u) - 131;
                q[(t * heads + h) * dim + d] = std::ldexp(float(v) * 0.001787f, (h + t + d / 16) % 6);
            }
    for (int t = t0; t < tokens; ++t) {
        float* v = q.data() + ((c.first + t) * heads + c.kh * 8 + cold_scale_head) * dim;
        if constexpr (Dp4a) {
            // Make the two half-groups independent: one head is all zero, one
            // is neutral on just the first half, and one tests exact RN ties.
            float* first_head = v - cold_scale_head * dim;
            std::fill_n(first_head, dim + 128, 0.f);
            v[0] = 32767.f;
            v[1] = -32767.f;
            v[2] = 2.5f;
            v[3] = -3.5f;
            v[128] = -0x1p-10f;
            v[129] = 0x1p-11f;
            for (int d = 130; d < dim; ++d) v[d] *= 0x1p-14f;
        } else if (c.pattern == DataPattern::dot_carry) {
            // (big + -big) + 1 survives; big + (-big + 1) does not.
            std::fill_n(v, dim, 0.f);
            v[0] = 0x1p30f;
            v[8] = -v[0];
            v[9] = 16.f;
        } else if (c.pattern == DataPattern::cold_scale) {
            // The first XOR combines lanes whose 128-dim halves have different
            // scales. A contracted multiply-add changes the peak by one ULP.
            std::fill_n(v, dim, 0.f);
            v[0] = 16.f / 7.f;
            v[128] = 80.f / 17.f;
            const auto key = interval(std::min(c.room, c.n0 + (t & 1)), 16, c.split, c.splits);
            require(key.begin <= cold_scale_key && cold_scale_key < key.end,
                    "rounding key not in live split");
            require(score_of(v, cold_scale_key, c.kh, false, c.pattern, c.query_scale(), false) !=
                    score_of(v, cold_scale_key, c.kh, false, c.pattern, c.query_scale(), true),
                    "query does not distinguish premature FMA");
        }
    }
    constexpr int pad = 8;
    std::vector<float> reference(tokens * heads * stride + 2 * pad, guard), image = reference;
    auto fill_reference = [&]() {
        std::fill(reference.begin(), reference.end(), guard);
        for (int t = t0; t < tokens; ++t) {
            const int n = std::min(c.room, c.n0 + (c.whole ? 0 : t & 1));
            const auto rng = interval(n, 16, c.split, c.splits);
            for (int j = 0; j < 8; ++j) {
                const int h = c.kh * 8 + j;
                scan_ref(&q[((c.first + t) * heads + h) * dim], c.kh, n, rng,
                         &reference[pad + (t * heads + h) * stride + c.split * kRecord],
                         c.pattern, c.query_scale(), Dp4a);
            }
        }
    };
    const Args a{c, kv, q, image.data() + pad, tokens, stride, pos};
    args = &a;
    auto context = std::make_unique<Cta>();
    cta = context.get();
    auto equal = [&](const char* reason) {
        for (size_t i = 0; i < reference.size(); ++i) {
            if (std::memcmp(&image[i], &reference[i], sizeof(float)) != 0)
                throw std::runtime_error(std::string(c.name) + ": " + reason + " at float " + std::to_string(i));
        }
    };
    auto per_row = [&](int threads, void (*scan)(), const char* reason) {
        cta->lanes.resize(threads);
        for (int t = t0; t < tokens; ++t) {
            kv.track();
            blockIdx = {c.kh, c.split, t};
            execute(scan);
            checked_reads(c, t, t + 1);
        }
        equal(reason);
        std::fill(image.begin(), image.end(), guard);
    };
    if (compare_single || run_pair) fill_reference();
    if (compare_single) per_row(128, launch128<Dp4a>, Dp4a ? "128T record differs from Q16 oracle" :
                                                              "128T record differs from FP32 oracle");
    if (run_pair) {
        cta->lanes.resize(256);
        kv.track();
        blockIdx = {c.kh, c.split, c.pair};
        execute(run_pair);
        checked_reads(c, t0, tokens);
        equal(Dp4a ? "W2 record differs from Q16 oracle" : "W2 record differs from FP32 oracle");
    }
    cta = nullptr;
    args = nullptr;
}

// The sparse entry uses selection indices, not consecutive keys. Even with
// DP4A enabled elsewhere it must retain the selected path's FP16 decoding.
static void check_selected() {
    constexpr int n = 129, first = 1, capacity = 7, kh = 1;
    constexpr int32_t ids[] = {
        0, 1, 2, 3, 4, 5, 6,
        -1, -1, -1, -1, 128, 127, 0,
        127, -1, 128, 0, 64, 1, 2,
        128, 0, 64, 3, 4, 5, 6,
    };
    constexpr int32_t counts[] = {capacity, capacity + 2, 4, -1};
    constexpr int rows = 3, stride = kRecord;
    const Kv kv(n, DataPattern::ordinary);
    std::vector<float> q((first + rows) * heads * dim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float(int(scramble(6, i, 0, 0) % 3511u) - 1755) * 0.00071f;
    std::vector<float> ref(rows * heads * stride, guard), image = ref;
    auto context = std::make_unique<Cta>();
    cta = context.get();
    cta->lanes.resize(128);
    banks.clear();
    auto submit = [&]() {
        const long long pos = n - rows;
        ov_saw_selected_hot(q.data(), reinterpret_cast<const uint8_t*>(kv.cold[0].data()), kv.scales[0].data(),
                            reinterpret_cast<const uint8_t*>(kv.cold[1].data()), kv.scales[1].data(),
                            reinterpret_cast<const uint16_t*>(kv.hot[0].data()), reinterpret_cast<const uint16_t*>(kv.hot[1].data()),
                            ids, counts, capacity, 0, rows, &pos,
                            image.data(), heads, kvh, first, 1, stride, q_scale);
    };
    static const decltype(submit)* step;
    step = &submit;
    for (int r = 0; r < rows; ++r) {
        const int row = first + r;
        const int count = std::clamp(int(counts[row]), 0, int(capacity));
        for (int h = kh * 8; h < kh * 8 + 8; ++h)
            scan_ref(&q[(row * heads + h) * dim], kh, n, {0, count}, &ref[(r * heads + h) * stride],
                     DataPattern::ordinary, q_scale, false, ids + row * capacity);
        blockIdx = {kh, 0, r};
        execute([] { (*step)(); });
    }
    step = nullptr;
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::memcmp(&ref[i], &image[i], sizeof(float)))
            throw std::runtime_error("selected scan record differs at float " + std::to_string(i));
    cta = nullptr;
}

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "ranges") {
            check_intervals<4>(ov_saw_split_range<4>);
            check_intervals<8>(ov_saw_split_range<8>);
            check_intervals<16>(ov_saw_split_range<16>);
            check_intervals<32>(ov_saw_split_range<32>);
        } else if (mode == "scans") {
            for (const auto& c : cases) check_scan(c, launch256<ov_saw_skinny_window2_hot<false>>, true);
        } else if (mode == "q16") {
            for (const auto& c : cases) check_scan<true>(c, launch256<ov_saw_skinny_window2_hot<true>>, true);
        } else if (mode == "no-low-byte") {
            check_scan<true>(cases[1], launch256<fault_no_low_scan<true>>, false);
        } else if (mode == "selected") {
            check_selected();
        } else if (mode == "rounding") {
            for (const auto& c : {cancellation, cold_rounding})
                check_scan(c, launch256<ov_saw_skinny_window2_hot<false>>, true);
        } else if (mode == "nocarry") {
            check_scan(cancellation, launch256<fault_no_carry<false>>, false);
        } else if (mode == "contract") {
            check_scan(cold_rounding, launch256<fault_contract<false>>, false);
        } else if (mode == "dispatch") {
            check_routes();
        } else if (mode == "wrap") {
            check_intervals<16>(fault_wrap<16>);
        } else if (mode == "round") {
            check_intervals<4>(fault_round<4>);
        } else if (mode == "kwrong") {
            check_scan(cases[5], launch256<fault_k<false>>, false);
        } else if (mode == "vwrong") {
            check_scan(cases[5], launch256<fault_v_scan<false>>, false);
        } else {
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


DISPATCH_HOST = r'''
#include <cstdio>
#include <cstdlib>

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned xx = 1, unsigned yy = 1, unsigned zz = 1) : x(xx), y(yy), z(zz) {}
};
using hipStream_t = void*;
enum class LaunchKind {
    ov_saw_skinny_window_hot, ov_saw_skinny_window_hot_cold, ov_saw_skinny_window_hot_hot,
    ov_saw_skinny_window_hot_256t_dual,
    ov_saw_skinny_window2_hot,
    ov_saw_skinny_hot, ov_saw_skinny_hot_256t_dual, ov_saw_skinny_window_hot_qg4, ov_saw_skinny_hot_qg4,
    ov_saw_skinny_merge_window, ov_saw_skinny_merge
};
struct Launch {
    LaunchKind kernel;
    dim3 grid;
    int block;
    std::array<int, 4> spec;
};
static std::vector<Launch> calls;
static int checks;
static int stream_id;
static uint32_t done;
enum Toggle : unsigned { qr = 1, dp = 2, fuse = 4, ready = 8, kv2_auto = 16, kv2_force = 32, qg4 = 64, dual256 = 128 };
static unsigned toggles;

// Only runtime collaborators are replaced. Both launchers and the selection
// based on room, split capacity and tokens run production code.
static bool ov_musa_qsa_qr_smem_enabled() { return (toggles & qr) != 0; }
static bool ov_musa_qsa_cold_dp4a_enabled() { return (toggles & dp) != 0; }
static bool ov_musa_qsa_fuse_merge_enabled() { return (toggles & fuse) != 0; }
static bool ov_musa_qsa_split_coldhot_enabled() { return false; }
static bool ov_musa_qsa_256t_dual_enabled() { return (toggles & dual256) != 0; }
static int ov_musa_qsa_shared_kv2_mode() { return (toggles & kv2_force) ? 2 : (toggles & kv2_auto) ? 1 : 0; }
static int ov_musa_qsa_split_step() { return 0; }
static int ov_musa_qsa_direct_qgroups() { return (toggles & qg4) ? 4 : 1; }
static int ov_musa_qsa_direct_max_keys() { return 2048; }
static uint32_t* ov_musa_qsa_done_cnt(int, hipStream_t) { return (toggles & ready) ? &done : nullptr; }
static void ov_check(const char*) { ++checks; }
enum class KvCodec { kSaw4K4V };
template<class... P> static void attend_split_k_decode(P&&...) {
    throw std::runtime_error("unexpected non-hot fallback");
}
template<LaunchKind K, auto... Spec, class... Params>
static void submit(dim3 g, int block, size_t smem, hipStream_t st, Params&&...) {
    require(smem == 0 && st == &stream_id, "launch did not preserve the requested stream or scratch mode");
    calls.push_back({K, g, block, {int(Spec)...}});
}
'''


DISPATCH_CASES = r'''
static void check_routes() {
    using K = LaunchKind;
    enum Route { plain, shared, shared_dp, qr_path, dp_path, fused, direct, solo, groups4, dual_win, dual_win_direct, dual_solo };
    struct Arm { const char* name; int tokens, splits; unsigned switches; Route route; };
    constexpr Arm arms[] = {
        {"first matching split window", 2, 16, 0, plain},
        {"score capacity limits splits", 2, 8, 0, plain},
        {"split1 wins over KV2", 2, 1, kv2_force, direct},
        {"no window for one token", 1, 16, 0, solo},
        {"odd window rejects KV2", 3, 16, kv2_auto, plain},
        {"four rows plain", 4, 16, 0, plain},
        {"eight rows plain", 8, 16, 0, plain},
        {"QR SMEM over KV2 and dp4a", 2, 16, qr | dp | kv2_force, qr_path},
        {"explicit cold quantization", 2, 16, dp, dp_path},
        {"KV2 with active CTAs wins", 2, 16, kv2_auto, shared},
        {"KV2 carries its dp4a choice", 2, 16, kv2_auto | dp, shared_dp},
        {"KV2 auto refuses underfill", 2, 8, kv2_auto, plain},
        {"KV2 force accepts underfill", 2, 8, kv2_force, shared},
        {"ready fused merge wins", 2, 16, fuse | ready | kv2_force, fused},
        {"no counter means split path", 2, 16, fuse, plain},
        {"direct groups win", 2, 16, qg4 | kv2_auto, groups4},
        {"256T dual opt-in window split", 2, 16, dual256, dual_win},
        {"256T dual opt-in window direct", 2, 1, dual256, dual_win_direct},
        {"256T dual opt-in solo split", 1, 16, dual256, dual_solo},
    };
    for (const auto& a : arms) {
        calls.clear();
        checks = 0;
        toggles = a.switches;
        float query = 0.f, score = 0.f, output = 0.f;
        int8_t k = 0;
        uint8_t v = 0;
        uint16_t scale = 0, hk = 0, hv = 0;
        const long long pos = 288;
        // Replay position and capture room differ; room gives 16 desired splits
        // while score_stride can make the feasible count smaller.
        ov_launch_saw4_hot_tail_musa(&query, &k, &scale, &v, &scale, &hk, &hv, &output,
            16, 2, 0, a.tokens, false, 1.f, &stream_id, &score,
            a.splits * kRecord * a.tokens, &pos, 2048, false);
        const auto demand = [&](bool ok, const char* why) {
            if (!ok) throw std::runtime_error(std::string(a.name) + ": " + why);
        };
        const auto expect = [&](size_t i, K kernel, dim3 g, int block, std::array<int, 4> spec = {}) {
            demand(i < calls.size(), "expected launch missing");
            const auto& actual = calls[i];
            demand(actual.kernel == kernel, "wrong scan or merge choice");
            demand(actual.grid.x == g.x && actual.grid.y == g.y && actual.grid.z == g.z &&
                   actual.block == block, "wrong grid or block");
            demand(actual.spec == spec, "wrong numeric or storage variant");
        };
        const dim3 window(2, a.splits, a.tokens);
        const int fuse_split1 = int(QsaFuseMode::kDirectSplit1);
        const int fuse_multi = int(QsaFuseMode::kFusedMulti);
        size_t count = 2;
        switch (a.route) {
        case plain: expect(0, K::ov_saw_skinny_window_hot, window, 128); break;
        case shared: expect(0, K::ov_saw_skinny_window2_hot, {2, unsigned(a.splits), 1}, 256); break;
        case shared_dp: expect(0, K::ov_saw_skinny_window2_hot, {2, unsigned(a.splits), 1}, 256, {1}); break;
        case qr_path: expect(0, K::ov_saw_skinny_window_hot, window, 128, {0, 1}); break;
        case dp_path: expect(0, K::ov_saw_skinny_window_hot, window, 128, {0, 0, 1}); break;
        case fused: expect(0, K::ov_saw_skinny_window_hot, window, 128, {fuse_multi}); count = 1; break;
        case direct: expect(0, K::ov_saw_skinny_window_hot, window, 128, {fuse_split1}); count = 1; break;
        case groups4: expect(0, K::ov_saw_skinny_window_hot_qg4, {8, 1, 2}, 128); count = 1; break;
        case solo: expect(0, K::ov_saw_skinny_hot, {2, 16, 1}, 128); break;
        case dual_win: expect(0, K::ov_saw_skinny_window_hot_256t_dual, window, 256); break;
        case dual_win_direct: expect(0, K::ov_saw_skinny_window_hot_256t_dual, window, 256, {fuse_split1}); count = 1; break;
        case dual_solo: expect(0, K::ov_saw_skinny_hot_256t_dual, {2, 16, 1}, 256); break;
        }
        if (count == 2) {
            const K merge = a.tokens == 1 ? K::ov_saw_skinny_merge : K::ov_saw_skinny_merge_window;
            if (a.splits >= 8) expect(1, merge, {16, unsigned(a.tokens), 1}, 128, {4, 2});
            else expect(1, merge, {16, unsigned(a.tokens), 1}, 64, {1});
        }
        demand(calls.size() == count && checks == 1, "extra launch or missing status check");
    }
}
'''


def make_dispatch(clean, definition):
    fns = ("ov_musa_qsa_calc_splits",
           "ov_try_launch_saw4_window2_hot", "ov_launch_saw4_hot_tail_musa")
    launch = re.compile(r"\b(ov_saw_\w+)(<[^<>]+>)?\s*<<<([^<>]+)>>>\s*\(")

    def to_submit(match):
        name, args, setup = match.groups()
        spec = ", " + args[1:-1] if args else ""
        return f"submit<LaunchKind::{name}{spec}>({setup}, "

    marked = re.sub(rf"(?m)^static (?:inline )?(?=(?:bool|void|int) (?:{'|'.join(fns)})\()",
                    "__device__ ", clean)
    code = [launch.sub(to_submit, definition(marked, name)) for name in fns]
    return "\n".join([DISPATCH_HOST, *code, DISPATCH_CASES])


def make_witness(source):
    shared = runpy.run_path(str(CTA))
    host = shared["HOST"].split("\nstatic void record_u4(const uint4* src) {", 1)[0]
    host = (host.replace("int x, y; } threadIdx", "int x, y, z; } threadIdx")
                .replace("std::array<Lane, threads> lanes;", "std::vector<Lane> lanes;")
                .replace("int base = threads - warp_size", "int base = int(cta->lanes.size()) - warp_size"))
    clean = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    clean = re.sub(r"(?m)^template[ \t]*<([^>]*)>",
                   lambda m: "template <" + " ".join(m[1].split()) + ">", clean)
    clean = re.sub(r'asm volatile\(""[^;]*\);', "", clean)
    names = ("ov_s4_unpack_nib", "ov_visible", DOT_HALF, "ov_saw_dot_s4_f4", "ov_saw_accum_v4_f4",
             "ov_saw_accum_v8_f4", HOT_V, "OvSawQ16", "ov_saw_pack4_u16", "ov_saw_quant_q128_u16_pair",
             "ov_saw_xor_and_sum_u4", "ov_saw_dot_u4_dp4a_half", "ov_saw_record",
             "ov_saw_dot_f16x8", "ov_pack_f16x2", "ov_load_selected_hot_row", "OvSmemSqStorage",
             RANGE, SCAN, WIN, PAIR, "ov_saw_selected_hot")
    definition = shared["definition"]
    funcs = {name: definition(clean, name) for name in names}
    for name in ("OvSmemSqStorage", "OvSawQ16"):
        funcs[name] = funcs[name].rstrip(";") + ";"
    for fn in (SCAN, PAIR):
        funcs[fn] = re.sub(r"([kv]sp)\[([01])\]", r"scale_load(\1 + \2)", funcs[fn])
    enum = re.search(r"enum class QsaFuseMode[^}]+\};", clean)[0]
    constants = re.findall(r"(?m)^(?:static )?constexpr [^;\n]+\b(?:kRecord|kUnit|kSkinnySplits|kMusaQsaFuseMaxSplits|kMusaQsaDoneStride)\b\s*=[^;\n]+;", clean)
    decls = [definition(clean, "ov_saw_wht128_store").split("{", 1)[0] + ";"]
    mutate = shared["mutate"]
    overflow = mutate(funcs[RANGE], r"end = last < tiles \? last \* Tile : n;", "end = last * Tile;")
    rounded = mutate(funcs[RANGE], r"end = last < tiles \? last \* Tile : n;",
                     "end = last + 1 < tiles ? (last + 1) * Tile : n;")
    def mutate_wrong_k(code):
        pat = re.compile(
            r"ov_saw_dot_f16x8\(k1,\s*(qr\[2\],\s*qr\[3\]|q4_scaled\(2\),\s*q4_scaled\(3\)|sq_h\[2\],\s*sq_h\[3\]|q2,\s*q3),\s*d\)"
        )
        def repl(m):
            g = m.group(1)
            if "qr[" in g:
                return "ov_saw_dot_f16x8(k1, qr[0], qr[1], d)"
            if "q4_scaled" in g:
                return "ov_saw_dot_f16x8(k1, q4_scaled(0), q4_scaled(1), d)"
            if "sq_h[" in g:
                return "ov_saw_dot_f16x8(k1, sq_h[0], sq_h[1], d)"
            return (
                "ov_saw_dot_f16x8(k1, "
                "make_float4(qh[0].x * scale, qh[0].y * scale, qh[0].z * scale, qh[0].w * scale), "
                "make_float4(qh[1].x * scale, qh[1].y * scale, qh[1].z * scale, qh[1].w * scale), d)"
            )
        out, n = pat.subn(repl, code, count=1)
        if n != 1:
            raise AssertionError("Missing mutation location for wrong_k in PAIR")
        return out

    wrong_k = mutate_wrong_k(funcs[PAIR])
    wrong_v = mutate(funcs[HOT_V], r"ov_saw_accum_v4_f4<4>\(acc, w47", "ov_saw_accum_v4_f4<0>(acc, w47")
    no_carry = mutate(funcs[PAIR], r"(ov_saw_dot_s4_f4_half\(w01\.y,[^;]*), d\)",
                      r"\1, 0.f) + d")
    contract = mutate(funcs[PAIR], r"\* sk_s;(\s*\})?\s*#pragma unroll\s*for \(int off = 8;",
                      r";\1 float other = __shfl_xor(d * sk_s, 8, 16); "
                      r"d = fmaf(d, sk_s, other); for (int off = 4;")
    quant = "ov_saw_quant_q128_u16_pair"
    no_low = mutate(funcs[quant], r"return q;", "q.lo = uint4{}; return q;")
    variants = [no_low.replace(quant, "fault_no_low", 1),
                funcs[PAIR].replace(PAIR, "fault_no_low_scan", 1).replace(quant, "fault_no_low"),
                no_carry.replace(PAIR, "fault_no_carry", 1),
                contract.replace(PAIR, "fault_contract", 1),
                overflow.replace(RANGE, "fault_wrap", 1), rounded.replace(RANGE, "fault_round", 1),
                wrong_k.replace(PAIR, "fault_k", 1), wrong_v.replace(HOT_V, "fault_v", 1),
                funcs[PAIR].replace(PAIR, "fault_v_scan", 1).replace(HOT_V, "fault_v")]
    return "\n".join([host, SUPPORT, enum, *constants, *decls, *funcs.values(), *variants,
                      make_dispatch(clean, definition), WITNESS])


class QsaSplitAndHotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        work = pathlib.Path(tmp.name)
        cpp = work / "qsa.cpp"
        cls.exe = work / "qsa"
        cpp.write_text(make_witness(SRC.read_text(encoding="utf-8")), encoding="utf-8")
        result = subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-fwrapv",
                                 "-fno-strict-aliasing", str(cpp), "-o", str(cls.exe)],
                                capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise AssertionError(result.stderr)

    def run_case(self, mode, reason=None):
        result = subprocess.run([str(self.exe), mode], text=True, capture_output=True, timeout=8)
        if reason is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertEqual(result.returncode, 1, result)
            self.assertIn(reason, result.stderr)

    def test_exact_split_partition(self):
        self.run_case("ranges")

    def test_causal_records_and_kv_read_footprint(self):
        self.run_case("scans")

    def test_q16_dense_cold_keys_and_fp16_hot_tail(self):
        self.run_case("q16")
        self.run_case("no-low-byte", "64_to_hot: W2 record differs from Q16 oracle")

    def test_selected_cold_hot_boundary_and_sparse_holes(self):
        self.run_case("selected")

    def test_cold_dot_keeps_low_half_carry_and_scale_rounding(self):
        self.run_case("rounding")
        for fault, case in (("nocarry", "carry_into_high_half"), ("contract", "cold_xor8_rounding")):
            with self.subTest(fault=fault):
                self.run_case(fault, case + ": W2 record differs")

    def test_launch_gate_and_precedence(self):
        self.run_case("dispatch")

    def test_controlled_faults_change_observable_results(self):
        for mode, reason in (("wrap", "split boundary differs"), ("round", "split boundary differs"),
                             ("kwrong", "W2 record differs"), ("vwrong", "W2 record differs")):
            with self.subTest(fault=mode):
                self.run_case(mode, reason)

    def test_current_mp21_resources_if_provided(self):
        name = os.getenv("HERD_WAVE_N12C_ELF_JSON")
        if not name:
            self.skipTest("No source-matched mp_21 ELF supplied")
        data = json.loads(pathlib.Path(name).read_text(encoding="utf-8"))
        path = SRC.relative_to(ROOT).as_posix()
        self.assertEqual(data.get("source_sha256", {}).get(path), hashlib.sha256(SRC.read_bytes()).hexdigest(),
                         "ELF source digest missing or stale")
        targets = {PAIR: r"<false>", WIN: r"<.*QsaFuseMode\)0,false,false>"}
        for kernel, suffix in targets.items():
            rows = [r for r in data["attn"]["kernels"]
                    if re.search(rf"\b{kernel}{suffix}\(", re.sub(r"\s+", "", r["name"]))]
            with self.subTest(kernel=kernel):
                self.assertEqual(len(rows), 1, "Missing or ambiguous target kernel in ELF audit")
                row = rows[0]
                self.assertEqual((row["priv"], row["atom"]), (0, 0))
                self.assertTrue(0 < row["smem"] <= 3072)
                print(f"N12C {kernel}: {row['vgpr']} VGPR")


if __name__ == "__main__":
    unittest.main()
