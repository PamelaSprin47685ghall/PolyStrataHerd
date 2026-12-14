#!/usr/bin/env python3
"""Execute GR R2 kernels on host lanes and compare their outputs and weight traffic."""

import hashlib
import importlib
import json
import os
import pathlib
import re
import subprocess
import tempfile
import unittest


def peer(name):
    return importlib.import_module(f".{name}", __package__) if __package__ else importlib.import_module(name)


# Reuse the host CTA scheduler, vector-load hook, and CUDA scalar intrinsics.
CTA = peer("musa_wave_n9b_down_single_tile_test")
RESOURCES = peer("musa_wave_m8a2_repack_vgpr64_and_m6c_weak_test")
SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_repack.hip"
NORM = "imma_gr_fused_norm_down_20x4x256_r2_kernel"
COMBINE = "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel"
PROJECT = "imma_gr_down_project_r2"
DISPATCH = "imma_gr_fused_norm_down_and_up_gate_mean"
DECOUPLE_ENV = "HERD_MUSA_DECOUPLE_MOE_COMBINE"
SHARE_ENV = "HERD_MUSA_GR_SHARE_WEIGHTS"
SUPPORT = ("imma_block_max_256_shfl", "imma_block_sum_u_256_shfl",
           "pack4_u8_from_f4", "imma_apply_smooth_f4")


def scheduler():
    prefix, end, _ = CTA.HOST.partition("static void record_u4(const uint4* src) {")
    assert end, "missing host vector-load hook"
    return (prefix.replace("struct Index { int x, y; }", "struct Index { int x, y, z; }")
                  .replace("bool serial = false;", "int epoch = 0;")
                  .replace("const int barrier = lanes[0].key;", "++cta->epoch;\n        const int barrier = lanes[0].key;"))


WITNESS = r'''
#include <cstdlib>

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
static uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static float cta_rsqrtf(float f) { return 1.0f / std::sqrt(f); }
static uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }

constexpr int width = 2048, streams = 4, input = width * streams, pitch = 256, pad = 16;
constexpr size_t extra_vectors = 4 * threads;
constexpr float eps = 1.0e-5f;
enum Op { read, inject, combine };
struct Case {
    Op op;
    bool u4, smooth;
    int ks, tile, zero_row, experts;
    bool extremes = false;
    int active_cols = pitch;
    bool canceling = false;
};
constexpr Case tail_cases[] = {
    {combine, false, false, 0, 0,  -1, 8, false, 256, true},
    {combine, false, false, 0, 0,  -1, 8, false, 260, true},
    {combine, false, false, 0, 16, -1, 8, false, 260, true},
    {combine, false, false, 3, 0,  -1, 8, false, 260, true},
    {combine, false, false, 1, 0,   0, 8},
    {combine, false, false, 2, 15,  1, 8, true},
};
struct Data {
    Case c;
    int physical, n_out_padded;
    std::vector<uint4> w;
    std::vector<float> r, ao, fo, d, wn, wm;
    std::array<float, 8> inj;
    std::array<float, 2> sg{1.481f, -0.317f};
    std::array<uint16_t, input> sm{};
    std::vector<float> xn, co, partial;
    std::array<int, threads> first_epoch{};
    std::array<std::array<int, 2>, threads> projection_reads{};

    explicit Data(Case c);
    const uint16_t* smooth() const { return c.smooth ? sm.data() : nullptr; }
};
static Data* data;
static float read_moe_weight(const float* base, size_t index) {
    require(base == data->wm.data() && index < data->wm.size(), "routing read outside expert weights");
    return base[index];
}
static float4 read_moe_values(const float4* base, int offset) {
    const auto addr = reinterpret_cast<std::uintptr_t>(base) + size_t(offset) * sizeof(float4);
    const auto start = reinterpret_cast<std::uintptr_t>(data->d.data());
    require(addr >= start && addr - start + sizeof(float4) <= data->d.size() * sizeof(float),
            "routing read outside expert rows");
    return base[offset];
}
static void record_u4(const uint4* src) {
    if (!data) return;
    const auto addr = reinterpret_cast<std::uintptr_t>(src);
    const auto base = reinterpret_cast<std::uintptr_t>(data->w.data());
    if (addr < base || addr - base >= data->w.size() * sizeof(uint4)) return;
    const size_t idx = (addr - base) / sizeof(uint4);
    require(idx < data->w.size() - extra_vectors, "weight load outside matrix");
    const int t = threadIdx.x;
    const int step = cta->loads[t]++;
    const int per_stream = data->physical / streams;
    require(step < per_stream / 4, "unexpected weight load count");
    const int channel = data->c.tile * 16 + (t % 64) / 4;
    const int kt = data->c.ks * per_stream + t / 64 + step * 4;
    const size_t want = (size_t(channel / 64) * data->physical + kt) * 256
                      + (channel % 64) * 4 + t % 4;
    require(idx == want, "unexpected weight load address");
    if (step == 0) data->first_epoch[t] = cta->epoch;
    // The first vector of the second half must already be live at the swap.
    const int after_swap = step > per_stream / 8 ? 2 : 0;
    require(cta->epoch == data->first_epoch[t] + after_swap, "weight load on wrong side of swap");
}

// Trace conversions from the published fields, not copies into shared memory.
template <class T, int Field>
struct ProjectionField {
    T value;
    ProjectionField() = default;
    ProjectionField(T v) : value(v) {}
    operator T() const volatile {
        const int tid = threadIdx.x;
        require(tid < 16, "projection output read by a non-writer");
        const int tile_reads = data->physical / streams / 4;
        // Two high-half handoff barriers and two reduction barriers follow the first load.
        require(cta->loads[tid] == tile_reads && cta->epoch - data->first_epoch[tid] >= 4,
                "projection output read before the reduction is visible");
        require(++data->projection_reads[tid][Field] == 1, "projection output field read twice");
        return value;
    }
};

template <class Scratch>
static void check_zero_quant(const Scratch& sm, const uint32_t* ep, uint32_t hi0, uint32_t hi1, int tid) {
    const int row = data->c.zero_row;
    if (row < 0) return;
    require(ep[row] == 0u && ep[2 + row] == width * 128u, "zero row scale or sum differs");
    require(sm.sx[row * threads + tid] == 0x80808080u && (row == 0 ? hi0 : hi1) == 0x80808080u,
            "zero row quantized words differ");
}

#define rsqrtf cta_rsqrtf
@DEVICE@
#undef rsqrtf

static unsigned weight_code(int col, int at, bool u4) {
    const unsigned a = unsigned(at) * 0x9e3779b9u + unsigned(col) * 0x45d9f3bu;
    return (a ^ (a >> 11) ^ (a >> 23)) & (u4 ? 15u : 255u);
}
static float sample(int i, int profile) {
    const int v = (i * 43 + (i / 19) * 23 + profile * 17) % 147 - 73;
    return float(v) * (0.008163f + 0.000473f * float(profile));
}
static constexpr uint16_t smooth_bits[] = {0x3800, 0x3a00, 0x3e00, 0x4000};
static constexpr float smooth_scale[] = {0.5f, 0.75f, 1.5f, 2.0f};

Data::Data(Case item)
    : c(item), physical(input / (c.u4 ? 128 : 64)), n_out_padded((c.active_cols + 63) & ~63),
      w((n_out_padded / 64) * physical * 256 + extra_vectors),
      r(2 * input), ao(2 * width), fo(2 * width), d(2 * c.experts * width),
      wn(input), wm(2 * c.experts),
      xn(2 * input + 2 * pad, canary), co(2 * width + 2 * pad, canary),
      partial(2 * streams * n_out_padded + 2 * pad, canary) {
    const int tile_width = input / physical;
    const int packed_values = c.u4 ? 8 : 4;
    const int bits = c.u4 ? 4 : 8;
    for (int col = 0; col < n_out_padded; ++col) {
        for (int kt = 0; kt < physical; ++kt) {
            for (int lane = 0; lane < 4; ++lane) {
                uint32_t p[4]{};
                for (int word = 0; word < 4; ++word) {
                    for (int b = 0; b < 4; ++b) {
                        for (int part = 0; part < packed_values / 4; ++part) {
                            const int at = kt * tile_width + word * 4 * packed_values + part * 16 + 4 * lane + b;
                            p[word] |= weight_code(col, at, c.u4) << (b * 8 + part * bits);
                        }
                    }
                }
                const size_t slot = (size_t(col / 64) * physical + kt) * 256 + (col % 64) * 4 + lane;
                w[slot] = {p[0], p[1], p[2], p[3]};
            }
        }
    }
    for (int i = 0; i < 2 * input; ++i) r[i] = i / input == c.zero_row ? 0.0f : sample(i, 1);
    for (int i = 0; i < 2 * width; ++i) {
        if (i / width == c.zero_row) continue;
        ao[i] = sample(i, 2);
        fo[i] = sample(i, 3);
    }
    for (int i = 0; i < int(d.size()); ++i) {
        if (i / (c.experts * width) != c.zero_row) d[i] = sample(i, 4 + (i / width) % 7);
    }
    for (int i = 0; i < input; ++i) {
        wn[i] = 0.75f + sample(i, 6);
        sm[i] = smooth_bits[(i / 7 + i / width) % 4];
    }
    for (int i = 0; i < 2 * c.experts; ++i) wm[i] = sample(i, 7) * (i % 3 == 0 ? 13.119f : -0.527f);
    if (c.canceling) {
        constexpr float weights[2][8] = {
            {0x1p22f, 0.125f, -0x1p22f, -1.5f, 0.25f, 0.0f, 1.0f, -3.25f},
            {-0x1p22f, -0.0625f, 0x1p22f, 1.25f, -0.75f, -1.0f, 0.0f, 5.5f},
        };
        for (int row = 0; row < 2; ++row) {
            const int first = row * c.experts;
            for (int e = 0; e < c.experts; ++e) wm[first + e] = weights[row][e];
            for (int j = 0; j < width; ++j) {
                // The small expert lies between large opposite updates. The last expert is not zero.
                d[first * width + j] = d[(first + 2) * width + j] = (j & 1) ? 1.125f : -1.0f;
                d[(first + 7) * width + j] = row == 0 ? 0.875f : -0.375f;
            }
        }
    }
    for (int i = 0; i < 8; ++i) inj[i] = sample(i * 19, 8) * 7.923f;
    if (c.extremes) {
        for (int row = 0; row < 2; ++row) {
            const float amplitude = row == 0 ? 0x1p15f : 0x1p-15f;
            for (int j = 0; j < input; ++j) r[row * input + j] *= amplitude;
            for (int j = 0; j < width; ++j) {
                ao[row * width + j] *= amplitude;
                fo[row * width + j] *= amplitude;
            }
            for (int j = 0; j < c.experts * width; ++j) d[row * c.experts * width + j] *= amplitude;
        }
    }
}

struct Expected { std::vector<float> xn, co, partial; };
static Expected reference(const Data& a) {
    const Case c = a.c;
    Expected out{a.xn, a.co, a.partial};
    for (int row = 0; row < 2; ++row) {
        const int stream = row * streams + c.ks;
        const int at = stream * width;
        const float gate = c.op == read ? 0.0f : 2.0f * (1.0f / (1.0f + expf(-a.inj[stream] * 0.25f)));
        const float sg = 1.0f / (1.0f + expf(-a.sg[row]));
        std::array<float, width> x{};
        for (int j = 0; j < width; ++j) {
            float y = a.r[at + j];
            if (c.op == combine) {
                float acc = a.fo[row * width + j] * sg;
                for (int e = 0; e < c.experts; ++e) {
                    const int expert_word = row * c.experts + e;
                    acc = fmaf(a.wm[expert_word], a.d[expert_word * width + j], acc);
                }
                if (c.ks == 0 && c.tile == 0) out.co[pad + row * width + j] = acc;
                y = fmaf(acc, gate, y);
            } else if (c.op == inject) {
                y = fmaf(a.ao[row * width + j], gate, y);
            }
            x[j] = y;
        }
        std::array<float, 16> groups{};
        for (int group = 0; group < 16; ++group) {
            std::array<float, 32> lanes{};
            for (int lane = 0; lane < 32; ++lane) {
                const float* p = &x[group * 128 + lane * 4];
                // The four squares are left associated; then use the exact warp tree.
                lanes[lane] = p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3];
            }
            for (int off = 16; off > 0; off /= 2)
                for (int lane = 0; lane < off; ++lane) lanes[lane] += lanes[lane + off];
            groups[group] = lanes[0];
        }
        float square_sum = groups[0];
        for (int group = 1; group < 16; ++group) square_sum += groups[group];
        const float inv = 1.0f / std::sqrt(square_sum * (1.0f / width) + eps);
        float amax = 0.0f;
        for (int j = 0; j < width; ++j) {
            const float norm = (x[j] * inv) * a.wn[c.ks * width + j];
            if (c.tile == 0) out.xn[pad + at + j] = norm;
            const int shape = ((c.ks * width + j) / 7 + c.ks) % 4;
            x[j] = c.u4 && c.smooth ? norm * smooth_scale[shape] : norm;
            amax = std::max(amax, std::fabs(x[j]));
        }
        const float scale = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
        const float multiplier = amax > 0.0f ? 127.0f / amax : 0.0f;
        std::array<int, width> q{};
        for (int j = 0; j < width; ++j) q[j] = std::clamp(int(std::nearbyint(x[j] * multiplier)), -127, 127);
        for (int col = c.tile * 16; col < c.tile * 16 + 16; ++col) {
            // Dot in signed integer coordinates: no packed DP4A or bias identities.
            int dot = 0;
            for (int j = 0; j < width; ++j) {
                const int w = int(weight_code(col, c.ks * width + j, c.u4)) - (c.u4 ? 8 : 128);
                dot += w * q[j];
            }
            out.partial[pad + stream * a.n_out_padded + col] = float(dot) * scale;
        }
    }
    return out;
}

static void equal_plane(const std::vector<float>& actual, const std::vector<float>& expected, const char* name) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (__float_as_uint(actual[i]) != __float_as_uint(expected[i])) {
            throw std::runtime_error(std::string(name) + " differs at " + std::to_string(i) +
                " (" + std::to_string(actual[i]) + " vs " + std::to_string(expected[i]) + ")");
        }
    }
}

@ENTRIES@
@DISPATCH@

static void check(Case c, void (*fn)(), bool trace_projection = false) {
    Data a(c);
    const auto out = reference(a);
    auto vm = std::make_unique<Cta>();
    cta = vm.get();
    blockIdx = {c.tile, c.ks, 0};
    data = &a;
    vm->epoch = 0;
    execute(fn);
    for (int loads : vm->loads) require(loads == a.physical / streams / 4, "missing weight load");
    if (trace_projection) {
        for (int tid = 0; tid < threads; ++tid) {
            const int expected = tid < 16 ? 1 : 0;
            require(a.projection_reads[tid] == std::array<int, 2>{expected, expected},
                    "projection output fields were not both read once per writer");
        }
    }
    equal_plane(a.co, out.co, "comb_out");
    equal_plane(a.xn, out.xn, "gr_xn");
    equal_plane(a.partial, out.partial, "partials");
    data = nullptr;
    cta = nullptr;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string mode = argv[1];
    try {
        if (mode == "dispatch") {
            if (argc != 10) return 2;
            verify_dispatch(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]) != 0,
                            std::stoi(argv[5]) != 0, std::stoi(argv[6]) != 0, argv[7], std::stoi(argv[8]), std::stoi(argv[9]));
        } else if (mode == "tails") {
            for (Case c : tail_cases) {
                check(c, combined<false>);
                check(c, bounded_combined<false>, true);
            }
        } else if (mode == "baseline") {
            constexpr Case cases[] = {
                {read,    true,  false, 0,  0, -1,  1},
                {read,    true,  true,  3, 15,  0,  1},
                {read,    false, false, 2,  3,  1,  1},
                {read,    false, true,  1,  0,  0,  1},
                {inject,  true,  true,  2,  0,  1,  1},
                {inject,  true,  false, 1,  9, -1,  1},
                {inject,  false, false, 1, 15,  0,  1},
                {inject,  false, true,  3,  3, -1,  1},
                {combine, true,  false, 0,  0,  1,  1},
                {combine, true,  true,  0,  0,  0, 16},
                {combine, false, true,  0,  0,  1,  8},
                {combine, false, false, 3, 15, -1, 16},
                {combine, true,  true,  2,  6, -1,  8},
                {combine, true,  true,  0,  3, -1,  8, true},
                {combine, false, false, 1, 15, -1, 16, true},
                {combine, true,  false, 2,  3,  1,  1, true},
                {combine, false, true,  3,  0,  0,  8, true},
            };
            for (Case c : cases) {
                try {
                    if (c.op == combine) check(c, c.u4 ? combined<true> : combined<false>);
                    else if (c.op == inject) check(c, c.u4 ? ordinary<true, true> : ordinary<false, true>);
                    else check(c, c.u4 ? ordinary<true, false> : ordinary<false, false>);
                } catch (const std::exception& e) {
                    std::cerr << "op=" << c.op << " u4=" << c.u4 << " smooth=" << c.smooth
                              << " ks=" << c.ks << " tile=" << c.tile << " zero=" << c.zero_row
                              << " experts=" << c.experts << ": ";
                    throw;
                }
            }
            constexpr struct { bool u4; bool smooth; int zero_row; } inputs[] = {
                {false, false, -1}, {true, true, -1}, {true, true, 1},
            };
            for (int experts : {1, 8, 16}) for (int tile : {0, 15}) for (int ks : {0, 3}) {
                for (auto input : inputs) {
                    check({combine, input.u4, input.smooth, ks, tile, input.zero_row, experts},
                          input.u4 ? combined<true> : combined<false>);
                }
            }
        }
        else if (mode == "projection-access") {
            constexpr Case cases[] = {
                {combine, true, true, 0, 0, 1, 1},
                {combine, false, false, 1, 3, -1, 8},
                {combine, true, true, 2, 15, -1, 16, true},
                {combine, false, false, 3, 0, 0, 16, true},
            };
            for (Case c : cases) check(c, c.u4 ? traced_combined<true> : traced_combined<false>, true);
        }
        else if (mode == "early-projection") {
            check({combine, false, false, 1, 3, -1, 8}, early_combined<false>, true);
        }
        @RUN_MUTANTS@
        else return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


def entry_points(norm, combine, prefix=""):
    return f"""
template <bool U4, bool Write>
static void {prefix}ordinary() {{
    Data& a = *data;
    {norm}<U4, Write>(a.w.data(), a.r.data(), a.ao.data(), a.inj.data(), a.wn.data(), a.smooth(),
                      a.xn.data() + pad, a.partial.data() + pad, a.n_out_padded, eps);
}}
template <bool U4>
static void {prefix}combined() {{
    Data& a = *data;
    {combine}<U4>(a.w.data(), a.r.data(), a.fo.data(), a.sg.data(), a.d.data(), a.wm.data(), a.inj.data(),
                  a.wn.data(), a.smooth(), a.xn.data() + pad, a.co.data() + pad, a.partial.data() + pad,
                  a.n_out_padded, a.c.experts, eps);
}}
"""


MUTANTS = (
    ("stride", PROJECT, r"wp\s*\+=\s*1024u?\s*;", "wp += 256u;",
     "{read,true,false,2,3,-1,1}", "ordinary<true,false>", "unexpected weight load address"),
    ("tail", PROJECT, r"if\s*\(\s*kt\s*\+\s*4\s*<\s*kHalf\s*\)", "if (true)",
     "{read,false,false,3,15,-1,1}", "ordinary<false,false>", "weight load outside matrix"),
    ("smooth", NORM, r"(\[tid\]\s*=\s*)c0\s*;(?=[^{}]*\})",
     r"\1imma_apply_smooth_f4(c0, w_smooth + size_t(ks) * 2048u, tid);",
     "{read,true,true,2,0,-1,1}", "ordinary<true,false>", "gr_xn differs"),
    ("slots", NORM, r"s_ep\[2\s*\+\s*ri\]\s*=\s*r_xsu\s*;", "s_ep[2 + ri] = 0u;",
     "{inject,true,false,1,3,-1,1}", "ordinary<true,true>", "partials differs"),
    ("zero", NORM, r"sm\.sx\[ri\s*\*\s*256\s*\+\s*tid\]\s*=\s*0x80808080u;",
     "sm.sx[ri * 256 + tid] = 0x81808080u;",
     "{read,true,false,3,15,0,1}", "ordinary<true,false>", "zero row quantized words differ"),
    ("experts", COMBINE, r"d4\s*\+=\s*512u?", "d4 += 256",
     "{combine,true,true,0,0,1,8}", "combined<true>", "comb_out differs"),
    ("projection_stride", PROJECT, r"\* size_t\(n_out_padded\) \+ size_t\(ep_sub_g",
     "* size_t(n_out_padded - 16) + size_t(ep_sub_g",
     "{combine,true,true,3,15,-1,16,true}", "combined<true>", "partials differs"),
    ("publish_shifted_base", COMBINE,
     r"(s_proj\s*=\s*\{w,\s*)partials(\s*,\s*n_out_padded\s*\};)", r"\g<1>partials + 1\2",
     "{combine,false,false,1,3,-1,8}", "combined<false>", "partials differs"),
    ("combine_wrong_quarter", COMBINE, r"(\bsub_g\s*==\s*0\s*&&\s*ks\s*==\s*)0\b", r"\g<1>3",
     "{combine,false,false,3,0,-1,1}", "combined<false>", "comb_out differs"),
    ("norm_wrong_half", COMBINE, r"(\[tid\]\s*=\s*)f0\s*;(?=\s*\}\s*\{\s*const float4 w1)", r"\1f1;",
     "{combine,true,true,3,0,-1,16}", "combined<true>", "gr_xn differs"),
)


DISPATCH_HOST = r'''
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_, unsigned y_ = 1u, unsigned z_ = 1u) : x(x_), y(y_), z(z_) {}
};
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
constexpr int cudaSuccess = 0;
static int cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
    if (st) *st = cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
static int cudaEventCreate(cudaEvent_t* ev) { if (ev) *ev = nullptr; return cudaSuccess; }
static int cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
static int cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
static int cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { if (ms) *ms = 0.0f; return cudaSuccess; }
static int cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
static size_t imma_align16(size_t n) { return (n + 15u) & ~size_t(15u); }
static std::string launches;
static int route_experts, route_cols, route_pitch;
static cudaStream_t route_stream;

template <bool U4>
static void record_r2(dim3 grid, int block, int smem, cudaStream_t stream,
                      const uint4*, const float*, const float*, const float*, const float*, const float*,
                      const float*, const float*, const uint16_t*, float*, float* comb, float* partials,
                      int cols, int experts, float) {
    require(grid.x == unsigned((route_cols + 15) / 16) && grid.y == 4 && grid.z == 1 &&
            block == 256 && smem == 0 && stream == route_stream, "wrong GR launch geometry");
    const auto comb_off = reinterpret_cast<std::uintptr_t>(comb) - reinterpret_cast<std::uintptr_t>(partials);
    require(cols == route_pitch && experts == route_experts && comb_off == 8u * size_t(cols) * sizeof(float),
            "wrong GR partial stride or expert extent");
    launches += U4 ? 'Q' : 'R';
}

template <class... Args>
static void record_other(const char* name, dim3, int, int, cudaStream_t, Args...) {
    launches += std::strstr(name, "finish_up_gate_mean") ? 'U' :
                std::strstr(name, "moe_combine_only") ? 'C' : 'D';
}
'''


DISPATCH_CASE = r'''
static void verify_dispatch(int rows, int experts, bool u4, bool fused, bool has_moe,
                            const std::string& expected, int padded, int short_by) {
    alignas(16) float buf[4 * 13]{};
    std::array<uint4, 8192> scratch;
    route_cols = fused ? 260 : 256;
    route_pitch = fused ? 320 : 256;
    route_experts = experts;
    route_stream = &launches;
    ImmaGrMatDesc down, up;
    down.base = up.base = scratch.data();
    down.n_in = up.n_out = 8192;
    down.n_out = route_cols;
    down.n_out_padded = padded;
    down.is_u4 = u4;
    up.n_in = 256;
    const ImmaGrFusedMoeCombine moe{buf + 4, buf + 8, buf + 12, buf + 16, buf + 20, experts};
    launches.clear();
    const bool ok = imma_gr_fused_norm_down_and_up_gate_mean(
        down, up, buf, nullptr, nullptr, buf + 24, buf + 28, buf + 32, buf + 36, buf + 40,
        256, width, streams, rows, eps, false, fused, has_moe ? &moe : nullptr,
        scratch.data(), size_t(rows) * (4u * route_pitch + (has_moe ? width : 0)) * sizeof(float) - short_by, route_stream);
    require(ok == !expected.empty(), "wrong GR admission");
    if (launches != expected) throw std::runtime_error("GR launch sequence " + launches + " != " + expected);
}
'''


def dispatch_witness(source):
    header = SRC.with_suffix(".hpp").read_text(encoding="utf-8")
    types = [CTA.definition(header, name) for name in ("ImmaGrMatDesc", "ImmaGrFusedMoeCombine")]
    launch = CTA.definition(source.replace(f"\nbool {DISPATCH}(", f"\n__device__ bool {DISPATCH}("), DISPATCH)

    def record(match):
        kernel, params, grid = match.groups()
        callee = f"record_r2<{params}>({grid}, " if kernel == COMBINE else f'record_other("{kernel}", {grid}, '
        return callee

    launch, count = re.subn(r"\b(imma_\w+)\s*(?:<([^<>]+)>)?\s*<<<([^<>]+)>>>\s*\(", record, launch)
    if count == 0 or "<<<" in launch:
        raise AssertionError("could not execute the production GR launcher")
    return "\n".join((*types, DISPATCH_HOST, launch, DISPATCH_CASE))


def trace_projection(combine):
    return CTA.mutate(combine,
                      r"(const uint4\*\s+w;\s*)float\*\s+partials;\s*int\s+n_out_padded;(\s*\}\s+s_proj;)",
                      r"\1ProjectionField<float*, 0> partials; ProjectionField<int, 1> n_out_padded;\2")


def build_witness(source):
    source = re.sub(r'asm volatile\(""[^;]*\);', "", source)
    functions = {name: CTA.definition(source, name) for name in (*SUPPORT, PROJECT, NORM, COMBINE)}
    project = functions[PROJECT]
    body = project.index("{") + 1
    functions[PROJECT] = project[:body] + "\n    check_zero_quant(sm, s_ep, q0_hi, q1_hi, tid);" + project[body:]
    traced = trace_projection(functions[COMBINE])
    early = CTA.mutate(traced, r"(const volatile auto& proj = s_proj;)",
                       r"\1\n    if (tid == 0) (void)static_cast<int>(proj.n_out_padded);")
    variants = [traced.replace(COMBINE, "checked_projection", 1), early.replace(COMBINE, "early_projection", 1)]
    entries = [entry_points(NORM, COMBINE), entry_points(NORM, "checked_projection", "traced_"),
               entry_points(NORM, "early_projection", "early_")]
    cases = []
    for mode, target, pattern, repl, case, call, _ in MUTANTS:
        alt = f"fault_{mode}"
        variants.append(CTA.mutate(functions[target], pattern, repl).replace(target, alt, 1))
        norm, combine = NORM, COMBINE
        if target == PROJECT:
            launcher = COMBINE if call.startswith("combined") else NORM
            variant = f"launch_{mode}"
            variants.append(functions[launcher].replace(launcher, variant, 1).replace(PROJECT, alt))
            if launcher == COMBINE:
                combine = variant
            else:
                norm = variant
        elif target == NORM:
            norm = alt
        else:
            combine = alt
        entries.append(entry_points(norm, combine, mode + "_"))
        cases.append(f'else if (mode == "{mode}") check({case}, {mode}_{call});')
    guarded = re.sub(r"\bw_moe\[([^\[\]]+)\]", r"read_moe_weight(w_moe, \1)", traced)
    guarded, count = re.subn(r"\bd4\[([^\[\]]+)\]", r"read_moe_values(d4, \1)", guarded)
    if count != 2:
        raise AssertionError("could not bound both expert vector reads")
    variants.append(guarded.replace(COMBINE, "bounded_combine", 1))
    entries.append(entry_points(NORM, "bounded_combine", "bounded_"))
    device = (*functions.values(), *variants)
    code = (WITNESS.replace("@DEVICE@", "\n".join(device))
                   .replace("@ENTRIES@", "\n".join(entries))
                   .replace("@DISPATCH@", dispatch_witness(source))
                   .replace("@RUN_MUTANTS@", "\n".join(cases)))
    return scheduler() + code


class GrR2ExactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SRC.read_text(encoding="utf-8")
        program = build_witness(cls.source)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.binary = pathlib.Path(temp.name) / "gr-r2-witness"
        build = subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-Werror", "-fno-fast-math", "-ffp-contract=off",
             "-fno-strict-aliasing",
             "-x", "c++", "-", "-o", str(cls.binary)],
            input=program, capture_output=True, text=True, timeout=25,
        )
        if build.returncode:
            raise AssertionError(build.stderr)

    def run_witness(self, mode, *args, env=None):
        return subprocess.run([self.binary, mode, *map(str, args)], env=env, capture_output=True, text=True, timeout=15)

    def test_padded_stride_and_launch_order(self):
        # Fused injection needs 260 logical columns, padded to 320. Reject a
        # short stride or scratch before launching even the standalone combine.
        for rows, u4, moe, decouple, sequence in (
                (2, 0, 0, 0, 'DU'), (2, 1, 1, 0, 'QU'), (2, 0, 1, 0, 'RU'),
                (2, 1, 1, 1, 'CDU'), (2, 0, 1, 1, 'CDU'), (3, 1, 0, 0, 'DU'),
                (4, 0, 1, 1, 'CDU'), (4, 0, 1, 0, 'DU'), (8, 1, 1, 0, 'DU')):
            env = dict(os.environ, **{DECOUPLE_ENV: str(decouple), SHARE_ENV: '1', 'HERD_MUSA_GR_FAST': '0'})
            for fused, pitch, short_by, ok in ((1, 256, 0, False), (1, 320, 0, True),
                                               (0, 256, 0, True), (0, 0, 0, True), (1, 320, 1, False)):
                args = rows, 8, u4, fused, moe, sequence if ok else '', pitch, short_by
                with self.subTest(args=args, decouple=decouple):
                    result = self.run_witness('dispatch', *args, env=env)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_tail_experts_and_injection_columns(self):
        result = self.run_witness("tails")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exact_outputs_and_weight_traffic(self):
        result = self.run_witness("baseline")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_counterexamples_fail_at_the_observable_boundary(self):
        for mode, _, _, _, _, _, reason in MUTANTS:
            with self.subTest(fault=mode):
                result = self.run_witness(mode)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(reason, result.stderr)

    def test_projection_reads_follow_reduction_and_use_only_writers(self):
        result = self.run_witness("projection-access")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_even_a_writer_must_not_read_before_reduction(self):
        result = self.run_witness("early-projection")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("projection output read before the reduction is visible", result.stderr)

    def test_static_shared_budget_and_operations(self):
        helper = CTA.definition(self.source, PROJECT)
        for name in (NORM, COMBINE):
            with self.subTest(kernel=name):
                kernel = CTA.definition(self.source, name)
                storage, entries = RESOURCES.compute_static_smem_bytes(kernel + helper, {}, file_src=self.source)
                self.assertGreater(storage, 0, entries)
                self.assertLessEqual(storage, RESOURCES.MP21_STATIC_SMEM_BUDGET, entries)
                self.assertNotRegex(kernel + helper, r'__shfl_down_sync|"\+r"|\batomic[A-Z]\w*\s*\(')


class GrR2ProjectionElfTest(unittest.TestCase):
    def test_combine_mp21_resources_if_source_matched(self):
        path = os.environ.get("HERD_WAVE_N16A_ELF_JSON")
        if not path:
            self.skipTest("no source-matched mp_21 ELF audit supplied")
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        for src in (SRC, SRC.with_name("decode.cu"), SRC.with_name("imma_u4_experts.hip")):
            rel = src.relative_to(SRC.parents[3]).as_posix()
            self.assertEqual(data.get("source_sha256", {}).get(rel), hashlib.sha256(src.read_bytes()).hexdigest(),
                             f"ELF source digest missing or stale: {rel}")
        num = peer("musa_wave_n5a_o08_qsa_prep_vgpr64_test")._elf_num
        pattern = re.compile(rf"\b{COMBINE}<(false|true)(?:,(false|true))?>(?=\()")
        seen = set()
        required = {("false", "false"), ("true", "false")}
        for row in data["decode"]["kernels"]:
            match = pattern.search(re.sub(r"\s+", "", row["name"]))
            if not match:
                continue
            variant = (match[1], match[2] or "false")
            self.assertNotIn(variant, seen)
            seen.add(variant)
            with self.subTest(u4=variant[0], fixed8=variant[1]):
                vgpr = num(row, ("vgpr", "temp_reg_count", "vgprs"))
                smem = num(row, ("smem", "shared_memory_size", "shared_mem"))
                self.assertGreater(vgpr, 0)
                self.assertGreater(smem, 0)
                self.assertLessEqual(smem, 3072)
                self.assertEqual(num(row, ("priv", "private_memory_size")), 0)
                self.assertEqual(num(row, ("atom", "global_atomic_count", "atomics")), 0)
                print(f"GR combine R2 <{','.join(variant)}>: {vgpr} VGPR, {smem} B SMEM")
                self.assertLessEqual(vgpr, 64)
        self.assertLessEqual(required, seen)


if __name__ == "__main__":
    unittest.main()
