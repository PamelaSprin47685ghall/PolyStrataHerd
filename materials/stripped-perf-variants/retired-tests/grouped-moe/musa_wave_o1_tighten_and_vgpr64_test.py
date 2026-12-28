#!/usr/bin/env python3
"""Adversarial CCT & host-CTA 0-ULP test suite for Wave O-1, Wave O-2, and Wave N tightening.

Requirement ledger (ordered):
  Wave O-1 (imma_u3_g256_dense_r1_argmax{,_range}_kernel):
    O1_S: clean 2-arg void u3_stream128_u4_rN<R, RowStride> (no CARRY/make_uint4);
          both r1 argmax kernels stream via u3_stream128_u4_rN<1, 512> (never legacy u3_g256_gemv_r1),
          alias sx[512] and sm[64] in a __shared__ union, and carry __launch_bounds__(256, 2).
    O1_V: 0-ULP bit-exact (bmax, bidx, bsum) vs independent scalar oracle across adversarial witnesses
          (all-zero 3-bit codes -> -7, zero half-scale, exp underflow cutoffs around m-20, tie-break
          smallest global id across halves, unaligned tail logical_n_out=248320-13 with NaN/+Inf poison
          past vocab, nonzero block_start global id vs local slot, all-NaN empty softmax, negative out_scale).
    O1_W: strict single-pass weight footprint (each of 12*256 uint4 words read once, zero OOB),
          exact 4 stream calls per lane, and strict output canary footprint (only [local_b] written).
    O1_L: adversarial warp interleaving + controlled fault mutants prove missing union WAR barrier,
          local/global slot confusion, and local/global id confusion fail loudly.

  Wave O-2 (imma_gr_fused_{,moe_combine_}norm_down_20x4x256_r2_kernel + r4 m_rows boundary):
    O2_S: FIXED_TOP8 removed from combine_r2; both r2 kernels pack global pointers in __shared__ structs
          and keep the 16-warp s_wrms reduction left-associated.
    O2_V: 0-ULP bit-exact (comb_out, gr_xn, partials) vs independent scalar left-associated FP32 oracle
          across IS_U4 x {read, inject, combine} x w_smooth x zero_row x n_used x extremes x canceling
          experts x 16-warp left-association trap (2^24 + 15*1.0f) x r4 m_rows={1,2} tail boundaries.
    O2_W: strict CF-03 isolation (w_smooth never leaks into gr_xn), exact weight address/count checks,
          and canary protection on gr_xn, comb_out, and partials.
    O2_L: controlled fault mutants (reversed/tree s_wrms order, smooth-before-gr_xn, missing row WAR)
          fail loudly.

  Tightening & Regression Guard (T1..T5):
    T1: 14 pruned negative/zero-ROI Wave N switches/symbols/headers absent from features/*/{src,include}.
    T2: musa_sym_pp.hip resets drbt_hptrs_unusable[s]=false in sym_cleanup_all and allocates
        exact half_blocks in sym_lmhead_split_ensure (no GPU0 draft over-allocation).
    T3: U4/U8 direct IMMA operands, single-pass read footprint and masked stores over all 128 lanes.
    T4: high-value opt-in/production capabilities preserved.
    T5: third_party/upstream remains strictly clean (0 modified/untracked files).
"""

import pathlib
import re
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
FEATURES_DIR = REPO_ROOT / "features"
U4_SRC = FEATURES_DIR / "grouped-moe" / "src" / "imma_u4_experts.hip"
REPACK_SRC = FEATURES_DIR / "grouped-moe" / "src" / "imma_repack.hip"
SYMPP_SRC = FEATURES_DIR / "grouped-moe" / "src" / "musa_sym_pp.hip"
UPSTREAM_DIR = REPO_ROOT / "third_party" / "upstream"


def strip_cpp_comments(text: str) -> str:
    """Strip C/C++ comments while preserving string literals and newlines."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = text[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(text[i])
                    i += 1
                elif ch == q:
                    break
        elif c == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def extract_definition(text: str, name: str, *, host: bool = False) -> str:
    """Extract a complete top-level function/kernel definition (including template/attributes)."""
    if host:
        pat = re.compile(
            rf"(?m)^(?:(?:static|inline|extern\s+\"C\")\s+)*(?:void|bool|int|size_t)\s+{re.escape(name)}\s*\([^{{;]*?\)\s*(?:noexcept\s*)?\{{",
            re.DOTALL,
        )
    else:
        pat = re.compile(
            rf"(?m)^(?:template\s*<[^\n]+>\s*\n)?(?:__device__|__global__)[^{{;]*?\b{re.escape(name)}\s*\([^{{;]*?\)\s*\{{",
            re.DOTALL,
        )
    m = pat.search(text)
    if m is None:
        raise AssertionError(f"Missing definition: {name}")
    depth = 1
    for end in range(m.end(), len(text)):
        ch = text[end]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[m.start():end + 1]
    raise AssertionError(f"Unclosed definition: {name}")


def mutate_once(body: str, pattern: str, replacement: str) -> str:
    out, count = re.subn(pattern, replacement, body, count=1)
    if count != 1:
        raise AssertionError(f"Mutation site not uniquely matched ({count}): {pattern}")
    return out


# ============================================================================
# Shared self-contained host 256-lane CTA coroutine runtime
#   - Alternates even/odd warp execution order between barriers so missing
#     WAR barriers (e.g. union sx/sm or row0/row1 shared-memory reuse) trigger
#     deterministic observable corruption!
# ============================================================================
CTA_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
using std::isfinite;
using std::isnan;
using std::max;
using std::min;

constexpr int threads = 256, warp_size = 32, num_warps = threads / warp_size;
struct Index { int x, y, z; } threadIdx{}, blockIdx{};
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) float4 { float x, y, z, w; };

struct uint4;
static void record_u4(const uint4* src);
struct alignas(16) uint4 {
    uint32_t x, y, z, w;
    uint4() = default;
    uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : x(a), y(b), z(c), w(d) {}
    uint4(const uint4& v) { *this = v; }
    uint4& operator=(const uint4& v) {
        record_u4(&v);
        x = v.x; y = v.y; z = v.z; w = v.w;
        return *this;
    }
};
static_assert(sizeof(uint4) == 16);
static uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }

using __half = uint16_t;
static float __half2float(__half v) {
    const int e = int(v >> 10) & 31;
    if (e == 31) return (v & 1023) ? NAN : ((v & 32768) ? -INFINITY : INFINITY);
    const float f = std::ldexp(float((v & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
    return (v & 32768) ? -f : f;
}
static uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static int __float2int_rn(float v) { return int(std::nearbyint(v)); }
static float cta_rsqrtf(float f) { return 1.0f / std::sqrt(f); }
static uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t sum) {
    for (int i = 0; i < 32; i += 8) sum += ((a >> i) & 255u) * ((b >> i) & 255u);
    return sum;
}
#define __expf std::exp
static void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

enum class Phase { ready, barrier, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[16384];
    Phase phase = Phase::ready;
    uint32_t sent = 0, recv = 0;
    int key = 0;
};
struct Cta {
    std::array<Lane, threads> lanes;
    ucontext_t host{};
    void (*step)() = nullptr;
    std::exception_ptr error;
    int epoch = 0;
};
static Cta* cta = nullptr;

static void suspend(Phase p, int key) {
    auto& l = cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &cta->host) == 0, "swapcontext failed");
}

template <class T>
static T lane_shfl_xor(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    require(mask == 0xffffffffu && off > 0 && off < warp_size, "invalid shuffle");
    auto& l = cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, sizeof(value));
    suspend(Phase::shuffle, off);
    T out;
    std::memcpy(&out, &l.recv, sizeof(out));
    return out;
}

static void lane_entry() {
    try { cta->step(); } catch (...) { cta->error = std::current_exception(); }
    cta->lanes[threadIdx.x].phase = Phase::done;
    swapcontext(&cta->lanes[threadIdx.x].ctx, &cta->host);
}

static void execute(void (*step)(), bool adversarial_warp_order = true) {
    cta->step = step;
    cta->error = nullptr;
    cta->epoch = 0;
    for (int t = 0; t < threads; ++t) {
        auto& l = cta->lanes[t];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = nullptr;
        makecontext(&l.ctx, lane_entry, 0);
        l.phase = Phase::ready;
        l.key = 0;
    }

    auto advance_warp = [&](int w) {
        const int base = w * warp_size;
        while (true) {
            bool any_ready = false;
            for (int lane = 0; lane < warp_size; ++lane) {
                auto& l = cta->lanes[base + lane];
                if (l.phase == Phase::ready) {
                    any_ready = true;
                    threadIdx = {base + lane, 0, 0};
                    require(swapcontext(&cta->host, &l.ctx) == 0, "enter lane failed");
                    if (cta->error) std::rethrow_exception(cta->error);
                }
            }
            if (!any_ready) {
                // Check warp shuffle convergence.
                int shfl = 0, done = 0, bar = 0;
                for (int lane = 0; lane < warp_size; ++lane) {
                    const Phase p = cta->lanes[base + lane].phase;
                    if (p == Phase::shuffle) ++shfl;
                    else if (p == Phase::done) ++done;
                    else if (p == Phase::barrier) ++bar;
                }
                if (shfl > 0) {
                    require(shfl == warp_size, "divergent warp shuffle");
                    const int off = cta->lanes[base].key;
                    for (int lane = 0; lane < warp_size; ++lane) {
                        require(cta->lanes[base + lane].key == off, "mismatched shuffle offset");
                        cta->lanes[base + lane].recv = cta->lanes[base + (lane ^ off)].sent;
                        cta->lanes[base + lane].phase = Phase::ready;
                    }
                    continue;
                }
                require(done == warp_size || bar == warp_size, "divergent barrier inside warp");
                break;
            }
        }
    };

    while (true) {
        // Adversarial warp scheduling: alternate warp order per epoch to expose missing WAR barriers!
        std::array<int, num_warps> order{};
        if (adversarial_warp_order) {
            const bool flip = (cta->epoch & 1) != 0;
            // Run warp 0 first on even epochs (so warp 0 hits epilogue before warp 7 finishes K-loop
            // if a WAR barrier is missing), and reverse on odd epochs.
            for (int i = 0; i < num_warps; ++i) {
                const int idx = (i < 4) ? (i * 2) : ((i - 4) * 2 + 1);
                order[i] = flip ? (num_warps - 1 - idx) : idx;
            }
        } else {
            for (int i = 0; i < num_warps; ++i) order[i] = i;
        }
        for (int w : order) advance_warp(w);

        int bar = 0, done = 0;
        for (int t = 0; t < threads; ++t) {
            if (cta->lanes[t].phase == Phase::barrier) ++bar;
            else if (cta->lanes[t].phase == Phase::done) ++done;
        }
        if (done == threads) break;
        require(bar == threads, "divergent __syncthreads across warps");
        ++cta->epoch;
        for (int t = 0; t < threads; ++t) cta->lanes[t].phase = Phase::ready;
    }
}
'''


# ============================================================================
# Wave O-1 Host-CTA Witness (r1_argmax & r1_argmax_range)
# ============================================================================
O1_HARNESS = r'''
constexpr int width = 2048, group = 256;
constexpr int words_per_tile = 12 * threads;
constexpr float untouched = -94320.75f;
constexpr int32_t untouched_id = -17;

static const uint4* first_guard = nullptr;
static const uint4* selected_tile = nullptr;
static size_t arena_words = 0;
static std::array<int, words_per_tile> weight_reads{};
static std::array<int, threads> stream_calls{};
static int barrier_count = 0;

static void record_u4(const uint4* src) {
    if (!first_guard) return;
    const auto addr = reinterpret_cast<std::uintptr_t>(src);
    const auto base = reinterpret_cast<std::uintptr_t>(first_guard);
    if (addr < base || addr - base >= arena_words * sizeof(uint4)) return;
    const auto pick = reinterpret_cast<std::uintptr_t>(selected_tile);
    require(addr >= pick && addr - pick < words_per_tile * sizeof(uint4),
            "O1_W: read outside selected weight tile");
    const size_t idx = (addr - pick) / sizeof(uint4);
    require(++weight_reads[idx] == 1, "O1_W: weight uint4 word read more than once");
}

static void record_stream_segment() { ++stream_calls[threadIdx.x]; }

#define __syncthreads() ((void)(barrier_count += (threadIdx.x == 0)), suspend(Phase::barrier, __LINE__))
#define __shfl_xor_sync lane_shfl_xor

@DEVICE@

#undef __syncthreads
#undef __shfl_xor_sync

enum class Dist {
    varied,
    all_zero_codes,
    zero_half_scale,
    cutoff_in,
    cutoff_equal,
    cutoff_out,
    extreme_exp,
    all_ties,
    paired_tie_halves,
    all_nan,
    poison_tail,
    fma_before_xor,
    zero_x_scale,
};

struct Case {
    const char* name;
    bool ranged;
    int block_start;
    int local_b;
    int n_blocks;
    int vocab;
    float out_scale;
    Dist dist;
};

// Algorithm G coordinates: (kernel variant x block_start x tail alignment x adversarial distribution)
constexpr Case cases[] = {
    // Full kernel witnesses
    {"full-varied-mid",        false,    0,  731, 3880, 248320,  0.375f, Dist::varied},
    {"full-all-zero-codes",    false,    0,    0,    4,    256,  1.0f,   Dist::all_zero_codes},
    {"full-zero-half-scale",   false,    0,    2,    4,    256,  0.5f,   Dist::zero_half_scale},
    {"full-cutoff-in",         false,    0,   11,   32,   2048,  1.0f,   Dist::cutoff_in},
    {"full-cutoff-equal",      false,    0,   11,   32,   2048,  1.0f,   Dist::cutoff_equal},
    {"full-cutoff-out",        false,    0,   11,   32,   2048,  1.0f,   Dist::cutoff_out},
    {"full-extreme-exp",       false,    0,    1,    4,    256,  1.0f,   Dist::extreme_exp},
    {"full-all-ties",          false,    0,   17,   32,   2048,  1.0f,   Dist::all_ties},
    {"full-paired-tie-halves", false,    0,  458, 3880, 248320,  1.0f,   Dist::paired_tie_halves},
    {"full-all-nan",           false,    0,    0,    2,     65,  0.375f, Dist::all_nan},
    {"full-tail-248307-poison",false,    0, 3879, 3880, 248307,  0.375f, Dist::poison_tail},
    {"full-single-valid-col",  false,    0,    1,    2,     65,  0.375f, Dist::poison_tail},
    {"full-empty-past-vocab",  false,    0,    2,    3,    128,  0.375f, Dist::poison_tail},
    {"full-fma-before-xor",    false,    0,    0,    1,     64,  1.0f,   Dist::fma_before_xor},
    {"full-zero-x-scale",      false,    0,    3,    4,    256,  1.0f,   Dist::zero_x_scale},
    {"full-neg-out-scale",     false,    0,    5,    8,    512, -0.625f, Dist::varied},

    // Range kernel witnesses (nonzero block_start, local_b != glob_b64, unaligned tail)
    {"range-low-first",        true,     0,    0, 1940, 248320,  1.0f,   Dist::paired_tie_halves},
    {"range-high-first",       true,  1940,    0, 1940, 248320,  0.375f, Dist::varied},
    {"range-high-mid-global",  true,  1940,    7, 1940, 248320,  0.375f, Dist::varied},
    {"range-high-tail-248307", true,  1940, 1939, 1940, 248307,  0.375f, Dist::poison_tail},
    {"range-high-all-zero",    true,  1940,   13, 1940, 248320,  1.0f,   Dist::all_zero_codes},
    {"range-high-cutoff-in",   true,  1940,   29, 1940, 248320,  1.0f,   Dist::cutoff_in},
    {"range-high-cutoff-eq",   true,  1940,   29, 1940, 248320,  1.0f,   Dist::cutoff_equal},
    {"range-high-all-nan",     true,  1940,   41, 1940, 248320,  1.0f,   Dist::all_nan},
    {"range-high-ties",        true,  1940,   55, 1940, 248320,  1.0f,   Dist::all_ties},
    {"range-high-neg-scale",   true,  1940,   63, 1940, 248320, -0.25f,  Dist::extreme_exp},
    {"range-draft-last-pad",   true,     0, 1023, 1024, 131059,  0.375f, Dist::poison_tail},
};

static uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static bool is_cutoff_or_tie(Dist d) {
    return d == Dist::paired_tie_halves || d == Dist::cutoff_in ||
           d == Dist::cutoff_equal || d == Dist::cutoff_out;
}

static unsigned code_at(const Case& c, int col, int j) {
    const int glob_row = (c.block_start + c.local_b) * 64 + col;
    if (c.dist == Dist::all_zero_codes) return 0u; // (2*0 - 7) = -7, NOT 0!
    if (c.dist == Dist::zero_half_scale || c.dist == Dist::all_ties) return 5u; // identical across cols
    if (c.dist == Dist::poison_tail && glob_row >= c.vocab) return 7u;
    if (c.dist == Dist::fma_before_xor) return (j / 256 == 1) ? 3u : 4u;
    if (c.dist == Dist::extreme_exp) {
        if (col == 19) return 7u;
        if (col == 51) return 0u;
        return (col & 1) ? 4u : 3u;
    }
    if (is_cutoff_or_tie(c.dist)) {
        if (col == 7 || (c.dist == Dist::paired_tie_halves && col == 39)) return (j < 1024) ? 7u : 4u;
        return 3u;
    }
    return mix32(unsigned(col * 4093 + j * 17 + c.local_b * 131)) & 7u;
}

static uint16_t scale_bits_at(const Case& c, int col, int g, int lane) {
    const int glob_row = (c.block_start + c.local_b) * 64 + col;
    if (c.dist == Dist::all_nan) return 0x7e00u; // NaN
    if (c.dist == Dist::zero_half_scale) return 0x0000u; // +0.0
    if (c.dist == Dist::all_ties) return 0x3c00u; // 1.0
    if (c.dist == Dist::poison_tail && glob_row >= c.vocab) {
        constexpr uint16_t poison[] = {0x7e00u, 0x7c00u, 0x7bffu}; // NaN, +Inf, +65504
        return poison[col % 3];
    }
    if (c.dist == Dist::fma_before_xor) return (g == 0 && lane < 2) ? 0x7800u : 0x3c00u;
    if (c.dist == Dist::extreme_exp) {
        if (col == 19 || col == 51) return 0x5600u; // 96.0 -> huge +/- logits forcing exp underflow on losers
        return 0x3c00u;
    }
    if (is_cutoff_or_tie(c.dist)) {
        if (col == 7 || (c.dist == Dist::paired_tie_halves && col == 39)) return 0x3c00u; // logit = 7 + 1 = 8
        if (g == 0) return 0x4980u; // 11 -> -11
        if (c.dist == Dist::cutoff_in) return 0x3bfeu;    // -11 - 0.9990234375 = -11.9990234375 -> diff = -19.999023 > -20
        if (c.dist == Dist::cutoff_equal) return 0x3c00u; // -12 -> diff == -20 (strictly excluded!)
        return 0x3c01u; // diff < -20 (excluded!)
    }
    return uint16_t(0x1c01u + mix32(unsigned(col * 83 + g * 37 + lane * 11 + c.block_start)) % 3817u);
}

static int x_at(const Case& c, int j) {
    if (is_cutoff_or_tie(c.dist)) return (j == 0 || j == 1024) ? 1 : 0;
    if (c.dist == Dist::fma_before_xor) return (j < 512) ? 2 : ((j == 512 || j == 1024) ? 1 : 0);
    if (c.dist == Dist::extreme_exp) return (j == 0) ? 3 : 0;
    if (c.dist == Dist::all_ties || c.dist == Dist::zero_half_scale) return (j % 17 == 0) ? 5 : -3;
    const uint32_t s = mix32(unsigned(j * 911 + c.local_b * 31 + 17));
    if (c.dist == Dist::poison_tail) return int(s % 127u) + 1;
    return int(s % 255u) - 127;
}

struct Fixture {
    const Case c;
    int glob_b;
    int arena_tiles;
    std::unique_ptr<uint4[]> weights;
    std::vector<uint2> meta;
    std::vector<float> bmax, bsum;
    std::vector<int32_t> bidx;
    std::array<uint32_t, width / 4> packed{};
    std::array<int, width> x_signed{};
    float x_scale = 0.0f;

    explicit Fixture(const Case& cs)
        : c(cs),
          glob_b(cs.block_start + cs.local_b),
          arena_tiles(cs.local_b + 3),
          weights(new uint4[size_t(arena_tiles) * words_per_tile]),
          meta(size_t(cs.local_b + 2) * threads, uint2{0x7e00u, 0x7e00u}),
          bmax(size_t(cs.n_blocks) + 2u, untouched),
          bsum(size_t(cs.n_blocks) + 2u, untouched),
          bidx(size_t(cs.n_blocks) + 2u, untouched_id) {
        // Guard tiles before and after local_b.
        uint4* wt = weights.get() + size_t(cs.local_b + 1) * words_per_tile;
        uint2* mt = meta.data() + size_t(cs.local_b) * threads;
        using Words = std::array<uint32_t, 12>;
        for (int q = 0; q < threads; ++q) {
            const int col = q / 4, lane = q % 4;
            for (int g = 0; g < 2; ++g) {
                uint32_t codes_sum = 0;
                const int start = (4 * g + lane) * group;
                for (int seg = 0; seg < 2; ++seg) {
                    Words words{};
                    for (int triplet = 0; triplet < 4; ++triplet) {
                        for (int byte = 0; byte < 4; ++byte) {
                            uint32_t p = 0;
                            for (int j = 0; j < 8; ++j) {
                                const unsigned k = code_at(cs, col, start + seg * 128 + triplet * 32 + j * 4 + byte);
                                p |= k << (3 * j);
                                codes_sum += k;
                            }
                            for (int t = 0; t < 3; ++t)
                                words[3 * triplet + t] |= ((p >> (t * 8)) & 255u) << (byte * 8);
                        }
                    }
                    for (int a = 0; a < 3; ++a) {
                        wt[(g * 6 + seg * 3 + a) * threads + q] = uint4{
                            words[4 * a], words[4 * a + 1], words[4 * a + 2], words[4 * a + 3]};
                    }
                }
                (g == 0 ? mt[q].x : mt[q].y) = (codes_sum << 16) | scale_bits_at(cs, col, g, lane);
            }
        }
        x_scale = (cs.dist == Dist::zero_x_scale) ? 0.0f
                : (is_cutoff_or_tie(cs.dist) || cs.dist == Dist::fma_before_xor || cs.dist == Dist::extreme_exp ||
                   cs.dist == Dist::all_ties || cs.dist == Dist::zero_half_scale || cs.dist == Dist::all_zero_codes)
                  ? 1.0f
                  : 0.0413f;
        for (int j = 0; j < width; ++j) {
            x_signed[j] = x_at(cs, j);
            packed[j / 4] |= uint32_t(x_signed[j] + 128) << ((j % 4) * 8);
        }
    }
};

struct Expected { float max; int32_t id; float sum; };
static Expected scalar_oracle(const Fixture& f) {
    const Case& c = f.c;
    std::array<float, 64> logits;
    logits.fill(-INFINITY);
    Expected ex{-INFINITY, c.vocab, 0.0f};
    for (int col = 0; col < 64; ++col) {
        const int row = f.glob_b * 64 + col;
        if (row >= c.vocab) continue;
        std::array<float, 4> lanes{};
        for (int l = 0; l < 4; ++l) {
            for (int g = 0; g < 2; ++g) {
                const int start = (4 * g + l) * group;
                int dot = 0;
                for (int j = start; j < start + group; ++j) {
                    dot += (2 * int(code_at(c, col, j)) - 7) * f.x_signed[j];
                }
                lanes[l] = std::fma(float(dot), __half2float(scale_bits_at(c, col, g, l)), lanes[l]);
            }
        }
        const float acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        const float v = acc * (f.x_scale * c.out_scale);
        if (!isnan(v)) logits[col] = v;
        if (v > ex.max || (v == ex.max && row < ex.id && v > -INFINITY)) {
            ex.max = v;
            ex.id = row;
        }
    }
    std::array<float, 32> sums{};
    if (ex.max > -INFINITY) {
        for (int l = 0; l < 32; ++l) {
            for (int col : {l, l + 32}) {
                if (logits[col] > -INFINITY && logits[col] > ex.max - 20.0f) {
                    sums[l] += std::exp(logits[col] - ex.max);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            for (int i = 0; i < off; ++i) sums[i] += sums[i + off];
        }
        ex.sum = sums[0];
    }
    return ex;
}

static Fixture* g_fix = nullptr;
static int g_mode = 0; // 0=prod, 1=missing_war, 2=wrong_slot, 3=wrong_id

static void run_prod_full() {
    auto& f = *g_fix;
    imma_u3_g256_dense_r1_argmax_kernel(
        f.weights.get() + words_per_tile, f.meta.data(), f.packed.data(), &f.x_scale,
        f.bmax.data() + 1, f.bidx.data() + 1, f.bsum.data() + 1, f.c.vocab, f.c.out_scale);
}
static void run_prod_range() {
    auto& f = *g_fix;
    imma_u3_g256_dense_r1_argmax_range_kernel(
        f.weights.get() + words_per_tile, f.meta.data(), f.packed.data(), &f.x_scale,
        f.bmax.data() + 1, f.bidx.data() + 1, f.bsum.data() + 1,
        f.c.block_start, f.c.vocab, f.c.out_scale);
}
@MUTANT_WRAPPERS@

static void verify_one(const Case& c, void (*fn)(), bool check_stream) {
    Fixture f(c);
    g_fix = &f;
    first_guard = f.weights.get();
    selected_tile = first_guard + size_t(c.local_b + 1) * words_per_tile;
    arena_words = size_t(f.arena_tiles) * words_per_tile;
    weight_reads.fill(0);
    stream_calls.fill(0);
    barrier_count = 0;
    blockIdx = {c.local_b, 0, 0};

    execute(fn, true);
    first_guard = selected_tile = nullptr;

    require(std::all_of(weight_reads.begin(), weight_reads.end(), [](int n) { return n == 1; }),
            "O1_W: incomplete single-pass weight read");
    if (check_stream) {
        require(std::all_of(stream_calls.begin(), stream_calls.end(), [](int n) { return n == 4; }),
                "O1_S/O1_W: expected 4 u3_stream128_u4_rN calls per lane (2 passes x 2 segs)");
    }

    // Verify zero out-of-footprint writes
    for (size_t i = 0; i < f.bmax.size(); ++i) {
        if (int(i) == c.local_b + 1) continue;
        require(std::memcmp(&f.bmax[i], &untouched, 4) == 0 &&
                std::memcmp(&f.bsum[i], &untouched, 4) == 0 &&
                f.bidx[i] == untouched_id,
                "O1_W: wrote outside [local_b]");
    }

    const Expected ex = scalar_oracle(f);
    // Witness sanity assertions so degenerate fixtures never silently become no-ops
    if (c.dist == Dist::all_ties || c.dist == Dist::zero_half_scale) {
        require(ex.id == f.glob_b * 64 && ex.sum == 64.0f, "bad all-ties/zero-scale fixture");
    }
    if (c.dist == Dist::paired_tie_halves) require(ex.id == f.glob_b * 64 + 7, "bad paired-tie fixture");
    if (c.dist == Dist::cutoff_in) require(ex.sum > 1.0f, "bad cutoff-in fixture");
    if (c.dist == Dist::cutoff_equal || c.dist == Dist::cutoff_out) require(ex.sum == 1.0f, "bad cutoff-out fixture");
    if (c.dist == Dist::all_nan) {
        require(std::isinf(ex.max) && ex.max < 0 && ex.id == c.vocab && ex.sum == 0.0f, "bad all-nan fixture");
    }

    const size_t slot = size_t(c.local_b + 1);
    if (std::memcmp(&f.bmax[slot], &ex.max, 4) != 0) {
        throw std::runtime_error(std::string(c.name) + ": bmax bits differ (" +
                                 std::to_string(f.bmax[slot]) + " vs " + std::to_string(ex.max) + ")");
    }
    if (f.bidx[slot] != ex.id) {
        throw std::runtime_error(std::string(c.name) + ": bidx differs (" +
                                 std::to_string(f.bidx[slot]) + " vs " + std::to_string(ex.id) + ")");
    }
    if (std::memcmp(&f.bsum[slot], &ex.sum, 4) != 0) {
        throw std::runtime_error(std::string(c.name) + ": bsum bits differ (" +
                                 std::to_string(f.bsum[slot]) + " vs " + std::to_string(ex.sum) + ")");
    }
}

int main(int argc, char** argv) {
    auto state = std::make_unique<Cta>();
    cta = state.get();
    const std::string mode = (argc > 1) ? argv[1] : "all";
    try {
        if (mode == "all") {
            for (const auto& c : cases) {
                verify_one(c, c.ranged ? run_prod_range : run_prod_full, false);
            }
        } else if (mode == "stream") {
            verify_one(cases[0], run_prod_full, true);
            verify_one(cases[17], run_prod_range, true);
        } @MUTANT_DISPATCH@
        else {
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


# ============================================================================
# Wave O-2 Host-CTA Witness (gr_fused_norm_down_r2, gr_fused_moe_combine_norm_down_r2,
# plus r4 m_rows={1,2} tail boundary)
# ============================================================================
O2_HARNESS = r'''
constexpr int width = 2048, streams = 4, input_w = width * streams, pad = 16;
constexpr size_t extra_vectors = 4 * threads;
constexpr float canary = -712345.25f;
constexpr float eps = 1.0e-5f;
static constexpr uint16_t smooth_bits[] = {0x3800, 0x3a00, 0x3e00, 0x4000};
static constexpr float smooth_scale[] = {0.5f, 0.75f, 1.5f, 2.0f};

enum class Op { read, inject, combine, r4_read, r4_combine };
struct Case {
    const char* name;
    Op op;
    bool u4, smooth;
    int ks, tile, zero_row, experts;
    int active_cols;
    int total_rows; // used by r4 cases (1 or 2 -> tests m_rows=1, m_rows=2 boundary)
    bool extremes;
    bool canceling;
    bool left_assoc_trap; // sets s_wrms[0]=2^24, s_wrms[1..15]=1.0f to falsify tree/right-assoc reductions!
};

constexpr Case cases[] = {
    // R2 Norm+Down (IS_U4 x WRITE_PREV x w_smooth x zero_row x left_assoc_trap)
    {"r2-read-u8-base",         Op::read,       false, false, 0,  0, -1,  1, 256, 2, false, false, false},
    {"r2-read-u4-smooth-z0",    Op::read,       true,  true,  3, 15,  0,  1, 256, 2, false, false, false},
    {"r2-read-u4-smooth-sub0",  Op::read,       true,  true,  2,  0, -1,  1, 260, 2, false, false, false},
    {"r2-inject-u8-z1",         Op::inject,     false, false, 1, 15,  1,  1, 256, 2, false, false, false},
    {"r2-inject-u4-smooth-ext", Op::inject,     true,  true,  2,  0, -1,  1, 260, 2, true,  false, false},
    {"r2-read-u8-wrms-trap",    Op::read,       false, false, 0,  0, -1,  1, 256, 2, false, false, true},
    {"r2-inject-u4-wrms-trap",  Op::inject,     true,  true,  1,  0, -1,  1, 256, 2, false, false, true},

    // R2 MoE-Combine+Norm+Down (IS_U4 x w_smooth x n_used={1,8,16} x canceling x extremes x left_assoc_trap)
    {"r2-comb-u8-e8-sub0-ks0",  Op::combine,    false, false, 0,  0, -1,  8, 256, 2, false, true,  false},
    {"r2-comb-u8-e16-pad320",   Op::combine,    false, false, 3, 15, -1, 16, 260, 2, true,  false, false},
    {"r2-comb-u4-smooth-e8-z0", Op::combine,    true,  true,  0,  0,  0,  8, 256, 2, false, false, false},
    {"r2-comb-u4-smooth-e1-z1", Op::combine,    true,  true,  2,  3,  1,  1, 260, 2, true,  false, false},
    {"r2-comb-u4-smooth-e16",   Op::combine,    true,  true,  0,  0, -1, 16, 256, 2, false, true,  false},
    {"r2-comb-u8-wrms-trap",    Op::combine,    false, false, 0,  0, -1,  8, 256, 2, false, false, true},
    {"r2-comb-u4-wrms-trap",    Op::combine,    true,  true,  0,  0, -1,  8, 256, 2, false, false, true},

    // R4 tail boundaries: m_rows=1 and m_rows=2 (verifies unused rows untouched & 0-ULP on active rows)
    {"r4-read-m1-u4-smooth",    Op::r4_read,    true,  true,  0,  0, -1,  1, 256, 1, false, false, false},
    {"r4-read-m2-u8-wrms-trap", Op::r4_read,    false, false, 1,  0, -1,  1, 260, 2, false, false, true},
    {"r4-comb-m1-u4-smooth",    Op::r4_combine, true,  true,  0,  0, -1,  8, 256, 1, false, true,  false},
    {"r4-comb-m2-u8-cancel",    Op::r4_combine, false, false, 0,  0, -1,  8, 260, 2, false, true,  false},
};

static unsigned weight_code(int col, int at, bool u4) {
    const unsigned a = unsigned(at) * 0x9e3779b9u + unsigned(col) * 0x45d9f3bu;
    return (a ^ (a >> 11) ^ (a >> 23)) & (u4 ? 15u : 255u);
}
static float sample_val(int i, int profile) {
    const int v = (i * 43 + (i / 19) * 23 + profile * 17) % 147 - 73;
    return float(v) * (0.008163f + 0.000473f * float(profile));
}

struct Data {
    Case c;
    int rows_alloc;
    int physical, n_out_padded;
    std::vector<uint4> w;
    std::vector<float> r, ao, fo, d, wn, wm, inj, sg;
    std::array<uint16_t, input_w> sm{};
    std::vector<float> xn, co, partial;
    std::array<int, threads> loads{};

    explicit Data(const Case& item)
        : c(item),
          rows_alloc((item.op == Op::r4_read || item.op == Op::r4_combine) ? 4 : 2),
          physical(input_w / (item.u4 ? 128 : 64)),
          n_out_padded((item.active_cols + 63) & ~63),
          w(size_t(n_out_padded / 64) * physical * 256 + extra_vectors),
          r(size_t(rows_alloc) * input_w, 0.0f),
          ao(size_t(rows_alloc) * width, 0.0f),
          fo(size_t(rows_alloc) * width, 0.0f),
          d(size_t(rows_alloc) * item.experts * width, 0.0f),
          wn(input_w),
          wm(size_t(rows_alloc) * item.experts, 0.0f),
          inj(size_t(rows_alloc) * streams, 0.0f),
          sg(size_t(rows_alloc), 0.0f),
          xn(size_t(rows_alloc) * input_w + 2 * pad, canary),
          co(size_t(rows_alloc) * width + 2 * pad, canary),
          partial(size_t(rows_alloc) * streams * n_out_padded + 2 * pad, canary) {
        const int tile_width = input_w / physical;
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
        for (int row = 0; row < rows_alloc; ++row) {
            sg[row] = (row & 1) ? -0.317f : 1.481f;
            for (int s = 0; s < streams; ++s) inj[row * streams + s] = sample_val((row * streams + s) * 19, 8) * 7.923f;
        }
        for (int i = 0; i < input_w; ++i) {
            wn[i] = 0.75f + sample_val(i, 6);
            sm[i] = smooth_bits[(i / 7 + i / width) % 4];
        }
        if (c.left_assoc_trap) {
            // Craft x so warp-0 s_wrms[0] = 2^24 and s_wrms[1..15] = 1.0f each:
            // Left-associated ((((2^24 + 1) + 1) ...) + 1) == 2^24 (ulp(2^24)=2),
            // whereas tree/right-associated 2^24 + 15 == 2^24 + 16 (differs by 8 ULP!).
            for (int row = 0; row < c.total_rows; ++row) {
                const int at = (row * streams + c.ks) * width;
                r[at + 0] = (row == 0) ? 4096.0f : -4096.0f;
                for (int g = 1; g < 16; ++g) r[at + g * 128] = (g & 1) ? 1.0f : -1.0f;
                // Keep ao/fo/d zero so x == r_io cleanly triggers the exact 16-warp reduction trap!
                for (int e = 0; e < c.experts; ++e) wm[row * c.experts + e] = 0.0f;
            }
            for (int i = 0; i < input_w; ++i) wn[i] = 1.0f;
            return;
        }
        for (int i = 0; i < rows_alloc * input_w; ++i)
            r[i] = (i / input_w == c.zero_row) ? 0.0f : sample_val(i, 1);
        for (int i = 0; i < rows_alloc * width; ++i) {
            if (i / width == c.zero_row) continue;
            ao[i] = sample_val(i, 2);
            fo[i] = sample_val(i, 3);
        }
        for (int i = 0; i < int(d.size()); ++i) {
            if (i / (c.experts * width) != c.zero_row) d[i] = sample_val(i, 4 + (i / width) % 7);
        }
        for (int i = 0; i < int(wm.size()); ++i) wm[i] = sample_val(i, 7) * ((i % 3 == 0) ? 13.119f : -0.527f);
        if (c.canceling) {
            constexpr float weights[2][8] = {
                {0x1p22f, 0.125f, -0x1p22f, -1.5f, 0.25f, 0.0f, 1.0f, -3.25f},
                {-0x1p22f, -0.0625f, 0x1p22f, 1.25f, -0.75f, -1.0f, 0.0f, 5.5f},
            };
            for (int row = 0; row < std::min(c.total_rows, 2); ++row) {
                const int first = row * c.experts;
                for (int e = 0; e < std::min(c.experts, 8); ++e) wm[first + e] = weights[row][e];
                for (int j = 0; j < width; ++j) {
                    d[first * width + j] = d[(first + 2) * width + j] = (j & 1) ? 1.125f : -1.0f;
                    if (c.experts >= 8) d[(first + 7) * width + j] = (row == 0) ? 0.875f : -0.375f;
                }
            }
        }
        if (c.extremes) {
            for (int row = 0; row < c.total_rows; ++row) {
                const float amp = (row == 0) ? 0x1p15f : 0x1p-15f;
                for (int j = 0; j < input_w; ++j) r[row * input_w + j] *= amp;
                for (int j = 0; j < width; ++j) { ao[row * width + j] *= amp; fo[row * width + j] *= amp; }
                for (int j = 0; j < c.experts * width; ++j) d[row * c.experts * width + j] *= amp;
            }
        }
    }
    const uint16_t* smooth() const { return c.smooth ? sm.data() : nullptr; }
};

static Data* g_data = nullptr;
static void record_u4(const uint4* src) {
    if (!g_data) return;
    const auto addr = reinterpret_cast<std::uintptr_t>(src);
    const auto base = reinterpret_cast<std::uintptr_t>(g_data->w.data());
    if (addr < base || addr - base >= g_data->w.size() * sizeof(uint4)) return;
    const size_t idx = (addr - base) / sizeof(uint4);
    require(idx < g_data->w.size() - extra_vectors, "O2_W: weight load outside matrix");
    const int t = threadIdx.x;
    const int step = g_data->loads[t]++;
    const int per_stream = g_data->physical / streams;
    require(step < per_stream / 4, "O2_W: unexpected extra weight load");
    const int channel = g_data->c.tile * 16 + (t % 64) / 4;
    const int kt = g_data->c.ks * per_stream + t / 64 + step * 4;
    const size_t want = (size_t(channel / 64) * g_data->physical + kt) * 256 + (channel % 64) * 4 + t % 4;
    require(idx == want, "O2_W: unexpected weight load address");
}

#define __syncthreads() suspend(Phase::barrier, __LINE__)
#define __shfl_xor_sync lane_shfl_xor
#define rsqrtf cta_rsqrtf
@DEVICE@
#undef rsqrtf
#undef __syncthreads
#undef __shfl_xor_sync

struct Expected { std::vector<float> xn, co, partial; };
static Expected scalar_oracle(const Data& a) {
    const Case& c = a.c;
    Expected out{a.xn, a.co, a.partial};
    const bool is_comb = (c.op == Op::combine || c.op == Op::r4_combine);
    const bool is_inj = (c.op == Op::inject);
    for (int row = 0; row < c.total_rows; ++row) {
        const int stream = row * streams + c.ks;
        const int at = stream * width;
        const float gate = (is_comb || is_inj) ? 2.0f * (1.0f / (1.0f + expf(-a.inj[stream] * 0.25f))) : 0.0f;
        const float sgv = 1.0f / (1.0f + expf(-a.sg[row]));
        std::array<float, width> x{};
        for (int j = 0; j < width; ++j) {
            float y = a.r[at + j];
            if (is_comb) {
                float acc = a.fo[row * width + j] * sgv;
                for (int e = 0; e < c.experts; ++e) {
                    const int ew = row * c.experts + e;
                    acc = fmaf(a.wm[ew], a.d[ew * width + j], acc);
                }
                if (c.ks == 0 && c.tile == 0) out.co[pad + row * width + j] = acc;
                y = fmaf(acc, gate, y);
            } else if (is_inj) {
                y = fmaf(a.ao[row * width + j], gate, y);
            }
            x[j] = y;
        }
        std::array<float, 16> groups{};
        for (int g = 0; g < 16; ++g) {
            std::array<float, 32> lanes{};
            for (int l = 0; l < 32; ++l) {
                const float* p = &x[g * 128 + l * 4];
                lanes[l] = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3];
            }
            for (int off = 16; off > 0; off >>= 1)
                for (int l = 0; l < off; ++l) lanes[l] += lanes[l + off];
            groups[g] = lanes[0];
        }
        float ss = groups[0];
        for (int g = 1; g < 16; ++g) ss += groups[g];
        if (c.left_assoc_trap) {
            // Confirm trap actually distinguishes left-assoc (2^24) from right/tree-assoc (2^24+16)!
            float right_sum = 0.0f;
            for (int g = 1; g < 16; ++g) right_sum += groups[g];
            require(__float_as_uint(ss) != __float_as_uint(groups[0] + right_sum), "weak left-assoc trap");
        }
        const float inv = 1.0f / std::sqrt(ss * (1.0f / width) + eps);
        float amax = 0.0f;
        for (int j = 0; j < width; ++j) {
            const float norm = (x[j] * inv) * a.wn[c.ks * width + j];
            if (c.tile == 0) out.xn[pad + at + j] = norm;
            const int shape = ((c.ks * width + j) / 7 + c.ks) % 4;
            x[j] = (c.u4 && c.smooth) ? (norm * smooth_scale[shape]) : norm;
            amax = std::max(amax, std::fabs(x[j]));
        }
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float mul = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        std::array<int, width> q{};
        for (int j = 0; j < width; ++j) q[j] = std::clamp(int(std::nearbyint(x[j] * mul)), -127, 127);
        for (int col = c.tile * 16; col < c.tile * 16 + 16; ++col) {
            int dot = 0;
            for (int j = 0; j < width; ++j) {
                const int wv = int(weight_code(col, c.ks * width + j, c.u4)) - (c.u4 ? 8 : 128);
                dot += wv * q[j];
            }
            out.partial[pad + stream * a.n_out_padded + col] = float(dot) * scale;
        }
    }
    return out;
}

static void assert_plane_eq(const std::vector<float>& got, const std::vector<float>& want,
                            const char* label, const char* cname) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (__float_as_uint(got[i]) != __float_as_uint(want[i])) {
            throw std::runtime_error(std::string(cname) + ": " + label + " bit mismatch at " +
                                     std::to_string(i) + " (" + std::to_string(got[i]) + " vs " +
                                     std::to_string(want[i]) + ")");
        }
    }
}

template <bool U4, bool Write>
static void run_r2_norm() {
    Data& a = *g_data;
    imma_gr_fused_norm_down_20x4x256_r2_kernel<U4, Write>(
        a.w.data(), a.r.data(), a.ao.data(), a.inj.data(), a.wn.data(), a.smooth(),
        a.xn.data() + pad, a.partial.data() + pad, a.n_out_padded, eps);
}
template <bool U4>
static void run_r2_comb() {
    Data& a = *g_data;
    imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<U4>(
        a.w.data(), a.r.data(), a.fo.data(), a.sg.data(), a.d.data(), a.wm.data(), a.inj.data(),
        a.wn.data(), a.smooth(), a.xn.data() + pad, a.co.data() + pad, a.partial.data() + pad,
        a.n_out_padded, a.c.experts, eps);
}
template <bool U4>
static void run_r4_norm() {
    Data& a = *g_data;
    imma_gr_fused_norm_down_20x4x256_r4_kernel<U4, false>(
        a.w.data(), a.r.data(), a.ao.data(), a.inj.data(), a.wn.data(), a.smooth(),
        a.xn.data() + pad, a.partial.data() + pad, input_w, a.n_out_padded, a.c.total_rows, eps);
}
template <bool U4>
static void run_r4_comb() {
    Data& a = *g_data;
    imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<U4>(
        a.w.data(), a.r.data(), a.fo.data(), a.sg.data(), a.d.data(), a.wm.data(), a.inj.data(),
        a.wn.data(), a.smooth(), a.xn.data() + pad, a.co.data() + pad, a.partial.data() + pad,
        input_w, a.n_out_padded, a.c.experts, a.c.total_rows, eps);
}
@MUTANT_WRAPPERS@

static void verify_one(const Case& c, void (*fn)()) {
    Data a(c);
    const Expected ex = scalar_oracle(a);
    g_data = &a;
    blockIdx = {c.tile, c.ks, 0};
    execute(fn, true);
    g_data = nullptr;
    const int expected_loads = a.physical / streams / 4;
    for (int n : a.loads) require(n == expected_loads, "O2_W: wrong weight load count");
    assert_plane_eq(a.co, ex.co, "comb_out", c.name);
    assert_plane_eq(a.xn, ex.xn, "gr_xn", c.name);
    assert_plane_eq(a.partial, ex.partial, "partials", c.name);
}

int main(int argc, char** argv) {
    auto state = std::make_unique<Cta>();
    cta = state.get();
    const std::string mode = (argc > 1) ? argv[1] : "all";
    try {
        if (mode == "all") {
            for (const auto& c : cases) {
                void (*fn)() = nullptr;
                if (c.op == Op::read) fn = c.u4 ? run_r2_norm<true, false> : run_r2_norm<false, false>;
                else if (c.op == Op::inject) fn = c.u4 ? run_r2_norm<true, true> : run_r2_norm<false, true>;
                else if (c.op == Op::combine) fn = c.u4 ? run_r2_comb<true> : run_r2_comb<false>;
                else if (c.op == Op::r4_read) fn = c.u4 ? run_r4_norm<true> : run_r4_norm<false>;
                else if (c.op == Op::r4_combine) fn = c.u4 ? run_r4_comb<true> : run_r4_comb<false>;
                verify_one(c, fn);
            }
        } @MUTANT_DISPATCH@
        else {
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


def build_o1_source(clean_u4: str) -> str:
    full_k = extract_definition(clean_u4, "imma_u3_g256_dense_r1_argmax_kernel")
    range_k = extract_definition(clean_u4, "imma_u3_g256_dense_r1_argmax_range_kernel")
    stream_rn = extract_definition(clean_u4, "u3_stream128_u4_rN")
    stream_rn = stream_rn.replace("{", "{\n    record_stream_segment();", 1)
    helpers = [
        extract_definition(clean_u4, "u3_dp12_u4_rN"),
        stream_rn,
    ]
    # Include legacy helpers only if kernels still call u3_g256_gemv_r1 (RED phase compiles cleanly
    # so behavioral/stream/contract tests report the exact missing-contract RED failure).
    if "u3_g256_gemv_r1" in full_k or "u3_g256_gemv_r1" in range_k:
        for h in ("u3_dp12_u4", "u3_stream128_u4", "u3_g256_gemv_r1"):
            helpers.append(extract_definition(clean_u4, h))

    # Controlled mutants: prove witness catches missing WAR, local/global slot bug, local/global id bug.
    mutant_defs = []
    mutant_wrappers = []
    mutant_dispatch = []

    # Mutant 1: remove the WAR barrier before writing sm[] (only applicable when union is present;
    # otherwise remove the barrier before sm[tid] read).
    sm_write_pos = full_k.find("sm[r]")
    if sm_write_pos < 0:
        sm_write_pos = full_k.find("sm[")
    bar_before_sm = full_k.rfind("__syncthreads();", 0, sm_write_pos)
    if bar_before_sm >= 0:
        m_war = (full_k[:bar_before_sm] + full_k[bar_before_sm:].replace("__syncthreads();", "", 1))
        m_war = m_war.replace("imma_u3_g256_dense_r1_argmax_kernel", "mutant_full_no_war", 1)
        mutant_defs.append(m_war)
        mutant_wrappers.append(
            "static void run_mut_war() {\n"
            "    auto& f = *g_fix;\n"
            "    mutant_full_no_war(f.weights.get() + words_per_tile, f.meta.data(), f.packed.data(), &f.x_scale,\n"
            "        f.bmax.data() + 1, f.bidx.data() + 1, f.bsum.data() + 1, f.c.vocab, f.c.out_scale);\n"
            "}"
        )
        mutant_dispatch.append('else if (mode == "mut-war") verify_one(cases[0], run_mut_war, false);')

    # Mutant 2: range kernel writes bmax[local_b + 1] instead of bmax[local_b] -> caught by canary check!
    m_slot = re.sub(
        r"\bbmax\s*\[\s*((?:e_)?local_b)\s*\]",
        r"bmax[\1 + 1]",
        range_k,
        count=1,
    )
    if m_slot != range_k:
        m_slot = m_slot.replace("imma_u3_g256_dense_r1_argmax_range_kernel", "mutant_range_bad_slot", 1)
        mutant_defs.append(m_slot)
        mutant_wrappers.append(
            "static void run_mut_slot() {\n"
            "    auto& f = *g_fix;\n"
            "    mutant_range_bad_slot(f.weights.get() + words_per_tile, f.meta.data(), f.packed.data(), &f.x_scale,\n"
            "        f.bmax.data() + 1, f.bidx.data() + 1, f.bsum.data() + 1, f.c.block_start, f.c.vocab, f.c.out_scale);\n"
            "}"
        )
        mutant_dispatch.append('else if (mode == "mut-slot") verify_one(cases[18], run_mut_slot, false);')

    # Mutant 3: range kernel computes global token id using local_b instead of glob_b64!
    m_id = re.sub(r"\bglob_b64\s*\*\s*64\b", "local_b * 64", range_k)
    if m_id == range_k:
        # Also handle parked s_ep global block spelling
        m_id = re.sub(r"\bblock_start\s*\+\s*local_b\b", "local_b", range_k, count=1)
    if m_id != range_k:
        m_id = m_id.replace("imma_u3_g256_dense_r1_argmax_range_kernel", "mutant_range_local_id", 1)
        mutant_defs.append(m_id)
        mutant_wrappers.append(
            "static void run_mut_id() {\n"
            "    auto& f = *g_fix;\n"
            "    mutant_range_local_id(f.weights.get() + words_per_tile, f.meta.data(), f.packed.data(), &f.x_scale,\n"
            "        f.bmax.data() + 1, f.bidx.data() + 1, f.bsum.data() + 1, f.c.block_start, f.c.vocab, f.c.out_scale);\n"
            "}"
        )
        mutant_dispatch.append('else if (mode == "mut-id") verify_one(cases[18], run_mut_id, false);')

    device = "\n".join((*helpers, full_k, range_k, *mutant_defs))
    device = re.sub(r"\basm\s+volatile\([^;]+\);", "", device)
    return (
        CTA_PRELUDE
        + O1_HARNESS.replace("@DEVICE@", device)
        .replace("@MUTANT_WRAPPERS@", "\n".join(mutant_wrappers))
        .replace("@MUTANT_DISPATCH@", "\n        ".join(mutant_dispatch))
    )


def build_o2_source(clean_repack: str) -> str:
    support_names = (
        "imma_block_max_256_shfl",
        "imma_block_sum_u_256_shfl",
        "pack4_u8_from_f4",
        "imma_apply_smooth_f4",
        "imma_gr_down_project_r2",
    )
    helpers = [extract_definition(clean_repack, n) for n in support_names]
    norm_r2 = extract_definition(clean_repack, "imma_gr_fused_norm_down_20x4x256_r2_kernel")
    comb_r2 = extract_definition(clean_repack, "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel")
    norm_r4 = extract_definition(clean_repack, "imma_gr_fused_norm_down_20x4x256_r4_kernel")
    comb_r4 = extract_definition(clean_repack, "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel")

    # Mutant 1: right-associated s_wrms reduction (falsified by left_assoc_trap!)
    m_wrms = mutate_once(
        norm_r2,
        r"float ss_tot = s_wrms\[0\];\s*(?:#pragma unroll(?:\s+\d+)?\s*)?for\s*\(\s*int i = 1;\s*i < 16;\s*\+\+i\s*\)\s*ss_tot \+= s_wrms\[i\];",
        "float ss_tail = 0.0f; for (int i = 1; i < 16; ++i) ss_tail += s_wrms[i]; float ss_tot = s_wrms[0] + ss_tail;",
    ).replace("imma_gr_fused_norm_down_20x4x256_r2_kernel", "mutant_norm_r2_right_wrms", 1)

    # Mutant 2: smooth leaks into gr_xn (violates CF-03!)
    m_smooth = mutate_once(
        norm_r2,
        r"(\[tid\]\s*=\s*)c0\s*;",
        r"\1imma_apply_smooth_f4(c0, w_smooth + size_t(ks) * 2048u, tid);",
    ).replace("imma_gr_fused_norm_down_20x4x256_r2_kernel", "mutant_norm_r2_leak_smooth", 1)

    # Mutant 3: remove barrier publishing s_wrms in combine_r2 (exposes warp-skew RAW/WAR race!)
    m_war = mutate_once(
        comb_r2,
        r"(s_wrms\[8 \+ \(tid >> 5\)\] = ss1;\s*\}\s*)__syncthreads\(\);",
        r"\1/* removed barrier */",
    ).replace(
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel", "mutant_comb_r2_no_row_war", 1
    )

    mutant_wrappers = (
        "static void run_mut_wrms() {\n"
        "    Data& a = *g_data;\n"
        "    mutant_norm_r2_right_wrms<false, false>(\n"
        "        a.w.data(), a.r.data(), a.ao.data(), a.inj.data(), a.wn.data(), a.smooth(),\n"
        "        a.xn.data() + pad, a.partial.data() + pad, a.n_out_padded, eps);\n"
        "}\n"
        "static void run_mut_smooth() {\n"
        "    Data& a = *g_data;\n"
        "    mutant_norm_r2_leak_smooth<true, false>(\n"
        "        a.w.data(), a.r.data(), a.ao.data(), a.inj.data(), a.wn.data(), a.smooth(),\n"
        "        a.xn.data() + pad, a.partial.data() + pad, a.n_out_padded, eps);\n"
        "}\n"
        "static void run_mut_comb_war() {\n"
        "    Data& a = *g_data;\n"
        "    mutant_comb_r2_no_row_war<false>(\n"
        "        a.w.data(), a.r.data(), a.fo.data(), a.sg.data(), a.d.data(), a.wm.data(), a.inj.data(),\n"
        "        a.wn.data(), a.smooth(), a.xn.data() + pad, a.co.data() + pad, a.partial.data() + pad,\n"
        "        a.n_out_padded, a.c.experts, eps);\n"
        "}"
    )
    mutant_dispatch = (
        'else if (mode == "mut-wrms") verify_one(cases[5], run_mut_wrms);\n'
        '        else if (mode == "mut-smooth") verify_one(cases[2], run_mut_smooth);\n'
        '        else if (mode == "mut-comb-war") verify_one(cases[7], run_mut_comb_war);'
    )

    device = "\n".join((*helpers, norm_r2, comb_r2, norm_r4, comb_r4, m_wrms, m_smooth, m_war))
    device = re.sub(r"\basm\s+volatile\([^;]+\);", "", device)
    return (
        CTA_PRELUDE
        + O2_HARNESS.replace("@DEVICE@", device)
        .replace("@MUTANT_WRAPPERS@", mutant_wrappers)
        .replace("@MUTANT_DISPATCH@", mutant_dispatch)
    )


# IMMA consumes 64 A words and 32 B words, yet all 128 lanes issue the
# instruction. Check the actual operands on each issue (not the loop syntax).
DIRECT_HARNESS = r'''
#define __syncthreads() suspend(Phase::barrier, __LINE__)
constexpr int padded = 128, logical = padded - 3;
static uint4 weights[3 * 256 * 2]; // one full tile of guards on the right
static int reads[std::size(weights)], issues[threads];
static int words, active_rows, tiles, subs, batches, first;
static uint32_t word(unsigned i) { return (i + 1) * 0x9e3779b9u; }
static uint32_t input(unsigned i) { return (i + 17) * 0x85ebca6bu; }
struct Input {
    mutable int count = 0;
    operator uint32_t() const;
};
static Input x[17 * 64];
Input::operator uint32_t() const {
    const int i = int(this - x);
    require(i >= 0 && i < active_rows * tiles * words * 4, "read after final activation tile");
    require(++count == 1, "activation word read twice");
    return input(i);
}
static void record_u4(const uint4* src) {
    auto addr = reinterpret_cast<uintptr_t>(src);
    auto base = reinterpret_cast<uintptr_t>(weights);
    if (addr >= base && addr < base + sizeof(weights)) {
        const int i = int((addr - base) / sizeof(uint4));
        require(i < tiles * 512, "read after final weight tile");
        require(++reads[i] == 1, "weight vector read twice");
    }
    // GCC/Clang pattern-fill automatic storage. The retired ping-pong half
    // must not be copied from an uninitialized vector even on the last step.
    if (src->x == src->y && src->x == src->z && src->x == src->w)
        require(src->x != 0xfefefefeu && src->x != 0xaaaaaaaau, "uninitialized vector copy");
}
static void __musa_imma_m16n8k16_mma(int* out, int* a, int* b, int* acc, int, int, int, bool, int, int) {
    const int lane = threadIdx.x;
    int i = issues[lane]++;
    const bool u4 = words == 8;
    // Both paths finish a stripe for one batch before advancing to the next.
    const int elem = i % words;
    const int batch = (i / words) % batches;
    i /= words * batches;
    const int sub = i % subs, kt = i / subs;
    require(kt < tiles, "extra IMMA issue");
    const int index = ((tiles + kt) * 4 + first + sub) * 64 + lane;
    const uint32_t raw = word(index * 4 + (u4 ? elem / 2 : elem));
    const uint32_t expected = u4 ? ((raw >> (4 * (elem & 1))) & 0x0f0f0f0fu) : raw;
    require(uint32_t(*a) == (lane < 64 ? expected : 0u), "wrong weight or inactive A operand");
    const int r = batch * 8 + lane / 4;
    const uint32_t want = lane < 32 && r < active_rows
        ? input(((r * tiles + kt) * words + elem) * 4 + lane % 4) : 0x80808080u;
    require(uint32_t(*b) == want, "wrong activation or inactive B operand");
    // A distinguishable contribution for every batch, column and lane also
    // verifies which accumulator reaches each output (not a device IMMA emulation).
    *out = *acc + (batch * 4 + sub) * threads + lane + 1;
}
@DIRECT@
static float ws[padded], xs[16], y[logical * 16];
static uint32_t wsum[padded], xsum[16];
template<bool U4, int M, bool Smem, int N> static void issue() {
    const int k = tiles * words * 16;
    if constexpr (U4)
        imma_u4_c64_direct_decode_kernel<M, Smem, N>(weights, ws, wsum, x, xs, xsum, y, k, logical, active_rows, 1.f);
    else
        imma_u8_c64_direct_decode_kernel<M, Smem, N>(weights, ws, wsum, x, xs, xsum, y, 1.f, logical, k, active_rows);
}
template<bool U4, int M, bool Smem, int N> static void check(int rows, int count) {
    words = U4 ? 8 : 4; active_rows = rows; tiles = count; subs = M; batches = N; first = 4 - M;
    blockIdx = {8 / M - 1, 0, 0}; // final CTA of the second 64-column group
    std::fill_n(reads, std::size(reads), 0);
    std::fill_n(issues, threads, 0);
    for (auto& v : x) v.count = 0;
    std::fill_n(y, std::size(y), -1.f);
    execute(issue<U4, M, Smem, N>, false);
    for (int n : issues) require(n == M * N * tiles * words, "missing IMMA issue");
    for (int i = 0; i < int(std::size(weights)); ++i)
        require(reads[i] == (i / 256 >= tiles && i / 256 < tiles * 2 && i / 64 % 4 >= first), "weight footprint differs");
    for (int i = 0; i < int(std::size(x)); ++i)
        require(x[i].count == (i < rows * tiles * words * 4), "activation footprint differs");
    for (int i = 0; i < int(std::size(y)); ++i) {
        const int r = i / logical, c = i % logical - (padded - M * 16);
        const int lane = (c % 16) * 8 + r % 8;
        const int dot = ((r / 8 * 4 + c / 16) * threads + lane + 1) * tiles * words;
        const int bias = (U4 ? 1024 : 16384) * tiles * words * 16;
        require(y[i] == (r < rows && c >= 0 ? float(dot + bias) : -1.f), "wrong output or modified guard");
    }
}
int main() {
    try {
        auto ctx = std::make_unique<Cta>(); cta = ctx.get();
        for (int i = 0; i < int(std::size(weights)); ++i)
            weights[i] = {word(i*4), word(i*4+1), word(i*4+2), word(i*4+3)};
        std::fill_n(ws, padded, 1.f); std::fill_n(xs, 16, 1.f);
        for (int n : {1, 2}) {
            check<true, 4, true, 1>(1, n); check<false, 4, true, 1>(1, n);
            for (int rows : {3, 7, 8}) {
                check<true, 1, false, 1>(rows, n); check<false, 1, false, 1>(rows, n);
                check<true, 2, false, 1>(rows, n); check<false, 2, false, 1>(rows, n);
            }
            check<true, 4, false, 2>(9, n); check<false, 4, false, 2>(9, n);
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
'''


def build_direct_source(u4, u8):
    direct = [extract_definition(u4, 'imma_u8_m16n8k16')]
    for bits, src in ((4, u4), (8, u8)):
        kernel = extract_definition(src, f'imma_u{bits}_c64_direct_decode_kernel')
        # Give only global activation memory the read-counting word type.
        kernel = re.sub(r'const uint32_t\*(?=\s+(?:__restrict__\s+x_u32|xp\s*=\s*x_u32))', 'const Input*', kernel)
        direct.append(kernel)
    host = CTA_PRELUDE.replace('constexpr int threads = 256,', 'constexpr int threads = 128,')
    return host + DIRECT_HARNESS.replace('@DIRECT@', '\n'.join(direct))


def compile_cpp(source: str, out_path: pathlib.Path, *flags: str) -> pathlib.Path:
    res = subprocess.run(
        ["c++", "-std=c++17", "-O1", "-fno-fast-math", "-ffp-contract=off", *flags, "-x", "c++", "-", "-o", str(out_path)],
        input=source,
        text=True,
        capture_output=True,
        timeout=30,
    )
    if res.returncode != 0:
        raise AssertionError(f"Host-CTA compilation failed:\n{res.stderr}")
    return out_path


class TestWaveO1LmheadR1Argmax(unittest.TestCase):
    """Wave O-1: r1_argmax & r1_argmax_range 2-pass u3_stream128_u4_rN<1,512> + union SMEM + 0-ULP."""

    @classmethod
    def setUpClass(cls):
        cls.clean_u4 = strip_cpp_comments(U4_SRC.read_text(encoding="utf-8"))
        cls.workdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.workdir.cleanup)
        cls.exe = compile_cpp(build_o1_source(cls.clean_u4), pathlib.Path(cls.workdir.name) / "o1_witness")

    def run_witness(self, mode: str):
        return subprocess.run([str(self.exe), mode], capture_output=True, text=True, timeout=15)

    def test_o1_s_stream128_clean_signature_and_r1_kernel_contract(self):
        stream_def = extract_definition(self.clean_u4, "u3_stream128_u4_rN")
        stream_hdr = stream_def.split("{", 1)[0]
        self.assertRegex(
            stream_hdr,
            r"template\s*<\s*int\s+R\s*,\s*int\s+RowStride\s*>",
            "O1_S: u3_stream128_u4_rN must restore clean 2-parameter template <int R, int RowStride>",
        )
        self.assertIn("void u3_stream128_u4_rN", stream_hdr, "O1_S: u3_stream128_u4_rN must return void")
        self.assertNotIn("CARRY", stream_def, "O1_S: CARRY dead parameter must be removed")
        self.assertNotIn("make_uint4", stream_def, "O1_S: make_uint4 carry scaffolding must be removed")

        for kname in ("imma_u3_g256_dense_r1_argmax_kernel", "imma_u3_g256_dense_r1_argmax_range_kernel"):
            with self.subTest(kernel=kname):
                body = extract_definition(self.clean_u4, kname)
                self.assertIn("__launch_bounds__(256, 2)", body, f"O1_S: {kname} must use __launch_bounds__(256, 2)")
                self.assertNotIn("u3_g256_gemv_r1", body, f"O1_S: {kname} must not call legacy 88-VGPR u3_g256_gemv_r1")
                self.assertRegex(
                    body,
                    r"u3_stream128_u4_rN\s*<\s*1\s*,\s*512\s*>",
                    f"O1_S: {kname} must stream weights via u3_stream128_u4_rN<1, 512>",
                )
                self.assertRegex(
                    body,
                    r"__shared__\s+union\s*\{[^}]*uint32_t\s+sx\s*\[\s*512\s*\][^}]*float\s+sm\s*\[\s*64\s*\]",
                    f"O1_S: {kname} must alias sx[512] and sm[64] in a __shared__ union",
                )

    def test_o1_v_and_w_0ulp_adversarial_host_cta_cases(self):
        r = self.run_witness("all")
        self.assertEqual(r.returncode, 0, f"O1_V/O1_W failure:\n{r.stderr}")

    def test_o1_w_exact_four_stream128_calls_per_lane(self):
        r = self.run_witness("stream")
        self.assertEqual(r.returncode, 0, f"O1_S/O1_W stream call count failure:\n{r.stderr}")

    def test_o1_l_controlled_mutants_fail_loudly(self):
        for mode, expected_substr in (
            ("mut-war", "differ"),
            ("mut-slot", "wrote outside [local_b]"),
            ("mut-id", "bidx differs"),
        ):
            with self.subTest(mutant=mode):
                r = self.run_witness(mode)
                self.assertEqual(r.returncode, 1, f"Mutant {mode} unexpectedly passed! stderr={r.stderr}")
                self.assertIn(expected_substr, r.stderr)


class TestWaveO2GrR2Vgpr64AndExact(unittest.TestCase):
    """Wave O-2: GR R2 kernels with left-associated s_wrms + 0-ULP + r4 m_rows={1,2}."""

    @classmethod
    def setUpClass(cls):
        cls.clean_repack = strip_cpp_comments(REPACK_SRC.read_text(encoding="utf-8"))
        cls.workdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.workdir.cleanup)
        cls.exe = compile_cpp(build_o2_source(cls.clean_repack), pathlib.Path(cls.workdir.name) / "o2_witness")

    def run_witness(self, mode: str):
        return subprocess.run([str(self.exe), mode], capture_output=True, text=True, timeout=20)

    def test_o2_s_register_diet_and_no_fixed_top8_contract(self):
        norm_r2 = extract_definition(self.clean_repack, "imma_gr_fused_norm_down_20x4x256_r2_kernel")
        comb_r2 = extract_definition(self.clean_repack, "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel")

        comb_hdr = comb_r2.split("{", 1)[0]
        self.assertRegex(
            comb_hdr,
            r"template\s*<\s*bool\s+IS_U4\s*>",
            "O2_S: combine_r2 must remove FIXED_TOP8 and expose clean template <bool IS_U4>",
        )
        self.assertNotIn("FIXED_TOP8", comb_r2, "O2_S: FIXED_TOP8 dead template must be removed")

    def test_o2_v_and_w_0ulp_adversarial_host_cta_cases(self):
        r = self.run_witness("all")
        self.assertEqual(r.returncode, 0, f"O2_V/O2_W failure:\n{r.stderr}")

    def test_o2_l_controlled_mutants_fail_loudly(self):
        for mode, expected_substr in (
            ("mut-wrms", "gr_xn bit mismatch"),
            ("mut-smooth", "gr_xn bit mismatch"),
            ("mut-comb-war", "bit mismatch"),
        ):
            with self.subTest(mutant=mode):
                r = self.run_witness(mode)
                self.assertEqual(r.returncode, 1, f"Mutant {mode} unexpectedly passed! stderr={r.stderr}")
                self.assertIn(expected_substr, r.stderr)


class TestWaveNTighteningAndRegressionGuards(unittest.TestCase):
    """T1..T5: pruned dead switches absent, sym_pp fixes, Direct U4/U8 restored, keepers intact, upstream clean."""

    def test_t1_pruned_switches_and_dead_code_absent_from_sources(self):
        self.assertFalse(
            (FEATURES_DIR / "grouped-moe" / "src" / "musa_moe_tilehead_route.cuh").exists(),
            "T1: musa_moe_tilehead_route.cuh must be deleted",
        )
        forbidden = (
            ("HERD_MUSA_GPU0_DRAFT", r"HERD_MUSA_GPU0_DRAFT"),
            ("herd_q4_g0_blk40_", r"herd_q4_g0_blk40_"),
            ("HERD_MUSA_MOE_TILEHEAD_ROUTE", r"HERD_MUSA_MOE_TILEHEAD_ROUTE"),
            ("musa_moe_tilehead_route.cuh", r"musa_moe_tilehead_route\.cuh"),
            ("HERD_MUSA_QSA_PREP_SINGLE_LAUNCH", r"HERD_MUSA_QSA_PREP_SINGLE_LAUNCH"),
            ("HERD_MUSA_QSA_PREP_COMPACT", r"HERD_MUSA_QSA_PREP_COMPACT"),
            ("HERD_MUSA_QSA_LANES32", r"HERD_MUSA_QSA_LANES32"),
            ("HERD_MUSA_PLE_U4", r"HERD_MUSA_PLE_U4"),
            ("u4_down", r"\bu4_down\b"),
            ("HERD_MUSA_GR_COMBINE_R2_FIXED8", r"HERD_MUSA_GR_COMBINE_R2_FIXED8"),
            ("HERD_MUSA_U8_DIRECT_M2_PEEL_TAIL", r"HERD_MUSA_U8_DIRECT_M2_PEEL_TAIL"),
            ("HERD_MUSA_GDN_PAIR_PREQUANT", r"HERD_MUSA_GDN_PAIR_PREQUANT"),
            ("HERD_MUSA_GDN_FP16_EARLY_QK", r"HERD_MUSA_GDN_FP16_EARLY_QK"),
            ("HERD_MUSA_U3_LMHEAD_R2_CARRY", r"HERD_MUSA_U3_LMHEAD_R2_CARRY"),
        )
        src_files = []
        for sub in ("src", "include"):
            src_files.extend(sorted(FEATURES_DIR.glob(f"*/{sub}/**/*")))
        src_files = [p for p in src_files if p.is_file() and p.suffix in (".cpp", ".hpp", ".hip", ".cuh", ".h")]
        self.assertGreater(len(src_files), 5, "Expected feature source files to scan")

        hits = []
        for path in src_files:
            text = path.read_text(encoding="utf-8", errors="replace")
            rel = path.relative_to(REPO_ROOT)
            for label, pat in forbidden:
                if re.search(pat, text):
                    hits.append(f"{rel}: {label}")
        self.assertEqual(hits, [], "T1: pruned symbols still present in feature sources:\n" + "\n".join(hits))

    def test_t2_sym_pp_cleanup_resets_drbt_unusable_and_no_lmhead_overalloc(self):
        clean_sym = strip_cpp_comments(SYMPP_SRC.read_text(encoding="utf-8"))
        cleanup = extract_definition(clean_sym, "sym_cleanup_all", host=True)
        self.assertRegex(
            cleanup,
            r"rt\.drbt_hptrs_unusable\s*\[\s*\w+\s*\]\s*=\s*false\s*;",
            "T2: sym_cleanup_all() must reset rt.drbt_hptrs_unusable[s] = false",
        )

        ensure = extract_definition(clean_sym, "sym_lmhead_split_ensure", host=True)
        self.assertNotIn(
            "alloc_blocks",
            ensure,
            "T2: sym_lmhead_split_ensure must allocate exact half_blocks (no GPU0 draft alloc_blocks bloat)",
        )
        self.assertNotRegex(
            ensure,
            r"std::max\s*\(\s*half_blocks",
            "T2: sym_lmhead_split_ensure must not over-allocate GPU0 lm_head blocks beyond half_blocks",
        )

    def test_t3_direct_u4_and_u8_operands_and_tail(self):
        inputs = [strip_cpp_comments(p.read_text(encoding='utf-8')) for p in (U4_SRC, REPACK_SRC)]
        with tempfile.TemporaryDirectory() as work:
            exe = compile_cpp(build_direct_source(*inputs), pathlib.Path(work) / 'direct',
                              '-ftrivial-auto-var-init=pattern')
            result = subprocess.run([exe], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_t4_beneficial_capabilities_preserved(self):
        all_src = ""
        for sub in ("src", "include"):
            for p in sorted(FEATURES_DIR.glob(f"*/{sub}/**/*")):
                if p.is_file() and p.suffix in (".cpp", ".hpp", ".hip", ".cuh", ".h"):
                    all_src += "\n" + p.read_text(encoding="utf-8", errors="replace")
        for keep in (
            "HERD_MUSA_QSA_COLD_DP4A",
            "HERD_MUSA_GDN_FP16_FIXED",
            "HERD_MUSA_GDN_FUSE_CONV_SEQS4",
            "HERD_MUSA_MOE_SUBR2_LAYOUT",
            "herd_q4_saw4_draft_rows_ready",
            "musa_bgen_profile.hpp",
        ):
            with self.subTest(keeper=keep):
                self.assertIn(keep, all_src, f"T4: beneficial capability {keep} was accidentally removed!")
        self.assertTrue(
            (FEATURES_DIR / "grouped-moe" / "src" / "musa_bgen_profile.hpp").is_file(),
            "T4: musa_bgen_profile.hpp must be preserved",
        )

    def test_t5_upstream_submodule_unmodified(self):
        r = subprocess.run(
            ["git", "-C", str(UPSTREAM_DIR), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "", f"T5: third_party/upstream must remain untouched:\n{r.stdout}")


if __name__ == "__main__":
    unittest.main()
