#!/usr/bin/env python3
"""Wave CDM-9B (B1 + B2 + B3) Adversarial Contract & Host-CTA Witness Suite.

Ordered requirement list (N = 6, precedence preserved):
  R1 [B1 API & Guard Hygiene]:
     - `musa_sym_pp.hpp` declares `sym_pp_broadcast_hc_rows(...) noexcept` (both MUSA and fallback).
     - `musa_sym_pp.hip` implements `sym_broadcast_hc_rows_kernel` (0 SMEM, 0 stack arrays,
       0 atomics, `float4` vectorized) and `sym_pp_broadcast_hc_rows` failing closed (`false`,
       0 launches) on null pointers, non-positive dims, `(n_embd & 3) != 0`, or <16B alignment.
  R2 [B1 Host-CTA Bit-Exact Witness + Counterexample Mutants]:
     - Live-extracted `sym_broadcast_hc_rows_kernel` & launcher executed on host across
       CCT `tot_rows {1,2,4,8} x streams {1,4} x n_embd=2048` with adversarial IEEE bit patterns
       (`-0.0f`, subnormals, quiet NaN) and head/tail canaries; 2 single-fault mutants MUST fail.
  R3 [B1 Seams Compact H2D & Zero-Heap `wkey`]:
     - `seams.cpp` `sym_pp_packed_mtp_stage0` uses compact `e_row` stride + `e0->cur_` H2D +
       `sym_pp_broadcast_hc_rows(e0->cur_, e0->r_, ...)` when `use_gpu_bcast` holds (preserving
       non-broadcast fallback), and both `stage0`/`stage1` reuse `thread_local std::vector<int> wkey`.
  R4 [B2 DRBT Fused `eh_concat_compact_4096_dptrs` + Seams Wiring]:
     - `imma_repack.{hpp,hip}` declare & implement `imma_u8_eh_concat_compact_4096_dptrs` and
       `imma_u8_eh_concat_compact_4096_dptrs_kernel` (0 local arrays, 0 atomics, 64B SMEM).
     - `seams.cpp` `sym_pp_draft_batch_fused_argmax` wires `d_h_ptrs` + `imma_lookup_u8(e->d_proj_.p)`
       into `imma_u8_eh_concat_compact_4096_dptrs` -> `imma_u8_decode_prequant` with clean fallback.
  R5 [B2 Host 256-Lane CTA 0-ULP Witness + Guard Table + Counterexample Mutants]:
     - Live-extracted `imma_u8_eh_concat_compact_4096_{body,dptrs_kernel}` executed on true 256-lane
       ucontext CTA across `rows {1,2,4}` non-contiguous `d_h_ptrs` (normal, all-zero, subnormal/tiny,
       single-channel outlier), verified bit-identical to independent reference for `x_u32`, `x_scales`,
       and `x_sums`; guard table rejects invalid args; 2 single-fault mutants MUST fail.
  R6 [B3 `blk.40` 64-CTA `b8` U8 Shared GU Low-VGPR Contract + 256-Lane CTA Witness]:
     - `imma_repack.hip` defines `imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<R>` (`R in {2,4}`,
       `__launch_bounds__(256, 4)`, 4 accumulators `ag0/ag1/au0/au1`, `sizeof(sm)==2048 B`, 0 LMEM,
       0 atomics) and launches 64 CTAs for `rows in {2,3,4}` in `imma_u8_shared_gate_up_swiglu`.
     - Live-extracted kernel executed on true 256-lane ucontext CTA with real Contig64 U8 packing
       across `(R,rows) {(2,1),(2,2),(4,3),(4,4)} x clamp {0.0,7.0} x non-unit scales` and multi-block
       `b8 {0,7,8,63}` with tail canaries; 2 single-fault mutants MUST fail.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_wave_cdm9b_host_drbt_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SYM_HPP = ROOT / "features/grouped-moe/src/musa_sym_pp.hpp"
SYM_HIP = ROOT / "features/grouped-moe/src/musa_sym_pp.hip"
REPACK_HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def extract_definition(text: str, pattern: str) -> str:
    m = re.search(pattern, text, flags=re.M)
    if m is None:
        raise AssertionError(f"Missing definition matching: {pattern}")
    brace = text.index("{", m.end() - 1)
    depth = 0
    in_str = False
    in_chr = False
    esc = False
    for idx in range(brace, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "'":
            in_chr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[m.start():idx + 1]
    raise AssertionError(f"Unclosed definition matching: {pattern}")


def mutate_once(code: str, pattern: str, replacement: str, label: str) -> str:
    out, count = re.subn(pattern, replacement, code, count=1)
    if count != 1:
        raise AssertionError(f"Mutant `{label}` anchor matched {count} times (expected 1): {pattern}")
    return out


def strip_shared_aggregates(body: str) -> str:
    """Remove `__shared__ union/struct { ... } name;` blocks so SMEM members are not flagged as stack arrays."""
    out: list[str] = []
    pos = 0
    pat = re.compile(r"__shared__\s+(?:union|struct)\b[^{;]*\{")
    while True:
        m = pat.search(body, pos)
        if m is None:
            out.append(body[pos:])
            break
        out.append(body[pos:m.start()])
        depth = 1
        idx = m.end()
        while idx < len(body) and depth > 0:
            if body[idx] == "{":
                depth += 1
            elif body[idx] == "}":
                depth -= 1
            idx += 1
        semi = body.find(";", idx)
        pos = (semi + 1) if semi != -1 else idx
    return "".join(out)


def has_local_stack_arrays(body: str) -> list[str]:
    """Detect non-__shared__ local array declarations inside a device function."""
    cleaned = strip_shared_aggregates(body)
    hits: list[str] = []
    for line in cleaned.splitlines():
        s = line.strip()
        if not s or "__shared__" in s or s.startswith(("static_assert", "constexpr", "return", "if", "for", "while")):
            continue
        if re.match(
            r"^(?:const\s+)?(?:unsigned\s+)?(?:float|double|int|int32_t|uint32_t|uint16_t|uint8_t|uint64_t|float4|uint4)\s+"
            r"[A-Za-z_][A-Za-z0-9_]*\s*\x5b",
            s,
        ):
            hits.append(s)
    return hits


def compile_and_run_cpp(source: str, name: str, args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    cxx = os.environ.get("CXX", "c++")
    with tempfile.TemporaryDirectory() as work:
        exe = pathlib.Path(work) / name
        build = subprocess.run(
            [cxx, "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-x", "c++", "-", "-o", str(exe)],
            input=source,
            text=True,
            capture_output=True,
            timeout=30,
        )
        if build.returncode != 0:
            raise AssertionError(f"Failed to compile {name}:\n{build.stderr}")
        return subprocess.run([str(exe), *(args or [])], text=True, capture_output=True, timeout=30)


# =============================================================================
# Shared 256-lane ucontext CTA simulator (exercises real barriers & warp XOR)
# =============================================================================
CTA_256_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__
using std::max;
using std::min;

constexpr int kThreads = 256;
constexpr int kWarp = 32;

struct Dim3 {
    unsigned int x, y, z;
    constexpr Dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};
using dim3 = Dim3;
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};
using cudaStream_t = void*;

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
static_assert(sizeof(float4) == 16 && sizeof(uint4) == 16);

static inline uint32_t fbits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }
static inline float bitsf(uint32_t u) { float v = 0; std::memcpy(&v, &u, 4); return v; }
static inline float herd_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float herd_expf(float x) { return std::exp(x); }
#define rsqrtf herd_rsqrtf
#define __expf herd_expf
static inline int __float2int_rn(float v) { return int(std::nearbyint(v)); }
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t sum) {
    for (int i = 0; i < 32; i += 8) {
        sum += ((a >> i) & 0xFFu) * ((b >> i) & 0xFFu);
    }
    return sum;
}
static inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

enum class LanePhase { ready, barrier, shuffle, done };
struct SimLane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    LanePhase phase = LanePhase::done;
    uint32_t sent = 0;
    uint32_t recv = 0;
    int key = 0;
};
struct Cta256 {
    std::array<SimLane, kThreads> lanes;
    ucontext_t host{};
    void (*step)() = nullptr;
    std::exception_ptr error;
};
static Cta256* g_cta = nullptr;

static void suspend_lane(LanePhase p, int key) {
    auto& l = g_cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &g_cta->host) == 0, "swapcontext failed");
}

#define __syncthreads() suspend_lane(LanePhase::barrier, __LINE__)

template <class T>
static T __shfl_xor_sync(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == 4);
    require(mask == 0xffffffffu && off > 0 && off < kWarp, "invalid __shfl_xor_sync");
    auto& l = g_cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, 4);
    suspend_lane(LanePhase::shuffle, off);
    std::memcpy(&value, &l.recv, 4);
    return value;
}

static void lane_entry() {
    try {
        g_cta->step();
    } catch (...) {
        g_cta->error = std::current_exception();
    }
    g_cta->lanes[threadIdx.x].phase = LanePhase::done;
}

static void execute_cta_256(void (*step)()) {
    g_cta->step = step;
    g_cta->error = {};
    for (int t = 0; t < kThreads; ++t) {
        auto& l = g_cta->lanes[t];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &g_cta->host;
        makecontext(&l.ctx, lane_entry, 0);
        l.phase = LanePhase::ready;
    }
    // Adversarial warp-order rotation stresses barrier/WAR safety across warps.
    int round = 0;
    for (;;) {
        bool any_active = false;
        for (int wi = 0; wi < kThreads / kWarp; ++wi) {
            const int w = (wi + round) % (kThreads / kWarp);
            const int base = w * kWarp;
            for (;;) {
                bool progressed = false;
                for (int lane = 0; lane < kWarp; ++lane) {
                    const int t = base + lane;
                    if (g_cta->lanes[t].phase == LanePhase::ready) {
                        threadIdx.x = unsigned(t);
                        require(swapcontext(&g_cta->host, &g_cta->lanes[t].ctx) == 0, "resume failed");
                        if (g_cta->error) std::rethrow_exception(g_cta->error);
                        progressed = true;
                        any_active = true;
                    }
                }
                bool all_shfl = true;
                int off = -1;
                for (int lane = 0; lane < kWarp; ++lane) {
                    auto& l = g_cta->lanes[base + lane];
                    if (l.phase != LanePhase::shuffle) { all_shfl = false; break; }
                    if (off < 0) off = l.key;
                    require(l.key == off, "divergent shuffle offset within warp");
                }
                if (all_shfl) {
                    for (int lane = 0; lane < kWarp; ++lane) {
                        g_cta->lanes[base + lane].recv = g_cta->lanes[base + (lane ^ off)].sent;
                        g_cta->lanes[base + lane].phase = LanePhase::ready;
                    }
                    progressed = true;
                    any_active = true;
                }
                if (!progressed) break;
            }
        }
        bool all_done = true, all_bar = true;
        int bar_key = -1;
        for (int t = 0; t < kThreads; ++t) {
            const auto ph = g_cta->lanes[t].phase;
            if (ph != LanePhase::done) all_done = false;
            if (ph != LanePhase::barrier) all_bar = false;
            else {
                if (bar_key < 0) bar_key = g_cta->lanes[t].key;
                require(g_cta->lanes[t].key == bar_key, "divergent __syncthreads() line across CTA");
            }
        }
        if (all_done) return;
        if (all_bar) {
            for (int t = 0; t < kThreads; ++t) g_cta->lanes[t].phase = LanePhase::ready;
            ++round;
            continue;
        }
        require(any_active, "CTA deadlock: threads stalled on mismatched barrier/shuffle");
    }
}
'''


# =============================================================================
# B1 C++ Witness Harness (live-extracted broadcast kernel + guard table)
# =============================================================================
B1_WITNESS_TEMPLATE = r'''
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__

struct Dim3 {
    unsigned int x, y, z;
    constexpr Dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};
using dim3 = Dim3;
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};
using cudaStream_t = void*;
struct alignas(16) float4 { float x, y, z, w; };
static_assert(sizeof(float4) == 16);

static inline uint32_t fbits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }
static inline float bitsf(uint32_t u) { float v = 0; std::memcpy(&v, &u, 4); return v; }

@B1_KERNEL@
@B1_MUT_STRIDE@

static int g_b1_launches = 0;
template <class Fn>
static void launch_b1_grid(Fn fn, dim3 grid, unsigned int block, size_t, cudaStream_t,
                           const float4* cur_in, float4* r_out, int streams, int n_embd4) {
    ++g_b1_launches;
    for (unsigned int bx = 0; bx < grid.x; ++bx) {
        for (unsigned int by = 0; by < grid.y; ++by) {
            blockIdx = {bx, by, 0};
            for (unsigned int tx = 0; tx < block; ++tx) {
                threadIdx = {tx, 0, 0};
                fn(cur_in, r_out, streams, n_embd4);
            }
        }
    }
}

@B1_HOST@
@B1_HOST_MUT_DROP@

static bool run_b1_matrix(bool (*host_fn)(const float*, float*, int, int, int, void*),
                          bool use_mut_stride, std::string& err) {
    constexpr int kEmb = 2048;
    constexpr int kCanary = 16; // 64 bytes -> preserves 16B alignment!
    constexpr uint32_t kCanaryBits = 0xDEADBEEFu;
    struct RowCase { int tot_rows; int streams; };
    const RowCase table[] = {
        {1, 1}, {1, 4},
        {2, 1}, {2, 4},
        {4, 1}, {4, 4},
        {8, 1}, {8, 4},
    };
    for (const auto& tc : table) {
        std::vector<float> cur(size_t(tc.tot_rows) * kEmb + 2u * kCanary);
        std::vector<float> out(size_t(tc.tot_rows) * size_t(tc.streams) * kEmb + 2u * kCanary, bitsf(kCanaryBits));
        for (int i = 0; i < kCanary; ++i) {
            cur[size_t(i)] = bitsf(kCanaryBits);
            cur[size_t(kCanary) + size_t(tc.tot_rows) * kEmb + size_t(i)] = bitsf(kCanaryBits);
        }
        float* cur_p = cur.data() + kCanary;
        float* out_p = out.data() + kCanary;
        for (int r = 0; r < tc.tot_rows; ++r) {
            for (int c = 0; c < kEmb; ++c) {
                const size_t idx = size_t(r) * kEmb + size_t(c);
                if (c == 0) cur_p[idx] = -0.0f;
                else if (c == 1) cur_p[idx] = bitsf(0x00000001u); // smallest positive subnormal
                else if (c == 2) cur_p[idx] = bitsf(0x7FC01234u); // quiet NaN payload must survive bit-exact
                else if (c == 3) cur_p[idx] = bitsf(0x80000007u); // negative subnormal
                else cur_p[idx] = float(((r * 131 + c * 17) % 997) - 498) * 0.015625f;
            }
        }
        int dummy_stream = 1;
        g_b1_launches = 0;
        if (use_mut_stride) {
            launch_b1_grid(sym_broadcast_hc_rows_kernel_mut_stride,
                           dim3(unsigned(tc.tot_rows), unsigned(tc.streams)), 256u, 0, &dummy_stream,
                           reinterpret_cast<const float4*>(cur_p), reinterpret_cast<float4*>(out_p),
                           tc.streams, kEmb >> 2);
        } else {
            if (!host_fn(cur_p, out_p, tc.tot_rows, tc.streams, kEmb, &dummy_stream)) {
                err = "host_fn unexpectedly returned false";
                return false;
            }
            if (g_b1_launches != 1) {
                err = "expected exactly 1 kernel launch";
                return false;
            }
        }
        for (int i = 0; i < kCanary; ++i) {
            if (fbits(out[size_t(i)]) != kCanaryBits ||
                fbits(out[size_t(kCanary) + size_t(tc.tot_rows) * size_t(tc.streams) * kEmb + size_t(i)]) != kCanaryBits) {
                err = "canary clobbered around r_out";
                return false;
            }
        }
        for (int r = 0; r < tc.tot_rows; ++r) {
            for (int h = 0; h < tc.streams; ++h) {
                for (int c = 0; c < kEmb; ++c) {
                    const uint32_t want = fbits(cur_p[size_t(r) * kEmb + size_t(c)]);
                    const uint32_t got = fbits(out_p[(size_t(r) * size_t(tc.streams) + size_t(h)) * kEmb + size_t(c)]);
                    if (got != want) {
                        err = "bit mismatch at rows=" + std::to_string(tc.tot_rows) +
                              " streams=" + std::to_string(tc.streams) +
                              " r=" + std::to_string(r) + " h=" + std::to_string(h) +
                              " c=" + std::to_string(c);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

int main() {
    // 1. Guard table: every malformed input must fail closed with 0 launches.
    alignas(16) float a_buf[2048]{};
    alignas(16) float b_buf[8192]{};
    int st = 1;
    struct GuardRow {
        const char* name;
        const float* cur;
        float* out;
        int rows;
        int streams;
        int emb;
        void* stream;
    };
    const GuardRow guards[] = {
        {"null_cur",      nullptr,   b_buf,     2, 4, 2048, &st},
        {"null_out",      a_buf,     nullptr,   2, 4, 2048, &st},
        {"null_stream",   a_buf,     b_buf,     2, 4, 2048, nullptr},
        {"zero_rows",     a_buf,     b_buf,     0, 4, 2048, &st},
        {"neg_rows",      a_buf,     b_buf,    -2, 4, 2048, &st},
        {"zero_streams",  a_buf,     b_buf,     2, 0, 2048, &st},
        {"neg_streams",   a_buf,     b_buf,     2,-1, 2048, &st},
        {"zero_emb",      a_buf,     b_buf,     2, 4,    0, &st},
        {"unaligned_emb", a_buf,     b_buf,     2, 4, 2046, &st},
        {"unaligned_cur", a_buf + 1, b_buf,     2, 4, 2048, &st},
        {"unaligned_out", a_buf,     b_buf + 2, 2, 4, 2048, &st},
    };
    for (const auto& g : guards) {
        g_b1_launches = 0;
        if (sym_pp_broadcast_hc_rows(g.cur, g.out, g.rows, g.streams, g.emb, g.stream)) {
            std::fprintf(stderr, "B1 GUARD FAIL: %s returned true\n", g.name);
            return 1;
        }
        if (g_b1_launches != 0) {
            std::fprintf(stderr, "B1 GUARD FAIL: %s launched kernel\n", g.name);
            return 2;
        }
    }

    // 2. Production CCT matrix must pass bit-exact.
    std::string err;
    if (!run_b1_matrix(sym_pp_broadcast_hc_rows, false, err)) {
        std::fprintf(stderr, "B1 PROD FAIL: %s\n", err.c_str());
        return 3;
    }

    // 3. Counterexample mutants must fail loudly.
    err.clear();
    if (run_b1_matrix(sym_pp_broadcast_hc_rows, true, err)) {
        std::fprintf(stderr, "B1 MUTANT ESCAPED: mut_stride\n");
        return 4;
    }
    err.clear();
    if (run_b1_matrix(sym_pp_broadcast_hc_rows_mut_drop, false, err)) {
        std::fprintf(stderr, "B1 MUTANT ESCAPED: mut_drop_last_stream\n");
        return 5;
    }

    std::printf("B1_WITNESS_OK\n");
    return 0;
}
'''


# =============================================================================
# B2 C++ 256-lane CTA Witness Harness (live-extracted eh_concat_compact_4096)
# =============================================================================
B2_WITNESS_TEMPLATE = CTA_256_PRELUDE + r'''
struct ImmaCompactX {
    const uint32_t* x_u32 = nullptr;
    const float* x_scales = nullptr;
    const uint32_t* x_sums = nullptr;
    int n_in = 0;
    int rows = 0;
};
static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }
static inline size_t imma_compact_x_bytes(int n_in, int rows) noexcept {
    if (n_in <= 0 || rows <= 0 || (n_in & 15) != 0) return 0;
    return imma_align16(size_t(rows) * size_t(n_in)) +
           imma_align16(size_t(rows) * sizeof(float)) +
           imma_align16(size_t(rows) * sizeof(uint32_t));
}
static inline bool imma_musa_u8_eh_compact_enabled() noexcept { return true; }

@B2_HELPERS@
@B2_BODY@
@B2_KERNEL@
@B2_MUT_DPTRS0@
@B2_MUT_NOWHNORM@

struct B2CallArgs {
    const float* e;
    const float* const* d_h_ptrs;
    const float* w_enorm;
    const float* w_hnorm;
    uint32_t* x_u32_out;
    float* x_scales;
    uint32_t* x_sums;
    int hc;
    float eps;
};
static B2CallArgs g_b2_args{};
static int g_b2_mode = 0; // 0=prod, 1=mut_dptrs0, 2=mut_nowhnorm
static int g_b2_launches = 0;

static void b2_cta_step() {
    if (g_b2_mode == 0) {
        imma_u8_eh_concat_compact_4096_dptrs_kernel(
            g_b2_args.e, g_b2_args.d_h_ptrs, g_b2_args.w_enorm, g_b2_args.w_hnorm,
            g_b2_args.x_u32_out, g_b2_args.x_scales, g_b2_args.x_sums, g_b2_args.hc, g_b2_args.eps);
    } else if (g_b2_mode == 1) {
        imma_u8_eh_concat_compact_4096_dptrs_kernel_mut_d0(
            g_b2_args.e, g_b2_args.d_h_ptrs, g_b2_args.w_enorm, g_b2_args.w_hnorm,
            g_b2_args.x_u32_out, g_b2_args.x_scales, g_b2_args.x_sums, g_b2_args.hc, g_b2_args.eps);
    } else {
        imma_u8_eh_concat_compact_4096_dptrs_kernel_mut_wn(
            g_b2_args.e, g_b2_args.d_h_ptrs, g_b2_args.w_enorm, g_b2_args.w_hnorm,
            g_b2_args.x_u32_out, g_b2_args.x_scales, g_b2_args.x_sums, g_b2_args.hc, g_b2_args.eps);
    }
}

static void launch_b2_grid(unsigned int grid, unsigned int block, size_t, cudaStream_t,
                           const float* e, const float* const* d_h_ptrs,
                           const float* w_enorm, const float* w_hnorm,
                           uint32_t* x_u32, float* x_scales, uint32_t* x_sums,
                           int hc, float eps) {
    require(block == kThreads, "B2 block must be 256");
    ++g_b2_launches;
    g_b2_args = {e, d_h_ptrs, w_enorm, w_hnorm, x_u32, x_scales, x_sums, hc, eps};
    for (unsigned int b = 0; b < grid; ++b) {
        blockIdx = {b, 0, 0};
        execute_cta_256(b2_cta_step);
    }
}

@B2_HOST@

// Independent reference: mirrors RMSNorm(e) || RMSNorm(h) -> fast_quant_compact_u8(4096)
// with the exact 256-thread 8-warp reduction tree for 0-ULP comparison.
static float ref_block_fsum_256(const std::array<float, 256>& lane_vals) {
    float warp_sum[8]{};
    for (int w = 0; w < 8; ++w) {
        std::array<float, 32> v{};
        for (int i = 0; i < 32; ++i) v[i] = lane_vals[w * 32 + i];
        for (int off : {16, 8, 4, 2, 1}) {
            std::array<float, 32> nxt{};
            for (int i = 0; i < 32; ++i) nxt[i] = v[i] + v[i ^ off];
            v = nxt;
        }
        warp_sum[w] = v[0];
    }
    std::array<float, 32> v{};
    for (int i = 0; i < 8; ++i) v[i] = warp_sum[i];
    for (int off : {4, 2, 1}) {
        std::array<float, 32> nxt{};
        for (int i = 0; i < 32; ++i) nxt[i] = v[i] + v[i ^ off];
        v = nxt;
    }
    return v[0];
}

static void ref_eh_concat_quant(const float* er, const float* hr,
                                const float* w_enorm, const float* wh, float eps,
                                std::array<uint32_t, 1024>& out_u32,
                                float& out_scale, uint32_t& out_sum) {
    std::array<float, 256> sse_l{}, ssh_l{};
    for (int tid = 0; tid < 256; ++tid) {
        float se = 0.0f, sh = 0.0f;
        for (int d = tid; d < 2048; d += 256) {
            se = std::fma(er[d], er[d], se);
            sh = std::fma(hr[d], hr[d], sh);
        }
        sse_l[tid] = se;
        ssh_l[tid] = sh;
    }
    const float inv_e = rsqrtf(ref_block_fsum_256(sse_l) / 2048.0f + eps);
    const float inv_h = rsqrtf(ref_block_fsum_256(ssh_l) / 2048.0f + eps);

    std::array<float, 4096> cat{};
    float amax = 0.0f;
    for (int d = 0; d < 2048; ++d) {
        cat[d] = er[d] * inv_e * w_enorm[d];
        cat[2048 + d] = hr[d] * inv_h * wh[d];
        amax = std::max(amax, std::max(std::fabs(cat[d]), std::fabs(cat[2048 + d])));
    }
    out_scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_sum = 0u;
    for (int w = 0; w < 1024; ++w) {
        uint32_t packed = 0u;
        for (int b = 0; b < 4; ++b) {
            uint32_t ub = 128u;
            if (amax > 0.0f) {
                int q = __float2int_rn(cat[w * 4 + b] * inv);
                q = std::max(-127, std::min(127, q));
                ub = uint32_t(q + 128);
            }
            out_sum += ub;
            packed |= (ub << (b * 8));
        }
        out_u32[w] = packed;
    }
}

static bool run_b2_suite(int mode, std::string& err) {
    g_b2_mode = mode;
    constexpr int kEmb = 2048;
    constexpr int kHc = 4;
    constexpr float kEps = 1e-6f;

    std::vector<float> w_enorm(kEmb);
    std::vector<float> w_hnorm(kHc * kEmb);
    for (int d = 0; d < kEmb; ++d) w_enorm[d] = 0.75f + float((d * 29) % 113) * 0.008f;
    for (int i = 0; i < kHc * kEmb; ++i) w_hnorm[i] = 0.65f + float((i * 41) % 137) * 0.009f;

    // Non-contiguous arena simulating scattered DRBT slots with hn_off in {0,1,2} + canary gaps.
    constexpr size_t kSlotFloats = size_t(kHc) * kEmb;
    constexpr size_t kGap = 512;
    std::vector<float> h_arena(12u * (kSlotFloats + kGap), 99999.0f);
    const int arena_slot[4] = {9, 2, 7, 0}; // intentionally non-monotonic & reversed!

    std::vector<float> e_buf(4u * kEmb, 0.0f);
    const float* h_ptrs[4]{};
    for (int t = 0; t < 4; ++t) {
        float* hdst = h_arena.data() + size_t(arena_slot[t]) * (kSlotFloats + kGap);
        h_ptrs[t] = hdst;
        for (int d = 0; d < kEmb; ++d) {
            if (t == 1) {
                e_buf[size_t(t) * kEmb + d] = 0.0f;
            } else if (t == 2) {
                e_buf[size_t(t) * kEmb + d] = float(((d * 19) % 31) - 15) * 1e-18f;
            } else {
                e_buf[size_t(t) * kEmb + d] = float(((t * 313 + d * 17) % 509) - 254) * 0.011f;
            }
        }
        for (int c = 0; c < kHc; ++c) {
            for (int d = 0; d < kEmb; ++d) {
                float v = 0.0f;
                if (t == 1) v = 0.0f;
                else if (t == 2) v = float(((c * 13 + d * 7) % 23) - 11) * 1e-18f;
                else v = float(((t * 521 + c * 97 + d * 23) % 613) - 306) * 0.009f;
                if (t == 3 && c == 2 && d == 1337) v = -250.0f; // single-channel outlier peak
                hdst[size_t(c) * kEmb + d] = v;
            }
        }
    }

    int st = 1;
    for (int rows : {1, 2, 4}) {
        const int tot_b = rows * kHc;
        const size_t need = imma_compact_x_bytes(4096, tot_b);
        constexpr size_t kCanaryBytes = 64;
        std::vector<uint8_t> scratch(need + kCanaryBytes, 0xA5u);
        ImmaCompactX cx{};
        g_b2_launches = 0;
        if (!imma_u8_eh_concat_compact_4096_dptrs(
                e_buf.data(), h_ptrs, w_enorm.data(), w_hnorm.data(),
                kEmb, kHc, rows, kEps, scratch.data(), need, &st, &cx)) {
            err = "dptrs launcher returned false for rows=" + std::to_string(rows);
            return false;
        }
        if (g_b2_launches != 1 || cx.n_in != 4096 || cx.rows != tot_b) {
            err = "bad cx metadata or launch count";
            return false;
        }
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            if (scratch[need + i] != 0xA5u) {
                err = "scratch tail canary overwritten";
                return false;
            }
        }
        for (int b = 0; b < tot_b; ++b) {
            const int t = b / kHc;
            const int c = b - t * kHc;
            std::array<uint32_t, 1024> ref_u32{};
            float ref_sc = 0.0f;
            uint32_t ref_su = 0u;
            ref_eh_concat_quant(
                e_buf.data() + size_t(t) * kEmb,
                h_ptrs[t] + size_t(c) * kEmb,
                w_enorm.data(), w_hnorm.data() + size_t(c) * kEmb, kEps,
                ref_u32, ref_sc, ref_su);
            if (fbits(cx.x_scales[b]) != fbits(ref_sc)) {
                err = "x_scales mismatch rows=" + std::to_string(rows) + " b=" + std::to_string(b);
                return false;
            }
            if (cx.x_sums[b] != ref_su) {
                err = "x_sums mismatch rows=" + std::to_string(rows) + " b=" + std::to_string(b);
                return false;
            }
            if (t == 1 && (fbits(cx.x_scales[b]) != 0u || cx.x_sums[b] != 4096u * 128u)) {
                err = "all-zero degenerate row failed exact zero-scale/524288-sum invariant";
                return false;
            }
            for (int w = 0; w < 1024; ++w) {
                const uint32_t got = cx.x_u32[size_t(b) * 1024u + size_t(w)];
                if (got != ref_u32[w]) {
                    err = "x_u32 mismatch rows=" + std::to_string(rows) + " b=" + std::to_string(b) +
                          " w=" + std::to_string(w);
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    auto ctx = std::make_unique<Cta256>();
    g_cta = ctx.get();

    // 1. Host guard table
    alignas(16) float dummy_f[16]{};
    const float* dummy_ptrs[4] = {dummy_f, dummy_f, dummy_f, dummy_f};
    std::vector<uint8_t> small_sb(imma_compact_x_bytes(4096, 4), 0);
    ImmaCompactX cx{};
    int st = 1;
    struct GuardRow {
        const char* name;
        const float* e;
        const float* const* hp;
        int emb, hc, rows;
        size_t sb_bytes;
        void* stream;
    };
    const GuardRow guards[] = {
        {"null_e",        nullptr, dummy_ptrs, 2048, 4, 1, small_sb.size(),     &st},
        {"null_dptrs",    dummy_f, nullptr,    2048, 4, 1, small_sb.size(),     &st},
        {"null_stream",   dummy_f, dummy_ptrs, 2048, 4, 1, small_sb.size(),     nullptr},
        {"bad_emb",       dummy_f, dummy_ptrs, 1024, 4, 1, small_sb.size(),     &st},
        {"zero_hc",       dummy_f, dummy_ptrs, 2048, 0, 1, small_sb.size(),     &st},
        {"zero_rows",     dummy_f, dummy_ptrs, 2048, 4, 0, small_sb.size(),     &st},
        {"rows_gt_8",     dummy_f, dummy_ptrs, 2048, 4, 9, small_sb.size() * 16, &st},
        {"short_scratch", dummy_f, dummy_ptrs, 2048, 4, 1, small_sb.size() - 1, &st},
    };
    for (const auto& g : guards) {
        g_b2_launches = 0;
        if (imma_u8_eh_concat_compact_4096_dptrs(
                g.e, g.hp, dummy_f, dummy_f, g.emb, g.hc, g.rows, 1e-6f,
                small_sb.data(), g.sb_bytes, g.stream, &cx)) {
            std::fprintf(stderr, "B2 GUARD FAIL: %s returned true\n", g.name);
            return 1;
        }
        if (g_b2_launches != 0) {
            std::fprintf(stderr, "B2 GUARD FAIL: %s launched kernel\n", g.name);
            return 2;
        }
    }

    // 2. Production 256-lane CTA suite
    std::string err;
    if (!run_b2_suite(0, err)) {
        std::fprintf(stderr, "B2 PROD FAIL: %s\n", err.c_str());
        return 3;
    }

    // 3. Counterexample mutants must fail
    err.clear();
    if (run_b2_suite(1, err)) {
        std::fprintf(stderr, "B2 MUTANT ESCAPED: mut_dptrs0\n");
        return 4;
    }
    err.clear();
    if (run_b2_suite(2, err)) {
        std::fprintf(stderr, "B2 MUTANT ESCAPED: mut_nowhnorm\n");
        return 5;
    }

    std::printf("B2_WITNESS_OK\n");
    return 0;
}
'''


# =============================================================================
# B3 C++ 256-lane CTA Witness Harness (live-extracted b8_sk U8 Shared GU)
# =============================================================================
B3_WITNESS_TEMPLATE = CTA_256_PRELUDE + r'''
@B3_KERNEL@
@B3_MUT_RGRP@
@B3_MUT_KSUB@

static int det_weight_q(int which, int row, int col) {
    uint32_t u = uint32_t(which + 1) * 0x9e3779b1u ^ (uint32_t(row + 7) * 0x85ebca6bu) ^ (uint32_t(col + 13) * 0xc2b2ae35u);
    u ^= u >> 15;
    u *= 0x2c1b3c6du;
    u ^= u >> 12;
    return int(u % 255u) - 127; // [-127, 127]
}

static int det_act_q(int row, int col) {
    uint32_t u = uint32_t(row + 3) * 0x27d4eb2fu ^ (uint32_t(col + 19) * 0x165667b1u);
    u ^= u >> 16;
    return int(u % 255u) - 127; // [-127, 127]
}

static void pack_contig64_u8(int which, int n_in, int n_out,
                             std::vector<uint32_t>& codes_u32,
                             std::vector<float>& scales,
                             std::vector<uint32_t>& wsums,
                             std::vector<int8_t>& ref_q) {
    const int k64 = n_in >> 6;
    codes_u32.assign((size_t(n_out) * size_t(n_in)) / 4u, 0u);
    scales.assign(size_t(n_out), 0.0f);
    wsums.assign(size_t(n_out), 0u);
    ref_q.assign(size_t(n_out) * size_t(n_in), 0);
    uint8_t q64[64];
    for (int r = 0; r < n_out; ++r) {
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;
        scales[r] = (which == 0 ? 0.0023f : 0.0019f) * (1.0f + float(r % 11) * 0.073f);
        uint32_t sum = 0u;
        for (int kt = 0; kt < k64; ++kt) {
            for (int j = 0; j < 64; ++j) {
                const int q = det_weight_q(which, r, kt * 64 + j);
                ref_q[size_t(r) * size_t(n_in) + size_t(kt * 64 + j)] = int8_t(q);
                const uint8_t u = uint8_t(q + 128);
                q64[j] = u;
                sum += u;
            }
            const size_t tile_u4_base = ((size_t(b64) * size_t(k64) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                const size_t u32_base = (tile_u4_base + size_t(lane)) * 4u;
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t word = 0u;
                    std::memcpy(&word, &q64[ks * 16 + k4 * 4], 4);
                    codes_u32[u32_base + size_t(ks)] = word;
                }
            }
        }
        wsums[r] = sum;
    }
}

struct B3RunState {
    const uint4* wg; const float* wg_sc; const uint32_t* wg_su;
    const uint4* wu; const float* wu_sc; const uint32_t* wu_su;
    const uint32_t* x_u32; const float* x_sc; const uint32_t* x_su;
    float* h_buf;
    int logical_n_out;
    int rows;
    float clamp_limit;
    float gate_scale;
    float up_scale;
};
static B3RunState g_b3{};

template <int R, int Variant>
static void b3_cta_step() {
    if constexpr (Variant == 0) {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<R>(
            g_b3.wg, g_b3.wg_sc, g_b3.wg_su, g_b3.wu, g_b3.wu_sc, g_b3.wu_su,
            g_b3.x_u32, g_b3.x_sc, g_b3.x_su, g_b3.h_buf,
            g_b3.logical_n_out, g_b3.rows, g_b3.clamp_limit, g_b3.gate_scale, g_b3.up_scale);
    } else if constexpr (Variant == 1) {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel_mut_rgrp<R>(
            g_b3.wg, g_b3.wg_sc, g_b3.wg_su, g_b3.wu, g_b3.wu_sc, g_b3.wu_su,
            g_b3.x_u32, g_b3.x_sc, g_b3.x_su, g_b3.h_buf,
            g_b3.logical_n_out, g_b3.rows, g_b3.clamp_limit, g_b3.gate_scale, g_b3.up_scale);
    } else {
        imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel_mut_ksub<R>(
            g_b3.wg, g_b3.wg_sc, g_b3.wg_su, g_b3.wu, g_b3.wu_sc, g_b3.wu_su,
            g_b3.x_u32, g_b3.x_sc, g_b3.x_su, g_b3.h_buf,
            g_b3.logical_n_out, g_b3.rows, g_b3.clamp_limit, g_b3.gate_scale, g_b3.up_scale);
    }
}

template <int Variant>
static bool run_b3_cct(const std::vector<uint32_t>& wg_u32, const std::vector<float>& wg_sc,
                       const std::vector<uint32_t>& wg_su, const std::vector<int8_t>& wg_ref,
                       const std::vector<uint32_t>& wu_u32, const std::vector<float>& wu_sc,
                       const std::vector<uint32_t>& wu_su, const std::vector<int8_t>& wu_ref,
                       const std::vector<uint32_t>& x_u32, const std::vector<float>& x_sc,
                       const std::vector<uint32_t>& x_su, const std::vector<int8_t>& x_ref,
                       std::string& err) {
    constexpr int kIn = 2048;
    constexpr int kOut = 512;
    constexpr uint32_t kCanaryBits = 0xCAFEBABEu;
    const int blocks_to_test[] = {0, 7, 8, 63}; // first, b64 boundary, last

    struct CaseRow { int R; int rows; float clamp; float gs; float us; };
    const CaseRow cases[] = {
        {2, 1, 0.0f, 1.0f,   1.0f},
        {2, 2, 7.0f, 0.375f, 1.625f},
        {4, 3, 7.0f, 1.0f,   1.0f},
        {4, 4, 0.0f, 0.375f, 1.625f},
        {4, 4, 7.0f, 0.375f, 1.625f},
    };

    for (const auto& tc : cases) {
        // Allocate full R rows + tail canary to catch any OOB writes for rows < R!
        std::vector<float> h_buf(size_t(tc.R) * kOut + 16u, bitsf(kCanaryBits));
        g_b3 = {
            reinterpret_cast<const uint4*>(wg_u32.data()), wg_sc.data(), wg_su.data(),
            reinterpret_cast<const uint4*>(wu_u32.data()), wu_sc.data(), wu_su.data(),
            x_u32.data(), x_sc.data(), x_su.data(),
            h_buf.data(), kOut, tc.rows, tc.clamp, tc.gs, tc.us
        };
        for (int b8 : blocks_to_test) {
            blockIdx = {unsigned(b8), 0, 0};
            if (tc.R == 2) execute_cta_256(b3_cta_step<2, Variant>);
            else execute_cta_256(b3_cta_step<4, Variant>);

            for (int col = 0; col < 8; ++col) {
                const int out_row = b8 * 8 + col;
                for (int r = 0; r < tc.R; ++r) {
                    const size_t dst_idx = size_t(r) * kOut + size_t(out_row);
                    if (r >= tc.rows) {
                        if (fbits(h_buf[dst_idx]) != kCanaryBits) {
                            err = "inactive tail row modified for R=" + std::to_string(tc.R) +
                                  " rows=" + std::to_string(tc.rows);
                            return false;
                        }
                        continue;
                    }
                    int32_t sg = 0, su = 0;
                    for (int k = 0; k < kIn; ++k) {
                        const int xv = int(x_ref[size_t(r) * kIn + size_t(k)]);
                        sg += int(wg_ref[size_t(out_row) * kIn + size_t(k)]) * xv;
                        su += int(wu_ref[size_t(out_row) * kIn + size_t(k)]) * xv;
                    }
                    float gv = float(sg) * ((wg_sc[out_row] * tc.gs) * x_sc[r]);
                    float uv = float(su) * ((wu_sc[out_row] * tc.us) * x_sc[r]);
                    if (tc.clamp > 0.0f) {
                        gv = std::fmin(gv, tc.clamp);
                        uv = std::fmin(std::fmax(uv, -tc.clamp), tc.clamp);
                    }
                    const float want = (gv / (1.0f + __expf(-gv))) * uv;
                    if (fbits(h_buf[dst_idx]) != fbits(want)) {
                        err = "h_buf 0-ULP mismatch R=" + std::to_string(tc.R) +
                              " rows=" + std::to_string(tc.rows) +
                              " r=" + std::to_string(r) + " out_row=" + std::to_string(out_row);
                        return false;
                    }
                }
            }
        }
        for (size_t i = 0; i < 16u; ++i) {
            if (fbits(h_buf[size_t(tc.R) * kOut + i]) != kCanaryBits) {
                err = "h_buf end canary clobbered";
                return false;
            }
        }
    }
    return true;
}

int main() {
    auto ctx = std::make_unique<Cta256>();
    g_cta = ctx.get();

    constexpr int kIn = 2048;
    constexpr int kOut = 512;
    std::vector<uint32_t> wg_u32, wg_su, wu_u32, wu_su;
    std::vector<float> wg_sc, wu_sc;
    std::vector<int8_t> wg_ref, wu_ref;
    pack_contig64_u8(0, kIn, kOut, wg_u32, wg_sc, wg_su, wg_ref);
    pack_contig64_u8(1, kIn, kOut, wu_u32, wu_sc, wu_su, wu_ref);

    std::vector<uint32_t> x_u32(4u * (kIn / 4u), 0u);
    std::vector<float> x_sc(4u);
    std::vector<uint32_t> x_su(4u, 0u);
    std::vector<int8_t> x_ref(4u * kIn, 0);
    for (int r = 0; r < 4; ++r) {
        x_sc[r] = 0.017f * (1.0f + float(r) * 0.23f);
        uint32_t s = 0u;
        for (int w = 0; w < kIn / 4; ++w) {
            uint32_t word = 0u;
            for (int b = 0; b < 4; ++b) {
                const int q = det_act_q(r, w * 4 + b);
                x_ref[size_t(r) * kIn + size_t(w * 4 + b)] = int8_t(q);
                const uint32_t u = uint32_t(q + 128);
                s += u;
                word |= (u << (b * 8));
            }
            x_u32[size_t(r) * (kIn / 4u) + size_t(w)] = word;
        }
        x_su[r] = s;
    }

    std::string err;
    if (!run_b3_cct<0>(wg_u32, wg_sc, wg_su, wg_ref, wu_u32, wu_sc, wu_su, wu_ref,
                       x_u32, x_sc, x_su, x_ref, err)) {
        std::fprintf(stderr, "B3 PROD FAIL: %s\n", err.c_str());
        return 1;
    }
    err.clear();
    if (run_b3_cct<1>(wg_u32, wg_sc, wg_su, wg_ref, wu_u32, wu_sc, wu_su, wu_ref,
                      x_u32, x_sc, x_su, x_ref, err)) {
        std::fprintf(stderr, "B3 MUTANT ESCAPED: mut_rgrp\n");
        return 2;
    }
    err.clear();
    if (run_b3_cct<2>(wg_u32, wg_sc, wg_su, wg_ref, wu_u32, wu_sc, wu_su, wu_ref,
                      x_u32, x_sc, x_su, x_ref, err)) {
        std::fprintf(stderr, "B3 MUTANT ESCAPED: mut_ksub\n");
        return 3;
    }

    std::printf("B3_WITNESS_OK\n");
    return 0;
}
'''


class WaveCdm9bHostDrbtAdversarialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sym_hpp = strip_comments(SYM_HPP.read_text(encoding="utf-8"))
        cls.sym_hip = strip_comments(SYM_HIP.read_text(encoding="utf-8"))
        cls.repack_hpp = strip_comments(REPACK_HPP.read_text(encoding="utf-8"))
        cls.repack_hip = strip_comments(REPACK_HIP.read_text(encoding="utf-8"))
        cls.seams_cpp = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # R1 + R2: B1 sym_pp_broadcast_hc_rows contract, CTA witness, mutants
    # ------------------------------------------------------------------
    def test_r1_r2_b1_broadcast_contract_witness_and_mutants(self) -> None:
        self.assertRegex(
            self.sym_hpp,
            r"bool\s+sym_pp_broadcast_hc_rows\s*\(\s*const\s+float\*\s*\w*\s*,\s*float\*\s*\w*\s*,"
            r"\s*int\s*\w*\s*,\s*int\s*\w*\s*,\s*int\s*\w*\s*,\s*void\*\s*\w*\s*\)\s*noexcept\s*;",
        )
        self.assertRegex(
            self.sym_hpp,
            r"inline\s+bool\s+sym_pp_broadcast_hc_rows\s*\([^)]*\)\s*noexcept\s*\{\s*return\s+false\s*;\s*\}",
        )

        k_src = extract_definition(
            self.sym_hip,
            r"__global__\s+void\s+__launch_bounds__\s*\([^)]+\)\s*\n?\s*sym_broadcast_hc_rows_kernel\s*\(",
        )
        h_src = extract_definition(self.sym_hip, r"bool\s+sym_pp_broadcast_hc_rows\s*\(")

        self.assertNotIn("__shared__", k_src, "sym_broadcast_hc_rows_kernel must use 0 SMEM")
        self.assertNotIn("atomicAdd", k_src, "sym_broadcast_hc_rows_kernel must have 0 atomics")
        self.assertEqual(has_local_stack_arrays(k_src), [], "sym_broadcast_hc_rows_kernel must have 0 stack arrays")
        self.assertIn("float4", k_src, "sym_broadcast_hc_rows_kernel must be float4 vectorized")

        h_host = re.sub(
            r"sym_broadcast_hc_rows_kernel\s*<<<\s*(.*?)\s*>>>\s*\(",
            r"launch_b1_grid(sym_broadcast_hc_rows_kernel, \1, ",
            h_src,
            count=1,
            flags=re.S,
        )
        self.assertNotEqual(h_host, h_src, "Missing sym_broadcast_hc_rows_kernel launch in sym_pp_broadcast_hc_rows")

        k_mut_stride = mutate_once(
            k_src.replace("sym_broadcast_hc_rows_kernel", "sym_broadcast_hc_rows_kernel_mut_stride", 1),
            r"size_t\(r\)\s*\*\s*size_t\(streams\)\s*\+\s*size_t\(h\)",
            "size_t(r) * size_t(streams)",
            "b1_mut_stride",
        )
        h_mut_drop = mutate_once(
            h_host.replace("sym_pp_broadcast_hc_rows", "sym_pp_broadcast_hc_rows_mut_drop", 1),
            r"dim3\s*\(\s*unsigned\(tot_rows\)\s*,\s*unsigned\(streams\)\s*\)",
            "dim3(unsigned(tot_rows), unsigned(streams > 1 ? streams - 1 : 1))",
            "b1_mut_drop_last_stream",
        )

        cpp = (
            B1_WITNESS_TEMPLATE
            .replace("@B1_KERNEL@", k_src)
            .replace("@B1_MUT_STRIDE@", k_mut_stride)
            .replace("@B1_HOST@", h_host)
            .replace("@B1_HOST_MUT_DROP@", h_mut_drop)
        )
        res = compile_and_run_cpp(cpp, "b1_witness")
        self.assertEqual(res.returncode, 0, f"B1 witness failed:\n{res.stderr}\n{res.stdout}")
        self.assertIn("B1_WITNESS_OK", res.stdout)

    # ------------------------------------------------------------------
    # R3: B1 seams.cpp compact H2D + GPU broadcast + thread_local wkey
    # ------------------------------------------------------------------
    def test_r3_b1_seams_compact_h2d_and_thread_local_wkey(self) -> None:
        st0 = extract_definition(self.seams_cpp, r"bool\s+sym_pp_packed_mtp_stage0\s*\(")
        st1 = extract_definition(self.seams_cpp, r"bool\s+sym_pp_packed_mtp_stage1\s*\(")

        self.assertRegex(st0, r"const\s+bool\s+use_gpu_bcast\s*=")
        self.assertIn("e0->streams() > 1", st0)
        self.assertIn("e0->cur_", st0)
        self.assertIn("h_stride = use_gpu_bcast ? e_row : r_row", st0)
        self.assertRegex(st0, r"if\s*\(\s*!use_gpu_bcast\s*\)\s*\{\s*for\s*\(\s*int\s+h\s*=\s*1")
        self.assertRegex(
            st0,
            r"cudaMemcpyAsync\s*\(\s*e0->cur_\s*,\s*h_r\s*,\s*cur_bytes\s*,\s*cudaMemcpyHostToDevice\s*,\s*st0\s*\)",
        )
        self.assertRegex(
            st0,
            r"gm::sym_pp_broadcast_hc_rows\s*\(\s*e0->cur_\s*,\s*e0->r_\s*,\s*tot_rows\s*,\s*e0->streams\(\)\s*,\s*int\(e_row\)\s*,\s*e0->st_\s*\)",
        )
        self.assertRegex(st0, r"cudaMemcpyAsync\s*\(\s*e0->r_\s*,\s*h_r\s*,\s*r_bytes")

        for label, fn in (("stage0", st0), ("stage1", st1)):
            with self.subTest(fn=label):
                self.assertRegex(fn, r"thread_local\s+std::vector<int>\s+wkey\s*;")
                self.assertRegex(fn, r"wkey\.clear\(\)\s*;")

    # ------------------------------------------------------------------
    # R4 + R5: B2 DRBT fused eh_concat_compact_4096_dptrs + CTA witness
    # ------------------------------------------------------------------
    def test_r4_b2_declarations_and_seams_drbt_wiring(self) -> None:
        self.assertRegex(
            self.repack_hpp,
            r"bool\s+imma_u8_eh_concat_compact_4096_dptrs\s*\(",
        )
        body = extract_definition(
            self.repack_hip,
            r"__device__\s+__forceinline__\s+void\s*\n?\s*imma_u8_eh_concat_compact_4096_body\s*\(",
        )
        self.assertNotIn("atomicAdd", body)
        self.assertEqual(has_local_stack_arrays(body), [])

        drbt = extract_definition(self.seams_cpp, r"bool\s+sym_pp_draft_batch_fused_argmax\s*\(")
        self.assertRegex(drbt, r"gm::imma_lookup_u8\s*\(\s*e->d_proj_\.p\s*\)")
        self.assertRegex(drbt, r"gm::imma_u8_eh_concat_compact_4096_dptrs\s*\(")
        self.assertRegex(drbt, r"gm::imma_u8_decode_prequant\s*\(\s*\*u8_dproj\s*,\s*dproj_cx\s*,\s*e->r_")
        self.assertIn("if (!dproj_fused_done)", drbt)

    def test_r5_b2_cta256_witness_guards_and_mutants(self) -> None:
        helpers = "\n".join(
            extract_definition(self.repack_hip, rf"__device__\s+__forceinline__\s+[^{{;]*?\b{nm}\s*\(")
            for nm in ("u8_block_max_256_shfl", "u8_block_sum_256_shfl", "u8_block_fsum_256_shfl")
        )
        body = extract_definition(
            self.repack_hip,
            r"__device__\s+__forceinline__\s+void\s*\n?\s*imma_u8_eh_concat_compact_4096_body\s*\(",
        )
        kern = extract_definition(
            self.repack_hip,
            r"__global__\s+void\s+__launch_bounds__\s*\([^)]+\)\s*\n?\s*imma_u8_eh_concat_compact_4096_dptrs_kernel\s*\(",
        )
        host = extract_definition(self.repack_hip, r"bool\s+imma_u8_eh_concat_compact_4096_dptrs\s*\(")

        host_rewritten = re.sub(
            r"imma_u8_eh_concat_compact_4096_dptrs_kernel\s*<<<\s*(.*?)\s*>>>\s*\(",
            r"launch_b2_grid(\1, ",
            host,
            count=1,
            flags=re.S,
        )
        self.assertNotEqual(host_rewritten, host, "Missing dptrs kernel launch in host wrapper")

        mut_d0 = mutate_once(
            kern.replace("imma_u8_eh_concat_compact_4096_dptrs_kernel", "imma_u8_eh_concat_compact_4096_dptrs_kernel_mut_d0", 1),
            re.escape("d_h_ptrs[t]"),
            "d_h_ptrs[0]",
            "b2_mut_dptrs0",
        )
        body_wn_renamed = body.replace(
            "imma_u8_eh_concat_compact_4096_body", "imma_u8_eh_concat_compact_4096_body_mut_wn", 1
        )
        if re.search(r"emit_u8_lane\(hr\x5bd\x5d\s*\*\s*inv_h\s*\*\s*wh\x5bd\x5d", body_wn_renamed):
            body_mut_wn = mutate_once(
                body_wn_renamed,
                r"emit_u8_lane\(hr\x5bd\x5d\s*\*\s*inv_h\s*\*\s*wh\x5bd\x5d",
                "emit_u8_lane(hr[d] * inv_h",
                "b2_mut_nowhnorm",
            )
        else:
            body_mut_wn, n_wn = re.subn(
                r"\b(h[0-7])\s*=\s*\1\s*\*\s*inv_h\s*\*\s*wh\s*\[[^\]]+\]",
                r"\1 = \1 * inv_h",
                body_wn_renamed,
            )
            self.assertGreaterEqual(n_wn, 8, "b2_mut_nowhnorm failed to strip wh[...] from 1-pass h0..h7")
        kern_mut_wn = (
            kern
            .replace("imma_u8_eh_concat_compact_4096_dptrs_kernel", "imma_u8_eh_concat_compact_4096_dptrs_kernel_mut_wn", 1)
            .replace("imma_u8_eh_concat_compact_4096_body", "imma_u8_eh_concat_compact_4096_body_mut_wn", 1)
        )

        cpp = (
            B2_WITNESS_TEMPLATE
            .replace("@B2_HELPERS@", helpers)
            .replace("@B2_BODY@", body + "\n" + body_mut_wn)
            .replace("@B2_KERNEL@", kern)
            .replace("@B2_MUT_DPTRS0@", mut_d0)
            .replace("@B2_MUT_NOWHNORM@", kern_mut_wn)
            .replace("@B2_HOST@", host_rewritten)
        )
        res = compile_and_run_cpp(cpp, "b2_cta_witness")
        self.assertEqual(res.returncode, 0, f"B2 CTA witness failed:\n{res.stderr}\n{res.stdout}")
        self.assertIn("B2_WITNESS_OK", res.stdout)

    # ------------------------------------------------------------------
    # R6: B3 64-CTA b8 U8 Shared GU contract, 256-lane CTA witness, mutants
    # ------------------------------------------------------------------
    def test_r6_b3_shared_gu_b8_contract_cta256_witness_and_mutants(self) -> None:
        kern = extract_definition(
            self.repack_hip,
            r"template\s*<\s*int\s+R\s*>\s*\n?\s*__global__\s+void\s+__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)\s*\n?\s*imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel\s*\(",
        )
        launcher = extract_definition(self.repack_hip, r"bool\s+imma_u8_shared_gate_up_swiglu\s*\(")

        self.assertNotIn("atomicAdd", kern)
        self.assertEqual(has_local_stack_arrays(kern), [])
        self.assertRegex(kern, r"static_assert\s*\(\s*sizeof\(sm\)\s*==\s*512u\s*\*\s*sizeof\(uint32_t\)")
        self.assertIn("unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;", kern)
        for forbidden in ("ag2", "ag3", "au2", "au3"):
            self.assertNotRegex(kern, rf"\b{forbidden}\b", f"b8 kernel must cap accumulators to 4 (found {forbidden})")
        self.assertRegex(launcher, r"imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<2>\s*<<<\s*64u\s*,\s*256")
        self.assertRegex(launcher, r"imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel<4>\s*<<<\s*64u\s*,\s*256")

        mut_rgrp = mutate_once(
            kern.replace("imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel", "imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel_mut_rgrp", 1),
            r"const\s+int\s+r_grp\s*=\s*\(R\s*==\s*4\)\s*\?\s*\(tid\s*>>\s*7\)\s*:\s*0\s*;",
            "const int r_grp = 0;",
            "b3_mut_rgrp",
        )
        mut_ksub = mutate_once(
            kern.replace("imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel", "imma_u8_shared_gu_swiglu_b8_sk_2048_512_rN_kernel_mut_ksub", 1),
            r"for\s*\(\s*int\s+ks\s*=\s*0\s*;\s*ks\s*<\s*kSplitK\s*-\s*1\s*;\s*\+\+ks\s*\)",
            "for (int ks = 0; ks < kSplitK - 2; ++ks)",
            "b3_mut_ksub",
        )

        cpp = (
            B3_WITNESS_TEMPLATE
            .replace("@B3_KERNEL@", kern)
            .replace("@B3_MUT_RGRP@", mut_rgrp)
            .replace("@B3_MUT_KSUB@", mut_ksub)
        )
        res = compile_and_run_cpp(cpp, "b3_cta_witness")
        self.assertEqual(res.returncode, 0, f"B3 CTA witness failed:\n{res.stderr}\n{res.stdout}")
        self.assertIn("B3_WITNESS_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
