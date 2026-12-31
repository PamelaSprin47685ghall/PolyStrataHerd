#!/usr/bin/env python3
"""Wave CDM-9A Adversarial TDD RED & CCT Suite: GDN 0-LMEM unification + MoE/seams tightening.

Ordered requirement contract (precedence preserved, N = 6):
  R1 [gdn_leap.hip body 0-LMEM & FIXED_ROWS template]:
     `leap_q4_gdn_raw_fp16_head32_512_musa_body` MUST accept a 4th template parameter
     `int FIXED_ROWS = 0` (covering 0, 1, 2), specialize its row loop bound on `FIXED_ROWS`,
     retain `uint32_t` strides (`d_inner`, `row_n`, `z_stride_u`), defer `z_val`/`on_val` loads
     until AFTER the post-`s_out` `__syncthreads()`, keep >=3 `asm volatile("" ::: "memory")`
     serialization fences between the 4 `raw_fp16_dot8_decay` calls and >=3 between the 4
     `raw_fp16_update8_dotq` calls, and avoid redundant `k_off1..k_off3` variables.
  R2 [gdn_leap.hip kernel single-source delegation]:
     `leap_q4_gdn_raw_fp16_head32_512_musa_kernel` MUST keep `__launch_bounds__(512, 2)` and its
     `FIXED_ROWS` `static_assert`, MUST delegate directly to
     `leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS>(...)`,
     and MUST NOT carry a duplicated recurrence loop (`raw_fp16_dot8_decay`,
     `raw_fp16_update8_dotq`, `__shared__ float s_q`, or `k_off1..k_off3`).
  R3 [Independent 512-lane host C++ numerical witness + CCT matrix + adversarial mutants]:
     Compile and execute the production `body` & `kernel` extracted from `gdn_leap.hip` on a
     512-lane host CTA simulator over a constrained combinatorial table covering:
       FIXED_ROWS in {0, 1, 2} x rows in {1, 2} x INLINE_L2_QK in {false, true} x
       output_sigmoid in {false, true} x snaps in {0, 1, 2, 3} (+ USE_SEQS & GuardedQkv OOB trap).
     Verify 0-ULP bit-exactness of FP16 state, snapshot slots, FP32 output, and untouched guard
     regions against an independent logical-layout reference oracle, AND prove 3 adversarial
     mutants (ignoring FIXED_ROWS, direct-row snap indexing, z_stride aliasing) are caught.
  R4 [imma_u4_experts.hip dead-code purge (falsified 1-CTA compact kernel)]:
     `features/grouped-moe/src/imma_u4_experts.hip` (comments stripped) MUST completely remove
     `HERD_MUSA_MOE_COMPACT`, `imma_u4_compact_experts_kernel`, `ImmaCompactTable`,
     `ImmaCompactExpert`, `imma_moe_compact_scratch`, `imma_musa_moe_compact_enabled`,
     and all `compact_tbl` parameters/branches.
  R5 [imma_u4_experts.hip clean launch set in `imma_launch_moe_dedup_rN`]:
     `imma_launch_moe_dedup_rN` MUST NOT directly launch `imma_u4_quant_h512_batch_kernel`;
     R==2 prequant MUST be factored into a standalone helper gated by
     `imma_musa_moe_down_prequant_r2_enabled()`, while `imma_launch_moe_dedup_subr2_compute`
     retains the R>=4 prequant path.
  R6 [seams.cpp race-prone `HERD_MUSA_CDM_G1_ASYNC_KEEP` purge]:
     `features/grouped-moe/src/seams.cpp` (comments stripped) MUST completely remove
     `HERD_MUSA_CDM_G1_ASYNC_KEEP` and `g1_async_keep`, and `musa_sym_pp_keep_step` MUST
     execute unconditional `cudaStreamSynchronize(st1)` and `cudaStreamSynchronize(st0)`
     after their respective `cudaSetDevice` calls and before `hold(home1/home0)`.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/leapquant-v3/tests/musa_wave_cdm9a_gdn_zero_priv_test.py
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
U4_EXPERTS_HIP = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"
Q8_FINITE_HPP = ROOT / "third_party/upstream/engine/include/strata/kernels/q8_1_finite.hpp"
N6_TEST_PATH = ROOT / "features/leapquant-v3/tests/musa_wave_n6_gdn_seqs4_exact_sum_test.py"

BODY_NAME = "leap_q4_gdn_raw_fp16_head32_512_musa_body"
KERNEL_NAME = "leap_q4_gdn_raw_fp16_head32_512_musa_kernel"


def strip_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)


def closing_brace(src: str, opening: int) -> int:
    depth = 0
    in_str = False
    in_chr = False
    esc = False
    for idx in range(opening, len(src)):
        ch = src[idx]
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
                return idx + 1
    raise AssertionError("unterminated brace block")


def extract_function(src: str, name: str, *, include_template: bool = False) -> str:
    pattern = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for match in pattern.finditer(src):
        # Skip call sites (preceded by '.', '->', '::', or inside another statement without return type)
        line_start = src.rfind("\n", 0, match.start()) + 1
        prefix = src[line_start:match.start()].strip()
        if prefix.endswith((".", "->", "return", "=", "(", ",")):
            continue
        # Find matching ')' of parameter list, then expect '{' before ';'
        paren = 0
        pos = match.end() - 1
        while pos < len(src):
            ch = src[pos]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
                if paren == 0:
                    break
            pos += 1
        if paren != 0:
            continue
        tail = src[pos + 1:]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", tail)
        if not m_brace:
            continue
        opening = pos + 1 + m_brace.end() - 1
        start = line_start
        # Walk up to include __global__/__device__/__launch_bounds__/template header
        while start > 0:
            prev_end = start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = src[prev_start:prev_end].strip()
            if not prev_line:
                break
            if any(tok in prev_line for tok in ("__global__", "__device__", "__launch_bounds__", "static ", "inline ")) or (
                include_template and prev_line.startswith("template")
            ):
                start = prev_start
                if prev_line.startswith("template"):
                    break
                continue
            if include_template and prev_line.endswith((",", ">")) and "template" in src[max(0, prev_start - 200):prev_end]:
                start = prev_start
                continue
            break
        if include_template and not src[start:opening].lstrip().startswith("template"):
            tpl = src.rfind("template", max(0, start - 300), start)
            if tpl >= 0 and not re.search(r"[;{}]", src[tpl:start]):
                start = src.rfind("\n", 0, tpl) + 1
        return src[start:closing_brace(src, opening)]
    raise AssertionError(f"missing function definition: {name}")


def load_n6_scheduler():
    spec = importlib.util.spec_from_file_location("_cdm9a_n6_sched", N6_TEST_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load scheduler module from {N6_TEST_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    probe = mod.PROBE

    def between(text: str, first: str, last: str) -> str:
        s = text.index(first)
        return text[s:text.index(last, s)]

    lanes = between(probe, "enum class Wait", "struct Cell")
    exchange = (
        between(probe, "static void pause(", "static void __syncthreads(")
        + between(probe, "static float __shfl_xor_sync(", "static float host_rsqrtf(")
    )
    scheduler = between(probe, "static bool all_waiting(", "static float squared_norm(")
    scheduler = re.sub(
        r"\n\s*\+\+cta\.phase;\s*if \(cta\.fault == Fault::alias_head_norms.*?\n\s*\}",
        "",
        scheduler,
        count=1,
        flags=re.S,
    )
    scheduler = re.sub(
        r"const int mask = cta\.fault == Fault::reverse_tree.*?;",
        "const int mask = off;",
        scheduler,
        count=1,
        flags=re.S,
    )
    return lanes, exchange, scheduler


WITNESS_TEMPLATE = r'''
#include <ucontext.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)

constexpr int kHeadDim = 128;
constexpr int kThreads = 512;
constexpr int kWarp = 32;
constexpr int kHeads = 4, kKeys = 2, kHead = 3;
constexpr int kRow = (2 * kKeys + kHeads) * kHeadDim;
constexpr int kOut = kHeads * kHeadDim;
constexpr int kZStride = kOut + 16;  // intentionally != kOut to catch stride aliasing
constexpr int kFloats = kHeadDim * kHeadDim / 2;
constexpr int kRawFp16HeadFloats = kFloats;
constexpr int kSnapStride = kHeads * kFloats + 16;
constexpr int kRecords = 4;
constexpr float kEps = 0x1p-20f;

using std::fmaf;
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
struct float2 { float x, y; };
using __half = _Float16;
struct __half2 { __half lo, hi; };
using half2 = __half2;
static __half __float2half(float v) { return static_cast<__half>(v); }
static uint16_t __half_as_ushort(__half v) {
    uint16_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}
static __half2 make_half2(__half a, __half b) { return {a, b}; }
static __half2 __floats2half2_rn(float a, float b) {
    return make_half2(__float2half(a), __float2half(b));
}
static float2 __half22float2(__half2 v) { return {float(v.lo), float(v.hi)}; }
static int __popc(unsigned x) { return __builtin_popcount(x); }
static float host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf host_rsqrtf

struct { unsigned x, y; } threadIdx{}, blockIdx{};
struct SeqBatch {
    int n = 0;
    int first[32]{}, rows[32]{};
    float* state[32]{};
    float* snap[32]{};
};
struct alignas(4) LeapQ8Block { uint16_t d, s; int8_t qs[32]; };
static_assert(sizeof(LeapQ8Block) == 36);
@Q8@
@LANES@

struct Cta {
    std::function<void()> run;
    std::unique_ptr<Lane[]> lanes{new Lane[kThreads]};
    ucontext_t host{};
    std::exception_ptr error;
    int tid = 0;
};
static Cta* active;
@EXCHANGE@
static void __syncthreads() { pause(Wait::block); }

static void enter_lane() {
    try {
        threadIdx.x = unsigned(active->tid);
        active->run();
    } catch (...) {
        active->error = std::current_exception();
    }
    active->lanes[active->tid].wait = Wait::done;
}
@SCHEDULER@

namespace prod {
@PROD_CODE@
}  // namespace prod

namespace mut_ignore_fixed {
@MUT_IGNORE_FIXED@
}  // namespace mut_ignore_fixed

namespace mut_snap_index {
@MUT_SNAP_INDEX@
}  // namespace mut_snap_index

namespace mut_z_stride {
@MUT_Z_STRIDE@
}  // namespace mut_z_stride

using Row = std::array<float, kHeadDim>;
struct Data {
    std::vector<float> qkv = std::vector<float>(kRecords * kRow);
    std::array<float, kRecords * kHeads> decay{}, share{};
    std::array<float, kRecords * kZStride> z{};
    Row norm{};
};
struct Result {
    std::vector<float> state = std::vector<float>(kHeads * kFloats + 16, -99.0f);
    std::vector<float> snap = std::vector<float>(3 * kSnapStride + 16, -888.0f);
    std::vector<float> out = std::vector<float>(kRecords * kOut + 16, -777.0f);
    std::vector<LeapQ8Block> q8 = std::vector<LeapQ8Block>(kRecords * kOut / 32 + 1);
    Result() { std::memset(q8.data(), 0xa5, q8.size() * sizeof(LeapQ8Block)); }
};

static float synth(int i, int salt) {
    return std::ldexp(float((i * 73 + salt * 37 + i / 13) % 211 - 105), -8);
}

static void init_data(Data& x, Result& img, int salt) {
    for (std::size_t i = 0; i < x.qkv.size(); ++i) x.qkv[i] = synth(int(i), 3 + salt);
    for (int i = 0; i < kRecords * kHeads; ++i) {
        x.decay[i] = 0.625f + float((i + salt) % 5) * 0.03125f;
        x.share[i] = 0.125f + float((i + salt) % 7) * 0.015625f;
    }
    for (int i = 0; i < kRecords * kZStride; ++i) {
        x.z[i] = (i % 23 == 0) ? 48.0f : (i % 19 == 0) ? -48.0f : synth(i, 11 + salt) * 7.5f;
    }
    for (int i = 0; i < kHeadDim; ++i) x.norm[i] = (i >= 112) ? 0.0f : (1.0f + synth(i, 5 + salt));
    auto* bits = reinterpret_cast<unsigned char*>(img.state.data() + kHead * kFloats);
    for (int i = 0; i < kHeadDim * kHeadDim; ++i) {
        const __half h = static_cast<__half>((i % 41 == 0) ? std::ldexp(1.0f, -22) : synth(i, 2 + salt));
        std::memcpy(bits + i * sizeof(h), &h, sizeof(h));
    }
}

static float sum_tree(float* data, int n, std::initializer_list<int> offsets) {
    int mask = 0;
    for (int off : offsets) {
        mask |= off;
        for (int i = 0; i < n; ++i) if (!(i & mask)) data[i] += data[i | off];
    }
    return data[0];
}
static float warp_sum(float* x) { return sum_tree(x, 32, {16, 8, 4, 2, 1}); }
static float sq_sum_rsqrt(const Row& input) {
    Row x;
    for (int i = 0; i < kHeadDim; ++i) x[i] = input[i] * input[i];
    const float a = warp_sum(x.data()), b = warp_sum(x.data() + 32);
    const float c = warp_sum(x.data() + 64), d = warp_sum(x.data() + 96);
    return (a + b) + (c + d);
}
static void normalize_rsqrt(Row& x, bool inline_l2, bool is_q) {
    if (!inline_l2) return;
    const float inv = 1.0f / std::sqrt(sq_sum_rsqrt(x) + kEps);
    for (float& v : x) {
        v = v * inv;
        if (is_q) v *= 1.0f / std::sqrt(float(kHeadDim));
    }
}

static void reference(int eff_rows, bool inline_l2, bool sigmoid, unsigned snaps,
                      const Data& x, Result& want, int first = 0) {
    auto* packed = want.state.data() + kHead * kFloats;
    std::array<__half, kHeadDim * kHeadDim> state;
    std::memcpy(state.data(), packed, sizeof(state));
    int next_snap = 0;
    for (int t = 0; t < eff_rows; ++t) {
        const int rec = first + t;
        const float* qkv = x.qkv.data() + rec * kRow;
        Row q, k, o;
        const int kh = kHead % kKeys;
        std::copy_n(qkv + kh * kHeadDim, kHeadDim, q.begin());
        std::copy_n(qkv + (kKeys + kh) * kHeadDim, kHeadDim, k.begin());
        normalize_rsqrt(q, inline_l2, true);
        normalize_rsqrt(k, inline_l2, false);
        const float dc = x.decay[rec * kHeads + kHead];
        const float beta = x.share[rec * kHeads + kHead];
        const float* v = qkv + (2 * kKeys + kHead) * kHeadDim;
        for (int r = 0; r < kHeadDim; ++r) {
            auto* old = state.data() + r * kHeadDim;
            float p[4], dots[4]{};
            for (int lane = 0; lane < 4; ++lane) {
                float grp[4];
                for (int seg = 0; seg < 4; ++seg) {
                    const int j = seg * 32 + lane * 8;
                    grp[seg] = (float(old[j]) * dc) * k[j];
                    for (int i = j + 1; i < j + 8; ++i)
                        grp[seg] = std::fma(float(old[i]) * dc, k[i], grp[seg]);
                }
                p[lane] = ((grp[0] + grp[1]) + grp[2]) + grp[3];
            }
            const float delta = (v[r] - ((p[0] + p[1]) + (p[2] + p[3]))) * beta;
            for (int j = 0; j < kHeadDim; ++j) {
                const float f = std::fma(delta, k[j], float(old[j]) * dc);
                old[j] = static_cast<__half>(f);
                const int lane = (j / 8) % 4;
                dots[lane] = std::fma(f, q[j], dots[lane]);
            }
            o[r] = (dots[0] + dots[1]) + (dots[2] + dots[3]);
        }
        const float inv = 1.0f / std::sqrt(sq_sum_rsqrt(o) / float(kHeadDim) + kEps);
        const std::size_t out = rec * kOut + kHead * kHeadDim;
        for (int r = 0; r < kHeadDim; ++r) {
            const float z = x.z[rec * kZStride + kHead * kHeadDim + r];
            const float sig = 1.0f / (1.0f + std::exp(-z));
            want.out[out + r] = ((o[r] * inv) * x.norm[r]) * (sigmoid ? sig : z * sig);
        }
        if ((snaps >> t) & 1u) {
            std::memcpy(want.snap.data() + next_snap * kSnapStride + kHead * kFloats,
                        state.data(), sizeof(state));
            ++next_snap;
        }
    }
    std::memcpy(packed, state.data(), sizeof(state));
}

template <class T>
static void expect_exact(const std::vector<T>& got, const std::vector<T>& want, const char* tag) {
    if (got.size() != want.size() || std::memcmp(got.data(), want.data(), got.size() * sizeof(T)) != 0)
        throw std::runtime_error(tag);
}

struct GuardedQkv {
    void* mapping;
    std::size_t bytes;
    const float* data;
    GuardedQkv(const float* src, int rows) {
        const auto page = std::size_t(sysconf(_SC_PAGESIZE));
        const auto payload = std::size_t(rows) * kRow * sizeof(float);
        const auto writable = (payload + page - 1) / page * page;
        bytes = writable + page;
        mapping = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED) throw std::runtime_error("mmap failed");
        if (mprotect(mapping, writable, PROT_READ | PROT_WRITE) != 0) {
            munmap(mapping, bytes);
            throw std::runtime_error("mprotect failed");
        }
        auto* begin = static_cast<char*>(mapping) + writable - payload;
        std::memcpy(begin, src, payload);
        data = reinterpret_cast<const float*>(begin);
    }
    GuardedQkv(const GuardedQkv&) = delete;
    ~GuardedQkv() { munmap(mapping, bytes); }
};

struct CctRow {
    const char* name;
    int fixed_rows;     // 0, 1, 2
    int rows_arg;       // runtime rows arg (when fixed_rows>0 can differ to prove FIXED_ROWS wins!)
    bool inline_l2;
    bool sigmoid;
    unsigned snaps;     // 0, 1, 2, 3
    bool via_kernel;    // true = invoke kernel, false = invoke body directly
    bool use_seq;       // USE_SEQS=true (only valid when fixed_rows==0 && via_kernel)
    bool guard_qkv;     // attach PROT_NONE page right after effective rows
};

// Constrained Combinatorial Testing table covering FIXED_ROWS{0,1,2} x rows{1,2} x
// INLINE_L2_QK{false,true} x output_sigmoid{false,true} x snaps{0,1,2,3} + USE_SEQS + GuardedQkv.
constexpr CctRow kCctTable[] = {
    {"k/fr0/r1/l2F/sigF/sn0",  0, 1, false, false, 0u, true,  false, true },
    {"k/fr0/r1/l2T/sigT/sn1",  0, 1, true,  true,  1u, true,  false, true },
    {"k/fr0/r2/l2F/sigT/sn3",  0, 2, false, true,  3u, true,  false, true },
    {"k/fr0/r2/l2T/sigF/sn2",  0, 2, true,  false, 2u, true,  false, true },
    {"k/fr0/r2/seq/sigT/sn1",  0, 2, false, true,  1u, true,  true,  false},
    {"k/fr1/r99/l2T/sigF/sn0", 1, 99, true, false, 0u, true,  false, true },
    {"k/fr1/r99/l2T/sigT/sn1", 1, 99, true, true,  1u, true,  false, true },
    {"k/fr1/r2/l2T/sigT/sn3",  1, 2,  true, true,  3u, true,  false, false},
    {"k/fr2/r99/l2T/sigF/sn0", 2, 99, true, false, 0u, true,  false, true },
    {"k/fr2/r99/l2T/sigT/sn1", 2, 99, true, true,  1u, true,  false, true },
    {"k/fr2/r99/l2T/sigF/sn2", 2, 99, true, false, 2u, true,  false, true },
    {"k/fr2/r99/l2T/sigT/sn3", 2, 99, true, true,  3u, true,  false, true },
    {"b/fr1/r2/l2F/sigF/sn3",  1, 2,  false, false, 3u, false, false, false},
    {"b/fr1/r99/l2T/sigT/sn1", 1, 99, true,  true,  1u, false, false, true },
    {"b/fr2/r1/l2F/sigT/sn2",  2, 1,  false, true,  2u, false, false, false},
    {"b/fr2/r99/l2T/sigF/sn3", 2, 99, true,  false, 3u, false, false, true },
};

template <class Runner>
static void run_cct_row(const CctRow& r, int salt, Runner&& runner) {
    const int eff_rows = (r.fixed_rows == 0) ? r.rows_arg : r.fixed_rows;
    const int first = r.use_seq ? 1 : 0;
    Data x;
    Result got;
    init_data(x, got, salt);
    Result want = got;
    reference(eff_rows, r.inline_l2, r.sigmoid, r.snaps, x, want, first);

    std::optional<GuardedQkv> gqkv;
    const float* qkv = x.qkv.data();
    if (r.guard_qkv && !r.use_seq) qkv = gqkv.emplace(qkv, eff_rows).data;
    float* snap = r.snaps ? got.snap.data() : nullptr;

    SeqBatch seqs{};
    if (r.use_seq) {
        seqs.n = 2;
        seqs.first[1] = first;
        seqs.rows[1] = r.rows_arg;
        seqs.state[1] = got.state.data();
        seqs.snap[1] = snap;
    }
    blockIdx = {kHead, unsigned(r.use_seq ? 1 : 0)};

    Cta cta{[&] { runner(r, qkv, x, got, seqs, snap); }};
    simulate(cta);

    expect_exact(got.state, want.state, "FP16 state bytes");
    expect_exact(got.snap, want.snap, "snapshot bytes");
    expect_exact(got.out, want.out, "FP32 output bits");
}

#define DEFINE_NS_RUNNER(FN_NAME, NS)                                                                       \
static void FN_NAME(const CctRow& r, const float* qkv, const Data& x, Result& got,                          \
                    const SeqBatch& seqs, float* snap) {                                                    \
    auto call_body = [&](auto l2_tag, auto fr_tag) {                                                        \
        NS::leap_q4_gdn_raw_fp16_head32_512_musa_body<                                                      \
            decltype(l2_tag)::value, false, false, decltype(fr_tag)::value>(                                \
            qkv, x.decay.data(), x.share.data(), got.state.data() + kHead * kFloats,                        \
            got.out.data(), x.z.data(), kZStride, x.norm.data(), nullptr,                                   \
            kHead, kKeys, kHeads, r.rows_arg, kEps, r.sigmoid,                                              \
            snap ? snap + kHead * kFloats : nullptr, kSnapStride, r.snaps);                                 \
    };                                                                                                      \
    auto call_kern = [&](auto seq_tag, auto l2_tag, auto fr_tag) {                                          \
        NS::leap_q4_gdn_raw_fp16_head32_512_musa_kernel<                                                    \
            decltype(seq_tag)::value, decltype(l2_tag)::value, false, decltype(fr_tag)::value>(             \
            qkv, x.decay.data(), x.share.data(), got.state.data(), seqs, got.out.data(),                    \
            x.z.data(), kZStride, x.norm.data(), nullptr, kKeys, kHeads, r.rows_arg, kEps,                  \
            r.sigmoid, snap, kSnapStride, r.snaps);                                                         \
    };                                                                                                      \
    if (!r.via_kernel) {                                                                                    \
        if (r.fixed_rows == 1) {                                                                            \
            if (r.inline_l2) call_body(std::true_type{}, std::integral_constant<int, 1>{});                 \
            else call_body(std::false_type{}, std::integral_constant<int, 1>{});                            \
        } else if (r.fixed_rows == 2) {                                                                     \
            if (r.inline_l2) call_body(std::true_type{}, std::integral_constant<int, 2>{});                 \
            else call_body(std::false_type{}, std::integral_constant<int, 2>{});                            \
        } else {                                                                                            \
            if (r.inline_l2) call_body(std::true_type{}, std::integral_constant<int, 0>{});                 \
            else call_body(std::false_type{}, std::integral_constant<int, 0>{});                            \
        }                                                                                                   \
    } else if (r.fixed_rows == 1) {                                                                         \
        call_kern(std::false_type{}, std::true_type{}, std::integral_constant<int, 1>{});                   \
    } else if (r.fixed_rows == 2) {                                                                         \
        call_kern(std::false_type{}, std::true_type{}, std::integral_constant<int, 2>{});                   \
    } else if (r.use_seq) {                                                                                 \
        call_kern(std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});                   \
    } else if (r.inline_l2) {                                                                               \
        call_kern(std::false_type{}, std::true_type{}, std::integral_constant<int, 0>{});                   \
    } else {                                                                                                \
        call_kern(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});                  \
    }                                                                                                       \
}

DEFINE_NS_RUNNER(run_prod, prod)
DEFINE_NS_RUNNER(run_mut_fixed, mut_ignore_fixed)
DEFINE_NS_RUNNER(run_mut_snap, mut_snap_index)
DEFINE_NS_RUNNER(run_mut_zstride, mut_z_stride)

int main(int argc, char** argv) {
    const std::string_view mode = (argc > 1) ? argv[1] : "prod";
    try {
        if (mode == "prod") {
            int idx = 0;
            for (const auto& row : kCctTable) {
                try {
                    run_cct_row(row, idx++, run_prod);
                } catch (const std::exception& e) {
                    std::cerr << "FAIL prod[" << row.name << "]: " << e.what() << "\n";
                    return 1;
                }
            }
            return 0;
        }
        if (mode == "mut_fixed") {
            // b/fr1/r2/l2F/sigF/sn3 passes rows_arg=2 with FIXED_ROWS=1 -> ignoring FIXED_ROWS must fail!
            run_cct_row(kCctTable[12], 7, run_mut_fixed);
            return 0;
        }
        if (mode == "mut_snap") {
            // k/fr0/r2/l2T/sigF/sn2 uses sparse snaps=2 (row 1 only) -> direct-row snap index must fail!
            run_cct_row(kCctTable[3], 9, run_mut_snap);
            return 0;
        }
        if (mode == "mut_zstride") {
            // k/fr0/r2/l2F/sigT/sn3 has rows=2 & kZStride != kOut -> z_stride aliasing must fail!
            run_cct_row(kCctTable[2], 11, run_mut_zstride);
            return 0;
        }
        return 2;
    } catch (const std::exception& e) {
        std::cerr << mode << ": " << e.what() << "\n";
        return 1;
    }
}
'''


def build_gdn_prod_bundle(src_clean: str) -> str:
    names = (
        ("dev_sigmoid", False),
        ("dev_output_gate", False),
        ("musa_fold_sum128_lane", False),
        ("leap_snap_hit", False),
        ("leap_snap_off", False),
        ("leap_snap_of", False),
        ("raw_fp16_dot8_decay", False),
        ("raw_fp16_update8_dotq", False),
        (BODY_NAME, True),
        (KERNEL_NAME, True),
    )
    parts = [extract_function(src_clean, n, include_template=tpl) for n, tpl in names]
    return "\n\n".join(parts)


def mutate_ignore_fixed_rows(bundle: str) -> str:
    body = extract_function(bundle, BODY_NAME, include_template=True)
    # Replace FIXED_ROWS in body's loop-bound calculation with 0 so runtime `rows` is always used.
    m = re.search(r"FIXED_ROWS\s*(?:==\s*0|!=\s*0|\?)", body)
    if not m:
        raise AssertionError("cannot locate FIXED_ROWS loop bound in body to inject mutant")
    mut_body = re.sub(r"\bFIXED_ROWS\b", "0", body[body.index("{"):])
    mut_body = body[:body.index("{")] + mut_body
    return bundle.replace(body, mut_body, 1)


def mutate_snap_index(bundle: str) -> str:
    pat = r"__popc\s*\(\s*snaps\s*&\s*\(\s*\(\s*1u\s*<<\s*row\s*\)\s*-\s*1u\s*\)\s*\)"
    mut, n = re.subn(pat, "unsigned(row)", bundle)
    if n < 1:
        raise AssertionError("cannot locate leap_snap_of/leap_snap_off __popc offset to inject mutant")
    return mut


def mutate_z_stride(bundle: str) -> str:
    body = extract_function(bundle, BODY_NAME, include_template=True)
    mut_body, n = re.subn(r"uint32_t\s*\(\s*z_row_stride\s*\)", "d_inner", body, count=1)
    if n < 1:
        mut_body, n = re.subn(r"\*\s*z_stride_u\b", "* d_inner", body, count=1)
    if n < 1:
        mut_body, n = re.subn(r"\*\s*z_row_stride\b", "* d_inner", body, count=1)
    if n < 1:
        raise AssertionError("cannot locate z_stride in body to inject mutant")
    return bundle.replace(body, mut_body, 1)


class TestWaveCdm9AGdnZeroPrivAndTighten(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gdn_clean = strip_comments(GDN_HIP.read_text(encoding="utf-8"))
        cls.u4_clean = strip_comments(U4_EXPERTS_HIP.read_text(encoding="utf-8"))
        cls.seams_clean = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # R1: body accepts FIXED_ROWS=0 and preserves all 0-LMEM invariants
    # ------------------------------------------------------------------
    def test_r1_gdn_body_fixed_rows_and_zero_lmem_invariants(self):
        body = extract_function(self.gdn_clean, BODY_NAME, include_template=True)
        header = body[:body.index("{")]
        impl = body[body.index("{"):]

        # 4th template parameter: int FIXED_ROWS = 0
        self.assertRegex(
            header,
            r"template\s*<\s*bool\s+INLINE_L2_QK\s*,\s*bool\s+WRITE_Q8\s*,\s*bool\s+EXACT_SQRT\s*=\s*false\s*,\s*int\s+FIXED_ROWS\s*=\s*0\s*>",
            f"{BODY_NAME} must declare 4th template parameter `int FIXED_ROWS = 0`",
        )
        # Compile-time row loop bound using FIXED_ROWS
        self.assertRegex(
            impl,
            r"FIXED_ROWS\s*==\s*0\s*\)\s*\?\s*rows\s*:\s*FIXED_ROWS|FIXED_ROWS\s*\?\s*FIXED_ROWS\s*:\s*rows",
            f"{BODY_NAME} must derive its loop row count from FIXED_ROWS when non-zero",
        )
        # uint32_t stride compression (keeps address arithmetic out of 64-bit VGPR pairs)
        for stride_sym in ("d_inner", "row_n"):
            self.assertRegex(
                impl,
                rf"\buint32_t\s+{stride_sym}\b",
                f"{BODY_NAME} must keep `uint32_t {stride_sym}` stride",
            )
        self.assertRegex(
            impl,
            r"\buint32_t\s+z_stride_u\b|uint32_t\s*\(\s*z_row_stride\s*\)",
            f"{BODY_NAME} must narrow z_row_stride to uint32_t",
        )
        # No redundant k_off1..k_off3 variables
        for bad_koff in ("k_off1", "k_off2", "k_off3"):
            self.assertNotIn(bad_koff, impl, f"{BODY_NAME} must not reintroduce redundant {bad_koff}")

        # 4x dot8_decay and 4x update8_dotq must remain serialized by asm volatile("" ::: "memory")
        dot_pos = [m.start() for m in re.finditer(r"\braw_fp16_dot8_decay\s*\(", impl)]
        upd_pos = [m.start() for m in re.finditer(r"\braw_fp16_update8_dotq\s*\(", impl)]
        self.assertEqual(len(dot_pos), 4, f"expected 4 raw_fp16_dot8_decay calls in {BODY_NAME}")
        self.assertEqual(len(upd_pos), 4, f"expected 4 raw_fp16_update8_dotq calls in {BODY_NAME}")
        dot_fences = re.findall(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', impl[dot_pos[0]:dot_pos[-1]])
        upd_fences = re.findall(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', impl[upd_pos[0]:upd_pos[-1]])
        self.assertGreaterEqual(len(dot_fences), 3, "dot8_decay calls must be separated by >=3 memory fences")
        self.assertGreaterEqual(len(upd_fences), 3, "update8_dotq calls must be separated by >=3 memory fences")

        # z_val and on_val must be deferred strictly AFTER the post-s_out __syncthreads()
        sout_idx = impl.index("s_out[row] = o;")
        sync_after_sout = impl.index("__syncthreads();", sout_idx)
        pre_sync_slice = impl[sout_idx:sync_after_sout]
        post_sync_slice = impl[sync_after_sout:]
        self.assertNotIn("z_p[", pre_sync_slice, "z_val must NOT be loaded before the post-s_out barrier")
        self.assertNotIn("o_norm[", pre_sync_slice, "on_val must NOT be loaded before the post-s_out barrier")
        self.assertIn("z_p[", post_sync_slice, "z_val load missing after barrier")
        self.assertIn("o_norm[", post_sync_slice, "on_val load missing after barrier")

    # ------------------------------------------------------------------
    # R2: kernel delegates directly to body; zero duplicated loop
    # ------------------------------------------------------------------
    def test_r2_gdn_kernel_delegates_to_body_without_duplication(self):
        kern = extract_function(self.gdn_clean, KERNEL_NAME, include_template=True)
        header = kern[:kern.index("{")]
        impl = kern[kern.index("{"):]

        self.assertRegex(header, r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)",
                         f"{KERNEL_NAME} must keep __launch_bounds__(512, 2)")
        self.assertIn("static_assert", impl, f"{KERNEL_NAME} must keep FIXED_ROWS static_assert")
        self.assertRegex(
            impl,
            rf"\b{BODY_NAME}\s*<\s*INLINE_L2_QK\s*,\s*WRITE_Q8\s*,\s*false\s*,\s*FIXED_ROWS\s*>\s*\(",
            f"{KERNEL_NAME} must delegate directly to {BODY_NAME}<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS>(...)",
        )
        for forbidden in (
            "raw_fp16_dot8_decay",
            "raw_fp16_update8_dotq",
            "__shared__ float s_q",
            "k_off1",
            "k_off2",
            "k_off3",
        ):
            self.assertNotIn(
                forbidden,
                impl,
                f"{KERNEL_NAME} still duplicates recurrence body (`{forbidden}` found)",
            )

    # ------------------------------------------------------------------
    # R3: 512-lane C++ host numerical witness + 3 adversarial mutants
    # ------------------------------------------------------------------
    def test_r3_host_cpp_cct_witness_and_adversarial_mutants(self):
        bundle = build_gdn_prod_bundle(self.gdn_clean)
        # First verify template arity/mutants can be constructed against the unified contract
        mut_fixed = mutate_ignore_fixed_rows(bundle)
        mut_snap = mutate_snap_index(bundle)
        mut_z = mutate_z_stride(bundle)

        lanes, exchange, scheduler = load_n6_scheduler()
        q8_hdr = Q8_FINITE_HPP.read_text(encoding="utf-8")
        q8_hdr = q8_hdr.replace("#include <cuda_fp16.h>", "").replace("#pragma once", "")

        cpp_src = (
            WITNESS_TEMPLATE
            .replace("@Q8@", q8_hdr)
            .replace("@LANES@", lanes)
            .replace("@EXCHANGE@", exchange)
            .replace("@SCHEDULER@", scheduler)
            .replace("@PROD_CODE@", bundle)
            .replace("@MUT_IGNORE_FIXED@", mut_fixed)
            .replace("@MUT_SNAP_INDEX@", mut_snap)
            .replace("@MUT_Z_STRIDE@", mut_z)
        )

        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "cdm9a_gdn_witness"
            cxx = [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-fno-strict-aliasing",
                "-x",
                "c++",
                "-",
                "-o",
                str(exe),
            ]
            comp = subprocess.run(cxx, input=cpp_src, capture_output=True, text=True, timeout=30)
            self.assertEqual(comp.returncode, 0, f"C++ witness compilation failed:\n{comp.stderr}")

            # 16-row CCT table must pass 0-ULP bit-exact
            prod_run = subprocess.run([str(exe), "prod"], capture_output=True, text=True, timeout=20)
            self.assertEqual(prod_run.returncode, 0, f"CCT witness failed:\n{prod_run.stderr}")

            # Every adversarial mutant MUST fail with its specific diagnostic
            mutant_expectations = (
                ("mut_fixed", "FP16 state bytes"),
                ("mut_snap", "snapshot bytes"),
                ("mut_zstride", "FP32 output bits"),
            )
            for mode, expected_diag in mutant_expectations:
                with self.subTest(mutant=mode):
                    mrun = subprocess.run([str(exe), mode], capture_output=True, text=True, timeout=15)
                    self.assertEqual(mrun.returncode, 1, f"mutant {mode} was NOT caught! stderr={mrun.stderr}")
                    self.assertIn(expected_diag, mrun.stderr)

    # ------------------------------------------------------------------
    # R4: imma_u4_experts.hip dead-code purge (1-CTA compact kernel)
    # ------------------------------------------------------------------
    def test_r4_moe_compact_dead_code_removed(self):
        forbidden_tokens = (
            "HERD_MUSA_MOE_COMPACT",
            "imma_u4_compact_experts_kernel",
            "ImmaCompactTable",
            "ImmaCompactExpert",
            "imma_moe_compact_scratch",
            "imma_musa_moe_compact_enabled",
            "compact_tbl",
        )
        for tok in forbidden_tokens:
            with self.subTest(forbidden=tok):
                self.assertNotIn(
                    tok,
                    self.u4_clean,
                    f"falsified 1-CTA compact dead code `{tok}` still present in imma_u4_experts.hip",
                )

    # ------------------------------------------------------------------
    # R5: imma_launch_moe_dedup_rN clean launch set (R==2 helper split)
    # ------------------------------------------------------------------
    def test_r5_dedup_rn_launch_set_clean_and_r2_helper_preserved(self):
        dedup_rn = extract_function(self.u4_clean, "imma_launch_moe_dedup_rN", include_template=True)
        self.assertNotIn(
            "imma_u4_quant_h512_batch_kernel",
            dedup_rn,
            "imma_launch_moe_dedup_rN must NOT directly launch imma_u4_quant_h512_batch_kernel",
        )
        # Ensure R==2 prequant was factored into a standalone helper rather than deleted
        self.assertRegex(
            self.u4_clean,
            r"\bimma_musa_moe_down_prequant_r2_enabled\s*\(\s*\)",
            "R==2 opt-in prequant gate imma_musa_moe_down_prequant_r2_enabled() must remain intact",
        )
        candidates = []
        for m in re.finditer(
            r"static\s+inline\s+(?:void|bool)\s+(imma_[a-zA-Z0-9_]*prequant[a-zA-Z0-9_]*)\s*\(",
            self.u4_clean,
        ):
            name = m.group(1)
            if name.endswith("_enabled"):
                continue
            body = extract_function(self.u4_clean, name)
            if "imma_musa_moe_down_prequant_r2_enabled" in body and "imma_u4_quant_h512_batch_kernel" in body:
                candidates.append((name, body))
        self.assertTrue(
            candidates,
            "expected a standalone R==2 prequant helper calling imma_musa_moe_down_prequant_r2_enabled() "
            "and launching imma_u4_quant_h512_batch_kernel",
        )
        called_helpers = [name for name, _ in candidates if re.search(rf"\b{re.escape(name)}\s*\(", dedup_rn)]
        self.assertTrue(
            called_helpers,
            f"imma_launch_moe_dedup_rN must call standalone R==2 prequant helper (found {[n for n, _ in candidates]})",
        )

        # R>=4 prequant must remain inside imma_launch_moe_dedup_subr2_compute
        subr2 = extract_function(self.u4_clean, "imma_launch_moe_dedup_subr2_compute", include_template=True)
        self.assertIn("imma_u4_quant_h512_batch_kernel", subr2)
        self.assertIn("imma_musa_moe_down_prequant_enabled", subr2)

    # ------------------------------------------------------------------
    # R6: seams.cpp removes racy HERD_MUSA_CDM_G1_ASYNC_KEEP
    # ------------------------------------------------------------------
    def test_r6_seams_async_keep_removed_and_sync_unconditional(self):
        for tok in ("HERD_MUSA_CDM_G1_ASYNC_KEEP", "g1_async_keep"):
            self.assertNotIn(tok, self.seams_clean, f"racy `{tok}` must be removed from seams.cpp")

        keep_step = extract_function(self.seams_clean, "musa_sym_pp_keep_step")
        tail_idx = keep_step.rfind("cudaSetDevice(1);")
        self.assertGreater(tail_idx, 0, "musa_sym_pp_keep_step missing final cudaSetDevice(1)")
        tail = keep_step[tail_idx:]

        # Must unconditionally synchronize st1 on GPU1 before hold(home1), then st0 on GPU0 before hold(home0)
        self.assertNotRegex(
            tail,
            r"if\s*\([^)]*\)\s*(?:\(\s*void\s*\)\s*)?cudaStreamSynchronize\s*\(",
            "cudaStreamSynchronize in musa_sym_pp_keep_step tail must be unconditional",
        )
        m_sync1 = re.search(r"(?:^|[;\n])\s*(?:\(\s*void\s*\)\s*)?cudaStreamSynchronize\s*\(\s*st1\s*\)\s*;", tail)
        m_hold1 = re.search(r"e1->hold\s*\(\s*home1\s*\)\s*;", tail)
        m_dev0 = re.search(r"cudaSetDevice\s*\(\s*0\s*\)\s*;", tail)
        m_sync0 = re.search(r"(?:^|[;\n])\s*(?:\(\s*void\s*\)\s*)?cudaStreamSynchronize\s*\(\s*st0\s*\)\s*;", tail)
        m_hold0 = re.search(r"e0->hold\s*\(\s*home0\s*\)\s*;", tail)
        self.assertIsNotNone(m_sync1, "missing unconditional cudaStreamSynchronize(st1)")
        self.assertIsNotNone(m_hold1, "missing e1->hold(home1)")
        self.assertIsNotNone(m_dev0, "missing cudaSetDevice(0)")
        self.assertIsNotNone(m_sync0, "missing unconditional cudaStreamSynchronize(st0)")
        self.assertIsNotNone(m_hold0, "missing e0->hold(home0)")
        self.assertLess(m_sync1.start(), m_hold1.start(), "st1 sync must precede e1->hold(home1)")
        self.assertLess(m_hold1.start(), m_dev0.start(), "e1->hold(home1) must precede cudaSetDevice(0)")
        self.assertLess(m_dev0.start(), m_sync0.start(), "cudaSetDevice(0) must precede st0 sync")
        self.assertLess(m_sync0.start(), m_hold0.start(), "st0 sync must precede e0->hold(home0)")


if __name__ == "__main__":
    unittest.main()
