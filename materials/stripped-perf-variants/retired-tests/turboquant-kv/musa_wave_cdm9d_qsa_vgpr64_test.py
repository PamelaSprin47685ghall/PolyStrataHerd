#!/usr/bin/env python3
"""Adversarial TDD RED & CCT witness for Wave CDM-9D QSA 256T dual-group <=64 VGPR refactor.

Ordered requirements (precedence preserved; feasible CCT subsets drive the table):
  R1 [Switch opt-in default OFF & fail-closed strictness]:
     `ov_musa_qsa_256t_dual_enabled()` reads `HERD_MUSA_QSA_256T_DUAL`:
     unset or `"0"` -> `false` (128T default); `"1"` -> `true` (opt-in 256T dual); any other value
     (`""`, `"2"`, `"01"`, `"10"`, `"true"`, `"false"`, `" 1"`) MUST print a
     named diagnostic containing `HERD_MUSA_QSA_256T_DUAL` and `std::abort()`.
  R2 [256T dual-group architecture, launch gating & anti-regression laws]:
     - `ov_saw_skinny_seqs_256t_dual` uses `__launch_bounds__(256, 4)` and
       `ov_launch_saw_seqs` dispatches it with 256 threads when
       `ov_musa_qsa_256t_dual_enabled()` is true (keeping 128T fallback when off
       and preserving `ov_musa_qsa_cold_dp4a_enabled()`).
     - `ov_saw_regq_scan_256t_dual` splits 256T into `vg = tid >> 7` in {0, 1}
       and `t128 = tid & 127`:
         * Preserves logical `Tile = 32` and `SubTile = 8` (forbids old Wave P1
           `Tile = 8` 1-ULP softmax regression).
         * K-dot runs 2-key parallel across `vg` (`vg=0` even keys, `vg=1` odd
           keys) via fully unrolled `ov_saw_dot_s4_f4_half` / `ov_saw_dot_s4_f4`
           (forbids `#pragma unroll 1` 8-step scalar nibble loops).
         * Softmax maps 1 warp = 1 Q-head (`wave = tid >> 5`) with scalar
           `top` / `sum` (forbids `top[2]` / `sum[2]` arrays).
         * V-accum assigns `vg=0` -> heads 0..3 and `vg=1` -> heads 4..7 using
           `float acc[4][2]` and `ov_saw_accum_v4_4h` (forbids `acc[8][2]`).
         * Zero resident `float4 qr[4]`, zero global atomics, zero
           `__shfl_down_sync`, and compiler-verified raw `__shared__` <= 2500 B.
     - If optional `ov_saw_regq_hottail_scan_256t_dual` is present, enforces
       matching hot-tail invariants (`Tile = 16`, `HotTile = 4`, `SubTile = 8`,
       `acc[4][2]`, `ov_saw_accum_v4_4h`, no scalar loops/atomics/`qr[4]`,
       raw `__shared__` <= 2500 B).
  R3 [Host C++ 256-lane CTA 0-ULP bit-exactness & 1x KV bandwidth witness]:
     Live-extracted `ov_saw_regq_scan_256t_dual` runs on a 256-lane ucontext CTA
     simulator (reverse-warp scheduling + divergent barrier/shuffle trapping +
     KV read-count tracking) and matches BOTH the independent mathematical oracle
     and live 128T `ov_saw_regq_scan<false, false>` bit-for-bit across the CCT
     matrix: `n` in {0, 1, 7, 8, 15, 16, 31, 32, 33, 64, 129} x `splits` in
     {1, 2, 4} x `Selected = false` x patterns {ordinary, all_neginf,
     single_finite, increasing, dot_carry, cold_scale} x `kh` in {0, 1} x
     `main_heads` in {16, 12}, with strictly 1x K/V loads per visible key and
     untouched guard canaries.
  R4 [Adversarial counterexample mutants]:
     Injecting targeted single-fault mutations into live-extracted
     `ov_saw_regq_scan_256t_dual` (`mut_vg1_even_key`, `mut_vaccum_head_alias`,
     `mut_tile_shrink_8`) MUST cause the CTA witness to fail loudly.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/turboquant-kv/tests/musa_wave_cdm9d_qsa_vgpr64_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

SCAN_128 = "ov_saw_regq_scan"
SCAN_256_DUAL = "ov_saw_regq_scan_256t_dual"
SEQS_256_DUAL = "ov_saw_skinny_seqs_256t_dual"
HOTTAIL_256_DUAL = "ov_saw_regq_hottail_scan_256t_dual"
SWITCH_FN = "ov_musa_qsa_256t_dual_enabled"
SWITCH_ENV = "HERD_MUSA_QSA_256T_DUAL"


def strip_cpp_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def extract_function(src: str, name: str, *, include_template: bool = True) -> str | None:
    """Extract full C++/HIP function definition (with optional leading template<...>)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_on_line = src[line_start:m.start()].strip()
        if prefix_on_line.endswith((".", "->", "::", "return", "=", "(", ",")):
            continue
        pdepth = 1
        i = m.end()
        while i < len(src) and pdepth > 0:
            if src[i] == "(":
                pdepth += 1
            elif src[i] == ")":
                pdepth -= 1
            i += 1
        if pdepth != 0:
            continue
        next_semi = src.find(";", i)
        next_brace = src.find("{", i)
        if next_brace < 0 or (next_semi >= 0 and next_semi < next_brace):
            continue
        between = src[i:next_brace].strip()
        if between and not re.fullmatch(r"(?:const|noexcept|override|final|\s)+", between):
            continue
        depth = 0
        in_str = in_chr = esc = False
        end_idx = -1
        for j in range(next_brace, len(src)):
            ch = src[j]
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
                    end_idx = j + 1
                    break
        if end_idx < 0:
            continue
        start = line_start
        while start > 0:
            prev_nl = src.rfind("\n", 0, start - 1)
            prev_line = src[prev_nl + 1:start].strip()
            if not prev_line:
                break
            if prev_line.startswith(("#", "}", ";")):
                break
            if include_template and prev_line.startswith("template"):
                start = prev_nl + 1
                break
            if re.match(
                r"^(?:__global__|__device__|__host__|__forceinline__|__launch_bounds__|static|inline|void|bool|int|float|uint\d+_t|int\d+_t|template)",
                prev_line,
            ):
                start = prev_nl + 1
                continue
            break
        return src[start:end_idx]
    return None


def sanitize_for_host_cpp(code: str) -> str:
    """Adapt mtgpu-only inline asm constraints / decorators for host g++ simulation."""
    code = re.sub(r'"\+R"', '"+r"', code)
    code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    return code


def extract_shared_sizeof_cpp(fn_body: str) -> str:
    """Extract constexpr ints and __shared__ declarations so g++ computes exact raw SMEM bytes."""
    inner = fn_body[fn_body.index("{") + 1:fn_body.rindex("}")]
    decls: list[str] = []
    names: list[str] = []
    for m in re.finditer(
        r"(?:(?:static\s+)?constexpr\s+(?:int|unsigned|size_t)\s+[A-Za-z_]\w*\s*=\s*[^;]+;"
        r"|(?:static\s+)?const\s+(?:int|unsigned|size_t)\s+[A-Za-z_]\w*\s*=\s*[0-9uUlL\s+\-*/()]+;)",
        inner,
    ):
        decls.append(m.group(0))
    idx = 0
    while True:
        pos = inner.find("__shared__", idx)
        if pos < 0:
            break
        stmt_start = pos
        line_start = inner.rfind("\n", 0, pos) + 1
        prefix = inner[line_start:pos]
        if "alignas" in prefix:
            stmt_start = line_start + prefix.index("alignas")
        depth = 0
        j = pos
        while j < len(inner):
            ch = inner[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                stmt = inner[stmt_start:j + 1]
                stmt_host = re.sub(r"\b__shared__\b", "", stmt).strip()
                decls.append(stmt_host)
                tail = stmt_host[stmt_host.rfind("}") + 1:] if "}" in stmt_host else stmt_host
                # Handle comma-separated declarators (e.g. `float a[8], b[8];`) cleanly.
                body_no_semi = tail.rstrip(";").strip()
                if "}" in stmt_host:
                    declarators = [p.strip() for p in body_no_semi.split(",") if p.strip()]
                else:
                    # Strip leading alignas(...) and type qualifiers/specifier.
                    stripped = re.sub(r"^alignas\s*\([^)]*\)\s*", "", body_no_semi)
                    stripped = re.sub(r"^(?:const\s+|volatile\s+|unsigned\s+|signed\s+|long\s+|short\s+)*[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*\s+", "", stripped)
                    declarators = [p.strip() for p in stripped.split(",") if p.strip()]
                for decl in declarators:
                    nm = re.match(r"^\*?\s*([A-Za-z_]\w*)", decl)
                    if nm:
                        names.append(nm.group(1))
                idx = j + 1
                break
            j += 1
        else:
            break
    if not names:
        raise AssertionError("No __shared__ declarations found in target kernel")
    sum_expr = " + ".join(f"sizeof({n})" for n in names)
    return (
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        "struct alignas(16) uint4 { uint32_t x, y, z, w; };\n"
        "struct alignas(8) uint2 { uint32_t x, y; };\n"
        "struct alignas(16) float4 { float x, y, z, w; };\n"
        "struct alignas(8) float2 { float x, y; };\n"
        "int main() {\n"
        + "\n".join(f"    {d}" for d in decls)
        + f"\n    std::printf(\"%zu\\n\", size_t({sum_expr}));\n"
        "    return 0;\n}\n"
    )


def dual_call_syntax(fn_code: str) -> str:
    """Return call expression name (with `<false>` if template param lacks default)."""
    head = fn_code[:fn_code.index("{")]
    m = re.search(r"template\s*<([^>]+)>", head)
    if not m:
        return SCAN_256_DUAL
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    if all("=" in p for p in params):
        return SCAN_256_DUAL
    args = ["false" if "bool" in p else "0" for p in params]
    return f"{SCAN_256_DUAL}<{', '.join(args)}>"


SWITCH_PROBE_CPP = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>

@SWITCH_FN@

int main() {
    const bool enabled = ov_musa_qsa_256t_dual_enabled();
    std::printf("%d\n", enabled ? 1 : 0);
    return 0;
}
'''


# ---------------------------------------------------------------------------
# Self-contained 128/256-lane ucontext CTA simulator & CCT witness harness.
#   - Reverse-warp scheduling catches missing __syncthreads() WAR/RAW hazards.
#   - Tracks per-lane barrier line & warp shuffle width/offset divergence.
#   - Counts K/V global reads to enforce strictly 1x KV traffic.
#   - Compares bit-for-bit against independent math oracle AND live 128T scan.
# ---------------------------------------------------------------------------
CTA_HARNESS_CPP = r'''
#define __MUSA_BUILD__ 1
#include <algorithm>
#include <array>
#include <climits>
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
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
using std::max;
using std::min;

struct Index { int x, y, z; } threadIdx{}, blockIdx{};
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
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

static inline float2 make_float2(float a, float b) { return {a, b}; }
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
static inline uint32_t fbits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }

using __half = uint16_t;
static inline __half __ushort_as_half(uint16_t x) { return x; }
static inline uint16_t __half_as_ushort(__half x) { return x; }
static inline float __half2float(__half v) {
    _Float16 h;
    std::memcpy(&h, &v, sizeof(h));
    return float(h);
}
static inline __half __float2half_rn(float x) {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}
static inline int __float2int_rn(float v) { return int(std::nearbyint(v)); }
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t sum) {
    for (int i = 0; i < 32; i += 8) sum += ((a >> i) & 255u) * ((b >> i) & 255u);
    return sum;
}
static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

constexpr int kWarpSize = 32;
constexpr int kRecord = 258;

enum class LanePhase { ready, barrier, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    LanePhase phase = LanePhase::ready;
    uint32_t sent = 0, recv = 0;
    int key = 0;
    int width = 32;
};
struct Cta {
    std::vector<Lane> lanes;
    ucontext_t host{};
    void (*step)() = nullptr;
    std::exception_ptr error;
};
static Cta* g_cta = nullptr;

static void suspend(LanePhase p, int key, int width = 32) {
    auto& l = g_cta->lanes[size_t(threadIdx.x)];
    l.phase = p;
    l.key = key;
    l.width = width;
    require(swapcontext(&l.ctx, &g_cta->host) == 0, "cannot suspend lane");
}
#define __syncthreads() suspend(LanePhase::barrier, __LINE__)

template <class T>
static inline T shfl_xor_impl(T value, int off, int width) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    require((width == 16 || width == 32) && off > 0 && off < width, "invalid shfl_xor width/offset");
    auto& l = g_cta->lanes[size_t(threadIdx.x)];
    std::memcpy(&l.sent, &value, sizeof(value));
    suspend(LanePhase::shuffle, off, width);
    std::memcpy(&value, &l.recv, sizeof(value));
    return value;
}

template <class T>
static inline T __shfl_xor(T value, int off, int width = 32) {
    return shfl_xor_impl(value, off, width);
}

template <class T>
static inline T __shfl_xor_sync(uint32_t mask, T value, int off, int width = 32) {
    require(mask == 0xffffffffu, "non-full shuffle mask");
    return shfl_xor_impl(value, off, width);
}

static void lane_entry() {
    try { g_cta->step(); } catch (...) { g_cta->error = std::current_exception(); }
    g_cta->lanes[size_t(threadIdx.x)].phase = LanePhase::done;
}

static void execute_cta(int n_threads, void (*step)()) {
    g_cta->lanes.resize(size_t(n_threads));
    g_cta->step = step;
    g_cta->error = {};
    for (auto& l : g_cta->lanes) {
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.phase = LanePhase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &g_cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }
    for (;;) {
        bool progressed = false;
        // Reverse warp order maximizes WAR/RAW barrier hazard exposure.
        for (int base = n_threads - kWarpSize; base >= 0 && !progressed; base -= kWarpSize) {
            auto* w = g_cta->lanes.data() + base;
            for (int l = 0; l < kWarpSize; ++l) {
                if (w[l].phase != LanePhase::ready) continue;
                threadIdx.x = base + l;
                require(swapcontext(&g_cta->host, &w[l].ctx) == 0, "resume lane failed");
                if (g_cta->error) std::rethrow_exception(g_cta->error);
                progressed = true;
            }
            if (w[0].phase != LanePhase::shuffle) continue;
            const int off = w[0].key;
            const int width = w[0].width;
            for (int l = 0; l < kWarpSize; ++l) {
                require(w[l].phase == LanePhase::shuffle && w[l].key == off && w[l].width == width,
                        "divergent warp shuffle");
                const int peer = (l & ~(width - 1)) | ((l & (width - 1)) ^ off);
                w[l].recv = w[peer].sent;
            }
            for (int l = 0; l < kWarpSize; ++l) w[l].phase = LanePhase::ready;
            progressed = true;
        }
        if (progressed) continue;
        auto& lanes = g_cta->lanes;
        if (std::all_of(lanes.begin(), lanes.end(), [](const Lane& l) { return l.phase == LanePhase::done; })) {
            return;
        }
        const int bar = lanes[0].key;
        for (const auto& l : lanes) {
            require(l.phase == LanePhase::barrier && l.key == bar, "divergent CTA barrier");
        }
        for (auto& l : lanes) l.phase = LanePhase::ready;
    }
}

struct ReadBank {
    uintptr_t base;
    size_t elem_bytes;
    std::vector<int> counts;
    template <class T> explicit ReadBank(const std::vector<T>& vec)
        : base(reinterpret_cast<uintptr_t>(vec.data())), elem_bytes(sizeof(T)), counts(vec.size(), 0) {}
    void mark(uintptr_t addr, size_t w) {
        if (addr < base || addr - base >= counts.size() * elem_bytes) return;
        require(w == elem_bytes && (addr - base) % elem_bytes == 0, "misaligned KV read");
        ++counts[(addr - base) / elem_bytes];
    }
};
static std::vector<ReadBank> g_banks;
static void record_u4(const uint4* src) {
    for (auto& b : g_banks) b.mark(reinterpret_cast<uintptr_t>(src), sizeof(*src));
}

// Live extracted helpers & production scan(s)
@HELPERS@
@LIVE_SCAN_128@
@LIVE_SCAN_256_DUAL@

// ---------------------------------------------------------------------------
// Independent mathematical oracle mirroring Tile=32, 16-lane K-dot butterfly,
// 32-lane online softmax butterfly, and per-element V accumulation.
// ---------------------------------------------------------------------------
constexpr int kKvHeads = 2;
constexpr int kHeads = kKvHeads * 8;
constexpr int kDim = 256;
constexpr float kGuard = -99123.5f;

enum class Pattern { Ordinary, AllNegInf, SingleFinite, Increasing, DotCarry, ColdScale };

static uint32_t rng_hash(int bank, int r, int h, int d) {
    uint32_t x = unsigned(bank + 1) * 0x9e3779b1u ^ unsigned(r + 7) * 0x85ebca77u ^
                 unsigned(h + 13) * 0xc2b2ae3du ^ unsigned(d + 29) * 0x27d4eb2fu;
    x ^= x >> 15;
    x *= 0x7fd1e99du;
    return x ^ (x >> 13);
}

static int gen_nib(int bank, int r, int kh, int d, Pattern pat) {
    if (bank == 0) {
        if (pat == Pattern::AllNegInf || pat == Pattern::SingleFinite) return 1;
        if (pat == Pattern::DotCarry) return (d == 0 || d == 8 || d == 9) ? 1 : 0;
        if (pat == Pattern::ColdScale) return (d % 16 == 0) ? 1 : 0;
        if (pat == Pattern::Increasing) return (d < 16) ? 1 : 0;
    }
    return int(rng_hash(bank, r, kh, d) % 15u) - 7;
}

static uint16_t gen_scale_bits(int bank, int r, int kh, int half, Pattern pat, int n) {
    if (bank == 0) {
        if (pat == Pattern::AllNegInf) return 0xfc00u; // -INF in FP16
        if (pat == Pattern::SingleFinite) {
            const int target = (n > 33) ? 33 : (n > 1 ? 1 : 0);
            return (r == target) ? 0x3800u : 0xfc00u; // 0.5 vs -INF
        }
        if (pat == Pattern::DotCarry) return 0x3c00u; // 1.0
        if (pat == Pattern::ColdScale) return half == 0 ? 0x21d7u : 0x23a1u;
        if (pat == Pattern::Increasing) {
            const float v = 0.05f + 0.015f * float(r);
            return __float2half_rn(v);
        }
    }
    return uint16_t(0x2000u + (rng_hash(bank + 3, r, kh, half) % 0x1600u));
}

struct SawKvData {
    std::vector<uint4> kc, vc;
    std::vector<uint16_t> ks, vs;
    int n_rows = 0;

    SawKvData(int n, Pattern pat) : n_rows(std::max(1, n)) {
        const int rows = n_rows;
        kc.assign(size_t(rows) * kKvHeads * 8u, make_uint4(0, 0, 0, 0));
        vc.assign(size_t(rows) * kKvHeads * 8u, make_uint4(0, 0, 0, 0));
        ks.assign(size_t(rows) * kKvHeads * 2u, 0u);
        vs.assign(size_t(rows) * kKvHeads * 2u, 0u);
        auto* k_bytes = reinterpret_cast<uint8_t*>(kc.data());
        auto* v_bytes = reinterpret_cast<uint8_t*>(vc.data());
        for (int r = 0; r < rows; ++r) {
            for (int kh = 0; kh < kKvHeads; ++kh) {
                const size_t row_off = (size_t(r) * kKvHeads + size_t(kh)) * 128u;
                for (int d = 0; d < kDim; d += 2) {
                    const uint8_t klo = uint8_t(gen_nib(0, r, kh, d, pat) & 0xf);
                    const uint8_t khi = uint8_t(gen_nib(0, r, kh, d + 1, pat) & 0xf);
                    k_bytes[row_off + size_t(d >> 1)] = uint8_t(klo | (khi << 4));
                    const uint8_t vlo = uint8_t(gen_nib(1, r, kh, d, pat) & 0xf);
                    const uint8_t vhi = uint8_t(gen_nib(1, r, kh, d + 1, pat) & 0xf);
                    v_bytes[row_off + size_t(d >> 1)] = uint8_t(vlo | (vhi << 4));
                }
                for (int hf = 0; hf < 2; ++hf) {
                    ks[(size_t(r) * kKvHeads + size_t(kh)) * 2u + size_t(hf)] =
                        gen_scale_bits(0, r, kh, hf, pat, n);
                    vs[(size_t(r) * kKvHeads + size_t(kh)) * 2u + size_t(hf)] =
                        gen_scale_bits(1, r, kh, hf, pat, n);
                }
            }
        }
    }
};

static std::vector<float> gen_query(Pattern pat) {
    std::vector<float> q(kHeads * kDim, 0.0f);
    for (int h = 0; h < kHeads; ++h) {
        for (int d = 0; d < kDim; ++d) {
            if (pat == Pattern::AllNegInf || pat == Pattern::SingleFinite) {
                // Strictly positive per-head distinct weights so dot * (-inf) == -INF (no NaN)
                q[size_t(h) * kDim + size_t(d)] = 0.25f + 0.07f * float(h) + 0.001f * float(d);
            } else if (pat == Pattern::DotCarry) {
                q[size_t(h) * kDim + size_t(d)] = 0.0f;
                if (d == 0) q[size_t(h) * kDim + size_t(d)] = float(1 << 24) * (1.0f + 0.25f * float(h & 3));
                if (d == 8) q[size_t(h) * kDim + size_t(d)] = -float(1 << 24) * (1.0f + 0.25f * float(h & 3));
                if (d == 9) q[size_t(h) * kDim + size_t(d)] = 16.0f + float(h);
            } else if (pat == Pattern::ColdScale) {
                q[size_t(h) * kDim + size_t(d)] = 0.0f;
                if (d == 0)   q[size_t(h) * kDim + size_t(d)] = 1.5f + 0.31f * float(h);
                if (d == 128) q[size_t(h) * kDim + size_t(d)] = 2.75f - 0.19f * float(h);
            } else if (pat == Pattern::Increasing) {
                q[size_t(h) * kDim + size_t(d)] = (d < 16) ? (0.4f + 0.13f * float(h)) : 0.0f;
            } else {
                const int v = int(rng_hash(7, 0, h, d) % 257u) - 128;
                q[size_t(h) * kDim + size_t(d)] = float(v) * (0.0041f + 0.0009f * float(h));
            }
        }
    }
    return q;
}

static void math_oracle_tile32(
    const std::vector<float>& q, const SawKvData& kv,
    int kh, int n, int split, int splits, float scale,
    int stride, int main_heads,
    std::vector<float>& rec_main, std::vector<float>& rec_tail) {
    constexpr int Tile = 32;
    const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
    const int begin = int(int64_t(tiles) * split / splits) * Tile;
    const int end = std::min(n, int(int64_t(tiles) * (split + 1) / splits) * Tile);
    const auto* kc_u32 = reinterpret_cast<const uint32_t*>(kv.kc.data());
    const auto* vc_u32 = reinterpret_cast<const uint32_t*>(kv.vc.data());

    for (int hh = 0; hh < 8; ++hh) {
        const int head = kh * 8 + hh;
        const float* qh = q.data() + size_t(head) * kDim;
        float top = -INFINITY, sum = 0.0f;
        std::array<float, kDim> acc{};
        for (int base = begin; base < end; base += Tile) {
            const int count = std::min(Tile, end - base);
            std::array<float, 32> dots;
            dots.fill(-INFINITY);
            for (int i = 0; i < count; ++i) {
                const int row = base + i;
                const size_t kbase = (size_t(row) * kKvHeads + size_t(kh)) * 32u;
                const uint16_t* ksp = kv.ks.data() + (size_t(row) * kKvHeads + size_t(kh)) * 2u;
                const float ks0 = __half2float(ksp[0]);
                const float ks1 = __half2float(ksp[1]);
                std::array<float, 16> lane_d{};
                for (int l16 = 0; l16 < 16; ++l16) {
                    const uint32_t w0 = kc_u32[kbase + size_t(l16 * 2)];
                    const uint32_t w1 = kc_u32[kbase + size_t(l16 * 2 + 1)];
                    const int base_d = l16 * 16;
                    float d = 0.0f;
                    for (int b = 0; b < 8; ++b)
                        d = fmaf(float(ov_s4_unpack_nib(w0 >> (4 * b))), qh[base_d + b] * scale, d);
                    for (int b = 0; b < 8; ++b)
                        d = fmaf(float(ov_s4_unpack_nib(w1 >> (4 * b))), qh[base_d + 8 + b] * scale, d);
                    lane_d[size_t(l16)] = d * ((l16 >= 8) ? ks1 : ks0);
                }
                for (int off = 8; off > 0; off >>= 1) {
                    std::array<float, 16> nxt{};
                    for (int l = 0; l < 16; ++l) nxt[size_t(l)] = lane_d[size_t(l)] + lane_d[size_t(l ^ off)];
                    lane_d = nxt;
                }
                dots[size_t(i)] = lane_d[0];
            }
            std::array<float, 32> pk{};
            for (int l = 0; l < 32; ++l) pk[size_t(l)] = fmaxf(top, dots[size_t(l)]);
            for (int off = 16; off > 0; off >>= 1) {
                std::array<float, 32> nxt{};
                for (int l = 0; l < 32; ++l) nxt[size_t(l)] = fmaxf(pk[size_t(l)], pk[size_t(l ^ off)]);
                pk = nxt;
            }
            const float peak = pk[0];
            const float factor = (peak == -INFINITY) ? 1.0f : expf(top - peak);
            std::array<float, 32> zs{};
            for (int l = 0; l < 32; ++l) zs[size_t(l)] = (peak == -INFINITY) ? 0.0f : expf(dots[size_t(l)] - peak);
            auto zred = zs;
            for (int off = 16; off > 0; off >>= 1) {
                std::array<float, 32> nxt{};
                for (int l = 0; l < 32; ++l) nxt[size_t(l)] = zred[size_t(l)] + zred[size_t(l ^ off)];
                zred = nxt;
            }
            sum = fmaf(sum, factor, zred[0]);
            top = peak;
            if (factor != 1.0f) {
                for (int d = 0; d < kDim; ++d) acc[size_t(d)] *= factor;
            }
            for (int i = 0; i < count; ++i) {
                const int row = base + i;
                const size_t vbase = (size_t(row) * kKvHeads + size_t(kh)) * 32u;
                const uint16_t* vsp = kv.vs.data() + (size_t(row) * kKvHeads + size_t(kh)) * 2u;
                const float vs0 = __half2float(vsp[0]);
                const float vs1 = __half2float(vsp[1]);
                const float w = zs[size_t(i)];
                for (int d128 = 0; d128 < 128; ++d128) {
                    const uint32_t word = vc_u32[vbase + size_t(d128 >> 2)];
                    const unsigned byte = word >> ((d128 & 3) * 8);
                    const float norm = (d128 >= 64) ? vs1 : vs0;
                    const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                    const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                    acc[size_t(d128 * 2)]     = fmaf(w, lo, acc[size_t(d128 * 2)]);
                    acc[size_t(d128 * 2 + 1)] = fmaf(w, hi, acc[size_t(d128 * 2 + 1)]);
                }
            }
        }
        float* dst = (head < main_heads)
            ? (rec_main.data() + size_t(head) * size_t(stride) + size_t(split) * kRecord)
            : (rec_tail.data() + size_t(head - main_heads) * size_t(stride) + size_t(split) * kRecord);
        dst[0] = top;
        dst[1] = sum;
        for (int d = 0; d < kDim; ++d) dst[2 + d] = acc[size_t(d)];
    }
}

struct LaunchArgs {
    const float* q;
    const SawKvData* kv;
    float* rec_main;
    float* rec_tail;
    int kh;
    int n;
    int splits;
    int split;
    int stride;
    int main_heads;
    float scale;
};
static const LaunchArgs* g_args = nullptr;

static void run_live_128() {
    const auto& a = *g_args;
    ov_saw_regq_scan<false, false>(
        a.q,
        reinterpret_cast<const uint8_t*>(a.kv->kc.data()), a.kv->ks.data(),
        reinterpret_cast<const uint8_t*>(a.kv->vc.data()), a.kv->vs.data(),
        a.rec_main, kKvHeads, int64_t(a.n), a.n, 0, a.scale,
        a.splits, a.stride, a.kh, a.split, a.rec_tail, a.main_heads);
}

#if RUN_256_DUAL
static void run_live_256_dual() {
    const auto& a = *g_args;
    @DUAL_CALL@(
        a.q,
        reinterpret_cast<const uint8_t*>(a.kv->kc.data()), a.kv->ks.data(),
        reinterpret_cast<const uint8_t*>(a.kv->vc.data()), a.kv->vs.data(),
        a.rec_main, kKvHeads, int64_t(a.n), a.n, 0, a.scale,
        a.splits, a.stride, a.kh, a.split, a.rec_tail, a.main_heads);
}
#endif

struct CctRow {
    const char* name;
    int n;
    int splits;
    int kh;
    int main_heads;
    Pattern pat;
};

static const CctRow kCctTable[] = {
    {"n0_empty_s1",          0, 1, 0, 16, Pattern::Ordinary},
    {"n0_empty_s2",          0, 2, 1, 16, Pattern::Ordinary},
    {"n1_odd_s1",            1, 1, 0, 16, Pattern::Ordinary},
    {"n1_odd_s4_empty_tail", 1, 4, 1, 12, Pattern::Ordinary},
    {"n7_odd_subtile",       7, 1, 0, 16, Pattern::Ordinary},
    {"n8_exact_subtile",     8, 1, 1, 16, Pattern::Increasing},
    {"n15_odd_s2",          15, 2, 0, 16, Pattern::Ordinary},
    {"n16_half_tile_s2",    16, 2, 1, 12, Pattern::AllNegInf},
    {"n31_odd_tile_s1",     31, 1, 0, 16, Pattern::SingleFinite},
    {"n32_exact_tile_s1",   32, 1, 1, 16, Pattern::DotCarry},
    {"n32_cold_scale_s2",   32, 2, 0, 16, Pattern::ColdScale},
    {"n33_straddle_odd_s2", 33, 2, 1, 12, Pattern::Increasing},
    {"n64_two_tiles_s2",    64, 2, 0, 16, Pattern::Ordinary},
    {"n64_all_neginf_s4",   64, 4, 1, 16, Pattern::AllNegInf},
    {"n64_single_fin_s2",   64, 2, 0, 12, Pattern::SingleFinite},
    {"n129_multi_odd_s1",  129, 1, 0, 16, Pattern::Increasing},
    {"n129_multi_odd_s2",  129, 2, 1, 12, Pattern::Ordinary},
    {"n129_multi_odd_s4",  129, 4, 0, 16, Pattern::Ordinary},
};

static void check_1x_kv_reads(const CctRow& row, int split) {
    constexpr int Tile = 32;
    const int tiles = row.n > 0 ? (row.n - 1) / Tile + 1 : 0;
    const int begin = int(int64_t(tiles) * split / row.splits) * Tile;
    const int end = std::min(row.n, int(int64_t(tiles) * (split + 1) / row.splits) * Tile);
    for (int bank_i = 0; bank_i < 2; ++bank_i) {
        const auto& cnts = g_banks[size_t(bank_i)].counts;
        for (int r = 0; r < std::max(1, row.n); ++r) {
            for (int kh = 0; kh < kKvHeads; ++kh) {
                const int expected = (kh == row.kh && r >= begin && r < end) ? 1 : 0;
                for (int u = 0; u < 8; ++u) {
                    const size_t idx = (size_t(r) * kKvHeads + size_t(kh)) * 8u + size_t(u);
                    if (cnts[idx] != expected) {
                        char buf[256];
                        std::snprintf(buf, sizeof(buf),
                                      "%s split=%d/%d bank=%d r=%d kh=%d u=%d: KV reads=%d expected=%d",
                                      row.name, split, row.splits, bank_i, r, kh, u, cnts[idx], expected);
                        throw std::runtime_error(buf);
                    }
                }
            }
        }
    }
}

static void compare_records(const char* label, const CctRow& row, int split, int stride,
                            const std::vector<float>& ref_m, const std::vector<float>& ref_t,
                            const std::vector<float>& got_m, const std::vector<float>& got_t) {
    constexpr int Tile = 32;
    const int tiles = row.n > 0 ? (row.n - 1) / Tile + 1 : 0;
    const int begin = int(int64_t(tiles) * split / row.splits) * Tile;
    const int end = std::min(row.n, int(int64_t(tiles) * (split + 1) / row.splits) * Tile);
    const bool empty_split = (begin >= end);
    const int tail_heads = kHeads - row.main_heads;

    for (int hh = 0; hh < 8; ++hh) {
        const int head = row.kh * 8 + hh;
        const float* rp = (head < row.main_heads)
            ? (ref_m.data() + size_t(head) * size_t(stride) + size_t(split) * kRecord)
            : (ref_t.data() + size_t(head - row.main_heads) * size_t(stride) + size_t(split) * kRecord);
        const float* gp = (head < row.main_heads)
            ? (got_m.data() + size_t(head) * size_t(stride) + size_t(split) * kRecord)
            : (got_t.data() + size_t(head - row.main_heads) * size_t(stride) + size_t(split) * kRecord);
        const int lim = empty_split ? 2 : kRecord;
        for (int k = 0; k < lim; ++k) {
            if (fbits(rp[k]) != fbits(gp[k])) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "[%s] %s split=%d/%d hh=%d slot=%d ref=%.9g(0x%08x) got=%.9g(0x%08x)",
                              label, row.name, split, row.splits, hh, k, rp[k], fbits(rp[k]), gp[k], fbits(gp[k]));
                throw std::runtime_error(buf);
            }
        }
    }
    for (int head = 0; head < kHeads; ++head) {
        const bool active_head = (head / 8 == row.kh);
        for (int s = 0; s < row.splits; ++s) {
            if (active_head && s == split) continue;
            const float* gp = (head < row.main_heads)
                ? (got_m.data() + size_t(head) * size_t(stride) + size_t(s) * kRecord)
                : (got_t.data() + size_t(head - row.main_heads) * size_t(stride) + size_t(s) * kRecord);
            for (int k = 0; k < kRecord; ++k) {
                if (fbits(gp[k]) != fbits(kGuard)) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "[%s] %s CANARY CLOBBER head=%d s=%d k=%d got=%.9g",
                                  label, row.name, head, s, k, gp[k]);
                    throw std::runtime_error(buf);
                }
            }
        }
    }
    for (int p = 0; p < 16; ++p) {
        require(fbits(got_m[size_t(row.main_heads) * size_t(stride) + size_t(p)]) == fbits(kGuard),
                "main buffer tail canary clobbered");
        if (tail_heads > 0) {
            require(fbits(got_t[size_t(tail_heads) * size_t(stride) + size_t(p)]) == fbits(kGuard),
                    "tail buffer tail canary clobbered");
        }
    }
}

int main(int argc, char** argv) {
    try {
        const std::string mode = (argc > 1) ? argv[1] : "meta128";
        auto ctx = std::make_unique<Cta>();
        g_cta = ctx.get();
        const float scale = 0.0625f;
        int checked = 0;
        for (const auto& row : kCctTable) {
            const SawKvData kv(row.n, row.pat);
            const auto q = gen_query(row.pat);
            const int stride = row.splits * kRecord;
            const int tail_heads = kHeads - row.main_heads;
            const size_t main_sz = size_t(row.main_heads) * size_t(stride) + 16u;
            const size_t tail_sz = size_t(std::max(1, tail_heads)) * size_t(stride) + 16u;

            for (int split = 0; split < row.splits; ++split) {
                std::vector<float> ref_m(main_sz, kGuard), ref_t(tail_sz, kGuard);
                math_oracle_tile32(q, kv, row.kh, row.n, split, row.splits, scale,
                                   stride, row.main_heads, ref_m, ref_t);

                std::vector<float> got128_m(main_sz, kGuard), got128_t(tail_sz, kGuard);
                LaunchArgs a128{q.data(), &kv, got128_m.data(), tail_heads ? got128_t.data() : nullptr,
                                row.kh, row.n, row.splits, split, stride, row.main_heads, scale};
                g_args = &a128;
                g_banks.clear();
                g_banks.emplace_back(kv.kc);
                g_banks.emplace_back(kv.vc);
                execute_cta(128, run_live_128);
                check_1x_kv_reads(row, split);
                compare_records("oracle_vs_128t", row, split, stride, ref_m, ref_t, got128_m, got128_t);

#if RUN_256_DUAL
                if (mode == "dual256") {
                    std::vector<float> got256_m(main_sz, kGuard), got256_t(tail_sz, kGuard);
                    LaunchArgs a256{q.data(), &kv, got256_m.data(), tail_heads ? got256_t.data() : nullptr,
                                    row.kh, row.n, row.splits, split, stride, row.main_heads, scale};
                    g_args = &a256;
                    g_banks.clear();
                    g_banks.emplace_back(kv.kc);
                    g_banks.emplace_back(kv.vc);
                    execute_cta(256, run_live_256_dual);
                    check_1x_kv_reads(row, split);
                    compare_records("oracle_vs_256t_dual", row, split, stride, ref_m, ref_t, got256_m, got256_t);
                    compare_records("128t_vs_256t_dual", row, split, stride, got128_m, got128_t, got256_m, got256_t);
                }
#endif
                ++checked;
            }
        }
        std::printf("QSA_CCT_OK mode=%s checked=%d\n", mode.c_str(), checked);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "QSA_CCT_FAIL: %s\n", e.what());
        return 1;
    }
}
'''


class WaveCdm9dQsaVgpr64Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SRC.read_text(encoding="utf-8")
        cls.src = strip_cpp_comments(cls.raw_src)
        cls.switch_fn = extract_function(cls.src, SWITCH_FN, include_template=False)
        cls.scan_128 = extract_function(cls.src, SCAN_128)
        cls.scan_256_dual = extract_function(cls.src, SCAN_256_DUAL)
        cls.seqs_256_dual = extract_function(cls.src, SEQS_256_DUAL)
        cls.hottail_256_dual = extract_function(cls.src, HOTTAIL_256_DUAL)
        cls.launch_seqs = extract_function(cls.src, "ov_launch_saw_seqs")

        needed_helpers = (
            "ov_s4_unpack_nib",
            "ov_visible",
            "ov_saw_dot_s4_f4_half",
            "ov_saw_dot_s4_f4",
            "ov_saw_accum_v4_f4",
            "ov_saw_accum_v8_f4",
            "ov_saw_accum_hot_v8_f4",
            "ov_saw_accum_v4_4h",
            "ov_saw_split_range",
        )
        helpers: list[str] = []
        for nm in needed_helpers:
            fn = extract_function(cls.src, nm)
            if fn:
                helpers.append(sanitize_for_host_cpp(fn))
        cls.helpers_cpp = "\n".join(helpers)

    def _compile_and_run_cta(
        self,
        *,
        mode: str,
        scan_256_code: str | None = None,
        expect_rc: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        self.assertIsNotNone(self.scan_128, "Live 128T ov_saw_regq_scan missing")
        scan_128_host = sanitize_for_host_cpp(self.scan_128)
        dp4a_stubs = (
            "struct OvSawQ16 {};\n"
            "static inline OvSawQ16 ov_saw_quant_q128_u16_pair(const float4*, float) { return {}; }\n"
            "static inline uint32_t ov_saw_xor_and_sum_u4(uint4&) { return 0u; }\n"
            "static inline float ov_saw_dot_u4_dp4a_half(uint32_t, uint32_t, const OvSawQ16&, uint32_t, float) { return 0.f; }\n"
        )
        run_256 = 1 if scan_256_code is not None else 0
        call_expr = dual_call_syntax(scan_256_code) if scan_256_code is not None else SCAN_256_DUAL
        cpp = (
            f"#define RUN_256_DUAL {run_256}\n"
            + CTA_HARNESS_CPP
            .replace("@HELPERS@", dp4a_stubs + "\n" + self.helpers_cpp)
            .replace("@LIVE_SCAN_128@", scan_128_host)
            .replace("@LIVE_SCAN_256_DUAL@", sanitize_for_host_cpp(scan_256_code) if scan_256_code else "")
            .replace("@DUAL_CALL@", call_expr)
        )
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / f"qsa_cta_{mode}"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(build.returncode, 0, f"CTA witness compile failed ({mode}):\n{build.stderr}")
            run = subprocess.run([str(exe), mode], text=True, capture_output=True, timeout=30)
            self.assertEqual(
                run.returncode,
                expect_rc,
                f"CTA witness rc mismatch ({mode}): expected {expect_rc}, got {run.returncode}\n"
                f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}",
            )
            return run

    # ------------------------------------------------------------------
    # R0 (Meta-QA): Prove our CTA simulator + math oracle matches live 128T bit-for-bit
    # ------------------------------------------------------------------
    def test_r0_meta_harness_128t_live_oracle(self) -> None:
        run = self._compile_and_run_cta(mode="meta128", scan_256_code=None, expect_rc=0)
        self.assertIn("QSA_CCT_OK mode=meta128", run.stdout)

    # ------------------------------------------------------------------
    # R1: Table-driven runtime test of `ov_musa_qsa_256t_dual_enabled()`
    # ------------------------------------------------------------------
    def test_r1_switch_parser_strictness_runtime(self) -> None:
        self.assertIsNotNone(
            self.switch_fn,
            f"Missing switch parser `{SWITCH_FN}()` for `{SWITCH_ENV}` in {SRC.name}",
        )
        cpp = SWITCH_PROBE_CPP.replace("@SWITCH_FN@", self.switch_fn)
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "switch_probe"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(build.returncode, 0, f"Switch probe compile failed:\n{build.stderr}")

            cases = [
                (None,    False, "0"),
                ("1",     False, "1"),
                ("0",     False, "0"),
                ("",      True,  SWITCH_ENV),
                ("2",     True,  SWITCH_ENV),
                ("01",    True,  SWITCH_ENV),
                ("10",    True,  SWITCH_ENV),
                ("true",  True,  SWITCH_ENV),
                ("false", True,  SWITCH_ENV),
                (" 1",    True,  SWITCH_ENV),
            ]
            for val, expect_abort, token in cases:
                with self.subTest(env=val):
                    env = os.environ.copy()
                    if val is None:
                        env.pop(SWITCH_ENV, None)
                    else:
                        env[SWITCH_ENV] = val
                    res = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=10)
                    if expect_abort:
                        self.assertEqual(
                            res.returncode,
                            -int(signal.SIGABRT),
                            f"Expected SIGABRT (-6) for {SWITCH_ENV}={val!r}, got rc={res.returncode}, "
                            f"stdout={res.stdout!r}, stderr={res.stderr!r}",
                        )
                        self.assertIn(token, res.stderr, f"Missing named diagnostic for {SWITCH_ENV}={val!r}")
                    else:
                        self.assertEqual(res.returncode, 0, f"Unexpected failure for {val!r}: {res.stderr}")
                        self.assertEqual(res.stdout.strip(), token)

    # ------------------------------------------------------------------
    # R2: 256T dual-group architecture, launch gating & compiler-verified SMEM
    # ------------------------------------------------------------------
    def _assert_dual256_body_invariants(
        self,
        fn_name: str,
        body: str,
        *,
        expected_tile: int,
        expected_subtile: int = 8,
        expected_hottile: int | None = None,
    ) -> None:
        self.assertRegex(
            body,
            r"(?:tid\s*>>\s*7|tid\s*/\s*128)",
            f"{fn_name}: missing dual-group `vg = tid >> 7` partitioning",
        )
        self.assertRegex(
            body,
            r"(?:tid\s*&\s*127|tid\s*%\s*128)",
            f"{fn_name}: missing 128-lane `t128 = tid & 127` partitioning",
        )
        self.assertRegex(
            body,
            rf"(?:static\s+)?const(?:expr)?\s+int\s+Tile\s*=\s*{expected_tile}\s*;",
            f"{fn_name}: must preserve `Tile = {expected_tile}` (forbids Tile=8 regression)",
        )
        self.assertRegex(
            body,
            rf"(?:static\s+)?const(?:expr)?\s+int\s+SubTile\s*=\s*{expected_subtile}\s*;",
            f"{fn_name}: must preserve `SubTile = {expected_subtile}`",
        )
        if expected_hottile is not None:
            self.assertRegex(
                body,
                rf"(?:static\s+)?const(?:expr)?\s+int\s+HotTile\s*=\s*{expected_hottile}\s*;",
                f"{fn_name}: must preserve `HotTile = {expected_hottile}`",
            )
        self.assertRegex(
            body,
            r"\bov_saw_dot_s4_f4(?:_half)?\s*\(",
            f"{fn_name}: must call vectorized `ov_saw_dot_s4_f4_half` / `ov_saw_dot_s4_f4`",
        )
        self.assertRegex(
            body,
            r"(?:\+=\s*2\b|\*\s*2\s*\+|\b2\s*\*\s*\w+\s*\+)",
            f"{fn_name}: K-dot must split keys 2-way across vg (even/odd keys)",
        )
        self.assertNotRegex(
            body,
            r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*8\s*;\s*\+\+\w+\s*\)[^{]*\{[^}]*ov_s4_unpack_nib",
            f"{fn_name}: forbidden scalar 8-step nibble K-dot loop (Wave P1 regression)",
        )
        self.assertRegex(
            body,
            r"(?:tid\s*>>\s*5|tid\s*/\s*32)",
            f"{fn_name}: softmax must map 1 warp = 1 Q-head (`wave = tid >> 5`)",
        )
        self.assertNotRegex(body, r"\bfloat\s+top\s*\[\s*2\s*\]", f"{fn_name}: must use scalar `top`, not `top[2]`")
        self.assertNotRegex(body, r"\bfloat\s+sum\s*\[\s*2\s*\]", f"{fn_name}: must use scalar `sum`, not `sum[2]`")
        self.assertRegex(body, r"\bfloat\s+acc\s*\[\s*4\s*\]\s*\[\s*2\s*\]", f"{fn_name}: must hold `float acc[4][2]`")
        self.assertNotRegex(body, r"\bfloat\s+acc\s*\[\s*8\s*\]\s*\[\s*2\s*\]", f"{fn_name}: `acc[8][2]` forbidden")
        self.assertRegex(body, r"\bov_saw_accum_v4_4h\s*\(", f"{fn_name}: must call `ov_saw_accum_v4_4h`")
        self.assertNotRegex(body, r"\bfloat4\s+qr\s*\[\s*4\s*\]", f"{fn_name}: resident `float4 qr[4]` forbidden")
        self.assertNotRegex(body, r"\batomic(?:Add|CAS|Exch|Max|Min)\s*\(", f"{fn_name}: global atomics forbidden")
        self.assertNotRegex(body, r"\b__shfl_down_sync\s*\(", f"{fn_name}: `__shfl_down_sync` leaks 512 B SMEM on mp_21")

        smem_cpp = extract_shared_sizeof_cpp(body)
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "smem_probe"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                input=smem_cpp,
                text=True,
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(build.returncode, 0, f"{fn_name} SMEM sizeof probe failed:\n{build.stderr}\n{smem_cpp}")
            raw_smem = int(subprocess.check_output([str(exe)], text=True, timeout=5).strip())
            self.assertGreater(raw_smem, 0, f"{fn_name}: raw SMEM must be > 0")
            self.assertLessEqual(
                raw_smem,
                2500,
                f"{fn_name}: raw SMEM {raw_smem} B exceeds 2,500 B budget (risks >3,072 B mp_21 4-Cluster cliff)",
            )

    def test_r2_dual256t_architecture_launch_and_smem_contracts(self) -> None:
        self.assertIsNotNone(self.scan_256_dual, f"Missing `{SCAN_256_DUAL}` in {SRC.name}")
        self.assertIsNotNone(self.seqs_256_dual, f"Missing `{SEQS_256_DUAL}` in {SRC.name}")
        self.assertIsNotNone(self.launch_seqs, "Missing `ov_launch_saw_seqs`")

        self.assertRegex(
            self.seqs_256_dual,
            r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)",
            f"`{SEQS_256_DUAL}` must declare `__launch_bounds__(256, 4)`",
        )
        self.assertIn(SCAN_256_DUAL, self.seqs_256_dual, f"`{SEQS_256_DUAL}` must call `{SCAN_256_DUAL}`")

        self.assertRegex(
            self.launch_seqs,
            rf"\b{SWITCH_FN}\s*\(\s*\)",
            f"`ov_launch_saw_seqs` must gate on `{SWITCH_FN}()`",
        )
        self.assertRegex(
            self.launch_seqs,
            rf"\b{SEQS_256_DUAL}(?:\s*<[^>]+>)?\s*<<<\s*scan\s*,\s*256\s*,\s*0\s*,\s*stream\s*>>>",
            f"`ov_launch_saw_seqs` must launch `{SEQS_256_DUAL}` with 256 threads",
        )
        self.assertRegex(
            self.launch_seqs,
            r"\bov_saw_skinny_seqs\s*<\s*Rows\s*,\s*false\s*,\s*false\s*>\s*<<<\s*scan\s*,\s*128\s*,",
            "`ov_launch_saw_seqs` must preserve 128T fallback when HERD_MUSA_QSA_256T_DUAL=0",
        )
        self.assertRegex(
            self.launch_seqs,
            r"\bov_musa_qsa_cold_dp4a_enabled\s*\(\s*\)",
            "`ov_launch_saw_seqs` must preserve opt-in ColdDp4a branch",
        )

        self._assert_dual256_body_invariants(
            SCAN_256_DUAL, self.scan_256_dual, expected_tile=32, expected_subtile=8
        )
        if self.hottail_256_dual is not None:
            self._assert_dual256_body_invariants(
                HOTTAIL_256_DUAL, self.hottail_256_dual,
                expected_tile=16, expected_subtile=8, expected_hottile=4,
            )

    # ------------------------------------------------------------------
    # R3: Live 256-lane CTA 0-ULP bit-exactness & 1x KV traffic across CCT matrix
    # ------------------------------------------------------------------
    def test_r3_256t_dual_cta_cct_0ulp_and_1x_kv_traffic(self) -> None:
        self.assertIsNotNone(self.scan_256_dual, f"Missing `{SCAN_256_DUAL}` in {SRC.name}")
        run = self._compile_and_run_cta(mode="dual256", scan_256_code=self.scan_256_dual, expect_rc=0)
        self.assertIn("QSA_CCT_OK mode=dual256", run.stdout)

    # ------------------------------------------------------------------
    # R4: Adversarial single-fault mutants on live `ov_saw_regq_scan_256t_dual`
    # ------------------------------------------------------------------
    def _mutate_once(self, code: str, patterns: list[tuple[str, str]], label: str) -> str:
        for pat, repl in patterns:
            mutated, n = re.subn(pat, repl, code, count=1)
            if n == 1:
                return mutated
        self.fail(f"Could not inject adversarial mutant `{label}` into `{SCAN_256_DUAL}`")

    def test_r4_adversarial_counterexample_mutants(self) -> None:
        self.assertIsNotNone(self.scan_256_dual, f"Missing `{SCAN_256_DUAL}` in {SRC.name}")
        src = self.scan_256_dual

        m_vg = re.search(r"\b(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*(?:tid\s*>>\s*7|tid\s*/\s*128)\b", src)
        self.assertIsNotNone(m_vg, f"Could not identify `vg = tid >> 7` variable in `{SCAN_256_DUAL}`")
        vg = m_vg.group(1)

        mutants: list[tuple[str, list[tuple[str, str]]]] = [
            # Mutant 1: vg=1 mistakenly scores even keys (mirrors vg=0, misses odd keys)
            ("mut_vg1_even_key", [
                (rf"for\s*\(\s*int\s+(\w+)\s*=\s*{vg}\s*;", r"for (int \1 = 0;"),
                (rf"(\b2\s*\*\s*\w+\s*\+\s*){vg}\b", r"\g<1>0"),
                (rf"(\b\w+\s*\*\s*2\s*\+\s*){vg}\b", r"\g<1>0"),
                (rf"\(\s*(\w+)\s*<<\s*1\s*\)\s*\+\s*{vg}\b", r"((\1 << 1) + 0)"),
            ]),
            # Mutant 2: V-accum / record write aliases vg=1 onto heads 0..3 instead of 4..7
            ("mut_vaccum_head_alias", [
                (rf"\b(?:const\s+)?int\s+(\w+)\s*=\s*{vg}\s*\*\s*4\b", r"const int \1 = 0"),
                (rf"\b(?:const\s+)?int\s+(\w+)\s*=\s*{vg}\s*<<\s*2\b", r"const int \1 = 0"),
                (rf"\bweights\s*\[([^\]]+)\]\s*\[\s*{vg}\s*\]", r"weights[\1][0]"),
                (rf"\bweights\s*\[([^\]]+)\]\s*\)\s*\[\s*{vg}\s*\]", r"weights[\1])[0]"),
                (rf"record\s*\(\s*{vg}\s*\*\s*4\s*\+", r"record(0 +"),
            ]),
            # Mutant 3: Shrink Tile from 32 -> 8 (reproduces Wave P1 1-ULP softmax drift!)
            ("mut_tile_shrink_8", [
                (r"\bconst(?:expr)?\s+int\s+Tile\s*=\s*32\s*;", "constexpr int Tile = 8;"),
            ]),
        ]

        for label, pats in mutants:
            with self.subTest(mutant=label):
                mutated = self._mutate_once(src, pats, label)
                run = self._compile_and_run_cta(mode="dual256", scan_256_code=mutated, expect_rc=1)
                self.assertIn("QSA_CCT_FAIL:", run.stderr, f"Mutant `{label}` did not fail with CTA mismatch")


if __name__ == "__main__":
    unittest.main()
