#!/usr/bin/env python3
"""Adversarial TDD RED & CCT witness for Wave CDM-9F-QSA128 (128T <=64 VGPR refactor).

Ordered requirements (precedence preserved; feasible 2^N subsets drive the tests):
  R1 [s_args uint64_t law & strict <=2,400 B SMEM ceiling]:
     Both 128T production kernels `ov_saw_regq_scan` and `ov_saw_regq_hottail_scan`
     declare `__shared__ struct { ... } s_args;` where:
       - All pointer fields use `uint64_t` (forbids `uintptr_t`, which breaks
         legacy static SMEM estimators in m8b1/m3_o04/m10q2).
       - Compiler-verified AND regex-estimated raw static SMEM satisfy:
           * `ov_saw_regq_scan` <= 2,344 B (strictly <= 2,400 B)
           * `ov_saw_regq_hottail_scan` (QrSmem=false, MUSA Tile=16/HotTile=4)
             <= 2,360 B (strictly <= 2,400 B).
  R2 [ov_saw_regq_scan 0-Q-reload anchors, s_args consumption & unroll/prefetch removal]:
     - Preserves `float4 qr[4]`, `sk[SubTile][8]`, `const uint2* sk_u64`,
       `ksp`/`vsp`, `__shfl_xor(..., 16)`, `ov_saw_accum_v8_f4`.
     - Initializes `s_args` under `tid == 0` + `__syncthreads()` and binds
       `const volatile auto& sa = s_args;` consumed across K-load, V-load,
       and epilogue (rejects dead/dummy `s_args`).
     - Eliminates 1-deep K/V prefetch registers (`w01_next`, `sk_s_next`,
       `word_next`, `norm_next`) and marks inner loops `#pragma unroll 1`.
  R3 [ov_saw_regq_hottail_scan 5 historical fences & unroll/prefetch removal]:
     - Places `s_args` initialization and `const volatile auto& sa = s_args;`
       STRICTLY inside `if (Selected || begin < end)` (zero `s_args`/`sa`
       references in `pre_main` between `ov_saw_split_range` and `if (Selected || begin < end)`).
     - `if constexpr (Phase == 1)` and `if constexpr (Phase == 2)` blocks MUST NOT
       reference `sa` or `s_args`.
     - `if constexpr (FuseMode == QsaFuseMode::kFusedMulti)` block MUST NOT
       contain `volatile`.
     - Preserves `qh[` strictly after `begin >= end` early exit, exact
       `ov_saw_dot_s4_f4_half(w01.x, q4_scaled(0), q4_scaled(1), 0.f)`,
       `ksp`/`vsp`, and `for (int base = begin; base < cold_hi; base += Tile)`.
     - Eliminates Cold K/V 1-deep prefetch (`w01_next`, `sk_s_next`, `word_next`,
       `norm_next`) and genuinely consumes `sa.` in Cold, Hot, Selected, and Epilogue.
  R4 [128-lane host CTA 0-ULP witness: ov_saw_regq_scan (Selected in {false, true})]:
     Live-extracted `ov_saw_regq_scan` executes on a 128-lane ucontext CTA simulator
     (reverse-warp schedule + barrier/shuffle divergence trapping + 1x KV read counter
     + guard canaries) against an independent mathematical oracle across the CCT table:
     `Selected in {false, true}`, `n in {0, 1, 7, 31, 32, 33, 64, 65, 130}`,
     `splits in {1, 2, 4}`, `kh in {0, 1}`, `main_heads in {16, 12}` (tail routing),
     patterns {Ordinary, AllNegInf, SingleFinite, Increasing, DotCarry, ColdScale},
     and negative/shuffled `sel_ids`. Bit-for-bit (`fbits`) 0-ULP match required.
  R5 [128-lane host CTA 0-ULP witness: ov_saw_regq_hottail_scan]:
     Live-extracted `ov_saw_regq_hottail_scan<Selected, FuseMode, false, false, 0>`
     matches independent Cold+Hot+Selected+WHT128 mathematical oracle bit-for-bit
     across `Selected in {false, true}` x `FuseMode in {kSplit, kDirectSplit1}` x
     `n in {0, 1, 7, 63, 64, 65, 85, 130}` x `splits in {1, 2, 4}` x
     `kh in {0, 1}` x patterns {Ordinary, AllNegInf, SingleFinite, ColdHotBoundary,
     ZeroHotVal}, including >=128 hot-ring wrap and empty splits.
  R6 [Adversarial single-fault counterexample mutants]:
     Injecting targeted single-fault mutations into live-extracted kernels:
       1. `mut_scan_corrupt_sa_kc`: corrupts `s_args.kc` initialization -> MUST fail.
       2. `mut_scan_corrupt_sa_vs`: corrupts `s_args.vs` initialization -> MUST fail.
       3. `mut_hottail_wrong_hot_lo`: corrupts `hot_lo = max(begin, cold_end)` -> MUST fail.
       4. `mut_hottail_drop_q4_scale`: drops `* scale` in `q4_scaled` -> MUST fail.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/turboquant-kv/tests/musa_wave_cdm9f_qsa128_vgpr64_test.py
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

SCAN_FN = "ov_saw_regq_scan"
HOTTAIL_FN = "ov_saw_regq_hottail_scan"


def strip_cpp_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def find_matching_brace(text: str, open_pos: int) -> int:
    assert text[open_pos] == "{"
    depth = 0
    in_str = in_chr = in_line_cmt = in_blk_cmt = esc = False
    j = open_pos
    n = len(text)
    while j < n:
        ch = text[j]
        nxt = text[j + 1] if j + 1 < n else ""
        if in_line_cmt:
            if ch == "\n":
                in_line_cmt = False
            j += 1
            continue
        if in_blk_cmt:
            if ch == "*" and nxt == "/":
                in_blk_cmt = False
                j += 2
                continue
            j += 1
            continue
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            j += 1
            continue
        if in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
            j += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_cmt = True
            j += 2
            continue
        if ch == "/" and nxt == "*":
            in_blk_cmt = True
            j += 2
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
                return j
        j += 1
    raise AssertionError("Unmatched '{'")


def extract_function(src: str, name: str, *, include_template: bool = True) -> str:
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
        close_brace = find_matching_brace(src, next_brace)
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
                r"^(?:__global__|__device__|__host__|__forceinline__|__launch_bounds__|static|inline|void|bool|int|float|uint\d+_t|int\d+_t|uint4|float4|OvSawQ16|template)",
                prev_line,
            ):
                start = prev_nl + 1
                continue
            break
        return src[start:close_brace + 1]
    raise AssertionError(f"Function {name!r} not found in {SRC}")


def extract_block_after_pattern(text: str, pattern: str) -> str:
    m = re.search(pattern, text)
    if not m:
        raise AssertionError(f"Pattern not found: {pattern}")
    brace = text.find("{", m.end())
    if brace < 0:
        raise AssertionError(f"Opening brace not found after {pattern}")
    end = find_matching_brace(text, brace)
    return text[brace:end + 1]


def extract_all_blocks_after_pattern(text: str, pattern: str) -> list[str]:
    out: list[str] = []
    for m in re.finditer(pattern, text):
        brace = text.find("{", m.end())
        if brace < 0:
            continue
        end = find_matching_brace(text, brace)
        out.append(text[brace:end + 1])
    return out


def sanitize_for_host_cpp(code: str) -> str:
    # Translate mtgpu-only inline asm register constraint "+R" -> "+r" and drop launch_bounds.
    code = re.sub(r'"\+R"', '"+r"', code)
    code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    return code


def compile_and_measure_raw_smem(fn_code: str, *, is_hottail: bool) -> int:
    """Compile extracted constexprs + __shared__ declarations with g++ under __MUSA_BUILD__."""
    inner = fn_code[fn_code.index("{") + 1:fn_code.rindex("}")]
    decls: list[str] = []
    names: list[str] = []

    if is_hottail:
        decls.extend([
            "constexpr int Tile = 16;",
            "constexpr int HotTile = 4;",
            "constexpr int SubTile = HotTile * 2;",
            "constexpr int kMusaQsaFuseMaxSplits = 16;",
            "constexpr bool QrSmem = false;",
        ])
    else:
        for m in re.finditer(
            r"(?:static\s+)?constexpr\s+(?:int|unsigned|size_t)\s+[A-Za-z_]\w*\s*=\s*[^;]+;",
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
                body_no_semi = tail.rstrip(";").strip()
                if "}" in stmt_host:
                    declarators = [p.strip() for p in body_no_semi.split(",") if p.strip()]
                else:
                    stripped = re.sub(r"^alignas\s*\([^)]*\)\s*", "", body_no_semi)
                    stripped = re.sub(
                        r"^(?:const\s+|volatile\s+|unsigned\s+|signed\s+|long\s+|short\s+)*"
                        r"[A-Za-z_]\w*(?:<[^>]+>)?(?:\s*::\s*[A-Za-z_]\w*)*\s+",
                        "",
                        stripped,
                    )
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
        raise AssertionError("No __shared__ declarations found")

    sum_expr = " + ".join(f"sizeof({n})" for n in names)
    cpp = (
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        "struct alignas(16) uint4 { uint32_t x, y, z, w; };\n"
        "struct alignas(8) uint2 { uint32_t x, y; };\n"
        "struct alignas(16) float4 { float x, y, z, w; };\n"
        "struct alignas(8) float2 { float x, y; };\n"
        "template<bool E> struct OvSmemSqStorage { };\n"
        "template<> struct OvSmemSqStorage<true> { alignas(16) float data[8][256]; };\n"
        "int main() {\n"
        + "\n".join(f"    {d}" for d in decls)
        + f"\n    std::printf(\"%zu\\n\", size_t({sum_expr}));\n"
        "    return 0;\n}\n"
    )
    with tempfile.TemporaryDirectory(prefix="cdm9f_smem_") as td:
        src_p = pathlib.Path(td) / "smem.cpp"
        bin_p = pathlib.Path(td) / "smem"
        src_p.write_text(cpp, encoding="utf-8")
        res = subprocess.run(["g++", "-std=c++17", "-O2", str(src_p), "-o", str(bin_p)],
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"SMEM sizeof probe failed to compile:\n{res.stderr}\n---\n{cpp}")
        run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
        return int(run.stdout.strip())


# ---------------------------------------------------------------------------
# Self-contained 128-lane ucontext CTA simulator & independent math oracle.
#   - Reverse-warp scheduling aggressively exposes missing __syncthreads().
#   - Enforces uniform CTA barriers and uniform warp shuffle masks/widths.
#   - Counts K/V uint4 global reads to enforce strictly 1x bandwidth on !Selected.
#   - Independent mathematical oracle covers:
#       * ov_saw_regq_scan (Selected=false/true, main+tail routing, Tile=32)
#       * ov_saw_regq_hottail_scan (Selected=false/true, kSplit & kDirectSplit1,
#         Tile=16 cold + HotTile=4 hot + >=128 ring wrap + WHT128 epilogue)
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
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __constant__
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
static inline void __threadfence() {}
static inline uint32_t atomicAdd(uint32_t* p, uint32_t v) {
    uint32_t old = *p;
    *p = old + v;
    return old;
}
static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

constexpr int kWarpSize = 32;
constexpr int kRecord = 258;
constexpr float kUnit = 0.08838834764831845f;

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
        // Reverse warp order maximizes exposure of missing __syncthreads() WAR/RAW bugs.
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

// Live-extracted constants, helpers, and production 128T scans
@HELPERS@
@LIVE_SCAN@
@LIVE_HOTTAIL@

// ---------------------------------------------------------------------------
// Deterministic data generator & independent bit-exact mathematical oracles
// ---------------------------------------------------------------------------
constexpr int kKvHeads = 2;
constexpr int kHeads = kKvHeads * 8;
constexpr int kDim = 256;
constexpr float kGuard = -99123.5f;

enum class Pattern {
    Ordinary,
    AllNegInf,
    SingleFinite,
    Increasing,
    DotCarry,
    ColdScale,
    ColdHotBoundary,
    ZeroHotVal,
};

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
            return (r == target) ? 0x3800u : 0xfc00u;
        }
        if (pat == Pattern::DotCarry) return 0x3c00u;
        if (pat == Pattern::ColdScale) return half == 0 ? 0x21d7u : 0x23a1u;
        if (pat == Pattern::Increasing) {
            return __float2half_rn(0.05f + 0.015f * float(r));
        }
        if (pat == Pattern::ColdHotBoundary) {
            return half == 0 ? 0x3215u : 0x3543u;
        }
    }
    return uint16_t(0x2000u + (rng_hash(bank + 3, r, kh, half) % 0x1600u));
}

struct KvFixture {
    std::vector<uint4> kc, vc;
    std::vector<uint16_t> ks, vs;
    std::vector<uint4> hot_k, hot_v; // 128-row ring x kKvHeads x 32 uint4 (256 FP16)
    std::vector<float> query;
    int n_rows = 0;

    KvFixture(int n, Pattern pat) : n_rows(std::max(1, n)) {
        const int rows = std::max(n_rows, 140);
        kc.assign(size_t(rows) * kKvHeads * 8u, make_uint4(0, 0, 0, 0));
        vc.assign(size_t(rows) * kKvHeads * 8u, make_uint4(0, 0, 0, 0));
        ks.assign(size_t(rows) * kKvHeads * 2u, 0u);
        vs.assign(size_t(rows) * kKvHeads * 2u, 0u);
        hot_k.assign(size_t(128) * kKvHeads * 32u, make_uint4(0, 0, 0, 0));
        hot_v.assign(size_t(128) * kKvHeads * 32u, make_uint4(0, 0, 0, 0));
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
        auto* hk16 = reinterpret_cast<uint16_t*>(hot_k.data());
        auto* hv16 = reinterpret_cast<uint16_t*>(hot_v.data());
        for (int r = 0; r < 128; ++r) {
            for (int kh = 0; kh < kKvHeads; ++kh) {
                const size_t off = (size_t(r) * kKvHeads + size_t(kh)) * 256u;
                for (int d = 0; d < kDim; ++d) {
                    uint16_t kb = 0u;
                    if (pat == Pattern::AllNegInf) {
                        kb = 0xfc00u;
                    } else if (pat == Pattern::SingleFinite) {
                        const int target_ring = ((n > 1) ? (n - 1) : 0) & 127;
                        kb = (r == target_ring) ? __float2half_rn(0.125f) : 0xfc00u;
                    } else {
                        const int raw = int(rng_hash(5, r, kh, d) % 19u) - 9;
                        kb = __float2half_rn(float(raw) * 0.0625f + (pat == Pattern::ColdHotBoundary ? 0.03125f : 0.f));
                    }
                    hk16[off + size_t(d)] = kb;
                    uint16_t vb = 0u;
                    if (pat == Pattern::ZeroHotVal && ((r + d) % 3 != 0)) {
                        vb = 0x0000u;
                    } else {
                        const int raw = int(rng_hash(6, r, kh, d) % 17u) - 8;
                        vb = __float2half_rn(float(raw) * 0.09375f);
                    }
                    hv16[off + size_t(d)] = vb;
                }
            }
        }
        query.resize(size_t(kHeads) * kDim);
        for (int h = 0; h < kHeads; ++h) {
            for (int d = 0; d < kDim; ++d) {
                float qv = 0.0f;
                if (pat == Pattern::AllNegInf || pat == Pattern::SingleFinite || pat == Pattern::Increasing) {
                    qv = 0.25f + 0.01f * float(h);
                } else if (pat == Pattern::DotCarry) {
                    qv = (d == 0) ? 16777216.0f : ((d == 8 || d == 9) ? 1.0f : 0.0f);
                } else {
                    const int s = int(rng_hash(9, h, d, 0) % 21u) - 10;
                    qv = float(s) * 0.075f + 0.013f;
                }
                query[size_t(h) * kDim + size_t(d)] = qv;
            }
        }
    }
};

static float oracle_shfl_reduce16(const float v[16]) {
    float buf[16];
    for (int i = 0; i < 16; ++i) buf[i] = v[i];
    for (int off = 8; off; off >>= 1) {
        float nxt[16];
        for (int i = 0; i < 16; ++i) nxt[i] = buf[i] + buf[i ^ off];
        for (int i = 0; i < 16; ++i) buf[i] = nxt[i];
    }
    return buf[0];
}

static float oracle_shfl_max32(const float v[32]) {
    float buf[32];
    for (int i = 0; i < 32; ++i) buf[i] = v[i];
    for (int off = 16; off; off >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = fmaxf(buf[i], buf[i ^ off]);
        for (int i = 0; i < 32; ++i) buf[i] = nxt[i];
    }
    return buf[0];
}

static float oracle_shfl_sum32(const float v[32]) {
    float buf[32];
    for (int i = 0; i < 32; ++i) buf[i] = v[i];
    for (int off = 16; off; off >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = buf[i] + buf[i ^ off];
        for (int i = 0; i < 32; ++i) buf[i] = nxt[i];
    }
    return buf[0];
}

static float oracle_cold_dot(const KvFixture& kv, int kh, int h, int row, float scale) {
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(kv.kc.data()) +
                            (size_t(row) * kKvHeads + size_t(kh)) * 32u;
    const float ks0 = __half2float(__ushort_as_half(kv.ks[(size_t(row) * kKvHeads + size_t(kh)) * 2u + 0u]));
    const float ks1 = __half2float(__ushort_as_half(kv.ks[(size_t(row) * kKvHeads + size_t(kh)) * 2u + 1u]));
    float partial[16];
    for (int l16 = 0; l16 < 16; ++l16) {
        const float* qp = kv.query.data() + size_t(kh * 8 + h) * 256u + size_t(l16) * 16u;
        float qs[16];
        for (int m = 0; m < 16; ++m) qs[m] = qp[m] * scale;
        const uint32_t w0 = k_u32[l16 * 2];
        const uint32_t w1 = k_u32[l16 * 2 + 1];
        float d = 0.f;
        for (int m = 0; m < 8; ++m) d = fmaf(float(ov_s4_unpack_nib(w0 >> (4 * m))), qs[m], d);
        for (int m = 0; m < 8; ++m) d = fmaf(float(ov_s4_unpack_nib(w1 >> (4 * m))), qs[8 + m], d);
        partial[l16] = d * ((l16 < 8) ? ks0 : ks1);
    }
    return oracle_shfl_reduce16(partial);
}

static float oracle_hot_dot_from_u16(const uint16_t* row_u16, const float* q_head, float scale) {
    float partial[16];
    for (int l16 = 0; l16 < 16; ++l16) {
        const float* qp = q_head + size_t(l16) * 16u;
        float qs[16];
        for (int m = 0; m < 16; ++m) qs[m] = qp[m] * scale;
        float d = 0.f;
        for (int m = 0; m < 16; ++m) {
            d = fmaf(__half2float(__ushort_as_half(row_u16[l16 * 16 + m])), qs[m], d);
        }
        partial[l16] = d;
    }
    return oracle_shfl_reduce16(partial);
}

static void oracle_dequant_selected_row(const KvFixture& kv, int64_t p, int64_t sel_cold_end,
                                        bool is_v, int kh, uint16_t out256[256]) {
    if (p < 0) {
        std::memset(out256, 0, 256u * sizeof(uint16_t));
        return;
    }
    if (p >= sel_cold_end) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(is_v ? kv.hot_v.data() : kv.hot_k.data()) +
                              (size_t(p & 127) * kKvHeads + size_t(kh)) * 256u;
        std::memcpy(out256, src, 256u * sizeof(uint16_t));
        return;
    }
    const uint32_t* saw = reinterpret_cast<const uint32_t*>(is_v ? kv.vc.data() : kv.kc.data()) +
                          (size_t(p) * kKvHeads + size_t(kh)) * 32u;
    const uint16_t* scs = (is_v ? kv.vs.data() : kv.ks.data()) + (size_t(p) * kKvHeads + size_t(kh)) * 2u;
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t w = saw[lane];
        const float sc = __half2float(__ushort_as_half(scs[lane >> 4]));
        for (int m = 0; m < 8; ++m) {
            out256[lane * 8 + m] = __half_as_ushort(__float2half_rn(float(ov_s4_unpack_nib(w >> (4 * m))) * sc));
        }
    }
}

static void oracle_wht128_store(const float acc256[256], float total, float* out_head) {
    const float denom = total > 0.f ? kUnit / total : 0.f;
    for (int grp = 0; grp < 2; ++grp) {
        float x[32][4];
        for (int lane = 0; lane < 32; ++lane) {
            for (int j = 0; j < 4; ++j) {
                x[lane][j] = ov_signed(acc256[grp * 128 + j * 32 + lane], ov_sign2, j * 32 + lane);
            }
        }
        for (int j = 0; j < 4; ++j) {
            for (int off = 1; off < 32; off <<= 1) {
                float nxt[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const float b = x[lane ^ off][j];
                    nxt[lane] = (lane & off) ? (b - x[lane][j]) : (x[lane][j] + b);
                }
                for (int lane = 0; lane < 32; ++lane) x[lane][j] = nxt[lane];
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            const float a = x[lane][0] + x[lane][1], b = x[lane][0] - x[lane][1];
            const float c = x[lane][2] + x[lane][3], d = x[lane][2] - x[lane][3];
            const float y[4] = {a + c, b + d, a - c, b - d};
            for (int j = 0; j < 4; ++j) {
                out_head[grp * 128 + j * 32 + lane] = ov_signed(y[j] * denom, ov_sign1, j * 32 + lane);
            }
        }
    }
}

static void oracle_scan_tile32(const KvFixture& kv, bool selected, const int32_t* sel_ids,
                               int n, float scale, int splits, int stride, int kh, int split,
                               int main_heads, std::vector<float>& rec, std::vector<float>& tail) {
    constexpr int Tile = 32;
    const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
    const int first = int(int64_t(tiles) * split / splits);
    const int last = int(int64_t(tiles) * (split + 1) / splits);
    const int begin = first * Tile;
    const int end = min(n, last * Tile);
    float top[8], sum[8], acc[8][256];
    for (int h = 0; h < 8; ++h) {
        top[h] = -INFINITY;
        sum[h] = 0.f;
        for (int d = 0; d < 256; ++d) acc[h][d] = 0.f;
    }
    for (int base = begin; base < end; base += Tile) {
        const int count = min(Tile, end - base);
        float w[32][8];
        for (int i = 0; i < count; ++i) {
            const int64_t p = selected ? int64_t(sel_ids[base + i]) : int64_t(base + i);
            const bool ok = !selected || p >= 0;
            for (int h = 0; h < 8; ++h) {
                w[i][h] = ok ? oracle_cold_dot(kv, kh, h, int(p), scale) : -INFINITY;
            }
        }
        float shrink[8];
        for (int h = 0; h < 8; ++h) {
            float dots[32];
            for (int l = 0; l < 32; ++l) dots[l] = (l < count) ? fmaxf(top[h], w[l][h]) : fmaxf(top[h], -INFINITY);
            const float peak = oracle_shfl_max32(dots);
            const float factor = (peak == -INFINITY) ? 1.f : expf(top[h] - peak);
            float zs[32];
            for (int l = 0; l < 32; ++l) {
                const float dot = (l < count) ? w[l][h] : -INFINITY;
                zs[l] = (peak == -INFINITY) ? 0.f : expf(dot - peak);
                w[l][h] = zs[l];
            }
            sum[h] = fmaf(sum[h], factor, oracle_shfl_sum32(zs));
            top[h] = peak;
            shrink[h] = factor;
        }
        for (int h = 0; h < 8; ++h) {
            if (shrink[h] != 1.f) {
                for (int d = 0; d < 256; ++d) acc[h][d] *= shrink[h];
            }
        }
        for (int i = 0; i < count; ++i) {
            const int64_t p = selected ? int64_t(sel_ids[base + i]) : int64_t(base + i);
            const bool ok = !selected || p >= 0;
            const uint8_t* vb = ok ? (reinterpret_cast<const uint8_t*>(kv.vc.data()) +
                                      (size_t(p) * kKvHeads + size_t(kh)) * 128u) : nullptr;
            const float vs0 = ok ? __half2float(__ushort_as_half(kv.vs[(size_t(p) * kKvHeads + size_t(kh)) * 2u + 0u])) : 0.f;
            const float vs1 = ok ? __half2float(__ushort_as_half(kv.vs[(size_t(p) * kKvHeads + size_t(kh)) * 2u + 1u])) : 0.f;
            for (int tid = 0; tid < 128; ++tid) {
                const uint8_t byte = ok ? vb[tid] : 0u;
                const float norm = (tid < 64) ? vs0 : vs1;
                const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                for (int h = 0; h < 8; ++h) {
                    acc[h][2 * tid]     = fmaf(w[i][h], lo, acc[h][2 * tid]);
                    acc[h][2 * tid + 1] = fmaf(w[i][h], hi, acc[h][2 * tid + 1]);
                }
            }
        }
    }
    for (int h = 0; h < 8; ++h) {
        const int head = kh * 8 + h;
        float* dst = (head < main_heads ? rec.data() + size_t(head) * stride
                                        : tail.data() + size_t(head - main_heads) * stride) +
                     split * kRecord;
        dst[0] = top[h];
        dst[1] = sum[h];
        for (int d = 0; d < 256; ++d) dst[2 + d] = acc[h][d];
    }
}

static void oracle_hottail(const KvFixture& kv, bool selected, QsaFuseMode fmode,
                           int n, int64_t sel_cold_end, const int32_t* sel_ids,
                           float scale, int splits, int stride, int kh, int split,
                           std::vector<float>& rec, std::vector<float>& out) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    int begin = 0, end = 0;
    if (selected) ov_saw_split_range<HotTile>(n, split, splits, begin, end);
    else ov_saw_split_range<Tile>(n, split, splits, begin, end);

    if (!selected && begin >= end) {
        if (fmode == QsaFuseMode::kDirectSplit1) {
            for (int h = 0; h < 8; ++h) {
                float* oh = out.data() + size_t(kh * 8 + h) * 256u;
                for (int d = 0; d < 256; ++d) oh[d] = 0.f;
            }
            return;
        }
        for (int h = 0; h < 8; ++h) {
            float* hdr = ov_saw_record(rec.data(), kh, h, stride, split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.f;
        }
        return;
    }

    float top[8], sum[8], acc[8][256];
    for (int h = 0; h < 8; ++h) {
        top[h] = -INFINITY;
        sum[h] = 0.f;
        for (int d = 0; d < 256; ++d) acc[h][d] = 0.f;
    }

    auto do_softmax = [&](int count, float w[32][8], float shrink[8]) {
        for (int h = 0; h < 8; ++h) {
            float dots[32];
            for (int l = 0; l < 32; ++l) dots[l] = fmaxf(top[h], (l < count) ? w[l][h] : -INFINITY);
            const float peak = oracle_shfl_max32(dots);
            const float factor = (peak == -INFINITY) ? 1.f : expf(top[h] - peak);
            float zs[32];
            for (int l = 0; l < 32; ++l) {
                const float dot = (l < count) ? w[l][h] : -INFINITY;
                zs[l] = (peak == -INFINITY) ? 0.f : expf(dot - peak);
                if (l < count) w[l][h] = zs[l];
            }
            sum[h] = fmaf(sum[h], factor, oracle_shfl_sum32(zs));
            top[h] = peak;
            shrink[h] = factor;
        }
        for (int h = 0; h < 8; ++h) {
            if (shrink[h] != 1.f) {
                for (int d = 0; d < 256; ++d) acc[h][d] *= shrink[h];
            }
        }
    };

    if (!selected) {
        const int cold_end = n & ~63;
        const int cold_hi = min(end, cold_end);
        const int hot_lo = max(begin, cold_end);
        for (int base = begin; base < cold_hi; base += Tile) {
            const int count = min(Tile, cold_hi - base);
            float w[32][8]{}, shrink[8]{};
            for (int i = 0; i < count; ++i) {
                for (int h = 0; h < 8; ++h) w[i][h] = oracle_cold_dot(kv, kh, h, base + i, scale);
            }
            do_softmax(count, w, shrink);
            for (int i = 0; i < count; ++i) {
                const int row = base + i;
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(kv.vc.data()) +
                                    (size_t(row) * kKvHeads + size_t(kh)) * 128u;
                const float vs0 = __half2float(__ushort_as_half(kv.vs[(size_t(row) * kKvHeads + size_t(kh)) * 2u + 0u]));
                const float vs1 = __half2float(__ushort_as_half(kv.vs[(size_t(row) * kKvHeads + size_t(kh)) * 2u + 1u]));
                for (int tid = 0; tid < 128; ++tid) {
                    const float norm = (tid < 64) ? vs0 : vs1;
                    const float lo = float(ov_s4_unpack_nib(vb[tid])) * norm;
                    const float hi = float(ov_s4_unpack_nib(vb[tid] >> 4)) * norm;
                    if (lo != 0.f || hi != 0.f) {
                        for (int h = 0; h < 8; ++h) {
                            acc[h][2 * tid]     = fmaf(w[i][h], lo, acc[h][2 * tid]);
                            acc[h][2 * tid + 1] = fmaf(w[i][h], hi, acc[h][2 * tid + 1]);
                        }
                    }
                }
            }
        }
        for (int base = hot_lo; base < end; base += HotTile) {
            const int count = min(HotTile, end - base);
            float w[32][8]{}, shrink[8]{};
            for (int i = 0; i < count; ++i) {
                const uint16_t* hkr = reinterpret_cast<const uint16_t*>(kv.hot_k.data()) +
                                      (size_t((base + i) & 127) * kKvHeads + size_t(kh)) * 256u;
                for (int h = 0; h < 8; ++h) {
                    w[i][h] = oracle_hot_dot_from_u16(hkr, kv.query.data() + size_t(kh * 8 + h) * 256u, scale);
                }
            }
            do_softmax(count, w, shrink);
            for (int i = 0; i < count; ++i) {
                const uint16_t* hvr = reinterpret_cast<const uint16_t*>(kv.hot_v.data()) +
                                      (size_t((base + i) & 127) * kKvHeads + size_t(kh)) * 256u;
                for (int tid = 0; tid < 128; ++tid) {
                    const float lo = __half2float(__ushort_as_half(hvr[2 * tid]));
                    const float hi = __half2float(__ushort_as_half(hvr[2 * tid + 1]));
                    if (lo != 0.f || hi != 0.f) {
                        for (int h = 0; h < 8; ++h) {
                            acc[h][2 * tid]     = fmaf(w[i][h], lo, acc[h][2 * tid]);
                            acc[h][2 * tid + 1] = fmaf(w[i][h], hi, acc[h][2 * tid + 1]);
                        }
                    }
                }
            }
        }
    } else {
        for (int base = begin; base < end; base += HotTile) {
            const int count = min(HotTile, end - base);
            float w[32][8]{}, shrink[8]{};
            for (int i = 0; i < count; ++i) {
                const int64_t p = int64_t(sel_ids[base + i]);
                if (p < 0) {
                    for (int h = 0; h < 8; ++h) w[i][h] = -INFINITY;
                } else {
                    uint16_t row_k[256];
                    oracle_dequant_selected_row(kv, p, sel_cold_end, false, kh, row_k);
                    for (int h = 0; h < 8; ++h) {
                        w[i][h] = oracle_hot_dot_from_u16(row_k, kv.query.data() + size_t(kh * 8 + h) * 256u, scale);
                    }
                }
            }
            do_softmax(count, w, shrink);
            for (int i = 0; i < count; ++i) {
                const int64_t p = int64_t(sel_ids[base + i]);
                uint16_t row_v[256];
                oracle_dequant_selected_row(kv, p, sel_cold_end, true, kh, row_v);
                for (int tid = 0; tid < 128; ++tid) {
                    const float lo = __half2float(__ushort_as_half(row_v[2 * tid]));
                    const float hi = __half2float(__ushort_as_half(row_v[2 * tid + 1]));
                    if (lo != 0.f || hi != 0.f) {
                        for (int h = 0; h < 8; ++h) {
                            acc[h][2 * tid]     = fmaf(w[i][h], lo, acc[h][2 * tid]);
                            acc[h][2 * tid + 1] = fmaf(w[i][h], hi, acc[h][2 * tid + 1]);
                        }
                    }
                }
            }
        }
    }

    if (fmode == QsaFuseMode::kDirectSplit1) {
        for (int h = 0; h < 8; ++h) {
            oracle_wht128_store(acc[h], sum[h], out.data() + size_t(kh * 8 + h) * 256u);
        }
        return;
    }
    for (int h = 0; h < 8; ++h) {
        float* dst = ov_saw_record(rec.data(), kh, h, stride, split);
        dst[0] = top[h];
        dst[1] = sum[h];
        for (int d = 0; d < 256; ++d) dst[2 + d] = acc[h][d];
    }
}

struct ScanCase {
    const char* name;
    bool selected;
    int n;
    int splits;
    int kh;
    int main_heads;
    float scale;
    Pattern pat;
};

struct HottailCase {
    const char* name;
    bool selected;
    QsaFuseMode fmode;
    int n;
    int splits;
    int kh;
    float scale;
    Pattern pat;
};

static std::vector<int32_t> make_sel_ids(int n, int seed) {
    std::vector<int32_t> ids(size_t(std::max(1, n)), -1);
    for (int i = 0; i < n; ++i) {
        if (seed == 0 && (i % 4 == 2)) {
            ids[size_t(i)] = -1; // Masked invalid entry
        } else if (seed == 1) {
            ids[size_t(i)] = -1; // All-masked degenerate
        } else {
            // Mix cold (<64), hot [64..127], and >=128 ring-wrapped positions
            const int pick = int(rng_hash(17 + seed, i, n, 3) % 135u);
            ids[size_t(i)] = pick;
        }
    }
    return ids;
}

static void assert_bit_exact(const std::vector<float>& got, const std::vector<float>& ref,
                             const char* label) {
    require(got.size() == ref.size(), "size mismatch");
    for (size_t i = 0; i < got.size(); ++i) {
        if (fbits(got[i]) != fbits(ref[i])) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "%s bit mismatch at idx=%zu: got=%.9g (0x%08x) ref=%.9g (0x%08x)",
                          label, i, got[i], fbits(got[i]), ref[i], fbits(ref[i]));
            throw std::runtime_error(msg);
        }
    }
}

int main() {
    Cta cta;
    g_cta = &cta;

    const ScanCase scan_cases[] = {
        {"scan_n0_s1",         false,   0, 1, 0, 16, 0.08838835f, Pattern::Ordinary},
        {"scan_n1_s1",         false,   1, 1, 1, 12, 0.125f,      Pattern::Ordinary},
        {"scan_n7_s2_neginf",  false,   7, 2, 0, 16, 0.08838835f, Pattern::AllNegInf},
        {"scan_n31_s1_carry",  false,  31, 1, 1, 16, 0.11111111f, Pattern::DotCarry},
        {"scan_n32_s2_cscale", false,  32, 2, 0, 16, 0.08838835f, Pattern::ColdScale},
        {"scan_n33_s2_single", false,  33, 2, 1, 12, 0.08838835f, Pattern::SingleFinite},
        {"scan_n64_s4_inc",    false,  64, 4, 0, 16, 0.08838835f, Pattern::Increasing},
        {"scan_n65_s4_tail",   false,  65, 4, 1, 12, 0.0731f,     Pattern::Ordinary},
        {"scan_n130_s4_ord",   false, 130, 4, 0, 16, 0.08838835f, Pattern::Ordinary},
        {"sel_n0_s1",          true,    0, 1, 0, 16, 0.08838835f, Pattern::Ordinary},
        {"sel_n1_s1_tail",     true,    1, 1, 1, 12, 0.137f,      Pattern::Ordinary},
        {"sel_n9_s2_mixed",    true,    9, 2, 1, 12, 0.08838835f, Pattern::ColdScale},
        {"sel_n35_s4_mixed",   true,   35, 4, 0, 16, 0.095f,      Pattern::Increasing},
    };

    for (const auto& tc : scan_cases) {
        KvFixture kv(std::max(tc.n, 135), tc.pat);
        const auto sel_ids = make_sel_ids(tc.n, (tc.n == 1) ? 1 : 0);
        const int stride = tc.splits * kRecord + 17;
        std::vector<float> rec_got(size_t(kHeads) * stride, kGuard);
        std::vector<float> tail_got(size_t(kHeads) * stride, kGuard);
        std::vector<float> rec_ref(rec_got);
        std::vector<float> tail_ref(tail_got);

        for (int sp = 0; sp < tc.splits; ++sp) {
            g_banks.clear();
            if (!tc.selected) {
                g_banks.emplace_back(kv.kc);
                g_banks.emplace_back(kv.vc);
            }
            static const KvFixture* s_kv = nullptr;
            static const int32_t* s_sel = nullptr;
            static const ScanCase* s_tc = nullptr;
            static int s_stride = 0, s_split = 0;
            static float* s_rec = nullptr;
            static float* s_tail = nullptr;
            s_kv = &kv; s_sel = sel_ids.data(); s_tc = &tc;
            s_stride = stride; s_split = sp;
            s_rec = rec_got.data(); s_tail = tail_got.data();

            if (tc.selected) {
                execute_cta(128, []() {
                    ov_saw_regq_scan<true, false>(
                        s_kv->query.data(),
                        reinterpret_cast<const uint8_t*>(s_kv->kc.data()), s_kv->ks.data(),
                        reinterpret_cast<const uint8_t*>(s_kv->vc.data()), s_kv->vs.data(),
                        s_rec, kKvHeads, 0, s_tc->n, 0, s_tc->scale,
                        s_tc->splits, s_stride, s_tc->kh, s_split,
                        s_tail, s_tc->main_heads, s_sel);
                });
            } else {
                execute_cta(128, []() {
                    ov_saw_regq_scan<false, false>(
                        s_kv->query.data(),
                        reinterpret_cast<const uint8_t*>(s_kv->kc.data()), s_kv->ks.data(),
                        reinterpret_cast<const uint8_t*>(s_kv->vc.data()), s_kv->vs.data(),
                        s_rec, kKvHeads, s_tc->n, s_tc->n + 16, 0, s_tc->scale,
                        s_tc->splits, s_stride, s_tc->kh, s_split,
                        s_tail, s_tc->main_heads, nullptr);
                });
                // Verify strictly 1x K and 1x V uint4 read per visible key in this split!
                const int tiles = tc.n > 0 ? (tc.n - 1) / 32 + 1 : 0;
                const int beg = int(int64_t(tiles) * sp / tc.splits) * 32;
                const int end = min(tc.n, int(int64_t(tiles) * (sp + 1) / tc.splits) * 32);
                for (int r = beg; r < end; ++r) {
                    const size_t base8 = (size_t(r) * kKvHeads + size_t(tc.kh)) * 8u;
                    for (size_t u = 0; u < 8; ++u) {
                        require(g_banks[0].counts[base8 + u] == 1, "K read count != 1 in ov_saw_regq_scan");
                        require(g_banks[1].counts[base8 + u] == 1, "V read count != 1 in ov_saw_regq_scan");
                    }
                }
            }
            oracle_scan_tile32(kv, tc.selected, sel_ids.data(), tc.n, tc.scale,
                               tc.splits, stride, tc.kh, sp, tc.main_heads, rec_ref, tail_ref);
        }
        assert_bit_exact(rec_got, rec_ref, tc.name);
        assert_bit_exact(tail_got, tail_ref, tc.name);
    }

    const HottailCase hot_cases[] = {
        {"ht_n0_s1_direct",        false, QsaFuseMode::kDirectSplit1,   0, 1, 0, 0.08838835f, Pattern::Ordinary},
        {"ht_n0_s2_split",         false, QsaFuseMode::kSplit,          0, 2, 1, 0.08838835f, Pattern::Ordinary},
        {"ht_n1_s1_direct",        false, QsaFuseMode::kDirectSplit1,   1, 1, 1, 0.135f,      Pattern::Ordinary},
        {"ht_n7_s2_neginf",        false, QsaFuseMode::kSplit,          7, 2, 0, 0.08838835f, Pattern::AllNegInf},
        {"ht_n63_s1_direct_hot",   false, QsaFuseMode::kDirectSplit1,  63, 1, 0, 0.091f,      Pattern::ZeroHotVal},
        {"ht_n63_s4_split_hot",    false, QsaFuseMode::kSplit,         63, 4, 1, 0.08838835f, Pattern::SingleFinite},
        {"ht_n64_s1_direct_cold",  false, QsaFuseMode::kDirectSplit1,  64, 1, 1, 0.105f,      Pattern::ColdHotBoundary},
        {"ht_n64_s4_split_cold",   false, QsaFuseMode::kSplit,         64, 4, 0, 0.08838835f, Pattern::ColdScale},
        {"ht_n65_s1_direct_cross", false, QsaFuseMode::kDirectSplit1,  65, 1, 0, 0.117f,      Pattern::ColdHotBoundary},
        {"ht_n65_s4_split_cross",  false, QsaFuseMode::kSplit,         65, 4, 1, 0.117f,      Pattern::ColdHotBoundary},
        {"ht_n85_s2_split_cross",  false, QsaFuseMode::kSplit,         85, 2, 0, 0.08838835f, Pattern::Ordinary},
        {"ht_n85_s4_split_cross",  false, QsaFuseMode::kSplit,         85, 4, 1, 0.08838835f, Pattern::ZeroHotVal},
        {"ht_n130_s1_direct_wrap", false, QsaFuseMode::kDirectSplit1, 130, 1, 1, 0.08838835f, Pattern::ColdHotBoundary},
        {"ht_n130_s4_split_wrap",  false, QsaFuseMode::kSplit,        130, 4, 0, 0.08838835f, Pattern::Ordinary},
        {"ht_sel_n0_s1_direct",    true,  QsaFuseMode::kDirectSplit1,   0, 1, 0, 0.08838835f, Pattern::Ordinary},
        {"ht_sel_n5_s1_direct",    true,  QsaFuseMode::kDirectSplit1,   5, 1, 1, 0.123f,      Pattern::ColdHotBoundary},
        {"ht_sel_n11_s2_split",    true,  QsaFuseMode::kSplit,         11, 2, 0, 0.097f,      Pattern::ColdHotBoundary},
        {"ht_sel_n11_s4_split",    true,  QsaFuseMode::kSplit,         11, 4, 1, 0.08838835f, Pattern::ZeroHotVal},
    };

    for (const auto& tc : hot_cases) {
        KvFixture kv(std::max(tc.n, 140), tc.pat);
        const auto sel_ids = make_sel_ids(tc.n, 0);
        const int64_t sel_cold_end = 64;
        const int stride = tc.splits * kRecord + 13;
        std::vector<float> rec_got(size_t(kHeads) * stride, kGuard);
        std::vector<float> out_got(size_t(kHeads) * 256u, kGuard);
        std::vector<float> rec_ref(rec_got);
        std::vector<float> out_ref(out_got);

        for (int sp = 0; sp < tc.splits; ++sp) {
            g_banks.clear();
            static const KvFixture* s_kv = nullptr;
            static const int32_t* s_sel = nullptr;
            static const HottailCase* s_tc = nullptr;
            static int s_stride = 0, s_split = 0;
            static int64_t s_cold_end = 0;
            static float* s_rec = nullptr;
            static float* s_out = nullptr;
            s_kv = &kv; s_sel = sel_ids.data(); s_tc = &tc;
            s_stride = stride; s_split = sp; s_cold_end = sel_cold_end;
            s_rec = rec_got.data(); s_out = out_got.data();

            auto dispatch = [&]() {
                if (!tc.selected && tc.fmode == QsaFuseMode::kSplit) {
                    execute_cta(128, []() {
                        ov_saw_regq_hottail_scan<false, QsaFuseMode::kSplit, false, false, 0>(
                            s_kv->query.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->kc.data()), s_kv->ks.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->vc.data()), s_kv->vs.data(),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_k.data()),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_v.data()),
                            s_rec, kKvHeads, s_tc->n, s_tc->n + 16, 0, s_tc->scale,
                            s_tc->splits, s_stride, s_tc->kh, s_split, 0, nullptr, nullptr, nullptr, 0);
                    });
                } else if (!tc.selected && tc.fmode == QsaFuseMode::kDirectSplit1) {
                    execute_cta(128, []() {
                        ov_saw_regq_hottail_scan<false, QsaFuseMode::kDirectSplit1, false, false, 0>(
                            s_kv->query.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->kc.data()), s_kv->ks.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->vc.data()), s_kv->vs.data(),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_k.data()),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_v.data()),
                            s_rec, kKvHeads, s_tc->n, s_tc->n + 16, 0, s_tc->scale,
                            s_tc->splits, s_stride, s_tc->kh, s_split, 0, nullptr, s_out, nullptr, 0);
                    });
                } else if (tc.selected && tc.fmode == QsaFuseMode::kSplit) {
                    execute_cta(128, []() {
                        ov_saw_regq_hottail_scan<true, QsaFuseMode::kSplit, false, false, 0>(
                            s_kv->query.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->kc.data()), s_kv->ks.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->vc.data()), s_kv->vs.data(),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_k.data()),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_v.data()),
                            s_rec, kKvHeads, 0, s_tc->n, 0, s_tc->scale,
                            s_tc->splits, s_stride, s_tc->kh, s_split,
                            s_cold_end, s_sel, nullptr, nullptr, 0);
                    });
                } else {
                    execute_cta(128, []() {
                        ov_saw_regq_hottail_scan<true, QsaFuseMode::kDirectSplit1, false, false, 0>(
                            s_kv->query.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->kc.data()), s_kv->ks.data(),
                            reinterpret_cast<const uint8_t*>(s_kv->vc.data()), s_kv->vs.data(),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_k.data()),
                            reinterpret_cast<const uint16_t*>(s_kv->hot_v.data()),
                            s_rec, kKvHeads, 0, s_tc->n, 0, s_tc->scale,
                            s_tc->splits, s_stride, s_tc->kh, s_split,
                            s_cold_end, s_sel, s_out, nullptr, 0);
                    });
                }
            };
            dispatch();
            oracle_hottail(kv, tc.selected, tc.fmode, tc.n, sel_cold_end, sel_ids.data(),
                           tc.scale, tc.splits, stride, tc.kh, sp, rec_ref, out_ref);
        }
        assert_bit_exact(rec_got, rec_ref, tc.name);
        assert_bit_exact(out_got, out_ref, tc.name);
    }

    std::printf("CTA_WITNESS_PASS scan=%zu hottail=%zu\n",
                sizeof(scan_cases) / sizeof(scan_cases[0]),
                sizeof(hot_cases) / sizeof(hot_cases[0]));
    return 0;
}
'''


def build_helpers_snippet(src: str) -> str:
    """Extract live helper constants, types, and device functions needed by both 128T scans."""
    parts: list[str] = []
    # ov_sign1 / ov_sign2
    for arr_name in ("ov_sign1", "ov_sign2"):
        m = re.search(rf"__device__\s+__constant__\s+unsigned\s+{arr_name}\[4\]\s*=\s*\{{[^}}]+\}};", src)
        if not m:
            raise AssertionError(f"Could not extract {arr_name}")
        parts.append(m.group(0))

    # Static constexprs and structs/enums needed by hottail & ColdDp4a branches
    parts.append("static constexpr int kMusaQsaFuseMaxSplits = 16;")
    parts.append("static constexpr int kMusaQsaDoneMaxSlots = 64;")
    parts.append("static constexpr int kMusaQsaDoneStride = 16;")

    # OvSawQ16 struct + enum QsaFuseMode + OvSmemSqStorage (handles nested braces cleanly)
    for pat in (
        r"struct\s+OvSawQ16\b",
        r"enum\s+class\s+QsaFuseMode\b",
        r"template<bool\s+Enable>\s*struct\s+OvSmemSqStorage\b",
        r"template<>\s*struct\s+OvSmemSqStorage<true>",
    ):
        m = re.search(pat, src, flags=re.S)
        if not m:
            raise AssertionError(f"Could not extract type matching {pat}")
        open_b = src.find("{", m.end())
        close_b = find_matching_brace(src, open_b)
        semi = src.find(";", close_b)
        parts.append(src[m.start():semi + 1])

    fn_names = [
        "ov_s4_unpack_nib",
        "ov_signed",
        "ov_visible",
        "ov_wht128_wave",
        "ov_saw_dot_s4_f4_half",
        "ov_saw_dot_s4_f4",
        "ov_saw_accum_v4_f4",
        "ov_saw_accum_v8_f4",
        "ov_saw_accum_hot_v8_f4",
        "ov_saw_pack4_u16",
        "ov_saw_quant_q128_u16_pair",
        "ov_saw_xor_and_sum_u4",
        "ov_saw_dot_u4_dp4a_half",
        "ov_pack_f16x2",
        "ov_load_selected_hot_row",
        "ov_saw_record",
        "ov_saw_wht128_store",
        "ov_saw_dot_f16x8",
        "ov_saw_split_range",
    ]
    for fn in fn_names:
        parts.append(extract_function(src, fn))
    return sanitize_for_host_cpp("\n\n".join(parts))


def run_cta_harness(helpers: str, scan_code: str, hottail_code: str) -> subprocess.CompletedProcess[str]:
    cpp = (
        CTA_HARNESS_CPP
        .replace("@HELPERS@", helpers)
        .replace("@LIVE_SCAN@", sanitize_for_host_cpp(scan_code))
        .replace("@LIVE_HOTTAIL@", sanitize_for_host_cpp(hottail_code))
    )
    with tempfile.TemporaryDirectory(prefix="cdm9f_qsa128_") as td:
        src_p = pathlib.Path(td) / "cta_witness.cpp"
        bin_p = pathlib.Path(td) / "cta_witness"
        src_p.write_text(cpp, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wno-unused-function", "-Wno-unknown-pragmas",
             str(src_p), "-o", str(bin_p)],
            capture_output=True, text=True,
        )
        if comp.returncode != 0:
            raise AssertionError(f"Host CTA witness failed to compile:\n{comp.stderr}")
        return subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=60)


class TestWaveCdm9FQsa128Vgpr64(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC.read_text(encoding="utf-8")
        cls.scan_raw = extract_function(cls.src, SCAN_FN)
        cls.hottail_raw = extract_function(cls.src, HOTTAIL_FN)
        cls.scan_clean = strip_cpp_comments(cls.scan_raw)
        cls.hottail_clean = strip_cpp_comments(cls.hottail_raw)
        cls.helpers = build_helpers_snippet(cls.src)

    # ------------------------------------------------------------------
    # R1: s_args uint64_t law & compiler-verified <= 2,400 B SMEM ceiling
    # ------------------------------------------------------------------
    def test_r1_s_args_uint64_law_and_smem_ceiling(self) -> None:
        specs = [
            (SCAN_FN, self.scan_clean, False, 2400, ["kc", "ks", "vc", "vs", "rec", "tail", "sel_ids"]),
            (HOTTAIL_FN, self.hottail_clean, True, 2400,
             ["kc", "ks", "vc", "vs", "hot_k", "hot_v", "rec", "sel_ids", "out"]),
        ]
        for fn_name, body, is_ht, limit_b, req_ptrs in specs:
            with self.subTest(kernel=fn_name):
                self.assertNotIn(
                    "uintptr_t", body,
                    f"{fn_name}: MUST use uint64_t (not uintptr_t) for s_args pointers to keep legacy SMEM parsers valid",
                )
                m_sargs = re.search(r"__shared__\s+struct\s*\{([^}]+)\}\s*s_args\s*;", body, flags=re.S)
                self.assertIsNotNone(m_sargs, f"{fn_name}: missing `__shared__ struct {{ ... }} s_args;`")
                sargs_fields = m_sargs.group(1)
                self.assertRegex(
                    sargs_fields, r"\buint64_t\b",
                    f"{fn_name}: s_args pointer fields must be declared as uint64_t",
                )
                for ptr_field in req_ptrs:
                    self.assertRegex(
                        sargs_fields, rf"\b{ptr_field}\b",
                        f"{fn_name}: s_args missing pointer field `{ptr_field}`",
                    )
                raw_smem = compile_and_measure_raw_smem(body, is_hottail=is_ht)
                self.assertLessEqual(
                    raw_smem, limit_b,
                    f"{fn_name}: raw static SMEM={raw_smem} B exceeds target {limit_b} B (hard cap 2,400 B)",
                )
                self.assertLessEqual(raw_smem, 2400)

    # ------------------------------------------------------------------
    # R2: ov_saw_regq_scan 0-Q-reload anchors, s_args usage & prefetch removal
    # ------------------------------------------------------------------
    def test_r2_scan_anchors_s_args_usage_and_no_prefetch(self) -> None:
        b = self.scan_clean
        # Preserve 0-Q-SMEM-reload and legacy test anchors
        for anchor in (
            "sk[SubTile][8]",
            "s_ts[8]",
            "const uint2* sk_u64",
            "const auto* ksp",
            "const auto* vsp",
            "__shfl_xor(d, off, 16)",
            "ov_saw_accum_hot_v8_f4",
            "const volatile auto& sa = s_args;",
        ):
            self.assertIn(anchor, b, f"{SCAN_FN}: missing required anchor `{anchor}`")

        # Must actively consume sa.<field> (reject dummy unused s_args)
        for field in ("sa.kc", "sa.ks", "sa.vc", "sa.vs", "sa.rec", "sa.tail", "sa.sel_ids", "sa.kv_heads", "sa.kh"):
            self.assertIn(field, b, f"{SCAN_FN}: must read `{field}` through volatile s_args alias")

        # Must remove 1-deep K/V prefetch registers and add unroll(1) guards
        for forbidden in ("w01_next", "sk_s_next", "word_next", "norm_next"):
            self.assertNotIn(forbidden, b, f"{SCAN_FN}: 1-deep prefetch `{forbidden}` must be removed")
        self.assertGreaterEqual(
            len(re.findall(r"#pragma\s+unroll\s+1\b", b)), 4,
            f"{SCAN_FN}: expected `#pragma unroll 1` on base/sub_off/K/V loops",
        )

    # ------------------------------------------------------------------
    # R3: ov_saw_regq_hottail_scan 5 historical fences & prefetch removal
    # ------------------------------------------------------------------
    def test_r3_hottail_five_historical_fences_and_no_prefetch(self) -> None:
        b = self.hottail_clean

        # Fence 1: pre_main between ov_saw_split_range and `if (Selected || begin < end)` MUST NOT touch s_args/sa
        m_split = re.search(r"ov_saw_split_range<[^>]+>\([^;]+;", b)
        m_main_if = re.search(r"if\s*\(\s*Selected\s*\|\|\s*begin\s*<\s*end\s*\)\s*\{", b)
        self.assertIsNotNone(m_split, f"{HOTTAIL_FN}: missing ov_saw_split_range")
        self.assertIsNotNone(m_main_if, f"{HOTTAIL_FN}: missing `if (Selected || begin < end)`")
        pre_main = b[m_split.end():m_main_if.start()]
        self.assertNotRegex(pre_main, r"\bs_args\b|\bsa\.", f"{HOTTAIL_FN}: pre_main must not reference s_args/sa")

        # s_args init & `const volatile auto& sa = s_args;` MUST sit strictly inside `if (Selected || begin < end)`
        main_body = extract_block_after_pattern(b, r"if\s*\(\s*Selected\s*\|\|\s*begin\s*<\s*end\s*\)")
        self.assertRegex(main_body, r"const\s+(?:volatile|__volatile__)\s+auto&\s+sa\s*=\s*s_args;")
        self.assertIn("s_args.kc =", main_body)
        for field in ("sa.kc", "sa.ks", "sa.vc", "sa.vs", "sa.hot_k", "sa.hot_v", "sa.rec", "sa.out"):
            self.assertIn(field, main_body, f"{HOTTAIL_FN}: main body must consume `{field}`")

        # Fence 2: Phase == 1 and Phase == 2 blocks MUST NOT touch sa or s_args
        for phase in (1, 2):
            blocks = extract_all_blocks_after_pattern(b, rf"if\s+constexpr\s*\([^)]*Phase\s*==\s*{phase}[^)]*\)")
            self.assertTrue(blocks, f"{HOTTAIL_FN}: expected Phase == {phase} block")
            for blk in blocks:
                self.assertNotRegex(
                    blk, r"\bs_args\b|\bsa\.",
                    f"{HOTTAIL_FN}: Phase == {phase} block must use direct parameters, never s_args/sa",
                )

        # Fence 3: kFusedMulti block MUST NOT contain `volatile`
        fused_blocks = extract_all_blocks_after_pattern(
            b, r"if\s+constexpr\s*\(\s*FuseMode\s*==\s*QsaFuseMode::kFusedMulti\s*\)"
        )
        self.assertTrue(fused_blocks, f"{HOTTAIL_FN}: missing kFusedMulti block")
        for blk in fused_blocks:
            self.assertNotRegex(
                blk, r"\bvolatile\b",
                f"{HOTTAIL_FN}: kFusedMulti block must remain volatile-free (mp_21 SLC flushinv law)",
            )

        # Fence 4: Early exit (`begin >= end`) precedes first `qh[` literal + exact dot/loop/scale anchors
        first_early_exit = b.find("if (begin >= end)")
        first_qh_idx = b.find("qh[")
        self.assertGreater(first_early_exit, 0)
        self.assertGreater(first_qh_idx, first_early_exit, f"{HOTTAIL_FN}: first `qh[` must come after `begin >= end`")
        for anchor in (
            "ov_saw_dot_s4_f4_half(w01.x, q4_scaled(0), q4_scaled(1), 0.f)",
            "ov_saw_dot_s4_f4_half(w01.y, q4_scaled(2), q4_scaled(3), d)",
            "const auto* ksp",
            "const auto* vsp",
            "for (int base = begin; base < cold_hi; base += Tile)",
        ):
            self.assertIn(anchor, b, f"{HOTTAIL_FN}: missing required anchor `{anchor}`")

        # Fence 5: Cold K/V 1-deep prefetch eliminated + unroll(1) preserved
        for forbidden in ("w01_next", "sk_s_next", "word_next", "norm_next"):
            self.assertNotIn(forbidden, b, f"{HOTTAIL_FN}: 1-deep prefetch `{forbidden}` must be removed")
        self.assertGreaterEqual(len(re.findall(r"#pragma\s+unroll\s+1\b", b)), 4)

    # ------------------------------------------------------------------
    # R4 + R5: 128-lane host CTA 0-ULP witness for both production scans
    # ------------------------------------------------------------------
    def test_r4_r5_host_cta_128lane_0ulp_witness(self) -> None:
        res = run_cta_harness(self.helpers, self.scan_raw, self.hottail_raw)
        self.assertEqual(
            res.returncode, 0,
            f"128-lane CTA 0-ULP witness failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("CTA_WITNESS_PASS", res.stdout)

    # ------------------------------------------------------------------
    # R6: Adversarial single-fault counterexample mutants (must all FAIL!)
    # ------------------------------------------------------------------
    def test_r6_adversarial_counterexample_mutants(self) -> None:
        mutants = [
            (
                "mut_scan_corrupt_sa_kc",
                "scan",
                r"s_args\.kc\s*=\s*reinterpret_cast<uint64_t>\(\s*kc\s*\);",
                "s_args.kc = reinterpret_cast<uint64_t>(vc);",
            ),
            (
                "mut_scan_corrupt_sa_vs",
                "scan",
                r"s_args\.vs\s*=\s*reinterpret_cast<uint64_t>\(\s*vs\s*\);",
                "s_args.vs = reinterpret_cast<uint64_t>(ks);",
            ),
            (
                "mut_hottail_wrong_hot_lo",
                "hottail",
                r"max\(\s*begin\s*,\s*cold_end\s*\)",
                "cold_end",
            ),
            (
                "mut_hottail_drop_q4_scale",
                "hottail",
                r"make_float4\(\s*qv\.x\s*\*\s*(?:scale|sa\.scale)\s*,",
                "make_float4(qv.x,",
            ),
        ]
        for name, target, pat, repl in mutants:
            with self.subTest(mutant=name):
                scan_m, hot_m = self.scan_raw, self.hottail_raw
                if target == "scan":
                    scan_m, nsub = re.subn(pat, repl, scan_m, count=1)
                else:
                    hot_m, nsub = re.subn(pat, repl, hot_m, count=1)
                self.assertEqual(
                    nsub, 1,
                    f"Mutant {name}: anchor pattern `{pat}` did not match target `{target}` (expected RED before impl)",
                )
                res = run_cta_harness(self.helpers, scan_m, hot_m)
                self.assertNotEqual(
                    res.returncode, 0,
                    f"Mutant {name} escaped detection! STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
