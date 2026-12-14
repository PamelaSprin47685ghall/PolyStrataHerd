#!/usr/bin/env python3
"""Wave CDM-9F-U4 adversarial QA suite (R1-R4) for subr2 U4 MoE GU/DOWN <= 48 VGPR.

Ordered requirements (N = 4):
  R1: GU subr2 (`imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel`) VGPR48 static
      contract + compiler-verified 0 B SMEM growth + legacy anchor preservation +
      runtime deferred high-half X load timing witness.
  R2: DOWN subr2 (`imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel`)
      unified `SERIAL_TILE` static contract (including `HAS_SHARED=false` and
      `PREQUANT_H=true`) + compiler-verified 0 B SMEM growth + legacy anchors.
  R3: Live-extracted 256-lane ucontext CTA simulator (reverse-warp schedule, divergent
      barrier/shuffle detector, exact weight/activation/prequant read audit, canary
      sentinel) executing Constrained Combinatorial Testing (CCT) matrices with
      bit-exact 0-ULP comparison against independent mathematical reference oracles.
  R4: Adversarial single-fault mutant suite proving every targeted shortcut/bug is
      caught with non-zero exit and exact diagnostic.
"""

import os
import pathlib
import re
import subprocess
import tempfile
import unittest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
EXPERTS = SRC / "imma_u4_experts.hip"
GU = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
DOWN = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
QUANT = "u4_quant_h512_256t"
BLK_MAX = "u4_block_max_256_shfl"
BLK_SUM = "u4_block_sum_256_shfl"

PUBLISH_RE = re.compile(r"\bs_ti_u\.selected\s*=\s*\{[^{}]*\};", re.S)


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def host_sanitized_source(text: str) -> str:
    # Host x86_64 g++ does not accept mp_21's "+R" register constraint.
    clean = strip_comments(text)
    return re.sub(r'asm\s+volatile\s*\(\s*""[^;]*\)\s*;', "", clean)


def find_matching(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    raise AssertionError(f"Unclosed {open_ch} at offset {open_pos}")


def extract_definition(text: str, name: str) -> str:
    m = re.search(
        rf"(?m)^(?:template\s*<[^\n]+>\s*\n)?(?:__device__|__global__|struct)[^{{;]*?\b{re.escape(name)}\b[^{{;]*?\{{",
        text,
    )
    if m is None:
        raise AssertionError(f"Missing definition: {name}")
    end = find_matching(text, m.end() - 1, "{", "}")
    return text[m.start() : end + 1] + (";" if m.group().lstrip().startswith("struct") else "")


def extract_fn_body(fn_text: str) -> str:
    lb = fn_text.index("{")
    rb = find_matching(fn_text, lb, "{", "}")
    return fn_text[lb + 1 : rb]


def extract_for_loop(body: str, cond_pattern: str):
    for m in re.finditer(r"\bfor\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        hdr = body[lp + 1 : rp]
        if not re.search(cond_pattern, hdr):
            continue
        rest_i = rp + 1
        while rest_i < len(body) and body[rest_i].isspace():
            rest_i += 1
        if rest_i >= len(body) or body[rest_i] != "{":
            continue
        rb = find_matching(body, rest_i, "{", "}")
        pre = body[max(0, m.start() - 80) : m.start()]
        unroll1 = bool(re.search(r"#pragma\s+unroll\s+1\b", pre))
        return m.start(), rb + 1, hdr, body[rest_i + 1 : rb], unroll1
    return None


def extract_if_block(body: str, cond_pattern: str):
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        cond = body[lp + 1 : rp]
        if not re.search(cond_pattern, cond):
            continue
        rest_i = rp + 1
        while rest_i < len(body) and body[rest_i].isspace():
            rest_i += 1
        if rest_i >= len(body) or body[rest_i] != "{":
            continue
        rb = find_matching(body, rest_i, "{", "}")
        return m.start(), rb + 1, cond, body[rest_i + 1 : rb]
    return None


def find_top_level_syncthreads(region: str):
    hits = []
    depth = 0
    i = 0
    n = len(region)
    while i < n:
        ch = region[i]
        if ch == "{":
            depth += 1
            i += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            i += 1
        elif depth == 0 and region.startswith("__syncthreads", i):
            m = re.match(r"__syncthreads\s*\(\s*\)\s*;", region[i:])
            if m:
                hits.append(i)
                i += m.end()
                continue
            i += 1
        else:
            i += 1
    return hits


def extract_shared_decls(body: str):
    """Extract all `__shared__` declarations verbatim along with their declared names."""
    decls = []
    pos = 0
    pat = re.compile(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\b")
    while True:
        m = pat.search(body, pos)
        if m is None:
            break
        start = m.start()
        i = m.end()
        depth = 0
        while i < len(body):
            ch = body[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                stmt = body[start : i + 1]
                # Extract variable identifier right before `[...];` or `;`
                tail = re.sub(r"\[[^\[\]]*\]", "", stmt[:-1]).rstrip()
                nm = re.search(r"([A-Za-z_]\w*)\s*$", tail)
                if nm is None:
                    raise AssertionError(f"Cannot parse __shared__ name from: {stmt}")
                decls.append((nm.group(1), stmt))
                pos = i + 1
                break
            i += 1
        else:
            raise AssertionError(f"Unterminated __shared__ declaration at {start}")
    return decls


def probe_smem_via_cpp(body: str, r_values, extra_constexprs):
    """Compile actual __shared__ declarations with host c++ for exact 64-bit sizeof."""
    decls = extract_shared_decls(body)
    names = [nm for nm, _ in decls]
    stripped_decls = [re.sub(r"\b__shared__\b", "", stmt) for _, stmt in decls]
    lines = [
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <iostream>",
        "template <int R>",
        "void probe() {",
    ]
    for c in extra_constexprs:
        lines.append(f"    {c}")
    for sd in stripped_decls:
        lines.append(f"    {sd}")
    lines.append("    size_t total = 0;")
    for nm in names:
        lines.append(f"    total += sizeof({nm});")
    lines.append('    std::cout << R << " " << total << " " << sizeof(s_ti_u) << " " << sizeof(s_ti_u.selected) << "\\n";')
    lines.append("}")
    lines.append("int main() {")
    for rv in r_values:
        lines.append(f"    probe<{rv}>();")
    lines.append("    return 0;")
    lines.append("}")
    code = "\n".join(lines) + "\n"
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "smem_probe"
        built = subprocess.run(
            ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
            input=code,
            text=True,
            capture_output=True,
            timeout=20,
        )
        if built.returncode != 0:
            raise AssertionError(f"SMEM probe compile failed:\n{built.stderr}\n--- CODE ---\n{code}")
        ran = subprocess.run([str(exe)], text=True, capture_output=True, timeout=10)
        if ran.returncode != 0:
            raise AssertionError(f"SMEM probe run failed:\n{ran.stderr}")
    out = {}
    for line in ran.stdout.strip().splitlines():
        rv, tot, sti, sel = map(int, line.split())
        out[rv] = {"total": tot, "s_ti_u": sti, "selected": sel, "names": names}
    return out


def extract_selected_struct_body(fn_body: str) -> str:
    m = re.search(r"\bstruct\s*\{", fn_body)
    # Specifically locate `struct { ... } selected;` inside `s_ti_u`
    u_m = re.search(r"__shared__\s+union\s*\{", fn_body)
    # Find the union named `s_ti_u`
    for um in re.finditer(r"union\s*\{", fn_body):
        rb = find_matching(fn_body, um.end() - 1, "{", "}")
        after = fn_body[rb + 1 : rb + 40]
        if re.match(r"\s*s_ti_u\s*;", after):
            ubody = fn_body[um.end() : rb]
            for sm in re.finditer(r"\bstruct\s*\{", ubody):
                srb = find_matching(ubody, sm.end() - 1, "{", "}")
                safter = ubody[srb + 1 : srb + 30]
                if re.match(r"\s*selected\s*;", safter):
                    return ubody[sm.end() : srb]
    raise AssertionError("Missing `s_ti_u.selected` struct")


def mutate_once(body: str, pattern: str, replacement: str, label: str) -> str:
    out, count = re.subn(pattern, replacement, body, count=1)
    if count != 1:
        raise AssertionError(f"{label}: expected 1 match for `{pattern}`, got {count}")
    return out


def extract_pass0_swap_block(region: str):
    """Locate the top-level `if (pass == 0) { ... sm.sx ... }` page-swap block (skipping k-loop `else if`)."""
    for m in re.finditer(r"(?<!else\s)\bif\s*\(\s*pass\s*==\s*0\s*\)\s*\{", region):
        lb = m.end() - 1
        rb = find_matching(region, lb, "{", "}")
        blk = region[lb + 1 : rb]
        if "sm.sx" in blk:
            return m.start(), rb + 1, "pass == 0", blk
    return None


def instrument_ptr_reads(body: str, root_names, helper_fn: str) -> str:
    """Discover local pointer aliases (declared or reassigned) derived from root_names and wrap `[idx]` reads."""
    aliases = set(root_names)
    changed = True
    while changed:
        changed = False
        # 1. Match `const T* [const] alias = ...root...;`
        for m in re.finditer(
            r"\bconst\s+(?:uint32_t|float)\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)\s*=([^;]+);",
            body,
        ):
            var, rhs = m.group(1), m.group(2)
            if var not in aliases and any(re.search(rf"\b{re.escape(a)}\b", rhs) for a in aliases):
                aliases.add(var)
                changed = True
        # 2. Match plain reassignment `alias = ...root...;` (e.g. `hu_p = sel.h_u32_preq;`)
        for m in re.finditer(
            r"(?m)^\s*([A-Za-z_]\w*)\s*=(?!=)([^;\n]+);",
            body,
        ):
            var, rhs = m.group(1), m.group(2)
            if "[" in rhs or var in aliases:
                continue
            if any(re.search(rf"\b{re.escape(a)}\b", rhs) for a in aliases):
                aliases.add(var)
                changed = True
    # Only wrap subscripts inside the function body (after parameter list `{`)
    lb = body.index("{")
    head, inner = body[: lb + 1], body[lb + 1 :]
    alt = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    # Match `sel.x_u32[...]` or `s_ti_u.selected.x_u32[...]` or `alias[...]`
    pat = re.compile(
        rf"(?<!\.)(?<![A-Za-z0-9_])((?:(?:sel|s_ti_u\.selected)\.)?(?:{alt}))\s*\[([^\[\]\n]+)\]"
    )

    def repl(m):
        base, idx = m.group(1), m.group(2)
        return f"{helper_fn}(({base}) + ({idx}))"

    return head + pat.sub(repl, inner)


def trace_routes_and_publish(body: str) -> str:
    body = re.sub(r"\bd_slots_layer\[([^\[\]\n]+)\]", r"read_slot(d_slots_layer, \1)", body)
    return PUBLISH_RE.sub(lambda m: "record_publish();\n            " + m[0], body)


def remove_retirement_barrier(body: str, label: str) -> str:
    pub = PUBLISH_RE.search(body)
    if pub is None:
        raise AssertionError(f"{label}: missing s_ti_u.selected = {{ ... }};")
    barrier = "__syncthreads();"
    at = body.rfind(barrier, 0, pub.start())
    if at < 0:
        raise AssertionError(f"{label}: missing retirement __syncthreads() before selected publish")
    return body[:at] + body[at + len(barrier) :]


# =============================================================================
# Self-contained 256-lane ucontext CTA simulator + independent 0-ULP oracles
# =============================================================================
HOST_HARNESS = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
#define __expf expf
using std::max;
using std::min;

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kInWidth = 2048;
constexpr int kHiddenWidth = 512;
constexpr int kMaxOut = 2048;
constexpr float kCanary = -712345.25f;
constexpr float kGateOs = 0.317f;
constexpr float kUpOs = 1.073f;
constexpr float kDownOs = 0.629f;

struct Index { int x, y; } threadIdx{}, blockIdx{};
struct alignas(8) float2 { float x, y; };
struct uint4;
static const uint4* checked_weight(const uint4* src);
struct alignas(16) uint4 {
    uint32_t x, y, z, w;
    uint4() = default;
    uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : x(a), y(b), z(c), w(d) {}
    uint4(const uint4& v) { *this = v; }
    uint4& operator=(const uint4& v) {
        const uint4* p = checked_weight(&v);
        x = p->x; y = p->y; z = p->z; w = p->w;
        return *this;
    }
};
static_assert(sizeof(uint4) == 16);
static uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

constexpr size_t kCodeWords = size_t(kInWidth) * kHiddenWidth / 32u;
constexpr size_t kMetaStep = 2u * kMaxOut * sizeof(uint32_t) + sizeof(uint4);
constexpr size_t kStride = kCodeWords + 6u * kMetaStep / sizeof(uint4) + 16u * 256u;

static int __float2int_rn(float v) { return int(std::nearbyint(v)); }
static uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t sum) {
    for (int i = 0; i < 32; i += 8) sum += ((a >> i) & 255u) * ((b >> i) & 255u);
    return sum;
}
static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

enum class Phase { ready, barrier, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[16384];
    Phase phase = Phase::ready;
    uint32_t sent = 0, recv = 0;
    int key = 0;
};
struct Cta {
    std::array<Lane, kThreads> lanes;
    ucontext_t host{};
    void (*step)() = nullptr;
    std::exception_ptr error;
    std::array<int, kThreads> loads{};
};
static Cta* cta = nullptr;

static void suspend(Phase p, int key) {
    auto& l = cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &cta->host) == 0, "cannot suspend lane");
}
#define __syncthreads() suspend(Phase::barrier, __LINE__)

template <class T>
static T __shfl_xor_sync(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    require(mask == 0xffffffffu && off > 0 && off < kWarpSize, "invalid shuffle");
    auto& l = cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, sizeof(value));
    suspend(Phase::shuffle, off);
    std::memcpy(&value, &l.recv, sizeof(value));
    return value;
}

static void lane_entry() {
    try { cta->step(); } catch (...) { cta->error = std::current_exception(); }
    cta->lanes[threadIdx.x].phase = Phase::done;
}

static void execute(void (*step)()) {
    cta->step = step;
    cta->error = {};
    cta->loads.fill(0);
    for (auto& l : cta->lanes) {
        require(getcontext(&l.ctx) == 0, "cannot initialize lane");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }
    for (;;) {
        bool work = false;
        // Reverse warp order exposes missing WAR barriers immediately.
        for (int base = kThreads - kWarpSize; base >= 0 && !work; base -= kWarpSize) {
            auto* lanes = cta->lanes.data() + base;
            for (int l = 0; l < kWarpSize; ++l) {
                if (lanes[l].phase != Phase::ready) continue;
                threadIdx.x = base + l;
                require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "cannot resume lane");
                if (cta->error) std::rethrow_exception(cta->error);
                work = true;
            }
            bool shf = false;
            for (int l = 0; l < kWarpSize; ++l) shf = shf || lanes[l].phase == Phase::shuffle;
            if (!shf) continue;
            int off = lanes[0].key;
            for (int l = 0; l < kWarpSize; ++l) {
                require(lanes[l].phase == Phase::shuffle && lanes[l].key == off, "divergent warp shuffle");
            }
            for (int l = 0; l < kWarpSize; ++l) {
                lanes[l].recv = lanes[l ^ off].sent;
                lanes[l].phase = Phase::ready;
            }
            work = true;
        }
        if (work) continue;
        bool all_done = true, any_done = false, all_bar = true;
        for (const auto& l : cta->lanes) {
            all_done = all_done && l.phase == Phase::done;
            any_done = any_done || l.phase == Phase::done;
            all_bar = all_bar && l.phase == Phase::barrier;
        }
        if (all_done) return;
        require(!any_done && all_bar, "divergent CTA barrier");
        for (auto& l : cta->lanes) l.phase = Phase::ready;
    }
}

static unsigned h32(unsigned v) {
    v ^= v >> 16; v *= 0x7feb352du;
    v ^= v >> 15; v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

enum Mat { kGate = 0, kUp = 1, kDown = 2, kShGate = 3, kShUp = 4, kShDown = 5 };
enum Role { kRouted, kDuplicate, kSuppressed, kShared, kVacant, kUnregistered };

static int mat_cols(int m) { return (m == kDown || m == kShDown) ? kMaxOut : kHiddenWidth; }
static int mat_k(int m) { return (m == kDown || m == kShDown) ? kHiddenWidth : kInWidth; }
static int nibble_code(int m, int c, int j) {
    return int(h32(unsigned(m * 131071 + c * 977 + j * 13 + 7)) & 15u);
}
static float weight_scale(int m, int c) {
    const int s = int(h32(unsigned(m * 65537 + c * 251 + 19)) % 41u) - 20;
    return (s == 0 ? 11.0f : float(s)) * 0.0021f;
}
static size_t scale_off(int m) {
    const size_t slot = (m == kGate || m == kUp) ? 0u : (m == kDown ? 1u : size_t(m - 1));
    return (kCodeWords + slot * kMetaStep / sizeof(uint4)) * sizeof(uint4);
}
static size_t sum_off(int m) { return scale_off(m) + size_t(kMaxOut) * sizeof(uint32_t); }

struct Weights {
    std::vector<uint4> words;
    Weights() : words(6u * kStride, make_uint4(0, 0, 0, 0)) {
        for (int m = 0; m < 6; ++m) {
            uint4* dst = words.data() + size_t(m) * kStride;
            const int cols = mat_cols(m), kw = mat_k(m), ktiles = kw / 128;
            auto* sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst) + scale_off(m));
            auto* su = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(dst) + sum_off(m));
            for (int c = 0; c < cols; ++c) {
                sc[c] = weight_scale(m, c);
                uint32_t ws = 0;
                for (int j = 0; j < kw; ++j) ws += uint32_t(nibble_code(m, c, j));
                su[c] = ws;
                for (int kt = 0; kt < ktiles; ++kt) {
                    for (int lane = 0; lane < 4; ++lane) {
                        uint32_t q[4]{};
                        for (int qi = 0; qi < 4; ++qi) {
                            uint32_t w = 0;
                            for (int bi = 0; bi < 4; ++bi) {
                                const int j = kt * 128 + qi * 32 + lane * 4 + bi;
                                const uint32_t lo = uint32_t(nibble_code(m, c, j));
                                const uint32_t hi = uint32_t(nibble_code(m, c, j + 16));
                                w |= (lo | (hi << 4)) << (bi * 8);
                            }
                            q[qi] = w;
                        }
                        const size_t idx = (size_t(c / 64) * ktiles + kt) * 256u + size_t(c % 64) * 4u + lane;
                        dst[idx].x = q[0]; dst[idx].y = q[1]; dst[idx].z = q[2]; dst[idx].w = q[3];
                    }
                }
            }
        }
    }
    const uint8_t* bytes(int m) const { return reinterpret_cast<const uint8_t*>(words.data() + size_t(m) * kStride); }
};

struct Case {
    int r, n, count, bx, n_embd;
    Role role;
    bool has_shared, zeros, clamp, preq;
    float clamp_val;
};

static void ref_quant_h512(const float* row, uint32_t* out_u32, float& out_sc, uint32_t& out_su) {
    float am = 0.0f;
    for (int j = 0; j < kHiddenWidth; ++j) am = std::max(am, std::fabs(row[j]));
    out_sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint32_t su = 0u;
    for (int w = 0; w < 128; ++w) {
        uint32_t packed = 0u;
        for (int b = 0; b < 4; ++b) {
            uint32_t u = 128u;
            if (am > 0.0f) {
                int q = __float2int_rn(row[w * 4 + b] * inv);
                q = max(-127, min(127, q));
                u = uint32_t(q + 128);
            }
            packed |= (u << (b * 8));
            su += u;
        }
        out_u32[w] = packed;
    }
    out_su = su;
}

struct Inputs {
    Case c;
    const Weights& w;
    int rr = 0, by = 0;
    std::vector<const void*> slots;
    std::vector<int32_t> ids;
    std::vector<int> dest;
    std::vector<uint32_t> x;
    std::vector<float> xsc;
    std::vector<uint32_t> xsum;
    std::vector<float> route_gu, shared_gu;
    std::vector<float> route_h, sh_h, poison_h;
    std::vector<uint32_t> preq_u32;
    std::vector<float> preq_sc;
    std::vector<uint32_t> preq_su;
    std::vector<float> route_dn, shared_dn;

    Inputs(const Case& cs, const Weights& wt)
        : c(cs), w(wt), rr(cs.n * 8),
          slots(4, nullptr),
          ids(size_t(cs.r) * 8u, -1),
          x(size_t(cs.r) * 512u, 0u),
          xsc(size_t(cs.r) + 4u, 0.0f),
          xsum(size_t(cs.r) + 4u, 0u),
          route_gu(size_t(cs.r) * 8u * kHiddenWidth, kCanary),
          shared_gu(size_t(cs.r) * kHiddenWidth, kCanary),
          route_h(size_t(cs.r) * 8u * kHiddenWidth, 0.0f),
          sh_h(size_t(cs.r) * kHiddenWidth, 0.0f),
          poison_h(size_t(cs.r) * 8u * kHiddenWidth, std::numeric_limits<float>::quiet_NaN()),
          preq_u32(size_t(cs.n * 8 + cs.n) * 128u, 0u),
          preq_sc(size_t(cs.n * 8 + cs.n), 0.0f),
          preq_su(size_t(cs.n * 8 + cs.n), 0u),
          route_dn(size_t(cs.r) * 8u * size_t(cs.n_embd), kCanary),
          shared_dn(size_t(cs.r) * size_t(cs.n_embd), kCanary) {
        slots[0] = w.bytes(kGate);
        slots[1] = w.bytes(kGate);
        slots[2] = nullptr;
        slots[3] = w.bytes(kGate);
        for (int i = 0; i < rr; ++i) ids[i] = 3;

        const int sh_slots = c.has_shared ? ((c.n + 1) >> 1) : 0;
        if (c.role == kShared) {
            require(c.has_shared, "shared case requires has_shared=true");
            // Pick last shared CTA to test odd-n tail (cnt=1) when n is odd, full 2 when even.
            by = sh_slots - 1;
            const int r0 = by * 2;
            const int scnt = min(2, c.n - r0);
            for (int i = 0; i < scnt; ++i) dest.push_back(r0 + i);
        } else if (c.role == kRouted) {
            require(c.count >= 1 && c.count <= c.n, "routed count out of range");
            for (int k = 0; k < c.count; ++k) {
                const int tok = k;
                const int sl = (k * 3 + 1) & 7;
                const int a = tok * 8 + sl;
                ids[a] = 1;
                dest.push_back(a);
            }
            by = sh_slots + dest[0];
        } else if (c.role == kDuplicate) {
            // Same token holds eid=1 twice; CTA targeting second occurrence runs solo (cnt=1).
            ids[2] = 1;
            ids[5] = 1;
            dest.push_back(5);
            by = sh_slots + 5;
        } else if (c.role == kSuppressed) {
            // Earlier token owns eid=1; later token's first occurrence must early-return.
            ids[1] = 1;
            ids[8 + 3] = 1;
            by = sh_slots + (8 + 3);
        } else if (c.role == kVacant) {
            ids[3] = -1;
            by = sh_slots + 3;
        } else if (c.role == kUnregistered) {
            ids[4] = 2; // slots[2] == nullptr
            by = sh_slots + 4;
        }

        // Fill X with distinct low-half (w < 256) vs high-half (w >= 256) patterns so
        // any low/high offset mixup or cross-token scale bug triggers immediate mismatch.
        for (int t = 0; t < c.r; ++t) {
            const bool zrow = c.zeros && (t == 0 || t == c.n - 1);
            xsc[t] = zrow ? 0.0f : (0.017f + 0.0091f * float(t + 1));
            uint32_t su = 0u;
            for (int widx = 0; widx < 512; ++widx) {
                uint32_t word = 0u;
                for (int b = 0; b < 4; ++b) {
                    const uint32_t u = zrow
                        ? 128u
                        : uint32_t(128 + (int(h32(unsigned(t * 9973 + (widx >= 256 ? 77777 : 11111) + widx * 29 + b)) % 221u) - 110));
                    word |= (u << (b * 8));
                    su += u;
                }
                x[size_t(t) * 512u + widx] = word;
            }
            xsum[t] = su;
        }

        // Fill route_h and sh_h with completely distinct signatures (different sign & phase)
        // so base_off = is_sh ? rr : 0 mixups immediately explode in PREQUANT_H mode.
        auto fill_h = [&](std::vector<float>& buf, int nrows, unsigned salt, float sign_bias) {
            for (int r = 0; r < nrows; ++r) {
                const bool zrow = c.zeros && (r == 0 || (!dest.empty() && r == dest.back()));
                for (int j = 0; j < kHiddenWidth; ++j) {
                    if (zrow) {
                        buf[size_t(r) * kHiddenWidth + j] = 0.0f;
                    } else {
                        const int v = int(h32(salt + unsigned(r * 4099 + j * 17)) % 2001u) - 1000;
                        buf[size_t(r) * kHiddenWidth + j] = sign_bias * (float(v) * 0.0037f + 0.13f * float((r + 1) & 7));
                    }
                }
            }
        };
        fill_h(route_h, c.r * 8, 12345u, 1.0f);
        fill_h(sh_h, c.r, 987654u, -1.73f);

        // Pre-quantize layout: [0..rr-1] = routed rows, [rr..rr+n-1] = shared rows.
        for (int r = 0; r < rr; ++r) {
            ref_quant_h512(route_h.data() + size_t(r) * kHiddenWidth,
                           preq_u32.data() + size_t(r) * 128u, preq_sc[r], preq_su[r]);
        }
        for (int r = 0; r < c.n; ++r) {
            const int idx = rr + r;
            ref_quant_h512(sh_h.data() + size_t(r) * kHiddenWidth,
                           preq_u32.data() + size_t(idx) * 128u, preq_sc[idx], preq_su[idx]);
        }
    }

    bool is_sh() const { return c.role == kShared; }
    int k_tile() const { return is_sh() ? kShGate : kGate; }
    int chunk_count() const { return (int(dest.size()) + 1) / 2; }
};

static Inputs* g_in = nullptr;
static bool g_active = false;
static bool g_is_down = false;
static bool g_candidate = false;
static bool g_require_deferred_hi = false;
static std::vector<size_t> g_weights_read;
static std::vector<int> g_x_read;
static std::vector<int> g_preq_read;
static std::vector<int> g_h_quant;
static std::array<int, kThreads> g_slot_reads;
static int g_early_hi_x_reads = 0;

static const float* fault_const_xsc(const float* p) {
    static float bad[16];
    for (int i = 0; i < 16; ++i) bad[i] = p[0];
    return bad;
}

static const void* read_slot(const void* const* table, int eid) {
    const int want = (g_in->c.role == kUnregistered) ? 2 : 1;
    require(table == g_in->slots.data() && eid == want, "expert slot read used stale route ID");
    ++g_slot_reads[threadIdx.x];
    return table[eid];
}

[[maybe_unused]] static void record_publish() {
    if (!g_in->is_sh()) {
        require(std::all_of(g_slot_reads.begin(), g_slot_reads.end(), [](int v) { return v == 1; }),
                "selected overwrote route IDs before all lanes finished reading s_ti/d_slots_layer");
    }
}

static const uint4* checked_weight(const uint4* src) {
    if (!g_active) return src;
    const auto addr = reinterpret_cast<uintptr_t>(src);
    const auto base = reinterpret_cast<uintptr_t>(g_in->w.words.data());
    const auto bytes = g_in->w.words.size() * sizeof(uint4);
    if (addr < base || addr - base >= bytes) return src;
    require((addr - base) % sizeof(uint4) == 0, "unaligned uint4 weight read");
    const size_t idx = (addr - base) / sizeof(uint4);
    const int mat = int(idx / kStride);
    const size_t off = idx % kStride;
    const int bank = g_in->k_tile();
    const int tid = threadIdx.x;
    const int iter = cta->loads[tid]++;
    require(g_is_down ? mat == bank + 2 : (mat == bank || mat == bank + 1), "weight read wrong projection");
    require(off < kCodeWords, "weight read beyond packed codes");
    if (g_candidate && !g_is_down) {
        const int tile = iter % 16;
        const size_t expected = size_t(g_in->c.bx / 2 * 16 + tile) * 256u
                              + size_t(g_in->c.bx % 2 * 128 + (tid & 127));
        require(mat == bank + (tid >> 7), "GU half read wrong projection");
        require(off == expected, "GU pass weight address mismatch");
    }
    if (g_candidate && g_is_down) {
        const int step = iter % 8;
        const size_t expected = size_t((g_in->c.bx * 2 + step / 4) * 4 + step % 4) * 256u + size_t(tid);
        require(off == expected, "DOWN serial-tile weight address mismatch");
    }
    g_weights_read.push_back(size_t(mat) * kStride + off);
    return src;
}

static uint32_t read_x(const uint32_t* src) {
    if (!g_active || g_is_down) return *src;
    const auto addr = reinterpret_cast<uintptr_t>(src);
    const auto base = reinterpret_cast<uintptr_t>(g_in->x.data());
    const auto bytes = g_in->x.size() * sizeof(uint32_t);
    if (addr < base || addr - base >= bytes) return *src;
    const size_t word_idx = (addr - base) / sizeof(uint32_t);
    ++g_x_read[word_idx];
    if (g_candidate && (word_idx % 512u) >= 256u) {
        const int chunk_loads = cta->loads[threadIdx.x] % 16;
        if (chunk_loads < 8) {
            ++g_early_hi_x_reads;
            if (g_require_deferred_hi) {
                require(false, "GU SPLIT_PROJ preloaded high-half x_u32 before Pass 0 K-loop completed");
            }
        }
    }
    return *src;
}

static uint32_t read_preq(const uint32_t* src) {
    if (!g_active || !g_is_down) return *src;
    const auto addr = reinterpret_cast<uintptr_t>(src);
    const auto base = reinterpret_cast<uintptr_t>(g_in->preq_u32.data());
    const auto bytes = g_in->preq_u32.size() * sizeof(uint32_t);
    require(addr >= base && addr - base < bytes, "DOWN PREQUANT_H read out-of-range h_u32_preq");
    ++g_preq_read[(addr - base) / sizeof(uint32_t)];
    return *src;
}

static void record_quant(const float* ptr, int tid) {
    require(!g_in->c.preq, "DOWN PREQUANT_H=true unexpectedly invoked inline u4_quant_h512_256t");
    const auto& buf = g_in->is_sh() ? g_in->sh_h : g_in->route_h;
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    const auto base = reinterpret_cast<uintptr_t>(buf.data());
    const size_t pitch = kHiddenWidth * sizeof(float);
    require(addr >= base && addr - base < buf.size() * sizeof(float) && (addr - base) % pitch == 0,
            "DOWN quantized invalid H512 row");
    if (tid == 0) ++g_h_quant[(addr - base) / pitch];
}

@DEVICE@

static void equal_bits(const std::vector<float>& got, const std::vector<float>& want, const char* msg) {
    require(got.size() == want.size(), msg);
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            std::cerr << msg << " at idx=" << i << " got=" << got[i] << " want=" << want[i] << '\n';
            require(false, msg);
        }
    }
}

static void check_reads() {
    const auto& a = *g_in;
    const int bank = a.k_tile();
    std::vector<size_t> want_w;
    for (int ch = 0; ch < a.chunk_count(); ++ch) {
        if (g_is_down) {
            for (int col = a.c.bx * 128; col < (a.c.bx + 1) * 128; ++col) {
                for (int kt = 0; kt < 4; ++kt) for (int lane = 0; lane < 4; ++lane) {
                    want_w.push_back(size_t(bank + 2) * kStride + (size_t(col / 64) * 4 + kt) * 256u + (col % 64) * 4u + lane);
                }
            }
        } else {
            for (int m : {bank, bank + 1}) {
                for (int col = a.c.bx * 32; col < (a.c.bx + 1) * 32; ++col) {
                    for (int kt = 0; kt < 16; ++kt) for (int lane = 0; lane < 4; ++lane) {
                        want_w.push_back(size_t(m) * kStride + (size_t(col / 64) * 16 + kt) * 256u + (col % 64) * 4u + lane);
                    }
                }
            }
        }
    }
    std::sort(want_w.begin(), want_w.end());
    std::sort(g_weights_read.begin(), g_weights_read.end());
    require(g_weights_read == want_w, "weight address multiset mismatch");

    if (g_candidate) {
        const int want_slots = (!a.is_sh() && (!a.dest.empty() || a.c.role == kUnregistered)) ? 1 : 0;
        require(std::all_of(g_slot_reads.begin(), g_slot_reads.end(), [=](int v) { return v == want_slots; }),
                "expert slot table read count mismatch");
    }

    if (g_is_down) {
        if (a.c.preq) {
            require(std::all_of(g_h_quant.begin(), g_h_quant.end(), [](int v) { return v == 0; }),
                    "PREQUANT_H=true must not call inline quantizer");
            std::vector<int> want_preq(g_preq_read.size(), 0);
            const int boff = a.is_sh() ? a.rr : 0;
            for (int d : a.dest) {
                for (int w = 0; w < 128; ++w) ++want_preq[size_t(boff + d) * 128u + w];
            }
            require(g_preq_read == want_preq, "DOWN PREQUANT_H read multiset/base_off mismatch");
        } else {
            std::vector<int> want_q(g_h_quant.size(), 0);
            for (int d : a.dest) ++want_q[d];
            require(g_h_quant == want_q, "DOWN inline quantizer row count mismatch");
        }
    } else {
        std::vector<int> want_x(g_x_read.size(), 0);
        for (int d : a.dest) {
            const int tok = a.is_sh() ? d : (d / 8);
            for (int w = 0; w < 512; ++w) ++want_x[size_t(tok) * 512u + w];
        }
        require(g_x_read == want_x, "GU x_u32 activation read multiset mismatch");
    }
}

static void check_gu_output() {
    const auto& a = *g_in;
    std::vector<float> ref_r(a.route_gu.size(), kCanary), ref_s(a.shared_gu.size(), kCanary);
    auto& out = a.is_sh() ? ref_s : ref_r;
    const int m = a.k_tile();
    const float cl = a.c.clamp ? a.c.clamp_val : 0.0f;
    for (int d : a.dest) {
        const int tok = a.is_sh() ? d : (d / 8);
        for (int c = a.c.bx * 32; c < (a.c.bx + 1) * 32; ++c) {
            int g_acc = 0, u_acc = 0;
            for (int j = 0; j < kInWidth; ++j) {
                const int xv = int((a.x[size_t(tok) * 512u + j / 4] >> ((j & 3) * 8)) & 255u) - 128;
                g_acc += (nibble_code(m, c, j) - 8) * xv;
                u_acc += (nibble_code(m + 1, c, j) - 8) * xv;
            }
            float gv = float(g_acc) * ((weight_scale(m, c) * (a.is_sh() ? kGateOs : 1.0f)) * a.xsc[tok]);
            float uv = float(u_acc) * ((weight_scale(m + 1, c) * (a.is_sh() ? kUpOs : 1.0f)) * a.xsc[tok]);
            if (cl > 0.0f) {
                gv = fminf(gv, cl);
                uv = fminf(fmaxf(uv, -cl), cl);
            }
            out[size_t(d) * kHiddenWidth + c] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
    equal_bits(a.route_gu, ref_r, "GU routed output 0-ULP mismatch");
    equal_bits(a.shared_gu, ref_s, "GU shared output 0-ULP mismatch");
}

static void check_down_output() {
    const auto& a = *g_in;
    std::vector<float> ref_r(a.route_dn.size(), kCanary), ref_s(a.shared_dn.size(), kCanary);
    auto& out = a.is_sh() ? ref_s : ref_r;
    const auto& hbuf = a.is_sh() ? a.sh_h : a.route_h;
    const int m = a.k_tile() + 2;
    for (int d : a.dest) {
        const float* p = hbuf.data() + size_t(d) * kHiddenWidth;
        float sc = 0.0f;
        uint32_t su = 0u;
        uint32_t qwords[128];
        ref_quant_h512(p, qwords, sc, su);
        for (int c = a.c.bx * 128; c < (a.c.bx + 1) * 128; ++c) {
            int acc = 0;
            for (int j = 0; j < kHiddenWidth; ++j) {
                const int qv = int((qwords[j / 4] >> ((j & 3) * 8)) & 255u) - 128;
                acc += (nibble_code(m, c, j) - 8) * qv;
            }
            out[size_t(d) * size_t(a.c.n_embd) + c] =
                float(acc) * ((weight_scale(m, c) * (a.is_sh() ? kDownOs : 1.0f)) * sc);
        }
    }
    equal_bits(a.route_dn, ref_r, "DOWN routed output 0-ULP mismatch");
    equal_bits(a.shared_dn, ref_s, "DOWN shared output 0-ULP mismatch");
}

template <auto Kernel> static void call_gu() {
    auto& a = *g_in;
    const float cl = a.c.clamp ? a.c.clamp_val : 0.0f;
    Kernel(a.slots.data(), a.ids.data(), a.x.data(), a.xsc.data(), a.xsum.data(), a.route_gu.data(),
           0, kStride * sizeof(uint4), scale_off(kGate), sum_off(kGate), a.c.n, a.rr, cl,
           a.w.bytes(kShGate), scale_off(kShGate), sum_off(kShGate),
           a.w.bytes(kShUp), scale_off(kShUp), sum_off(kShUp),
           a.shared_gu.data(), cl, kGateOs, kUpOs);
}

template <auto Kernel> static void call_down() {
    auto& a = *g_in;
    // Poison h_buf / sh_h_buf with NaN when PREQUANT_H=true to catch any hidden fallback read!
    const float* rh = a.c.preq ? a.poison_h.data() : a.route_h.data();
    const float* sh = a.c.preq ? a.poison_h.data() : a.sh_h.data();
    const uint32_t* pu = a.c.preq ? a.preq_u32.data() : nullptr;
    const float* ps = a.c.preq ? a.preq_sc.data() : nullptr;
    const uint32_t* psu = a.c.preq ? a.preq_su.data() : nullptr;
    Kernel(a.slots.data(), a.ids.data(), rh, a.route_dn.data(),
           kStride * sizeof(uint4) * 2u, scale_off(kDown), sum_off(kDown), a.c.n_embd, a.c.n, a.rr,
           a.w.bytes(kShDown), scale_off(kShDown), sum_off(kShDown),
           sh, a.shared_dn.data(), kDownOs, pu, ps, psu);
}

static void run_case(const Case& c, const Weights& w, bool is_down, bool candidate, bool req_deferred, void (*step)()) {
    Inputs a(c, w);
    g_in = &a;
    g_is_down = is_down;
    g_candidate = candidate;
    g_require_deferred_hi = req_deferred;
    g_weights_read.clear();
    g_weights_read.reserve(size_t(a.chunk_count()) * 2048u);
    g_x_read.assign(a.x.size(), 0);
    g_preq_read.assign(a.preq_u32.size(), 0);
    g_h_quant.assign((a.is_sh() ? a.sh_h : a.route_h).size() / kHiddenWidth, 0);
    g_slot_reads.fill(0);
    g_early_hi_x_reads = 0;
    blockIdx = {c.bx, a.by};
    g_active = true;
    execute(step);
    g_active = false;
    check_reads();
    if (is_down) check_down_output(); else check_gu_output();
}

template <int R, bool Sh, bool Split>
static void dispatch_gu(const Case& c, const Weights& w, bool req_deferred) {
    run_case(c, w, false, Split, req_deferred, call_gu<&@GU@<R, Sh, Split>>);
}

template <int R, bool Sh, bool Ser, bool Preq>
static void dispatch_down(const Case& c, const Weights& w) {
    run_case(c, w, true, Ser, false, call_down<&@DOWN@<R, Sh, Ser, Preq>>);
}

static void run_cct_gu(const Weights& w, bool req_deferred) {
    // Table-driven CCT covering R x HAS_SHARED x SPLIT_PROJ x cnt x role x clamp x zeros x bx
    static constexpr Case kGuSplitCases[] = {
        {4, 4, 1,  0, 2048, kRouted,       false, true,  false, false, 0.0f},
        {4, 4, 2, 15, 2048, kRouted,       true,  false, true,  false, 7.0f},
        {4, 4, 3,  1, 2048, kRouted,       false, false, true,  false, 7.0f},
        {4, 4, 4, 15, 2048, kRouted,       true,  false, false, false, 0.0f},
        {8, 8, 3,  1, 2048, kRouted,       true,  false, true,  false, 7.0f},
        {8, 8, 4, 15, 2048, kRouted,       false, false, true,  false, 7.0f},
        {8, 7, 7, 15, 2048, kRouted,       true,  false, false, false, 0.0f},
        {8, 8, 8,  0, 2048, kRouted,       false, false, true,  false, 7.0f},
        {4, 3, 0, 15, 2048, kShared,       true,  false, true,  false, 7.0f},
        {8, 8, 0,  0, 2048, kShared,       true,  true,  false, false, 0.0f},
        {8, 8, 0, 15, 2048, kDuplicate,    true,  false, true,  false, 7.0f},
        {4, 4, 0,  1, 2048, kSuppressed,   false, false, false, false, 0.0f},
        {4, 3, 0, 15, 2048, kVacant,       false, false, false, false, 0.0f},
        {8, 7, 0,  1, 2048, kUnregistered, true,  false, false, false, 0.0f},
    };
    for (const auto& c : kGuSplitCases) {
        try {
            if (c.r == 4 &&  c.has_shared) dispatch_gu<4, true,  true>(c, w, req_deferred);
            if (c.r == 4 && !c.has_shared) dispatch_gu<4, false, true>(c, w, req_deferred);
            if (c.r == 8 &&  c.has_shared) dispatch_gu<8, true,  true>(c, w, req_deferred);
            if (c.r == 8 && !c.has_shared) dispatch_gu<8, false, true>(c, w, req_deferred);
        } catch (const std::exception&) {
            std::cerr << "[GU SPLIT] R=" << c.r << " n=" << c.n << " cnt=" << c.count
                      << " sh=" << c.has_shared << " role=" << c.role << " bx=" << c.bx << '\n';
            throw;
        }
    }
    // Legacy SPLIT_PROJ=false parity regression cases
    if (!req_deferred) {
        static constexpr Case kGuLegacyCases[] = {
            {4, 4, 3, 15, 2048, kRouted, true,  false, true,  false, 7.0f},
            {8, 8, 4,  0, 2048, kRouted, false, false, false, false, 0.0f},
            {4, 3, 0,  1, 2048, kShared, true,  false, true,  false, 7.0f},
        };
        for (const auto& c : kGuLegacyCases) {
            if (c.r == 4 &&  c.has_shared) dispatch_gu<4, true,  false>(c, w, false);
            if (c.r == 8 && !c.has_shared) dispatch_gu<8, false, false>(c, w, false);
        }
    }
}

static void run_cct_down(const Weights& w) {
    // Table-driven CCT covering R x HAS_SHARED x SERIAL_TILE x PREQUANT_H x cnt x role x n_embd x zeros
    static constexpr Case kDownSerialCases[] = {
        {4, 4, 1,  0, 2048, kRouted,       false, true,  false, false, 0.0f},
        {4, 4, 1,  3,  512, kRouted,       false, false, false, true,  0.0f},
        {4, 4, 2, 15, 2048, kRouted,       true,  false, false, false, 0.0f},
        {4, 4, 2, 15, 2048, kRouted,       true,  false, false, true,  0.0f},
        {4, 4, 3,  1, 2048, kRouted,       false, false, false, false, 0.0f},
        {4, 4, 3,  1, 2048, kRouted,       false, false, false, true,  0.0f},
        {4, 3, 0, 15, 2048, kShared,       true,  false, false, false, 0.0f},
        {4, 3, 0, 15, 2048, kShared,       true,  false, false, true,  0.0f},
        {8, 8, 3,  0, 2048, kRouted,       true,  false, false, true,  0.0f},
        {8, 7, 7, 15, 2048, kRouted,       false, false, false, false, 0.0f},
        {8, 8, 0,  3,  512, kShared,       true,  false, false, true,  0.0f},
        {8, 8, 0,  0, 2048, kShared,       true,  true,  false, true,  0.0f},
        {8, 8, 0, 15, 2048, kDuplicate,    false, false, false, true,  0.0f},
        {4, 4, 0,  1, 2048, kSuppressed,   false, false, false, true,  0.0f},
        {4, 3, 0, 15, 2048, kVacant,       true,  false, false, false, 0.0f},
        {8, 7, 0,  1, 2048, kUnregistered, true,  false, false, true,  0.0f},
    };
    for (const auto& c : kDownSerialCases) {
        try {
            if (c.r == 4 &&  c.has_shared && !c.preq) dispatch_down<4, true,  true, false>(c, w);
            if (c.r == 4 &&  c.has_shared &&  c.preq) dispatch_down<4, true,  true, true >(c, w);
            if (c.r == 4 && !c.has_shared && !c.preq) dispatch_down<4, false, true, false>(c, w);
            if (c.r == 4 && !c.has_shared &&  c.preq) dispatch_down<4, false, true, true >(c, w);
            if (c.r == 8 &&  c.has_shared && !c.preq) dispatch_down<8, true,  true, false>(c, w);
            if (c.r == 8 &&  c.has_shared &&  c.preq) dispatch_down<8, true,  true, true >(c, w);
            if (c.r == 8 && !c.has_shared && !c.preq) dispatch_down<8, false, true, false>(c, w);
            if (c.r == 8 && !c.has_shared &&  c.preq) dispatch_down<8, false, true, true >(c, w);
        } catch (const std::exception&) {
            std::cerr << "[DOWN SERIAL] R=" << c.r << " n=" << c.n << " cnt=" << c.count
                      << " sh=" << c.has_shared << " preq=" << c.preq << " role=" << c.role
                      << " n_embd=" << c.n_embd << " bx=" << c.bx << '\n';
            throw;
        }
    }
    // Legacy SERIAL_TILE=false parity regression cases
    static constexpr Case kDownLegacyCases[] = {
        {4, 4, 3, 15, 2048, kRouted, true,  false, false, true,  0.0f},
        {8, 8, 3,  0, 2048, kRouted, false, false, false, false, 0.0f},
        {4, 3, 0,  1, 2048, kShared, true,  false, false, true,  0.0f},
    };
    for (const auto& c : kDownLegacyCases) {
        if (c.r == 4 &&  c.has_shared &&  c.preq) dispatch_down<4, true,  false, true >(c, w);
        if (c.r == 8 && !c.has_shared && !c.preq) dispatch_down<8, false, false, false>(c, w);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    try {
        const auto sim = std::make_unique<Cta>();
        cta = sim.get();
        const Weights w;
        if (mode == "cct_gu") {
            run_cct_gu(w, false);
        } else if (mode == "cct_gu_deferred") {
            run_cct_gu(w, true);
        } else if (mode == "cct_down") {
            run_cct_down(w);
        }
        @MUTANT_DISPATCH@
        else {
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
'''


def build_base_kernels_cpp(raw_src: str):
    sanitized = host_sanitized_source(raw_src)
    bmax = extract_definition(sanitized, BLK_MAX)
    bsum = extract_definition(sanitized, BLK_SUM)
    q512 = extract_definition(sanitized, QUANT)
    q_lb = q512.index("{") + 1
    q512 = q512[:q_lb] + "\n    record_quant(h_row_ptr, tid);" + q512[q_lb:]
    gu = trace_routes_and_publish(instrument_ptr_reads(extract_definition(sanitized, GU), ["x_u32"], "read_x"))
    dn = trace_routes_and_publish(instrument_ptr_reads(extract_definition(sanitized, DOWN), ["h_u32_preq"], "read_preq"))
    return [bmax, bsum, q512, gu, dn], gu, dn


def compile_cpp(code: str, out_path: pathlib.Path):
    res = subprocess.run(
        ["c++", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
         "-x", "c++", "-", "-o", str(out_path)],
        input=code,
        text=True,
        capture_output=True,
        timeout=45,
    )
    if res.returncode != 0:
        raise AssertionError(f"Host CTA witness failed to compile:\n{res.stderr}")


def is_guarded_in_false_branch(region: str, pos: int, flag: str) -> bool:
    """Return True iff `pos` lies inside `if constexpr (!flag) {...}` or `else` of `if constexpr (flag)`."""
    for m in re.finditer(rf"\bif\s+constexpr\s*\(\s*!\s*{re.escape(flag)}\s*\)\s*\{{", region):
        rb = find_matching(region, m.end() - 1, "{", "}")
        if m.end() <= pos < rb:
            return True
    for m in re.finditer(rf"\bif\s+constexpr\s*\(\s*{re.escape(flag)}\s*\)\s*\{{", region):
        rb = find_matching(region, m.end() - 1, "{", "}")
        em = re.match(r"\s*else\s*\{", region[rb + 1 :])
        if em:
            elb = rb + 1 + em.end() - 1
            erb = find_matching(region, elb, "{", "}")
            if elb < pos < erb:
                return True
    return False


class TestWaveCdm9FU4Vgpr48(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_src = EXPERTS.read_text(encoding="utf-8")
        cls.clean_src = strip_comments(cls.raw_src)
        cls.gu_def = extract_definition(cls.clean_src, GU)
        cls.gu_body = extract_fn_body(cls.gu_def)
        cls.dn_def = extract_definition(cls.clean_src, DOWN)
        cls.dn_body = extract_fn_body(cls.dn_def)

        cls._td = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._td.cleanup)
        cls.td = pathlib.Path(cls._td.name)

        cls._base_exe = None
        cls._base_compile_err = None

    @classmethod
    def ensure_base_exe(cls):
        if cls._base_exe is not None:
            return cls._base_exe
        if cls._base_compile_err is not None:
            raise AssertionError(cls._base_compile_err)
        try:
            base_kernels, cls.gu_inst, cls.dn_inst = build_base_kernels_cpp(cls.raw_src)
            exe = cls.td / "cta_base"
            cpp = (
                HOST_HARNESS.replace("@DEVICE@", "\n\n".join(base_kernels))
                .replace("@MUTANT_DISPATCH@", "")
                .replace("@GU@", GU)
                .replace("@DOWN@", DOWN)
            )
            compile_cpp(cpp, exe)
            cls._base_exe = exe
            return exe
        except AssertionError as exc:
            cls._base_compile_err = str(exc)
            raise

    # -------------------------------------------------------------------------
    # R1: GU subr2 VGPR48 static contract + 0 B SMEM growth + deferred timing
    # -------------------------------------------------------------------------
    def test_r1_gu_subr2_vgpr48_contract_and_smem(self):
        body = self.gu_body
        errs = []

        # 1. Exact compiler-checked SMEM & 0 new __shared__ variables
        smem = probe_smem_via_cpp(
            body,
            r_values=(4, 8),
            extra_constexprs=("constexpr int kSubR = 2;", "constexpr int kSxWords = 512;", "constexpr int kMaxSlots = R * 8;"),
        )
        for rv, cap in ((4, 2176), (8, 2304)):
            info = smem[rv]
            if set(info["names"]) != {"sm", "s_ti_u"}:
                errs.append(f"R1_SMEM_NEW_SHARED_VAR: expected only {{sm, s_ti_u}}, got {info['names']}")
            if info["selected"] > 128:
                errs.append(f"R1_SEL_SIZE_EXCEEDS_128B: sizeof(s_ti_u.selected)={info['selected']} B > 128 B")
            if info["s_ti_u"] != rv * 8 * 4:
                errs.append(f"R1_STI_U_GREW_R{rv}: sizeof(s_ti_u)={info['s_ti_u']} B != {rv * 32} B")
            if info["total"] > cap:
                errs.append(f"R1_SMEM_EXCEEDS_CAP_R{rv}: raw SMEM={info['total']} B > {cap} B")

        if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*s_ti_u\s*\)\s*==\s*sizeof\s*\(\s*int32_t\s*\)\s*\*\s*kMaxSlots\b", body):
            errs.append("R1_MISSING_STI_U_STATIC_ASSERT: static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots) missing")

        # 2. Expanded s_ti_u.selected fields & publish barrier
        sel_struct = extract_selected_struct_body(body)
        for field in ("wg_sc", "wg_sum", "wu_sc", "wu_sum", "out_base", "dst_pack", "tok_pack",
                      "g_oscale", "u_oscale", "cl", "x_u32", "x_scales", "x_sums", "cnt"):
            if not re.search(rf"\b{field}\s*;", sel_struct):
                errs.append(f"R1_SEL_MISSING_FIELD_{field}: s_ti_u.selected lacks `{field}`")

        pub = PUBLISH_RE.search(body)
        if pub is None:
            errs.append("R1_PUBLISH_MISSING: missing single-statement `s_ti_u.selected = { ... };`")
        else:
            pre_pub = body[max(0, pub.start() - 260) : pub.start()]
            if "__syncthreads();" not in pre_pub:
                errs.append("R1_PUBLISH_NO_RETIRE_SYNC: missing convergent `__syncthreads();` right before s_ti_u.selected publish")
            init_txt = pub.group(0)
            for sym in ("x_u32", "x_scales", "x_sums", "cnt"):
                if not re.search(rf"\b{sym}\b", init_txt):
                    errs.append(f"R1_PUBLISH_OMITS_{sym}: s_ti_u.selected initializer does not populate `{sym}`")

        # 3. Outer off loop, deferred high-half X load in SPLIT_PROJ, and no au0/au1 leak
        off_loop = extract_for_loop(body, r"\boff\s*<\s*(?:cnt|get_cnt\s*\(\s*\))\b")
        if off_loop is None:
            errs.append("R1_MISSING_OFF_LOOP: missing `for (int off = 0; off < cnt; off += kSubR)`")
        else:
            off_start, _, off_hdr, off_body, off_u1 = off_loop
            before_off = body[:off_start]
            if not re.search(r"\boff\s*<\s*cnt\b", off_hdr):
                errs.append(
                    f"R1_LEGACY_M10O_OFF_CNT: outer loop header `{off_hdr.strip()}` breaks legacy m10o `off < cnt` anchor"
                )
            if not off_u1 or not re.search(r"\boff\s*\+=\s*(?:2|kSubR)\b", off_hdr):
                errs.append("R1_OFF_LOOP_CONTRACT: outer loop requires `#pragma unroll 1` and step `kSubR`/`2`")

            pass_loop = extract_for_loop(off_body, r"\bpass\s*<\s*2\b")
            if pass_loop is None:
                errs.append("R1_MISSING_PASS_LOOP: missing `for (int pass = 0; pass < 2; ++pass)`")
            else:
                p_start, p_end, _, p_body, _ = pass_loop
                pre_pass = off_body[:p_start]
                post_pass = off_body[p_end:]

                # Preloading q0_hi/q1_hi from sel.x_u32 is allowed (hides L2 latency across Pass 0
                # while keeping ELF VGPR strictly <= 48); must read from sel.x_u32 in SPLIT_PROJ.
                # Must NOT leak au0/au1 into SPLIT_PROJ == true K-loop
                m_au = re.search(r"\bunsigned\s+int\s+au0\b", pre_pass)
                if m_au is not None and not is_guarded_in_false_branch(off_body, m_au.start(), "SPLIT_PROJ"):
                    errs.append("R1_AU_LEAK_SPLIT_PROJ: `au0`/`au1` declared unconditionally instead of `!SPLIT_PROJ` only")

                # Low-half sm.sx load in SPLIT_PROJ should read sel.x_u32 (not live param x_u32)
                if not re.search(r"\b(?:sel|s_ti_u\.selected)\.x_u32\b", pre_pass):
                    errs.append("R1_LOW_HALF_NOT_FROM_SEL: SPLIT_PROJ low-half sm.sx load does not read `sel.x_u32`")

                # `if (pass == 0)` must populate high half between two convergent __syncthreads()
                # (either via deferred sel.x_u32 load or preloaded q0_hi/q1_hi from sel.x_u32)
                p0 = extract_pass0_swap_block(p_body)
                if p0 is None:
                    errs.append("R1_MISSING_PASS0_SWAP: missing `if (pass == 0)` block")
                else:
                    p0_body = p0[3]
                    syncs = find_top_level_syncthreads(p0_body)
                    if len(syncs) < 2:
                        errs.append("R1_PASS0_BARRIERS: `if (pass == 0)` needs >= 2 top-level `__syncthreads();`")
                    else:
                        mid = p0_body[syncs[0] : syncs[-1]]
                        has_deferred = (
                            re.search(r"\b(?:sel|s_ti_u\.selected)\.x_u32\b", mid) is not None
                            and re.search(r"\+\s*256u?\b", mid) is not None
                        )
                        has_preloaded = (
                            re.search(r"\bsm\.sx\[tid\]\s*=\s*q0_hi\b", mid) is not None
                            and re.search(r"\bq0_hi\s*=\s*x0\[256\s*\+\s*tid\]", pre_pass) is not None
                        )
                        if not (has_deferred or has_preloaded):
                            errs.append("R1_PASS0_NO_HI_LOAD: `if (pass == 0)` neither defers sel.x_u32+256 nor writes preloaded q0_hi")
                        if not re.search(r"\bif\s*\(\s*has1\s*\)", mid):
                            errs.append("R1_PASS0_NO_HAS1_GUARD: high-half second row load lacks `if (has1)` guard")

                # Epilogue SPLIT_PROJ reads x_scales & x_sums from selected
                ep_blk = extract_if_block(post_pass, r"\bhalf\s*==\s*0\s*&&\s*k4\s*==\s*0\b")
                if ep_blk is None:
                    errs.append("R1_MISSING_EPILOGUE: missing `if (half == 0 && k4 == 0)` epilogue")
                else:
                    ep_body = ep_blk[3]
                    if not re.search(r"\b(?:sel|s_ti_u\.selected)\.x_scales\b", ep_body):
                        errs.append("R1_EPILOGUE_NOT_SEL_XSCALES: SPLIT_PROJ epilogue does not read `sel.x_scales`")
                    if not re.search(r"\b(?:sel|s_ti_u\.selected)\.x_sums\b", ep_body):
                        errs.append("R1_EPILOGUE_NOT_SEL_XSUMS: SPLIT_PROJ epilogue does not read `sel.x_sums`")

                # Chunk logic reads sel.cnt so outer cnt does not stay live across K-loop
                if not re.search(r"\b(?:sel|s_ti_u\.selected)\.cnt\b", body):
                    errs.append("R1_OFF_LOOP_NOT_SEL_CNT: SPLIT_PROJ chunk loop does not read `sel.cnt`")

                # Legacy anchor preservation (m10o / m10p / n14d)
                k_loop = extract_for_loop(p_body, r"\bk\s*<")
                if k_loop is None:
                    errs.append("R1_LEGACY_NO_K_LOOP: missing inner k-loop")
                else:
                    k_body = k_loop[3]
                    if len(re.findall(r"\bdp_u4_r2\s*\(", k_body)) != 2:
                        errs.append("R1_LEGACY_DP_COUNT: k-loop must retain 2 `dp_u4_r2` call sites")
                    if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', k_body):
                        errs.append('R1_LEGACY_ASM_BARRIER: missing `asm volatile("" ::: "memory")` in k-loop')
                    if not re.search(r"\(\s*9u\s*-\s*kTiles\s*\)\s*\*\s*256u", k_body):
                        errs.append("R1_LEGACY_PASS_JUMP: missing `(9u - kTiles) * 256u` anchor")
                if not re.search(r"\bconst\s+uint4\s*\*\s*const\s+wgp\b", before_off):
                    errs.append("R1_LEGACY_WGP_DECL: missing `const uint4* const wgp` before off-loop")
                if not re.search(r"\bconst\s+uint4\s*\*\s*const\s+wup\b", before_off):
                    errs.append("R1_LEGACY_WUP_DECL: missing `const uint4* const wup` before off-loop")
                for ptr_name in ("wgp", "wup"):
                    if re.search(rf"\b{ptr_name}\s*(?:\+=|-=|=(?!=))|\+\+\s*{ptr_name}\b|\b{ptr_name}\s*\+\+", off_body):
                        errs.append(f"R1_LEGACY_MUTATES_{ptr_name.upper()}: outer weight base `{ptr_name}` mutated in off-loop")
                if not re.search(r"\bif\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;", post_pass):
                    errs.append("R1_LEGACY_INTER_CHUNK_SYNC: missing `if (off + kSubR < cnt) __syncthreads();`")

        # 4. Runtime live 256-lane CTA witness (accepts both deferred hi-load and <=48-VGPR preloaded q0_hi/q1_hi)
        try:
            exe = self.ensure_base_exe()
            ran = subprocess.run([str(exe), "cct_gu"], text=True, capture_output=True, timeout=60)
            if ran.returncode != 0:
                errs.append(f"R1_RUNTIME_GU_CCT_FAIL: {ran.stderr.strip()}")
        except AssertionError as exc:
            errs.append(f"R1_RUNTIME_WITNESS_COMPILE_FAIL: {str(exc)[:600]}")

        self.assertEqual([], errs, "Wave CDM-9F-U4 R1 (GU VGPR48) contract failures:\n  - " + "\n  - ".join(errs))

    # -------------------------------------------------------------------------
    # R2: DOWN subr2 unified SERIAL_TILE static contract + 0 B SMEM growth
    # -------------------------------------------------------------------------
    def test_r2_down_subr2_serial_tile_unification_and_smem(self):
        body = self.dn_body
        errs = []

        # 1. Exact compiler-checked SMEM & 0 new __shared__ variables
        smem = probe_smem_via_cpp(
            body,
            r_values=(4, 8),
            extra_constexprs=("constexpr int kSubR = 2;", "constexpr int kMaxSlots = R * 8;"),
        )
        expected_shared = {"s_ti_u", "sh", "s_wmax", "s_wsum", "s_hsc", "s_hsu"}
        for rv, cap in ((4, 1232), (8, 1360)):
            info = smem[rv]
            if set(info["names"]) != expected_shared:
                errs.append(f"R2_SMEM_NEW_SHARED_VAR: expected {sorted(expected_shared)}, got {info['names']}")
            if info["selected"] > 128:
                errs.append(f"R2_SEL_SIZE_EXCEEDS_128B: sizeof(s_ti_u.selected)={info['selected']} B > 128 B")
            if info["s_ti_u"] != rv * 8 * 4:
                errs.append(f"R2_STI_U_GREW_R{rv}: sizeof(s_ti_u)={info['s_ti_u']} B != {rv * 32} B")
            if info["total"] > cap:
                errs.append(f"R2_SMEM_EXCEEDS_CAP_R{rv}: raw SMEM={info['total']} B > {cap} B")

        if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*s_ti_u\s*\)\s*==\s*sizeof\s*\(\s*int32_t\s*\)\s*\*\s*kMaxSlots\b", body):
            errs.append("R2_MISSING_STI_U_STATIC_ASSERT: static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots) missing")

        # 2. All `if constexpr (HAS_SHARED && SERIAL_TILE)` relaxed to `if constexpr (SERIAL_TILE)`
        stale_guards = re.findall(r"if\s+constexpr\s*\(\s*(?:HAS_SHARED\s*&&\s*SERIAL_TILE|SERIAL_TILE\s*&&\s*HAS_SHARED)\s*\)", body)
        if stale_guards:
            errs.append(
                f"R2_STALE_HAS_SHARED_AND_SERIAL_TILE: found {len(stale_guards)} remaining `HAS_SHARED && SERIAL_TILE` guard(s)"
            )
        serial_guards = re.findall(r"if\s+constexpr\s*\(\s*SERIAL_TILE\s*\)", body)
        if len(serial_guards) < 3:
            errs.append(
                f"R2_MISSING_SERIAL_TILE_GUARDS: expected >= 3 `if constexpr (SERIAL_TILE)` sites (publish/quant/epilogue), got {len(serial_guards)}"
            )

        # 3. Expanded s_ti_u.selected fields & publish barrier
        sel_struct = extract_selected_struct_body(body)
        for field in ("h_base", "wd_sc", "wd_sum", "out_base", "dst_pack", "d_oscale",
                      "d_ptr0", "h_u32_preq", "h_sc_preq", "h_su_preq", "n_embd", "cnt", "base_off"):
            if not re.search(rf"\b{field}\s*;", sel_struct):
                errs.append(f"R2_SEL_MISSING_FIELD_{field}: s_ti_u.selected lacks `{field}`")

        pub = PUBLISH_RE.search(body)
        if pub is None:
            errs.append("R2_PUBLISH_MISSING: missing single-statement `s_ti_u.selected = { ... };`")
        else:
            pre_pub = body[max(0, pub.start() - 260) : pub.start()]
            if "__syncthreads();" not in pre_pub:
                errs.append("R2_PUBLISH_NO_RETIRE_SYNC: missing convergent `__syncthreads();` right before s_ti_u.selected publish")
            init_txt = pub.group(0)
            for sym in ("d_ptr0", "h_u32_preq", "h_sc_preq", "h_su_preq", "n_embd", "cnt"):
                if not re.search(rf"\b{sym}\b", init_txt):
                    errs.append(f"R2_PUBLISH_OMITS_{sym}: s_ti_u.selected initializer does not populate `{sym}`")
            if not re.search(r"is_sh\s*\?\s*rr\s*:\s*0", init_txt):
                errs.append("R2_PUBLISH_OMITS_BASE_OFF: s_ti_u.selected initializer must populate `base_off` via `is_sh ? rr : 0`")

        # 4. Outer off loop: PREQUANT_H reads from sel, project(tile) builds local wp0 from sel.d_ptr0, no a1 leak
        off_loop = extract_for_loop(body, r"\boff\s*<\s*(?:cnt|get_cnt\s*\(\s*\))\b")
        if off_loop is None:
            errs.append("R2_MISSING_OFF_LOOP: missing `for (int off = 0; off < cnt; off += kSubR)`")
        else:
            off_start, _, off_hdr, off_body, off_u1 = off_loop
            if not re.search(r"\boff\s*<\s*cnt\b", off_hdr):
                errs.append(
                    f"R2_LEGACY_M10O_OFF_CNT: outer loop header `{off_hdr.strip()}` breaks legacy m10o `off < cnt` anchor"
                )
            if not off_u1 or not re.search(r"\boff\s*\+=\s*(?:2|kSubR)\b", off_hdr):
                errs.append("R2_OFF_LOOP_CONTRACT: outer loop requires `#pragma unroll 1` and step `kSubR`/`2`")

            preq_blk = extract_if_block(off_body, r"\bPREQUANT_H\b")
            if preq_blk is None:
                errs.append("R2_MISSING_PREQUANT_H_BLOCK: missing `if constexpr (PREQUANT_H)` block")
            else:
                pb = preq_blk[3]
                for fld in ("h_u32_preq", "h_sc_preq", "h_su_preq", "base_off"):
                    if not re.search(rf"\b(?:sel|s_ti_u\.selected)\.{fld}\b", pb):
                        errs.append(f"R2_PREQUANT_NOT_SEL_{fld.upper()}: SERIAL_TILE PREQUANT_H path does not read `sel.{fld}`")

            proj_m = re.search(r"\bauto\s+project\s*=\s*\[[^\]]*\]\s*\(\s*int\s+tile\s*\)\s*\{", off_body)
            if proj_m is None:
                errs.append("R2_MISSING_PROJECT_LAMBDA: missing `auto project = [&](int tile) { ... }`")
            else:
                proj_end = find_matching(off_body, proj_m.end() - 1, "{", "}")
                proj_body = off_body[proj_m.end() : proj_end]
                if not re.search(r"\b(?:sel|s_ti_u\.selected)\.d_ptr0\b", proj_body):
                    errs.append("R2_PROJECT_NO_SEL_DPTR0: `project(tile)` does not construct local `wp0` from `sel.d_ptr0`")
                if not re.search(r"\bwp0\s*\+\s*size_t\s*\(\s*tile\s*\)\s*\*\s*4u\s*\*\s*256u", proj_body):
                    errs.append("R2_LEGACY_TILE_ANCHOR: missing `wp0 + size_t(tile) * 4u * 256u` in `project(tile)`")

                # a1_0 / a1_1 must NOT be declared unconditionally in project(tile)
                m_a1 = re.search(r"\bunsigned\s+int\s+a1_0\b", proj_body)
                if m_a1 is not None and not is_guarded_in_false_branch(proj_body, m_a1.start(), "SERIAL_TILE"):
                    errs.append("R2_A1_LEAK_SERIAL_TILE: `a1_0`/`a1_1` declared unconditionally instead of `!SERIAL_TILE` only")

                # Epilogue inside project(tile) must read sel.n_embd
                ep_blk = extract_if_block(proj_body, r"\bk4(?:_p)?\s*==\s*0\b")
                if ep_blk is None:
                    errs.append("R2_MISSING_DOWN_EPILOGUE: missing `if (k4 == 0)` epilogue in `project(tile)`")
                else:
                    if not re.search(r"\b(?:sel|s_ti_u\.selected)\.n_embd\b", ep_blk[3]):
                        errs.append("R2_EPILOGUE_NOT_SEL_NEMBD: SERIAL_TILE epilogue does not read `sel.n_embd`")

            if not re.search(r"\b(?:sel|s_ti_u\.selected)\.cnt\b", body):
                errs.append("R2_OFF_LOOP_NOT_SEL_CNT: SERIAL_TILE chunk loop does not read `sel.cnt`")
            if not re.search(r"\bif\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;", off_body):
                errs.append("R2_LEGACY_INTER_CHUNK_SYNC: missing `if (off + kSubR < cnt) __syncthreads();`")

        self.assertEqual([], errs, "Wave CDM-9F-U4 R2 (DOWN SERIAL_TILE) contract failures:\n  - " + "\n  - ".join(errs))

    # -------------------------------------------------------------------------
    # R3: Live 256-lane CTA 0-ULP CCT matrix for both GU and DOWN
    # -------------------------------------------------------------------------
    def test_r3_live_cta256_gu_and_down_0ulp_cct(self):
        exe = self.ensure_base_exe()
        for mode in ("cct_gu", "cct_down"):
            with self.subTest(mode=mode):
                ran = subprocess.run([str(exe), mode], text=True, capture_output=True, timeout=90)
                self.assertEqual(
                    0,
                    ran.returncode,
                    f"Live 256-lane CTA CCT `{mode}` failed (rc={ran.returncode}):\n{ran.stderr}",
                )

    # -------------------------------------------------------------------------
    # R4: Adversarial single-fault mutants (all must fail with exact diagnostic)
    # -------------------------------------------------------------------------
    def test_r4_adversarial_single_fault_mutants(self):
        base_kernels, gu_inst, dn_inst = build_base_kernels_cpp(self.raw_src)

        def make_gu_m1_deferred_hi_offset(gu_code: str) -> str:
            p0 = extract_pass0_swap_block(gu_code)
            if p0 is None:
                raise AssertionError("R4_M1_PASS0_MISSING: cannot locate `if (pass == 0)` sm.sx page-swap block")
            p0_start, p0_end, _, p0_body = p0
            if re.search(r"\b(?:sel|s_ti_u\.selected)\.x_u32\b", p0_body) and re.search(r"\+\s*256u?\b", p0_body):
                mut_p0 = re.sub(r"\+\s*256u?\b", "+ 0u", gu_code[p0_start:p0_end])
                return gu_code[:p0_start] + mut_p0 + gu_code[p0_end:]
            if re.search(r"\bq0_hi\s*=\s*[^;]*\b256\b", gu_code):
                return re.sub(r"(\bq0_hi\s*=\s*[^;]*)\b256\b", r"\g<1>0", gu_code, count=1)
            raise AssertionError("R4_M1_HI_LOAD_MISSING: GU lacks high-half +256 activation load")

        def make_gu_m2_sel_xscales_zero(gu_code: str) -> str:
            ep = extract_if_block(gu_code, r"\bhalf\s*==\s*0\s*&&\s*k4\s*==\s*0\b")
            if ep is None:
                raise AssertionError("R4_M2_EPILOGUE_MISSING")
            ep_start, ep_end, _, ep_body = ep
            if not re.search(r"\b(?:sel|s_ti_u\.selected)\.x_scales\b", ep_body):
                raise AssertionError("R4_M2_SEL_XSCALES_MISSING: GU epilogue does not read `sel.x_scales`")
            mut_ep = re.sub(
                r"\b((?:sel|s_ti_u\.selected)\.x_scales)\b",
                r"fault_const_xsc(\1)",
                gu_code[ep_start:ep_end],
                count=1,
            )
            return gu_code[:ep_start] + mut_ep + gu_code[ep_end:]

        def make_dn_m3_routed_tile_offset(dn_code: str) -> str:
            if re.search(r"if\s+constexpr\s*\(\s*(?:HAS_SHARED\s*&&\s*SERIAL_TILE|SERIAL_TILE\s*&&\s*HAS_SHARED)\s*\)", dn_code):
                raise AssertionError("R4_M3_HAS_SHARED_GUARD_STILL_PRESENT: DOWN still gates selected on HAS_SHARED && SERIAL_TILE")
            if not re.search(r"\b(?:sel|s_ti_u\.selected)\.d_ptr0\b", dn_code):
                raise AssertionError("R4_M3_SEL_DPTR0_MISSING: DOWN `project(tile)` does not read `sel.d_ptr0`")
            return mutate_once(
                dn_code,
                r"\bwp0\s*\+\s*size_t\s*\(\s*tile\s*\)\s*\*\s*4u\s*\*\s*256u",
                "wp0",
                "R4_M3_TILE_ANCHOR",
            )

        def make_dn_m4_preq_base_off_zero(dn_code: str) -> str:
            preq = extract_if_block(dn_code, r"\bPREQUANT_H\b")
            if preq is None:
                raise AssertionError("R4_M4_PREQUANT_MISSING")
            ps, pe, _, pb = preq
            if not re.search(r"\b(?:sel|s_ti_u\.selected)\.base_off\b", pb):
                raise AssertionError("R4_M4_SEL_BASE_OFF_MISSING: DOWN PREQUANT_H does not read `sel.base_off`")
            mut_pb = re.sub(r"\b(?:sel|s_ti_u\.selected)\.base_off\b", "0", dn_code[ps:pe], count=1)
            return dn_code[:ps] + mut_pb + dn_code[pe:]

        def make_gu_m5_retire_barrier(gu_code: str) -> str:
            return remove_retirement_barrier(gu_code, "R4_M5_GU_RETIRE")

        mutant_specs = [
            (
                "m1_gu_deferred_hi_off0",
                "gu",
                make_gu_m1_deferred_hi_offset,
                "run_case({4, 4, 3, 1, 2048, kRouted, true, false, true, false, 7.0f}, w, false, true, false, call_gu<&mut_m1_gu_deferred_hi_off0<4, true, true>>);",
                ("GU x_u32 activation read multiset mismatch", "GU routed output 0-ULP mismatch"),
            ),
            (
                "m2_gu_epilogue_xsc0",
                "gu",
                make_gu_m2_sel_xscales_zero,
                "run_case({4, 4, 3, 15, 2048, kRouted, true, false, false, false, 0.0f}, w, false, true, false, call_gu<&mut_m2_gu_epilogue_xsc0<4, true, true>>);",
                ("GU routed output 0-ULP mismatch",),
            ),
            (
                "m3_dn_routed_tile_off",
                "down",
                make_dn_m3_routed_tile_offset,
                "run_case({4, 4, 2, 1, 2048, kRouted, false, false, false, false, 0.0f}, w, true, true, false, call_down<&mut_m3_dn_routed_tile_off<4, false, true, false>>);",
                ("DOWN serial-tile weight address mismatch", "weight address multiset mismatch", "DOWN routed output 0-ULP mismatch"),
            ),
            (
                "m4_dn_preq_shared_base_off0",
                "down",
                make_dn_m4_preq_base_off_zero,
                "run_case({4, 3, 0, 15, 2048, kShared, true, false, false, true, 0.0f}, w, true, true, false, call_down<&mut_m4_dn_preq_shared_base_off0<4, true, true, true>>);",
                ("DOWN PREQUANT_H read multiset/base_off mismatch", "DOWN shared output 0-ULP mismatch"),
            ),
            (
                "m5_gu_retire_barrier",
                "gu",
                make_gu_m5_retire_barrier,
                "run_case({8, 8, 4, 15, 2048, kRouted, true, false, true, false, 7.0f}, w, false, true, false, call_gu<&mut_m5_gu_retire_barrier<8, true, true>>);",
                ("selected overwrote route IDs",),
            ),
        ]

        errs = []
        mut_kernels = list(base_kernels)
        clauses = []
        built_tags = []
        for tag, kind, builder, call_stmt, expected_msgs in mutant_specs:
            orig_code = gu_inst if kind == "gu" else dn_inst
            orig_name = GU if kind == "gu" else DOWN
            try:
                mutated = builder(orig_code)
            except AssertionError as exc:
                errs.append(f"{tag}: {exc}")
                continue
            mut_name = f"mut_{tag}"
            mut_kernels.append(mutated.replace(orig_name, mut_name, 1))
            clauses.append(f'else if (mode == "{tag}") {{ {call_stmt} }}')
            built_tags.append((tag, expected_msgs))

        if built_tags:
            mut_exe = self.td / "cta_mutants"
            cpp = (
                HOST_HARNESS.replace("@DEVICE@", "\n\n".join(mut_kernels))
                .replace("@MUTANT_DISPATCH@", "\n        ".join(clauses))
                .replace("@GU@", GU)
                .replace("@DOWN@", DOWN)
            )
            compile_cpp(cpp, mut_exe)
            for tag, expected_msgs in built_tags:
                ran = subprocess.run([str(mut_exe), tag], text=True, capture_output=True, timeout=60)
                if ran.returncode == 0:
                    errs.append(f"{tag}: SURVIVED (exit 0); expected failure matching {expected_msgs}")
                elif not any(msg in ran.stderr for msg in expected_msgs):
                    errs.append(f"{tag}: failed with unexpected stderr `{ran.stderr.strip()}`, expected one of {expected_msgs}")

        self.assertEqual([], errs, "Wave CDM-9F-U4 R4 adversarial mutant failures:\n  - " + "\n  - ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
