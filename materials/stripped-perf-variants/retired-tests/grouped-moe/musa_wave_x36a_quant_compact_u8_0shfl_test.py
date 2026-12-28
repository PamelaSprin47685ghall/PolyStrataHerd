#!/usr/bin/env python3
"""Adversarial Wave X36-A QA: 0-shfl SMEM fast_quant_compact_u8_0shfl_kernel for rows >= 8.

Exercises the live contract on `features/grouped-moe/src/imma_repack.hip`:
  R1 static & safety contract audit (fail-closed env switch, 0-__shfl 0-shfl kernel,
     separated s_wmax/s_wsum shared buffers + <=1200 B SMEM, full width branches,
     smooth + FROM_Q81 paths, retained legacy shfl kernel, host dispatch wiring),
  R2 10-point fail-closed env CCT subprocess (4 valid + 6 invalid incl. spaces/signs),
  R3 C++20 UBSan non-lockstep 0-ULP oracle under BOTH Reverse and Forward
     (Normal) warp scheduling: live shfl kernel vs live 0-shfl kernel vs scalar
     reference across widths, FROM_Q81, w_smooth, and adversarial distributions,
     output canary checks, input guard-page OOB check (fork-isolated),
     dynamic negative witnesses (wrong inv scale + s_wmax/s_red WAR alias race),
     plus host dispatch threshold matrix rows in {1,2,4,7,8,16} x env {default,0,1}
     and launcher rejection / xq precedence / smooth forwarding contract.
     Also runs the live 64-thread PMAX pack and the 512-thread FP32 R2 path,
     and verifies reuse of the output view.
  R4 20 single-fault mutants killed with exact expected rule IDs.
"""

import importlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

PEER = "musa_wave_n9b_down_single_tile_test"
CTA = importlib.import_module(f".{PEER}", __package__) if __package__ else importlib.import_module(PEER)
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
REPACK = SRC / "imma_repack.hip"
ENV_VAR = "HERD_MUSA_QUANT_COMPACT_U8_0SHFL"
ENV_FN = "musa_quant_compact_u8_0shfl_enabled"
KERNEL = "fast_quant_compact_u8_0shfl_kernel"
ORIG_KERNEL = "fast_quant_compact_u8_kernel"
PMAX_KERNEL = "fast_quant_pack_from_pmax_32cta_r2_kernel"
R2_KERNEL = "fast_quant_r2_u32_kernel"
R2_ENV = "HERD_MUSA_QUANT_R2_U32"
LAUNCHER = "imma_quant_compact_u8"
HELPERS = (
    "imma_tree32_max_f",
    "imma_tree32_sum_u",
    "imma_block_max_256_shfl",
    "imma_block_sum_u_256_shfl",
    "imma_block_max_256_smem",
    "imma_block_sum_u_256_smem",
    "pack4_u8_from_f4",
    "load_q81_f4",
    "imma_apply_smooth_f4",
)


# ---------------------------------------------------------------------------
# Source extraction helpers (exact substring spans for static mutation)
# ---------------------------------------------------------------------------
def match_brace(s: str, open_idx: int) -> int:
    assert s[open_idx] == "{"
    depth = 0
    i = open_idx
    n = len(s)
    in_line = False
    in_block = False
    while i < n:
        c = s[i]
        nxt = s[i + 1] if i + 1 < n else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_block:
            if c == "*" and nxt == "/":
                in_block = False
                i += 1
        else:
            if c == "/" and nxt == "/":
                in_line = True
                i += 1
            elif c == "/" and nxt == "*":
                in_block = True
                i += 1
            elif c == '"':
                i += 1
                while i < n and s[i] != '"':
                    if s[i] == "\\":
                        i += 1
                    i += 1
            elif c == "'":
                i += 1
                while i < n and s[i] != "'":
                    if s[i] == "\\":
                        i += 1
                    i += 1
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    raise AssertionError("unbalanced braces")


def match_paren(s: str, open_idx: int) -> int:
    assert s[open_idx] == "("
    depth = 0
    i = open_idx
    while i < len(s):
        c = s[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise AssertionError("unbalanced parentheses")


def extract_fn(src: str, name: str) -> str:
    """Return exact substring of the definition `name` in `src` (handles multi-line headers)."""
    pat = re.compile(rf"(?m)^[^\n]*\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        op = src.find("(", m.start())
        cp = match_paren(src, op)
        j = cp + 1
        while j < len(src) and src[j] not in "{;":
            j += 1
        if j >= len(src) or src[j] == ";":
            continue
        end = match_brace(src, j)
        start = src.rfind("\n", 0, m.start()) + 1
        while start > 0:
            prev_end = start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev = src[prev_start:prev_end].strip()
            if not prev or prev.startswith("//") or prev.startswith("/*") or prev.startswith("*"):
                break
            if any(ch in prev for ch in ";{}"):
                break
            if prev.startswith("#") or prev.startswith("namespace") or prev.startswith("using"):
                break
            if prev.startswith(("template", "__global__", "__device__", "__forceinline__",
                                "static", "inline", "void ", "bool ", "float ", "int ")):
                start = prev_start
                continue
            break
        return src[start:end + 1]
    raise AssertionError(f"Missing definition: {name}")


def strip_comments(s: str) -> str:
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    return s


# ---------------------------------------------------------------------------
# R1 static contract audit
# ---------------------------------------------------------------------------
def audit_static(src: str):
    errs = []
    # ---- env switch ----
    try:
        env_fn = extract_fn(src, ENV_FN)
    except AssertionError as exc:
        errs.append(("X36A_ENV_MISSING", str(exc)))
        env_fn = ""
    if env_fn:
        ec = strip_comments(env_fn)
        ews = re.sub(r"\s+", " ", ec)
        if not re.search(rf'\bgetenv\s*\(\s*"{re.escape(ENV_VAR)}"\s*\)', ec):
            errs.append(("X36A_ENV_VAR_MISSING", f"{ENV_FN} missing getenv(\"{ENV_VAR}\")"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", ec):
            errs.append(("X36A_ENV_ABORT_MISSING", f"{ENV_FN} missing std::abort()"))
        has_stderr = (
            re.search(rf"(?:std::)?fprintf\s*\(\s*stderr[^;]*{re.escape(ENV_VAR)}", ec, re.S) is not None
            or re.search(rf"(?:std::)?fputs\s*\([^;]*{re.escape(ENV_VAR)}[^;]*stderr", ec, re.S) is not None
        )
        if not has_stderr:
            errs.append(("X36A_ENV_STDERR_MISSING", f"{ENV_FN} missing stderr diagnostic with {ENV_VAR}"))
        if not re.search(r"!\s*v\b[^;{}]*?return\s+false\s*;", ews):
            errs.append(("X36A_ENV_DEFAULT_TRUE", f"{ENV_FN} must default false (opt-in) for unset/empty {ENV_VAR}"))
        if not re.search(r"==\s*'1'[^;]*return\s+true\s*;", ews):
            errs.append(("X36A_ENV_ONE_TRUE_MISSING", f"{ENV_FN} must return true for '1'"))
        if not re.search(r"==\s*'0'[^;]*return\s+false\s*;", ews):
            errs.append(("X36A_ENV_ZERO_FALSE_MISSING", f"{ENV_FN} must return false for '0'"))

    # ---- 0-shfl kernel ----
    try:
        kern = extract_fn(src, KERNEL)
    except AssertionError as exc:
        errs.append(("X36A_KERNEL_MISSING", str(exc)))
        kern = ""
    if kern:
        ob = kern.find("{")
        head = kern[:ob] if ob >= 0 else kern
        kb = strip_comments(kern)
        kws = re.sub(r"\s+", " ", kb)
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", head):
            errs.append(("X36A_KERNEL_LAUNCH_BOUNDS", f"{KERNEL} must keep __launch_bounds__(256, 4)"))
        if re.search(r"\b__shfl\w*\s*\(", kb) or re.search(r"\bimma_block_\w*_shfl\s*\(", kb):
            errs.append(("X36A_KERNEL_HAS_SHFL", f"{KERNEL} must contain zero __shfl/shfl-helper calls"))
        has_smem_max = bool(re.search(r"imma_block_max_256_smem\s*\(\s*amax\s*,\s*s_red\.f\s*,\s*s_wmax\s*\)", kb))
        has_smem_sum = bool(re.search(r"imma_block_sum_u_256_smem\s*\(\s*lsum\s*,\s*s_red\.u\s*,\s*s_wsum\s*\)", kb))
        if not has_smem_max or not has_smem_sum:
            errs.append(("X36A_KERNEL_NO_SMEM_RED",
                         f"{KERNEL} missing imma_block_max/sum_256_smem reductions"))
        # separated shared buffers (no union aliasing)
        if not re.search(r"__shared__\s+float\s+s_wmax\s*\[\s*8\s*\]\s*;", kb):
            errs.append(("X36A_KERNEL_SMEM_SEPARATE_MISSING", f"{KERNEL} missing separate s_wmax[8]"))
        if not re.search(r"__shared__\s+uint32_t\s+s_wsum\s*\[\s*8\s*\]\s*;", kb):
            errs.append(("X36A_KERNEL_SMEM_SEPARATE_MISSING", f"{KERNEL} missing separate s_wsum[8]"))
        um = re.search(r"__shared__\s+union\b", kb)
        if um:
            ub = kb.find("{", um.start())
            if ub >= 0:
                ue = match_brace(kb, ub)
                ubody = kb[ub:ue + 1]
                if "s_wmax" in ubody or "s_wsum" in ubody:
                    errs.append(("X36A_KERNEL_SMEM_SEPARATE_MISSING",
                                 f"{KERNEL} shares s_wmax/s_wsum inside union s_red"))
        else:
            errs.append(("X36A_KERNEL_SMEM_SEPARATE_MISSING", f"{KERNEL} missing __shared__ union s_red"))
        if not re.search(r"static_assert\s*\([^;]*<=\s*1200u", kb):
            errs.append(("X36A_KERNEL_SMEM_LIMIT", f"{KERNEL} missing <= 1200 B static_assert"))
        for needle in (
            "if (n_in == 2048)",
            "if (n_in == 4096)",
            "if (n_in == 6144)",
            "if (n_in == 8192)",
            "if (n_in <= 1024)",
            "for (int u = tid; u < k4; u += 256)",
        ):
            if needle not in kb:
                errs.append(("X36A_KERNEL_BRANCH_MISSING", f"{KERNEL} missing `{needle}`"))
                break
        if "w_smooth" not in head or "imma_apply_smooth_f4(v, w_smooth, u)" not in kb:
            errs.append(("X36A_KERNEL_SMOOTH_MISSING", f"{KERNEL} missing w_smooth handling"))
        if "if constexpr (!FROM_Q81)" not in kb or "load_q81_f4(xb, u)" not in kb:
            errs.append(("X36A_KERNEL_FROM_Q81_MISSING", f"{KERNEL} missing FROM_Q81 / load_q81_f4 path"))

    # ---- original shfl kernel retained ----
    try:
        orig = extract_fn(src, ORIG_KERNEL)
    except AssertionError as exc:
        errs.append(("X36A_ORIG_KERNEL_MISSING", str(exc)))
        orig = ""
    if orig:
        ob = strip_comments(orig)
        if ("imma_block_max_256_shfl" not in ob or "imma_block_sum_u_256_shfl" not in ob
                or "imma_block_max_256_smem" in ob or "imma_block_sum_u_256_smem" in ob):
            errs.append(("X36A_ORIG_KERNEL_ALTERED",
                         "legacy fast_quant_compact_u8_kernel must keep shfl reductions only"))

    # ---- host launcher ----
    try:
        launcher = extract_fn(src, LAUNCHER)
    except AssertionError as exc:
        errs.append(("X36A_LAUNCHER_MISSING", str(exc)))
        launcher = ""
    if launcher:
        lc = strip_comments(launcher)
        if not re.search(r"rows\s*>=\s*8\s*&&\s*" + re.escape(ENV_FN) + r"\s*\(\s*\)", lc):
            errs.append(("X36A_LAUNCHER_THRESHOLD_BAD",
                         f"{LAUNCHER} must gate 0-shfl on `rows >= 8 && {ENV_FN}()`"))
        for kernel_name, tag in ((KERNEL, "true"), (KERNEL, "false"),
                                 (ORIG_KERNEL, "true"), (ORIG_KERNEL, "false")):
            m = re.search(
                rf"\b{re.escape(kernel_name)}\s*<\s*{tag}\s*>\s*<<<\s*(.*?)\s*>>>\s*\(",
                lc, re.S,
            )
            if m is None:
                rid = ("X36A_LAUNCHER_0SHFL_LAUNCH_MISSING" if kernel_name == KERNEL
                       else "X36A_LAUNCHER_FALLBACK_MISSING")
                errs.append((rid, f"{LAUNCHER} missing launch of {kernel_name}<{tag}>"))
                continue
            args = re.sub(r"\s*,\s*", ",", re.sub(r"\s+", " ", m.group(1)).strip())
            if args != "rows,256,0,s":
                errs.append(("X36A_LAUNCHER_WRONG_BLOCK",
                             f"{LAUNCHER} {kernel_name}<{tag}> launch args `{args}` != `rows,256,0,s`"))
    return errs


# ---------------------------------------------------------------------------
# C++20 UBSan scheduler (Reverse + Forward warp scheduling)
# ---------------------------------------------------------------------------
def build_scheduler() -> str:
    sched, sep, _ = CTA.HOST.partition("static void record_u4(const uint4* src) {")
    assert sep, "cannot slice scheduler from CTA.HOST"
    old_f2i = "static int __float2int_rn(float v) { return int(std::nearbyint(v)); }"
    assert old_f2i in sched
    new_f2i = (
        "static int __float2int_rn(float v) {\n"
        "    if (std::isnan(v)) return 0;\n"
        "    if (v >= 2147483647.0f) return 2147483647;\n"
        "    if (v <= -2147483648.0f) return int(-2147483647 - 1);\n"
        "    return int(std::nearbyint(v));\n"
        "}"
    )
    sched = sched.replace(old_f2i, new_f2i)
    old_half = """static float __half2float(__half v) {
    const int e = int(v >> 10) & 31;
    const float f = std::ldexp(float((v & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
    return v & 32768 ? -f : f;
}"""
    assert old_half in sched
    new_half = """static float __half2float(__half v) {
    const unsigned u = unsigned(v);
    const unsigned sign = (u >> 15) & 1u;
    const unsigned e = (u >> 10) & 31u;
    const unsigned m = u & 1023u;
    float f;
    if (e == 31u) {
        if (m != 0u) return std::numeric_limits<float>::quiet_NaN();
        f = std::numeric_limits<float>::infinity();
    } else if (e == 0u) {
        if (m == 0u) return sign ? -0.0f : 0.0f;
        f = std::ldexp(float(m), -24);
    } else {
        f = std::ldexp(float(m + 1024u), int(e) - 25);
    }
    return sign ? -f : f;
}"""
    sched = sched.replace(old_half, new_half)
    exec_marker = "static void execute(void (*step)()) {"
    assert exec_marker in sched
    # Keep direct legacy calls at 256 lanes. PMAX and R2 launch 64 and 512.
    sched = sched.replace("constexpr int threads = 256,", "constexpr int threads = 512,")
    sched = sched.replace(exec_marker, """static bool g_forward_sched = false;
static void execute(void (*step)(), int block_threads = 256) {
    require(block_threads > 0 && block_threads <= threads && block_threads % warp_size == 0,
            "invalid block size");
    auto active = std::span(cta->lanes).first(block_threads);""", 1)
    sched = sched.replace("for (auto& l : cta->lanes)", "for (auto& l : active)")
    sched = sched.replace("auto& lanes = cta->lanes;", "auto& lanes = active;")
    old_loop = "        for (int base = threads - warp_size; base >= 0 && !work; base -= warp_size) {"
    assert old_loop in sched
    new_loop = (
        "        for (int wstep = 0; wstep < (block_threads / warp_size) && !work; ++wstep) {\n"
        "            const int base = g_forward_sched ? (wstep * warp_size) : (block_threads - warp_size - wstep * warp_size);"
    )
    sched = sched.replace(old_loop, new_loop, 1)
    return sched


HOST = r'''
#include "imma_repack.hpp"
#include "herd_musa_fast_math.cuh"
#include <bit>
#include <functional>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
using namespace herd::grouped_moe;
using cudaStream_t = void*;
struct dim3 { int x, y; };
constexpr int cudaSuccess = 0, device = 1;
static int cudaGetDevice(int* d) { *d = device; return cudaSuccess; }
static const float* g_last_pmax_x_ptr[8]{};
static int g_last_pmax_rows[8]{}, g_last_pmax_n[8]{};
static void* g_last_pmax_stream[8]{};
static float maxima[2 * 128];
static uint32_t part_sums[2 * 16];
static bool have_maxima, have_parts;
static float* imma_gr_pmax_buf(int d, cudaStream_t) {
    return d == device && have_maxima ? maxima : nullptr;
}
static uint32_t* imma_gr_part_xsum_buf(int d, cudaStream_t) {
    return d == device && have_parts ? part_sums : nullptr;
}
static void record_u4(const uint4*) {}
static uint32_t __float_as_uint(float v) { return std::bit_cast<uint32_t>(v); }
static float __uint_as_float(uint32_t v) { return std::bit_cast<float>(v); }
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
constexpr int QK8_1 = 32;
struct block_q8_1 { uint32_t ds; int8_t qs[QK8_1]; };
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");
static __half __low2half(uint32_t ds) { return __half(ds); }

static int launches = 0;
static int last_grid = -1;
static int last_block = -1;
static void (*g_last_fn)() = nullptr;
static std::function<void()> step;
template <class Kernel, class... Args>
static void submit(Kernel fn, int grid, int block, int, cudaStream_t stream, Args... args) {
    (void)stream;
    require(block == 256 || block == 512, "bad launch block size");
    ++launches;
    last_grid = grid;
    last_block = block;
    g_last_fn = reinterpret_cast<void (*)()>(fn);
    step = [&] { fn(args...); };
    for (blockIdx.x = 0; blockIdx.x < grid; ++blockIdx.x) execute(+[] { step(); }, block);
    step = {};
}
template <class Kernel, class... Args>
static void submit(Kernel fn, dim3 grid, int block, int, cudaStream_t stream, Args... args) {
    require(grid.x == 16 && grid.y == 2 && block == 64, "bad PMAX geometry");
    require(stream == g_last_pmax_stream[device], "wrong PMAX stream");
    ++launches;
    step = [&] { fn(args...); };
    for (blockIdx.y = 0; blockIdx.y < grid.y; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < grid.x; ++blockIdx.x) execute(+[] { step(); }, block);
    blockIdx.y = 0;
    step = {};
}
'''


DRIVER = r'''
constexpr int kProfCount = 11;

static void fill_fp32_row(int n_in, int prof, float* row) {
    for (int j = 0; j < n_in; ++j) {
        row[j] = float(((j * 13 + 7) % 29) - 14) * 0.03125f;
    }
    switch (prof) {
        case 0:
            for (int j = 0; j < n_in; ++j) row[j] = 0.0f;
            break;
        case 1:
            row[0] = 1000.0f;
            break;
        case 2:
            row[n_in - 1] = -777.5f;
            break;
        case 3:
            row[n_in / 2] = 512.0f;
            row[1] = -0.5f;
            break;
        case 4:
            for (int j = 0; j < n_in; ++j) row[j] = -0.25f - std::fabs(float((j % 17) - 8));
            break;
        case 5:
            for (int j = 0; j < n_in; ++j) row[j] = float((j % 7) - 3) * 1e-40f;
            break;
        case 6: {
            static const float pat[] = {
                0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 126.5f, -126.5f,
                127.0f, -127.0f, 0.0f, -0.0f, 63.5f, -63.5f, 1.0f / 3.0f, -1.0f / 3.0f
            };
            row[0] = 127.0f;
            for (int j = 1; j < n_in; ++j) row[j] = pat[(j - 1) % int(sizeof(pat) / sizeof(pat[0]))];
            break;
        }
        case 7:
            for (int j = 0; j < n_in; ++j) {
                row[j] = ((j & 1) ? 1e6f : 1e-20f) * float(((j % 5) + 1));
            }
            break;
        case 8:
            row[n_in / 4] = std::numeric_limits<float>::infinity();
            break;
        case 9:
            row[n_in / 3] = std::numeric_limits<float>::quiet_NaN();
            break;
        case 10:
            for (int j = 0; j < n_in; ++j) row[j] = std::numeric_limits<float>::quiet_NaN();
            break;
        default:
            break;
    }
}

static void fill_q81_row(int n_in, int prof, uint8_t* row_bytes) {
    const int nb = n_in / 32;
    block_q8_1* blocks = reinterpret_cast<block_q8_1*>(row_bytes);
    auto set_d = [&](int b, uint16_t bits) { blocks[b].ds = (0x5555u << 16) | uint32_t(bits); };
    for (int b = 0; b < nb; ++b) {
        set_d(b, (b & 1) ? 0x3c00u : 0x3800u);
        for (int q = 0; q < 32; ++q)
            blocks[b].qs[q] = int8_t(((b * 31 + q * 17 + prof * 13) % 13) - 6);
    }
    switch (prof) {
        case 0:
            for (int b = 0; b < nb; ++b) for (int q = 0; q < 32; ++q) blocks[b].qs[q] = 0;
            break;
        case 1:
            set_d(0, 0x3c00u); blocks[0].qs[0] = 127;
            break;
        case 2:
            set_d(nb - 1, 0x3800u); blocks[nb - 1].qs[31] = -127;
            break;
        case 3:
            set_d(nb / 2, 0x4000u); blocks[nb / 2].qs[31] = 127;
            break;
        case 4:
            for (int b = 0; b < nb; ++b)
                for (int q = 0; q < 32; ++q) blocks[b].qs[q] = int8_t(-1 - ((b + q) % 9));
            break;
        case 5:
            for (int b = 0; b < nb; ++b) {
                set_d(b, 0x0001u);
                for (int q = 0; q < 32; ++q) blocks[b].qs[q] = int8_t(((b + q) & 1) ? 1 : -1);
            }
            blocks[0].qs[3] = 127;
            break;
        case 6: {
            static const uint16_t ds[] = {0x3800u, 0x3c00u, 0x4000u, 0x3400u};
            static const int8_t qv[] = {127, -127, 1, -1, 0, 63, -63, 125, -125, 2, -2, 64, -64};
            for (int b = 0; b < nb; ++b) {
                set_d(b, ds[b & 3]);
                for (int q = 0; q < 32; ++q)
                    blocks[b].qs[q] = qv[(b * 7 + q * 3) % int(sizeof(qv) / sizeof(qv[0]))];
            }
            break;
        }
        case 7:
            for (int b = 0; b < nb; ++b) {
                set_d(b, (b & 1) ? 0x4400u : 0x0001u);
                for (int q = 0; q < 32; ++q)
                    blocks[b].qs[q] = int8_t(((b + q) & 1) ? 127 : -127);
            }
            break;
        case 8: {
            const int b0 = nb / 4;
            set_d(b0, 0x7c00u);
            for (int q = 0; q < 32; ++q) blocks[b0].qs[q] = (q == 5) ? 1 : 0;
            break;
        }
        case 9: {
            const int b0 = nb / 3;
            set_d(b0, 0x7e00u);
            for (int q = 0; q < 32; ++q) blocks[b0].qs[q] = int8_t((q % 5) + 1);
            break;
        }
        case 10:
            for (int b = 0; b < nb; ++b) {
                set_d(b, 0x7e00u);
                for (int q = 0; q < 32; ++q) blocks[b].qs[q] = 1;
            }
            break;
        default:
            break;
    }
}

static void fill_smooth(int n_in, std::vector<uint16_t>& sm) {
    sm.resize(size_t(n_in));
    static const uint16_t h[] = {0x3800u, 0x3c00u, 0x4000u, 0x3400u};
    for (int j = 0; j < n_in; ++j) sm[size_t(j)] = h[j & 3];
}

struct Outputs {
    std::vector<uint32_t> u32;
    std::vector<float> scales;
    std::vector<uint32_t> sums;
};

static bool same_outputs(const Outputs& a, const Outputs& b) {
    if (a.u32.size() != b.u32.size() || a.scales.size() != b.scales.size() ||
        a.sums.size() != b.sums.size()) return false;
    if (!a.u32.empty() && std::memcmp(a.u32.data(), b.u32.data(), a.u32.size() * sizeof(uint32_t)) != 0)
        return false;
    if (!a.scales.empty() && std::memcmp(a.scales.data(), b.scales.data(), a.scales.size() * sizeof(float)) != 0)
        return false;
    if (!a.sums.empty() && std::memcmp(a.sums.data(), b.sums.data(), a.sums.size() * sizeof(uint32_t)) != 0)
        return false;
    return true;
}

static void build_reference(int n_in, int rows, bool from_q81, const float* x, const uint8_t* xq,
                            size_t xq_row_bytes, const uint16_t* sm, bool use_smooth, Outputs& ref) {
    const int k4 = n_in >> 2;
    ref.u32.assign(size_t(rows) * size_t(k4), 0u);
    ref.scales.assign(size_t(rows), 0.0f);
    ref.sums.assign(size_t(rows), 0u);
    std::vector<float> vals(static_cast<size_t>(n_in));
    for (int r = 0; r < rows; ++r) {
        if (!from_q81) {
            for (int j = 0; j < n_in; ++j) vals[size_t(j)] = x[size_t(r) * size_t(n_in) + size_t(j)];
        } else {
            const block_q8_1* blocks =
                reinterpret_cast<const block_q8_1*>(xq + size_t(r) * xq_row_bytes);
            const int nb = n_in / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = __half2float(__low2half(blocks[b].ds));
                for (int q = 0; q < 32; ++q)
                    vals[size_t(b) * 32u + size_t(q)] = float(blocks[b].qs[q]) * d;
            }
        }
        if (use_smooth) {
            for (int j = 0; j < n_in; ++j)
                vals[size_t(j)] = vals[size_t(j)] * __half2float(__half(sm[size_t(j)]));
        }
        float amax = 0.0f;
        for (int j = 0; j < n_in; ++j) amax = std::fmax(amax, std::fabs(vals[size_t(j)]));
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t sum = 0u;
        for (int u = 0; u < k4; ++u) {
            uint32_t word = 0u;
            for (int c = 0; c < 4; ++c) {
                uint32_t code = 128u;
                if (amax > 0.0f) {
                    int qi = __float2int_rn(vals[size_t(4 * u + c)] * inv);
                    qi = std::max(-127, std::min(127, qi));
                    code = uint32_t(qi + 128);
                }
                sum += code;
                word |= code << (8 * c);
            }
            ref.u32[size_t(r) * size_t(k4) + size_t(u)] = word;
        }
        ref.scales[size_t(r)] = scale;
        ref.sums[size_t(r)] = sum;
    }
}

template <int MODE>
static void invoke_kernel(int n_in, const float* x, const uint8_t* xq, size_t xq_row_bytes,
                          uint32_t* u32, float* sc, uint32_t* su, const uint16_t* sm) {
    constexpr bool FROM_Q81 = (MODE == 1 || MODE == 3);
    constexpr bool ZERO = (MODE >= 2);
    if constexpr (ZERO) {
        if constexpr (FROM_Q81) {
            live::fast_quant_compact_u8_0shfl_kernel<true>(x, xq, xq_row_bytes, u32, sc, su, n_in, sm);
        } else {
            live::fast_quant_compact_u8_0shfl_kernel<false>(x, xq, xq_row_bytes, u32, sc, su, n_in, sm);
        }
    } else {
        if constexpr (FROM_Q81) {
            live::fast_quant_compact_u8_kernel<true>(x, xq, xq_row_bytes, u32, sc, su, n_in, sm);
        } else {
            live::fast_quant_compact_u8_kernel<false>(x, xq, xq_row_bytes, u32, sc, su, n_in, sm);
        }
    }
}

template <int MODE>
static void run_k(int n_in, int rows, bool smooth, const float* x, const uint8_t* xq,
                  size_t xq_row_bytes, uint32_t* u32, float* sc, uint32_t* su,
                  const uint16_t* sm, bool fwd) {
    g_forward_sched = fwd;
    for (int r = 0; r < rows; ++r) {
        blockIdx.x = r;
        step = [&] {
            invoke_kernel<MODE>(n_in, x, xq, xq_row_bytes, u32, sc, su, smooth ? sm : nullptr);
        };
        execute(+[] { step(); });
    }
    step = {};
    g_forward_sched = false;
}

static bool check_case(const char* tag, int n_in, int rows, bool from_q81, bool smooth, int prof_base,
                       std::string& why) {
    (void)tag;
    const size_t xq_row_bytes = size_t(n_in / 32) * sizeof(block_q8_1);
    std::vector<float> x(size_t(rows) * size_t(n_in), 0.0f);
    std::vector<uint8_t> xq(size_t(rows) * xq_row_bytes, 0);
    std::vector<uint16_t> sm;
    if (smooth) fill_smooth(n_in, sm);
    for (int r = 0; r < rows; ++r) {
        const int prof = (prof_base + r) % kProfCount;
        if (from_q81) fill_q81_row(n_in, prof, xq.data() + size_t(r) * xq_row_bytes);
        else fill_fp32_row(n_in, prof, x.data() + size_t(r) * size_t(n_in));
    }
    Outputs ref;
    build_reference(n_in, rows, from_q81, x.data(), xq.data(), xq_row_bytes,
                    smooth ? sm.data() : nullptr, smooth, ref);
    const int k4 = n_in >> 2;
    Outputs results[4];
    for (int fwd = 0; fwd <= 1; ++fwd) {
        for (int z = 0; z <= 1; ++z) {
            std::vector<uint32_t> u32(size_t(rows) * size_t(k4) + 16, 0xdeadbeefu);
            std::vector<float> sc(size_t(rows) + 8, -712345.25f);
            std::vector<uint32_t> su(size_t(rows) + 8, 0xbadc0deu);
            uint32_t* u32p = u32.data() + 4;
            float* scp = sc.data() + 2;
            uint32_t* sup = su.data() + 2;
            const uint16_t* smp = smooth ? sm.data() : nullptr;
            if (from_q81) {
                if (z) run_k<3>(n_in, rows, smooth, x.data(), xq.data(), xq_row_bytes, u32p, scp, sup, smp, fwd != 0);
                else run_k<1>(n_in, rows, smooth, x.data(), xq.data(), xq_row_bytes, u32p, scp, sup, smp, fwd != 0);
            } else {
                if (z) run_k<2>(n_in, rows, smooth, x.data(), xq.data(), xq_row_bytes, u32p, scp, sup, smp, fwd != 0);
                else run_k<0>(n_in, rows, smooth, x.data(), xq.data(), xq_row_bytes, u32p, scp, sup, smp, fwd != 0);
            }
            for (int i = 0; i < 4; ++i) {
                if (u32[size_t(i)] != 0xdeadbeefu) { why = "u32 head canary corrupted"; return false; }
            }
            for (size_t i = 4 + size_t(rows) * size_t(k4); i < u32.size(); ++i) {
                if (u32[i] != 0xdeadbeefu) { why = "u32 tail canary corrupted"; return false; }
            }
            for (int i = 0; i < 2; ++i) {
                if (sc[size_t(i)] != -712345.25f) { why = "scales head canary corrupted"; return false; }
            }
            for (size_t i = 2 + size_t(rows); i < sc.size(); ++i) {
                if (sc[i] != -712345.25f) { why = "scales tail canary corrupted"; return false; }
            }
            for (int i = 0; i < 2; ++i) {
                if (su[size_t(i)] != 0xbadc0deu) { why = "sums head canary corrupted"; return false; }
            }
            for (size_t i = 2 + size_t(rows); i < su.size(); ++i) {
                if (su[i] != 0xbadc0deu) { why = "sums tail canary corrupted"; return false; }
            }
            Outputs got;
            got.u32.assign(u32p, u32p + size_t(rows) * size_t(k4));
            got.scales.assign(scp, scp + rows);
            got.sums.assign(sup, sup + rows);
            if (!same_outputs(got, ref)) {
                why = std::string("output != ref fwd=") + std::to_string(fwd) +
                      " zero_shfl=" + std::to_string(z);
                return false;
            }
            results[fwd * 2 + z] = std::move(got);
        }
    }
    for (int i = 1; i < 4; ++i) {
        if (!same_outputs(results[0], results[i])) {
            why = "cross-schedule/cross-kernel bitwise mismatch";
            return false;
        }
    }
    return true;
}

static int run_oracle() {
    int cases = 0;
    const int widths[] = {256, 512, 1024, 2048, 3072, 4096, 6144, 8192};
    const int wprof[] = {1, 2, 6, 3, 4, 8, 0, 7};
    for (int wi = 0; wi < 8; ++wi) {
        const int n_in = widths[wi];
        for (int q8 = 0; q8 <= 1; ++q8) {
            for (int sm = 0; sm <= 1; ++sm) {
                const int rows = sm ? 2 : 1;
                std::string why;
                if (!check_case("width", n_in, rows, q8 != 0, sm != 0, wprof[wi], why)) {
                    std::cerr << "ORACLE_FAIL width=" << n_in << " q8=" << q8 << " sm=" << sm
                              << " prof=" << wprof[wi] << ": " << why << "\n";
                    return 1;
                }
                ++cases;
            }
        }
    }
    const int mwidths[] = {2048, 3072, 6144};
    for (int w : mwidths) {
        for (int prof = 0; prof < kProfCount; ++prof) {
            for (int q8 = 0; q8 <= 1; ++q8) {
                std::string why;
                if (!check_case("prof", w, 1, q8 != 0, false, prof, why)) {
                    std::cerr << "ORACLE_FAIL mwidth=" << w << " prof=" << prof << " q8=" << q8
                              << ": " << why << "\n";
                    return 1;
                }
                ++cases;
                if (prof == 1 || prof == 5 || prof == 6 || prof == 7 || prof == 9) {
                    if (!check_case("prof_sm", w, 2, q8 != 0, true, prof, why)) {
                        std::cerr << "ORACLE_FAIL mwidth=" << w << " prof=" << prof
                                  << " q8=" << q8 << " smooth=1: " << why << "\n";
                        return 1;
                    }
                    ++cases;
                }
            }
        }
    }
    std::cout << "ORACLE_OK cases=" << cases << "\n";
    return 0;
}

static int run_neg_witness() {
    const int n_in = 2048;
    const int rows = 1;
    const int k4 = n_in >> 2;
    const size_t xq_row_bytes = size_t(n_in / 32) * sizeof(block_q8_1);
    std::vector<uint8_t> xq_dummy(xq_row_bytes, 0);
    // 1) Wrong inv scale (126 / row_amax) must differ from live reference under both schedules.
    for (int fwd = 0; fwd <= 1; ++fwd) {
        std::vector<float> x(size_t(n_in), 0.0f);
        fill_fp32_row(n_in, 1, x.data());
        Outputs ref;
        build_reference(n_in, rows, false, x.data(), xq_dummy.data(), xq_row_bytes, nullptr, false, ref);
        std::vector<uint32_t> u_ref(size_t(k4), 0u), u_mut(size_t(k4), 0u);
        std::vector<float> s_ref(1, 0.0f), s_mut(1, 0.0f);
        std::vector<uint32_t> su_ref(1, 0u), su_mut(1, 0u);
        g_forward_sched = fwd != 0;
        blockIdx.x = 0;
        step = [&] {
            live::fast_quant_compact_u8_kernel<false>(
                x.data(), xq_dummy.data(), xq_row_bytes, u_ref.data(), s_ref.data(), su_ref.data(), n_in, nullptr);
        };
        execute(+[] { step(); });
        step = [&] {
            mut_scale::fast_quant_compact_u8_0shfl_kernel<false>(
                x.data(), xq_dummy.data(), xq_row_bytes, u_mut.data(), s_mut.data(), su_mut.data(), n_in, nullptr);
        };
        execute(+[] { step(); });
        g_forward_sched = false;
        Outputs o_ref{u_ref, s_ref, su_ref};
        Outputs o_mut{u_mut, s_mut, su_mut};
        if (!same_outputs(o_ref, ref)) {
            std::cerr << "NEG_SCALE live reference mismatch\n";
            return 1;
        }
        if (same_outputs(o_mut, ref)) {
            std::cerr << "NEG_SCALE wrong-inv mutant NOT caught\n";
            return 1;
        }
    }
    // 2) s_wmax aliased to s_red.f must be caught by Forward (Normal) schedule WAR race.
    {
        std::vector<float> x(size_t(n_in), 0.0f);
        fill_fp32_row(n_in, 1, x.data());
        Outputs ref;
        build_reference(n_in, rows, false, x.data(), xq_dummy.data(), xq_row_bytes, nullptr, false, ref);
        std::vector<uint32_t> u(size_t(k4), 0u), su(1, 0u);
        std::vector<float> sc(1, 0.0f);
        g_forward_sched = true;
        blockIdx.x = 0;
        step = [&] {
            mut_alias::fast_quant_compact_u8_0shfl_kernel<false>(
                x.data(), xq_dummy.data(), xq_row_bytes, u.data(), sc.data(), su.data(), n_in, nullptr);
        };
        execute(+[] { step(); });
        g_forward_sched = false;
        Outputs o{u, sc, su};
        if (same_outputs(o, ref)) {
            std::cerr << "NEG_ALIAS forward-schedule s_wmax/s_red alias NOT caught\n";
            return 1;
        }
    }
    std::cout << "NEG_WITNESS_OK\n";
    return 0;
}

static int run_pmax() {
    setenv("HERD_MUSA_GR_PMAX_QUANT", "1", 1);
    constexpr int n = 2048;
    constexpr size_t qstride = n / QK8_1 * sizeof(block_q8_1);
    std::vector<float> x(3 * n);
    std::vector<uint8_t> xq(2 * qstride);
    std::vector<uint16_t> sm;
    fill_smooth(n, sm);
    for (int r = 0; r < 2; ++r) fill_q81_row(n, r + 1, xq.data() + r * qstride);
    std::vector<uint8_t> scratch(imma_compact_x_bytes(n, 3));
    void* stream = scratch.data();
    ImmaCompactX view{};
    auto publish = [&] {
        g_last_pmax_x_ptr[device] = x.data();
        g_last_pmax_rows[device] = 2;
        g_last_pmax_n[device] = n;
        g_last_pmax_stream[device] = stream;
    };
    auto check = [&](int rows, bool q8, bool smooth, bool expect_parts) {
        launches = 0;
        last_block = -1;
        const auto* smooth_ptr = smooth ? sm.data() : nullptr;
        require(live::imma_quant_compact_u8(x.data(), q8 ? xq.data() : nullptr, n, rows,
                scratch.data(), scratch.size(), stream, &view, smooth_ptr), "launcher rejected input");
        Outputs ref;
        build_reference(n, rows, q8, x.data(), xq.data(), qstride, smooth_ptr, smooth, ref);
        require(launches == 1 && view.n_in == n && view.rows == rows, "bad launch count or dimensions");
        require(!std::memcmp(view.x_u32, ref.u32.data(), rows * n) &&
                !std::memcmp(view.x_scales, ref.scales.data(), rows * sizeof(float)), "code/scale mismatch");
        if (expect_parts) {
            require(view.x_part_sums == part_sums && view.n_part_sums == 16, "PMAX branch missed");
            for (int p = 0; p < rows * 16; ++p) {
                uint32_t sum = 0;
                for (int u = 0; u < 32; ++u) sum = __dp4a(ref.u32[p * 32 + u], 0x01010101u, sum);
                require(view.x_part_sums[p] == sum, "wrong PMAX partition sum");
            }
            require(!g_last_pmax_x_ptr[device] && !g_last_pmax_stream[device] &&
                    !g_last_pmax_rows[device] && !g_last_pmax_n[device], "producer claim not consumed");
        } else {
            require(!view.x_part_sums && !view.n_part_sums, "stale partition metadata");
            const char* mode = std::getenv("HERD_MUSA_QUANT_R2_U32");
            const bool use_r2 = rows == 2 && !q8 && !smooth && (!mode || !mode[0] || !std::strcmp(mode, "1"));
            require(last_block == (use_r2 ? 512 : 256), "PMAX fallback chose wrong kernel");
            require(!std::memcmp(view.x_sums, ref.sums.data(), rows * sizeof(uint32_t)), "row sum mismatch");
        }
    };
    for (int order : {0, 1}) {
        g_forward_sched = order != 0;
        fill_fp32_row(n, order ? 6 : 0, x.data());
        fill_fp32_row(n, order ? 0 : 2, x.data() + n);
        for (int p = 0; p < 256; ++p) {
            maxima[p] = 0;
            for (int j = 0; j < 16; ++j) maxima[p] = std::fmax(maxima[p], std::fabs(x[p * 16 + j]));
        }
        struct Case { int rows; bool q8, smooth, max_buf, sum_buf, republish; };
        const Case fallback[] = {{2,true,false,true,true,true}, {2,false,true,true,true,true},
                                 {3,false,false,true,true,true}, {2,false,false,false,true,true},
                                 {2,false,false,true,false,true}, {2,false,false,true,true,false}};
        for (auto c : fallback) {
            have_maxima = have_parts = true;
            publish();
            std::fill_n(part_sums, 32, 0xdeadbeefu);
            check(2, false, false, true);
            // Reuse the same view. Without republication the old claim is spent.
            if (c.republish) publish();
            have_maxima = c.max_buf;
            have_parts = c.sum_buf;
            check(c.rows, c.q8, c.smooth, false);
        }
    }
    return 0;
}

// Reconstruct the four head32 reductions independently, then quantize the
// gated row with the original 256-lane kernel. Only the SFU helpers are shared.
static int run_staged_gdn() {
    constexpr int n = 4096, rows = 2, dim = 128;
    constexpr float eps = 1e-5f;
    for (bool sigmoid : {false, true}) for (int zero_row : {-1, 0, 1}) {
        const size_t stride = zero_row < 0 ? 12288 : n + 28;
        std::vector<float> raw(rows * n), squares(rows * 32 * 4), norm(dim),
                           gate(rows * stride, -73.f), gated(rows * n);
        for (int d = 0; d < dim; ++d) norm[d] = float(1 + d % 13) / 8.f;
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < n; ++j) {
                raw[r*n+j] = r == zero_row ? 0.f : float((j*97 + 31*r) % 823 - 411) / (r ? 1024.f : 7.f);
                gate[r*stride+j] = float((j*17 + r*7) % 141 - 70) / 23.f;
            }
        }
        if (zero_row == 1) {
            // This legal four-segment sum changes the scale if left-folded.
            std::fill_n(raw.begin(), n, 0.f);
            std::fill(norm.begin(), norm.end(), 1.f);
            std::fill_n(gate.begin(), n, 0.f);
            raw[0] = 1.f; raw[32] = 4*0x1p-13f; raw[64] = 2*0x1p-13f; raw[96] = 3*0x1p-13f;
        }
        for (int h = 0; h < rows * 32; ++h) {
            float* s = squares.data() + h * 4;
            for (int seg = 0; seg < 4; ++seg) {
                float a[32];
                for (int lane = 0; lane < 32; ++lane) {
                    float x = raw[h*dim + seg*32 + lane];
                    a[lane] = x * x;
                }
                for (int step = 16; step; step /= 2)
                    for (int i = 0; i < step; ++i) a[i] += a[i + step];
                s[seg] = a[0];
            }
            const float ss = (s[0] + s[1]) + (s[2] + s[3]);
            const float inv = herd::musa_math::rsqrtf_fast(ss / dim + eps);
            for (int d = 0; d < dim; ++d) {
                const int i = h * dim + d;
                const float z = gate[(i/n)*stride + i%n];
                const float sg = herd::musa_math::sigmoidf_fast(z);
                gated[i] = ((raw[i] * inv) * norm[d]) * (sigmoid ? sg : z * sg);
            }
        }
        for (bool fwd : {false, true}) {
            Outputs ref, got;
            ref.u32.assign(rows * n / 4 + 8, 0xdeadbeefu);
            ref.scales.assign(rows + 8, -42.f);
            ref.sums.assign(rows + 8, 0xbadc0deu);
            got = ref;
            run_k<0>(n, rows, false, gated.data(), nullptr, 0, ref.u32.data() + 4,
                     ref.scales.data() + 4, ref.sums.data() + 4, nullptr, fwd);
            g_forward_sched = fwd;
            submit(live::staged_gdn_quant_r2_kernel, rows, 512, 0, nullptr,
                   raw.data(), squares.data(), norm.data(), gate.data(), stride, sigmoid, eps,
                   got.u32.data() + 4, got.scales.data() + 4, got.sums.data() + 4);
            if (!same_outputs(ref, got)) {
                std::cerr << "staged GDN mismatch sigmoid=" << sigmoid << " zero_row=" << zero_row
                          << " fwd=" << fwd << '\n';
                return 1;
            }
        }
    }
    return 0;
}

static int run_r2(bool enabled) {
    struct Case { int n, rows; bool q8, smooth; };
    const Case cases[] = {{2048,2}, {4096,2}, {2048,1}, {4096,3}, {2048,4}, {2048,8},
                          {1024,2}, {6144,2}, {2048,2,true}, {4096,2,true},
                          {2048,2,false,true}, {4096,2,false,true}, {4096,2,true,true}};
    ImmaCompactX view{};
    for (auto [n, rows, q8, smooth] : cases) {
        const bool fast = enabled && rows == 2 && (n == 2048 || n == 4096) && !q8 && !smooth;
        const size_t need = imma_compact_x_bytes(n, rows);
        const size_t qstride = n / QK8_1 * sizeof(block_q8_1);
        std::vector<uint8_t> scratch(need + 32, 0xa5), q(rows * qstride);
        auto* base = scratch.data() + 16;
        std::vector<float> x(n * rows);
        std::vector<uint16_t> sm;
        if (smooth) fill_smooth(n, sm);
        for (int r = 0; r < rows; ++r) fill_q81_row(n, r + 1, q.data() + r * qstride);
        auto run = [&](size_t bytes) {
            launches = 0;
            return live::imma_quant_compact_u8(x.data(), q8 ? q.data() : nullptr, n, rows,
                base, bytes, scratch.data(), &view, smooth ? sm.data() : nullptr);
        };
        require(!run(need - 1) && launches == 0, "short R2 workspace admitted");
        require(std::all_of(scratch.begin(), scratch.end(), [](auto c){return c==0xa5;}),
                "short workspace touched");
        for (int profile = 0; profile < (fast ? kProfCount : 1); ++profile) {
            for (int r = 0; r < rows; ++r) {
                float* row = x.data() + r * n;
                const int kind = (profile + r + 6) % kProfCount;
                fill_fp32_row(n, kind, row);
                if (kind == 4) row[4 * 31 + 3] = -128.0f;
                if (kind == 7) row[4 * 32] = 9.0e6f;
            }
            Outputs ref;
            build_reference(n, rows, q8, x.data(), q.data(), qstride,
                            smooth ? sm.data() : nullptr, smooth, ref);
            std::vector<uint8_t> expected(need + 32, 0xa5);
            auto* codes = expected.data() + 16;
            auto* scales = codes + n * rows;
            auto* sums = scales + imma_align16(rows * sizeof(float));
            std::memcpy(codes, ref.u32.data(), n * rows);
            std::memcpy(scales, ref.scales.data(), rows * sizeof(float));
            std::memcpy(sums, ref.sums.data(), rows * sizeof(uint32_t));
            for (bool forward : {false,true}) {
                g_forward_sched = forward;
                std::fill(scratch.begin(),scratch.end(),0xa5);
                view.x_part_sums = part_sums;
                view.n_part_sums = 16;
                require(run(need), "R2 launcher rejected valid input");
                require(launches == 1 && last_grid == rows && last_block == (fast ? 512 : 256),
                        "unexpected R2 dispatch");
                require(view.rows == rows && view.n_in == n && !view.x_part_sums && !view.n_part_sums &&
                        view.x_u32 == reinterpret_cast<uint32_t*>(base) &&
                        view.x_scales == reinterpret_cast<float*>(base + n * rows) &&
                        view.x_sums == reinterpret_cast<uint32_t*>(base + n * rows + imma_align16(4 * rows)),
                        "incorrect compact view");
                if (scratch != expected) {
                    std::cerr << "R2 mismatch n=" << n << " rows=" << rows << " profile=" << profile
                              << " forward=" << forward << " q8=" << q8 << " smooth=" << smooth << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int dispatch_child(const char* env_val) {
    if (env_val) setenv("HERD_MUSA_QUANT_COMPACT_U8_0SHFL", env_val, 1);
    else unsetenv("HERD_MUSA_QUANT_COMPACT_U8_0SHFL");
    setenv("HERD_MUSA_QUANT_R2_U32", "0", 1);
    const int n_in = 2048;
    const size_t xq_row_bytes = size_t(n_in / 32) * sizeof(block_q8_1);
    const int rows_list[] = {1, 2, 4, 7, 8, 16};
    const bool env_on = (env_val != nullptr) && (std::strcmp(env_val, "1") == 0);
    for (int rows : rows_list) {
        for (int q8 = 0; q8 <= 1; ++q8) {
            std::vector<float> x(size_t(rows) * size_t(n_in), 0.0f);
            std::vector<uint8_t> xq(size_t(rows) * xq_row_bytes, 0);
            for (int r = 0; r < rows; ++r) {
                const int prof = 1 + (r % 5);
                if (q8) fill_q81_row(n_in, prof, xq.data() + size_t(r) * xq_row_bytes);
                else fill_fp32_row(n_in, prof, x.data() + size_t(r) * size_t(n_in));
            }
            const size_t need = imma_compact_x_bytes(n_in, rows);
            std::vector<uint8_t> scratch(need + 32, 0xa5);
            ImmaCompactX view{};
            launches = 0;
            last_grid = -1;
            last_block = -1;
            g_last_fn = nullptr;
            g_forward_sched = false;
            const bool ok = live::imma_quant_compact_u8(
                q8 ? nullptr : x.data(), q8 ? xq.data() : nullptr, n_in, rows,
                scratch.data(), need, reinterpret_cast<void*>(0x1), &view, nullptr);
            if (!ok) {
                std::cerr << "DISPATCH_FAIL launcher false\n";
                return 1;
            }
            const bool expect_zero = (rows >= 8) && env_on;
            void (*want_fn)() = nullptr;
            if (expect_zero) {
                want_fn = q8 ? reinterpret_cast<void (*)()>(&live::fast_quant_compact_u8_0shfl_kernel<true>)
                             : reinterpret_cast<void (*)()>(&live::fast_quant_compact_u8_0shfl_kernel<false>);
            } else {
                want_fn = q8 ? reinterpret_cast<void (*)()>(&live::fast_quant_compact_u8_kernel<true>)
                             : reinterpret_cast<void (*)()>(&live::fast_quant_compact_u8_kernel<false>);
            }
            if (launches != 1 || last_grid != rows || last_block != 256 || g_last_fn != want_fn) {
                std::cerr << "DISPATCH_FAIL env=" << (env_val ? env_val : "default")
                          << " rows=" << rows << " q8=" << q8 << " launches=" << launches
                          << " grid=" << last_grid << " block=" << last_block
                          << " expect_zero=" << expect_zero << "\n";
                return 1;
            }
            Outputs ref;
            build_reference(n_in, rows, q8 != 0, q8 ? nullptr : x.data(), q8 ? xq.data() : nullptr,
                            xq_row_bytes, nullptr, false, ref);
            Outputs got;
            got.u32.assign(view.x_u32, view.x_u32 + size_t(rows) * size_t(n_in / 4));
            got.scales.assign(view.x_scales, view.x_scales + rows);
            got.sums.assign(view.x_sums, view.x_sums + rows);
            if (!same_outputs(got, ref)) {
                std::cerr << "DISPATCH_FAIL output mismatch env=" << (env_val ? env_val : "default")
                          << " rows=" << rows << " q8=" << q8 << "\n";
                return 1;
            }
            const size_t codes_b = imma_align16(size_t(rows) * size_t(n_in));
            const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
            const size_t sums_b = imma_align16(size_t(rows) * sizeof(uint32_t));
            auto check_a5 = [&](size_t a, size_t b) -> bool {
                for (size_t i = a; i < b; ++i)
                    if (scratch[i] != 0xa5u) return false;
                return true;
            };
            if (!check_a5(size_t(rows) * size_t(n_in), codes_b) ||
                !check_a5(codes_b + size_t(rows) * sizeof(float), codes_b + scales_b) ||
                !check_a5(codes_b + scales_b + size_t(rows) * sizeof(uint32_t), need) ||
                !check_a5(need, scratch.size())) {
                std::cerr << "DISPATCH_FAIL scratch canary corrupted env="
                          << (env_val ? env_val : "default") << " rows=" << rows << " q8=" << q8 << "\n";
                return 1;
            }
        }
    }
    std::cout << "DISPATCH_OK env=" << (env_val ? env_val : "default") << "\n";
    return 0;
}

static int run_dispatch() {
    const char* envs[] = {nullptr, "0", "1"};
    for (const char* e : envs) {
        pid_t pid = fork();
        if (pid < 0) {
            std::cerr << "DISPATCH_FORK_FAIL\n";
            return 1;
        }
        if (pid == 0) {
            int rc = dispatch_child(e);
            std::fflush(stdout);
            std::fflush(stderr);
            _exit(rc);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) < 0) {
            std::cerr << "DISPATCH_WAIT_FAIL\n";
            return 1;
        }
        if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0)) {
            std::cerr << "DISPATCH_CHILD_FAIL env=" << (e ? e : "default") << " status=" << status << "\n";
            return 1;
        }
    }
    std::cout << "DISPATCH_ALL_OK\n";
    return 0;
}

static int run_contract() {
    const int n_in = 2048;
    const int rows = 2;
    const size_t xq_row_bytes = size_t(n_in / 32) * sizeof(block_q8_1);
    std::vector<float> x(size_t(rows) * size_t(n_in), 0.0f);
    std::vector<uint8_t> xq(size_t(rows) * xq_row_bytes, 0);
    for (int r = 0; r < rows; ++r) fill_fp32_row(n_in, 1 + r, x.data() + size_t(r) * size_t(n_in));
    const size_t need = imma_compact_x_bytes(n_in, rows);
    std::vector<uint8_t> scratch(need + 32, 0xa5);
    std::vector<uint8_t> before = scratch;
    ImmaCompactX view{};
    const ImmaCompactX saved_view = view;
    void* stream = reinterpret_cast<void*>(0x1);
    std::vector<uint16_t> sm;
    fill_smooth(n_in, sm);
    std::vector<uint8_t> xq_short(size_t(rows) * xq_row_bytes, 0);

    struct BadCall {
        const char* name;
        const float* x;
        const void* xq;
        int n_in;
        int rows;
        void* scratch;
        size_t scratch_bytes;
        void* stream;
        ImmaCompactX* out;
        const uint16_t* sm;
    };
    const std::vector<BadCall> bad = {
        {"null_x_and_xq", nullptr, nullptr, n_in, rows, scratch.data(), need, stream, &view, nullptr},
        {"null_scratch", x.data(), nullptr, n_in, rows, nullptr, need, stream, &view, nullptr},
        {"null_stream", x.data(), nullptr, n_in, rows, scratch.data(), need, nullptr, &view, nullptr},
        {"null_out", x.data(), nullptr, n_in, rows, scratch.data(), need, stream, nullptr, nullptr},
        {"rows_zero", x.data(), nullptr, n_in, 0, scratch.data(), need, stream, &view, nullptr},
        {"rows_neg", x.data(), nullptr, n_in, -1, scratch.data(), need, stream, &view, nullptr},
        {"n_in_zero", x.data(), nullptr, 0, rows, scratch.data(), need, stream, &view, nullptr},
        {"n_in_too_small", x.data(), nullptr, 8, rows, scratch.data(), need, stream, &view, nullptr},
        {"n_in_unaligned", x.data(), nullptr, 17, rows, scratch.data(), need, stream, &view, nullptr},
        {"short_scratch", x.data(), nullptr, n_in, rows, scratch.data(), need - 1, stream, &view, nullptr},
        {"q8_unaligned", x.data(), xq_short.data(), 48, rows, scratch.data(), need, stream, &view, nullptr},
    };
    for (const auto& b : bad) {
        launches = 999;
        const bool ok = live::imma_quant_compact_u8(
            b.x, b.xq, b.n_in, b.rows, b.scratch, b.scratch_bytes, b.stream, b.out, b.sm);
        if (ok || launches != 999 || scratch != before ||
            std::memcmp(&view, &saved_view, sizeof(view)) != 0) {
            std::cerr << "CONTRACT_FAIL invalid call admitted: " << b.name
                      << " ok=" << ok << " launches=" << launches << "\n";
            return 1;
        }
    }

    // xq precedence + smooth forwarding on rows=8 (opt-in env="1" -> 0-shfl path).
    setenv("HERD_MUSA_QUANT_COMPACT_U8_0SHFL", "1", 1);
    const int r8 = 8;
    const size_t need8 = imma_compact_x_bytes(n_in, r8);
    std::vector<float> x_g(size_t(r8) * size_t(n_in), 0.0f);
    for (int i = 0; i < int(x_g.size()); ++i) x_g[size_t(i)] = 123456.0f + float(i % 17);
    std::vector<uint8_t> xq8(size_t(r8) * xq_row_bytes, 0);
    for (int r = 0; r < r8; ++r) fill_q81_row(n_in, 6, xq8.data() + size_t(r) * xq_row_bytes);
    std::vector<uint8_t> sc8(need8 + 32, 0xa5);
    ImmaCompactX view8{};
    launches = 0;
    if (!live::imma_quant_compact_u8(x_g.data(), xq8.data(), n_in, r8, sc8.data(), need8,
                                     stream, &view8, nullptr)) {
        std::cerr << "CONTRACT_FAIL xq call false\n";
        return 1;
    }
    if (launches != 1 || g_last_fn != reinterpret_cast<void (*)()>(&live::fast_quant_compact_u8_0shfl_kernel<true>)) {
        std::cerr << "CONTRACT_FAIL xq did not dispatch 0shfl<true>\n";
        return 1;
    }
    Outputs ref_xq;
    build_reference(n_in, r8, true, nullptr, xq8.data(), xq_row_bytes, nullptr, false, ref_xq);
    Outputs got8;
    got8.u32.assign(view8.x_u32, view8.x_u32 + size_t(r8) * size_t(n_in / 4));
    got8.scales.assign(view8.x_scales, view8.x_scales + r8);
    got8.sums.assign(view8.x_sums, view8.x_sums + r8);
    if (!same_outputs(got8, ref_xq)) {
        std::cerr << "CONTRACT_FAIL xq precedence mismatch\n";
        return 1;
    }
    // smooth forwarding: x prof 6, smooth non-null must differ from non-smooth and match smooth ref.
    std::vector<float> xs(size_t(r8) * size_t(n_in), 0.0f);
    for (int i = 0; i < r8; ++i) fill_fp32_row(n_in, 6, xs.data() + size_t(i) * size_t(n_in));
    std::vector<uint8_t> scs(need8 + 32, 0xa5);
    ImmaCompactX views{};
    if (!live::imma_quant_compact_u8(xs.data(), nullptr, n_in, r8, scs.data(), need8,
                                     stream, &views, sm.data())) {
        std::cerr << "CONTRACT_FAIL smooth call false\n";
        return 1;
    }
    Outputs got_sm, ref_sm, ref_nos;
    got_sm.u32.assign(views.x_u32, views.x_u32 + size_t(r8) * size_t(n_in / 4));
    got_sm.scales.assign(views.x_scales, views.x_scales + r8);
    got_sm.sums.assign(views.x_sums, views.x_sums + r8);
    build_reference(n_in, r8, false, xs.data(), nullptr, 0, sm.data(), true, ref_sm);
    build_reference(n_in, r8, false, xs.data(), nullptr, 0, nullptr, false, ref_nos);
    if (!same_outputs(got_sm, ref_sm) || same_outputs(got_sm, ref_nos)) {
        std::cerr << "CONTRACT_FAIL smooth forwarding mismatch\n";
        return 1;
    }
    std::cout << "CONTRACT_OK\n";
    return 0;
}

static int guard_fp32_child() {
    const int n_in = 2048;
    const size_t data_bytes = size_t(n_in) * sizeof(float); // 8192 = 2 pages
    const size_t map_bytes = data_bytes + 4096u;
    void* map = mmap(nullptr, map_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) return 10;
    if (mprotect(map, data_bytes, PROT_READ | PROT_WRITE) != 0) return 11;
    float* fp = static_cast<float*>(map);
    fill_fp32_row(n_in, 1, fp);
    const int k4 = n_in >> 2;
    const size_t xq_row_bytes = size_t(n_in / 32) * sizeof(block_q8_1);
    std::vector<uint8_t> xq_dummy(xq_row_bytes, 0);
    std::vector<uint32_t> u32(size_t(k4), 0u), su(1, 0u);
    std::vector<float> sc(1, 0.0f);
    run_k<2>(n_in, 1, false, fp, xq_dummy.data(), xq_row_bytes, u32.data(), sc.data(), su.data(), nullptr, false);
    Outputs ref;
    build_reference(n_in, 1, false, fp, xq_dummy.data(), xq_row_bytes, nullptr, false, ref);
    Outputs got{u32, sc, su};
    return same_outputs(got, ref) ? 0 : 12;
}

static int guard_q81_child() {
    const int n_in = 2048;
    const int nb = n_in / 32;
    const size_t qrow = size_t(nb) * sizeof(block_q8_1); // 2304
    const size_t qdata = 4096u;
    const size_t qstart = qdata - qrow; // 1792, 16-byte aligned
    void* qmap = mmap(nullptr, qdata + 4096u, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (qmap == MAP_FAILED) return 20;
    if (mprotect(qmap, qdata, PROT_READ | PROT_WRITE) != 0) return 21;
    uint8_t* qptr = static_cast<uint8_t*>(qmap) + qstart;
    fill_q81_row(n_in, 6, qptr);
    const int k4 = n_in >> 2;
    float x_dummy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<uint32_t> u32(size_t(k4), 0u), su(1, 0u);
    std::vector<float> sc(1, 0.0f);
    run_k<3>(n_in, 1, false, x_dummy, qptr, qrow, u32.data(), sc.data(), su.data(), nullptr, false);
    Outputs ref;
    build_reference(n_in, 1, true, nullptr, qptr, qrow, nullptr, false, ref);
    Outputs got{u32, sc, su};
    return same_outputs(got, ref) ? 0 : 22;
}

static int run_guard() {
    struct Entry { const char* name; int (*fn)(); };
    const Entry entries[] = {{"fp32", guard_fp32_child}, {"q81", guard_q81_child}};
    for (const auto& e : entries) {
        pid_t pid = fork();
        if (pid < 0) {
            std::cerr << "GUARD_FORK_FAIL\n";
            return 1;
        }
        if (pid == 0) {
            _exit(e.fn());
        }
        int status = 0;
        if (waitpid(pid, &status, 0) < 0) {
            std::cerr << "GUARD_WAIT_FAIL\n";
            return 1;
        }
        if (WIFSIGNALED(status)) {
            std::cerr << "GUARD_OOB_SIGNAL child=" << e.name << " sig=" << WTERMSIG(status) << "\n";
            return 1;
        }
        if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0)) {
            std::cerr << "GUARD_FAIL child=" << e.name << " status=" << status << "\n";
            return 1;
        }
    }
    std::cout << "GUARD_OK\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        auto state = std::make_unique<Cta>();
        cta = state.get();
        unsetenv("HERD_MUSA_GR_PMAX_QUANT");
        unsetenv("HERD_MUSA_QUANT_COMPACT_U8_0SHFL");
        const std::string mode = (argc > 1) ? argv[1] : "oracle";
        if (mode == "r2") return run_r2(argc == 3 && std::string(argv[2]) == "on");
        if (mode == "staged") return run_staged_gdn();
        if (mode == "pmax") return run_pmax();
        if (mode == "oracle") return run_oracle();
        if (mode == "neg") return run_neg_witness();
        if (mode == "dispatch") return run_dispatch();
        if (mode == "contract") return run_contract();
        if (mode == "guard") return run_guard();
        std::cerr << "unknown mode: " << mode << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
'''


def launch_as_call(body: str, kernel: str, wrapper: str = "submit") -> str:
    pat = re.compile(rf"\b{re.escape(kernel)}\s*<<<\s*(.*?)\s*>>>\s*\(", re.S)
    out, n = pat.subn(rf"{wrapper}({kernel}, \1, ", body)
    if n < 1:
        raise AssertionError(f"missing launch of {kernel}")
    return out


def build_witness_source(live_src: str) -> str:
    sched = build_scheduler()
    helpers = [extract_fn(live_src, h) for h in HELPERS]
    env_fn = extract_fn(live_src, ENV_FN)
    orig_k = extract_fn(live_src, ORIG_KERNEL)
    zero_k = extract_fn(live_src, KERNEL)
    launcher = extract_fn(live_src, LAUNCHER)
    ln = launch_as_call(launcher, PMAX_KERNEL)
    for width in (2048, 4096):
        ln = launch_as_call(ln, f"{R2_KERNEL}<{width}>")
    for kname in (KERNEL, ORIG_KERNEL):
        for tag in ("true", "false"):
            ln = launch_as_call(ln, f"{kname}<{tag}>")
    mut_scale = zero_k.replace("127.0f / row_amax", "126.0f / row_amax", 1)
    assert mut_scale != zero_k, "cannot build mut_scale"
    mut_alias = zero_k.replace("__shared__ float s_wmax[8];", "float* s_wmax = s_red.f;", 1)
    assert mut_alias != zero_k, "cannot build mut_alias"
    namespaces = (
        "namespace live {\n"
        + env_fn + "\n"
        + extract_fn(live_src, "imma_gr_pmax_quant_enabled") + "\n"
        + extract_fn(live_src, PMAX_KERNEL) + "\n"
        + extract_fn(live_src, "musa_quant_r2_u32_enabled") + "\n"
        + extract_fn(live_src, "quant_r2_u32_body") + "\n"
        + extract_fn(live_src, R2_KERNEL) + "\n"
        + extract_fn(live_src, "staged_gdn_quant_r2_kernel") + "\n"
        + orig_k + "\n"
        + zero_k + "\n"
        + ln + "\n"
        + "}\n"
        + "namespace mut_scale {\n" + mut_scale + "\n}\n"
        + "namespace mut_alias {\n" + mut_alias + "\n}\n"
    )
    return "\n".join([
        "#include <limits>\n#include <span>\n",
        sched,
        HOST,
        "\n".join(helpers),
        namespaces,
        DRIVER,
    ])


# ---------------------------------------------------------------------------
# R2 env CCT subprocess
# ---------------------------------------------------------------------------
def build_env_test_exe(live_src: str, workdir: pathlib.Path):
    env_fn = extract_fn(live_src, ENV_FN)
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + env_fn + "\n"
        + "int main() { std::printf(\"%d\\n\", " + ENV_FN + "() ? 1 : 0); return 0; }\n"
    )
    cpp_path = workdir / "x36a_env.cpp"
    exe = workdir / "x36a_env"
    cpp_path.write_text(cpp, encoding="utf-8")
    comp = subprocess.run(["c++", "-std=c++20", "-O0", str(cpp_path), "-o", str(exe)],
                          capture_output=True, text=True, timeout=60)
    if comp.returncode != 0:
        raise AssertionError(f"env CCT compile failed:\n{comp.stderr[:4000]}")
    return exe


ENV_TABLE = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("one", "1", 1),
    ("zero", "0", 0),
    ("bad_2", "2", None),
    ("bad_true", "true", None),
    ("bad_space", " 1", None),
    ("bad_10", "10", None),
    ("bad_neg1", "-1", None),
    ("bad_yes", "yes", None),
)

R2_ENV_TABLE = (
    ("unset", None, 1),
    ("empty", "", 1),
    ("one", "1", 1),
    ("zero", "0", 0),
    ("bad_2", "2", None),
    ("bad_true", "true", None),
    ("bad_space", " 1", None),
    ("bad_10", "10", None),
    ("bad_neg1", "-1", None),
    ("bad_yes", "yes", None),
)


# ---------------------------------------------------------------------------
# R4 single-fault mutants (all static audits + dynamic witnesses in R3)
# ---------------------------------------------------------------------------
def build_mutants(live_src: str):
    env_fn = extract_fn(live_src, ENV_FN)
    kern = extract_fn(live_src, KERNEL)
    orig = extract_fn(live_src, ORIG_KERNEL)
    launcher = extract_fn(live_src, LAUNCHER)

    def rep_once(text, old, new):
        assert old in text, f"missing mutation anchor: {old[:60]!r}"
        return text.replace(old, new, 1)

    def remove_if_block(text, cond):
        idx = text.find(cond)
        assert idx >= 0, f"missing cond {cond}"
        ob = text.find("{", idx)
        assert ob >= 0
        end = match_brace(text, ob)
        return text[:idx] + text[end + 1:]

    def sub_fn(container, fn_text, new_fn):
        assert container.count(fn_text) == 1, "fn text not unique"
        return container.replace(fn_text, new_fn, 1)

    muts = []
    # 1) env default true
    e1 = rep_once(env_fn, "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;",
                  "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return true;")
    muts.append(("M01_ENV_DEFAULT_TRUE", sub_fn(live_src, env_fn, e1), "X36A_ENV_DEFAULT_TRUE"))
    # 2) env no abort
    e2 = rep_once(env_fn, "std::abort();", "return false;")
    muts.append(("M02_ENV_NO_ABORT", sub_fn(live_src, env_fn, e2), "X36A_ENV_ABORT_MISSING"))
    # 3) env wrong var
    e3 = env_fn.replace(ENV_VAR, "HERD_WRONG_U8_0SHFL")
    assert e3 != env_fn
    muts.append(("M03_ENV_WRONG_VAR", sub_fn(live_src, env_fn, e3), "X36A_ENV_VAR_MISSING"))
    # 4) env no stderr
    e4 = re.sub(r"\s*std::fprintf\s*\(\s*stderr[\s\S]*?\bv\s*\)\s*;", "", env_fn, count=1)
    assert e4 != env_fn and "stderr" not in e4
    muts.append(("M04_ENV_NO_STDERR", sub_fn(live_src, env_fn, e4), "X36A_ENV_STDERR_MISSING"))
    # 5) kernel contains __shfl probe
    k5 = rep_once(kern, "const int k4 = n_in >> 2;",
                  "const int k4 = n_in >> 2;\n    float _qa_shfl_probe = __shfl_xor_sync(0xffffffffu, 0.0f, 1); (void)_qa_shfl_probe;")
    muts.append(("M05_KERNEL_HAS_SHFL", sub_fn(live_src, kern, k5), "X36A_KERNEL_HAS_SHFL"))
    # 6) s_wmax aliases s_red.f
    k6 = rep_once(kern, "__shared__ float s_wmax[8];", "float* s_wmax = s_red.f;")
    muts.append(("M06_KERNEL_SMEM_ALIAS", sub_fn(live_src, kern, k6), "X36A_KERNEL_SMEM_SEPARATE_MISSING"))
    # 7) drop 6144 branch
    k7 = remove_if_block(kern, "if (n_in == 6144)")
    muts.append(("M07_KERNEL_DROP_6144", sub_fn(live_src, kern, k7), "X36A_KERNEL_BRANCH_MISSING"))
    # 8) bad launch bounds
    k8 = rep_once(kern, "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)")
    muts.append(("M08_KERNEL_BAD_LAUNCH_BOUNDS", sub_fn(live_src, kern, k8), "X36A_KERNEL_LAUNCH_BOUNDS"))
    # 9) SMEM limit raised
    k9 = rep_once(kern, "<= 1200u", "<= 4096u")
    muts.append(("M09_KERNEL_SMEM_LIMIT", sub_fn(live_src, kern, k9), "X36A_KERNEL_SMEM_LIMIT"))
    # 10) drop smooth application
    k10 = rep_once(kern, "if (w_smooth) v = imma_apply_smooth_f4(v, w_smooth, u);", "(void)w_smooth;")
    muts.append(("M10_KERNEL_DROP_SMOOTH", sub_fn(live_src, kern, k10), "X36A_KERNEL_SMOOTH_MISSING"))
    # 11) drop load_q81_f4
    k11 = rep_once(kern, "v = load_q81_f4(xb, u);", "v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);")
    muts.append(("M11_KERNEL_DROP_Q81", sub_fn(live_src, kern, k11), "X36A_KERNEL_FROM_Q81_MISSING"))
    # 12) break generic loop signature
    k12 = kern.replace("for (int u = tid; u < k4; u += 256)", "for (int u = tid; u < 0; u += 256)")
    assert k12 != kern
    muts.append(("M12_KERNEL_DROP_GENERIC", sub_fn(live_src, kern, k12), "X36A_KERNEL_BRANCH_MISSING"))
    # 13) drop smem sum reduction
    k13 = rep_once(kern, "imma_block_sum_u_256_smem(lsum, s_red.u, s_wsum)", "lsum")
    muts.append(("M13_KERNEL_NO_SMEM_SUM", sub_fn(live_src, kern, k13), "X36A_KERNEL_NO_SMEM_RED"))
    # 14) drop smem max reduction
    k14 = kern.replace("imma_block_max_256_smem(amax, s_red.f, s_wmax)", "amax")
    assert k14 != kern
    muts.append(("M14_KERNEL_NO_SMEM_MAX", sub_fn(live_src, kern, k14), "X36A_KERNEL_NO_SMEM_RED"))
    # 15) alter original kernel
    o15 = rep_once(orig, "imma_block_max_256_shfl(amax, s_max)", "imma_block_max_256_smem(amax, s_max, s_max)")
    muts.append(("M15_ORIG_KERNEL_ALTERED", sub_fn(live_src, orig, o15), "X36A_ORIG_KERNEL_ALTERED"))
    # 16) launcher threshold >= 9
    l16 = rep_once(launcher, "rows >= 8 &&", "rows >= 9 &&")
    muts.append(("M16_LAUNCHER_THRESHOLD_9", sub_fn(live_src, launcher, l16), "X36A_LAUNCHER_THRESHOLD_BAD"))
    # 17) launcher drops 0shfl <false> launch
    l17 = rep_once(launcher, f"{KERNEL}<false><<<rows, 256, 0, s>>>",
                   f"{ORIG_KERNEL}<false><<<rows, 256, 0, s>>>")
    muts.append(("M17_LAUNCHER_DROP_0SHFL", sub_fn(live_src, launcher, l17), "X36A_LAUNCHER_0SHFL_LAUNCH_MISSING"))
    # 18) launcher drops fallback <true> launch
    l18 = rep_once(launcher, f"{ORIG_KERNEL}<true><<<rows, 256, 0, s>>>",
                   f"{KERNEL}<true><<<rows, 256, 0, s>>>")
    muts.append(("M18_LAUNCHER_DROP_FALLBACK", sub_fn(live_src, launcher, l18), "X36A_LAUNCHER_FALLBACK_MISSING"))
    # 19) launcher wrong block 128
    l19 = rep_once(launcher, f"{KERNEL}<false><<<rows, 256, 0, s>>>",
                   f"{KERNEL}<false><<<rows, 128, 0, s>>>")
    muts.append(("M19_LAUNCHER_BLOCK_128", sub_fn(live_src, launcher, l19), "X36A_LAUNCHER_WRONG_BLOCK"))
    # 20) launcher drops env gate
    l20 = rep_once(launcher, f"rows >= 8 && {ENV_FN}()", "rows >= 8")
    muts.append(("M20_LAUNCHER_DROP_ENV_GATE", sub_fn(live_src, launcher, l20), "X36A_LAUNCHER_THRESHOLD_BAD"))
    return muts


class TestWaveX36AQuantCompactU8ZeroShfl(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.live_src = REPACK.read_text(encoding="utf-8")
        cls.temp = tempfile.TemporaryDirectory(prefix="herd_x36a_qa_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.tmpdir = pathlib.Path(cls.temp.name)
        cls.exe = cls.tmpdir / "x36a_witness"
        src = build_witness_source(cls.live_src)
        cls.cpp_path = cls.tmpdir / "x36a_witness.cpp"
        cls.cpp_path.write_text(src, encoding="utf-8")
        cxx = os.environ.get("CXX", "c++")
        cmd = [
            cxx, "-std=c++20", "-O2", "-D__MUSA_BUILD__",
            "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-ffp-contract=off", "-fno-strict-aliasing", "-I", str(SRC),
            "-I", str(SRC.parents[1] / "musa-compat" / "include"),
            str(cls.cpp_path), "-o", str(cls.exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if comp.returncode != 0:
            raise AssertionError(f"C++20 UBSan witness compile failed:\n{comp.stderr[:12000]}")
        cls.env_exe = build_env_test_exe(cls.live_src, cls.tmpdir)

    def _run_mode(self, mode: str, timeout: int = 180, r2=None):
        env = os.environ.copy()
        env.pop(R2_ENV, None)
        if r2 is not None:
            env[R2_ENV] = r2
        res = subprocess.run([str(self.exe), mode, "off" if r2 == "0" else "on"], env=env,
                             capture_output=True, text=True, timeout=timeout, cwd=self.tmpdir)
        self.assertEqual(res.returncode, 0,
                         f"mode={mode} failed rc={res.returncode}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        return res

    # R1: static & safety contract audit
    def test_r1_static_and_safety_contract(self):
        errs = audit_static(self.live_src)
        self.assertEqual(errs, [], f"live X36-A static audit failed: {errs}")

    # R2: 10-point fail-closed env CCT
    def test_r2_env_fail_closed_cct(self):
        base_env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
        for name, val, expected in ENV_TABLE:
            env = dict(base_env)
            if val is not None:
                env[ENV_VAR] = val
            r = subprocess.run([str(self.env_exe)], env=env, capture_output=True, text=True, timeout=20)
            if expected is None:
                self.assertNotEqual(
                    r.returncode, 0,
                    f"invalid env {name}={val!r} must abort/fail-closed, got rc=0 out={r.stdout!r}")
                self.assertIn(ENV_VAR, r.stderr,
                              f"invalid env {name}={val!r} missing var name in stderr={r.stderr!r}")
            else:
                self.assertEqual(r.returncode, 0, f"env {name}={val!r} stderr={r.stderr!r}")
                self.assertEqual(r.stdout.strip(), str(expected),
                                 f"env {name}={val!r} returned {r.stdout.strip()} != {expected}")

    # R3a: 256-fiber UBSan 0-ULP oracle (Reverse + Forward schedules)
    def test_r3_256fiber_0ulp_oracle_both_schedules(self):
        res = self._run_mode("oracle", timeout=180)
        m = re.search(r"ORACLE_OK cases=(\d+)", res.stdout)
        self.assertIsNotNone(m, f"missing ORACLE_OK in {res.stdout}")
        self.assertGreaterEqual(int(m.group(1)), 100)

    # R3b: negative witnesses + guard-page OOB check
    def test_r3_negative_witnesses_and_guard_oob(self):
        res_neg = self._run_mode("neg", timeout=120)
        self.assertIn("NEG_WITNESS_OK", res_neg.stdout)
        res_guard = self._run_mode("guard", timeout=120)
        self.assertIn("GUARD_OK", res_guard.stdout)

    # R3c: launcher dispatch boundaries + contract
    def test_r3_pmax_priority_and_reused_view(self):
        for value in (None, "0", "1"):
            with self.subTest(env=value):
                self._run_mode("pmax", r2=value)

    def test_r3_compact_r2_dual_width_and_fallbacks(self):
        for name, value, expected in R2_ENV_TABLE:
            with self.subTest(env=name):
                if expected is not None:
                    self._run_mode("r2", r2=value)
                else:
                    res = subprocess.run([str(self.exe), "r2"], env={**os.environ, R2_ENV: value},
                                         cwd=self.tmpdir, capture_output=True, text=True, timeout=20)
                    self.assertEqual(res.returncode, -signal.SIGABRT, res.stderr)
                    self.assertIn(R2_ENV, res.stderr)

    def test_r3_staged_gdn_gate_and_full_row_quantization(self):
        self._run_mode("staged")

    def test_r3_dispatch_matrix_and_contract(self):
        res_d = self._run_mode("dispatch", timeout=180)
        self.assertIn("DISPATCH_ALL_OK", res_d.stdout)
        for label in ("env=default", "env=0", "env=1"):
            self.assertIn(f"DISPATCH_OK {label}", res_d.stdout, f"missing {label} in {res_d.stdout}")
        res_c = self._run_mode("contract", timeout=120)
        self.assertIn("CONTRACT_OK", res_c.stdout)

    # R4: 20 single-fault mutants
    def test_r4_single_fault_mutants(self):
        muts = build_mutants(self.live_src)
        self.assertGreaterEqual(len(muts), 14)
        for name, msrc, expected in muts:
            errs = audit_static(msrc)
            codes = [rid for rid, _ in errs]
            self.assertIn(expected, codes,
                          f"mutant {name} not caught by {expected}; got {sorted(set(codes))} errs={errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
