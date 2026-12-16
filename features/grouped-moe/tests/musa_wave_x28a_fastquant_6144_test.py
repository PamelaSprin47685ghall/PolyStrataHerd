#!/usr/bin/env python3
"""Adversarial Wave X28-A QA: fast_quant_compact_u8_kernel n_in == 6144 one-pass branch.

Exercises the live-implemented 6144 branch (FastDF2 swi quantization) against:
  R1 static contract audit (ordering, 6 float4 fetches, zero local arrays, 24-component
     amax, positive/zero slot writes, lsum = 24u*128u, finish_row + return, intact
     2048/4096/8192/<=1024/generic branches and launcher wiring),
  R2 C++20 UBSan 256-fiber 0-ULP oracle (live source extracted, prod vs independent scalar
     reference vs generic 2-pass mutant, FROM_Q81 x rows{1,4,7,8,16} x smooth x adversarial
     profiles including all-zero, single peaks at 0/255/1023/4095/6143, negative peaks,
     rounding ties, subnormals, Inf/NaN, plus width-regression branches),
  R3 mprotect(PROT_NONE) guard-page OOB check and comparator negative self-witness,
  R4 20 single-fault mutants (all statically killed; 10 also dynamically killed by the
     C++ oracle running mutated live kernels),
  R5 launcher rejection contract (zero launches / untouched scratch) and xq precedence.
"""

import importlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

PEER = "musa_wave_n9b_down_single_tile_test"
CTA = importlib.import_module(f".{PEER}", __package__) if __package__ else importlib.import_module(PEER)
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
REPACK = SRC / "imma_repack.hip"
KERNEL = "fast_quant_compact_u8_kernel"
LAUNCHER = "imma_quant_compact_u8"
HELPERS = (
    "imma_block_max_256_shfl",
    "imma_block_sum_u_256_shfl",
    "pack4_u8_from_f4",
    "load_q81_f4",
    "imma_apply_smooth_f4",
)


def require_live_defs(src: str):
    return CTA.definition(src, KERNEL), bool_definition(src, LAUNCHER)


def bool_definition(src: str, name: str) -> str:
    return CTA.definition(src.replace(f"\nbool {name}(", f"\n__device__ bool {name}("), name)


def launch_as_call(body: str, kernel: str, wrapper: str = "submit") -> str:
    pat = re.compile(rf"\b{re.escape(kernel)}\s*<<<\s*(.*?)\s*>>>\s*\(", re.S)
    out, n = pat.subn(rf"{wrapper}({kernel}, \1, ", body)
    if n < 1:
        raise AssertionError(f"missing launch of {kernel}")
    return out


def find_if_block(src: str, cond: str):
    """Return (cond_idx, open_brace_idx, end_after_close, inner_body) for first `cond { ... }`."""
    idx = src.find(cond)
    if idx < 0:
        raise AssertionError(f"missing condition: {cond}")
    ob = src.find("{", idx)
    if ob < 0:
        raise AssertionError(f"missing open brace for: {cond}")
    depth = 0
    for i in range(ob, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return idx, ob, i + 1, src[ob + 1:i]
    raise AssertionError(f"unbalanced braces for: {cond}")


def find_else_block(body_after_positive: str):
    m = re.search(r"\belse\s*\{", body_after_positive)
    if not m:
        raise AssertionError("missing else block")
    ob = body_after_positive.find("{", m.start())
    depth = 0
    for i in range(ob, len(body_after_positive)):
        if body_after_positive[i] == "{":
            depth += 1
        elif body_after_positive[i] == "}":
            depth -= 1
            if depth == 0:
                return body_after_positive[ob + 1:i]
    raise AssertionError("unbalanced else block")


# ---------------------------------------------------------------------------
# R1 static contract audit
# ---------------------------------------------------------------------------
def check_fast_block(body: str, nf4: int, label: str, errs):
    expected_offsets = [256 * i for i in range(nf4)]

    fetches = []
    for m in re.finditer(
        r"const\s+float4\s+v(\d+)\s*=\s*fetch_f4\(\s*tid(?:\s*\+\s*(\d+))?\s*\)\s*;",
        body,
    ):
        fetches.append((int(m.group(1)), int(m.group(2) or 0)))
    if len(fetches) != nf4 or sorted(fetches) != [(i, 256 * i) for i in range(nf4)]:
        errs.append((f"E_{label}_FETCH_OFFSETS", f"unexpected fetch_f4 assignments: {fetches}"))

    if re.search(r"\b(?:float4|float|uint32_t|int|uint16_t|uint8_t|unsigned)\s+\w+\s*\[", body):
        errs.append((f"E_{label}_LOCAL_ARRAY", "runtime/thread-local array declaration found"))

    if "const float row_amax" not in body:
        errs.append((f"E_{label}_AMAX_COMPONENTS", "missing row_amax declaration"))
    else:
        pre = body[:body.index("const float row_amax")]
        missing = []
        for i in range(nf4):
            for c in "xyzw":
                if f"fabsf(v{i}.{c})" not in pre:
                    missing.append(f"fabsf(v{i}.{c})")
        if missing:
            errs.append((f"E_{label}_AMAX_COMPONENTS", f"amax missing components: {missing[:6]}"))

    if not re.search(
        r"const\s+float\s+row_amax\s*=\s*imma_block_max_256_shfl\(\s*amax\s*,\s*s_max\s*\)\s*;",
        body,
    ):
        errs.append((f"E_{label}_AMAX_SHUFFLE", "missing imma_block_max_256_shfl(amax, s_max)"))

    if not re.search(
        r"const\s+float\s+scale\s*=\s*\(\s*row_amax\s*>\s*0\.0f\s*\)\s*\?\s*"
        r"\(\s*row_amax\s*\*\s*\(\s*1\.0f\s*/\s*127\.0f\s*\)\s*\)\s*:\s*0\.0f\s*;",
        body,
    ):
        errs.append((f"E_{label}_SCALE_EXPR", "scale expression changed"))

    if not re.search(
        r"const\s+float\s+inv\s*=\s*\(\s*row_amax\s*>\s*0\.0f\s*\)\s*\?\s*"
        r"\(\s*127\.0f\s*/\s*row_amax\s*\)\s*:\s*0\.0f\s*;",
        body,
    ):
        errs.append((f"E_{label}_INV_EXPR", "inv expression changed"))

    try:
        _, _, pos_end, pos_body = find_if_block(body, "if (row_amax > 0.0f)")
    except AssertionError as exc:
        errs.append((f"E_{label}_POS_SLOTS", str(exc)))
        pos_end = -1
    else:
        pos_calls = []
        for m in re.finditer(
            r"dst\[\s*tid(?:\s*\+\s*(\d+))?\s*\]\s*=\s*pack4_u8_from_f4\(\s*v(\d+)\s*,\s*inv\s*,\s*lsum\s*\)\s*;",
            pos_body,
        ):
            pos_calls.append((int(m.group(2)), int(m.group(1) or 0)))
        if len(pos_calls) != nf4 or sorted(pos_calls) != [(i, 256 * i) for i in range(nf4)]:
            errs.append((f"E_{label}_POS_SLOTS", f"unexpected positive pack slots: {pos_calls}"))
        if len(re.findall(r"pack4_u8_from_f4", pos_body)) != nf4:
            errs.append((f"E_{label}_POS_SLOTS", "extra or missing pack4_u8_from_f4 calls"))

    if pos_end >= 0:
        try:
            else_body = find_else_block(body[pos_end:])
        except AssertionError as exc:
            errs.append((f"E_{label}_ZERO_BRANCH", str(exc)))
        else:
            zeros = []
            for m in re.finditer(
                r"dst\[\s*tid(?:\s*\+\s*(\d+))?\s*\]\s*=\s*0x80808080u\s*;",
                else_body,
            ):
                zeros.append(int(m.group(1) or 0))
            if len(zeros) != nf4 or sorted(zeros) != sorted(expected_offsets):
                errs.append((f"E_{label}_ZERO_BRANCH", f"unexpected zero-branch slots: {zeros}"))
            if not re.search(rf"lsum\s*=\s*{nf4 * 4}u\s*\*\s*128u\s*;", else_body):
                errs.append((f"E_{label}_ZERO_BRANCH", "wrong all-zero lsum"))

    if not re.search(r"finish_row\s*\(\s*scale\s*,\s*lsum\s*\)\s*;", body):
        errs.append((f"E_{label}_NO_FINISH", "missing finish_row(scale, lsum)"))
    elif not re.search(r"finish_row\s*\(\s*scale\s*,\s*lsum\s*\)\s*;\s*return\s*;\s*$", body.rstrip()):
        errs.append((f"E_{label}_FINISH_RETURN", "branch must end with finish_row(scale, lsum); return;"))


def audit_r1(src: str):
    errs = []
    try:
        kern = CTA.definition(src, KERNEL)
    except AssertionError as exc:
        return [("E_KERNEL_MISSING", str(exc))]
    try:
        launcher = bool_definition(src, LAUNCHER)
    except AssertionError as exc:
        errs.append(("E_LAUNCHER", str(exc)))
        launcher = ""

    conds = [
        ("2048", "if (n_in == 2048)"),
        ("4096", "if (n_in == 4096)"),
        ("6144", "if (n_in == 6144)"),
        ("8192", "if (n_in == 8192)"),
        ("LE1024", "if (n_in <= 1024)"),
    ]
    idx = {}
    for label, cond in conds:
        pos = kern.find(cond)
        idx[label] = pos
        if pos < 0:
            errs.append((f"E_{label}_BRANCH_MISSING", f"missing {cond}"))

    if all(idx[l] >= 0 for l, _ in conds):
        order = [idx[l] for l, _ in conds]
        if order != sorted(order):
            errs.append(("E_BRANCH_ORDER", f"expected 2048<4096<6144<8192<=1024, got {order}"))

    for label, nf4 in (("2048", 2), ("4096", 4), ("6144", 6), ("8192", 8)):
        cond = dict(conds)[label]
        if idx[label] < 0:
            continue
        try:
            _, _, _, body = find_if_block(kern, cond)
        except AssertionError as exc:
            errs.append((f"E_{label}_BRANCH_MISSING", str(exc)))
            continue
        check_fast_block(body, nf4, label, errs)

    if idx["LE1024"] >= 0:
        try:
            _, _, _, body = find_if_block(kern, "if (n_in <= 1024)")
            if not re.search(r"lsum\s*=\s*4u\s*\*\s*128u\s*;", body):
                errs.append(("E_LE1024_BRANCH", "missing lsum = 4u * 128u"))
            if "pack4_u8_from_f4(v0, inv, lsum)" not in body:
                errs.append(("E_LE1024_BRANCH", "missing pack4 for v0"))
            if "0x80808080u" not in body or "finish_row(scale, lsum);" not in body:
                errs.append(("E_LE1024_BRANCH", "incomplete <=1024 path"))
        except AssertionError as exc:
            errs.append(("E_LE1024_BRANCH", str(exc)))

    if idx["LE1024"] >= 0:
        try:
            _, _, le_end, _ = find_if_block(kern, "if (n_in <= 1024)")
            tail = kern[le_end:]
            if "for (int u = tid; u < k4; u += 256)" not in tail:
                errs.append(("E_GENERIC_BRANCH", "missing streaming generic loop"))
            if "lsum += 4u * 128u;" not in tail:
                errs.append(("E_GENERIC_BRANCH", "generic zero-branch lsum changed"))
            if "dst[u] = pack4_u8_from_f4(fetch_f4(u), inv, lsum);" not in tail:
                errs.append(("E_GENERIC_BRANCH", "generic pack line changed"))
            if "finish_row(scale, lsum);" not in tail:
                errs.append(("E_GENERIC_BRANCH", "generic finish_row missing"))
        except AssertionError as exc:
            errs.append(("E_GENERIC_BRANCH", str(exc)))

    if launcher:
        if not re.search(
            r"fast_quant_compact_u8_kernel\s*<\s*true\s*>\s*<<<\s*rows\s*,\s*256\s*,\s*0\s*,\s*s\s*>>>",
            launcher,
        ):
            errs.append(("E_LAUNCHER", "xq launch grid/block/stream changed"))
        if not re.search(
            r"fast_quant_compact_u8_kernel\s*<\s*false\s*>\s*<<<\s*rows\s*,\s*256\s*,\s*0\s*,\s*s\s*>>>",
            launcher,
        ):
            errs.append(("E_LAUNCHER", "fp32 launch grid/block/stream changed"))
        if "xq_bytes, xq_row_bytes" not in launcher or "x, nullptr, 0" not in launcher:
            errs.append(("E_LAUNCHER", "launcher argument wiring changed"))
    return errs


# ---------------------------------------------------------------------------
# C++20 UBSan 256-fiber witness generation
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
        "    if (v <= -2147483648.0f) return -2147483647 - 1;\n"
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
    return sched


HOST = r'''
#include "imma_repack.hpp"
#include <functional>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
using namespace herd::grouped_moe;
using cudaStream_t = void*;
static void record_u4(const uint4*) {}
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
constexpr int QK8_1 = 32;
struct block_q8_1 { uint32_t ds; int8_t qs[QK8_1]; };
static __half __low2half(uint32_t ds) { return __half(ds); }

static int launches = 0;
static int last_grid = -1;
static int last_block = -1;
static std::function<void()> step;
template <class Kernel, class... Args>
static void submit(Kernel fn, int grid, int block, int, cudaStream_t stream, Args... args) {
    (void)stream;
    require(block == threads, "bad launch block size");
    ++launches;
    last_grid = grid;
    last_block = block;
    step = [&] { fn(args...); };
    for (blockIdx.x = 0; blockIdx.x < grid; ++blockIdx.x) execute(+[] { step(); });
    step = {};
}
'''

DRIVER = r'''
constexpr int kProfCount = 12;

static void fill_fp32_row(int n_in, int prof, float* row) {
    if (n_in != 6144) {
        if (prof == 0) {
            for (int j = 0; j < n_in; ++j) row[j] = 0.0f;
            return;
        }
        for (int j = 0; j < n_in; ++j) row[j] = float(((j * 13 + 7) % 29) - 14) * 0.03125f;
        if (prof == 1) row[0] = 1000.0f;
        else if (prof == 2) row[n_in - 1] = -777.5f;
        else if (prof == 3) { row[n_in / 2] = 127.0f; row[1] = -0.5f; }
        return;
    }
    for (int j = 0; j < n_in; ++j) row[j] = float(((j * 13 + 7 + prof * 17) % 29) - 14) * 0.03125f;
    switch (prof) {
        case 0: for (int j = 0; j < n_in; ++j) row[j] = 0.0f; break;
        case 1: row[0] = 1000.0f; break;
        case 2: row[255] = -777.5f; break;
        case 3: row[1023] = 512.0f; break;
        case 4: row[4095] = -333.25f; break;
        case 5: row[6143] = 900.125f; break;
        case 6: {
            static const float pat[] = {
                0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 126.5f, -126.5f,
                127.0f, -127.0f, 0.0f, -0.0f, 63.5f, -63.5f, 1.0f / 3.0f, -1.0f / 3.0f
            };
            row[0] = 127.0f;
            for (int j = 1; j < n_in; ++j) row[j] = pat[(j - 1) % int(sizeof(pat) / sizeof(pat[0]))];
            break;
        }
        case 7: for (int j = 0; j < n_in; ++j) row[j] = float((j % 7) - 3) * 1e-40f; break;
        case 8: row[777] = std::numeric_limits<float>::infinity(); break;
        case 9: row[555] = std::numeric_limits<float>::quiet_NaN(); break;
        case 10: for (int j = 0; j < n_in; ++j) row[j] = std::numeric_limits<float>::quiet_NaN(); break;
        case 11: row[3074] = -888.0f; break; // v3.z of thread 0
        default: break;
    }
}

static void fill_q81_row(int n_in, int prof, uint8_t* row_bytes) {
    const int nb = n_in / 32;
    block_q8_1* blocks = reinterpret_cast<block_q8_1*>(row_bytes);
    auto set_d = [&](int b, uint16_t bits) { blocks[b].ds = (0x5555u << 16) | uint32_t(bits); };
    for (int b = 0; b < nb; ++b) {
        set_d(b, (b & 1) ? 0x3c00u : 0x3800u); // 1.0 / 0.5
        for (int q = 0; q < 32; ++q)
            blocks[b].qs[q] = int8_t(((b * 31 + q * 17 + prof * 13) % 13) - 6);
    }
    if (n_in != 6144) {
        if (prof == 0) {
            for (int b = 0; b < nb; ++b) for (int q = 0; q < 32; ++q) blocks[b].qs[q] = 0;
        } else if (prof == 1) {
            blocks[0].qs[0] = 127;
        } else if (prof == 2) {
            blocks[nb - 1].qs[31] = -127;
        }
        return;
    }
    switch (prof) {
        case 0: for (int b = 0; b < nb; ++b) for (int q = 0; q < 32; ++q) blocks[b].qs[q] = 0; break;
        case 1: set_d(0, 0x3c00u); blocks[0].qs[0] = 127; break;
        case 2: set_d(7, 0x3800u); blocks[7].qs[31] = -127; break;
        case 3: set_d(31, 0x4000u); blocks[31].qs[31] = 127; break;
        case 4: set_d(127, 0x3400u); blocks[127].qs[31] = -127; break;
        case 5: set_d(191, 0x4400u); blocks[191].qs[31] = 100; break;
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
        case 7: {
            for (int b = 0; b < nb; ++b) {
                set_d(b, 0x0001u); // min half subnormal 2^-24
                for (int q = 0; q < 32; ++q) blocks[b].qs[q] = int8_t(((b + q) & 1) ? 1 : -1);
            }
            blocks[0].qs[3] = 127;
            break;
        }
        case 8: {
            set_d(50, 0x7c00u); // half +Inf
            for (int q = 0; q < 32; ++q) blocks[50].qs[q] = (q == 5) ? 1 : 0; // 0*Inf = NaN, one Inf
            break;
        }
        case 9: {
            set_d(100, 0x7e00u); // half NaN
            for (int q = 0; q < 32; ++q) blocks[100].qs[q] = int8_t((q % 5) + 1);
            break;
        }
        default: break;
    }
}

static void fill_smooth(int n_in, std::vector<uint16_t>& sm) {
    sm.resize(size_t(n_in));
    static const uint16_t h[] = {0x3800u, 0x3c00u, 0x4000u, 0x3400u}; // 0.5,1,2,0.25
    for (int j = 0; j < n_in; ++j) sm[size_t(j)] = h[j & 3];
}

struct Outputs {
    std::vector<uint32_t> u32;
    std::vector<float> scales;
    std::vector<uint32_t> sums;
};

static bool same_outputs(const Outputs& a, const Outputs& b) {
    if (a.u32 != b.u32 || a.sums != b.sums) return false;
    if (a.scales.size() != b.scales.size()) return false;
    return a.scales.empty() ||
           std::memcmp(a.scales.data(), b.scales.data(), a.scales.size() * sizeof(float)) == 0;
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
                uint32_t code;
                if (amax > 0.0f) {
                    int qi = __float2int_rn(vals[size_t(4 * u + c)] * inv);
                    qi = std::max(-127, std::min(127, qi));
                    code = uint32_t(qi + 128);
                } else {
                    code = 128u;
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

static bool check_view(const ImmaCompactX& view, const std::vector<uint8_t>& scratch, size_t need,
                       int n_in, int rows, const Outputs& ref, std::string& why) {
    const size_t codes_b = imma_align16(size_t(rows) * size_t(n_in));
    const size_t scales_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t sums_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    const uint8_t* base = scratch.data();
    if (view.n_in != n_in || view.rows != rows) { why = "view metadata mismatch"; return false; }
    if (view.x_u32 != reinterpret_cast<const uint32_t*>(base)) { why = "x_u32 offset mismatch"; return false; }
    if (view.x_scales != reinterpret_cast<const float*>(base + codes_b)) { why = "x_scales offset mismatch"; return false; }
    if (view.x_sums != reinterpret_cast<const uint32_t*>(base + codes_b + scales_b)) { why = "x_sums offset mismatch"; return false; }
    if (codes_b + scales_b + sums_b != need) { why = "compact bytes arithmetic mismatch"; return false; }

    for (size_t i = size_t(rows) * size_t(n_in); i < codes_b; ++i)
        if (base[i] != 0xa5u) { why = "codes padding overwritten"; return false; }
    for (size_t i = codes_b + size_t(rows) * sizeof(float); i < codes_b + scales_b; ++i)
        if (base[i] != 0xa5u) { why = "scales padding overwritten"; return false; }
    for (size_t i = codes_b + scales_b + size_t(rows) * sizeof(uint32_t); i < need; ++i)
        if (base[i] != 0xa5u) { why = "sums padding overwritten"; return false; }
    for (size_t i = need; i < need + 32u; ++i)
        if (base[i] != 0xa5u) { why = "scratch tail overwritten"; return false; }

    const size_t k4 = size_t(n_in) >> 2;
    for (size_t r = 0; r < size_t(rows); ++r) {
        for (size_t u = 0; u < k4; ++u) {
            const uint32_t got = view.x_u32[r * k4 + u];
            const uint32_t want = ref.u32[r * k4 + u];
            if (got != want) {
                why = "x_u32 mismatch row=" + std::to_string(r) + " u=" + std::to_string(u) +
                      " got=" + std::to_string(got) + " want=" + std::to_string(want);
                return false;
            }
        }
        if (std::memcmp(&view.x_scales[r], &ref.scales[r], sizeof(float)) != 0) {
            why = "x_scales bit mismatch row=" + std::to_string(r);
            return false;
        }
        if (view.x_sums[r] != ref.sums[r]) {
            why = "x_sums mismatch row=" + std::to_string(r) +
                  " got=" + std::to_string(view.x_sums[r]) + " want=" + std::to_string(ref.sums[r]);
            return false;
        }
    }
    return true;
}

using QuantFn = bool(*)(const float*, const void*, int, int, void*, size_t, void*, ImmaCompactX*, const uint16_t*);

static bool call_and_verify(const char* tag, QuantFn fn, int n_in, int rows, bool from_q81, bool smooth,
                            int prof_base, Outputs& out, std::string& why, bool pass_x_with_xq = false) {
    (void)tag;
    const size_t xq_row_bytes = (n_in / 32) * sizeof(block_q8_1);
    std::vector<float> x(size_t(rows) * size_t(n_in), 0.0f);
    std::vector<uint8_t> xq(size_t(rows) * xq_row_bytes, 0);
    std::vector<uint16_t> sm;
    if (smooth) fill_smooth(n_in, sm);
    for (int r = 0; r < rows; ++r) {
        const int prof = (prof_base + r) % kProfCount;
        if (from_q81) {
            fill_q81_row(n_in, prof, xq.data() + size_t(r) * xq_row_bytes);
            if (pass_x_with_xq) {
                float* xr = x.data() + size_t(r) * size_t(n_in);
                for (int j = 0; j < n_in; ++j) xr[j] = 123456.0f + float(j % 17);
            }
        } else {
            fill_fp32_row(n_in, prof, x.data() + size_t(r) * size_t(n_in));
        }
    }

    Outputs ref;
    build_reference(n_in, rows, from_q81, from_q81 ? nullptr : x.data(),
                    from_q81 ? xq.data() : nullptr, xq_row_bytes,
                    smooth ? sm.data() : nullptr, smooth, ref);

    const size_t need = imma_compact_x_bytes(n_in, rows);
    if (need == 0) { why = "zero compact bytes"; return false; }
    std::vector<uint8_t> scratch(need + 32, 0xa5);
    ImmaCompactX view{};
    launches = 0;
    last_grid = -1;
    last_block = -1;
    const float* xarg = (!from_q81 || pass_x_with_xq) ? x.data() : nullptr;
    const void* xqarg = from_q81 ? static_cast<const void*>(xq.data()) : nullptr;
    bool ok;
    try {
        ok = fn(xarg, xqarg, n_in, rows, scratch.data(), need, reinterpret_cast<void*>(0x1),
                &view, smooth ? sm.data() : nullptr);
    } catch (const std::exception& e) {
        why = std::string("exception: ") + e.what();
        return false;
    }
    if (!ok) { why = "launcher returned false"; return false; }
    if (launches != 1 || last_grid != rows || last_block != 256) {
        why = "unexpected launches=" + std::to_string(launches) + " grid=" + std::to_string(last_grid) +
              " block=" + std::to_string(last_block);
        return false;
    }
    if (!check_view(view, scratch, need, n_in, rows, ref, why)) return false;

    out.u32.assign(view.x_u32, view.x_u32 + size_t(rows) * size_t(n_in / 4));
    out.scales.assign(view.x_scales, view.x_scales + rows);
    out.sums.assign(view.x_sums, view.x_sums + rows);
    return true;
}

static int run_oracle() {
    int cases = 0;
    const int widths[] = {1024, 1536, 2048, 4096, 6144, 8192};
    for (int w : widths) {
        for (int q8 = 0; q8 <= 1; ++q8) {
            for (int sm = 0; sm <= 1; ++sm) {
                const int rows = (w == 6144) ? 4 : 3;
                Outputs o, g;
                std::string why;
                if (!call_and_verify("prod", prod::imma_quant_compact_u8, w, rows, q8 != 0, sm != 0, 0, o, why)) {
                    std::cerr << "ORACLE_FAIL prod width=" << w << " q8=" << q8 << " smooth=" << sm
                              << ": " << why << "\n";
                    return 1;
                }
                if (!call_and_verify("generic", generic_ref::imma_quant_compact_u8, w, rows, q8 != 0, sm != 0, 0, g, why)) {
                    std::cerr << "ORACLE_FAIL generic width=" << w << " q8=" << q8 << " smooth=" << sm
                              << ": " << why << "\n";
                    return 1;
                }
                if (!same_outputs(o, g)) {
                    std::cerr << "ORACLE_FAIL prod!=generic width=" << w << " q8=" << q8 << " smooth=" << sm << "\n";
                    return 1;
                }
                ++cases;
            }
        }
    }

    const int row_list[] = {1, 4, 7, 8, 16};
    const int prof_bases[] = {0, 7};
    for (int rows : row_list) {
        for (int q8 = 0; q8 <= 1; ++q8) {
            for (int sm = 0; sm <= 1; ++sm) {
                for (int pb : prof_bases) {
                    Outputs o, g;
                    std::string why;
                    if (!call_and_verify("prod", prod::imma_quant_compact_u8, 6144, rows, q8 != 0, sm != 0, pb, o, why)) {
                        std::cerr << "ORACLE_FAIL prod width=6144 rows=" << rows << " q8=" << q8
                                  << " smooth=" << sm << " pb=" << pb << ": " << why << "\n";
                        return 1;
                    }
                    if (!call_and_verify("generic", generic_ref::imma_quant_compact_u8, 6144, rows, q8 != 0, sm != 0, pb, g, why)) {
                        std::cerr << "ORACLE_FAIL generic width=6144 rows=" << rows << " q8=" << q8
                                  << " smooth=" << sm << " pb=" << pb << ": " << why << "\n";
                        return 1;
                    }
                    if (!same_outputs(o, g)) {
                        std::cerr << "ORACLE_FAIL prod!=generic width=6144 rows=" << rows << " q8=" << q8
                                  << " smooth=" << sm << " pb=" << pb << "\n";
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

static int run_guard() {
    const int n_in = 6144;
    const int rows = 4;
    const size_t row_bytes = size_t(n_in) * sizeof(float); // 24576 = 6 pages
    const size_t data_bytes = row_bytes * size_t(rows);
    const size_t map_bytes = data_bytes + 4096u;
    void* map = mmap(nullptr, map_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) { std::cerr << "GUARD mmap failed\n"; return 1; }
    if (mprotect(map, data_bytes, PROT_READ | PROT_WRITE) != 0) {
        std::cerr << "GUARD mprotect fp failed\n";
        munmap(map, map_bytes);
        return 1;
    }
    float* fp = static_cast<float*>(map);
    for (int r = 0; r < rows; ++r) fill_fp32_row(n_in, 1 + r, fp + size_t(r) * size_t(n_in));
    const size_t need = imma_compact_x_bytes(n_in, rows);
    std::vector<uint8_t> scratch(need + 32, 0xa5);
    ImmaCompactX view{};
    launches = 0;
    const bool ok = prod::imma_quant_compact_u8(fp, nullptr, n_in, rows, scratch.data(), need,
                                                reinterpret_cast<void*>(0x1), &view, nullptr);
    if (!ok || launches != 1 || last_grid != rows || last_block != 256) {
        std::cerr << "GUARD fp call failed ok=" << ok << " launches=" << launches
                  << " grid=" << last_grid << " block=" << last_block << "\n";
        munmap(map, map_bytes);
        return 1;
    }
    Outputs ref;
    build_reference(n_in, rows, false, fp, nullptr, 0, nullptr, false, ref);
    std::string why;
    if (!check_view(view, scratch, need, n_in, rows, ref, why)) {
        std::cerr << "GUARD fp mismatch: " << why << "\n";
        munmap(map, map_bytes);
        return 1;
    }

    // Q8_1 guard: one row of 192*36 = 6912 bytes ending at the guard page boundary (2 data pages).
    const size_t qrow = size_t(n_in / 32) * sizeof(block_q8_1); // 6912
    const size_t qdata = ((qrow + 4095u) / 4096u) * 4096u;      // 8192
    const size_t qstart = qdata - qrow;                          // 1280, 16B aligned
    void* qmap = mmap(nullptr, qdata + 4096u, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (qmap == MAP_FAILED) {
        std::cerr << "GUARD qmap mmap failed\n";
        munmap(map, map_bytes);
        return 1;
    }
    if (mprotect(qmap, qdata, PROT_READ | PROT_WRITE) != 0) {
        std::cerr << "GUARD qmap mprotect failed\n";
        munmap(qmap, qdata + 4096u);
        munmap(map, map_bytes);
        return 1;
    }
    uint8_t* qrow_ptr = static_cast<uint8_t*>(qmap) + qstart;
    fill_q81_row(n_in, 6, qrow_ptr);
    const size_t need1 = imma_compact_x_bytes(n_in, 1);
    std::vector<uint8_t> scratch1(need1 + 32, 0xa5);
    ImmaCompactX view1{};
    launches = 0;
    const bool ok1 = prod::imma_quant_compact_u8(nullptr, qrow_ptr, n_in, 1, scratch1.data(), need1,
                                                 reinterpret_cast<void*>(0x1), &view1, nullptr);
    if (!ok1 || launches != 1) {
        std::cerr << "GUARD q8 call failed\n";
        munmap(qmap, qdata + 4096u);
        munmap(map, map_bytes);
        return 1;
    }
    Outputs ref1;
    build_reference(n_in, 1, true, nullptr, qrow_ptr, qrow, nullptr, false, ref1);
    if (!check_view(view1, scratch1, need1, n_in, 1, ref1, why)) {
        std::cerr << "GUARD q8 mismatch: " << why << "\n";
        munmap(qmap, qdata + 4096u);
        munmap(map, map_bytes);
        return 1;
    }

    // Negative check: reading the first guard byte must SIGSEGV.
    pid_t pid = fork();
    if (pid < 0) {
        std::cerr << "GUARD fork failed\n";
        munmap(qmap, qdata + 4096u);
        munmap(map, map_bytes);
        return 1;
    }
    if (pid == 0) {
        volatile uint8_t sink = *(volatile uint8_t*)(static_cast<uint8_t*>(map) + data_bytes);
        (void)sink;
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        std::cerr << "GUARD waitpid failed\n";
        munmap(qmap, qdata + 4096u);
        munmap(map, map_bytes);
        return 1;
    }
    munmap(qmap, qdata + 4096u);
    munmap(map, map_bytes);
    if (!(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV)) {
        std::cerr << "GUARD_OOB_FAIL status=" << status << "\n";
        return 1;
    }
    std::cout << "GUARD_OK\n";
    return 0;
}

static int run_neg_witness() {
    Outputs got;
    std::string why;
    if (!call_and_verify("neg", prod::imma_quant_compact_u8, 6144, 4, false, false, 0, got, why)) {
        std::cerr << "NEG base failed: " << why << "\n";
        return 1;
    }
    Outputs bad_slot = got;
    bad_slot.u32[0] ^= 1u;
    if (same_outputs(bad_slot, got)) {
        std::cerr << "NEG missing-slot corruption not detected\n";
        return 1;
    }
    Outputs bad_lsum = got;
    bad_lsum.sums[0] = 256u * 16u * 128u; // per-thread lsum erroneously 16u*128u on zero row
    if (same_outputs(bad_lsum, got)) {
        std::cerr << "NEG lsum=16u*128u corruption not detected\n";
        return 1;
    }
    if (got.sums[0] != 256u * 24u * 128u) {
        std::cerr << "NEG zero-row expected sum wrong: " << got.sums[0] << "\n";
        return 1;
    }
    std::cout << "NEG_WITNESS_OK\n";
    return 0;
}

static int run_contract() {
    const int n_in = 6144;
    const int rows = 2;
    std::vector<float> x(size_t(rows) * size_t(n_in), 0.0f);
    for (int r = 0; r < rows; ++r) fill_fp32_row(n_in, 1 + r, x.data() + size_t(r) * size_t(n_in));
    const size_t need = imma_compact_x_bytes(n_in, rows);
    std::vector<uint8_t> scratch(need + 32, 0xa5);
    std::vector<uint8_t> before = scratch;
    ImmaCompactX view{};
    void* stream = reinterpret_cast<void*>(0x1);
    const ImmaCompactX saved_view = view;

    auto expect_reject = [&](const char* name, bool ok) {
        if (ok || launches != 0 || scratch != before || std::memcmp(&view, &saved_view, sizeof(view)) != 0) {
            std::cerr << "CONTRACT_FAIL invalid call admitted: " << name
                      << " ok=" << ok << " launches=" << launches << "\n";
            return false;
        }
        return true;
    };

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
        const uint16_t* smooth;
    };
    std::vector<uint16_t> sm(size_t(n_in), 0x3c00u);
    std::vector<uint8_t> xq(size_t(rows) * size_t((n_in / 32) * sizeof(block_q8_1)), 0);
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
        {"q8_unaligned_48", x.data(), xq.data(), 48, rows, scratch.data(), need, stream, &view, nullptr},
        {"smooth_ignored_on_reject", x.data(), nullptr, n_in, rows, scratch.data(), need - 1, stream, &view, sm.data()},
    };
    for (const auto& b : bad) {
        launches = 999; // prove launcher never even attempts a launch on rejection
        const bool ok = prod::imma_quant_compact_u8(
            b.x, b.xq, b.n_in, b.rows, b.scratch, b.scratch_bytes, b.stream, b.out, b.smooth);
        if (ok || launches != 999 || scratch != before || std::memcmp(&view, &saved_view, sizeof(view)) != 0) {
            std::cerr << "CONTRACT_FAIL bad call: " << b.name << " ok=" << ok
                      << " launches=" << launches << "\n";
            return 1;
        }
    }

    // If both xq and x are provided, xq MUST win (contract comment in launcher).
    Outputs o;
    std::string why;
    if (!call_and_verify("xq_precedence", prod::imma_quant_compact_u8, 6144, 2, true, false, 2, o, why, true)) {
        std::cerr << "CONTRACT_FAIL xq precedence: " << why << "\n";
        return 1;
    }
    if (!call_and_verify("xq_precedence_smooth", prod::imma_quant_compact_u8, 6144, 2, true, true, 5, o, why, true)) {
        std::cerr << "CONTRACT_FAIL xq precedence smooth: " << why << "\n";
        return 1;
    }
    std::cout << "CONTRACT_OK\n";
    return 0;
}

static int run_mutants() {
    struct MutEntry {
        const char* name;
        QuantFn fn;
        int n_in;
        int rows;
        bool q8;
        bool smooth;
        int prof_base;
    };
    const MutEntry entries[] = {
        {"M05_MISSING_V5_FETCH", mut_m05::imma_quant_compact_u8, 6144, 4, false, false, 5},
        {"M06_POS_MISSING_1280", mut_m06::imma_quant_compact_u8, 6144, 2, false, false, 6},
        {"M07_POS_SWAP_V2_V3", mut_m07::imma_quant_compact_u8, 6144, 2, false, false, 3},
        {"M08_POS_JUNK_LSUM", mut_m08::imma_quant_compact_u8, 6144, 2, false, false, 6},
        {"M09_AMAX_DROP_V5", mut_m09::imma_quant_compact_u8, 6144, 2, false, false, 5},
        {"M10_AMAX_DROP_ABS_V3Z", mut_m10::imma_quant_compact_u8, 6144, 2, false, false, 11},
        {"M11_POS_INV_126", mut_m11::imma_quant_compact_u8, 6144, 2, false, false, 1},
        {"M12_ZERO_LSUM_16", mut_m12::imma_quant_compact_u8, 6144, 2, false, false, 0},
        {"M13A_ZERO_MISSING_1280", mut_m13a::imma_quant_compact_u8, 6144, 2, false, false, 0},
        {"M15_4096_LSUM_15", mut_m15::imma_quant_compact_u8, 4096, 2, false, false, 0},
        {"M17_8192_DROP_V7", mut_m17::imma_quant_compact_u8, 8192, 3, false, false, 0},
        {"M18_GENERIC_LSUM_3", mut_m18::imma_quant_compact_u8, 1536, 2, false, false, 0},
        {"M19_LAUNCHER_BLOCK_128", mut_m19::imma_quant_compact_u8, 6144, 1, false, false, 1},
    };
    int killed = 0;
    for (const auto& e : entries) {
        Outputs o;
        std::string why;
        bool intact;
        try {
            intact = call_and_verify(e.name, e.fn, e.n_in, e.rows, e.q8, e.smooth, e.prof_base, o, why);
        } catch (const std::exception& exc) {
            intact = false;
            why = std::string("exception: ") + exc.what();
        }
        if (intact) {
            std::cerr << "MUTANT_SURVIVED " << e.name << "\n";
            return 1;
        }
        std::cout << "MUTANT_KILLED " << e.name << " (" << why << ")\n";
        ++killed;
    }
    std::cout << "MUTANTS_KILLED " << killed << "/" << int(sizeof(entries) / sizeof(entries[0])) << "\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        auto state = std::make_unique<Cta>();
        cta = state.get();
        const std::string mode = (argc > 1) ? argv[1] : "oracle";
        if (mode == "oracle") return run_oracle();
        if (mode == "guard") return run_guard();
        if (mode == "neg") return run_neg_witness();
        if (mode == "contract") return run_contract();
        if (mode == "mutants") return run_mutants();
        std::cerr << "unknown mode: " << mode << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
'''


def build_mutant_namespaces(live_src: str):
    orig_kernel, orig_launcher = require_live_defs(live_src)
    helpers = [CTA.definition(live_src, name) for name in HELPERS]
    launcher_calls = launch_as_call(orig_launcher, f"{KERNEL}<true>")
    launcher_calls = launch_as_call(launcher_calls, f"{KERNEL}<false>")

    def rebuild_src(kernel_text=orig_kernel, launcher_text=orig_launcher):
        out = live_src
        if kernel_text != orig_kernel:
            if out.count(orig_kernel) != 1:
                raise AssertionError("orig kernel does not appear exactly once")
            out = out.replace(orig_kernel, kernel_text)
        if launcher_text != orig_launcher:
            live_l = orig_launcher.replace("__device__ ", "", 1)
            if out.count(live_l) != 1:
                raise AssertionError("live launcher does not appear exactly once")
            out = out.replace(live_l, launcher_text)
        return out

    # Find blocks once.
    def mutate_in_block(kernel_text, cond, pattern, repl, count=1):
        _, ob, i1, body = find_if_block(kernel_text, cond)
        new_body, n = re.subn(pattern, repl, body, count=count, flags=re.S)
        if n != count:
            raise AssertionError(f"pattern count={n} for {pattern} in {cond}")
        return kernel_text[:ob + 1] + new_body + kernel_text[i1 - 1:]

    def remove_block(kernel_text, cond):
        i0, _, i1, _ = find_if_block(kernel_text, cond)
        return kernel_text[:i0] + kernel_text[i1:]

    def swap_blocks(kernel_text, cond_a, cond_b):
        a0, _, a1, _ = find_if_block(kernel_text, cond_a)
        b0, _, b1, _ = find_if_block(kernel_text, cond_b)
        if a0 > b0:
            raise AssertionError("expected cond_a before cond_b")
        seg_a = kernel_text[a0:a1]
        seg_b = kernel_text[b0:b1]
        return kernel_text[:a0] + seg_b + "\n\n    " + seg_a + kernel_text[b1:]

    C6144 = "if (n_in == 6144)"

    # (name, mutated_kernel, mutated_launcher, expected_static_code, dynamic_namespace_or_None)
    mutants = []
    # M01 delete 6144 branch
    mk = remove_block(orig_kernel, C6144)
    mutants.append(("M01_6144_BRANCH_REMOVED", mk, orig_launcher, "E_6144_BRANCH_MISSING", None))
    # M02 missing return at end of 6144 branch
    mk = mutate_in_block(orig_kernel, C6144, r"return\s*;", ";")
    mutants.append(("M02_MISSING_RETURN", mk, orig_launcher, "E_6144_FINISH_RETURN", None))
    # M03 local array declaration
    mk = mutate_in_block(
        orig_kernel, C6144,
        r"(const\s+float4\s+v5\s*=\s*fetch_f4\(\s*tid\s*\+\s*1280\s*\)\s*;)",
        r"\1\n        float4 local_arr[6] = {v0, v1, v2, v3, v4, v5}; (void)local_arr[0];",
    )
    mutants.append(("M03_LOCAL_ARRAY", mk, orig_launcher, "E_6144_LOCAL_ARRAY", None))
    # M04 swap branch order 8192 before 6144
    mk = swap_blocks(orig_kernel, C6144, "if (n_in == 8192)")
    mutants.append(("M04_BRANCH_ORDER_SWAPPED", mk, orig_launcher, "E_BRANCH_ORDER", None))
    # M05 wrong v5 offset duplicate +1024
    mk = mutate_in_block(orig_kernel, C6144, r"fetch_f4\(\s*tid\s*\+\s*1280\s*\)", "fetch_f4(tid + 1024)")
    mutants.append(("M05_MISSING_V5_FETCH", mk, orig_launcher, "E_6144_FETCH_OFFSETS", "mut_m05"))
    # M06 positive branch missing dst[tid+1280]
    mk = mutate_in_block(
        orig_kernel, C6144,
        r"\s*dst\[\s*tid\s*\+\s*1280\s*\]\s*=\s*pack4_u8_from_f4\(\s*v5\s*,\s*inv\s*,\s*lsum\s*\)\s*;",
        "",
    )
    mutants.append(("M06_POS_MISSING_1280", mk, orig_launcher, "E_6144_POS_SLOTS", "mut_m06"))
    # M07 swap v2/v3 positive slots
    mk = mutate_in_block(
        orig_kernel, C6144,
        r"dst\[\s*tid\s*\+\s*512\s*\]\s*=\s*pack4_u8_from_f4\(\s*v2\s*,\s*inv\s*,\s*lsum\s*\)\s*;\s*"
        r"dst\[\s*tid\s*\+\s*768\s*\]\s*=\s*pack4_u8_from_f4\(\s*v3\s*,\s*inv\s*,\s*lsum\s*\)\s*;",
        "dst[tid + 512] = pack4_u8_from_f4(v3, inv, lsum);\n"
        "            dst[tid + 768] = pack4_u8_from_f4(v2, inv, lsum);",
    )
    mutants.append(("M07_POS_SWAP_V2_V3", mk, orig_launcher, "E_6144_POS_SLOTS", "mut_m07"))
    # M08 positive branch v3 uses throwaway lsum
    mk = mutate_in_block(
        orig_kernel, C6144,
        r"dst\[\s*tid\s*\+\s*768\s*\]\s*=\s*pack4_u8_from_f4\(\s*v3\s*,\s*inv\s*,\s*lsum\s*\)\s*;",
        "{ uint32_t junk = 0u; dst[tid + 768] = pack4_u8_from_f4(v3, inv, junk); }",
    )
    mutants.append(("M08_POS_JUNK_LSUM", mk, orig_launcher, "E_6144_POS_SLOTS", "mut_m08"))
    # M09 amax drops v5 line
    mk = mutate_in_block(
        orig_kernel, C6144,
        r"\s*amax\s*=\s*fmaxf\(amax,\s*fmaxf\(fmaxf\(fabsf\(v5\.x\),\s*fabsf\(v5\.y\)\),\s*"
        r"fmaxf\(fabsf\(v5\.z\),\s*fabsf\(v5\.w\)\)\)\)\s*;",
        "",
    )
    mutants.append(("M09_AMAX_DROP_V5", mk, orig_launcher, "E_6144_AMAX_COMPONENTS", "mut_m09"))
    # M10 amax drops fabsf on v3.z
    mk = mutate_in_block(orig_kernel, C6144, r"fabsf\(v3\.z\)", "v3.z")
    mutants.append(("M10_AMAX_DROP_ABS_V3Z", mk, orig_launcher, "E_6144_AMAX_COMPONENTS", "mut_m10"))
    # M11 inv 126.0f
    mk = mutate_in_block(orig_kernel, C6144, r"127\.0f\s*/\s*row_amax", "126.0f / row_amax")
    mutants.append(("M11_POS_INV_126", mk, orig_launcher, "E_6144_INV_EXPR", "mut_m11"))
    # M12 zero branch lsum 16u*128u
    mk = mutate_in_block(orig_kernel, C6144, r"lsum\s*=\s*24u\s*\*\s*128u\s*;", "lsum = 16u * 128u;")
    mutants.append(("M12_ZERO_LSUM_16", mk, orig_launcher, "E_6144_ZERO_BRANCH", "mut_m12"))
    # M13A zero branch missing 1280 slot
    mk = mutate_in_block(orig_kernel, C6144, r"\s*dst\[\s*tid\s*\+\s*1280\s*\]\s*=\s*0x80808080u\s*;", "")
    mutants.append(("M13A_ZERO_MISSING_1280", mk, orig_launcher, "E_6144_ZERO_BRANCH", "mut_m13a"))
    # M13B zero branch missing 1024 slot
    mk = mutate_in_block(orig_kernel, C6144, r"\s*dst\[\s*tid\s*\+\s*1024\s*\]\s*=\s*0x80808080u\s*;", "")
    mutants.append(("M13B_ZERO_MISSING_1024", mk, orig_launcher, "E_6144_ZERO_BRANCH", None))
    # M14 missing finish_row in 6144
    mk = mutate_in_block(orig_kernel, C6144, r"finish_row\(\s*scale\s*,\s*lsum\s*\)\s*;", "((void)scale); ((void)lsum);")
    mutants.append(("M14_MISSING_FINISH_ROW", mk, orig_launcher, "E_6144_NO_FINISH", None))
    # M15 4096 zero lsum 15u*128u
    mk = mutate_in_block(orig_kernel, "if (n_in == 4096)", r"lsum\s*=\s*16u\s*\*\s*128u\s*;", "lsum = 15u * 128u;")
    mutants.append(("M15_4096_LSUM_15", mk, orig_launcher, "E_4096_ZERO_BRANCH", "mut_m15"))
    # M16 2048 zero lsum 7u*128u
    mk = mutate_in_block(orig_kernel, "if (n_in == 2048)", r"lsum\s*=\s*8u\s*\*\s*128u\s*;", "lsum = 7u * 128u;")
    mutants.append(("M16_2048_LSUM_7", mk, orig_launcher, "E_2048_ZERO_BRANCH", None))
    # M17 8192 drop v7 write
    mk = mutate_in_block(
        orig_kernel, "if (n_in == 8192)",
        r"\s*dst\[\s*tid\s*\+\s*1792\s*\]\s*=\s*pack4_u8_from_f4\(\s*v7\s*,\s*inv\s*,\s*lsum\s*\)\s*;",
        "",
    )
    mutants.append(("M17_8192_DROP_V7", mk, orig_launcher, "E_8192_POS_SLOTS", "mut_m17"))
    # M18 generic zero lsum 3u*128u
    mk, n = re.subn(r"lsum\s*\+=\s*4u\s*\*\s*128u\s*;", "lsum += 3u * 128u;", orig_kernel, count=1)
    if n != 1:
        raise AssertionError("generic lsum pattern missing")
    mutants.append(("M18_GENERIC_LSUM_3", mk, orig_launcher, "E_GENERIC_BRANCH", "mut_m18"))
    # M19 launcher block 128 instead of 256
    ml, n = re.subn(
        r"(fast_quant_compact_u8_kernel\s*<\s*false\s*>\s*<<<\s*rows\s*,\s*)256",
        r"\g<1>128",
        orig_launcher,
        count=1,
    )
    if n != 1:
        raise AssertionError("launcher 256 block pattern missing")
    mutants.append(("M19_LAUNCHER_BLOCK_128", orig_kernel, ml, "E_LAUNCHER", "mut_m19"))

    # Build namespaces for prod, generic_ref, and dynamic mutants.
    generic_kernel = remove_block(orig_kernel, C6144)

    def ns_block(name: str, kernel_text: str, launcher_text: str) -> str:
        lt = launch_as_call(launcher_text, f"{KERNEL}<true>")
        lt = launch_as_call(lt, f"{KERNEL}<false>")
        return f"namespace {name} {{\n{kernel_text}\n{lt}\n}}\n"

    namespaces = [
        ns_block("prod", orig_kernel, orig_launcher),
        ns_block("generic_ref", generic_kernel, orig_launcher),
    ]
    for mname, mk_text, ml_text, _code, ns in mutants:
        if ns:
            namespaces.append(ns_block(ns, mk_text, ml_text))

    return mutants, helpers, namespaces


def build_witness_source(live_src: str) -> str:
    orig_kernel, orig_launcher = require_live_defs(live_src)
    mutants, helpers, namespaces = build_mutant_namespaces(live_src)
    sched = build_scheduler()
    src_parts = [
        "#include <limits>\n",
        sched,
        HOST,
        "\n".join(helpers),
        "\n".join(namespaces),
        DRIVER,
    ]
    return "\n".join(src_parts)


class TestWaveX28AFastQuant6144(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live_src = REPACK.read_text(encoding="utf-8")
        cls.temp = tempfile.TemporaryDirectory(prefix="herd_x28a_qa_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.exe = pathlib.Path(cls.temp.name) / "x28a_witness"
        src = build_witness_source(cls.live_src)
        cls.cpp_path = pathlib.Path(cls.temp.name) / "x28a_witness.cpp"
        cls.cpp_path.write_text(src, encoding="utf-8")
        cxx = os.environ.get("CXX", "c++")
        cmd = [
            cxx, "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
            "-ffp-contract=off", "-fno-strict-aliasing", "-I", str(SRC),
            str(cls.cpp_path), "-o", str(cls.exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if comp.returncode != 0:
            raise AssertionError(f"C++20 UBSan 256-fiber witness compile failed:\n{comp.stderr[:12000]}")

    def _run_mode(self, mode: str, timeout: int = 120):
        res = subprocess.run([str(self.exe), mode], capture_output=True, text=True, timeout=timeout)
        self.assertEqual(res.returncode, 0,
                         f"mode={mode} failed rc={res.returncode}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        return res

    # R1: live static contract
    def test_r1_static_contract_live(self):
        errs = audit_r1(self.live_src)
        self.assertEqual(errs, [], f"live R1 static audit failed: {errs}")

    # R2: C++20 UBSan 256-fiber 0-ULP oracle
    def test_r2_cpp20_ubsan_256fiber_0ulp_oracle(self):
        res = self._run_mode("oracle", timeout=180)
        self.assertIn("ORACLE_OK", res.stdout)
        m = re.search(r"ORACLE_OK cases=(\d+)", res.stdout)
        self.assertIsNotNone(m)
        self.assertGreaterEqual(int(m.group(1)), 40)

    # R3: guard page & negative self-witness
    def test_r3_guard_page_oob_and_negative_self_witness(self):
        res_guard = self._run_mode("guard")
        self.assertIn("GUARD_OK", res_guard.stdout)
        res_neg = self._run_mode("neg")
        self.assertIn("NEG_WITNESS_OK", res_neg.stdout)

    # R4: >= 15 single-fault mutants
    def test_r4_single_fault_mutants(self):
        mutants, _helpers, _ns = build_mutant_namespaces(self.live_src)
        self.assertGreaterEqual(len(mutants), 15)
        live_kernel, live_launcher = require_live_defs(self.live_src)
        for name, mk, ml, expected_code, ns in mutants:
            src = self.live_src
            self.assertEqual(src.count(live_kernel), 1)
            src = src.replace(live_kernel, mk)
            live_l = live_launcher.replace("__device__ ", "", 1)
            if ml != live_launcher:
                self.assertEqual(src.count(live_l), 1)
                src = src.replace(live_l, ml)
            errs = audit_r1(src)
            codes = [code for code, _ in errs]
            self.assertIn(expected_code, codes,
                          f"mutant {name} not caught by expected rule {expected_code}; got {errs}")

        res = self._run_mode("mutants", timeout=180)
        dyn_names = [name for name, _mk, _ml, _code, ns in mutants if ns]
        self.assertGreaterEqual(len(dyn_names), 10)
        for name in dyn_names:
            self.assertIn(f"MUTANT_KILLED {name}", res.stdout, f"dynamic oracle missed {name}:\n{res.stdout}")

    # R5: launcher contract and xq precedence
    def test_r5_launcher_contract_and_xq_precedence(self):
        res = self._run_mode("contract", timeout=120)
        self.assertIn("CONTRACT_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
