#!/usr/bin/env python3
"""Wave X38-4 independent adversarial QA: Poka-Yoke alignment between
`resolve_u4_gdn_scale_wo` (`features/grouped-moe/src/seams.cpp`) and
`imma_u4_dense_decode_gdn_scale` (`features/grouped-moe/src/imma_u4_experts.hip`).

Why this Poka-Yoke contract is safety-critical:
  `leapquant-v3/src/seams_qwen4.cpp` probes `herd_imma_has_u4_gdn_scale_wo(...)` BEFORE
  launching Split-V GDN state kernels that mutate recurrent state `b.s` in place, then
  calls `herd_imma_u4_dense_gdn_scale[_gate]_decode(...)` and aborts fail-closed if decode
  returns false. Therefore every metadata/shape rejection in `imma_u4_dense_decode_gdn_scale`
  (critically `asym_group != 0`) MUST already be rejected by `resolve_u4_gdn_scale_wo`:
      probe == true  ==>  underlying decode metadata/shape prechecks pass (0 mid-flight abort).

Ordered Requirements (R1..R4):
  R1 Static Poka-Yoke alignment audit on live `seams.cpp` & `imma_u4_experts.hip`:
     - `R1_RESOLVE_ASYM_GUARD`: `resolve_u4_gdn_scale_wo` rejects `u4->asym_group != 0`;
     - `R1_DECODE_ASYM_GUARD`: `imma_u4_dense_decode_gdn_scale` rejects `w.asym_group != 0`;
     - `R1_CORE_META_GUARDS`: aligned guards on `!wo_p`, `rows in [1, 4]`, `n_in in {2048, 4096}`,
       `n_out >= 1024`, `!tp2_lookup_dense`, `!u4`, `!u4->base`, `!u4->is_u3`,
       `u4->smooth_off == 0u`, `u4->n_in == n_in`, `u4->n_out == n_out`, `n_pad >= 1024`,
       `imma_u4_eligible_shape(n_in, n_pad)`;
     - `R1_SHARED_RESOLVER_ABI`: all 3 C ABI entrypoints (`herd_imma_has_u4_gdn_scale_wo`,
       `herd_imma_u4_dense_gdn_scale_decode`, `herd_imma_u4_dense_gdn_scale_gate_decode`)
       route exclusively through `resolve_u4_gdn_scale_wo`.
  R2 Real C++20 UBSan behavioral stub CCT compiled straight from live extracted source
     (`ImmaU4DenseMeta`, `imma_u4_eligible_shape`, `resolve_u4_gdn_scale_wo`, all 3 C ABI
     wrappers, and the live front-door guard slice of `imma_u4_dense_decode_gdn_scale`).
     Algorithm G CCT coordinates:
       Axis A: asym_group   in {0, 64, 128, -1, 32, INT_MAX}
       Axis B: is_u3        in {false, true}
       Axis C: smooth_off   in {0, 16, 1}
       Axis D: rows         in {-1, 0, 1, 2, 3, 4, 5, 8}
       Axis E: n_in         in {0, 1024, 2048, 4096, 8192}
       Axis F: n_out/n_pad  in {(960,1024), (1024,0), (1024,1056), (1056,0), (1056,1088),
                                (2048,0), (2048,-1), (2048,960), (4096,0)}
       Axis G: metadata/ptr in {valid, base_null, wo_p_null, other_wo_p, has_meta=false, tp2_hit,
                                meta_nin_mismatch, meta_nout_mismatch, single-factor null_{x,ss,y,stream,onorm,zbase},
                                unaligned_x, unaligned_ss}
  R3 Real dynamic C++20 mutation kills (table-driven):
     - D01_drop_asym_guard: removing `u4->asym_group != 0` triggers `POKA_YOKE_VIOLATION` on all asym!=0 witnesses;
     - D02_asym_only_64: hardcoding `u4->asym_group == 64` leaks asym in {128, 32, -1, INT_MAX}.
  R4 Adversarial static single-fault mutant suite (15 mutants, 0% FN, exact Rule-ID kill).
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_SRC = ROOT / "features/grouped-moe/src/seams.cpp"
U4_HIP_SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
U4_HPP_SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hpp"


# ============================================================================
# Comment-aware source slicing & normalization
# ============================================================================
def strip_comments(src: str) -> str:
    out = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        else:
            if c == "/" and nxt == "/":
                i += 2
                while i < n and src[i] != "\n":
                    i += 1
            elif c == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
                i += 2
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                out.append(c)
                i += 1
    return "".join(out)


def slice_block(src: str, pattern: str):
    """Find pattern, walk to matching brace pair, return (full_decl, body) or (None, None)."""
    m = re.search(pattern, src)
    if not m:
        return None, None
    brace = src.find("{", m.end() - 1)
    if brace == -1:
        return None, None
    depth = 0
    i = brace
    n = len(src)
    in_str = in_chr = False
    esc = False
    while i < n:
        ch = src[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
            i += 1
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
                line_start = src.rfind("\n", 0, m.start()) + 1
                end = i + 1
                if end < n and src[end] == ";":
                    end += 1
                return src[line_start:end], src[brace + 1:i]
        i += 1
    return None, None


def slice_fn(src: str, name: str):
    return slice_block(src, rf"\b{re.escape(name)}\s*\(")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _sub_first(src: str, pattern: str, repl: str) -> str:
    new, n = re.subn(pattern, repl, src, count=1)
    if n != 1:
        raise AssertionError(f"mutation anchor not matched uniquely: {pattern!r} (count={n})")
    return new


# ============================================================================
# R1 Static Poka-Yoke Alignment Audit
# ============================================================================
def audit_pokayoke(seams_clean: str, hip_clean: str):
    errs = []

    def add(code: str, msg: str):
        errs.append((code, msg))

    res_full, res_body = slice_fn(seams_clean, "resolve_u4_gdn_scale_wo")
    dec_full, dec_body = slice_fn(hip_clean, "imma_u4_dense_decode_gdn_scale")

    if res_body is None:
        add("R1_RESOLVE_ASYM_GUARD", "resolve_u4_gdn_scale_wo missing from seams.cpp")
        add("R1_CORE_META_GUARDS", "resolve_u4_gdn_scale_wo missing from seams.cpp")
    else:
        rn = norm(res_body)
        # Strict non-zero check inside a `return nullptr;` guard (must NOT hardcode == 64 or == 128).
        if not re.search(r"if\s*\([^;]*\bu4\s*->\s*asym_group\s*!=\s*0[uU]?\b[^;]*\)\s*return\s+nullptr\s*;", rn):
            add("R1_RESOLVE_ASYM_GUARD", "resolve_u4_gdn_scale_wo must reject u4->asym_group != 0 with return nullptr")

        core_checks = [
            (r"!\s*wo_p\b", "!wo_p guard"),
            (r"\brows\s*<\s*1\b", "rows < 1 guard"),
            (r"\brows\s*>\s*4\b", "rows > 4 guard"),
            (r"\(\s*n_in\s*!=\s*4096\s*&&\s*n_in\s*!=\s*2048\s*\)|\(\s*n_in\s*!=\s*2048\s*&&\s*n_in\s*!=\s*4096\s*\)",
             "n_in in {2048, 4096} guard"),
            (r"\bn_out\s*<\s*1024\b", "n_out < 1024 guard"),
            (r"\bgm::tp2_lookup_dense\s*\(\s*wo_p\s*\)", "tp2_lookup_dense(wo_p) rejection"),
            (r"\bgm::imma_lookup_u4_dense\s*\(\s*wo_p\s*\)", "imma_lookup_u4_dense(wo_p) lookup"),
            (r"!\s*u4\b", "!u4 guard"),
            (r"!\s*u4\s*->\s*base\b", "!u4->base guard"),
            (r"\bu4\s*->\s*is_u3\b", "u4->is_u3 rejection"),
            (r"\bu4\s*->\s*smooth_off\s*!=\s*0[uU]?\b", "u4->smooth_off != 0u rejection"),
            (r"\bu4\s*->\s*n_in\s*!=\s*n_in\b", "u4->n_in != n_in guard"),
            (r"\bu4\s*->\s*n_out\s*!=\s*n_out\b", "u4->n_out != n_out guard"),
            (r"\bn_pad\s*<\s*1024\b", "n_pad < 1024 guard"),
            (r"!\s*gm::imma_u4_eligible_shape\s*\(\s*n_in\s*,\s*n_pad\s*\)", "imma_u4_eligible_shape(n_in, n_pad) guard"),
        ]
        for pat, desc in core_checks:
            if not re.search(pat, rn):
                add("R1_CORE_META_GUARDS", f"resolve_u4_gdn_scale_wo missing {desc}")

    if dec_body is None:
        add("R1_DECODE_ASYM_GUARD", "imma_u4_dense_decode_gdn_scale missing from imma_u4_experts.hip")
        add("R1_CORE_META_GUARDS", "imma_u4_dense_decode_gdn_scale missing from imma_u4_experts.hip")
    else:
        dn = norm(dec_body)
        if not re.search(r"if\s*\([^;]*\bw\.asym_group\s*!=\s*0[uU]?\b[^;]*\)\s*return\s+false\s*;", dn):
            add("R1_DECODE_ASYM_GUARD", "imma_u4_dense_decode_gdn_scale must reject w.asym_group != 0 with return false")
        for pat, desc in [
            (r"!\s*w\.base\b", "!w.base"),
            (r"\bw\.is_u3\b", "w.is_u3"),
            (r"\bw\.smooth_off\s*!=\s*0[uU]?\b", "w.smooth_off != 0u"),
            (r"\(\s*w\.n_in\s*!=\s*4096\s*&&\s*w\.n_in\s*!=\s*2048\s*\)|\(\s*w\.n_in\s*!=\s*2048\s*&&\s*w\.n_in\s*!=\s*4096\s*\)",
             "w.n_in in {2048, 4096}"),
            (r"\bn_pad\s*<\s*1024\b", "n_pad < 1024"),
            (r"!\s*imma_u4_eligible_shape\s*\(\s*w\.n_in\s*,\s*n_pad\s*\)", "imma_u4_eligible_shape"),
        ]:
            if not re.search(pat, dn):
                add("R1_CORE_META_GUARDS", f"imma_u4_dense_decode_gdn_scale missing {desc}")

    # Verify all 3 exported C ABI entrypoints share resolve_u4_gdn_scale_wo as single source of truth.
    for fn_name, extra_pats in [
        ("herd_imma_has_u4_gdn_scale_wo", [r"return\s+resolve_u4_gdn_scale_wo\s*\(\s*wo_p\s*,\s*n_in\s*,\s*n_out\s*,\s*rows\s*\)\s*!=\s*nullptr\s*;"]),
        ("herd_imma_u4_dense_gdn_scale_decode", [
            r"resolve_u4_gdn_scale_wo\s*\(\s*wo_p\s*,\s*n_in\s*,\s*n_out\s*,\s*rows\s*\)",
            r"if\s*\(\s*!\s*u4\b[^)]*\)\s*return\s+false\s*;",
            r"gm::imma_u4_dense_decode_gdn_scale\s*\(\s*\*\s*u4\b",
        ]),
        ("herd_imma_u4_dense_gdn_scale_gate_decode", [
            r"resolve_u4_gdn_scale_wo\s*\(\s*wo_p\s*,\s*n_in\s*,\s*n_out\s*,\s*rows\s*\)",
            r"if\s*\(\s*!\s*u4\b[^)]*\)\s*return\s+false\s*;",
            r"gm::imma_u4_dense_decode_gdn_scale\s*\(\s*\*\s*u4\b",
        ]),
    ]:
        _, b = slice_fn(seams_clean, fn_name)
        if b is None:
            add("R1_SHARED_RESOLVER_ABI", f"{fn_name} missing from seams.cpp")
            continue
        bn = norm(b)
        for pat in extra_pats:
            if not re.search(pat, bn):
                add("R1_SHARED_RESOLVER_ABI", f"{fn_name} fails single-resolver contract ({pat})")

    return errs


# ============================================================================
# R2 / R3 Real C++20 UBSan Behavioral Harness (uses live extracted source!)
# ============================================================================
def extract_decode_front_door(hip_clean: str) -> str:
    """Extract the real front-door validation prefix of imma_u4_dense_decode_gdn_scale
    up to (and excluding) `auto st = static_cast<cudaStream_t>(stream);`."""
    _, body = slice_fn(hip_clean, "imma_u4_dense_decode_gdn_scale")
    if body is None:
        raise AssertionError("imma_u4_dense_decode_gdn_scale not found")
    marker = re.search(r"\bauto\s+st\s*=\s*static_cast\s*<\s*cudaStream_t\s*>", body)
    if not marker:
        raise AssertionError("cudaStream_t marker not found in imma_u4_dense_decode_gdn_scale")
    return body[: marker.start()]


def build_cpp_harness(seams_clean: str, hip_clean: str, hpp_clean: str) -> str:
    _, meta_body = slice_block(hpp_clean, r"\bstruct\s+ImmaU4DenseMeta\b")
    meta_full, _ = slice_block(hpp_clean, r"\bstruct\s+ImmaU4DenseMeta\b")
    elig_full, _ = slice_fn(hpp_clean, "imma_u4_eligible_shape")
    if meta_full is None or meta_body is None or elig_full is None:
        raise AssertionError("failed to extract ImmaU4DenseMeta / imma_u4_eligible_shape")

    m_gk = re.search(r"constexpr\s+int\s+kImmaU4GroupK\s*=\s*\d+\s*;", hpp_clean)
    m_mk = re.search(r"constexpr\s+int\s+kImmaU4MaxK\s*=\s*\d+\s*;", hpp_clean)
    if not m_gk or not m_mk:
        raise AssertionError("failed to extract kImmaU4GroupK / kImmaU4MaxK")

    res_full, _ = slice_fn(seams_clean, "resolve_u4_gdn_scale_wo")
    has_full, _ = slice_fn(seams_clean, "herd_imma_has_u4_gdn_scale_wo")
    dec_full, _ = slice_fn(seams_clean, "herd_imma_u4_dense_gdn_scale_decode")
    gdec_full, _ = slice_fn(seams_clean, "herd_imma_u4_dense_gdn_scale_gate_decode")
    if not all((res_full, has_full, dec_full, gdec_full)):
        raise AssertionError("failed to extract seams.cpp gdn_scale ABI functions")

    dec_front_door = extract_decode_front_door(hip_clean)

    return f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace herd::grouped_moe {{

{m_gk.group(0)}
{m_mk.group(0)}
{elig_full}
{meta_full}

struct StubRegistry {{
    const void* registered_wo_p = nullptr;
    ImmaU4DenseMeta meta{{}};
    bool has_meta = false;
    bool tp2_hit = false;
    int decode_calls = 0;
    int last_decode_guard_ok = -1;
}};
static StubRegistry g_reg{{}};

static bool tp2_lookup_dense(const void* p) noexcept {{
    return p != nullptr && p == g_reg.registered_wo_p && g_reg.tp2_hit;
}}

static const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* p) noexcept {{
    if (!g_reg.has_meta || p == nullptr || p != g_reg.registered_wo_p) return nullptr;
    return &g_reg.meta;
}}

// Mirrors the exact live front-door guard of imma_u4_dense_decode_gdn_scale extracted from imma_u4_experts.hip.
static bool imma_u4_dense_decode_gdn_scale(
    const ImmaU4DenseMeta& w, const float* x_scaled, const float* ss,
    float* y, int rows, float eps, void* stream, float out_scale,
    const float* o_norm = nullptr, const float* z_base = nullptr,
    size_t z_row_stride = 0, bool output_sigmoid = false) noexcept {{
    (void)eps; (void)out_scale; (void)o_norm; (void)z_base; (void)z_row_stride; (void)output_sigmoid;
    ++g_reg.decode_calls;
    auto run_live_front_door = [&]() noexcept -> bool {{
{dec_front_door}
        return true;
    }};
    const bool ok = run_live_front_door();
    g_reg.last_decode_guard_ok = ok ? 1 : 0;
    return ok;
}}

}} // namespace herd::grouped_moe

namespace gm = herd::grouped_moe;

{res_full}
{has_full}
{dec_full}
{gdec_full}

struct CaseRow {{
    const char* name;
    int asym_group;
    bool is_u3;
    size_t smooth_off;
    int rows;
    int n_in;
    int n_out;
    int n_out_padded;
    int meta_n_in;
    int meta_n_out;
    bool base_null;
    bool wo_p_null;
    bool other_wo_p;
    bool has_meta;
    bool tp2_hit;
    bool null_x;
    bool null_ss;
    bool null_y;
    bool null_stream;
    bool null_onorm;
    bool null_zbase;
    bool unaligned_x;
    bool unaligned_ss;
    bool expect_probe;
    bool expect_dec;
    bool expect_gate_dec;
}};

int main() {{
    alignas(16) static float buf_x[32];
    alignas(16) static float buf_ss[32];
    alignas(16) static float buf_y[32];
    alignas(16) static float buf_on[32];
    alignas(16) static float buf_z[32];
    static int dummy_wo = 0x1234;
    static int other_wo = 0x4321;
    static int dummy_base = 0x5678;
    static int dummy_stream = 0x9abc;

    // Compact table-driven CCT matrix covering Algorithm G axes and error-prone interactions:
    //   asym_group in {{0, 64, 128, -1, 32, 0x7fffffff}}, is_u3 in {{false, true}}, smooth_off in {{0, 16, 1}},
    //   rows in {{-1, 0, 1, 2, 3, 4, 5, 8}}, n_in in {{0, 1024, 2048, 4096, 8192}},
    //   n_out/n_pad, meta mismatch, tp2, single-factor null IO pointers, and 16B alignment.
    const CaseRow cases[] = {{
        // name                      asym   u3   sm r  n_in  n_out n_pad m_in  m_out  bN    wN    oW    hasM  tp2   nX    nS    nY    nSt   nOn   nZ    uX    uS    eP     eD     eG
        // --- Positive baseline cross-product: n_in in {{2048, 4096}} x rows in {{1..4}} + padded/neg n_out_padded ---
        {{"P01_valid_4096_r1",          0, false, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, true,  true,  true}},
        {{"P02_valid_4096_r4",          0, false, 0, 4, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, true,  true,  true}},
        {{"P03_valid_2048_r1",          0, false, 0, 1, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, true,  true,  true}},
        {{"P04_valid_2048_r4",          0, false, 0, 4, 2048, 1024,    0, 2048, 1024, false, false, false, true, false, false, false, false, false, false, false, false, false, true,  true,  true}},
        {{"P05_valid_padded_1056",      0, false, 0, 2, 4096, 1056, 1088, 4096, 1056, false, false, false, true, false, false, false, false, false, false, false, false, false, true,  true,  true}},
        {{"P06_valid_2048_r3_4096o",    0, false, 0, 3, 2048, 4096,    0, 2048, 4096, false, false, false, true, false, false, false, false, false, false, false, false, false, true,  true,  true}},
        {{"P07_valid_npad_neg_fallback",0, false, 0, 2, 4096, 2048,   -1, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, true,  true,  true}},

        // --- Single-fault asym_group rejections (THE wave X38-4 Poka-Yoke fix) ---
        {{"N01_asym_64_4096_r1",       64, false, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N02_asym_64_2048_r4",       64, false, 0, 4, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N03_asym_128_4096_r1",     128, false, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N04_asym_128_2048_r4",     128, false, 0, 4, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N05_asym_32_nonstd",        32, false, 0, 2, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N06_asym_neg1",             -1, false, 0, 2, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N28_asym_int_max",  0x7fffffff, false, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},

        // --- Single-fault is_u3 & smooth_off rejections ---
        {{"N07_is_u3_true",             0,  true, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N08_smooth_off_16",          0, false,16, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N09_smooth_off_1",           0, false, 1, 4, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},

        // --- Single-fault rows boundary rejections (especially rows=5/8 where decode allows <=8 but resolver caps <=4) ---
        {{"N10_rows_0",                 0, false, 0, 0, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N11_rows_neg1",              0, false, 0,-1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N12_rows_5_over_cap",        0, false, 0, 5, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N13_rows_8_over_cap",        0, false, 0, 8, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},

        // --- Single-fault n_in / n_out / n_pad / shape rejections ---
        {{"N14_nin_1024",               0, false, 0, 1, 1024, 2048,    0, 1024, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N15_nin_0",                  0, false, 0, 1,    0, 2048,    0,    0, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N16_nin_8192",               0, false, 0, 4, 8192, 2048,    0, 8192, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N17_nout_960_lt_1024",       0, false, 0, 1, 4096,  960, 1024, 4096,  960, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N18_nout_unpadded_1056",     0, false, 0, 1, 4096, 1056,    0, 4096, 1056, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N26_npad_explicit_960",      0, false, 0, 1, 4096, 2048,  960, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N27_npad_explicit_1056",     0, false, 0, 1, 4096, 1024, 1056, 4096, 1024, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},

        // --- Metadata / pointer / TP2 isolation rejections ---
        {{"N19_base_null",              0, false, 0, 1, 4096, 2048,    0, 4096, 2048,  true, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N20_wo_p_null",              0, false, 0, 1, 4096, 2048,    0, 4096, 2048, false,  true, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N21_meta_unregistered",      0, false, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false,false, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N25_other_wo_p_unreg",       0, false, 0, 1, 4096, 2048,    0, 4096, 2048, false, false,  true, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N22_tp2_hit_rejects",        0, false, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true,  true, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N23_meta_nin_mismatch",      0, false, 0, 1, 4096, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"N24_meta_nout_mismatch",     0, false, 0, 1, 4096, 2048,    0, 4096, 4096, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},

        // --- Multi-factor combinatorial interactions (competing/stacked faults) ---
        {{"C01_asym64_u3_true",        64,  true, 0, 1, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"C02_asym128_smooth16",     128, false,16, 4, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"C03_asym64_rows5",          64, false, 0, 5, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"C04_asym128_nin1024",      128, false, 0, 1, 1024, 2048,    0, 1024, 2048, false, false, false, true, false, false, false, false, false, false, false, false, false, false, false, false}},
        {{"C05_all_bad_stacked",       64,  true,16, 0, 1024,  960,    0, 1024,  960,  true, false, false, true,  true, false, false, false, false, false, false, false, false, false, false, false}},

        // --- Valid probe with single-factor invalid runtime IO pointers / gate-only pointers / 16B alignment ---
        {{"I01_null_x",                 0, false, 0, 2, 4096, 2048,    0, 4096, 2048, false, false, false, true, false,  true, false, false, false, false, false, false, false, true,  false, false}},
        {{"I02_null_ss",                0, false, 0, 2, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false,  true, false, false, false, false, false, false, true,  false, false}},
        {{"I03_null_y",                 0, false, 0, 2, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false,  true, false, false, false, false, false, true,  false, false}},
        {{"I04_null_stream",            0, false, 0, 2, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false,  true, false, false, false, false, true,  false, false}},
        {{"I05_unaligned_x",            0, false, 0, 2, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false, false, false,  true, false, true,  false, false}},
        {{"I06_unaligned_ss",           0, false, 0, 2, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false, false, false,  true, true,  false, false}},
        {{"I07_gate_null_onorm",        0, false, 0, 2, 4096, 2048,    0, 4096, 2048, false, false, false, true, false, false, false, false, false,  true, false, false, false, true,   true, false}},
        {{"I08_gate_null_zbase",        0, false, 0, 2, 2048, 2048,    0, 2048, 2048, false, false, false, true, false, false, false, false, false, false,  true, false, false, true,   true, false}},
    }};

    int failures = 0;
    const int n_cases = int(sizeof(cases) / sizeof(cases[0]));
    for (int i = 0; i < n_cases; ++i) {{
        const CaseRow& c = cases[i];
        gm::g_reg = gm::StubRegistry{{}};
        gm::g_reg.registered_wo_p = &dummy_wo;
        gm::g_reg.has_meta = c.has_meta;
        gm::g_reg.tp2_hit = c.tp2_hit;
        gm::g_reg.meta.base = c.base_null ? nullptr : &dummy_base;
        gm::g_reg.meta.n_in = c.meta_n_in;
        gm::g_reg.meta.n_out = c.meta_n_out;
        gm::g_reg.meta.n_out_padded = c.n_out_padded;
        gm::g_reg.meta.is_u3 = c.is_u3;
        gm::g_reg.meta.smooth_off = c.smooth_off;
        gm::g_reg.meta.asym_group = c.asym_group;

        const void* wo_p = c.wo_p_null ? nullptr : (c.other_wo_p ? &other_wo : &dummy_wo);
        const float* px = c.null_x ? nullptr : (c.unaligned_x ? (buf_x + 1) : buf_x);
        const float* pss = c.null_ss ? nullptr : (c.unaligned_ss ? (buf_ss + 1) : buf_ss);
        float* py = c.null_y ? nullptr : buf_y;
        const float* pon = c.null_onorm ? nullptr : buf_on;
        const float* pz = c.null_zbase ? nullptr : buf_z;
        void* pst = c.null_stream ? nullptr : &dummy_stream;
        const bool any_common_null = c.null_x || c.null_ss || c.null_y || c.null_stream;
        const bool any_gate_null = c.null_onorm || c.null_zbase;

        const bool probe = herd_imma_has_u4_gdn_scale_wo(wo_p, c.n_in, c.n_out, c.rows);
        const int calls_after_probe = gm::g_reg.decode_calls;
        const bool dec = herd_imma_u4_dense_gdn_scale_decode(
            wo_p, 1.0f, c.n_in, c.n_out, px, pss, py, c.rows, 1e-6f, pst);
        const int calls_after_dec = gm::g_reg.decode_calls;
        const int dec_guard_ok = gm::g_reg.last_decode_guard_ok;
        const bool gdec = herd_imma_u4_dense_gdn_scale_gate_decode(
            wo_p, 1.0f, c.n_in, c.n_out, px, pss, pon, pz, 4096u, true, py, c.rows, 1e-6f, pst);
        const int calls_after_gdec = gm::g_reg.decode_calls;
        const int gdec_guard_ok = gm::g_reg.last_decode_guard_ok;

        bool ok = true;
        if (probe != c.expect_probe || dec != c.expect_dec || gdec != c.expect_gate_dec) ok = false;
        if (calls_after_probe != 0) ok = false;
        // Strict isolation: rejected metadata or common null IO pointers must NEVER reach underlying decode.
        if ((!probe || any_common_null) && (calls_after_dec != 0 || calls_after_gdec != 0)) ok = false;
        // Gate-only null pointers must reject in gate wrapper before reaching underlying decode.
        if (probe && !any_common_null && any_gate_null) {{
            if (calls_after_dec != 1 || dec_guard_ok != 1 || calls_after_gdec != 1) ok = false;
        }}
        // Misaligned pointers pass wrapper null checks and must be rejected by underlying 16B front-door guard.
        if (probe && !any_common_null && !any_gate_null && (c.unaligned_x || c.unaligned_ss)) {{
            if (calls_after_dec != 1 || dec_guard_ok != 0 || calls_after_gdec != 2 || gdec_guard_ok != 0) ok = false;
        }}
        // Strict Poka-Yoke theorem: whenever probe accepts and runtime IO pointers are valid & 16B aligned,
        // BOTH decode paths MUST be accepted by the live underlying front-door guard!
        if (probe && !any_common_null && !any_gate_null && !c.unaligned_x && !c.unaligned_ss) {{
            if (calls_after_dec != 1 || calls_after_gdec != 2 || dec_guard_ok != 1 || gdec_guard_ok != 1) {{
                ok = false;
                std::fprintf(stderr,
                    "POKA_YOKE_VIOLATION [%s]: probe=1 leaked into underlying decode failure "
                    "(dec=%d gdec=%d dec_guard_ok=%d gdec_guard_ok=%d asym=%d)\\n",
                    c.name, int(dec), int(gdec), dec_guard_ok, gdec_guard_ok, c.asym_group);
            }}
        }}
        if (!ok) {{
            ++failures;
            std::fprintf(stderr,
                "CASE_FAIL [%s]: got(probe=%d,dec=%d,gdec=%d,calls=%d/%d/%d) "
                "expect(%d,%d,%d)\\n",
                c.name, int(probe), int(dec), int(gdec),
                calls_after_probe, calls_after_dec, calls_after_gdec,
                int(c.expect_probe), int(c.expect_dec), int(c.expect_gate_dec));
        }}
    }}
    if (failures != 0) {{
        std::fprintf(stderr, "TOTAL_FAILURES=%d/%d\\n", failures, n_cases);
        return 1;
    }}
    std::printf("POKAYOKE_CCT_OK cases=%d\\n", n_cases);
    return 0;
}}
"""


def compile_and_run_cpp(src: str, workdir: pathlib.Path, name: str):
    cpp_path = workdir / f"{name}.cpp"
    exe_path = workdir / name
    cpp_path.write_text(src, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror",
         "-fsanitize=undefined", "-fno-omit-frame-pointer",
         str(cpp_path), "-o", str(exe_path)],
        capture_output=True, text=True, timeout=60,
    )
    if comp.returncode != 0:
        raise AssertionError(f"C++20 UBSan compile failed ({name}):\n{comp.stderr}")
    return subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=30)


class TestWaveX384U4GdnScalePokaYoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seams_clean = strip_comments(SEAMS_SRC.read_text(encoding="utf-8"))
        cls.hip_clean = strip_comments(U4_HIP_SRC.read_text(encoding="utf-8"))
        cls.hpp_clean = strip_comments(U4_HPP_SRC.read_text(encoding="utf-8"))
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmpdir.cleanup)
        cls.td = pathlib.Path(cls.tmpdir.name)

    def test_r1_static_pokayoke_alignment(self):
        errs = audit_pokayoke(self.seams_clean, self.hip_clean)
        if errs:
            self.fail("R1 static Poka-Yoke violations: " + "; ".join(f"[{c}] {m}" for c, m in errs))

    def test_r2_cpp20_ubsan_behavioral_cct(self):
        src = build_cpp_harness(self.seams_clean, self.hip_clean, self.hpp_clean)
        r = compile_and_run_cpp(src, self.td, "pokayoke_live")
        self.assertEqual(
            r.returncode, 0,
            f"R2 behavioral C++20 UBSan harness failed (rc={r.returncode}):\n"
            f"STDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}",
        )
        self.assertIn("POKAYOKE_CCT_OK", r.stdout)

    def test_r3_dynamic_mutants_fail_pokayoke(self):
        # Table-driven real compiled C++20 behavioral mutation kills against resolve_u4_gdn_scale_wo:
        #   D01: drop `|| u4->asym_group != 0` -> leaks every asym!=0 witness into underlying decode failure.
        #   D02: hardcode `u4->asym_group == 64` -> catches 64 but leaks 128, 32, -1, INT_MAX!
        res_full, _ = slice_fn(self.seams_clean, "resolve_u4_gdn_scale_wo")
        self.assertIsNotNone(res_full)
        dyn_mutants = [
            (
                "D01_drop_asym_guard",
                _sub_first(res_full, r"\s*\|\|\s*u4\s*->\s*asym_group\s*!=\s*0[uU]?", ""),
                [
                    "POKA_YOKE_VIOLATION [N01_asym_64_4096_r1]",
                    "POKA_YOKE_VIOLATION [N02_asym_64_2048_r4]",
                    "POKA_YOKE_VIOLATION [N03_asym_128_4096_r1]",
                    "POKA_YOKE_VIOLATION [N04_asym_128_2048_r4]",
                    "POKA_YOKE_VIOLATION [N05_asym_32_nonstd]",
                    "POKA_YOKE_VIOLATION [N06_asym_neg1]",
                    "POKA_YOKE_VIOLATION [N28_asym_int_max]",
                ],
                [],
            ),
            (
                "D02_asym_only_64",
                _sub_first(res_full, r"u4\s*->\s*asym_group\s*!=\s*0[uU]?", "u4->asym_group == 64"),
                [
                    "POKA_YOKE_VIOLATION [N03_asym_128_4096_r1]",
                    "POKA_YOKE_VIOLATION [N04_asym_128_2048_r4]",
                    "POKA_YOKE_VIOLATION [N05_asym_32_nonstd]",
                    "POKA_YOKE_VIOLATION [N06_asym_neg1]",
                    "POKA_YOKE_VIOLATION [N28_asym_int_max]",
                ],
                ["POKA_YOKE_VIOLATION [N01_asym_64_4096_r1]"],
            ),
        ]
        for name, mut_res, must_hit, must_not_hit in dyn_mutants:
            with self.subTest(dynamic_mutant=name):
                mut_seams = self.seams_clean.replace(res_full, mut_res, 1)
                src = build_cpp_harness(mut_seams, self.hip_clean, self.hpp_clean)
                r = compile_and_run_cpp(src, self.td, f"pokayoke_{name}")
                self.assertNotEqual(
                    r.returncode, 0,
                    f"Dynamic mutant {name} unexpectedly passed behavioral CCT!",
                )
                for needle in must_hit:
                    self.assertIn(needle, r.stderr, f"{name} missing expected leak {needle}:\n{r.stderr}")
                for forbidden in must_not_hit:
                    self.assertNotIn(forbidden, r.stderr, f"{name} unexpected hit {forbidden}:\n{r.stderr}")

    def test_r4_adversarial_static_single_fault_mutants(self):
        seams = self.seams_clean
        hip = self.hip_clean

        def mutate_fn(src: str, fn_name: str, mut):
            full, _ = slice_fn(src, fn_name)
            self.assertIsNotNone(full, f"cannot slice {fn_name}")
            return src.replace(full, mut(full), 1)

        mutants = [
            (
                "M01_RESOLVE_DROP_ASYM_GUARD",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"\s*\|\|\s*u4\s*->\s*asym_group\s*!=\s*0[uU]?", "")),
                hip,
                "R1_RESOLVE_ASYM_GUARD",
            ),
            (
                "M02_RESOLVE_ASYM_ONLY_64",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"u4\s*->\s*asym_group\s*!=\s*0[uU]?", "u4->asym_group == 64")),
                hip,
                "R1_RESOLVE_ASYM_GUARD",
            ),
            (
                "M03_DECODE_DROP_ASYM_GUARD",
                seams,
                mutate_fn(hip, "imma_u4_dense_decode_gdn_scale",
                          lambda f: _sub_first(f, r"\s*\|\|\s*w\.asym_group\s*!=\s*0[uU]?", "")),
                "R1_DECODE_ASYM_GUARD",
            ),
            (
                "M04_RESOLVE_DROP_IS_U3",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"\s*\|\|\s*u4\s*->\s*is_u3\b", "")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M05_RESOLVE_DROP_SMOOTH_OFF",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"\s*\|\|\s*u4\s*->\s*smooth_off\s*!=\s*0[uU]?", "")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M06_RESOLVE_DROP_BASE_NULL",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"\s*\|\|\s*!\s*u4\s*->\s*base\b", "")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M07_RESOLVE_DROP_TP2_GUARD",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"if\s*\(\s*gm::tp2_lookup_dense\s*\(\s*wo_p\s*\)\s*\)\s*return\s+nullptr\s*;", "")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M08_RESOLVE_ALLOW_ROWS_5",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"\brows\s*>\s*4\b", "rows > 5")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M09_RESOLVE_ALLOW_NIN_1024",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"n_in\s*!=\s*2048", "n_in != 2048 && n_in != 1024")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M10_RESOLVE_DROP_DIM_MATCH",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"if\s*\(\s*u4\s*->\s*n_in\s*!=\s*n_in\s*\|\|\s*u4\s*->\s*n_out\s*!=\s*n_out\s*\)\s*return\s+nullptr\s*;", "")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M11_RESOLVE_DROP_ELIGIBLE_SHAPE",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"\s*\|\|\s*!\s*gm::imma_u4_eligible_shape\s*\(\s*n_in\s*,\s*n_pad\s*\)", "")),
                hip,
                "R1_CORE_META_GUARDS",
            ),
            (
                "M12_PROBE_BYPASS_RESOLVER",
                mutate_fn(seams, "herd_imma_has_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"return\s+resolve_u4_gdn_scale_wo\s*\([^;]+;", "return wo_p != nullptr;")),
                hip,
                "R1_SHARED_RESOLVER_ABI",
            ),
            (
                "M13_DECODE_BYPASS_RESOLVER",
                mutate_fn(seams, "herd_imma_u4_dense_gdn_scale_decode",
                          lambda f: _sub_first(f, r"resolve_u4_gdn_scale_wo\s*\(\s*wo_p\s*,\s*n_in\s*,\s*n_out\s*,\s*rows\s*\)", "gm::imma_lookup_u4_dense(wo_p)")),
                hip,
                "R1_SHARED_RESOLVER_ABI",
            ),
            (
                "M14_GATE_DECODE_BYPASS_RESOLVER",
                mutate_fn(seams, "herd_imma_u4_dense_gdn_scale_gate_decode",
                          lambda f: _sub_first(f, r"resolve_u4_gdn_scale_wo\s*\(\s*wo_p\s*,\s*n_in\s*,\s*n_out\s*,\s*rows\s*\)", "gm::imma_lookup_u4_dense(wo_p)")),
                hip,
                "R1_SHARED_RESOLVER_ABI",
            ),
            (
                "M15_RESOLVE_ASYM_INVERTED",
                mutate_fn(seams, "resolve_u4_gdn_scale_wo",
                          lambda f: _sub_first(f, r"u4\s*->\s*asym_group\s*!=\s*0[uU]?", "u4->asym_group == 0")),
                hip,
                "R1_RESOLVE_ASYM_GUARD",
            ),
        ]

        for name, mseams, mhip, expected in mutants:
            with self.subTest(mutant=name):
                errs = audit_pokayoke(mseams, mhip)
                codes = {c for c, _ in errs}
                self.assertIn(
                    expected, codes,
                    f"mutant {name} was NOT killed by {expected}; got codes={sorted(codes)} errs={errs}",
                )

        # Live source must remain 0 violations.
        self.assertEqual(audit_pokayoke(seams, hip), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
