#!/usr/bin/env python3
"""Adversarial QA TDD RED suite for O-23 (`imma_repack.hip` >32 CTA GDN kernels).

Targets audited (read-only):
  features/grouped-moe/src/imma_repack.hip
    - imma_mixed2_u4u8_inline_gdn_conv_r2_kernel (line ~12549; 24 __shfl_xor_sync)
    - imma_mixed2_gdn_conv_gates_seqs4_rN_kernel (line ~9890; 17 __shfl_xor_sync)
  Exclusion guard:
    - imma_u8_router_shgate_fast_rN_kernel (line ~14947; <=32 CTA, must keep fast path)

Contract requirements:
  R1  0 __shfl_* on the MUSA path of both >32 CTA GDN kernels.
  R2  0 __ballot_sync / __all_sync / __any_sync / __ballot and 0 atomic* on MUSA path,
      static SMEM <= 3072 B, and confirmed >32 CTA launch geometry.
  R3  Exclusion guard: router_shgate_fast_rN (<=32 CTA) is NOT stripped of __shfl_*.
  R4  Standalone C++20 oracle comparing warp-shuffle ref vs 0-shfl SMEM tree reduction
      on zero / all_negative / outlier_100x / mixed_extreme (rel err <= 1e-5).
  R5  At least 6 single-fault adversarial mutants killed + synthetic passing control.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HIP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_repack.hip")

K_INLINE_R2 = "imma_mixed2_u4u8_inline_gdn_conv_r2_kernel"
K_SEQS4 = "imma_mixed2_gdn_conv_gates_seqs4_rN_kernel"
K_ROUTER = "imma_u8_router_shgate_fast_rN_kernel"

SMEM_BUDGET_BYTES = 3072

SHFL_RE = re.compile(r"\b__shfl_[a-z_]*\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__all_sync|__any_sync|__ballot)\b")
ATOMIC_RE = re.compile(r"\batomic[A-Z][A-Za-z0-9_]*\b")


def strip_comments_layout(src: str) -> str:
    """Strip C/C++ comments while preserving newlines and character offsets."""
    out: List[str] = []
    i, n = 0, len(src)
    quote: Optional[str] = None
    while i < n:
        ch = src[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = src[i + 1]
            if nxt == "/":
                out.append("  ")
                i += 2
                while i < n and src[i] != "\n":
                    out.append(" ")
                    i += 1
                continue
            if nxt == "*":
                out.append("  ")
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
                if i + 1 < n:
                    out.append("  ")
                    i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_kernel_body(src: str, name: str) -> Tuple[str, int]:
    """Return (kernel_body_text, 1-based start line of body '{')."""
    m = re.search(rf"\b{re.escape(name)}\s*\(", src)
    if not m:
        raise KeyError(f"kernel not found: {name}")
    pos = m.end()
    depth = 1
    while pos < len(src) and depth > 0:
        if src[pos] == "(":
            depth += 1
        elif src[pos] == ")":
            depth -= 1
        pos += 1
    brace = src.find("{", pos)
    if brace < 0:
        raise ValueError(f"opening brace not found for {name}")
    start_line = src.count("\n", 0, brace) + 1
    depth = 1
    i = brace + 1
    while i < len(src) and depth > 0:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        raise ValueError(f"unbalanced braces in {name}")
    return src[brace:i], start_line


def filter_musa_active_lines(body: str, start_line: int) -> List[Tuple[int, str]]:
    """Return (lineno, text) for lines active under __MUSA_BUILD__."""
    stack: List[Tuple[str, Optional[bool]]] = []  # (kind, active_flag)
    active_lines: List[Tuple[int, str]] = []
    for off, line in enumerate(body.splitlines()):
        lineno = start_line + off
        s = line.strip()
        if s.startswith("#"):
            if re.match(r"#\s*if\s+defined\s*\(\s*__MUSA_BUILD__\s*\)", s) or re.match(
                r"#\s*ifdef\s+__MUSA_BUILD__\b", s
            ):
                stack.append(("musa", True))
            elif re.match(r"#\s*if\s+!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s) or re.match(
                r"#\s*ifndef\s+__MUSA_BUILD__\b", s
            ):
                stack.append(("musa", False))
            elif re.match(r"#\s*if(def|ndef)?\b", s):
                stack.append(("other", None))
            elif re.match(r"#\s*else\b", s) and stack:
                kind, flag = stack[-1]
                if kind == "musa" and flag is not None:
                    stack[-1] = (kind, not flag)
            elif re.match(r"#\s*elif\b", s) and stack:
                kind, flag = stack[-1]
                if kind == "musa":
                    stack[-1] = (kind, True if "__MUSA_BUILD__" in s and "!" not in s else False)
            elif re.match(r"#\s*endif\b", s) and stack:
                stack.pop()
            continue
        if all(flag is not False for _, flag in stack):
            active_lines.append((lineno, line))
    return active_lines


_TYPE_BYTES: Dict[str, int] = {
    "uint32_t": 4,
    "int32_t": 4,
    "unsigned": 4,
    "int": 4,
    "float": 4,
    "uint16_t": 2,
    "int16_t": 2,
    "half": 2,
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "double": 8,
    "uint64_t": 8,
    "int64_t": 8,
}


def _eval_dim_expr(expr: str) -> int:
    expr = expr.strip()
    if not re.fullmatch(r"[0-9+\-*/()\s]+", expr):
        raise ValueError(f"non-literal SMEM dim: {expr!r}")
    return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307


def _field_bytes(decl: str) -> int:
    m = re.match(r"^\s*(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_][A-Za-z0-9_]*((?:\s*\[[^\]]+\])+)\s*;", decl)
    if not m:
        m_scalar = re.match(r"^\s*(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_][A-Za-z0-9_]*\s*;", decl)
        if m_scalar and m_scalar.group(1) in _TYPE_BYTES:
            return _TYPE_BYTES[m_scalar.group(1)]
        return 0
    tb = _TYPE_BYTES.get(m.group(1), 0)
    elems = 1
    for dim in re.findall(r"\[([^\]]+)\]", m.group(2)):
        elems *= _eval_dim_expr(dim)
    return tb * elems


def estimate_static_smem_bytes(musa_text: str) -> int:
    """Estimate static __shared__ bytes (handles union max and flat array sum)."""
    total = 0
    i = 0
    n = len(musa_text)
    for m in re.finditer(r"\b__shared__\s+", musa_text):
        if m.start() < i:
            continue
        rest = musa_text[m.end():]
        if rest.startswith("union"):
            b0 = musa_text.find("{", m.end())
            b1 = musa_text.find("}", b0 + 1)
            if b0 >= 0 and b1 > b0:
                inner = musa_text[b0 + 1:b1]
                max_b = 0
                for stmt in inner.split(";"):
                    if stmt.strip():
                        max_b = max(max_b, _field_bytes(stmt + ";"))
                total += max_b
                semi = musa_text.find(";", b1 + 1)
                i = (semi + 1) if semi >= 0 else (b1 + 1)
                continue
        semi = musa_text.find(";", m.end())
        if semi > m.end():
            stmt = musa_text[m.end():semi + 1]
            total += _field_bytes(stmt)
            i = semi + 1
    return total


def find_hits(lines: List[Tuple[int, str]], pattern: re.Pattern[str]) -> List[Tuple[int, str]]:
    hits: List[Tuple[int, str]] = []
    for lineno, text in lines:
        for m in pattern.finditer(text):
            hits.append((lineno, m.group(0)))
    return hits


def audit_kernel_o23(src_clean: str, name: str) -> List[str]:
    """Audit R1 (0-shfl) + R2 (0-ballot/0-atomic/SMEM<=3072) on MUSA path."""
    errs: List[str] = []
    body, start_line = extract_kernel_body(src_clean, name)
    lines = filter_musa_active_lines(body, start_line)
    musa_text = "\n".join(t for _, t in lines)

    shfl = find_hits(lines, SHFL_RE)
    if shfl:
        errs.append(f"E_SHFL:{name}:count={len(shfl)}:lines={[ln for ln, _ in shfl]}")
    ballot = find_hits(lines, BALLOT_RE)
    if ballot:
        errs.append(f"E_BALLOT:{name}:count={len(ballot)}:lines={[ln for ln, _ in ballot]}")
    atom = find_hits(lines, ATOMIC_RE)
    if atom:
        errs.append(f"E_ATOMIC:{name}:count={len(atom)}:lines={[ln for ln, _ in atom]}")
    smem = estimate_static_smem_bytes(musa_text)
    if smem <= 0:
        errs.append(f"E_SMEM_PARSE:{name}:bytes={smem}")
    elif smem > SMEM_BUDGET_BYTES:
        errs.append(f"E_SMEM_OVER:{name}:bytes={smem}>{SMEM_BUDGET_BYTES}")
    return errs


def audit_router_excluded(src_clean: str) -> List[str]:
    """R3: verify <=32 CTA router_shgate_fast_rN retains its __shfl_* fast path."""
    errs: List[str] = []
    body, start_line = extract_kernel_body(src_clean, K_ROUTER)
    lines = filter_musa_active_lines(body, start_line)
    shfl = find_hits(lines, SHFL_RE)
    if not shfl:
        errs.append(f"E_ROUTER_MISTARGETED_ZERO_SHFL:{K_ROUTER}")
    if "grid_x = unsigned((w_router.n_out + 7) >> 3)" not in src_clean:
        errs.append("E_ROUTER_GRID_X_ANCHOR_MISSING")
    return errs


def audit_launch_gt32_cta(src_clean: str) -> List[str]:
    """Confirm >32 CTA launch guards exist for both target GDN kernels."""
    errs: List[str] = []
    if not re.search(r"imma_mixed2_u4u8_inline_gdn_conv_r2_kernel\s*<<<\s*unsigned\(\s*nb_wqkv\s*\+\s*1\s*\)", src_clean):
        errs.append("E_LAUNCH_INLINE_R2_GRID_MISSING")
    if "if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;" not in src_clean:
        errs.append("E_LAUNCH_INLINE_R2_NB_GUARD_MISSING")
    if not re.search(r"imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R,\s*3>\s*<<<\s*unsigned\(\s*grid_cta\s*\)", src_clean):
        errs.append("E_LAUNCH_SEQS4_GRID_MISSING")
    if "const int grid_cta = nb_wqkv / grp;" not in src_clean:
        errs.append("E_LAUNCH_SEQS4_GRID_FORMULA_MISSING")
    if "if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;" not in src_clean:
        errs.append("E_LAUNCH_SEQS4_NB_GUARD_MISSING")
    return errs


CPP20_ORACLE_SRC = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static constexpr int kBlock = 256;
static constexpr int kWarp = 32;
static constexpr int kWarps = kBlock / kWarp;

static inline float warp_shfl_max32(const std::array<float, kBlock>& v, int base) {
    std::array<float, kWarp> w;
    for (int l = 0; l < kWarp; ++l) w[l] = v[base + l];
    for (int d : {16, 8, 4, 2, 1}) {
        std::array<float, kWarp> nxt;
        for (int l = 0; l < kWarp; ++l) nxt[l] = std::fmax(w[l], w[l ^ d]);
        w = nxt;
    }
    return w[0];
}

static inline uint32_t warp_shfl_sum32(const std::array<uint32_t, kBlock>& v, int base) {
    std::array<uint32_t, kWarp> w;
    for (int l = 0; l < kWarp; ++l) w[l] = v[base + l];
    for (int d : {16, 8, 4, 2, 1}) {
        std::array<uint32_t, kWarp> nxt;
        for (int l = 0; l < kWarp; ++l) nxt[l] = w[l] + w[l ^ d];
        w = nxt;
    }
    return w[0];
}

static inline uint32_t warp_shfl_sum4(const std::array<uint32_t, kBlock>& v, int grp4) {
    std::array<uint32_t, 4> w;
    for (int k = 0; k < 4; ++k) w[k] = v[grp4 * 4 + k];
    for (int d : {1, 2}) {
        std::array<uint32_t, 4> nxt;
        for (int k = 0; k < 4; ++k) nxt[k] = w[k] + w[k ^ d];
        w = nxt;
    }
    return w[0];
}

// 0-shfl SMEM tree reductions (exact tree topology replacement).
static inline float smem_tree_max32(const std::array<float, kBlock>& v, int base) {
    std::array<float, kWarp> s;
    for (int l = 0; l < kWarp; ++l) s[l] = v[base + l];
    for (int stride = 16; stride >= 1; stride >>= 1) {
        for (int l = 0; l < stride; ++l) s[l] = std::fmax(s[l], s[l + stride]);
    }
    return s[0];
}

static inline uint32_t smem_tree_sum32(const std::array<uint32_t, kBlock>& v, int base) {
    std::array<uint32_t, kWarp> s;
    for (int l = 0; l < kWarp; ++l) s[l] = v[base + l];
    for (int stride = 16; stride >= 1; stride >>= 1) {
        for (int l = 0; l < stride; ++l) s[l] += s[l + stride];
    }
    return s[0];
}

static inline uint32_t smem_tree_sum4(const std::array<uint32_t, kBlock>& v, int grp4) {
    std::array<uint32_t, 4> s;
    for (int k = 0; k < 4; ++k) s[k] = v[grp4 * 4 + k];
    s[0] += s[1];
    s[2] += s[3];
    s[0] += s[2];
    return s[0];
}

static bool check_rel(const char* tag, float a, float b, float tol = 1e-5f) {
    if (std::fabs(a) == 0.0f && std::fabs(b) == 0.0f) return true;
    const float denom = std::fmax(1e-6f, std::fmax(std::fabs(a), std::fabs(b)));
    const float rel = std::fabs(a - b) / denom;
    if (!(rel <= tol) || !std::isfinite(a) || !std::isfinite(b)) {
        std::fprintf(stderr, "FAIL %s ref=%.8g got=%.8g rel=%.8g\n", tag, a, b, rel);
        return false;
    }
    return true;
}

static bool run_case(const char* name, const std::array<float, 2048>& x) {
    std::array<float, kBlock> am{};
    for (int t = 0; t < kBlock; ++t) {
        float m = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const int idx = (k < 4) ? (t * 4 + k) : (1024 + (t * 4 + (k - 4)));
            m = std::fmax(m, std::fabs(x[idx]));
        }
        am[t] = m;
    }
    float rmax_ref = 0.0f, rmax_smem = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
        const float a = warp_shfl_max32(am, w * kWarp);
        const float b = smem_tree_max32(am, w * kWarp);
        if (!check_rel(name, a, b)) return false;
        rmax_ref = std::fmax(rmax_ref, a);
        rmax_smem = std::fmax(rmax_smem, b);
    }
    const float xsc_ref = (rmax_ref > 0.0f) ? (rmax_ref * (1.0f / 127.0f)) : 0.0f;
    const float xsc_smem = (rmax_smem > 0.0f) ? (rmax_smem * (1.0f / 127.0f)) : 0.0f;
    if (!check_rel(name, xsc_ref, xsc_smem)) return false;
    const float inv = (rmax_ref > 0.0f) ? (127.0f / rmax_ref) : 0.0f;
    std::array<uint32_t, kBlock> lsum{};
    std::array<uint32_t, kBlock> acc{};
    for (int t = 0; t < kBlock; ++t) {
        uint32_t s = 0u;
        for (int k = 0; k < 8; ++k) {
            const int idx = (k < 4) ? (t * 4 + k) : (1024 + (t * 4 + (k - 4)));
            const int q = (inv > 0.0f) ? std::clamp(static_cast<int>(std::lrintf(x[idx] * inv)) + 128, 0, 255) : 128;
            s += static_cast<uint32_t>(q);
        }
        lsum[t] = s;
        acc[t] = s * static_cast<uint32_t>((t & 3) + 5);
    }
    uint32_t xsu_ref = 0u, xsu_smem = 0u;
    for (int w = 0; w < kWarps; ++w) {
        const uint32_t sr = warp_shfl_sum32(lsum, w * kWarp);
        const uint32_t ss = smem_tree_sum32(lsum, w * kWarp);
        if (sr != ss) {
            std::fprintf(stderr, "FAIL %s lsum w=%d ref=%u got=%u\n", name, w, sr, ss);
            return false;
        }
        xsu_ref += sr;
        xsu_smem += ss;
    }
    if (xsu_ref != xsu_smem) return false;
    for (int g = 0; g < 64; ++g) {
        const uint32_t ar = warp_shfl_sum4(acc, g);
        const uint32_t as = smem_tree_sum4(acc, g);
        if (ar != as) {
            std::fprintf(stderr, "FAIL %s acc4 g=%d ref=%u got=%u\n", name, g, ar, as);
            return false;
        }
        const float vr = static_cast<float>(static_cast<int32_t>(ar - (xsu_ref << 3))) * (0.01f * xsc_ref);
        const float vs = static_cast<float>(static_cast<int32_t>(as - (xsu_smem << 3))) * (0.01f * xsc_smem);
        if (!check_rel(name, vr, vs)) return false;
    }
    return true;
}

int main() {
    std::array<float, 2048> z{};
    if (!run_case("zero", z)) return 1;

    std::array<float, 2048> neg{};
    for (int i = 0; i < 2048; ++i) neg[i] = -0.05f - 0.001f * static_cast<float>((i * 17) % 113);
    if (!run_case("all_negative", neg)) return 1;

    std::array<float, 2048> out100{};
    for (int i = 0; i < 2048; ++i) out100[i] = 0.25f * std::sin(0.13f * static_cast<float>(i));
    out100[19] = 100.0f;
    out100[1091] = -100.0f;
    if (!run_case("outlier_100x", out100)) return 1;

    std::array<float, 2048> ext{};
    for (int i = 0; i < 2048; ++i) ext[i] = ((i % 2) ? 1.0f : -1.0f) * (0.01f + 0.02f * static_cast<float>(i % 29));
    ext[0] = -150.0f;
    ext[2047] = 150.0f;
    if (!run_case("mixed_extreme", ext)) return 1;

    std::puts("ORACLE_OK 4/4");
    return 0;
}
"""


def run_cpp20_oracle() -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        cpp = os.path.join(td, "o23_oracle.cpp")
        exe = os.path.join(td, "o23_oracle")
        with open(cpp, "w", encoding="utf-8") as f:
            f.write(CPP20_ORACLE_SRC)
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", cpp, "-o", exe],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return False, f"compile failed: {comp.stderr}"
        run = subprocess.run([exe], capture_output=True, text=True)
        if run.returncode != 0:
            return False, f"run failed: rc={run.returncode} err={run.stderr} out={run.stdout}"
        return True, run.stdout.strip()


def make_synthetic_clean_src() -> str:
    """Minimal synthetic fixture passing all R1/R2/R3/launch checks."""
    return """
__global__ void imma_mixed2_gdn_conv_gates_seqs4_rN_kernel() {
    __shared__ uint32_t sx[512];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    sx[0] = s_wsum[0]; (void)s_wmax;
}
__global__ void imma_mixed2_u4u8_inline_gdn_conv_r2_kernel() {
    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;
    __shared__ union {
        float wmax[16];
        uint32_t wsum[16];
    } s_meta;
    (void)sm; (void)s_meta;
}
__global__ void imma_u8_router_shgate_fast_rN_kernel() {
    float v = 1.0f;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    (void)v;
}
void launch_router() {
    const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3);
    (void)grid_x;
}
bool launch_gdn() {
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    imma_mixed2_u4u8_inline_gdn_conv_r2_kernel<<<unsigned(nb_wqkv + 1), 256, 0, s>>>();
    if (!((nb_wqkv % grp) == 0 && (nb_wqkv / grp) >= ba.n_out)) return false;
    const int grid_cta = nb_wqkv / grp;
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 3><<<unsigned(grid_cta), 256, 0, s>>>();
    return true;
}
"""


def audit_all_synthetic(src: str) -> List[str]:
    clean = strip_comments_layout(src)
    errs: List[str] = []
    errs.extend(audit_kernel_o23(clean, K_INLINE_R2))
    errs.extend(audit_kernel_o23(clean, K_SEQS4))
    errs.extend(audit_router_excluded(clean))
    errs.extend(audit_launch_gt32_cta(clean))
    return errs


MUTANTS: List[Tuple[str, str, str, str]] = [
    (
        "M01_INLINE_R2_LEAK_SHFL",
        "(void)sm; (void)s_meta;",
        "float q = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)q; (void)sm; (void)s_meta;",
        "E_SHFL:imma_mixed2_u4u8_inline_gdn_conv_r2_kernel",
    ),
    (
        "M02_SEQS4_LEAK_SHFL",
        "sx[0] = s_wsum[0]; (void)s_wmax;",
        "sx[0] = __shfl_down_sync(0xffffffffu, s_wsum[0], 1); (void)s_wmax;",
        "E_SHFL:imma_mixed2_gdn_conv_gates_seqs4_rN_kernel",
    ),
    (
        "M03_INLINE_R2_BALLOT_SYNC",
        "(void)sm; (void)s_meta;",
        "unsigned b = __ballot_sync(0xffffffffu, true); (void)b; (void)sm; (void)s_meta;",
        "E_BALLOT:imma_mixed2_u4u8_inline_gdn_conv_r2_kernel",
    ),
    (
        "M04_SEQS4_ATOMIC_ADD",
        "sx[0] = s_wsum[0]; (void)s_wmax;",
        "atomicAdd(&sx[0], s_wsum[0]); (void)s_wmax;",
        "E_ATOMIC:imma_mixed2_gdn_conv_gates_seqs4_rN_kernel",
    ),
    (
        "M05_INLINE_R2_SMEM_OVER_3072",
        "        uint32_t sx[512];",
        "        uint32_t sx[1024];",
        "E_SMEM_OVER:imma_mixed2_u4u8_inline_gdn_conv_r2_kernel",
    ),
    (
        "M06_SEQS4_SMEM_OVER_3072",
        "__shared__ uint32_t sx[512];",
        "__shared__ uint32_t sx[1024];",
        "E_SMEM_OVER:imma_mixed2_gdn_conv_gates_seqs4_rN_kernel",
    ),
    (
        "M07_ROUTER_MISTARGETED_ZERO_SHFL",
        "v += __shfl_xor_sync(0xffffffffu, v, 1);",
        "v += 0.0f;",
        "E_ROUTER_MISTARGETED_ZERO_SHFL",
    ),
]


class TestWaveX56O23Repack(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(HIP_PATH, "r", encoding="utf-8") as f:
            cls.hip_raw = f.read()
        cls.hip_clean = strip_comments_layout(cls.hip_raw)

    def test_r1_inline_r2_zero_shfl(self) -> None:
        body, start_line = extract_kernel_body(self.hip_clean, K_INLINE_R2)
        lines = filter_musa_active_lines(body, start_line)
        hits = find_hits(lines, SHFL_RE)
        self.assertEqual(
            hits,
            [],
            f"{K_INLINE_R2} has {len(hits)} forbidden __shfl_* calls on MUSA path: {[ln for ln, _ in hits]}",
        )

    def test_r1_seqs4_zero_shfl(self) -> None:
        body, start_line = extract_kernel_body(self.hip_clean, K_SEQS4)
        lines = filter_musa_active_lines(body, start_line)
        hits = find_hits(lines, SHFL_RE)
        self.assertEqual(
            hits,
            [],
            f"{K_SEQS4} has {len(hits)} forbidden __shfl_* calls on MUSA path: {[ln for ln, _ in hits]}",
        )

    def test_r2_no_ballot_or_atomic(self) -> None:
        for name in (K_INLINE_R2, K_SEQS4):
            body, start_line = extract_kernel_body(self.hip_clean, name)
            lines = filter_musa_active_lines(body, start_line)
            self.assertEqual(find_hits(lines, BALLOT_RE), [], f"{name} has forbidden ballot/vote")
            self.assertEqual(find_hits(lines, ATOMIC_RE), [], f"{name} has forbidden atomic*")

    def test_r2_smem_budget_and_launch_geometry(self) -> None:
        for name in (K_INLINE_R2, K_SEQS4):
            body, start_line = extract_kernel_body(self.hip_clean, name)
            lines = filter_musa_active_lines(body, start_line)
            smem = estimate_static_smem_bytes("\n".join(t for _, t in lines))
            self.assertGreater(smem, 0, f"failed to parse SMEM for {name}")
            self.assertLessEqual(smem, SMEM_BUDGET_BYTES, f"{name} SMEM={smem}B > {SMEM_BUDGET_BYTES}B")
        self.assertEqual(audit_launch_gt32_cta(self.hip_clean), [])

    def test_r3_router_shgate_fast_excluded(self) -> None:
        self.assertEqual(audit_router_excluded(self.hip_clean), [])

    def test_r4_cpp20_oracle(self) -> None:
        ok, msg = run_cpp20_oracle()
        self.assertTrue(ok, msg)

    def test_r5_adversarial_mutants_killed(self) -> None:
        base = make_synthetic_clean_src()
        self.assertEqual(audit_all_synthetic(base), [], "synthetic clean control must pass")
        for mname, old, new, expected_prefix in MUTANTS:
            self.assertIn(old, base, f"mutant {mname} anchor missing")
            mutated = base.replace(old, new, 1)
            errs = audit_all_synthetic(mutated)
            self.assertTrue(
                any(e.startswith(expected_prefix) for e in errs),
                f"mutant {mname} not killed by {expected_prefix!r}; got {errs}",
            )


if __name__ == "__main__":
    unittest.main()
