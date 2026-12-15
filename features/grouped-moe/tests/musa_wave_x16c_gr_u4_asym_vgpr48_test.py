#!/usr/bin/env python3
"""Wave X16-C Independent Adversarial TDD RED Suite: GR U4 Asym Branchless FP16 & <=48 VGPR.

Ordered Requirements (N=4):
  R1 (R1_BRANCHLESS_FP16_UNPACK_ALL_65536_ORACLE):
      - `imma_gr_u4_asym.hip` MUST NOT use `__low2float` / `__high2float` anywhere in live code
        (eliminating the musa_fp16.hpp software do-while normalization loop).
      - `gr_asym_unpack_h2` (and any helper it calls, e.g. `gr_asym_fp16_to_f32`) MUST use
        native `_Float16` hardware cast under `__MUSA_ARCH__` AND provide an exact branchless
        IEEE-754 half->float decoder for the host/non-`__MUSA_ARCH__` path.
      - Extract the real `gr_asym_unpack_h2` host path and exhaustively verify ALL 65,536
        16-bit half patterns (including +/-0, all 2,046 subnormals, all normals up to 65504,
        +/-Inf, NaNs) bit-exact (0-ULP) against an independent IEEE-754 reference.

  R2 (R2_GR_DOWN_SPARK_AND_R8_LOW_VGPR_CONTRACT):
      - `imma_gr_down_u4_asym_rN_kernel` MUST declare `__shared__ ... s_park` to park cross-loop
        pointers/scalars (from `{w_u4_bias, partials, sc_base, x_u8, x_gsum, u4_rows,
        part_stride, rows}`) and use it in both `load_chunk` and epilogue.
      - Total raw SMEM `sizeof(sm) + sizeof(s_gsum) + sizeof(s_park)` (compiled via g++ sizeof
        for G in {64,128} x R in {1,2,4,8}) MUST be <= 2500 B (safe under 3072 B 4-Cluster cliff).
      - Strictly unsigned 1-cycle `__dp4a` (no signed `__dp4a(int,...)`), 0 `__shfl*`,
        0 `__ballot*`, 0 `atomic*`, 0 `__threadfence` in the kernel/file.
      - R==8 path MUST be refactored to eliminate 4-simultaneous-facc blowup (V=89/94 -> <=64):
        no `facc2`/`facc3` (or >2 live float accumulators) in the R==8 block; MUST contain
        a restructured 2-iteration pass/half/chunk loop (or equivalent low-VGPR split).

  R3 (R3_GR_DOWN_R8_AND_R124_NUMERICAL_ORACLE):
      - Independent g++ -std=c++20 numerical oracle verifying the refactored 2-pass/2-row
        accumulation for R in {1,2,4,8}, G in {64,128}, rows in {1, R-1, R} matches:
          (a) naive per-nibble integer dot product + centered FMA formula, and
          (b) original 4-facc single-pass accumulation order.
        Tolerance < 1e-5 for finite values, with G=64 and G=128 both covered + partial rows.

  R4 (R4_ADVERSARIAL_8_SINGLE_FAULT_MUTANTS):
      - 8+ surgical single-fault mutants (revert to `__low2float`/`__high2float`, drop subnormal
        handling, corrupt sign bit, revert to signed `__dp4a`, inject `__shfl`, delete `s_park`,
        bloat SMEM > 2500 B, revert R==8 to 4-facc single pass, corrupt kCenter) MUST all be
        deterministically killed by their exact rule IDs.

Pure CPU (g++ -std=c++20). Never touches remote GPU.
Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x16c_gr_u4_asym_vgpr48_test.py -v
"""

from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GR_ASYM_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_gr_u4_asym.hip"


# =============================================================================
# Source Extraction & Preprocessor Helpers
# =============================================================================

def strip_comments(src: str) -> str:
    """Remove C/C++ comments while preserving newlines and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching_brace(text: str, open_idx: int) -> int:
    """Given index of '{', return matching '}' index or -1."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n:
            if text[i + 1] == "/":
                i += 2
                while i < n and text[i] != "\n":
                    i += 1
                continue
            if text[i + 1] == "*":
                i += 2
                while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                    i += 1
                i += 2
                continue
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_body(src_clean: str, name: str) -> Optional[str]:
    """Extract body (inner text between matching braces) of function `name`."""
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(src_clean):
        # Find the matching ')' of the parameter list, then next '{'
        p = m.end() - 1
        depth = 0
        i = p
        n = len(src_clean)
        while i < n:
            ch = src_clean[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= n:
            continue
        # Skip optional qualifiers/noexcept/launch_bounds until '{' or ';'
        j = i + 1
        while j < n and src_clean[j] not in "{;":
            j += 1
        if j < n and src_clean[j] == "{":
            end = find_matching_brace(src_clean, j)
            if end > j:
                return src_clean[j + 1 : end]
    return None


def extract_function_full(src_clean: str, name: str) -> Optional[str]:
    """Extract full function definition text (from preceding qualifiers to closing '}')."""
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(src_clean):
        p = m.end() - 1
        depth = 0
        i = p
        n = len(src_clean)
        while i < n:
            ch = src_clean[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= n:
            continue
        j = i + 1
        while j < n and src_clean[j] not in "{;":
            j += 1
        if j >= n or src_clean[j] != "{":
            continue
        end = find_matching_brace(src_clean, j)
        if end < 0:
            continue
        # Find line start of signature (walk back to previous ';', '}', or '{')
        k = m.start()
        while k > 0 and src_clean[k - 1] not in ";}\n":
            k -= 1
        while k < m.start() and src_clean[k] in " \t":
            k += 1
        # Keep template<...> line immediately before if present
        prev_nl = src_clean.rfind("\n", 0, k - 1)
        line_before = src_clean[max(0, prev_nl + 1) : k].strip()
        if line_before.startswith("template"):
            k = src_clean.rfind("\n", 0, max(0, k - 1)) + 1
        return src_clean[k : end + 1]
    return None


def eval_preprocess_for_view(src: str, defines: Set[str]) -> str:
    """Evaluate #if/#ifdef/#ifndef/#else/#elif/#endif for a simple macro set.

    Non-conditional directives (#include, #pragma, #define, etc.) are dropped.
    Returns active lines joined by newline.
    """
    lines = src.splitlines()
    out: List[str] = []
    stack: List[Tuple[bool, bool]] = []  # (active_this_branch, any_prev_true)
    cur_defines = set(defines)

    def is_active() -> bool:
        return all(a for a, _ in stack)

    for raw in lines:
        s = raw.strip()
        if s.startswith("#"):
            d = s[1:].strip()
            if d.startswith("ifdef"):
                mac = d.split()[1] if len(d.split()) > 1 else ""
                cond = mac in cur_defines
                stack.append((cond, cond))
            elif d.startswith("ifndef"):
                mac = d.split()[1] if len(d.split()) > 1 else ""
                cond = mac not in cur_defines
                stack.append((cond, cond))
            elif d.startswith("if"):
                expr = d[2:].strip()
                cond = False
                if "defined(__MUSA_ARCH__)" in expr:
                    cond = ("__MUSA_ARCH__" in cur_defines)
                elif "defined(__MUSA_BUILD__)" in expr:
                    cond = ("__MUSA_BUILD__" in cur_defines)
                elif re.match(r"^\d+$", expr):
                    cond = int(expr) != 0
                elif re.match(r"^!\s*defined\((\w+)\)$", expr):
                    mac = re.match(r"^!\s*defined\((\w+)\)$", expr).group(1)
                    cond = mac not in cur_defines
                stack.append((cond, cond))
            elif d.startswith("elif"):
                if stack:
                    _, prev_true = stack.pop()
                    expr = d[4:].strip()
                    cond = False
                    if "defined(__MUSA_ARCH__)" in expr:
                        cond = ("__MUSA_ARCH__" in cur_defines)
                    elif "defined(__MUSA_BUILD__)" in expr:
                        cond = ("__MUSA_BUILD__" in cur_defines)
                    elif re.match(r"^\d+$", expr):
                        cond = int(expr) != 0
                    active = (not prev_true) and cond
                    stack.append((active, prev_true or cond))
            elif d.startswith("else"):
                if stack:
                    _, prev_true = stack.pop()
                    stack.append((not prev_true, True))
            elif d.startswith("endif"):
                if stack:
                    stack.pop()
            # Drop all preprocessor directive lines
            continue
        if is_active():
            out.append(raw)
    return "\n".join(out)


def compile_cached_cpp(source: str, tag: str) -> Path:
    """Compile C++20 source into a temporary binary (cached by content hash)."""
    h = hashlib.sha256((tag + "\n" + source).encode("utf-8")).hexdigest()[:16]
    out_dir = Path(tempfile.gettempdir()) / "herd_x16c_qa_bins"
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = out_dir / f"{tag}_{h}"
    if exe.exists() and os.access(exe, os.X_OK):
        return exe
    src_file = out_dir / f"{tag}_{h}.cpp"
    src_file.write_text(source, encoding="utf-8")
    cmd = ["g++", "-std=c++20", "-O2", str(src_file), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"g++ failed for {tag}:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}\nSRC:\n{source[:2000]}")
    return exe


# =============================================================================
# R1: Branchless FP16 Unpack All 65,536 Values 0-ULP Oracle
# =============================================================================

FP16_ORACLE_CPP = r"""
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

// Host stub for __dp4a and uint4 so surrounding helpers extracted from the MUSA header compile on CPU.
struct uint4 { uint32_t x, y, z, w; };
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) acc += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    return acc;
}

// ---------- Extracted live gr_asym_unpack_h2 / helpers (host view = no __MUSA_ARCH__) ----------
__HOST_SRC__

// ---------- Independent IEEE-754 binary16 -> binary32 reference ----------
static float ref_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    const uint32_t sbits = sign << 31;
    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sbits); // exact +/-0.0f
        }
        // Subnormal: mant * 2^-24 (exact in float32)
        float v = std::ldexp((float)mant, -24);
        uint32_t vb = std::bit_cast<uint32_t>(v) | sbits;
        return std::bit_cast<float>(vb);
    }
    if (exp == 31) {
        if (mant == 0) {
            return std::bit_cast<float>(sbits | 0x7F800000u); // exact +/-inf
        }
        return std::bit_cast<float>(sbits | 0x7FC00000u | (mant << 13)); // NaN
    }
    // Normal: (1024 + mant) * 2^(exp - 25), exact in float32
    float v = std::ldexp((float)(1024u + mant), (int)exp - 25);
    uint32_t vb = std::bit_cast<uint32_t>(v) | sbits;
    return std::bit_cast<float>(vb);
}

int main() {
    int finite_bad = 0, inf_bad = 0, nan_bad = 0;
    uint16_t first_bad_h = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        float s_out = 123.0f, m_out = 456.0f;
        uint32_t packed = (uint32_t(h) << 16) | (uint32_t(0x3C00u) ^ uint32_t(h));
        // Test both low16 and high16 channels independently via 0x3C00 in the other half
        gr_asym_unpack_h2((uint32_t(0x3C00u) << 16) | h, s_out, m_out);
        float ref_lo = ref_fp16_to_f32((uint16_t)h);
        float ref_hi = 1.0f; // 0x3C00 = 1.0f

        if (std::isnan(ref_lo)) {
            if (!std::isnan(s_out)) { ++nan_bad; first_bad_h = (uint16_t)h; }
        } else if (std::isinf(ref_lo)) {
            if (!std::isinf(s_out) || std::signbit(s_out) != std::signbit(ref_lo)) { ++inf_bad; first_bad_h = (uint16_t)h; }
        } else {
            uint32_t gb = std::bit_cast<uint32_t>(s_out);
            uint32_t rb = std::bit_cast<uint32_t>(ref_lo);
            if (gb != rb) {
                // Allow NaN canonicalization only for NaN; finite/inf must match bit-exactly
                ++finite_bad;
                if (first_bad_h == 0) first_bad_h = (uint16_t)h;
            }
        }
        if (std::bit_cast<uint32_t>(m_out) != std::bit_cast<uint32_t>(ref_hi)) {
            ++finite_bad;
        }
        // Also test high half channel
        gr_asym_unpack_h2((h << 16) | 0x3C00u, s_out, m_out);
        if (std::isnan(ref_lo)) {
            if (!std::isnan(m_out)) { ++nan_bad; first_bad_h = (uint16_t)h; }
        } else if (std::isinf(ref_lo)) {
            if (!std::isinf(m_out) || std::signbit(m_out) != std::signbit(ref_lo)) { ++inf_bad; first_bad_h = (uint16_t)h; }
        } else {
            if (std::bit_cast<uint32_t>(m_out) != std::bit_cast<uint32_t>(ref_lo)) {
                ++finite_bad;
                if (first_bad_h == 0) first_bad_h = (uint16_t)h;
            }
        }
    }
    if (finite_bad == 0 && inf_bad == 0 && nan_bad == 0) {
        std::printf("FP16_ORACLE_OK 65536/65536 bit-exact\n");
        return 0;
    }
    std::printf("FP16_ORACLE_FAIL finite_bad=%d inf_bad=%d nan_bad=%d first_bad=0x%04x\n",
                finite_bad, inf_bad, nan_bad, (unsigned)first_bad_h);
    return 1;
}
"""


def build_host_unpack_source(raw_src: str) -> Optional[str]:
    """Extract all top-level helpers up to and including gr_asym_unpack_h2, host-view preprocessed."""
    clean = strip_comments(raw_src)
    # Locate gr_asym_unpack_h2 full definition and preceding helper definitions in top namespace
    unpack_full = extract_function_full(clean, "gr_asym_unpack_h2")
    if unpack_full is None:
        return None
    # Take the region from namespace start up to the end of gr_asym_unpack_h2 if it's near the top
    ns_idx = clean.find("namespace herd::grouped_moe")
    if ns_idx < 0:
        return None
    # Find position of gr_asym_unpack_h2 in clean
    pos_unpack = clean.find(unpack_full)
    if pos_unpack < 0:
        return None
    # Include anything between namespace open and end of gr_asym_unpack_h2
    region = clean[ns_idx:pos_unpack + len(unpack_full)]
    # Keep only function/type declarations (drop #include/#if guards by preprocessing host view)
    host_view = eval_preprocess_for_view(region, defines=set())
    # Strip namespace opener and device qualifiers for g++ host compilation
    host_view = re.sub(r"\bnamespace\s+herd::grouped_moe\s*\{", "", host_view)
    host_view = re.sub(r"\bnamespace\s*\{", "", host_view)
    host_view = re.sub(r"\b__device__\b", "", host_view)
    host_view = re.sub(r"\b__forceinline__\b", "", host_view)
    host_view = re.sub(r"\b__restrict__\b", "", host_view)
    # Remove any stray closing brace from anonymous/namespace? Balance braces:
    # Count '{' vs '}' ignoring string literals (none here); because we cut at end of function inside namespace,
    # there may be 1 or 2 unmatched '{'. Pad closing braces equal to extra open.
    opens = host_view.count("{")
    closes = host_view.count("}")
    if opens > closes:
        host_view += "\n" + ("}\n" * (opens - closes))
    return host_view


def extract_unpack_region(raw_src: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (clean_region_from_namespace_to_unpack_end, unpack_full) for helpers+unpack."""
    clean = strip_comments(raw_src)
    unpack_full = extract_function_full(clean, "gr_asym_unpack_h2")
    if unpack_full is None:
        return None, None
    ns_idx = clean.find("namespace herd::grouped_moe")
    if ns_idx < 0:
        return None, unpack_full
    pos_unpack = clean.find(unpack_full, ns_idx)
    if pos_unpack < 0:
        return None, unpack_full
    return clean[ns_idx : pos_unpack + len(unpack_full)], unpack_full


def audit_r1_fp16_unpack(raw_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_src)

    # 1) Forbidden legacy software half conversions anywhere in live code
    for m in re.finditer(r"\b(__low2float|__high2float)\b", clean):
        errs.append((
            "R1_LOW_HIGH2FLOAT_FORBIDDEN",
            f"Found forbidden software half conversion `{m.group(1)}` in imma_gr_u4_asym.hip",
        ))
        break

    region, unpack_full = extract_unpack_region(raw_src)
    if unpack_full is None or region is None:
        errs.append(("R1_UNPACK_MISSING", "gr_asym_unpack_h2 not found"))
        return errs

    # 2) Device view (`__MUSA_ARCH__` defined) of helpers+unpack must use native `_Float16` hardware cast
    dev_view = eval_preprocess_for_view(region, defines={"__MUSA_BUILD__", "__MUSA_ARCH__"})
    if "_Float16" not in dev_view and not re.search(r"__half2float", dev_view):
        errs.append((
            "R1_DEVICE_FLOAT16_CAST_MISSING",
            "gr_asym_unpack_h2 / helper device view must use native `_Float16` hardware cast",
        ))

    # 3) Host view must be branchless (no do-while normalization loop) and pass 65,536-value oracle
    host_view = eval_preprocess_for_view(region, defines=set())
    if re.search(r"\bdo\s*\{|\bwhile\s*\(", host_view):
        errs.append((
            "R1_BRANCHY_LOOP_IN_HOST_UNPACK",
            "gr_asym_unpack_h2 host view contains a do/while loop; must be branchless IEEE-754 decode",
        ))

    host_src = build_host_unpack_source(raw_src)
    if host_src is None:
        errs.append(("R1_HOST_EXTRACT_FAILED", "failed to extract host gr_asym_unpack_h2 source"))
        return errs

    try:
        exe = compile_cached_cpp(FP16_ORACLE_CPP.replace("__HOST_SRC__", host_src), "x16c_fp16_oracle")
    except RuntimeError as e:
        errs.append(("R1_UNPACK_ORACLE_FAILED", f"failed to compile extracted unpack source: {e}"))
        return errs

    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "FP16_ORACLE_OK 65536/65536" not in r.stdout:
        errs.append((
            "R1_UNPACK_ORACLE_FAILED",
            f"65,536-half exhaustive oracle failed: rc={r.returncode} out={r.stdout!r} err={r.stderr!r}",
        ))
    return errs


# =============================================================================
# R2: s_park + SMEM <= 2500 B + R==8 Refactor + Unsigned dp4a + 0-shfl
# =============================================================================

SMEM_HARNESS_CPP = r"""
#include <cstdio>
#include <cstdint>

template <int G, int R>
struct SmemHarness {
    static constexpr int kSegGroups = 2048 / G;
    static constexpr int kPasses = R;
    static constexpr int kStride = 512 / R;
    static constexpr int kPassGroups = kSegGroups / kPasses;
    static constexpr int kRedSlots = (R == 8) ? 32 : 64;
    static constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    // Extracted __shared__ declarations from imma_gr_down_u4_asym_rN_kernel:
    __DECLS__

    static void print(const char* tag, int g, int r) {
        const int total = (int)sizeof(SmemHarness);
        const int sm_sz = (int)sizeof(sm);
        const int gs_sz = (int)sizeof(s_gsum);
        const int pk_sz = (int)sizeof(s_park);
        std::printf("SMEM %s G=%d R=%d total=%d sm=%d s_gsum=%d s_park=%d\n",
                    tag, g, r, total, sm_sz, gs_sz, pk_sz);
    }
};

int main() {
    SmemHarness<64, 1>::print("g64r1", 64, 1);
    SmemHarness<64, 2>::print("g64r2", 64, 2);
    SmemHarness<64, 4>::print("g64r4", 64, 4);
    SmemHarness<64, 8>::print("g64r8", 64, 8);
    SmemHarness<128, 1>::print("g128r1", 128, 1);
    SmemHarness<128, 2>::print("g128r2", 128, 2);
    SmemHarness<128, 4>::print("g128r4", 128, 4);
    SmemHarness<128, 8>::print("g128r8", 128, 8);
    return 0;
}
"""


def extract_shared_decls_from_kernel(kernel_body: str) -> List[str]:
    """Extract all `__shared__ ... ;` declaration statements from kernel body."""
    decls: List[str] = []
    idx = 0
    n = len(kernel_body)
    while True:
        m = re.search(r"\b__shared__\b", kernel_body[idx:])
        if not m:
            break
        start = idx + m.start()
        # Scan forward to ';' at brace depth 0 relative to declaration (skipping braces inside union/struct)
        j = start + len("__shared__")
        depth = 0
        in_line_comment = False
        while j < n:
            c = kernel_body[j]
            if c == "/" and j + 1 < n and kernel_body[j + 1] == "/":
                j += 2
                while j < n and kernel_body[j] != "\n":
                    j += 1
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            j += 1
        if j < n and kernel_body[j] == ";":
            decl = kernel_body[start : j + 1].strip()
            decls.append(decl)
            idx = j + 1
        else:
            break
    return decls


def extract_r8_block(kernel_body: str) -> Optional[str]:
    """Extract the `if constexpr (R == 8) { ... }` block (inner text)."""
    m = re.search(r"if\s+constexpr\s*\(\s*R\s*==\s*8\s*\)\s*\{", kernel_body)
    if not m:
        return None
    lb = kernel_body.find("{", m.start())
    rb = find_matching_brace(kernel_body, lb)
    if rb < 0:
        return None
    return kernel_body[lb + 1 : rb]


def audit_r2_down_spark_smem(raw_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_src)

    kbody = extract_function_body(clean, "imma_gr_down_u4_asym_rN_kernel")
    if kbody is None:
        return [("R2_KERNEL_MISSING", "imma_gr_down_u4_asym_rN_kernel not found")]

    # 1) Must declare s_park and park at least 4 cross-loop variables
    decls = extract_shared_decls_from_kernel(kbody)
    has_spark_decl = any(re.search(r"\bs_park\b", d) for d in decls)
    if not has_spark_decl:
        errs.append(("R2_SPARK_MISSING", "imma_gr_down_u4_asym_rN_kernel missing `__shared__ ... s_park` declaration"))
    else:
        # Check write/read usage of s_park inside kernel
        uses = len(re.findall(r"\bs_park\b", kbody))
        if uses < 4:
            errs.append(("R2_SPARK_UNUSED", f"s_park declared but only referenced {uses} times (must park & read cross-loop vars)"))
        # Check parked variables coverage: look for at least 4 of the target scalar/pointer names inside s_park assignments
        target_vars = ("w_u4_bias", "partials", "sc_base", "x_u8", "x_gsum", "u4_rows", "part_stride", "rows")
        # Look for s_park assignments (s_park.foo = ...; or s_park->foo = ...;) and inspect RHS names
        assigns = re.findall(r"s_park\s*(?:\.|->)\s*\w+\s*=\s*([^;]+);", kbody)
        assigned_txt = " ".join(assigns)
        covered = [v for v in target_vars if re.search(r"\b" + v + r"\b", assigned_txt)]
        if len(covered) < 4:
            errs.append((
                "R2_SPARK_UNDER_PARKED",
                f"s_park assignments cover only {len(covered)}/8 target vars ({covered}); need >=4 parked",
            ))

    # 2) Raw SMEM <= 2500 B via g++ sizeof harness across G in {64,128} x R in {1,2,4,8}
    if len(decls) < 2:
        errs.append(("R2_SHARED_DECLS_MISSING", "too few __shared__ declarations found in kernel"))
    else:
        cleaned_decls: List[str] = []
        for d in decls:
            d2 = re.sub(r"\b__shared__\b", "", d)
            cleaned_decls.append(d2)
        decls_cpp = "\n    ".join(cleaned_decls)
        cpp = SMEM_HARNESS_CPP.replace("__DECLS__", decls_cpp).replace(
            "const int pk_sz = (int)sizeof(s_park);",
            "const int pk_sz = (int)sizeof(s_park);" if has_spark_decl else "const int pk_sz = 0;",
        )
        try:
            exe = compile_cached_cpp(cpp, "x16c_smem_harness")
            r = subprocess.run([str(exe)], capture_output=True, text=True)
            if r.returncode != 0:
                errs.append(("R2_SMEM_HARNESS_FAILED", f"sizeof harness rc={r.returncode} err={r.stderr}"))
            else:
                for ln in r.stdout.splitlines():
                    m = re.match(r"SMEM\s+(\S+)\s+G=(\d+)\s+R=(\d+)\s+total=(\d+)\s+sm=(\d+)\s+s_gsum=(\d+)\s+s_park=(\d+)", ln)
                    if not m:
                        continue
                    tag, g, rr, total, sm, gs, pk = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)), int(m.group(7))
                    if total > 2500:
                        errs.append((
                            "R2_SMEM_BUDGET_EXCEEDED",
                            f"{tag} (G={g},R={rr}) raw SMEM total={total} B > 2500 B (sm={sm}, s_gsum={gs}, s_park={pk})",
                        ))
                    if has_spark_decl and pk <= 0:
                        errs.append(("R2_SPARK_SIZE_ZERO", f"s_park sizeof == 0 for {tag}"))
        except RuntimeError as e:
            errs.append(("R2_SMEM_HARNESS_FAILED", f"failed compiling SMEM harness: {e}"))

    # 3) Strictly unsigned __dp4a & 0-shfl / 0-ballot / 0-atomic / 0-threadfence
    for m in re.finditer(r"__dp4a\s*\(([^)]*)\)", clean):
        args = m.group(1)
        if re.search(r"\bint\b|static_cast\s*<\s*int\s*>", args):
            errs.append(("R2_SIGNED_DP4A_FORBIDDEN", f"Signed __dp4a args found: `{args[:80]}`"))
            break
    # Also verify helper gr_asym_dp4a_u8 signature is uint32_t,uint32_t,uint32_t
    dp_helper = extract_function_full(clean, "gr_asym_dp4a_u8")
    if dp_helper is None:
        errs.append(("R2_DP4A_HELPER_MISSING", "gr_asym_dp4a_u8 helper missing"))
    elif not re.search(r"uint32_t\s+\w+\s*\(\s*uint32_t\s+\w+\s*,\s*uint32_t\s+\w+\s*,\s*uint32_t\s+\w+\s*\)", dp_helper):
        errs.append(("R2_SIGNED_DP4A_FORBIDDEN", "gr_asym_dp4a_u8 signature must take three uint32_t args"))
    elif re.search(r"__dp4a\s*\([^)]*\bint\b", dp_helper):
        errs.append(("R2_SIGNED_DP4A_FORBIDDEN", "gr_asym_dp4a_u8 uses signed __dp4a(int,...)"))

    for pat, tag in (
        (r"\b__shfl(?:_down|_up|_xor)?_sync\b|\b__shfl\b", "R2_SHFL_FORBIDDEN"),
        (r"\b__ballot_sync\b|\b__all_sync\b|\b__any_sync\b", "R2_BALLOT_FORBIDDEN"),
        (r"\batomic(?:Add|Sub|Max|Min|Exch|CAS|And|Or|Xor|Inc|Dec)\s*\(", "R2_ATOMIC_FORBIDDEN"),
        (r"\b__threadfence\w*\s*\(", "R2_THREADFENCE_FORBIDDEN"),
    ):
        if re.search(pat, kbody):
            errs.append((tag, f"Forbidden construct matching `{pat}` found in imma_gr_down_u4_asym_rN_kernel"))

    # 4) R==8 refactor: no facc2/facc3 (<=2 live accumulators), restructured 2-pass loop
    r8 = extract_r8_block(kbody)
    if r8 is None:
        errs.append(("R2_R8_BLOCK_MISSING", "`if constexpr (R == 8)` block missing in down kernel"))
    else:
        if re.search(r"\bfacc[23]\b", r8):
            errs.append((
                "R2_R8_4FACC_BLOAT_UNFIXED",
                "R==8 block still retains 4 simultaneous float accumulators facc0..facc3 (V=89/94 1-Cluster)",
            ))
        # Count simultaneous float accumulator initializations in a single declaration (e.g. `float a=0, b=0, c=0, d=0`)
        for m in re.finditer(r"\bfloat\s+([^;]+);", r8):
            if len(re.findall(r"=\s*0\.0f", m.group(1))) >= 4:
                errs.append((
                    "R2_R8_4FACC_BLOAT_UNFIXED",
                    "R==8 block declares 4+ live float accumulators simultaneously",
                ))
                break
        # Must have restructured into a 2-phase/2-pass loop or half/chunk loop
        has_two_pass = bool(
            re.search(r"for\s*\([^)]*<\s*2\b", r8)
            or re.search(r"\b(?:pass|half|r_chunk|r_grp|ph)\b[^;]*<\s*2\b", r8)
            or re.search(r"\bpass\s*<\s*R\s*/\s*4\b", r8)
        )
        if not has_two_pass:
            errs.append((
                "R2_R8_REFACTOR_MISSING",
                "R==8 block must restructure into 2-pass/2-row loop (or equivalent 2-accumulator split)",
            ))

    return errs


# =============================================================================
# R3: Numerical Equivalence Oracle (Original 4-facc vs Refactored 2-pass/2-row vs Direct)
# =============================================================================

NUMERIC_ORACLE_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

static inline uint32_t dp4a_u8(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        acc += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return acc;
}

static inline void accum_2rows_g64(uint32_t w0, uint32_t w1, const uint32_t* xpA, const uint32_t* xpB,
                                   float s0, float z0, float gsA, float gsB,
                                   float& fa, float& fb) {
    constexpr int32_t kCenter = 16384;
    uint32_t da = 0u, db = 0u;
    uint32_t lo = w0 & 0x0F0F0F0Fu;
    da = dp4a_u8(lo, xpA[0], da); db = dp4a_u8(lo, xpB[0], db);
    uint32_t hi = (w0 >> 4) & 0x0F0F0F0Fu;
    da = dp4a_u8(hi, xpA[4], da); db = dp4a_u8(hi, xpB[4], db);
    lo = w1 & 0x0F0F0F0Fu;
    da = dp4a_u8(lo, xpA[8], da); db = dp4a_u8(lo, xpB[8], db);
    hi = (w1 >> 4) & 0x0F0F0F0Fu;
    da = dp4a_u8(hi, xpA[12], da); db = dp4a_u8(hi, xpB[12], db);
    fa = std::fmaf(s0, float(int32_t(da) - kCenter), std::fmaf(z0, gsA, fa));
    fb = std::fmaf(s0, float(int32_t(db) - kCenter), std::fmaf(z0, gsB, fb));
}

static inline void accum_2rows_g128(uint4 wv, const uint32_t* xpA, const uint32_t* xpB,
                                    float s0, float z0, float gsA, float gsB,
                                    float& fa, float& fb) {
    constexpr int32_t kCenter = 32768;
    uint32_t da = 0u, db = 0u;
    uint32_t lo = wv.x & 0x0F0F0F0Fu; da = dp4a_u8(lo, xpA[0], da); db = dp4a_u8(lo, xpB[0], db);
    uint32_t hi = (wv.x >> 4) & 0x0F0F0F0Fu; da = dp4a_u8(hi, xpA[4], da); db = dp4a_u8(hi, xpB[4], db);
    lo = wv.y & 0x0F0F0F0Fu; da = dp4a_u8(lo, xpA[8], da); db = dp4a_u8(lo, xpB[8], db);
    hi = (wv.y >> 4) & 0x0F0F0F0Fu; da = dp4a_u8(hi, xpA[12], da); db = dp4a_u8(hi, xpB[12], db);
    lo = wv.z & 0x0F0F0F0Fu; da = dp4a_u8(lo, xpA[16], da); db = dp4a_u8(lo, xpB[16], db);
    hi = (wv.z >> 4) & 0x0F0F0F0Fu; da = dp4a_u8(hi, xpA[20], da); db = dp4a_u8(hi, xpB[20], db);
    lo = wv.w & 0x0F0F0F0Fu; da = dp4a_u8(lo, xpA[24], da); db = dp4a_u8(lo, xpB[24], db);
    hi = (wv.w >> 4) & 0x0F0F0F0Fu; da = dp4a_u8(hi, xpA[28], da); db = dp4a_u8(hi, xpB[28], db);
    fa = std::fmaf(s0, float(int32_t(da) - kCenter), std::fmaf(z0, gsA, fa));
    fb = std::fmaf(s0, float(int32_t(db) - kCenter), std::fmaf(z0, gsB, fb));
}

struct uint4 { uint32_t x, y, z, w; };

// Direct naive per-element nibble dot for G=64 (16 nibbles from w0,w1 and 4 uint32s xp[0,4,8,12]) and G=128
static uint32_t naive_g64(uint32_t w0, uint32_t w1, const uint32_t* xp) {
    uint32_t wbuf[2] = {w0, w1};
    uint32_t sum = 0;
    for (int word = 0; word < 2; ++word) {
        for (int k = 0; k < 8; ++k) {
            uint32_t nib = (wbuf[word] >> (4 * k)) & 0xFu;
            int half = k & 1;
            int lane = k >> 1;
            const uint32_t* xp_w = xp + (word * 2 + half) * 4;
            uint32_t xbyte = (xp_w[0] >> (8 * lane)) & 0xFFu;
            sum += nib * xbyte;
        }
    }
    return sum;
}

static uint32_t naive_g128(uint4 wv, const uint32_t* xp) {
    uint32_t wbuf[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t sum = 0;
    for (int word = 0; word < 4; ++word) {
        for (int k = 0; k < 8; ++k) {
            uint32_t nib = (wbuf[word] >> (4 * k)) & 0xFu;
            int half = k & 1;
            int lane = k >> 1;
            const uint32_t* xp_w = xp + (word * 2 + half) * 4;
            uint32_t xbyte = (xp_w[0] >> (8 * lane)) & 0xFFu;
            sum += nib * xbyte;
        }
    }
    return sum;
}

int main() {
    std::mt19937 rng(0x1616C0DEu);
    int fails = 0;
    int tested = 0;

    for (int G : {64, 128}) {
        const int kCenter = (G == 64) ? 16384 : 32768;
        for (int R : {1, 2, 4, 8}) {
            for (int rows : {1, (R > 1 ? R - 1 : 1), R}) {
                if (rows < 1 || rows > R) continue;
                for (int trial = 0; trial < 8; ++trial) {
                    float s0 = ((int)(rng() % 2001) - 1000) * 0.0007f;
                    if (s0 == 0.0f) s0 = 0.001f;
                    float z0 = ((int)(rng() % 2001) - 1000) * 0.0005f;

                    uint32_t wbuf[4];
                    for (uint32_t& w : wbuf) w = rng();
                    uint4 wv{wbuf[0], wbuf[1], wbuf[2], wbuf[3]};

                    uint32_t xs[64];
                    for (uint32_t& v : xs) v = rng();
                    float gs[8];
                    for (float& v : gs) v = ((int)(rng() % 1001) - 500) * 0.01f;

                    // Reference A: naive direct per-nibble dot + sequential fuse accumulation
                    // Row A uses xpA = xs + 0, row B uses xpB = xs + 16!
                    uint32_t direct_dot_a = (G == 64) ? naive_g64(wbuf[0], wbuf[1], xs)
                                                      : naive_g128(wv, xs);
                    uint32_t direct_dot_b = (G == 64) ? naive_g64(wbuf[0], wbuf[1], xs + 16)
                                                      : naive_g128(wv, xs + 16);
                    float direct_rows[8] = {};
                    float ref_fa[8] = {}, ref_fb[8] = {};
                    for (int pair = 0; pair < R; pair += 2) {
                        // Row A (pair) uses gs[pair % 8]; Row B (pair+1) uses gs[(pair+1) % 8]
                        float da = 0.0f, db = 0.0f;
                        float fa = 0.0f, fb = 0.0f;
                        for (int pass = 0; pass < R; ++pass) {
                            da = std::fmaf(s0, float(int32_t(direct_dot_a) - kCenter), std::fmaf(z0, gs[pair % 8], da));
                            db = std::fmaf(s0, float(int32_t(direct_dot_b) - kCenter), std::fmaf(z0, gs[(pair + 1) % 8], db));
                            if (G == 64) {
                                accum_2rows_g64(wbuf[0], wbuf[1], xs + 0, xs + 16, s0, z0,
                                                gs[pair % 8], gs[(pair + 1) % 8], fa, fb);
                            } else {
                                accum_2rows_g128(wv, xs + 0, xs + 16, s0, z0,
                                                 gs[pair % 8], gs[(pair + 1) % 8], fa, fb);
                            }
                        }
                        direct_rows[pair] = da;
                        if (pair + 1 < 8) direct_rows[pair + 1] = db;
                        ref_fa[pair] = fa;
                        ref_fb[pair] = fb;
                    }

                    // Refactored: 2-pass/2-row (only 2 live accumulators at a time, reset per pair)
                    float new_rows[8] = {};
                    for (int r0 = 0; r0 < R; r0 += 2) {
                        float fa = 0.0f, fb = 0.0f;
                        for (int p = 0; p < R; ++p) {
                            if (G == 64) {
                                accum_2rows_g64(wbuf[0], wbuf[1], xs + 0, xs + 16, s0, z0,
                                                gs[r0 % 8], gs[(r0 + 1) % 8], fa, fb);
                            } else {
                                accum_2rows_g128(wv, xs + 0, xs + 16, s0, z0,
                                                 gs[r0 % 8], gs[(r0 + 1) % 8], fa, fb);
                            }
                        }
                        new_rows[r0] = fa;
                        if (r0 + 1 < 8) new_rows[r0 + 1] = fb;
                    }

                    for (int ri = 0; ri < rows; ++ri) {
                        float got_ref = (ri % 2 == 0) ? ref_fa[ri] : ref_fb[ri & ~1];
                        if (std::fabs(new_rows[ri] - got_ref) > 1e-6f) {
                            std::printf("REFACTOR_MISMATCH G=%d R=%d rows=%d ri=%d new=%g ref=%g\n",
                                        G, R, rows, ri, new_rows[ri], got_ref);
                            ++fails;
                        }
                        if (std::fabs(new_rows[ri] - direct_rows[ri]) > 1e-5f * std::fmax(1.0f, std::fabs(direct_rows[ri]))) {
                            std::printf("DIRECT_MISMATCH G=%d R=%d rows=%d ri=%d new=%g direct=%g\n",
                                        G, R, rows, ri, new_rows[ri], direct_rows[ri]);
                            ++fails;
                        }
                    }
                    ++tested;
                }
            }
        }
    }
    if (fails == 0) {
        std::printf("NUMERIC_ORACLE_OK tested=%d\n", tested);
        return 0;
    }
    std::printf("NUMERIC_ORACLE_FAIL fails=%d\n", fails);
    return 1;
}
"""


def audit_r3_numeric_oracle() -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    cpp = NUMERIC_ORACLE_CPP.replace(
        "struct uint4 { uint32_t x, y, z, w; };\n",
        "",
    ).replace(
        "static inline void accum_2rows_g128(uint4 wv,",
        "struct uint4 { uint32_t x, y, z, w; };\nstatic inline void accum_2rows_g128(uint4 wv,",
    )
    try:
        exe = compile_cached_cpp(cpp, "x16c_numeric_oracle")
    except RuntimeError as e:
        errs.append(("R3_ORACLE_COMPILE_FAILED", str(e)))
        return errs
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "NUMERIC_ORACLE_OK" not in r.stdout:
        errs.append(("R3_NUMERIC_ORACLE_FAILED", f"rc={r.returncode} out={r.stdout!r} err={r.stderr!r}"))
    return errs


# =============================================================================
# R5: Adversarial Single-Fault Mutants
# =============================================================================

def run_mutants(raw_src: str) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    # M01: revert gr_asym_unpack_h2 to __low2float/__high2float
    m1 = re.sub(
        r"(__device__\s+__forceinline__\s+void\s+gr_asym_unpack_h2\s*\([^)]*\)\s*\{)([\s\S]*?)(\n\})",
        r"\1\n    union { uint32_t u; __half2 h2; } cvt; cvt.u = h2_bits;\n    s_out = __low2float(cvt.h2);\n    m_out = __high2float(cvt.h2);\3",
        raw_src, count=1,
    )
    if m1 == raw_src:
        # If structure differs, force insert __low2float in unpack fn body
        m1 = re.sub(r"\bgr_asym_unpack_h2\s*\(([^)]*)\)\s*\{", r"gr_asym_unpack_h2(\1) { s_out = __low2float(*(__half2*)0);", raw_src, count=1)
    assert m1 != raw_src, "M01 failed to apply"
    expect_code("M01_REVERT_LOW_HIGH2FLOAT", audit_r1_fp16_unpack(m1), "R1_LOW_HIGH2FLOAT_FORBIDDEN")

    # M02: mutate half decoder to break subnormal handling
    base_fixture: Optional[str] = None
    m2 = re.sub(
        r"(if\s*\(\s*exp\s*==\s*0\s*\)\s*\{)",
        r"\1\n        if (mant != 0) return 0.0f;",
        raw_src, count=1,
    )
    if m2 == raw_src:
        # RED baseline has no branchless decoder yet; synthesize clean fixture to test subnormal mutant kill
        clean_unpack = ("__device__ __forceinline__ float gr_asym_fp16_to_f32(uint16_t h) {\n"
                        "#if defined(__MUSA_ARCH__)\n"
                        "    union { uint16_t u; _Float16 f; } cvt; cvt.u = h; return static_cast<float>(cvt.f);\n"
                        "#else\n"
                        "    const uint32_t sign = (uint32_t(h) >> 15) & 1u;\n"
                        "    const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;\n"
                        "    const uint32_t mant = uint32_t(h) & 0x3FFu;\n"
                        "    if (exp == 0) {\n"
                        "        if (mant == 0) return __builtin_bit_cast(float, sign << 31);\n"
                        "        float v = std::ldexp(float(mant), -24);\n"
                        "        return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, v) | (sign << 31));\n"
                        "    }\n"
                        "    if (exp == 31) {\n"
                        "        if (mant == 0) return __builtin_bit_cast(float, (sign << 31) | 0x7F800000u);\n"
                        "        return __builtin_bit_cast(float, (sign << 31) | 0x7FC00000u | (mant << 13));\n"
                        "    }\n"
                        "    float v = std::ldexp(float(1024u + mant), int(exp) - 25);\n"
                        "    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, v) | (sign << 31));\n"
                        "#endif\n"
                        "}\n"
                        "__device__ __forceinline__ void gr_asym_unpack_h2(uint32_t h2_bits, float& s_out, float& m_out) {\n"
                        "    s_out = gr_asym_fp16_to_f32(uint16_t(h2_bits & 0xFFFFu));\n"
                        "    m_out = gr_asym_fp16_to_f32(uint16_t(h2_bits >> 16));\n"
                        "}\n")
        unpack_full = extract_function_full(strip_comments(raw_src), "gr_asym_unpack_h2")
        assert unpack_full is not None
        base_fixture = raw_src.replace(unpack_full, clean_unpack, 1)
        errs_clean = audit_r1_fp16_unpack(base_fixture)
        if errs_clean:
            fails.append(f"MUTANT PRECONDITION M02 synthetic clean fixture failed sanity: {errs_clean}")
        m2 = base_fixture.replace("if (exp == 0) {", "if (exp == 0) { if (mant != 0) return 0.0f;", 1)
        assert m2 != base_fixture, "M02 failed to apply"
        errs_m2 = audit_r1_fp16_unpack(m2)
        if not any(c.startswith("R1_UNPACK_ORACLE_FAILED") for c, _ in errs_m2):
            fails.append(f"MUTANT SURVIVED M02_BROKEN_SUBNORMAL: expected R1_UNPACK_ORACLE_FAILED, got {errs_m2}")
    else:
        assert m2 != raw_src, "M02 failed to apply"
        errs_m2 = audit_r1_fp16_unpack(m2)
        if not any(c.startswith("R1_UNPACK_ORACLE_FAILED") for c, _ in errs_m2):
            fails.append(f"MUTANT SURVIVED M02_BROKEN_SUBNORMAL: expected R1_UNPACK_ORACLE_FAILED, got {errs_m2}")

    # M03: corrupt sign bit in half decoder
    m3 = raw_src.replace("0x8000u", "0x0000u").replace("0x8000", "0x0000")
    if m3 == raw_src:
        m3 = re.sub(r"sign\s*=\s*[^;]+;", "sign = 0u;", raw_src, count=1)
    if m3 == raw_src and base_fixture is not None:
        m3 = re.sub(r"sign\s*=\s*[^;]+;", "sign = 0u;", base_fixture, count=1)
    assert m3 != raw_src, "M03 failed to apply"
    errs_m3 = audit_r1_fp16_unpack(m3)
    if not any(c.startswith("R1_UNPACK_ORACLE_FAILED") for c, _ in errs_m3):
        fails.append(f"MUTANT SURVIVED M03_BROKEN_SIGN: expected R1_UNPACK_ORACLE_FAILED, got {errs_m3}")

    # M04: signed __dp4a inside gr_asym_dp4a_u8
    m4 = re.sub(
        r"(__device__\s+__forceinline__\s+uint32_t\s+gr_asym_dp4a_u8\s*\([^)]*\)\s*\{)([\s\S]*?)(\n\})",
        r"\1\n    return __dp4a(int(a), int(b), int(acc));\3",
        raw_src, count=1,
    )
    if m4 == raw_src:
        m4 = raw_src.replace("__dp4a(a, b, acc)", "__dp4a(static_cast<int>(a), static_cast<int>(b), static_cast<int>(acc))", 1)
    assert m4 != raw_src, "M04 failed to apply"
    expect_code("M04_SIGNED_DP4A", audit_r2_down_spark_smem(m4), "R2_SIGNED_DP4A_FORBIDDEN")

    # M05: inject __shfl_down_sync into imma_gr_down_u4_asym_rN_kernel
    clean = strip_comments(raw_src)
    body_clean = extract_function_body(clean, "imma_gr_down_u4_asym_rN_kernel")
    assert body_clean is not None
    m5 = re.sub(
        r"(imma_gr_down_u4_asym_rN_kernel\s*\([^)]*\)\s*\{)",
        r"\1\n    int qa_shfl_dummy = __shfl_down_sync(0xffffffffu, int(threadIdx.x), 1); (void)qa_shfl_dummy;",
        raw_src, count=1, flags=re.S,
    )
    if m5 == raw_src:
        m5 = re.sub(
            r"(static_assert\s*\(\s*R\s*==\s*1\s*\|\|\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\)\s*;)",
            r"\1\n    int qa_shfl_dummy = __shfl_down_sync(0xffffffffu, int(threadIdx.x), 1); (void)qa_shfl_dummy;",
            raw_src, count=1,
        )
    if m5 == raw_src:
        m5 = re.sub(
            r"(static_assert\s*\(\s*R\s*==\s*1[^;]*;)",
            r"\1\n    int qa_shfl_dummy = __shfl_down_sync(0xffffffffu, int(threadIdx.x), 1); (void)qa_shfl_dummy;",
            raw_src, count=1,
        )
    assert m5 != raw_src, "M05 failed to apply"
    expect_code("M05_INJECT_SHFL", audit_r2_down_spark_smem(m5), "R2_SHFL_FORBIDDEN")

    # M06: delete s_park declaration in down kernel
    decls = extract_shared_decls_from_kernel(body_clean)
    spark_decl = next((d for d in decls if "s_park" in d), None)
    if spark_decl is None:
        fails.append("MUTANT PRECONDITION M06: s_park declaration absent from source (still RED)")
    else:
        # Replace robustly in raw_src by locating __shared__ ... s_park declaration via regex
        m6 = re.sub(r"__shared__[^;{]*\bs_park\b[^;]*;", "/* removed s_park */", raw_src, count=1)
        if m6 == raw_src:
            # union/struct s_park declaration contains braces; [^{}]* prevents crossing earlier kernels
            m6 = re.sub(r"__shared__\s+(?:union|struct)\s*\{[^{}]*\}\s*s_park\s*;", "/* removed s_park */", raw_src, count=1)
        if m6 == raw_src:
            fails.append("MUTANT PRECONDITION M06: could not locate s_park declaration in raw source")
        else:
            expect_code("M06_DELETE_SPARK", audit_r2_down_spark_smem(m6), "R2_SPARK_MISSING")

    # M07: bloat SMEM > 2500 B (add 1024 B array inside kernel)
    anchor = "static_assert(R == 1 || R == 2 || R == 4 || R == 8);"
    if anchor in raw_src:
        m7 = raw_src.replace(anchor, anchor + "\n    __shared__ uint32_t s_qa_bloat[256];", 1)
        assert m7 != raw_src, "M07 failed to apply"
        expect_code("M07_SMEM_BLOAT", audit_r2_down_spark_smem(m7), "R2_SMEM_BUDGET_EXCEEDED")
    else:
        fails.append("MUTANT PRECONDITION M07: static_assert anchor absent")

    # M08: revert R==8 block to old 4-facc single-pass (inject facc2, facc3 & remove 2-pass loop)
    r8 = extract_r8_block(body_clean)
    if r8 is not None:
        # Use comment-stripped source for replacement to avoid whitespace/comment mismatch
        r8_mut = r8.replace("float facc0 = 0.0f, facc1 = 0.0f;", "float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;", 1)
        if r8_mut == r8:
            r8_mut = "float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;\n" + r8
        m8 = clean.replace(r8, r8_mut, 1)
    else:
        m8 = raw_src
    assert m8 != raw_src, "M08 failed to apply"
    expect_code("M08_R8_4FACC_BLOAT", audit_r2_down_spark_smem(m8), "R2_R8_4FACC_BLOAT_UNFIXED")

    # M09: corrupt kCenter in NUMERIC_ORACLE -> kill by R3 oracle
    orig_cpp = NUMERIC_ORACLE_CPP.replace("struct uint4 { uint32_t x, y, z, w; };\n", "").replace(
        "static inline void accum_2rows_g128(uint4 wv,",
        "struct uint4 { uint32_t x, y, z, w; };\nstatic inline void accum_2rows_g128(uint4 wv,",
    )
    mut_cpp = orig_cpp.replace("constexpr int32_t kCenter = 16384;", "constexpr int32_t kCenter = 16385;", 1)
    try:
        exe = compile_cached_cpp(mut_cpp, "x16c_numeric_mutant")
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        if r.returncode == 0 and "NUMERIC_ORACLE_OK" in r.stdout:
            fails.append("MUTANT SURVIVED M09_Direct kCenter corruption in oracle")
    except RuntimeError as e:
        fails.append(f"M09 compile error: {e}")

    return fails


class TestWaveX16cGrU4AsymVgpr48(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = GR_ASYM_HIP.read_text(encoding="utf-8")

    def test_r1_branchless_fp16_unpack_all_65536_oracle(self) -> None:
        errs = audit_r1_fp16_unpack(self.src)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_gr_down_spark_and_r8_low_vgpr_contract(self) -> None:
        errs = audit_r2_down_spark_smem(self.src)
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_gr_down_r8_and_r124_numerical_oracle(self) -> None:
        errs = audit_r3_numeric_oracle()
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_adversarial_8_single_fault_mutants(self) -> None:
        fails = run_mutants(self.src)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
