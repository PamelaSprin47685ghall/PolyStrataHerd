#!/usr/bin/env python3
"""
Wave M10-A2 Adversarial QA Suite:
  GDN Raw-FP16 Streaming VGPR<=64 (No 32 Live Floats) + musa_gdn_skip_wo_q8 (n<=31)
  + SeqBatch8 / SeqConvBatch8 Scalar Multi-Seq Kernels (B=8 Rescue)

Ordered requirement set (N = 8):
  R1_SKIP_WO_Q8_N31               : seams_qwen4.cpp::musa_gdn_skip_wo_q8 accepts n in [1, 31],
                                    rejects n<=0 / n>=32, keeps all 6 safety guards + MUSA guard.
  R2_STREAMING_FP16_NO_32_FLOATS  : gdn_leap.hip head32_512 / _body / seqs4 / seqs8 all eliminate
                                    32 live f00..f37 floats & decay_save/update8_dotq_from_f,
                                    streaming 4x uint4 s0..s3 via raw_fp16_dot8_decay +
                                    raw_fp16_update8_dotq with 0 local arrays (0 B LMEM).
  R3_HELPER_0ULP_ARITH_CONTRACT   : raw_fp16_dot8_decay & raw_fp16_update8_dotq preserve exact
                                    per-element __half2float * dc, fmaf ordering, and _rn FP16 pack.
  R4_SEQS8_SCALAR_CARRIERS        : SeqBatch8 & SeqConvBatch8 pure-scalar carriers (no arrays),
                                    bijective 0..7 accessors, zero-init pack_seq*_8 (unused=0/null).
  R5_CONV_SEQS8_KERNEL            : leap_q4_conv_norm_gates_seqs8_kernel (__launch_bounds__(kHeadDim),
                                    SeqConvBatch8+SeqBatch8, 0 LMEM arrays, seq >= seqs8.n guard).
  R6_GDN_STATE_SEQS8_KERNEL       : leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<WRITE_Q8>
                                    (__launch_bounds__(512), SeqBatch8, 0 LMEM, s >= seqs8.n guard,
                                    compile-time WRITE_Q8 pruning, streaming R2 body).
  R7_STEP_SEQS_FUSED_DISPATCH     : leap_q4_gdn_raw_fp16_step_seqs_fused 3-tier dispatch:
                                    seqs.n <= 4 -> seqs4, 5..8 -> seqs8 (incl. n==8!),
                                    n > 8 -> preserved 32-slot fallback (both WRITE_Q8 branches),
                                    split_mode > 0 preserved.
  R8_MUSA_GUARD_ISOLATION         : All MUSA-only Wave M10-A2 additions guarded by __MUSA_BUILD__.

Pure Python stdlib (runnable directly, via unittest, or pytest).
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_QWEN4_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"
GDN_LEAP_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"


# =============================================================================
# 1. C++ / HIP Parsing & Structural Inspection Helpers (Comment/String-Safe)
# =============================================================================

def strip_cpp_comments(src: str, *, blank_strings: bool = False) -> str:
    """Strip // and /* */ comments while preserving newlines & character offsets."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif ch in ('"', "'"):
            q = ch
            out.append(" " if blank_strings else ch)
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  " if blank_strings else src[i : i + 2])
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else (" " if blank_strings else src[i]))
                    i += 1
            if i < n:
                out.append(" " if blank_strings else src[i])
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_matching_brace(src: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_block_by_pattern(clean: str, pattern: str) -> Optional[Tuple[str, str, int]]:
    """Return (header, body, match_start) for first definition matching pattern."""
    for m in re.finditer(pattern, clean, re.MULTILINE):
        start = m.start()
        # Walk backwards to line start / template prefix
        hdr_start = clean.rfind("\n", 0, start) + 1
        prev_line_end = hdr_start - 1
        if prev_line_end > 0:
            prev_line_start = clean.rfind("\n", 0, prev_line_end) + 1
            prev_line = clean[prev_line_start:prev_line_end].strip()
            if prev_line.startswith("template") or prev_line.startswith("__global__") or prev_line.startswith("__device__"):
                hdr_start = prev_line_start
        # Find opening '{' after parameter list (skip forward decl ending in ';')
        p = m.end()
        paren = 0
        brace_pos = -1
        is_decl = False
        while p < len(clean):
            c = clean[p]
            if c == "(":
                paren += 1
            elif c == ")":
                paren = max(0, paren - 1)
            elif paren == 0:
                if c == "{":
                    brace_pos = p
                    break
                if c == ";":
                    is_decl = True
                    break
            p += 1
        if is_decl or brace_pos < 0:
            continue
        end_pos = find_matching_brace(clean, brace_pos)
        if end_pos < 0:
            continue
        return clean[hdr_start:brace_pos], clean[brace_pos : end_pos + 1], start
    return None


def extract_struct_body(clean: str, struct_name: str) -> Optional[Tuple[str, int]]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", clean)
    if not m:
        return None
    brace_pos = m.end() - 1
    end_pos = find_matching_brace(clean, brace_pos)
    if end_pos < 0:
        return None
    return clean[brace_pos : end_pos + 1], m.start()


def is_inside_musa_guard(raw_src: str, pos: int) -> bool:
    """Track #if / #ifdef / #elif / #else / #endif stack up to pos to verify __MUSA_BUILD__ guard."""
    stack: List[Tuple[bool, bool]] = []  # (is_musa_cond, active_musa)
    for m in re.finditer(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", raw_src[:pos], re.MULTILINE):
        kw = m.group(1)
        expr = m.group(2).strip()
        if kw in ("if", "ifdef", "ifndef"):
            has_musa = "__MUSA_BUILD__" in expr
            if kw == "ifndef":
                is_pos_musa = False
            elif kw == "ifdef":
                is_pos_musa = has_musa
            else:
                is_pos_musa = has_musa and not bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr))
            stack.append((has_musa, is_pos_musa))
        elif kw == "elif":
            if stack:
                has_musa = "__MUSA_BUILD__" in expr
                is_pos_musa = has_musa and not bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr))
                stack[-1] = (has_musa, is_pos_musa)
        elif kw == "else":
            if stack:
                was_musa, was_pos = stack[-1]
                stack[-1] = (was_musa, (not was_pos) if was_musa else False)
        elif kw == "endif":
            if stack:
                stack.pop()
    return any(active for _, active in stack)


def find_non_shared_local_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local array declarations inside device/kernel bodies (LMEM risk)."""
    hits: List[str] = []
    # Match declarations like `float buf[32]`, `int idx[8]`, `uint4 s[4]`, `float* ptrs[8]`
    decl_re = re.compile(
        r"(?<!\w)(?:const\s+)?(?:__shared__\s+)?(?:unsigned\s+|signed\s+)?"
        r"(?:float|double|int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|"
        r"half|__half|__half2|uint4|float4|float2|size_t|std::size_t)"
        r"(?:\s*\*+)?\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    for m in decl_re.finditer(body):
        full = m.group(0)
        line_start = body.rfind("\n", 0, m.start()) + 1
        prefix = body[line_start : m.start()]
        if "__shared__" in full or "__shared__" in prefix or "__constant__" in prefix or "static" in prefix:
            continue
        if "typedef" in prefix or "using" in prefix:
            continue
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


def find_struct_array_fields(struct_body: str) -> List[str]:
    hits: List[str] = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]", struct_body):
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


# =============================================================================
# 2. Pure-Python Bit-Exact IEEE-754 float32 + binary16 (FP16) & FMA Oracle
# =============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    """Bit-exact IEEE-754 binary32 fused multiply-add (single rounding).
    Since float32 has 24-bit significand, a*b is EXACT in 53-bit IEEE-754 float64!
    Only when adding c in float64 could double-rounding happen; use exact Rational
    via math.fma (Python 3.13+) or fractions.Fraction fallback for 100% bit-exactness.
    """
    a32, b32, c32 = f32(a), f32(b), f32(c)
    if math.isnan(a32) or math.isnan(b32) or math.isnan(c32):
        return float("nan")
    if math.isinf(a32) or math.isinf(b32) or math.isinf(c32):
        return f32(a32 * b32 + c32)
    if hasattr(math, "fma"):
        # Double-precision fma is exact on product, but single-precision rounding can differ at exact midpoints.
        pass
    from fractions import Fraction
    exact = Fraction(a32) * Fraction(b32) + Fraction(c32)
    if exact == 0:
        # Preserve IEEE signed zero: (-0) + (-0) = -0, else +0
        pa = math.copysign(1.0, a32) * math.copysign(1.0, b32)
        if pa < 0 and math.copysign(1.0, c32) < 0 and (a32 == 0.0 or b32 == 0.0) and c32 == 0.0:
            return -0.0
        return 0.0
    neg = exact < 0
    val = -exact if neg else exact
    # Round val (positive Fraction) to IEEE-754 binary32 round-to-nearest-even
    # Find floor(log2(val))
    num, den = val.numerator, val.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    if e > 127:
        return f32_from_bits(0xFF800000 if neg else 0x7F800000)
    if e < -126:
        # Subnormal: quantum is 2^-149
        shift = 149
        scaled_num = num << shift
        q, rem = divmod(scaled_num, den)
        twice_rem = rem << 1
        if twice_rem > den or (twice_rem == den and (q & 1)):
            q += 1
        if q >= (1 << 23):
            bits = (1 << 23)  # smallest normal
        else:
            bits = q
        if neg:
            bits |= 0x80000000
        return f32_from_bits(bits)
    # Normal: 24-bit significand at scale 2^(23 - e)
    shift = 23 - e
    if shift >= 0:
        scaled_num = num << shift
        scaled_den = den
    else:
        scaled_num = num
        scaled_den = den << (-shift)
    q, rem = divmod(scaled_num, scaled_den)
    twice_rem = rem << 1
    if twice_rem > scaled_den or (twice_rem == scaled_den and (q & 1)):
        q += 1
        if q == (1 << 24):
            q >>= 1
            e += 1
            if e > 127:
                return f32_from_bits(0xFF800000 if neg else 0x7F800000)
    bits = ((e + 127) << 23) | (q & 0x7FFFFF)
    if neg:
        bits |= 0x80000000
    return f32_from_bits(bits)


def fp16_bits_to_f32(h: int) -> float:
    """Bit-exact IEEE-754 binary16 -> binary32 (__half2float)."""
    return f32(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def f32_to_fp16_bits_rn(x: float) -> int:
    """Bit-exact IEEE-754 binary32 -> binary16 round-to-nearest-even (__float2half_rn / __floats2half2_rn)."""
    x32 = f32(x)
    if math.isnan(x32):
        return 0x7E00
    if math.isinf(x32):
        return 0xFC00 if math.copysign(1.0, x32) < 0 else 0x7C00
    if abs(x32) >= 65520.0:  # half-way to 65536 overflows to Inf in RN
        return 0xFC00 if math.copysign(1.0, x32) < 0 else 0x7C00
    return struct.unpack("<H", struct.pack("<e", x32))[0]


def f32_to_fp16_bits_rz(x: float) -> int:
    """Adversarial non-RN rounding: round-toward-zero (truncation) to binary16."""
    u = f32_bits(x)
    sign = (u >> 16) & 0x8000
    exp = ((u >> 23) & 0xFF) - 127
    mant = u & 0x7FFFFF
    if exp == 128:
        return sign | (0x7E00 if mant else 0x7C00)
    if exp > 15:
        return sign | 0x7BFF  # RZ clamps finite overflow to max normal
    if exp < -14:
        if exp < -24:
            return sign
        full_m = (1 << 23) | mant
        shift = (-14 - exp) + 13
        return sign | (full_m >> shift)
    return sign | ((exp + 15) << 10) | (mant >> 13)


def ref_gdn_step_save_from_f(
    s_u16: Sequence[int], dc: float, delta: float, k8: Sequence[float], q8: Sequence[float], o_in: float
) -> Tuple[int, int, Tuple[int, ...]]:
    """Reference Wave M5-B1: raw_fp16_dot8_decay_save + raw_fp16_update8_dotq_from_f."""
    dc32 = f32(dc)
    dl32 = f32(delta)
    f = [f32_mul(fp16_bits_to_f32(h), dc32) for h in s_u16]
    p = f32_mul(f[0], k8[0])
    for i in range(1, 8):
        p = f32_fma(f[i], k8[i], p)
    o = f32(o_in)
    out_h: List[int] = []
    for i in range(8):
        ni = f32_fma(dl32, k8[i], f[i])
        o = f32_fma(ni, q8[i], o)
        out_h.append(f32_to_fp16_bits_rn(ni))
    return f32_bits(p), f32_bits(o), tuple(out_h)


def streaming_gdn_step(
    s_u16: Sequence[int],
    dc: float,
    delta: float,
    k8: Sequence[float],
    q8: Sequence[float],
    o_in: float,
    *,
    factor_dc_out: bool = False,
    drop_fma: bool = False,
    rz_pack: bool = False,
    drop_dc_in_update: bool = False,
) -> Tuple[int, int, Tuple[int, ...]]:
    """Streaming Wave M10-A2: raw_fp16_dot8_decay + raw_fp16_update8_dotq (plus 4 adversarial bug toggles)."""
    dc32 = f32(dc)
    dl32 = f32(delta)
    # Pass 1: dot8_decay
    if factor_dc_out:
        raw = [fp16_bits_to_f32(h) for h in s_u16]
        p = f32_mul(raw[0], k8[0])
        for i in range(1, 8):
            p = f32_fma(raw[i], k8[i], p)
        p = f32_mul(p, dc32)
    else:
        f = [f32_mul(fp16_bits_to_f32(h), dc32) for h in s_u16]
        p = f32_mul(f[0], k8[0])
        for i in range(1, 8):
            p = f32_fma(f[i], k8[i], p)
    # Pass 2: update8_dotq (re-unpacks from uint4 s_u16 without keeping f0..f7 across pred)
    o = f32(o_in)
    out_h: List[int] = []
    for i in range(8):
        base = fp16_bits_to_f32(s_u16[i]) if drop_dc_in_update else f32_mul(fp16_bits_to_f32(s_u16[i]), dc32)
        if drop_fma:
            ni = f32_add(f32_mul(dl32, k8[i]), base)
        else:
            ni = f32_fma(dl32, k8[i], base)
        o = f32_fma(ni, q8[i], o)
        out_h.append(f32_to_fp16_bits_rz(ni) if rz_pack else f32_to_fp16_bits_rn(ni))
    return f32_bits(p), f32_bits(o), tuple(out_h)


# =============================================================================
# 3. Structural Contract Auditors (R1..R8) — Reusable by Live & Meta-QA Tests
# =============================================================================

def audit_r1_skip_wo_q8_n31(seams_src: str) -> List[str]:
    v: List[str] = []
    clean = strip_cpp_comments(seams_src)
    fn = extract_block_by_pattern(clean, r"\bbool\s+musa_gdn_skip_wo_q8\s*\(")
    if fn is None:
        return ["R1_MISSING_FN: musa_gdn_skip_wo_q8 not found in seams_qwen4.cpp"]
    _, body, pos = fn

    if not is_inside_musa_guard(seams_src, pos):
        v.append("R8_MUSA_GUARD: musa_gdn_skip_wo_q8 must be inside #if defined(__MUSA_BUILD__)")

    # Env toggle HERD_MUSA_GDN_SKIP_WO_Q8 (default ON, =0 disables)
    if not re.search(r'getenv\s*\(\s*"HERD_MUSA_GDN_SKIP_WO_Q8"\s*\)', body):
        v.append('R1_ENV_GUARD: missing getenv("HERD_MUSA_GDN_SKIP_WO_Q8")')
    elif not re.search(r"'0'", body):
        v.append("R1_ENV_GUARD: HERD_MUSA_GDN_SKIP_WO_Q8 must disable on '0'")

    # Bounds check: MUST accept n in [1, 31], MUST reject n <= 0 and n >= 32, MUST NOT cap at n > 4
    if re.search(r"\bn\s*>\s*4\b|\bn\s*>=\s*5\b|\bn\s*<=\s*4\b", body):
        v.append("R1_STALE_N4_CAP: musa_gdn_skip_wo_q8 still caps n at 4 instead of 31")
    if re.search(r"\bn\s*>\s*32\b|\bn\s*>=\s*33\b", body):
        v.append("R1_OVER_N32_CAP: musa_gdn_skip_wo_q8 allows n==32 (violates grouped-moe n < 32 contract!)")
    has_lo = bool(re.search(r"\bn\s*<\s*1\b|\bn\s*<=\s*0\b", body))
    has_hi = bool(re.search(r"\bn\s*>\s*31\b|\bn\s*>=\s*32\b", body))
    if not (has_lo and has_hi):
        v.append("R1_N31_BOUNDS: musa_gdn_skip_wo_q8 must guard both lower (n<1/n<=0) and upper (n>31/n>=32)")

    # Preserve all remaining safety guards
    if not re.search(r"!\s*e\b", body):
        v.append("R1_NULL_E: missing !e null guard")
    if not re.search(r"b\.wo\.p\b", body):
        v.append("R1_WO_PTR: missing b.wo.p null guard")
    if not re.search(r"b\.wo\.n_in\s*!=\s*4096\b", body):
        v.append("R1_WO_NIN: missing b.wo.n_in != 4096 guard")
    if not re.search(r"b\.wo\.n_out\s*<\s*1024\b", body):
        v.append("R1_WO_NOUT: missing b.wo.n_out < 1024 guard")
    if not re.search(r"e->gated_\b", body) or not re.search(r"&\s*15u?\s*\)\s*!=\s*0u?", body):
        v.append("R1_GATED_ALIGN16: missing e->gated_ 16-byte alignment guard (& 15u != 0u)")
    if not re.search(r"\bherd_imma_has_u4_dense\b", body) or not re.search(
        r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_has_u4_dense"\s*\)', body
    ):
        v.append("R1_WEAK_PROBE: missing weak symbol + dlsym fallback for herd_imma_has_u4_dense")

    return v


def audit_r2_r3_streaming_fp16(gdn_src: str) -> List[str]:
    v: List[str] = []
    clean = strip_cpp_comments(gdn_src)

    # R3: Verify streaming helpers preserve 0-ULP arithmetic contract
    dot_fn = extract_block_by_pattern(clean, r"\bfloat\s+raw_fp16_dot8_decay\s*\(")
    if dot_fn is None:
        v.append("R3_MISSING_DOT8: raw_fp16_dot8_decay helper missing")
    else:
        _, dot_body, _ = dot_fn
        # Must multiply by dc per-element (8 times), NOT factor dc outside the dot loop
        dc_muls = len(re.findall(r"\*\s*dc\b", dot_body))
        if dc_muls < 8:
            v.append(
                f"R3_DOT8_DC_ORDER: raw_fp16_dot8_decay must apply `* dc` per-element (8x) before dot "
                f"for 0-ULP parity (found {dc_muls}; factoring dc out breaks subnormal/rounding parity!)"
            )
        fma_cnt = len(re.findall(r"\bfmaf\s*\(", dot_body))
        if fma_cnt < 7:
            v.append(f"R3_DOT8_FMAF: raw_fp16_dot8_decay must preserve 7 sequential fmaf() (found {fma_cnt})")

    upd_fn = extract_block_by_pattern(clean, r"\buint4\s+raw_fp16_update8_dotq\s*\(")
    if upd_fn is None:
        v.append("R3_MISSING_UPD8: raw_fp16_update8_dotq helper missing")
    else:
        _, upd_body, _ = upd_fn
        dc_muls = len(re.findall(r"\*\s*dc\b", upd_body))
        if dc_muls < 8:
            v.append(f"R3_UPD8_DC_ORDER: raw_fp16_update8_dotq must multiply all 8 elements by `* dc` (found {dc_muls})")
        fma_cnt = len(re.findall(r"\bfmaf\s*\(", upd_body))
        if fma_cnt < 16:
            v.append(f"R3_UPD8_FMAF: raw_fp16_update8_dotq must use 16 fmaf() (8 update + 8 dotq, found {fma_cnt})")
        # Must use round-to-nearest-even FP16 conversion (either 8x __float2half_rn or 4x __floats2half2_rn)
        rn_scalar = len(re.findall(r"\b__float2half_rn\s*\(", upd_body))
        rn_vec = len(re.findall(r"\b__floats2half2_rn\s*\(", upd_body))
        if rn_scalar < 8 and rn_vec < 4:
            v.append(
                f"R3_UPD8_RN_PACK: raw_fp16_update8_dotq must pack via 8x __float2half_rn or 4x __floats2half2_rn "
                f"(found scalar={rn_scalar}, vec={rn_vec}; non-RN rounding breaks 0-ULP!)"
            )
        if re.search(r"\b__float2half_(?:rz|ru|rd)\b", upd_body):
            v.append("R3_UPD8_NON_RN: forbidden non-RN FP16 conversion (__float2half_rz/ru/rd)")

    # R2: Audit BOTH standalone head32_512_musa_kernel AND shared _body (used by seqs4 & seqs8)
    body_fn = extract_block_by_pattern(clean, r"\bvoid\s+leap_q4_gdn_raw_fp16_head32_512_musa_body\s*\(")
    body_text = body_fn[1] if body_fn else ""

    targets = [
        ("leap_q4_gdn_raw_fp16_head32_512_musa_kernel", r"\bleap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*\("),
        ("leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", r"\bleap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*\("),
        ("leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", r"\bleap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*\("),
    ]
    for kname, kpat in targets:
        kfn = extract_block_by_pattern(clean, kpat)
        if kfn is None:
            v.append(f"R2_MISSING_KERNEL({kname}): kernel not found")
            continue
        _, kbody, _ = kfn
        eff = kbody
        if "leap_q4_gdn_raw_fp16_head32_512_musa_body" in kbody and body_text:
            eff = kbody + "\n" + body_text

        # Must NOT retain decay_save / update8_dotq_from_f or 32 live f00..f37 scalar floats
        if re.search(r"\braw_fp16_dot8_decay_save\b", eff):
            v.append(f"R2_STALE_DECAY_SAVE({kname}): still calls raw_fp16_dot8_decay_save (32 live floats VGPR bloat!)")
        if re.search(r"\braw_fp16_update8_dotq_from_f\b", eff):
            v.append(f"R2_STALE_UPDATE_FROM_F({kname}): still calls raw_fp16_update8_dotq_from_f")

        live_f_vars = set(re.findall(r"\bf[0-3][0-7]\b", eff))
        if len(live_f_vars) >= 8:
            v.append(f"R2_32_LIVE_FLOATS({kname}): still declares/uses {len(live_f_vars)} live scalar floats (f00..f37)")

        # Must call streaming raw_fp16_dot8_decay (4x for s0..s3) and raw_fp16_update8_dotq (4x for s0..s3)
        dot_calls = re.findall(r"\braw_fp16_dot8_decay\s*\([^)]*\)", eff)
        upd_calls = re.findall(r"\braw_fp16_update8_dotq\s*\([^)]*\)", eff)
        if len(dot_calls) < 4:
            v.append(f"R2_MISSING_STREAM_DOT({kname}): expected >=4 streaming raw_fp16_dot8_decay(s0..s3) calls, got {len(dot_calls)}")
        if len(upd_calls) < 4:
            v.append(f"R2_MISSING_STREAM_UPD({kname}): expected >=4 streaming raw_fp16_update8_dotq(s0..s3) calls, got {len(upd_calls)}")
        for si in range(4):
            if not re.search(rf"\braw_fp16_dot8_decay\s*\(\s*s{si}\s*,\s*dc\b", eff):
                v.append(f"R2_STREAM_DOT_ARG({kname}): missing raw_fp16_dot8_decay(s{si}, dc, ...)")
            if not re.search(rf"\bs{si}\s*=\s*raw_fp16_update8_dotq\s*\(\s*s{si}\s*,\s*dc\s*,\s*delta\b", eff):
                v.append(f"R2_STREAM_UPD_ARG({kname}): missing s{si} = raw_fp16_update8_dotq(s{si}, dc, delta, ...)")

        # Strictly 0 non-__shared__ local stack arrays (0 B/thread LMEM)
        bad_arr = find_non_shared_local_arrays(eff)
        if bad_arr:
            v.append(f"R2_LMEM_LOCAL_ARRAY({kname}): forbidden non-__shared__ local array(s) {bad_arr}")

    return v


def audit_r4_to_r8_seqs8_and_dispatch(gdn_src: str) -> List[str]:
    v: List[str] = []
    clean = strip_cpp_comments(gdn_src)

    # R4a: SeqBatch8 & SeqConvBatch8 pure scalar carriers inside __MUSA_BUILD__
    sb8 = extract_struct_body(clean, "SeqBatch8")
    if sb8 is None:
        v.append("R4_MISSING_SEQBATCH8: struct SeqBatch8 not found")
    else:
        sb8_body, sb8_pos = sb8
        if not is_inside_musa_guard(gdn_src, sb8_pos):
            v.append("R8_MUSA_GUARD: struct SeqBatch8 must be inside #if defined(__MUSA_BUILD__)")
        arrs = find_struct_array_fields(sb8_body)
        if arrs:
            v.append(f"R4_SEQBATCH8_ARRAY_FORBIDDEN: SeqBatch8 must use pure scalar fields (found {arrs})")
        for prefix in ("first", "rows", "state", "snap"):
            missing = [f"{prefix}{k}" for k in range(8) if not re.search(rf"\b{prefix}{k}\b", sb8_body)]
            if missing:
                v.append(f"R4_SEQBATCH8_FIELDS: SeqBatch8 missing scalar fields {missing}")
        if not re.search(r"\bint\s+n\s*=\s*0\s*;", sb8_body):
            v.append("R4_SEQBATCH8_INIT: SeqBatch8 must zero-init `int n = 0;`")

    scb8 = extract_struct_body(clean, "SeqConvBatch8")
    if scb8 is None:
        v.append("R4_MISSING_SEQCONVBATCH8: struct SeqConvBatch8 not found")
    else:
        scb8_body, scb8_pos = scb8
        if not is_inside_musa_guard(gdn_src, scb8_pos):
            v.append("R8_MUSA_GUARD: struct SeqConvBatch8 must be inside #if defined(__MUSA_BUILD__)")
        arrs = find_struct_array_fields(scb8_body)
        if arrs:
            v.append(f"R4_SEQCONVBATCH8_ARRAY_FORBIDDEN: SeqConvBatch8 must use pure scalar fields (found {arrs})")
        for prefix in ("past", "snap"):
            missing = [f"{prefix}{k}" for k in range(8) if not re.search(rf"\b{prefix}{k}\b", scb8_body)]
            if missing:
                v.append(f"R4_SEQCONVBATCH8_FIELDS: SeqConvBatch8 missing scalar fields {missing}")

    # R4b: Bijective 8-slot accessors (0..7 -> field0..field7, catches copy-paste slot aliasing!)
    accessor_specs = [
        ("seq8_first", "first"),
        ("seq8_rows", "rows"),
        ("seq8_state", "state"),
        ("seq8_snap", "snap"),
        ("conv8_past", "past"),
        ("conv8_snap", "snap"),
    ]
    for fn_name, field in accessor_specs:
        afn = extract_block_by_pattern(clean, rf"\b{fn_name}\s*\(")
        if afn is None:
            v.append(f"R4_MISSING_ACCESSOR({fn_name}): 8-slot scalar accessor `{fn_name}` missing")
            continue
        _, abody, apos = afn
        if not is_inside_musa_guard(gdn_src, apos):
            v.append(f"R8_MUSA_GUARD: `{fn_name}` must be inside #if defined(__MUSA_BUILD__)")
        # Verify every slot 0..6 is explicitly mapped to field0..field6 and default/case 7 maps to field7
        for k in range(7):
            pat_switch = rf"case\s+{k}\s*:\s*return\s+\w+\.{field}{k}\s*;"
            pat_if = rf"\b[a-zA-Z_]\w*\s*==\s*{k}\b[^;]*\b\w+\.{field}{k}\b"
            if not (re.search(pat_switch, abody) or re.search(pat_if, abody)):
                v.append(f"R4_ACCESSOR_SLOT_MAP({fn_name}): slot {k} does not map strictly to `.{field}{k}`")
        pat_7 = rf"(?:case\s+7|default)\s*:\s*return\s+\w+\.{field}7\s*;"
        pat_7_tern = rf":\s*\w+\.{field}7\s*;"
        if not (re.search(pat_7, abody) or re.search(pat_7_tern, abody)):
            v.append(f"R4_ACCESSOR_SLOT7({fn_name}): default/slot 7 does not map strictly to `.{field}7`")

    # R4c: pack_seq_batch8 & pack_seq_conv_batch8 zero-init + exact slot 0..7 guarded copy
    pb8 = extract_block_by_pattern(clean, r"\bSeqBatch8\s+pack_seq_batch8\s*\(")
    if pb8 is None:
        v.append("R4_MISSING_PACK8: pack_seq_batch8 missing")
    else:
        _, pbody, ppos = pb8
        if not is_inside_musa_guard(gdn_src, ppos):
            v.append("R8_MUSA_GUARD: pack_seq_batch8 must be inside #if defined(__MUSA_BUILD__)")
        if not re.search(r"\bSeqBatch8\s+(\w+)\s*\{\s*\}\s*;", pbody):
            v.append("R4_PACK8_ZERO_INIT: pack_seq_batch8 must value-init `SeqBatch8 out{};` so unused slots are 0/nullptr")
        for k in range(8):
            if not re.search(rf"\bif\s*\(\s*\w+\.n\s*>\s*{k}\s*\)", pbody):
                v.append(f"R4_PACK8_GUARD({k}): pack_seq_batch8 missing `if (s.n > {k})` guard")
            for field in ("first", "rows", "state", "snap"):
                if not re.search(rf"\.{field}{k}\s*=\s*\w+\.{field}\s*\[\s*{k}\s*\]", pbody):
                    v.append(f"R4_PACK8_COPY({field}{k}): missing exact `.{field}{k} = s.{field}[{k}]` copy")

    pcb8 = extract_block_by_pattern(clean, r"\bSeqConvBatch8\s+pack_seq_conv_batch8\s*\(")
    if pcb8 is None:
        v.append("R4_MISSING_PACKCONV8: pack_seq_conv_batch8 missing")
    else:
        _, pcbody, pcpos = pcb8
        if not is_inside_musa_guard(gdn_src, pcpos):
            v.append("R8_MUSA_GUARD: pack_seq_conv_batch8 must be inside #if defined(__MUSA_BUILD__)")
        if not re.search(r"\bSeqConvBatch8\s+(\w+)\s*\{\s*\}\s*;", pcbody):
            v.append("R4_PACKCONV8_ZERO_INIT: pack_seq_conv_batch8 must value-init `SeqConvBatch8 out{};`")
        for k in range(8):
            if not re.search(rf"\bif\s*\(\s*\w+\s*>\s*{k}\s*\)", pcbody):
                v.append(f"R4_PACKCONV8_GUARD({k}): pack_seq_conv_batch8 missing `if (n > {k})` guard")
            for field in ("past", "snap"):
                if not re.search(rf"\.{field}{k}\s*=\s*\w+\.{field}\s*\[\s*{k}\s*\]", pcbody):
                    v.append(f"R4_PACKCONV8_COPY({field}{k}): missing exact `.{field}{k} = c.{field}[{k}]` copy")

    # R5: leap_q4_conv_norm_gates_seqs8_kernel
    c8 = extract_block_by_pattern(clean, r"\bleap_q4_conv_norm_gates_seqs8_kernel\s*\(")
    if c8 is None:
        v.append("R5_MISSING_CONV_SEQS8: leap_q4_conv_norm_gates_seqs8_kernel not found")
    else:
        chdr, cbody, cpos = c8
        if not is_inside_musa_guard(gdn_src, cpos):
            v.append("R8_MUSA_GUARD: leap_q4_conv_norm_gates_seqs8_kernel must be inside #if defined(__MUSA_BUILD__)")
        if not re.search(r"__launch_bounds__\s*\(\s*(?:kHeadDim|128)\b", chdr):
            v.append("R5_CONV_SEQS8_LB: missing __launch_bounds__(kHeadDim)")
        if "SeqConvBatch8" not in chdr or "SeqBatch8" not in chdr:
            v.append("R5_CONV_SEQS8_PARAMS: must take SeqConvBatch8 and SeqBatch8")
        if re.search(r"\bSeqBatch\b(?!8)|\bSeqConvBatch\b(?!8)", chdr):
            v.append("R5_CONV_SEQS8_32SLOT_LEAK: must NOT take 32-slot SeqBatch/SeqConvBatch!")
        if not re.search(r"\bif\s*\(\s*\w+\s*>=\s*\w+\.n\s*\)\s*return\s*;", cbody):
            v.append("R5_CONV_SEQS8_BOUNDS: missing `if (seq >= seqs8.n) return;` guard")
        if "leap_q4_conv_norm_gates_seq_body" not in cbody:
            v.append("R5_CONV_SEQS8_BODY: must delegate to leap_q4_conv_norm_gates_seq_body")
        for req_acc in ("conv8_past", "conv8_snap", "seq8_first", "seq8_rows"):
            if req_acc not in cbody:
                v.append(f"R5_CONV_SEQS8_ACCESSOR: missing `{req_acc}` call in conv_seqs8_kernel")
        if re.search(r"\b(?:conv4_|seq4_)\w+", cbody):
            v.append("R5_CONV_SEQS8_SEQ4_LEAK: conv_seqs8_kernel accidentally calls conv4_*/seq4_* accessor!")
        bad_arr = find_non_shared_local_arrays(cbody)
        if bad_arr:
            v.append(f"R5_CONV_SEQS8_LMEM: local stack array(s) {bad_arr} forbidden")

    # R6: leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<WRITE_Q8>
    g8 = extract_block_by_pattern(clean, r"\bleap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*\(")
    if g8 is None:
        v.append("R6_MISSING_GDN_SEQS8: leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel not found")
    else:
        ghdr, gbody, gpos = g8
        if not is_inside_musa_guard(gdn_src, gpos):
            v.append("R8_MUSA_GUARD: leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel must be inside #if defined(__MUSA_BUILD__)")
        if not re.search(r"template\s*<\s*bool\s+WRITE_Q8\b", ghdr):
            v.append("R6_GDN_SEQS8_TPL: must be templated on `template <bool WRITE_Q8>`")
        if not re.search(r"__launch_bounds__\s*\(\s*512\b", ghdr):
            v.append("R6_GDN_SEQS8_LB: missing __launch_bounds__(512)")
        if "SeqBatch8" not in ghdr:
            v.append("R6_GDN_SEQS8_PARAM: must take SeqBatch8")
        if re.search(r"\bSeqBatch\b(?!8)", ghdr):
            v.append("R6_GDN_SEQS8_32SLOT_LEAK: must NOT take 32-slot SeqBatch!")
        if not re.search(r"\bif\s*\(\s*\w+\s*>=\s*\w+\.n\s*\)\s*return\s*;", gbody):
            v.append("R6_GDN_SEQS8_BOUNDS: missing `if (s >= seqs8.n) return;` guard")
        if not re.search(r"if\s+constexpr\s*\(\s*WRITE_Q8\s*\)", gbody):
            v.append("R6_GDN_SEQS8_WRITE_Q8_PRUNE: missing `if constexpr (WRITE_Q8)` compile-time pruning")
        if re.search(r"\bseq4_\w+", gbody):
            v.append("R6_GDN_SEQS8_SEQ4_LEAK: gdn_seqs8_musa_kernel accidentally calls seq4_* accessor!")
        if not re.search(r"\bseq8_(?:first|rows|state|snap)\b", gbody):
            v.append("R6_GDN_SEQS8_ACCESSOR: gdn_seqs8_musa_kernel missing seq8_* scalar accessor calls")
        bad_arr = find_non_shared_local_arrays(gbody)
        if bad_arr:
            v.append(f"R6_GDN_SEQS8_LMEM: local stack array(s) {bad_arr} forbidden")

    # R7: leap_q4_gdn_raw_fp16_step_seqs_fused 3-tier dispatch (<=4 / <=8 / >8 fallback)
    disp = extract_block_by_pattern(clean, r"\bvoid\s+leap_q4_gdn_raw_fp16_step_seqs_fused\s*\(")
    if disp is None:
        v.append("R7_MISSING_DISPATCH: leap_q4_gdn_raw_fp16_step_seqs_fused not found")
    else:
        _, dbody, _ = disp
        # Off-by-one check: must include n==4 in seqs4 AND n==8 in seqs8!
        if re.search(r"\bseqs\.n\s*<\s*8\b", dbody) and not re.search(r"\bseqs\.n\s*<=\s*8\b|\bseqs\.n\s*<\s*9\b", dbody):
            v.append("R7_OFF_BY_ONE_N8: `seqs.n < 8` excludes B=8 (seqs.n == 8)! Must be `seqs.n <= 8`!")
        if not re.search(r"\bseqs\.n\s*<=\s*4\b|\bseqs\.n\s*<\s*5\b", dbody):
            v.append("R7_TIER1_N4: missing `seqs.n <= 4` tier for seqs4")
        if not re.search(r"\bseqs\.n\s*<=\s*8\b|\bseqs\.n\s*<\s*9\b", dbody):
            v.append("R7_TIER2_N8: missing `seqs.n <= 8` tier for seqs8")
        if "pack_seq_batch8" not in dbody or "pack_seq_conv_batch8" not in dbody:
            v.append("R7_PACK8_CALL: step_seqs_fused must call pack_seq_batch8 and pack_seq_conv_batch8")
        if "leap_q4_conv_norm_gates_seqs4_kernel" not in dbody:
            v.append("R7_CONV_SEQS4: missing leap_q4_conv_norm_gates_seqs4_kernel launch")
        if "leap_q4_conv_norm_gates_seqs8_kernel" not in dbody:
            v.append("R7_CONV_SEQS8: missing leap_q4_conv_norm_gates_seqs8_kernel launch")
        if not re.search(r"leap_q4_conv_norm_gates_seqs_kernel\s*<\s*false\s*>", dbody):
            v.append("R7_CONV_FALLBACK_32: missing 32-slot leap_q4_conv_norm_gates_seqs_kernel<false> fallback for n > 8")
        if not re.search(r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*<\s*true\s*>", dbody) or not re.search(
            r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*<\s*false\s*>", dbody
        ):
            v.append("R7_STATE_SEQS4_Q8: missing <true>/<false> WRITE_Q8 dispatch for seqs4_musa_kernel")
        if not re.search(r"leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*<\s*true\s*>", dbody) or not re.search(
            r"leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*<\s*false\s*>", dbody
        ):
            v.append("R7_STATE_SEQS8_Q8: missing <true>/<false> WRITE_Q8 dispatch for seqs8_musa_kernel")
        if not re.search(r"leap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<\s*true\s*,\s*false\s*,\s*true\s*>", dbody) or not re.search(
            r"leap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<\s*true\s*,\s*false\s*,\s*false\s*>", dbody
        ):
            v.append("R7_STATE_FALLBACK_32: missing 32-slot fallback <true,false,true/false> for n > 8")
        if "split_mode > 0" not in dbody or "leap_q4_gdn_fp16_splitv_musa_kernel" not in dbody:
            v.append("R7_SPLIT_MODE_PRESERVED: split_mode > 0 splitv dispatch must be preserved")

    return v


def audit_all(seams_src: str, gdn_src: str) -> List[str]:
    return (
        audit_r1_skip_wo_q8_n31(seams_src)
        + audit_r2_r3_streaming_fp16(gdn_src)
        + audit_r4_to_r8_seqs8_and_dispatch(gdn_src)
    )


# =============================================================================
# 4. Algorithm-G Behavioral Oracles (CCT Tables)
# =============================================================================

def sim_musa_gdn_skip_wo_q8(
    env: Optional[str],
    has_e: bool,
    n: int,
    wo_p: bool,
    n_in: int,
    n_out: int,
    gated_addr: int,
    weak_sym: bool,
    dlsym_sym: bool,
    has_u4_ret: bool,
    *,
    max_n: int = 31,
) -> bool:
    env_on = not (env is not None and len(env) > 0 and env[0] == "0")
    if not env_on or not has_e or n < 1 or n > max_n:
        return False
    if not wo_p or n_in != 4096 or n_out < 1024:
        return False
    if gated_addr == 0 or (gated_addr & 15) != 0:
        return False
    probe_available = weak_sym or dlsym_sym
    return probe_available and has_u4_ret


@dataclass(frozen=True)
class SeqSlot:
    first: int
    rows: int
    state: Optional[int]
    snap: Optional[int]
    past: Optional[int]
    conv_snap: Optional[int]


def sim_pack_and_dispatch_seqs(
    slots_32: Sequence[SeqSlot], n: int, split_mode: int, has_out_q8: bool, *, n8_lt_bug: bool = False
) -> Tuple[str, str, Tuple[Optional[int], ...], Tuple[int, ...]]:
    """Simulate pack_seq_batch8 + leap_q4_gdn_raw_fp16_step_seqs_fused 3-tier routing."""
    use4 = n <= 4
    use8 = (not use4) and (n < 8 if n8_lt_bug else n <= 8)
    conv_k = "conv_seqs4" if use4 else ("conv_seqs8" if use8 else "conv_seqs32")
    q8_tag = "Q8_T" if has_out_q8 else "Q8_F"
    if split_mode > 0:
        state_k = f"splitv_{q8_tag}"
    elif use4:
        state_k = f"gdn_seqs4_{q8_tag}"
    elif use8:
        state_k = f"gdn_seqs8_{q8_tag}"
    else:
        state_k = f"gdn_seqs32_{q8_tag}"

    # Verify unused slots zero-init for SeqBatch8
    packed_states: List[Optional[int]] = [None] * 8
    packed_firsts: List[int] = [0] * 8
    if use8:
        for k in range(8):
            if n > k:
                packed_states[k] = slots_32[k].state
                packed_firsts[k] = slots_32[k].first
    elif use4:
        for k in range(4):
            if n > k:
                packed_states[k] = slots_32[k].state
                packed_firsts[k] = slots_32[k].first
    return conv_k, state_k, tuple(packed_states), tuple(packed_firsts)


# =============================================================================
# 5. Meta-QA Synthetic Goldens (2 Distinct Legal Styles -> 0% False Positive)
# =============================================================================

GOLDEN_A_SEAMS = """
#if defined(__MUSA_BUILD__)
bool musa_gdn_skip_wo_q8(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8");
        return !(v && v[0] == '0');
    }();
    if (!env_on || !e || n < 1 || n > 31) return false;
    if (!b.wo.p || b.wo.n_in != 4096 || b.wo.n_out < 1024) return false;
    if (!e->gated_ || (reinterpret_cast<std::uintptr_t>(e->gated_) & 15u) != 0u) return false;
    using HasU4DenseFn = bool (*)(const void*) noexcept;
    static const HasU4DenseFn has_u4_dense = []() noexcept -> HasU4DenseFn {
        if (&herd_imma_has_u4_dense != nullptr) return &herd_imma_has_u4_dense;
        return reinterpret_cast<HasU4DenseFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));
    }();
    return has_u4_dense != nullptr && has_u4_dense(b.wo.p);
}
#endif
"""

GOLDEN_B_SEAMS = """
#if defined(__MUSA_BUILD__)
bool musa_gdn_skip_wo_q8(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8");
        return !v || v[0] != '0';
    }();
    if (!enabled || !e || n <= 0 || n >= 32) return false;
    if (!b.wo.p || b.wo.n_in != 4096 || b.wo.n_out < 1024) return false;
    if (!e->gated_ || (reinterpret_cast<std::uintptr_t>(e->gated_) & 15) != 0) return false;
    auto fn = (&herd_imma_has_u4_dense) ? &herd_imma_has_u4_dense
              : reinterpret_cast<bool(*)(const void*) noexcept>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_dense"));
    return fn && fn(b.wo.p);
}
#endif
"""

GOLDEN_A_GDN = """
#if defined(__MUSA_BUILD__)
struct SeqBatch8 {
    int n = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0, first4 = 0, first5 = 0, first6 = 0, first7 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0, rows4 = 0, rows5 = 0, rows6 = 0, rows7 = 0;
    float* state0 = nullptr; float* state1 = nullptr; float* state2 = nullptr; float* state3 = nullptr;
    float* state4 = nullptr; float* state5 = nullptr; float* state6 = nullptr; float* state7 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
    float* snap4 = nullptr; float* snap5 = nullptr; float* snap6 = nullptr; float* snap7 = nullptr;
};
struct SeqConvBatch8 {
    float* past0 = nullptr; float* past1 = nullptr; float* past2 = nullptr; float* past3 = nullptr;
    float* past4 = nullptr; float* past5 = nullptr; float* past6 = nullptr; float* past7 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
    float* snap4 = nullptr; float* snap5 = nullptr; float* snap6 = nullptr; float* snap7 = nullptr;
};
__device__ __forceinline__ int seq8_first(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.first0; case 1: return b.first1; case 2: return b.first2; case 3: return b.first3;
        case 4: return b.first4; case 5: return b.first5; case 6: return b.first6; default: return b.first7;
    }
}
__device__ __forceinline__ int seq8_rows(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.rows0; case 1: return b.rows1; case 2: return b.rows2; case 3: return b.rows3;
        case 4: return b.rows4; case 5: return b.rows5; case 6: return b.rows6; default: return b.rows7;
    }
}
__device__ __forceinline__ float* seq8_state(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.state0; case 1: return b.state1; case 2: return b.state2; case 3: return b.state3;
        case 4: return b.state4; case 5: return b.state5; case 6: return b.state6; default: return b.state7;
    }
}
__device__ __forceinline__ float* seq8_snap(const SeqBatch8& b, int s) {
    switch (s) {
        case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; case 3: return b.snap3;
        case 4: return b.snap4; case 5: return b.snap5; case 6: return b.snap6; default: return b.snap7;
    }
}
__device__ __forceinline__ float* conv8_past(const SeqConvBatch8& b, int s) {
    switch (s) {
        case 0: return b.past0; case 1: return b.past1; case 2: return b.past2; case 3: return b.past3;
        case 4: return b.past4; case 5: return b.past5; case 6: return b.past6; default: return b.past7;
    }
}
__device__ __forceinline__ float* conv8_snap(const SeqConvBatch8& b, int s) {
    switch (s) {
        case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; case 3: return b.snap3;
        case 4: return b.snap4; case 5: return b.snap5; case 6: return b.snap6; default: return b.snap7;
    }
}
inline SeqBatch8 pack_seq_batch8(const SeqBatch& s) noexcept {
    SeqBatch8 out{};
    out.n = s.n;
    if (s.n > 0) { out.first0 = s.first[0]; out.rows0 = s.rows[0]; out.state0 = s.state[0]; out.snap0 = s.snap[0]; }
    if (s.n > 1) { out.first1 = s.first[1]; out.rows1 = s.rows[1]; out.state1 = s.state[1]; out.snap1 = s.snap[1]; }
    if (s.n > 2) { out.first2 = s.first[2]; out.rows2 = s.rows[2]; out.state2 = s.state[2]; out.snap2 = s.snap[2]; }
    if (s.n > 3) { out.first3 = s.first[3]; out.rows3 = s.rows[3]; out.state3 = s.state[3]; out.snap3 = s.snap[3]; }
    if (s.n > 4) { out.first4 = s.first[4]; out.rows4 = s.rows[4]; out.state4 = s.state[4]; out.snap4 = s.snap[4]; }
    if (s.n > 5) { out.first5 = s.first[5]; out.rows5 = s.rows[5]; out.state5 = s.state[5]; out.snap5 = s.snap[5]; }
    if (s.n > 6) { out.first6 = s.first[6]; out.rows6 = s.rows[6]; out.state6 = s.state[6]; out.snap6 = s.snap[6]; }
    if (s.n > 7) { out.first7 = s.first[7]; out.rows7 = s.rows[7]; out.state7 = s.state[7]; out.snap7 = s.snap[7]; }
    return out;
}
inline SeqConvBatch8 pack_seq_conv_batch8(const SeqConvBatch& c, int n) noexcept {
    SeqConvBatch8 out{};
    if (n > 0) { out.past0 = c.past[0]; out.snap0 = c.snap[0]; }
    if (n > 1) { out.past1 = c.past[1]; out.snap1 = c.snap[1]; }
    if (n > 2) { out.past2 = c.past[2]; out.snap2 = c.snap[2]; }
    if (n > 3) { out.past3 = c.past[3]; out.snap3 = c.snap[3]; }
    if (n > 4) { out.past4 = c.past[4]; out.snap4 = c.snap[4]; }
    if (n > 5) { out.past5 = c.past[5]; out.snap5 = c.snap[5]; }
    if (n > 6) { out.past6 = c.past[6]; out.snap6 = c.snap[6]; }
    if (n > 7) { out.past7 = c.past[7]; out.snap7 = c.snap[7]; }
    return out;
}
__device__ __forceinline__ float raw_fp16_dot8_decay(uint4 w, float dc, const float* __restrict__ k8) {
    const float f0 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu))) * dc;
    const float f1 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x >> 16))) * dc;
    const float f2 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y & 0xffffu))) * dc;
    const float f3 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y >> 16))) * dc;
    const float f4 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z & 0xffffu))) * dc;
    const float f5 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z >> 16))) * dc;
    const float f6 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w & 0xffffu))) * dc;
    const float f7 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16))) * dc;
    float p = f0 * k8[0];
    p = fmaf(f1, k8[1], p); p = fmaf(f2, k8[2], p); p = fmaf(f3, k8[3], p);
    p = fmaf(f4, k8[4], p); p = fmaf(f5, k8[5], p); p = fmaf(f6, k8[6], p); p = fmaf(f7, k8[7], p);
    return p;
}
__device__ __forceinline__ uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta,
                                                       const float* __restrict__ k8,
                                                       const float* __restrict__ q8,
                                                       float& o_acc) {
    const float n0 = fmaf(delta, k8[0], __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu))) * dc);
    const float n1 = fmaf(delta, k8[1], __half2float(__ushort_as_half(static_cast<unsigned short>(w.x >> 16))) * dc);
    const float n2 = fmaf(delta, k8[2], __half2float(__ushort_as_half(static_cast<unsigned short>(w.y & 0xffffu))) * dc);
    const float n3 = fmaf(delta, k8[3], __half2float(__ushort_as_half(static_cast<unsigned short>(w.y >> 16))) * dc);
    const float n4 = fmaf(delta, k8[4], __half2float(__ushort_as_half(static_cast<unsigned short>(w.z & 0xffffu))) * dc);
    const float n5 = fmaf(delta, k8[5], __half2float(__ushort_as_half(static_cast<unsigned short>(w.z >> 16))) * dc);
    const float n6 = fmaf(delta, k8[6], __half2float(__ushort_as_half(static_cast<unsigned short>(w.w & 0xffffu))) * dc);
    const float n7 = fmaf(delta, k8[7], __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16))) * dc);
    o_acc = fmaf(n0, q8[0], o_acc); o_acc = fmaf(n1, q8[1], o_acc);
    o_acc = fmaf(n2, q8[2], o_acc); o_acc = fmaf(n3, q8[3], o_acc);
    o_acc = fmaf(n4, q8[4], o_acc); o_acc = fmaf(n5, q8[5], o_acc);
    o_acc = fmaf(n6, q8[6], o_acc); o_acc = fmaf(n7, q8[7], o_acc);
    uint4 out_w;
    out_w.x = __half_as_ushort(__float2half_rn(n0)) | (__half_as_ushort(__float2half_rn(n1)) << 16);
    out_w.y = __half_as_ushort(__float2half_rn(n2)) | (__half_as_ushort(__float2half_rn(n3)) << 16);
    out_w.z = __half_as_ushort(__float2half_rn(n4)) | (__half_as_ushort(__float2half_rn(n5)) << 16);
    out_w.w = __half_as_ushort(__float2half_rn(n6)) | (__half_as_ushort(__float2half_rn(n7)) << 16);
    return out_w;
}
template <bool INLINE_L2_QK, bool WRITE_Q8>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(int rows) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    for (int t = 0; t < rows; ++t) {
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0)
                   + raw_fp16_dot8_decay(s1, dc, s_k + k_off1)
                   + raw_fp16_dot8_decay(s2, dc, s_k + k_off2)
                   + raw_fp16_dot8_decay(s3, dc, s_k + k_off3);
        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off1, s_q + k_off1, o);
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off2, s_q + k_off2, o);
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off3, s_q + k_off3, o);
    }
}
template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(int rows) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    for (int t = 0; t < rows; ++t) {
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0)
                   + raw_fp16_dot8_decay(s1, dc, s_k + k_off1)
                   + raw_fp16_dot8_decay(s2, dc, s_k + k_off2)
                   + raw_fp16_dot8_decay(s3, dc, s_k + k_off3);
        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off1, s_q + k_off1, o);
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off2, s_q + k_off2, o);
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off3, s_q + k_off3, o);
    }
}
template <bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(SeqBatch4 seqs4) {
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) { q8_p = out_q8; }
    leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8>(seq4_rows(seqs4, s));
}
template <bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(SeqBatch8 seqs8) {
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) { q8_p = out_q8; }
    leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8>(seq8_rows(seqs8, s));
}
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs8_kernel(
    const SeqConvBatch8 conv8, const SeqBatch8 seqs8) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs8.n) return;
    leap_q4_conv_norm_gates_seq_body<false>(conv8_past(conv8, seq), conv8_snap(conv8, seq),
        seq8_first(seqs8, seq), seq8_rows(seqs8, seq));
}
void leap_q4_gdn_raw_fp16_step_seqs_fused(SeqBatch seqs, SeqConvBatch conv_batch, int split_mode, void* out_q8) {
    const bool use_seqs4 = (seqs.n <= 4);
    const bool use_seqs8 = (!use_seqs4 && seqs.n <= 8);
    const SeqBatch4 seqs4 = use_seqs4 ? pack_seq_batch4(seqs) : SeqBatch4{};
    const SeqBatch8 seqs8 = use_seqs8 ? pack_seq_batch8(seqs) : SeqBatch8{};
    if (use_seqs4) {
        leap_q4_conv_norm_gates_seqs4_kernel<<<conv_grid, kHeadDim, 0, st>>>(pack_seq_conv_batch4(conv_batch, seqs.n), seqs4);
    } else if (use_seqs8) {
        leap_q4_conv_norm_gates_seqs8_kernel<<<conv_grid, kHeadDim, 0, st>>>(pack_seq_conv_batch8(conv_batch, seqs.n), seqs8);
    } else {
        leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(conv_batch, seqs);
    }
    if (split_mode > 0) {
        leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, true, true><<<seq_grid, 512, 0, st>>>();
    } else if (use_seqs4) {
        if (out_q8 != nullptr) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(seqs4);
        else leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(seqs4);
    } else if (use_seqs8) {
        if (out_q8 != nullptr) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(seqs8);
        else leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(seqs8);
    } else {
        if (out_q8 != nullptr) leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(0);
        else leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(0);
    }
}
#endif
"""

# Golden Style B: delegates head32_512_musa_kernel to _body, uses __floats2half2_rn + ternary accessors
GOLDEN_B_GDN = GOLDEN_A_GDN.replace(
    """    out_w.x = __half_as_ushort(__float2half_rn(n0)) | (__half_as_ushort(__float2half_rn(n1)) << 16);
    out_w.y = __half_as_ushort(__float2half_rn(n2)) | (__half_as_ushort(__float2half_rn(n3)) << 16);
    out_w.z = __half_as_ushort(__float2half_rn(n4)) | (__half_as_ushort(__float2half_rn(n5)) << 16);
    out_w.w = __half_as_ushort(__float2half_rn(n6)) | (__half_as_ushort(__float2half_rn(n7)) << 16);""",
    """    const __half2 h01 = __floats2half2_rn(n0, n1);
    const __half2 h23 = __floats2half2_rn(n2, n3);
    const __half2 h45 = __floats2half2_rn(n4, n5);
    const __half2 h67 = __floats2half2_rn(n6, n7);
    out_w.x = *reinterpret_cast<const unsigned int*>(&h01);
    out_w.y = *reinterpret_cast<const unsigned int*>(&h23);
    out_w.z = *reinterpret_cast<const unsigned int*>(&h45);
    out_w.w = *reinterpret_cast<const unsigned int*>(&h67);""",
).replace(
    """template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(int rows) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    for (int t = 0; t < rows; ++t) {
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0)
                   + raw_fp16_dot8_decay(s1, dc, s_k + k_off1)
                   + raw_fp16_dot8_decay(s2, dc, s_k + k_off2)
                   + raw_fp16_dot8_decay(s3, dc, s_k + k_off3);
        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off1, s_q + k_off1, o);
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off2, s_q + k_off2, o);
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off3, s_q + k_off3, o);
    }
}""",
    """template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(int rows) {
    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8>(rows);
}""",
)


# =============================================================================
# 6. Test Suite
# =============================================================================

class TestWaveM10A2GdnVgpr64SkipQ8Seqs8(unittest.TestCase):
    # ------------------------------------------------------------------
    # Oracle 1: CCT Table for musa_gdn_skip_wo_q8 (R1, 16 feasible rows)
    # ------------------------------------------------------------------
    def test_01_oracle_cct_musa_gdn_skip_wo_q8(self) -> None:
        # (label, env, has_e, n, wo_p, n_in, n_out, gated_addr, weak, dlsym, ret, exp_n31, exp_legacy_n4)
        rows = [
            ("W01_n1_default_on",       None, True,   1, True, 4096, 2048, 0x1000, True,  False, True,  True,  True),
            ("W02_n4_boundary",         None, True,   4, True, 4096, 2048, 0x1000, True,  False, True,  True,  True),
            ("W03_n5_unlocks_b8_min",   None, True,   5, True, 4096, 2048, 0x1000, True,  False, True,  True,  False),
            ("W04_n8_b8_packed_mtp",    None, True,   8, True, 4096, 2048, 0x1000, True,  False, True,  True,  False),
            ("W05_n16_mid_batch",       None, True,  16, True, 4096, 2048, 0x1000, True,  False, True,  True,  False),
            ("W06_n31_max_valid",       None, True,  31, True, 4096, 2048, 0x1000, True,  False, True,  True,  False),
            ("W07_n32_prefill_reject",  None, True,  32, True, 4096, 2048, 0x1000, True,  False, True,  False, False),
            ("W08_n0_degenerate",       None, True,   0, True, 4096, 2048, 0x1000, True,  False, True,  False, False),
            ("W09_neg_n_degenerate",    None, True,  -1, True, 4096, 2048, 0x1000, True,  False, True,  False, False),
            ("W10_env_zero_disables",    "0", True,   8, True, 4096, 2048, 0x1000, True,  False, True,  False, False),
            ("W11_null_engine",         None, False,  8, True, 4096, 2048, 0x1000, True,  False, True,  False, False),
            ("W12_wrong_nin_2048",      None, True,   8, True, 2048, 2048, 0x1000, True,  False, True,  False, False),
            ("W13_small_nout_512",      None, True,   8, True, 4096,  512, 0x1000, True,  False, True,  False, False),
            ("W14_unaligned_gated_4B",  None, True,   8, True, 4096, 2048, 0x1004, True,  False, True,  False, False),
            ("W15_dlsym_fallback_ok",   None, True,   8, True, 4096, 2048, 0x1000, False, True,  True,  True,  False),
            ("W16_non_u4_fail_closed",  None, True,   8, True, 4096, 2048, 0x1000, True,  True,  False, False, False),
            ("W17_no_symbol_fail_clos", None, True,   8, True, 4096, 2048, 0x1000, False, False, True,  False, False),
        ]
        n31_wins = 0
        for label, env, has_e, n, wo_p, n_in, n_out, gaddr, wk, dl, ret, exp31, exp4 in rows:
            got31 = sim_musa_gdn_skip_wo_q8(env, has_e, n, wo_p, n_in, n_out, gaddr, wk, dl, ret, max_n=31)
            got4 = sim_musa_gdn_skip_wo_q8(env, has_e, n, wo_p, n_in, n_out, gaddr, wk, dl, ret, max_n=4)
            self.assertEqual(got31, exp31, f"{label}: n<=31 mismatch")
            self.assertEqual(got4, exp4, f"{label}: legacy n<=4 witness mismatch")
            if got31 and not got4:
                n31_wins += 1
        # Must prove legacy n<=4 mis-rejected 5 distinct valid witnesses (n=5,8,16,31 + dlsym@n=8)
        self.assertEqual(n31_wins, 5)

    # ------------------------------------------------------------------
    # Oracle 2: Bit-Exact IEEE-754 float32 + binary16 0-ULP Proof (R2/R3)
    # ------------------------------------------------------------------
    def test_02_oracle_ieee754_0ulp_streaming_vs_saved_and_adversarial_falsifiers(self) -> None:
        # 10 adversarial test vectors targeting subnormal, underflow, overflow, ties-to-even, FMA cancellation
        cases: List[Tuple[str, Tuple[int, ...], float, float, Tuple[float, ...], Tuple[float, ...], float]] = [
            (
                "V01_all_zero",
                (0x0000,) * 8, 0.9, 0.1,
                (0.0,) * 8, (0.0,) * 8, 0.0,
            ),
            (
                "V02_fp16_min_subnormal_and_tiny_dc_underflow",
                (0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400, 0x3C00, 0xBC00),
                2.0 ** -120,  # forces h * dc underflow to 0 for subnormals, exposing factor-dc-out bug!
                -0.125,
                (1e20, -1e20, 1e18, -1e18, 0.5, -0.5, 1.0, -1.0),
                (0.25, -0.25, 0.75, -0.75, 1.5, -1.5, 0.125, -0.125),
                0.0,
            ),
            (
                "V03_fp16_max_normal_and_large_dc",
                (0x7BFF, 0xFBFF, 0x7800, 0xF800, 0x5640, 0xD640, 0x3C01, 0xBC01),
                1.0e20,
                -1.0e10,
                (1e-18, -1e-18, 2e-18, -2e-18, 0.01, -0.01, 0.3, -0.3),
                (1e-22, -1e-22, 1e-21, -1e-21, 0.5, -0.5, 0.2, -0.2),
                1.0,
            ),
            (
                "V04_ties_to_even_halfway_fp16",
                (0x3C00, 0x3C01, 0x3C02, 0x3C03, 0xBC00, 0xBC01, 0x0400, 0x0401),
                1.0,
                2.0 ** -11,  # exact FP16 half-way ULP for [1.0, 2.0) -> RN vs RZ diverges!
                (1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 2.0 ** -14, 2.0 ** -14),
                (0.3, -0.7, 0.11, -0.19, 0.5, -0.25, 0.9, -0.4),
                -0.125,
            ),
            (
                "V05_catastrophic_cancellation_fma_vs_mul_add",
                (0x3C01, 0x3C03, 0x3C05, 0x3C07, 0xBC01, 0xBC03, 0xBC05, 0xBC07),
                f32(1.0 + 2.0 ** -23),
                f32(-(1.0 + 2.0 ** -22)),
                tuple(f32(fp16_bits_to_f32(h) * (1.0 - 2.0 ** -23)) for h in (0x3C01, 0x3C03, 0x3C05, 0x3C07, 0xBC01, 0xBC03, 0xBC05, 0xBC07)),
                (1.3, -2.7, 0.6, -1.9, 3.1, -0.8, 0.4, -2.2),
                0.75,
            ),
            (
                "V06_multi_step_neg_delta_decay",
                (0x4200, 0xC100, 0x3800, 0xB400, 0x4500, 0xC400, 0x2E00, 0xAE00),
                f32(0.8731231),
                f32(-0.4198765),
                (0.13, -0.27, 0.41, -0.53, 0.67, -0.79, 0.83, -0.97),
                (-0.11, 0.23, -0.37, 0.47, -0.59, 0.71, -0.89, 0.91),
                f32(0.31415927),
            ),
        ]

        # 1. Faithful streaming implementation MUST match reference 0-ULP bit-for-bit on ALL vectors + 4-step rollout
        for name, s_h, dc, dl, k8, q8, o0 in cases:
            cur_ref = s_h
            cur_str = s_h
            for step in range(4):
                dc_s = f32(dc if step == 0 else (0.9375 if step % 2 else 0.625))
                dl_s = f32(dl if step == 0 else (-0.17 * (step + 1)))
                p_ref, o_ref, cur_ref = ref_gdn_step_save_from_f(cur_ref, dc_s, dl_s, k8, q8, o0)
                p_str, o_str, cur_str = streaming_gdn_step(cur_str, dc_s, dl_s, k8, q8, o0)
                self.assertEqual(p_str, p_ref, f"{name}[step={step}] pred bit mismatch!")
                self.assertEqual(o_str, o_ref, f"{name}[step={step}] o bit mismatch!")
                self.assertEqual(cur_str, cur_ref, f"{name}[step={step}] state FP16 bits mismatch!")

        # 2. Prove our adversarial vectors actually falsify all 4 classic DevOps arithmetic shortcuts!
        def any_divergence(**bug_kw: bool) -> bool:
            for _, s_h, dc, dl, k8, q8, o0 in cases:
                r = ref_gdn_step_save_from_f(s_h, dc, dl, k8, q8, o0)
                b = streaming_gdn_step(s_h, dc, dl, k8, q8, o0, **bug_kw)
                if r != b:
                    return True
            return False

        self.assertTrue(any_divergence(factor_dc_out=True), "Oracle failed to falsify factor_dc_out shortcut!")
        self.assertTrue(any_divergence(drop_fma=True), "Oracle failed to falsify drop_fma shortcut!")
        self.assertTrue(any_divergence(rz_pack=True), "Oracle failed to falsify non-RN RZ pack shortcut!")
        self.assertTrue(any_divergence(drop_dc_in_update=True), "Oracle failed to falsify missing dc in update8_dotq!")

    # ------------------------------------------------------------------
    # Oracle 3: CCT Table for SeqBatch8 Pack & 3-Tier Dispatch (R4/R7)
    # ------------------------------------------------------------------
    def test_03_oracle_cct_seqs8_pack_and_dispatch(self) -> None:
        # Fill 32-slot buffer with poisoned sentinels in every slot to catch unused-slot leakage
        poisoned_32 = [
            SeqSlot(first=100 + i, rows=(i % 2) + 1, state=0x10000 + i, snap=0x20000 + i, past=0x30000 + i, conv_snap=0x40000 + i)
            for i in range(32)
        ]
        # (label, n, split_mode, has_q8, exp_conv, exp_state)
        table = [
            ("D01_n1_q8F",       1, 0, False, "conv_seqs4",  "gdn_seqs4_Q8_F"),
            ("D02_n4_q8T",       4, 0, True,  "conv_seqs4",  "gdn_seqs4_Q8_T"),
            ("D03_n5_tier2_q8F", 5, 0, False, "conv_seqs8",  "gdn_seqs8_Q8_F"),
            ("D04_n6_tier2_q8T", 6, 0, True,  "conv_seqs8",  "gdn_seqs8_Q8_T"),
            ("D05_n7_tier2_q8F", 7, 0, False, "conv_seqs8",  "gdn_seqs8_Q8_F"),
            ("D06_n8_b8_exact",  8, 0, False, "conv_seqs8",  "gdn_seqs8_Q8_F"),
            ("D07_n8_b8_q8T",    8, 0, True,  "conv_seqs8",  "gdn_seqs8_Q8_T"),
            ("D08_n9_fallback",  9, 0, False, "conv_seqs32", "gdn_seqs32_Q8_F"),
            ("D09_n16_fb_q8T",  16, 0, True,  "conv_seqs32", "gdn_seqs32_Q8_T"),
            ("D10_n8_split1",    8, 1, False, "conv_seqs8",  "splitv_Q8_F"),
            ("D11_n4_split1",    4, 1, True,  "conv_seqs4",  "splitv_Q8_T"),
            ("D12_n9_split1",    9, 1, True,  "conv_seqs32", "splitv_Q8_T"),
        ]
        for label, n, sp, q8, exp_c, exp_s in table:
            ck, sk, p_states, p_firsts = sim_pack_and_dispatch_seqs(poisoned_32, n, sp, q8)
            self.assertEqual((ck, sk), (exp_c, exp_s), f"{label} dispatch mismatch")
            if n <= 8:
                for k in range(n):
                    self.assertEqual(p_states[k], 0x10000 + k, f"{label} slot {k} state mismatch")
                    self.assertEqual(p_firsts[k], 100 + k, f"{label} slot {k} first mismatch")
                for k in range(n, 8):
                    self.assertIsNone(p_states[k], f"{label} unused slot {k} leaked non-null state!")
                    self.assertEqual(p_firsts[k], 0, f"{label} unused slot {k} leaked non-zero first!")

        # Witness: off-by-one `seqs.n < 8` misroutes B=8 (n==8) into 248-VGPR 32-slot fallback!
        bug_c, bug_s, _, _ = sim_pack_and_dispatch_seqs(poisoned_32, 8, 0, False, n8_lt_bug=True)
        self.assertEqual((bug_c, bug_s), ("conv_seqs32", "gdn_seqs32_Q8_F"))

    # ------------------------------------------------------------------
    # Meta-QA: 0% False Positive on 2 Distinct Legal Golden Styles
    # ------------------------------------------------------------------
    def test_04_meta_qa_goldens_zero_false_positives(self) -> None:
        self.assertEqual(audit_all(GOLDEN_A_SEAMS, GOLDEN_A_GDN), [], "GOLDEN_A triggered false positive!")
        self.assertEqual(audit_all(GOLDEN_B_SEAMS, GOLDEN_B_GDN), [], "GOLDEN_B triggered false positive!")

    # ------------------------------------------------------------------
    # Meta-QA: 26 Targeted Single-Point Adversarial Mutants (100% Kill)
    # ------------------------------------------------------------------
    def test_05_meta_qa_26_mutants_100pct_kill(self) -> None:
        def mut_seams(old: str, new: str) -> Tuple[str, str]:
            self.assertIn(old, GOLDEN_A_SEAMS, f"mutant anchor missing in GOLDEN_A_SEAMS: {old!r}")
            return GOLDEN_A_SEAMS.replace(old, new, 1), GOLDEN_A_GDN

        def mut_gdn(old: str, new: str) -> Tuple[str, str]:
            self.assertIn(old, GOLDEN_A_GDN, f"mutant anchor missing in GOLDEN_A_GDN: {old!r}")
            return GOLDEN_A_SEAMS, GOLDEN_A_GDN.replace(old, new, 1)

        # Build mutant M07/M08 targets explicitly (second occurrence is standalone kernel, first is _body)
        idx_body = GOLDEN_A_GDN.find("float pred = raw_fp16_dot8_decay(s0")
        idx_kern = GOLDEN_A_GDN.find("float pred = raw_fp16_dot8_decay(s0", idx_body + 1)
        self.assertGreater(idx_body, 0)
        self.assertGreater(idx_kern, idx_body)
        stale_block = (
            "float f00, f01, f02, f03, f04, f05, f06, f07;\n"
            "        float pred = raw_fp16_dot8_decay_save(s0, dc, s_k + k_off0, f00, f01, f02, f03, f04, f05, f06, f07);"
        )
        m07_gdn = GOLDEN_A_GDN[:idx_kern] + stale_block + GOLDEN_A_GDN[idx_kern + 55 :]
        m08_gdn = GOLDEN_A_GDN[:idx_body] + stale_block + GOLDEN_A_GDN[idx_body + 55 :]

        gdn_m24 = GOLDEN_A_GDN.replace("#if defined(__MUSA_BUILD__)\n", "", 1)
        gdn_m24 = gdn_m24[: gdn_m24.rfind("#endif")]

        mutants: List[Tuple[str, str, str, str]] = [
            ("M01_stale_n4_cap",          *mut_seams("n > 31", "n > 4"), "R1_STALE_N4_CAP"),
            ("M02_over_n32_cap",          *mut_seams("n > 31", "n > 32"), "R1_OVER_N32_CAP"),
            ("M03_drop_upper_bound",      *mut_seams("|| n > 31", ""), "R1_N31_BOUNDS"),
            ("M04_drop_align16",          *mut_seams("|| (reinterpret_cast<std::uintptr_t>(e->gated_) & 15u) != 0u", ""), "R1_GATED_ALIGN16"),
            ("M05_drop_nin_4096",         *mut_seams("|| b.wo.n_in != 4096", ""), "R1_WO_NIN"),
            ("M06_drop_env_toggle",       *mut_seams('std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8")', "nullptr"), "R1_ENV_GUARD"),
            ("M07_kern_stale_decay_save", GOLDEN_A_SEAMS, m07_gdn, "R2_STALE_DECAY_SAVE(leap_q4_gdn_raw_fp16_head32_512_musa_kernel)"),
            ("M08_body_stale_decay_save", GOLDEN_A_SEAMS, m08_gdn, "R2_STALE_DECAY_SAVE(leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel)"),
            ("M09_seqs8_no_streaming",    *mut_gdn("leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8>(seq8_rows(seqs8, s));", ""), "R2_MISSING_STREAM_DOT(leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel)"),
            ("M10_lmem_local_array",      *mut_gdn("__shared__ float s_q[kHeadDim];\n    __shared__ float s_k[kHeadDim];", "__shared__ float s_q[kHeadDim];\n    __shared__ float s_k[kHeadDim];\n    float tmp[32];"), "R2_LMEM_LOCAL_ARRAY"),
            ("M11_dot8_factor_dc_out",    *mut_gdn("const float f0 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu))) * dc;", "const float f0 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu)));"), "R3_DOT8_DC_ORDER"),
            ("M12_upd8_drop_fmaf",        *mut_gdn("const float n0 = fmaf(delta, k8[0], __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu))) * dc);", "const float n0 = delta * k8[0] + __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu))) * dc;"), "R3_UPD8_FMAF"),
            ("M13_upd8_non_rn_pack",      *mut_gdn("__float2half_rn(n0)", "__float2half_rz(n0)"), "R3_UPD8_RN_PACK"),
            ("M14_upd8_drop_dc",          *mut_gdn("const float n7 = fmaf(delta, k8[7], __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16))) * dc);", "const float n7 = fmaf(delta, k8[7], __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16))));"), "R3_UPD8_DC_ORDER"),
            ("M15_seqbatch8_array",       *mut_gdn("float* state0 = nullptr; float* state1 = nullptr;", "float* state[8] = {};"), "R4_SEQBATCH8_ARRAY_FORBIDDEN"),
            ("M16_seqconv8_array",        *mut_gdn("float* past0 = nullptr; float* past1 = nullptr;", "float* past[8] = {};"), "R4_SEQCONVBATCH8_ARRAY_FORBIDDEN"),
            ("M17_pack8_drop_slot7",      *mut_gdn("if (s.n > 7) { out.first7 = s.first[7]; out.rows7 = s.rows[7]; out.state7 = s.state[7]; out.snap7 = s.snap[7]; }", ""), "R4_PACK8_GUARD(7)"),
            ("M18_pack8_wrong_idx6",      *mut_gdn("out.state6 = s.state[6];", "out.state6 = s.state[5];"), "R4_PACK8_COPY(state6)"),
            ("M19_accessor_alias_slot6",  *mut_gdn("case 6: return b.state6;", "case 6: return b.state5;"), "R4_ACCESSOR_SLOT_MAP(seq8_state)"),
            ("M20_conv8_drop_oob_guard",  *mut_gdn("if (seq >= seqs8.n) return;", ""), "R5_CONV_SEQS8_BOUNDS"),
            ("M21_gdn8_drop_write_q8",    *mut_gdn("if constexpr (WRITE_Q8) { q8_p = out_q8; }\n    leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8>(seq8_rows(seqs8, s));", "q8_p = out_q8;\n    leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8>(seq8_rows(seqs8, s));"), "R6_GDN_SEQS8_WRITE_Q8_PRUNE"),
            ("M22_dispatch_offby1_lt8",   *mut_gdn("const bool use_seqs8 = (!use_seqs4 && seqs.n <= 8);", "const bool use_seqs8 = (!use_seqs4 && seqs.n < 8);"), "R7_OFF_BY_ONE_N8"),
            ("M23_dispatch_drop_32_fb",   *mut_gdn("else leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(0);", ""), "R7_STATE_FALLBACK_32"),
            ("M24_seqbatch8_no_musa_grd", GOLDEN_A_SEAMS, gdn_m24, "R8_MUSA_GUARD"),
            ("M25_conv8_seq4_copypaste",  *mut_gdn("conv8_past(conv8, seq)", "conv4_past(conv8, seq)"), "R5_CONV_SEQS8_SEQ4_LEAK"),
            ("M26_gdn8_seq4_copypaste",   *mut_gdn("seq8_rows(seqs8, s)", "seq4_rows(seqs8, s)"), "R6_GDN_SEQS8_SEQ4_LEAK"),
        ]

        self.assertEqual(len(mutants), 26)
        for name, s_src, g_src, expected_prefix in mutants:
            errs = audit_all(s_src, g_src)
            self.assertTrue(
                any(expected_prefix in e for e in errs),
                f"Mutant {name} survived! Expected substring `{expected_prefix}`, got errs={errs}",
            )

    # ------------------------------------------------------------------
    # Live Repo Audit (TDD RED before Slice 2 DevOps; GREEN after!)
    # ------------------------------------------------------------------
    def test_06_live_repo_contracts(self) -> None:
        seams_src = SEAMS_QWEN4_PATH.read_text(encoding="utf-8")
        gdn_src = GDN_LEAP_PATH.read_text(encoding="utf-8")
        errs = audit_all(seams_src, gdn_src)
        self.assertEqual(
            errs,
            [],
            "Wave M10-A2 live repo contract violations:\n  - " + "\n  - ".join(errs),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
