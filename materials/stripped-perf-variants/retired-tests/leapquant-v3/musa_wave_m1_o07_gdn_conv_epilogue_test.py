#!/usr/bin/env python3
"""Wave M1 Adversarial QA Suite (O-07 / P0-1):
Zero-Barrier, Zero-Atomic, 0-ULP GDN `conv4 + SiLU + past + alpha/beta` Epilogue Fusion
into `imma_mixed2_gdn_conv_gates_r1_kernel` + Inline 4-Warp Shfl L2 Norm in Raw-FP16 GDN.

Audit Targets (read-only):
  - features/grouped-moe/src/imma_repack.hip
      * `imma_mixed2_gdn_conv_gates_r1_kernel` (`193x256T`, U8-first `ba` at `blk==0`,
        `wqkv_gate` at `blk 1..192`)
      * `imma_mixed2_gdn_conv_gates_r1` host launcher & shape/type guards
  - features/grouped-moe/src/seams.cpp
      * `__attribute__((visibility("default"))) extern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(...) noexcept`
      * `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE` opt-out (default ON, `=0` returns `false`)
  - features/leapquant-v3/src/seams_qwen4.cpp
      * Zero cross-module `#include` coupling
      * `__attribute__((weak)) extern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(...) noexcept;`
      * Exact 23-parameter C ABI parity with exporter
      * Strict gating (`raw_fp16 && n == 1 && !mega && split_v == 0 && epilogue_on`) +
        clean fallback to `lin_mixed + leap_q4_gdn_raw_fp16_decode_fused` on `false`/null
  - features/leapquant-v3/src/gdn_leap.hip
      * `leap_q4_gdn_raw_fp16_head32_512_musa_kernel<USE_SEQS, INLINE_L2_QK = false>`
        with balanced 4-warp shfl L2 norm (Q gets `1/sqrt(128)`, K does NOT, V untouched,
        explicit post-L2 `__syncthreads()` before `raw_fp16_dot8_decay`, 0 B/thread LMEM)
      * `leap_q4_gdn_raw_fp16_state_only_r1` launching ONLY `head32_512<false, true>` (0 conv launch)

Ordered Requirements (N = 8, Constrained Combinatorial Testing + Table-Driven Signatures):
  R1  Kernel Contract in `imma_repack.hip` (0-LMEM, 0-barrier, 0-atomic, `__launch_bounds__(256, 4)`,
      U8-first `blk==0` gates + `blk>=1` conv4/past/snap_past/SiLU + `z` passthrough, launcher guards).
  R2  Zero-Coupling Weak C ABI & Safe Fallback across `seams.cpp` and `seams_qwen4.cpp`
      (exact 23-param normalized C ABI match, no cross-module include, opt-out & fallback order).
  R3  Exact Inline L2 Norm & Zero-Conv State-Only Launcher in `gdn_leap.hip`.
  R4  CCT Table-Driven IEEE-754 Float32 0-ULP Bit-Parity Oracle (split vs fused across 16
      constrained subsets covering geometry, softplus `20.0f` boundary, zero Q/K, `-0.0f`,
      `snap_past` masks, and `z` passthrough).
  R5  7 Constructive Adversarial Counterexamples proving lazy shortcuts break parity.
  R6  Closed-Loop Meta-QA Self-Check: faithful synthetic reference passes with 0 FP, and
      12 targeted single-point source mutations are ALL caught with expected tags (0 FN).
"""
from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable


ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
GROUPED_SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
LEAP_SEAMS_QWEN4_CPP = ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"
GDN_LEAP_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

K_HEAD_DIM = 128
ABI_SYMBOL = "herd_imma_gdn_mixed2_conv_gates_r1"

# Exact normalized 23-parameter C ABI contract (types only, canonicalized).
EXPECTED_ABI_PARAM_TYPES: tuple[str, ...] = (
    "const void*",     # 1  wqkv_gate_p
    "float",           # 2  wqkv_scale
    "int",             # 3  wqkv_n_in
    "int",             # 4  wqkv_n_out
    "const void*",     # 5  ba_p
    "float",           # 6  ba_scale
    "int",             # 7  ba_n_in
    "int",             # 8  ba_n_out
    "const float*",    # 9  x
    "float*",          # 10 qkv_gate_out
    "const float*",    # 11 conv_w
    "float*",          # 12 past
    "float*",          # 13 qkv_out
    "const float*",    # 14 dt
    "const float*",    # 15 a
    "float*",          # 16 alpha_out
    "float*",          # 17 beta_out
    "int",             # 18 k_heads
    "int",             # 19 v_heads
    "float*",          # 20 snap_past
    "size_t",          # 21 snap_stride
    "unsigned",        # 22 snaps
    "void*",           # 23 stream
)


# =============================================================================
# Strict IEEE-754 Float32 Primitives (Zero External Dependencies)
# =============================================================================

_PACK_F = struct.Struct("<f").pack
_UNPACK_F = struct.Struct("<f").unpack
_PACK_I = struct.Struct("<I").pack
_UNPACK_I = struct.Struct("<I").unpack


def f32(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    try:
        return _UNPACK_F(_PACK_F(x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_bits(x: float) -> int:
    return _UNPACK_I(_PACK_F(f32(x)))[0]


def bits_to_f32(u: int) -> float:
    return _UNPACK_F(_PACK_I(u & 0xFFFFFFFF))[0]


def _round_fraction_to_f32(val: Fraction, neg_zero_sign: bool = False) -> float:
    if val == 0:
        return -0.0 if neg_zero_sign else 0.0
    neg = val < 0
    if neg:
        val = -val
    num, den = val.numerator, val.denominator
    exp = num.bit_length() - den.bit_length()
    if exp >= 0:
        if num < (den << exp):
            exp -= 1
    else:
        if (num << (-exp)) < den:
            exp -= 1
    if exp > 127:
        return -math.inf if neg else math.inf
    if exp < -149:
        return -0.0 if neg else 0.0
    shift = (23 - exp) if exp >= -126 else 149
    if shift >= 0:
        snum, sden = num << shift, den
    else:
        snum, sden = num, den << (-shift)
    q, r = divmod(snum, sden)
    twice_r = r << 1
    if twice_r > sden or (twice_r == sden and (q & 1)):
        q += 1
    if exp >= -126:
        if q == (1 << 24):
            q >>= 1
            exp += 1
            if exp > 127:
                return -math.inf if neg else math.inf
        bits = ((1 if neg else 0) << 31) | ((exp + 127) << 23) | (q & 0x7FFFFF)
    else:
        if q == (1 << 23):
            bits = ((1 if neg else 0) << 31) | (1 << 23)
        else:
            bits = ((1 if neg else 0) << 31) | (q & 0x7FFFFF)
    return bits_to_f32(bits)


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    a32, b32, c32 = f32(a), f32(b), f32(c)
    if not (math.isfinite(a32) and math.isfinite(b32) and math.isfinite(c32)):
        return f32(a32 * b32 + c32)
    exact = Fraction(a32) * Fraction(b32) + Fraction(c32)
    neg_zero = (
        exact == 0
        and math.copysign(1.0, a32 * b32) < 0.0
        and math.copysign(1.0, c32) < 0.0
    )
    return _round_fraction_to_f32(exact, neg_zero_sign=neg_zero)


def f32_exp(x: float) -> float:
    x32 = f32(x)
    if math.isnan(x32):
        return float("nan")
    if x32 > 89.0:
        return math.inf
    if x32 < -104.0:
        return 0.0
    return f32(math.exp(x32))


def f32_log(x: float) -> float:
    x32 = f32(x)
    if math.isnan(x32) or x32 < 0.0:
        return float("nan")
    if x32 == 0.0:
        return -math.inf
    if math.isinf(x32):
        return math.inf
    return f32(math.log(x32))


def f32_rsqrt(x: float) -> float:
    x32 = f32(x)
    if math.isnan(x32) or x32 < 0.0:
        return float("nan")
    if x32 == 0.0:
        return math.inf
    return f32(1.0 / math.sqrt(x32))


def f32_sigmoid(x: float) -> float:
    return f32(1.0 / f32_add(1.0, f32_exp(f32(-f32(x)))))


def f32_silu(x: float) -> float:
    x32 = f32(x)
    return f32_mul(x32, f32_sigmoid(x32))


def warp_shfl_xor_sum32(vals: list[float]) -> float:
    assert len(vals) == 32
    cur = [f32(v) for v in vals]
    for off in (16, 8, 4, 2, 1):
        cur = [f32_add(cur[i], cur[i ^ off]) for i in range(32)]
    return cur[0]


def balanced_4warp_l2_sum128(vec: list[float]) -> float:
    assert len(vec) == K_HEAD_DIM
    sw = [warp_shfl_xor_sum32([f32_mul(vec[w * 32 + l], vec[w * 32 + l]) for l in range(32)]) for w in range(4)]
    return f32_add(f32_add(sw[0], sw[1]), f32_add(sw[2], sw[3]))


# =============================================================================
# Source Parsing & Guarding Helpers (No Regex Fragility on Braces/Comments)
# =============================================================================

def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def is_inside_musa_guard(src: str, pos: int) -> bool:
    """Walk #if/#ifdef/#elif/#else/#endif stack up to `pos` and check __MUSA_BUILD__."""
    stack: list[tuple[bool, bool]] = []  # (is_musa_cond, active_musa_branch)
    for m in re.finditer(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", src[:pos], flags=re.M):
        kind = m.group(1)
        expr = m.group(2)
        if kind in ("if", "ifdef", "ifndef"):
            has_musa = "__MUSA_BUILD__" in expr
            negated = (kind == "ifndef") or bool(re.search(r"!\s*(?:defined\s*\(\s*)?__MUSA_BUILD__", expr))
            active = has_musa and not negated
            stack.append((has_musa, active))
        elif kind == "elif":
            if stack:
                has_musa = "__MUSA_BUILD__" in expr
                negated = bool(re.search(r"!\s*(?:defined\s*\(\s*)?__MUSA_BUILD__", expr))
                stack[-1] = (has_musa, has_musa and not negated)
        elif kind == "else":
            if stack:
                is_m, was_active = stack[-1]
                stack[-1] = (is_m, False if is_m else was_active)
        elif kind == "endif":
            if stack:
                stack.pop()
    return any(active for _, active in stack)


def extract_brace_block(src: str, open_brace_idx: int) -> str:
    assert src[open_brace_idx] == "{"
    depth = 0
    i = open_brace_idx
    n = len(src)
    in_str = ""
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = ""
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[open_brace_idx : i + 1]
        i += 1
    raise AssertionError("unmatched brace in source")


def find_function_def(clean: str, name: str) -> tuple[str, str, int] | None:
    """Return (header_prefix_and_sig, body_braces, def_start_idx) for a function definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        # Walk balanced parens of parameter list.
        i = m.end() - 1
        depth = 0
        n = len(clean)
        while i < n:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        # Check trailing qualifiers (noexcept, const, attributes) before `{` vs `;`.
        j = i + 1
        while j < n and clean[j] in " \t\r\n":
            j += 1
        tail_m = re.match(r"(?:(?:noexcept|const|override|final|__attribute__\s*\(\([^)]*\)\))\s*)*", clean[j:])
        if tail_m:
            j += tail_m.end()
        if j < n and clean[j] == "{":
            # Grab preceding ~320 chars for template/__global__/__launch_bounds__/attributes.
            hdr_start = max(0, m.start() - 320)
            # Trim to after last `;` or `}` in prefix so we capture only this declaration header.
            prefix = clean[hdr_start : m.start()]
            cut = max(prefix.rfind(";"), prefix.rfind("}"))
            if cut != -1:
                hdr_start += cut + 1
            sig_hdr = clean[hdr_start : j].strip()
            body = extract_brace_block(clean, j)
            return sig_hdr, body, m.start()
    return None


def find_extern_c_sig(clean: str, name: str, require_body: bool) -> tuple[str, int] | None:
    """Find `extern "C" bool <name>(...) noexcept` declaration or definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        i = m.end() - 1
        depth = 0
        n = len(clean)
        while i < n:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        j = i + 1
        while j < n and clean[j] in " \t\r\n":
            j += 1
        tail_m = re.match(
            r"(?:(?:noexcept|__attribute__\s*\(\([^)]*\)\))\s*)*",
            clean[j:],
        )
        tail_end = j + (tail_m.end() if tail_m else 0)
        if tail_end >= n:
            continue
        delim = clean[tail_end]
        if require_body and delim != "{":
            continue
        if (not require_body) and delim != ";":
            continue
        hdr_start = max(0, m.start() - 260)
        prefix = clean[hdr_start : m.start()]
        cut = max(prefix.rfind(";"), prefix.rfind("}"))
        if cut != -1:
            hdr_start += cut + 1
        full_sig = clean[hdr_start:tail_end].strip()
        if 'extern "C"' not in full_sig:
            continue
        return full_sig, m.start()
    return None


def normalize_c_param_type(raw_param: str) -> str:
    """Extract and canonicalize C/C++ parameter type (dropping parameter name & qualifiers)."""
    p = re.sub(r"__restrict__|restrict", " ", raw_param)
    p = re.sub(r"\s+", " ", p).strip()
    if not p:
        return ""
    # Strip trailing default value if any.
    p = re.sub(r"\s*=.*$", "", p).strip()
    # Normalize pointers: `const float * x` -> `const float* x`.
    p = re.sub(r"\s*\*\s*", "* ", p).strip()
    tokens = p.split()
    # Drop trailing identifier name if last token is not a type keyword or pointer.
    type_keywords = {
        "void", "bool", "char", "short", "int", "long", "float", "double",
        "signed", "unsigned", "const", "size_t", "std::size_t", "uint32_t",
        "int32_t", "std::uint32_t", "std::int32_t",
    }
    if len(tokens) >= 2 and not tokens[-1].endswith("*") and tokens[-1] not in type_keywords:
        tokens = tokens[:-1]
    t = " ".join(tokens)
    # Canonicalize equivalent C ABI spellings.
    t = t.replace("std::size_t", "size_t")
    t = re.sub(r"\bunsigned\s+int\b", "unsigned", t)
    t = re.sub(r"\b(void|float|char|int)\s+const\*", r"const \1*", t)
    t = re.sub(r"\s+\*", "*", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_abi_param_types(sig: str, name: str) -> list[str]:
    m = re.search(rf"\b{re.escape(name)}\s*\(", sig)
    if not m:
        return []
    i = m.end() - 1
    depth = 0
    end = -1
    for idx in range(i, len(sig)):
        if sig[idx] == "(":
            depth += 1
        elif sig[idx] == ")":
            depth -= 1
            if depth == 0:
                end = idx
                break
    if end == -1:
        return []
    inner = sig[i + 1 : end].strip()
    if not inner:
        return []
    return [normalize_c_param_type(part) for part in inner.split(",")]


def find_local_arrays(kernel_body: str) -> list[str]:
    """Detect non-__shared__ stack local array declarations inside a kernel body (0-LMEM guard)."""
    offenders: list[str] = []
    # Match statements declaring arrays: `<type> <ident>[<expr>];`
    pat = re.compile(
        r"(?:^|[;{}])\s*([^;{}]*?\b(?:float|double|int|unsigned|uint\d+_t|int\d+_t|__half2?|uint[24]|float[24]|char|short|bool)\b[^;{}]*?\b([A-Za-z_]\w*)\s*\[\s*[^\]\n]+\s*\][^;{}]*;)",
        flags=re.M,
    )
    for m in pat.finditer(kernel_body):
        stmt = m.group(1).strip()
        if "__shared__" in stmt or "static " in stmt or "constexpr " in stmt:
            continue
        # Ignore array indexing expressions like `float x = arr[i];` (has `=` before `[`).
        before_bracket = stmt.split("[", 1)[0]
        if "=" in before_bracket or "return " in before_bracket or "(" in before_bracket:
            continue
        offenders.append(stmt)
    return offenders


# =============================================================================
# R1: `imma_repack.hip` Kernel & Launcher Audit
# =============================================================================

def audit_r1_imma_repack(imma_repack_src: str) -> list[str]:
    errs: list[str] = []
    clean = strip_comments(imma_repack_src)

    kname = "imma_mixed2_gdn_conv_gates_r1_kernel"
    found = find_function_def(clean, kname)
    if found is None:
        return [f"R1-MISSING-KERNEL: `{kname}` not defined in imma_repack.hip"]
    hdr, body, pos = found

    if not is_inside_musa_guard(clean, pos):
        errs.append(f"R1-MUSA-GUARD: `{kname}` must be inside `#if defined(__MUSA_BUILD__)`")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
        errs.append(f"R1-LAUNCH-BOUNDS: `{kname}` must declare `__launch_bounds__(256, 4)`")

    # 0 B/thread LMEM guard
    local_arrs = find_local_arrays(body)
    if local_arrs:
        errs.append(f"R1-LMEM: `{kname}` declares stack local arrays: {local_arrs}")

    # Strict 0-barrier / 0-atomic guard
    forbidden_sync = (
        "__musa_barrier_slc",
        "__threadfence",
        "atomicAdd",
        "atomicExch",
        "atomicCAS",
        "atomicInc",
        "cooperative_groups",
    )
    for tok in forbidden_sync:
        if re.search(rf"\b{tok}\b", body):
            errs.append(f"R1-FORBIDDEN-SYNC: `{kname}` must NOT use `{tok}` (strictly 0-barrier/0-atomic)")

    # Dispatch contract: either legacy 193-CTA U8-first (`blk == 0` + `blk - 1`) or
    # Wave M10-GDN-1 192-CTA piggyback (`b64 < ba_n_out` on `b64 = blockIdx.x`, zero straggler wave!).
    has_legacy_193 = bool(re.search(r"\b(?:blk|blockIdx\.x)\s*==\s*0\b", body))
    has_piggyback_192 = bool(re.search(r"\b(?:b64|blockIdx\.x)\s*<\s*ba_n_out\b", body))
    if not (has_legacy_193 or has_piggyback_192):
        errs.append(f"R1-U8-FIRST-BA: `{kname}` must dispatch `ba` (U8) on `blk == 0` or piggyback `b64 < ba_n_out`")
    if not re.search(r"2048u?\s*\*\s*16384u?", body):
        errs.append(f"R1-BA-U8-DEQUANT: `{kname}` missing exact U8 zero-point bias (`2048u * 16384u`) for `ba`")
    if not re.search(r"2048u?\s*<<\s*10", body):
        errs.append(f"R1-WQKV-U4-DEQUANT: `{kname}` missing exact U4 zero-point bias (`2048u << 10`) for `wqkv_gate`")
    if "beta_out" not in body or "alpha_out" not in body:
        errs.append(f"R1-GATES-OUT: `{kname}` must compute and write both `beta_out` and `alpha_out`")
    # Guard softplus overflow threshold `> 20.0f` and `expf`/`logf` (or `log1pf`)
    if not re.search(r">\s*20\.0f?\b", body):
        errs.append(f"R1-SOFTPLUS-GUARD: `{kname}` missing `g > 20.0f` softplus overflow guard")
    if not re.search(r"\blog(?:1p)?f\s*\(", body) or not re.search(r"\b(?:__)?expf\s*\(", body):
        errs.append(f"R1-GATES-MATH: `{kname}` missing softplus `logf`/`expf` gate math")
    # Ensure alpha branch subtracts `v_heads` when indexing `dt[...]` / `a[...]` / `alpha_out[...]`
    if not re.search(r"-\s*v_heads\b", body):
        errs.append(f"R1-ALPHA-IDX: `{kname}` must subtract `v_heads` when indexing `dt`/`a`/`alpha_out` for `mr >= v_heads`")

    # U4 `wqkv_gate` tile indexing: legacy `blk - 1` or 192-CTA direct `b64 = int(blockIdx.x)`
    if has_legacy_193:
        if not re.search(r"\b(?:blk|blockIdx\.x)\s*-\s*1\b", body):
            errs.append(f"R1-WQKV-BLK-OFFSET: `{kname}` must index `wqkv_gate` tile with `blk - 1` (U8-first)")
    else:
        if not re.search(r"\bb64\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\s*\)?", body):
            errs.append(f"R1-WQKV-BLK-OFFSET: `{kname}` 192-CTA piggyback must index `wqkv_gate` directly via `b64 = int(blockIdx.x)`")

    # Exact deterministic conv4 FMA chain matching `leap_q4_conv_l2_gates_shfl_musa_kernel`
    operand = r"[\w\[\].>-]+"
    fma_pat = re.compile(
        rf"fmaf\s*\(\s*{operand}\s*,\s*{operand}\s*,\s*"
        rf"fmaf\s*\(\s*{operand}\s*,\s*{operand}\s*,\s*"
        rf"fmaf\s*\(\s*{operand}\s*,\s*{operand}\s*,\s*"
        rf"__fmul_rn\s*\(\s*{operand}\s*,\s*{operand}\s*\)\s*\)\s*\)\s*\)"
    )
    if not fma_pat.search(body):
        errs.append(
            f"R1-CONV4-FMA: `{kname}` must preserve exact deterministic conv4 FMA chain "
            "`fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))))`"
        )

    # Past update + snap_past guard when `(snaps & 1u)` + SiLU -> `qkv_out[mr]`
    if "past" not in body or "qkv_out" not in body:
        errs.append(f"R1-CONV-STATE: `{kname}` must update `past` and write `qkv_out`")
    if not re.search(r"\bsnap_past\b", body) or not re.search(r"\bsnaps\s*&\s*1u?\b", body):
        errs.append(f"R1-SNAP-PAST: `{kname}` must guard `snap_past` write with `(snaps & 1u)`")

    # Critical `z` gate passthrough for `mr >= conv_dim` -> `qkv_gate_out[mr]`
    if not re.search(r"\bqkv_gate_out\s*\[\s*\w+\s*\]\s*=", body):
        errs.append(f"R1-Z-PASSTHROUGH: `{kname}` must write `qkv_gate_out[mr] = v` for `mr >= conv_dim` (`z` gate)")
    if not re.search(r"\bconv_dim\b", body):
        errs.append(f"R1-CONV-DIM-SPLIT: `{kname}` must split `mr < conv_dim` (conv4+SiLU) vs `mr >= conv_dim` (`z` write)")

    # Host launcher checks
    lname = "imma_mixed2_gdn_conv_gates_r1"
    lfound = find_function_def(clean, lname)
    if lfound is None:
        errs.append(f"R1-MISSING-LAUNCHER: host launcher `{lname}` not defined in imma_repack.hip")
    else:
        _, lbody, lpos = lfound
        if not is_inside_musa_guard(clean, lpos):
            errs.append(f"R1-LAUNCHER-MUSA-GUARD: `{lname}` must be inside `#if defined(__MUSA_BUILD__)`")
        if kname not in lbody:
            errs.append(f"R1-LAUNCHER-CALL: `{lname}` does not launch `{kname}`")
        # Verify mandatory shape & type guards in launcher
        required_guards = [
            (r"\b2048\b", "R1-GUARD-NIN2048", "n_in == 2048 guard"),
            (r"\bis_u3\b", "R1-GUARD-NO-U3", "reject U3 weights"),
            (r"\bis_u4\b", "R1-GUARD-U4-U8", "require wqkv U4 and ba U8"),
            (r"\bv_heads\s*>\s*32\b|\bv_heads\s*<=\s*32\b", "R1-GUARD-VHEADS32", "v_heads <= 32 guard (fits single 64-row ba tile)"),
            (r"2\s*\*\s*v_heads|v_heads\s*\*\s*2", "R1-GUARD-BA-NOUT", "ba.n_out == 2 * v_heads guard"),
            (r"\bconv_dim\b", "R1-GUARD-CONVDIM", "conv_dim + v_heads * 128 == wqkv.n_out guard"),
        ]
        for pat, tag, desc in required_guards:
            if not re.search(pat, lbody):
                errs.append(f"{tag}: `{lname}` missing {desc}")
        # Ensure grid launch is `unsigned(nb_wqkv)` (Wave M10-GDN-1 192-CTA, with `nb_wqkv < ba.n_out` guard)
        # or legacy `1 + nb_wqkv` with 256 threads
        if not re.search(rf"{re.escape(kname)}\s*<<<[^>]+,\s*256\s*,", lbody):
            errs.append(f"R1-LAUNCHER-BLOCK256: `{lname}` must launch `{kname}` with blockDim=256")
        if has_piggyback_192 and not has_legacy_193:
            if not re.search(rf"{re.escape(kname)}\s*<<<\s*unsigned\s*\(\s*nb_wq\w*\s*\)\s*,\s*256\s*,", lbody):
                errs.append(f"R1-LAUNCHER-GRID-192: `{lname}` 192-CTA piggyback must launch `{kname}<<<unsigned(nb_wqkv), 256, ...>>>`")
            if not re.search(r"\bnb_wq\w*\s*<\s*ba\.n_out\b", lbody):
                errs.append(f"R1-LAUNCHER-BA-FITS: `{lname}` 192-CTA piggyback must guard `nb_wqkv < ba.n_out`")

    return errs


# =============================================================================
# R2: Zero-Coupling Weak C ABI & Safe Fallback (`seams.cpp` & `seams_qwen4.cpp`)
# =============================================================================

def audit_r2_weak_abi_and_seams(grouped_seams_src: str, leap_seams_src: str, gdn_hip_src: str = "") -> list[str]:
    errs: list[str] = []
    g_clean = strip_comments(grouped_seams_src)
    l_clean = strip_comments(leap_seams_src)
    h_clean = strip_comments(gdn_hip_src) if gdn_hip_src else ""

    # 1. Strict zero-coupling include check in leapquant-v3/src/seams_qwen4.cpp
    bad_inc = re.findall(
        r'^\s*#\s*include\s*[<"][^>"]*(?:grouped[-_]?moe|imma_)[^>"]*[>"]',
        l_clean,
        flags=re.M,
    )
    if bad_inc:
        errs.append(f"R2-COUPLING-INCLUDE: seams_qwen4.cpp must NOT include grouped-moe/imma headers: {bad_inc}")

    # 2. Exporter in grouped-moe/src/seams.cpp
    exp_sig_res = find_extern_c_sig(g_clean, ABI_SYMBOL, require_body=True)
    exp_types: list[str] = []
    if exp_sig_res is None:
        errs.append(f"R2-MISSING-EXPORT: `{ABI_SYMBOL}` extern \"C\" definition missing in grouped-moe/src/seams.cpp")
    else:
        exp_sig, exp_pos = exp_sig_res
        if not is_inside_musa_guard(g_clean, exp_pos):
            errs.append(f"R2-EXPORT-MUSA-GUARD: `{ABI_SYMBOL}` must be inside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r'visibility\s*\(\s*"default"\s*\)', exp_sig):
            errs.append(f"R2-EXPORT-VISIBILITY: `{ABI_SYMBOL}` must carry `__attribute__((visibility(\"default\")))`")
        if "noexcept" not in exp_sig:
            errs.append(f"R2-EXPORT-NOEXCEPT: `{ABI_SYMBOL}` must be `noexcept`")
        exp_types = parse_abi_param_types(exp_sig, ABI_SYMBOL)
        if tuple(exp_types) != EXPECTED_ABI_PARAM_TYPES:
            errs.append(
                f"R2-ABI-EXPORT-SIG: `{ABI_SYMBOL}` exporter param types mismatch: "
                f"got {len(exp_types)} params {exp_types}, expected {len(EXPECTED_ABI_PARAM_TYPES)} {list(EXPECTED_ABI_PARAM_TYPES)}"
            )
        # Inspect exporter body
        exp_def = find_function_def(g_clean, ABI_SYMBOL)
        if exp_def is not None:
            _, exp_body, _ = exp_def
            if "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE" not in exp_body:
                errs.append(f"R2-EXPORT-ENV: `{ABI_SYMBOL}` must honor `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE` (default ON, `=0` -> false)")
            if not re.search(r"v\[0\]\s*==\s*'0'|v\[0\]\s*!=\s*'0'", exp_body):
                errs.append(f"R2-EXPORT-ENV-OPTOUT: `{ABI_SYMBOL}` env check must treat `=0` as opt-out (default ON)")
            if "tp2_lookup_dense" not in exp_body:
                errs.append(f"R2-EXPORT-TP2-GUARD: `{ABI_SYMBOL}` must reject TP2 dense weights cleanly")
            if "imma_lookup_u4_dense" not in exp_body or "imma_lookup_u8" not in exp_body:
                errs.append(f"R2-EXPORT-LOOKUP: `{ABI_SYMBOL}` must lookup U4 `wqkv_gate` and U8 `ba`")
            if "is_u3" not in exp_body:
                errs.append(f"R2-EXPORT-NO-U3: `{ABI_SYMBOL}` must reject U3 `wqkv_gate` cleanly")
            if "imma_mixed2_gdn_conv_gates_r1" not in exp_body:
                errs.append(f"R2-EXPORT-LAUNCH: `{ABI_SYMBOL}` must call `imma_mixed2_gdn_conv_gates_r1`")

    # 3. Weak consumer declaration in leapquant-v3/src/seams_qwen4.cpp
    weak_sig_res = find_extern_c_sig(l_clean, ABI_SYMBOL, require_body=False)
    weak_types: list[str] = []
    if weak_sig_res is None:
        errs.append(f"R2-MISSING-WEAK-DECL: weak `extern \"C\"` declaration of `{ABI_SYMBOL}` missing in seams_qwen4.cpp")
    else:
        weak_sig, weak_pos = weak_sig_res
        if not is_inside_musa_guard(l_clean, weak_pos):
            errs.append(f"R2-WEAK-MUSA-GUARD: weak `{ABI_SYMBOL}` decl must be inside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r"\bweak\b", weak_sig):
            errs.append(f"R2-WEAK-ATTR: `{ABI_SYMBOL}` decl in seams_qwen4.cpp must have `__attribute__((weak))`")
        if "noexcept" not in weak_sig:
            errs.append(f"R2-WEAK-NOEXCEPT: weak `{ABI_SYMBOL}` decl must be `noexcept`")
        weak_types = parse_abi_param_types(weak_sig, ABI_SYMBOL)
        if tuple(weak_types) != EXPECTED_ABI_PARAM_TYPES:
            errs.append(
                f"R2-ABI-WEAK-SIG: weak `{ABI_SYMBOL}` decl param types mismatch: "
                f"got {len(weak_types)} params {weak_types}, expected {len(EXPECTED_ABI_PARAM_TYPES)} {list(EXPECTED_ABI_PARAM_TYPES)}"
            )
    if exp_types and weak_types and exp_types != weak_types:
        errs.append(f"R2-ABI-MISMATCH: exporter vs weak consumer ABI differ: {exp_types} != {weak_types}")

    # 4. Consumer gating & fallback behavior inside `gdn(Qwen4* e, Qwen4::Block& b, int n)`
    if "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE" not in l_clean:
        errs.append("R2-CONSUMER-ENV: seams_qwen4.cpp must check `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE` opt-out")

    gdn_def = find_function_def(l_clean, "gdn")
    if gdn_def is None:
        errs.append("R2-MISSING-GDN: `gdn(Qwen4*, Qwen4::Block&, int)` not found in seams_qwen4.cpp")
    else:
        _, gdn_body, _ = gdn_def
        if "leap_q4_gdn_raw_fp16_state_only_r1" not in gdn_body:
            errs.append("R2-MISSING-STATE-ONLY-CALL: `gdn()` does not call `leap_q4_gdn_raw_fp16_state_only_r1`")
        if ABI_SYMBOL not in gdn_body and "musa_gdn_try_fused_mixed2_conv_gates" not in gdn_body and "musa_gdn_fuse_conv_epilogue" not in gdn_body:
            errs.append(f"R2-MISSING-FUSED-DISPATCH: `gdn()` does not invoke `{ABI_SYMBOL}` / fused epilogue helper")

        # Check strict `n == 1` & `raw_fp16` & mega/split guards on the fused branch
        fused_idx = gdn_body.find("leap_q4_gdn_raw_fp16_state_only_r1")
        if fused_idx != -1:
            # Capture the entire preamble inside `gdn()` up to `leap_q4_gdn_raw_fp16_state_only_r1`
            # (anchored after `raw_fp16` initialization so long weak+dlsym calls never clip the `if` guard).
            anchor_idx = gdn_body.find("musa_gdn_raw_fp16_enabled")
            start_ctx = anchor_idx if (anchor_idx != -1 and anchor_idx < fused_idx) else 0
            pre_ctx = gdn_body[start_ctx:fused_idx]
            if not re.search(r"\bn\s*==\s*1\b", pre_ctx):
                errs.append("R2-GUARD-N-EQ-1: fused epilogue branch in `gdn()` MUST guard `n == 1` (multi-row window must keep fallback)")
            if not re.search(r"if\s*\([^)]*\braw_fp16\b", pre_ctx):
                errs.append("R2-GUARD-RAW-FP16: fused epilogue branch in `gdn()` MUST require `raw_fp16`")

            # Must enforce `!mega_fused && split_v == 0` either directly in seams_qwen4.cpp OR via
            # `leap_q4_gdn_raw_fp16_conv_epilogue_allowed()` whose real body in gdn_leap.hip is verified!
            calls_allowed_helper = "leap_q4_gdn_raw_fp16_conv_epilogue_allowed" in pre_ctx
            if calls_allowed_helper and h_clean:
                allowed_def = find_function_def(h_clean, "leap_q4_gdn_raw_fp16_conv_epilogue_allowed")
                if allowed_def is None:
                    errs.append("R2-GUARD-NO-MEGA: `leap_q4_gdn_raw_fp16_conv_epilogue_allowed` not defined in gdn_leap.hip")
                    errs.append("R2-GUARD-NO-SPLITV: `leap_q4_gdn_raw_fp16_conv_epilogue_allowed` not defined in gdn_leap.hip")
                else:
                    _, abody, _ = allowed_def
                    if not re.search(r"!\s*musa_gdn_mega_fused_enabled\s*\(\s*\)", abody):
                        errs.append("R2-GUARD-NO-MEGA: `leap_q4_gdn_raw_fp16_conv_epilogue_allowed()` MUST check `!musa_gdn_mega_fused_enabled()`")
                    if not re.search(r"musa_gdn_split_v_mode\s*\(\s*\)\s*==\s*0", abody):
                        errs.append("R2-GUARD-NO-SPLITV: `leap_q4_gdn_raw_fp16_conv_epilogue_allowed()` MUST check `musa_gdn_split_v_mode() == 0`")
            else:
                has_mega_guard = bool(
                    re.search(r"!\s*(?:[\w:]*::)?musa_gdn_mega_fused_enabled\s*\(\s*\)|HERD_MUSA_GDN_MEGA_FUSED", pre_ctx)
                )
                has_split_guard = bool(
                    re.search(r"(?:[\w:]*::)?musa_gdn_split_v_mode\s*\(\s*\)\s*==\s*0|HERD_MUSA_GDN_SPLIT_V", pre_ctx)
                )
                if not has_mega_guard:
                    errs.append("R2-GUARD-NO-MEGA: seams_qwen4.cpp must disable epilogue fusion when `HERD_MUSA_GDN_MEGA_FUSED` is active")
                if not has_split_guard:
                    errs.append("R2-GUARD-NO-SPLITV: seams_qwen4.cpp must disable epilogue fusion when `HERD_MUSA_GDN_SPLIT_V != 0`")

            # Ordering invariant: fused epilogue MUST be attempted BEFORE `e->lin_mixed(ws, ys, 2, n)`
            # so we do NOT execute `wqkv_gate` twice, AND fallback still reaches `lin_mixed` + `decode_fused`!
            lin_mixed_idx = gdn_body.find("e->lin_mixed")
            decode_fused_idx = gdn_body.find("leap_q4_gdn_raw_fp16_decode_fused")
            if lin_mixed_idx == -1 or decode_fused_idx == -1:
                errs.append("R2-FALLBACK-MISSING: fallback `e->lin_mixed` + `leap_q4_gdn_raw_fp16_decode_fused` must remain intact")
            elif fused_idx > lin_mixed_idx:
                errs.append(
                    "R2-ORDER-DOUBLE-PROJ: fused epilogue + `state_only_r1` must run BEFORE `e->lin_mixed` "
                    "(and early-return after `e->lin(b.wo, ...)`) so `wqkv_gate` is not computed twice!"
                )
            # Early return after `e->lin(b.wo, ...)` inside fused branch (allow n==1 / n==2 dispatch)
            post_ctx = gdn_body[fused_idx : min(len(gdn_body), fused_idx + 1400)]
            if "e->lin(b.wo" not in post_ctx or "return;" not in post_ctx:
                errs.append("R2-FUSED-RETURN: fused branch must call `e->lin(b.wo, ...)` and `return;` cleanly")

    return errs


# =============================================================================
# R3: Exact Inline L2 Norm & State-Only Launcher in `gdn_leap.hip`
# =============================================================================

def audit_r3_gdn_inline_l2(gdn_hip_src: str) -> list[str]:
    errs: list[str] = []
    clean = strip_comments(gdn_hip_src)

    kname = "leap_q4_gdn_raw_fp16_head32_512_musa_kernel"
    found = find_function_def(clean, kname)
    if found is None:
        return [f"R3-MISSING-KERNEL: `{kname}` not found in gdn_leap.hip"]
    hdr, body, _ = found

    # Template parameter `bool INLINE_L2_QK = false` (first param may optionally default to false, 3rd WRITE_Q8 & 4th FIXED_ROWS optional)
    if not re.search(
        r"template\s*<\s*bool\s+\w+(?:\s*=\s*false)?\s*,\s*bool\s+INLINE_L2_QK\s*=\s*false(?:\s*,\s*bool\s+WRITE_Q8\s*=\s*true)?(?:\s*,\s*int\s+\w+\s*=\s*0)?\s*>",
        hdr,
    ):
        errs.append(f"R3-TEMPLATE-PARAM: `{kname}` must declare `template <bool USE_SEQS [= false], bool INLINE_L2_QK = false[, bool WRITE_Q8 = true][, int FIXED_ROWS = 0]>`")

    if "leap_q4_gdn_raw_fp16_head32_512_musa_body<" in body:
        bfound = find_function_def(clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
        if bfound is not None:
            body = body + "\n" + bfound[1]

    # 0-LMEM guard
    local_arrs = find_local_arrays(body)
    if local_arrs:
        errs.append(f"R3-LMEM: `{kname}` declares stack local arrays: {local_arrs}")

    # Extract `if constexpr (INLINE_L2_QK)` block
    l2_m = re.search(r"if\s+constexpr\s*\(\s*INLINE_L2_QK\s*\)\s*\{", body)
    if l2_m is None:
        errs.append(f"R3-MISSING-INLINE-L2: `{kname}` missing `if constexpr (INLINE_L2_QK)` block")
    else:
        l2_block = extract_brace_block(body, l2_m.end() - 1)
        # Verify balanced 4-warp reduction for Q (warps 0..3) and K (warps 4..7)
        q_red_pat = r"\(\s*s_warp\s*\[\s*0\s*\]\s*\+\s*s_warp\s*\[\s*1\s*\]\s*\)\s*\+\s*\(\s*s_warp\s*\[\s*2\s*\]\s*\+\s*s_warp\s*\[\s*3\s*\]\s*\)"
        k_red_pat = r"\(\s*s_warp\s*\[\s*4\s*\]\s*\+\s*s_warp\s*\[\s*5\s*\]\s*\)\s*\+\s*\(\s*s_warp\s*\[\s*6\s*\]\s*\+\s*s_warp\s*\[\s*7\s*\]\s*\)"
        if not re.search(q_red_pat, l2_block):
            errs.append("R3-L2-Q-TREE: `INLINE_L2_QK` must use exact 4-warp balanced tree `(s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3])` for Q")
        if not re.search(k_red_pat, l2_block):
            errs.append("R3-L2-K-TREE: `INLINE_L2_QK` must use exact 4-warp balanced tree `(s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7])` for K")
        if not re.search(r"__shfl_xor_sync", l2_block):
            errs.append("R3-L2-SHFL: `INLINE_L2_QK` must reduce via `__shfl_xor_sync`")
        if not re.search(r"rsqrtf\s*\([^;)]*\+\s*eps\s*\)", l2_block):
            errs.append("R3-L2-RSQRT: `INLINE_L2_QK` must normalize with `rsqrtf(ss + eps)`")

        # Verify `1.0f / sqrtf(float(kHeadDim))` (or exact constant) is applied ONLY to Q (`tid < kHeadDim`), NOT to K!
        # Split Q branch vs K branch inside l2_block after the first __syncthreads()
        sync_positions = [m.start() for m in re.finditer(r"__syncthreads\s*\(\s*\)", l2_block)]
        if len(sync_positions) < 2:
            errs.append(
                f"R3-L2-SYNC-RACE: `INLINE_L2_QK` needs >= 2 `__syncthreads()` "
                f"(one after `s_warp` write, one trailing barrier after writing `s_q`/`s_k` before `raw_fp16_dot8_decay`), found {len(sync_positions)}"
            )
        else:
            # Verify trailing __syncthreads() comes AFTER s_q and s_k updates
            last_sync = sync_positions[-1]
            last_sq_write = max([m.start() for m in re.finditer(r"\bs_q\s*\[", l2_block)] or [-1])
            last_sk_write = max([m.start() for m in re.finditer(r"\bs_k\s*\[", l2_block)] or [-1])
            if last_sync < last_sq_write or last_sync < last_sk_write:
                errs.append("R3-L2-TRAILING-SYNC: trailing `__syncthreads()` must follow all `s_q`/`s_k` writes")

            # Verify Q vs K scaling asymmetry: Q gets `1/sqrt(kHeadDim)`, K does NOT, V untouched.
            # Use sync_positions[-2] so both 2-barrier (rsqrt-only) and 3-barrier (EXACT_SQRT + rsqrt)
            # implementations isolate the post-warp-reduction Q/K normalization region.
            post_warp_sync = l2_block[sync_positions[-2] : last_sync]
            if re.search(r"\bs_v\s*\[", post_warp_sync):
                errs.append("R3-L2-V-POLLUTE: `INLINE_L2_QK` must NOT modify `s_v`")

            # Allow verified `kInvSqrtHeadDim` constant only when defined as exact 1/sqrt(128) (or 1/sqrt(kHeadDim)).
            inv_const_pat = (
                r"constexpr\s+float\s+kInvSqrtHeadDim\s*=\s*"
                r"(?:1\.0f\s*/\s*sqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)|0\.08838834764831845f?)\s*;"
            )
            has_valid_inv_const = bool(
                re.search(inv_const_pat, l2_block)
                and (
                    re.search(r"1\.0f\s*/\s*sqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)", l2_block)
                    or re.search(r"static_assert\s*\(\s*kHeadDim\s*==\s*128\b", l2_block)
                )
            )
            q_scale_pat = (
                r"1\.0f\s*/\s*sqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)|rsqrtf\s*\(\s*float\s*\(\s*kHeadDim\s*\)\s*\)|0\.088388347"
                + (r"|\bkInvSqrtHeadDim\b" if has_valid_inv_const else "")
            )
            # Extract outer Q (`tid < kHeadDim`) and K (`2 * kHeadDim`) blocks via brace balancing
            # so nested `if constexpr (...) { ... } else { ... }` inside the branches are preserved intact.
            sq_stmts = [
                extract_brace_block(post_warp_sync, m.end() - 1)
                for m in re.finditer(r"\bif\s*\([^)]*tid\s*<\s*kHeadDim[^)]*\)\s*\{", post_warp_sync)
            ]
            sk_stmts = [
                extract_brace_block(post_warp_sync, m.end() - 1)
                for m in re.finditer(r"\belse\s+if\s*\([^)]*2\s*\*\s*kHeadDim[^)]*\)\s*\{", post_warp_sync)
            ]
            if not sq_stmts:
                # Also allow single-statement branch without braces
                sq_stmts = re.findall(r"\bs_q\s*\[[^\]]+\]\s*[^;]*;", post_warp_sync)
            if not sk_stmts:
                sk_stmts = re.findall(r"\bs_k\s*\[[^\]]+\]\s*[^;]*;", post_warp_sync)

            if not any(re.search(q_scale_pat, s) for s in sq_stmts):
                errs.append("R3-L2-Q-SCALE-MISSING: Q (`tid < kHeadDim`) must apply `1.0f / sqrtf(float(kHeadDim))`")
            if any(re.search(q_scale_pat, s) for s in sk_stmts):
                errs.append("R3-L2-K-SCALE-BUG: K (`kHeadDim <= tid < 2*kHeadDim`) must NOT apply `1/sqrt(kHeadDim)`!")

        # Ensure `INLINE_L2_QK` block precedes `raw_fp16_dot8_decay`
        dot_pos = body.find("raw_fp16_dot8_decay")
        if dot_pos != -1 and l2_m.start() > dot_pos:
            errs.append("R3-L2-ORDER: `INLINE_L2_QK` block must execute BEFORE `raw_fp16_dot8_decay`")

    # Verify `leap_q4_gdn_raw_fp16_state_only_r1` launcher (direct or delegating to state_only_rN)
    sname = "leap_q4_gdn_raw_fp16_state_only_r1"
    sfound = find_function_def(clean, sname)
    if sfound is None:
        errs.append(f"R3-MISSING-STATE-ONLY: `{sname}` not defined in gdn_leap.hip")
    else:
        shdr, sbody, spos = sfound
        if not is_inside_musa_guard(clean, spos):
            errs.append(f"R3-STATE-ONLY-MUSA-GUARD: `{sname}` must be inside `#if defined(__MUSA_BUILD__)`")
        if re.search(r"leap_q4_conv_l2_gates", sbody):
            errs.append(f"R3-STATE-ONLY-NO-CONV: `{sname}` MUST NOT launch any `leap_q4_conv_l2_gates*` kernel!")
        target_hdr, target_body = shdr, sbody
        if "leap_q4_gdn_raw_fp16_state_only_rN" in sbody:
            rn_found = find_function_def(clean, "leap_q4_gdn_raw_fp16_state_only_rN")
            if rn_found is not None:
                target_hdr, target_body, rn_pos = rn_found
                if not is_inside_musa_guard(clean, rn_pos):
                    errs.append(f"R3-STATE-ONLY-MUSA-GUARD: `leap_q4_gdn_raw_fp16_state_only_rN` must be inside `#if defined(__MUSA_BUILD__)`")
                if re.search(r"leap_q4_conv_l2_gates", target_body):
                    errs.append(f"R3-STATE-ONLY-NO-CONV: `leap_q4_gdn_raw_fp16_state_only_rN` MUST NOT launch any `leap_q4_conv_l2_gates*` kernel!")
        if not re.search(
            rf"{re.escape(kname)}\s*<\s*false\s*,\s*true(?:\s*,\s*(?:true|false))?(?:\s*,\s*\w+)?\s*>\s*<<<\s*v_heads\s*,\s*512\s*,",
            target_body,
        ):
            errs.append(
                f"R3-STATE-ONLY-LAUNCH: `{sname}` must launch `{kname}<false, true[, true|false]><<<v_heads, 512, 0, st>>>`"
            )
        # Ensure z_base points to `qkv_gate + conv_dim` (if launcher receives `qkv_gate`) or `z_base`
        if re.search(r"\bqkv_gate\b", target_hdr) and not re.search(r"qkv_gate\s*\+\s*conv_dim", target_body):
            errs.append(f"R3-STATE-ONLY-Z-BASE: `{sname}` takes `qkv_gate` so it must pass `qkv_gate + conv_dim` as `z_base`")

    return errs


# =============================================================================
# R4 & R5: CCT IEEE-754 Float32 0-ULP Bit-Parity Oracle & Counterexamples
# =============================================================================

@dataclass(frozen=True)
class CctCase:
    name: str
    k_heads: int
    v_heads: int
    snaps: int
    snap_past_present: bool
    profile: str  # "normal", "softplus_edge", "zero_qk", "neg_zero", "extreme_g", "mixed_scales"
    seed: int


CCT_TABLE: tuple[CctCase, ...] = (
    # Core Qwen4 geometry (k=16, v=32, conv_dim=8192, d_inner=4096)
    CctCase("qwen4_default_nosnap", 16, 32, 0, False, "normal", 101),
    CctCase("qwen4_snap_bit0_on", 16, 32, 1, True, "normal", 102),
    CctCase("qwen4_snap_bit0_off_bit1_on", 16, 32, 2, True, "normal", 103),
    CctCase("qwen4_snap_null_ptr_mask1", 16, 32, 1, False, "normal", 104),
    CctCase("qwen4_snap_all_bits", 16, 32, 0xF, True, "mixed_scales", 105),
    # Softplus g == 20.0f boundary (±1 ULP, +inf danger at g=90)
    CctCase("qwen4_softplus_20_edge", 16, 32, 1, True, "softplus_edge", 106),
    CctCase("qwen4_extreme_g_pos_neg", 16, 32, 0, False, "extreme_g", 107),
    # Degenerate zero Q/K vectors (rsqrtf(0 + eps)) & -0.0f sign preservation
    CctCase("qwen4_zero_qk_nonzero_v_z", 16, 32, 1, True, "zero_qk", 108),
    CctCase("qwen4_neg_zero_inputs", 16, 32, 1, True, "neg_zero", 109),
    # Small/boundary head geometries within v_heads <= 32
    CctCase("min_heads_1x1_nosnap", 1, 1, 0, False, "normal", 110),
    CctCase("min_heads_1x1_snap", 1, 1, 1, True, "softplus_edge", 111),
    CctCase("gqa_1x4_ratio4", 1, 4, 1, True, "normal", 112),
    CctCase("gqa_4x8_ratio2", 4, 8, 2, True, "extreme_g", 113),
    CctCase("gqa_8x32_ratio4", 8, 32, 1, True, "mixed_scales", 114),
    CctCase("gqa_32x32_ratio1", 32, 32, 0, False, "zero_qk", 115),
    CctCase("odd_ratio_3x9_snap3", 3, 9, 3, True, "normal", 116),
)


def _gen_case_inputs(case: CctCase) -> dict:
    rng = random.Random(case.seed)
    conv_dim = (2 * case.k_heads + case.v_heads) * K_HEAD_DIM
    d_inner = case.v_heads * K_HEAD_DIM
    n_wqkv = conv_dim + d_inner

    def rval(scale: float = 1.0) -> float:
        return f32(rng.uniform(-scale, scale))

    wqkv_raw = [rval(1.5) for _ in range(n_wqkv)]
    ba_raw = [rval(2.0) for _ in range(2 * case.v_heads)]
    conv_w = [rval(0.5) for _ in range(conv_dim * 4)]
    past_init = [rval(1.0) for _ in range(conv_dim * 3)]
    dt = [rval(1.0) for _ in range(case.v_heads)]
    a = [f32(-rng.uniform(0.05, 1.5)) for _ in range(case.v_heads)]
    eps = f32(1e-6)

    if case.profile == "softplus_edge":
        # Pack exact g = 20.0f, 20.0f - 1 ULP, 20.0f + 1 ULP, 0.0f, -20.0f, +90.0f across heads
        b20 = f32_bits(20.0)
        targets = [
            bits_to_f32(b20 - 1),
            20.0,
            bits_to_f32(b20 + 1),
            90.0,
            -90.0,
            0.0,
            -0.0,
            19.999,
        ]
        for i in range(case.v_heads):
            t = targets[i % len(targets)]
            dt[i] = f32(0.0)
            ba_raw[case.v_heads + i] = f32(t)
    elif case.profile == "extreme_g":
        for i in range(case.v_heads):
            ba_raw[i] = f32(85.0 if (i % 2 == 0) else -85.0)
            ba_raw[case.v_heads + i] = f32(100.0 if (i % 3 == 0) else (-100.0 if i % 3 == 1 else 20.5))
            dt[i] = f32(0.5 if i % 2 == 0 else -0.5)
    elif case.profile == "zero_qk":
        qk_end = 2 * case.k_heads * K_HEAD_DIM
        for c in range(qk_end):
            wqkv_raw[c] = f32(0.0)
            past_init[c * 3 + 0] = f32(0.0)
            past_init[c * 3 + 1] = f32(0.0)
            past_init[c * 3 + 2] = f32(0.0)
    elif case.profile == "neg_zero":
        for c in range(n_wqkv):
            wqkv_raw[c] = f32(-0.0)
        for c in range(conv_dim * 3):
            past_init[c] = f32(-0.0)
        for i in range(2 * case.v_heads):
            ba_raw[i] = f32(-0.0)
    elif case.profile == "mixed_scales":
        for c in range(conv_dim):
            wqkv_raw[c] = f32(wqkv_raw[c] * (1e-4 if (c & 7) == 0 else (1e2 if (c & 7) == 1 else 1.0)))

    return {
        "wqkv_raw": wqkv_raw,
        "ba_raw": ba_raw,
        "conv_w": conv_w,
        "past_init": past_init,
        "dt": dt,
        "a": a,
        "eps": eps,
        "conv_dim": conv_dim,
        "d_inner": d_inner,
    }


def simulate_split_reference(case: CctCase, inp: dict) -> dict:
    """Reference 2-kernel path: imma_mixed2 -> leap_q4_conv_l2_gates_shfl -> gdn_raw_fp16 load."""
    conv_dim = inp["conv_dim"]
    d_inner = inp["d_inner"]
    eps = inp["eps"]
    qkv_gate = list(inp["wqkv_raw"])
    beta_alpha = list(inp["ba_raw"])
    conv_w = inp["conv_w"]
    past = list(inp["past_init"])
    snap_past = [f32(0.0)] * (conv_dim * 3) if case.snap_past_present else None
    qkv_out = [f32(0.0)] * conv_dim
    alpha_out = [f32(0.0)] * case.v_heads
    beta_out = [f32(0.0)] * case.v_heads

    conv_heads = 2 * case.k_heads + case.v_heads
    inv_sqrt_d = f32(1.0 / f32(math.sqrt(float(K_HEAD_DIM))))

    for b in range(conv_heads):
        is_q = b < case.k_heads
        is_qk = b < 2 * case.k_heads
        ys = [f32(0.0)] * K_HEAD_DIM
        for d in range(K_HEAD_DIM):
            c = b * K_HEAD_DIM + d
            w0, w1, w2, w3 = conv_w[c * 4 : c * 4 + 4]
            s0, s1, s2 = past[c * 3 : c * 3 + 3]
            v = qkv_gate[c]
            s = f32_fma(v, w3, f32_fma(s2, w2, f32_fma(s1, w1, f32_mul(s0, w0))))
            ns0, ns1, ns2 = s1, s2, v
            if snap_past is not None and (case.snaps & 1):
                snap_past[c * 3 + 0] = ns0
                snap_past[c * 3 + 1] = ns1
                snap_past[c * 3 + 2] = ns2
            past[c * 3 + 0] = ns0
            past[c * 3 + 1] = ns1
            past[c * 3 + 2] = ns2
            ys[d] = f32_silu(s)
        if is_qk:
            ss = balanced_4warp_l2_sum128(ys)
            inv_n = f32_rsqrt(f32_add(ss, eps))
            for d in range(K_HEAD_DIM):
                y = f32_mul(ys[d], inv_n)
                if is_q:
                    y = f32_mul(y, inv_sqrt_d)
                ys[d] = y
        for d in range(K_HEAD_DIM):
            qkv_out[b * K_HEAD_DIM + d] = ys[d]

    for i in range(case.v_heads):
        raw_b = beta_alpha[i]
        raw_a = beta_alpha[case.v_heads + i]
        g = f32_add(raw_a, inp["dt"][i])
        sp = g if g > 20.0 else f32_log(f32_add(1.0, f32_exp(g)))
        alpha_out[i] = f32_exp(f32_mul(sp, inp["a"][i]))
        beta_out[i] = f32_sigmoid(raw_b)

    # What gdn_raw_fp16 consumes per head h in 0..v_heads-1
    s_q_all, s_k_all, s_v_all, z_all = [], [], [], []
    for h in range(case.v_heads):
        hk = h % case.k_heads
        s_q_all.append(qkv_out[hk * K_HEAD_DIM : (hk + 1) * K_HEAD_DIM])
        s_k_all.append(qkv_out[(hk + case.k_heads) * K_HEAD_DIM : (hk + case.k_heads + 1) * K_HEAD_DIM])
        s_v_all.append(qkv_out[(2 * case.k_heads + h) * K_HEAD_DIM : (2 * case.k_heads + h + 1) * K_HEAD_DIM])
        z_all.append(qkv_gate[conv_dim + h * K_HEAD_DIM : conv_dim + (h + 1) * K_HEAD_DIM])

    return {
        "past": past,
        "snap_past": snap_past,
        "alpha": alpha_out,
        "beta": beta_out,
        "s_q": s_q_all,
        "s_k": s_k_all,
        "s_v": s_v_all,
        "z": z_all,
    }


def simulate_fused_epilogue(case: CctCase, inp: dict, *, fault: str | None = None) -> dict:
    """Fused path: imma_mixed2_gdn_conv_gates_r1 -> gdn_raw_fp16<INLINE_L2_QK=true>."""
    conv_dim = inp["conv_dim"]
    d_inner = inp["d_inner"]
    eps = inp["eps"]
    n_wqkv = conv_dim + d_inner

    qkv_gate_out = [f32(0.0)] * n_wqkv
    qkv_out = [f32(0.0)] * conv_dim
    alpha_out = [f32(0.0)] * case.v_heads
    beta_out = [f32(0.0)] * case.v_heads
    past = list(inp["past_init"])
    snap_past = [f32(0.0)] * (conv_dim * 3) if case.snap_past_present else None
    conv_w = inp["conv_w"]

    # Step 1: `imma_mixed2_gdn_conv_gates_r1_kernel`
    # blk == 0 (ba, U8): mr in 0..2*v_heads-1
    for mr in range(2 * case.v_heads):
        v = inp["ba_raw"][mr]
        if fault == "swap_alpha_beta":
            if mr < case.v_heads:
                g = f32_add(v, inp["dt"][mr])
                sp = g if g > 20.0 else f32_log(f32_add(1.0, f32_exp(g)))
                alpha_out[mr] = f32_exp(f32_mul(sp, inp["a"][mr]))
            else:
                beta_out[mr - case.v_heads] = f32_sigmoid(v)
        else:
            if mr < case.v_heads:
                beta_out[mr] = f32_sigmoid(v)
            else:
                idx = mr - case.v_heads
                g = f32_add(v, inp["dt"][idx])
                if fault == "no_softplus_guard":
                    sp = f32_log(f32_add(1.0, f32_exp(g)))
                else:
                    sp = g if g > 20.0 else f32_log(f32_add(1.0, f32_exp(g)))
                alpha_out[idx] = f32_exp(f32_mul(sp, inp["a"][idx]))

    # blk >= 1 (wqkv_gate, U4): mr in 0..n_wqkv-1
    for mr in range(n_wqkv):
        v = inp["wqkv_raw"][mr]
        if mr < conv_dim:
            w0, w1, w2, w3 = conv_w[mr * 4 : mr * 4 + 4]
            s0, s1, s2 = past[mr * 3 : mr * 3 + 3]
            s = f32_fma(v, w3, f32_fma(s2, w2, f32_fma(s1, w1, f32_mul(s0, w0))))
            ns0, ns1, ns2 = s1, s2, v
            if snap_past is not None and (case.snaps & 1):
                if fault == "snap_pre_shift":
                    snap_past[mr * 3 + 0] = s0
                    snap_past[mr * 3 + 1] = s1
                    snap_past[mr * 3 + 2] = s2
                else:
                    snap_past[mr * 3 + 0] = ns0
                    snap_past[mr * 3 + 1] = ns1
                    snap_past[mr * 3 + 2] = ns2
            past[mr * 3 + 0] = ns0
            past[mr * 3 + 1] = ns1
            past[mr * 3 + 2] = ns2
            qkv_out[mr] = f32_silu(s)
        else:
            if fault == "drop_z_write":
                pass
            elif fault == "z_wrong_offset":
                qkv_gate_out[mr - conv_dim] = v
            else:
                qkv_gate_out[mr] = v

    # Step 2: `leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true>`
    inv_sqrt_d = f32(1.0 / f32(math.sqrt(float(K_HEAD_DIM))))
    s_q_all, s_k_all, s_v_all, z_all = [], [], [], []
    for h in range(case.v_heads):
        hk = h % case.k_heads
        sq_vec = list(qkv_out[hk * K_HEAD_DIM : (hk + 1) * K_HEAD_DIM])
        sk_vec = list(qkv_out[(hk + case.k_heads) * K_HEAD_DIM : (hk + case.k_heads + 1) * K_HEAD_DIM])
        sv_vec = list(qkv_out[(2 * case.k_heads + h) * K_HEAD_DIM : (2 * case.k_heads + h + 1) * K_HEAD_DIM])

        ss_q = balanced_4warp_l2_sum128(sq_vec)
        ss_k = balanced_4warp_l2_sum128(sk_vec)
        inv_q = f32_rsqrt(f32_add(ss_q, eps))
        inv_k = f32_rsqrt(f32_add(ss_k, eps))

        for d in range(K_HEAD_DIM):
            qv = f32_mul(sq_vec[d], inv_q)
            if fault != "omit_q_scale":
                qv = f32_mul(qv, inv_sqrt_d)
            sq_vec[d] = qv

            kv = f32_mul(sk_vec[d], inv_k)
            if fault == "scale_k_bug":
                kv = f32_mul(kv, inv_sqrt_d)
            sk_vec[d] = kv

        s_q_all.append(sq_vec)
        s_k_all.append(sk_vec)
        s_v_all.append(sv_vec)
        z_all.append(qkv_gate_out[conv_dim + h * K_HEAD_DIM : conv_dim + (h + 1) * K_HEAD_DIM])

    return {
        "past": past,
        "snap_past": snap_past,
        "alpha": alpha_out,
        "beta": beta_out,
        "s_q": s_q_all,
        "s_k": s_k_all,
        "s_v": s_v_all,
        "z": z_all,
    }


def _assert_bit_equal_list(label: str, a: list[float], b: list[float]) -> str | None:
    if len(a) != len(b):
        return f"{label}: len mismatch {len(a)} vs {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        bx, by = f32_bits(x), f32_bits(y)
        if bx != by:
            return f"{label}[{i}]: bit mismatch 0x{bx:08x} ({x}) != 0x{by:08x} ({y})"
    return None


def compare_sim_outputs(ref: dict, got: dict) -> list[str]:
    diffs: list[str] = []
    for k in ("past", "alpha", "beta"):
        d = _assert_bit_equal_list(k, ref[k], got[k])
        if d:
            diffs.append(d)
    if (ref["snap_past"] is None) != (got["snap_past"] is None):
        diffs.append("snap_past presence mismatch")
    elif ref["snap_past"] is not None:
        d = _assert_bit_equal_list("snap_past", ref["snap_past"], got["snap_past"])
        if d:
            diffs.append(d)
    for k in ("s_q", "s_k", "s_v", "z"):
        for h, (ra, ga) in enumerate(zip(ref[k], got[k])):
            d = _assert_bit_equal_list(f"{k}[h={h}]", ra, ga)
            if d:
                diffs.append(d)
                break
    return diffs


def run_r4_cct_math_oracle() -> list[str]:
    errs: list[str] = []
    for case in CCT_TABLE:
        inp = _gen_case_inputs(case)
        ref = simulate_split_reference(case, inp)
        got = simulate_fused_epilogue(case, inp)
        diffs = compare_sim_outputs(ref, got)
        if diffs:
            errs.append(f"R4-CCT[{case.name}]: {diffs[0]}")
    return errs


def run_r5_counterexamples() -> list[str]:
    # Table: (fault_name, cct_case_index, expected_diff_field_prefix)
    ce_table = (
        ("drop_z_write", 0, "z["),
        ("z_wrong_offset", 0, "z["),
        ("scale_k_bug", 0, "s_k["),
        ("omit_q_scale", 0, "s_q["),
        ("no_softplus_guard", 5, "alpha["),
        ("snap_pre_shift", 1, "snap_past["),
        ("swap_alpha_beta", 0, "alpha["),
    )
    errs: list[str] = []
    for fault, idx, expected_prefix in ce_table:
        case = CCT_TABLE[idx]
        inp = _gen_case_inputs(case)
        ref = simulate_split_reference(case, inp)
        bad = simulate_fused_epilogue(case, inp, fault=fault)
        diffs = compare_sim_outputs(ref, bad)
        if not any(d.startswith(expected_prefix) for d in diffs):
            errs.append(f"R5-CE[{fault}]: failed to detect expected diff `{expected_prefix}`, got {diffs}")
    return errs


# =============================================================================
# R6: Closed-Loop Meta-QA Self-Check (Faithful Reference = 0 FP; 12 Mutations = 0 FN)
# =============================================================================

_SYNTH_IMMA_REPACK = r"""
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_su_off, float ba_oscale, int ba_n_out,
    const void* wq_base, size_t wq_sc_off, size_t wq_su_off, float wq_oscale, int wq_n_out, int nb_wq,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int k_heads, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float x_scale; uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    if (blk == 0) {
        unsigned int acc = 0u;
        if (k4 == 0) {
            const int mr = tid >> 2;
            const int32_t sd = int32_t(acc - ((w_su[mr] + x_sum) << 7) + 2048u * 16384u);
            const float v = float(sd) * (ba_oscale * x_scale);
            if (mr < v_heads) {
                beta_out[mr] = 1.0f / (1.0f + expf(-v));
            } else if (mr < 2 * v_heads) {
                const int idx = mr - v_heads;
                const float g = v + dt[idx];
                const float sp = (g > 20.0f) ? g : logf(1.0f + expf(g));
                alpha_out[idx] = expf(sp * a[idx]);
            }
        }
    } else if (blk <= nb_wq) {
        const int b64 = blk - 1;
        unsigned int acc = 0u;
        if (k4 == 0) {
            const int mr = b64 * 64 + (tid >> 2);
            const int32_t sd = int32_t(acc - (w_su[mr] << 7) - (x_sum << 3) + (2048u << 10));
            const float v = float(sd) * (wq_oscale * x_scale);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum = fmaf(v, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                s0 = s1; s1 = s2; s2 = v;
                if (snap_past && (snaps & 1u)) {
                    float* dst = snap_past + size_t(mr) * 3u;
                    dst[0] = s0; dst[1] = s1; dst[2] = s2;
                }
                st[0] = s0; st[1] = s1; st[2] = s2;
                qkv_out[mr] = sum / (1.0f + expf(-sum));
            } else if (mr < wq_n_out) {
                qkv_gate_out[mr] = v;
            }
        }
    }
}

bool imma_mixed2_gdn_conv_gates_r1(
    const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, size_t snap_stride, unsigned snaps, void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    if (conv_dim + v_heads * 128 != wqkv.n_out) return false;
    const int nb_wq = (wqkv.n_out_padded > 0 ? wqkv.n_out_padded : wqkv.n_out) >> 6;
    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(1 + nb_wq), 256, 0, s>>>(
        x, ba.base, ba.scales_off, ba.wsums_off, ba.out_scale, ba.n_out,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.out_scale, wqkv.n_out, nb_wq,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        k_heads, v_heads, snap_past, snap_stride, snaps);
    return true;
}
#endif
"""

_SYNTH_GROUPED_SEAMS = r"""
#if defined(__MUSA_BUILD__)
__attribute__((visibility("default")))
extern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !(v && v[0] == '0');
    }();
    if (!env_on || !wqkv_gate_p || !ba_p || !x) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const auto* wq = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const auto* ba = gm::imma_lookup_u8(ba_p);
    if (!wq || wq->is_u3 || !ba) return false;
    gm::ImmaGrMatDesc d_wq{}, d_ba{};
    return gm::imma_mixed2_gdn_conv_gates_r1(
        d_wq, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}
#endif
"""

_SYNTH_LEAP_SEAMS = r"""
#include "qwen4.hpp"
#include <leapquant/gdn_leap_gpu.hpp>
#if defined(__MUSA_BUILD__)
extern "C" bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept __attribute__((weak));

bool musa_gdn_fuse_conv_epilogue_enabled() noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !(v && v[0] == '0');
    }();
    return env_on;
}
#endif

void gdn(Qwen4* e, Qwen4::Block& b, int n) {
    const bool raw_fp16 = musa_gdn_raw_fp16_enabled(e);
    if (!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p &&
        e->s_dim_ == herd::leapquant::kHeadDim && n < 16) {
#if defined(__MUSA_BUILD__)
        if (raw_fp16 && n == 1 &&
            herd::leapquant::leap_q4_gdn_raw_fp16_conv_epilogue_allowed() &&
            musa_gdn_fuse_conv_epilogue_enabled() &&
            &herd_imma_gdn_mixed2_conv_gates_r1 != nullptr &&
            herd_imma_gdn_mixed2_conv_gates_r1(
                b.wqkv_gate.p, b.wqkv_gate.scale, b.wqkv_gate.n_in, b.wqkv_gate.n_out,
                b.beta_alpha.p, b.beta_alpha.scale, b.beta_alpha.n_in, b.beta_alpha.n_out,
                e->xn_, e->qkv_gate_, strata::poly::fp(b.conv), b.past, e->qkv_,
                strata::poly::fp(b.dt), strata::poly::fp(b.a), e->alpha_, e->beta_,
                e->k_heads_, e->v_heads_,
                e->snap_bits_ ? e->snap_at_ + (b.past - e->state_) : nullptr,
                e->rec_n_, e->snap_bits_, e->st_)) {
            void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
            herd::leapquant::leap_q4_gdn_raw_fp16_state_only_r1(
                e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                b.s, strata::poly::fp(b.o_norm), e->gated_, raw_wo_q8,
                e->s_dim_, e->v_heads_, e->k_heads_, e->rms_eps_, e->st_,
                e->snap_bits_ ? e->snap_at_ + (b.s - e->state_) : nullptr,
                e->rec_n_, e->snap_bits_, cfg.output_sigmoid);
            e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
            return;
        }
#endif
        const strata::poly::Dev* ws[2] = {&b.wqkv_gate, &b.beta_alpha};
        float* ys[2] = {e->qkv_gate_, e->beta_alpha_};
        if (!e->lin_mixed(ws, ys, 2, n)) {
            e->lin(b.wqkv_gate, e->xn_, e->qkv_gate_, n, e->xq_);
            e->lin(b.beta_alpha, e->xn_, e->beta_alpha_, n, e->xq_);
        }
        if (raw_fp16) {
            herd::leapquant::leap_q4_gdn_raw_fp16_decode_fused();
            e->lin(b.wo, e->gated_, e->ao_, n, wo_q8);
            return;
        }
    }
}
"""

_SYNTH_GDN_HIP = r"""
#if defined(__MUSA_BUILD__)
template <bool USE_SEQS, bool INLINE_L2_QK = false>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state_fp16, SeqBatch seqs, float* __restrict__ out,
    const float* __restrict__ z_base, std::size_t z_row_stride, const float* __restrict__ o_norm,
    void* __restrict__ out_q8, int k_heads, int v_heads, int rows_in,
    float eps, bool output_sigmoid, float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_warp[16];
    for (int t = 0; t < rows; ++t) {
        if (tid < kHeadDim) s_q[tid] = qkv_t[hk * kHeadDim + tid];
        else if (tid < 2 * kHeadDim) s_k[tid - kHeadDim] = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        else if (tid < 3 * kHeadDim) s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        if constexpr (INLINE_L2_QK) {
            if (tid < 2 * kHeadDim) {
                const float v_in = (tid < kHeadDim) ? s_q[tid] : s_k[tid - kHeadDim];
                float sq = v_in * v_in;
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
            }
            __syncthreads();
            if (tid < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[tid] = s_q[tid] * rsqrtf(ss + eps) * (1.0f / sqrtf(float(kHeadDim)));
            } else if (tid < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[tid - kHeadDim] = s_k[tid - kHeadDim] * rsqrtf(ss + eps);
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
        float pred = raw_fp16_dot8_decay(s0, dc, s_k);
    }
}

bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept {
    return !musa_gdn_mega_fused_enabled() && musa_gdn_split_v_mode() == 0;
}

void leap_q4_gdn_raw_fp16_state_only_r1(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid) {
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const SeqBatch empty_seqs{};
    const hipStream_t st = as_stream(stream);
    leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true><<<v_heads, 512, 0, st>>>(
        qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim,
        std::size_t(conv_dim + v_heads * kHeadDim),
        o_norm, out_xq, k_heads, v_heads, 1, eps, output_sigmoid, snap_state, stride, snaps);
}
#endif
"""


def audit_all_sources(imma_src: str, grouped_seams: str, leap_seams: str, gdn_hip: str) -> list[str]:
    return (
        audit_r1_imma_repack(imma_src)
        + audit_r2_weak_abi_and_seams(grouped_seams, leap_seams, gdn_hip)
        + audit_r3_gdn_inline_l2(gdn_hip)
    )


def run_r6_meta_qa() -> list[str]:
    errs: list[str] = []

    # Step 1: Faithful synthetic reference MUST pass with 0 errors (0 FP).
    base_errs = audit_all_sources(_SYNTH_IMMA_REPACK, _SYNTH_GROUPED_SEAMS, _SYNTH_LEAP_SEAMS, _SYNTH_GDN_HIP)
    if base_errs:
        errs.append(f"R6-BASE-FP: faithful synthetic reference had false positives: {base_errs}")
        return errs

    # Step 2: Table-driven 12 single-point adversarial mutations (0 FN).
    # Each row: (name, file_slot, mutator_fn, expected_error_tag)
    mutations: tuple[tuple[str, int, Callable[[str], str], str], ...] = (
        (
            "M01_drop_z_write",
            0,
            lambda s: s.replace("qkv_gate_out[mr] = v;", "/* dropped z write */"),
            "R1-Z-PASSTHROUGH",
        ),
        (
            "M02_drop_snap_past",
            0,
            lambda s: s.replace("if (snap_past && (snaps & 1u)) {", "if (false) {"),
            "R1-SNAP-PAST",
        ),
        (
            "M03_scale_k_with_inv_sqrt",
            3,
            lambda s: s.replace(
                "s_k[tid - kHeadDim] = s_k[tid - kHeadDim] * rsqrtf(ss + eps);",
                "s_k[tid - kHeadDim] = s_k[tid - kHeadDim] * rsqrtf(ss + eps) * (1.0f / sqrtf(float(kHeadDim)));",
            ),
            "R3-L2-K-SCALE-BUG",
        ),
        (
            "M04_omit_q_inv_sqrt",
            3,
            lambda s: s.replace(
                "s_q[tid] = s_q[tid] * rsqrtf(ss + eps) * (1.0f / sqrtf(float(kHeadDim)));",
                "s_q[tid] = s_q[tid] * rsqrtf(ss + eps);",
            ),
            "R3-L2-Q-SCALE-MISSING",
        ),
        (
            "M05_drop_trailing_syncthreads",
            3,
            lambda s: s.replace(
                "s_k[tid - kHeadDim] = s_k[tid - kHeadDim] * rsqrtf(ss + eps);\n            }\n            __syncthreads();",
                "s_k[tid - kHeadDim] = s_k[tid - kHeadDim] * rsqrtf(ss + eps);\n            }",
            ),
            "R3-L2-SYNC-RACE",
        ),
        (
            "M06_cross_module_include",
            2,
            lambda s: '#include "imma_repack.hpp"\n' + s,
            "R2-COUPLING-INCLUDE",
        ),
        (
            "M07_forget_n_eq_1_guard",
            2,
            lambda s: s.replace("if (raw_fp16 && n == 1 &&", "if (raw_fp16 && n <= 4 &&"),
            "R2-GUARD-N-EQ-1",
        ),
        (
            "M08_forget_epilogue_env_optout",
            2,
            lambda s: s.replace("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE", "HERD_OTHER_UNUSED"),
            "R2-CONSUMER-ENV",
        ),
        (
            "M09_inject_barrier_slc_or_atomic",
            0,
            lambda s: s.replace("qkv_out[mr] = sum / (1.0f + expf(-sum));", "__musa_barrier_slc(); qkv_out[mr] = sum / (1.0f + expf(-sum));"),
            "R1-FORBIDDEN-SYNC",
        ),
        (
            "M10_abi_signature_mismatch",
            2,
            lambda s: s.replace("std::size_t snap_stride, unsigned snaps,", "int snap_stride, unsigned snaps,"),
            "R2-ABI-WEAK-SIG",
        ),
        (
            "M11_state_only_launches_conv",
            3,
            lambda s: s.replace(
                "const hipStream_t st = as_stream(stream);",
                "const hipStream_t st = as_stream(stream); leap_q4_conv_l2_gates_shfl_musa_kernel<false><<<64, 128, 0, st>>>();",
            ),
            "R3-STATE-ONLY-NO-CONV",
        ),
        (
            "M12_ba_alpha_index_oob_no_sub_vheads",
            0,
            lambda s: s.replace("const int idx = mr - v_heads;", "const int idx = mr;"),
            "R1-ALPHA-IDX",
        ),
        (
            "M13_conv_epilogue_allowed_hollow_true",
            3,
            lambda s: s.replace(
                "return !musa_gdn_mega_fused_enabled() && musa_gdn_split_v_mode() == 0;",
                "return true;",
            ),
            "R2-GUARD-NO-MEGA",
        ),
        (
            "M14_inject_atomicAdd_into_epilogue_kernel",
            0,
            lambda s: s.replace("qkv_gate_out[mr] = v;", "atomicAdd(&qkv_gate_out[mr], v);"),
            "R1-FORBIDDEN-SYNC",
        ),
        (
            "M15_state_only_drops_z_conv_dim_offset",
            3,
            lambda s: s.replace("qkv_gate + conv_dim", "qkv_gate"),
            "R3-STATE-ONLY-Z-BASE",
        ),
        (
            "M16_ba_uses_wrong_u4_zero_point_bias",
            0,
            lambda s: s.replace("2048u * 16384u", "(2048u << 10)"),
            "R1-BA-U8-DEQUANT",
        ),
        (
            "M17_wqkv_uses_wrong_u8_zero_point_bias",
            0,
            lambda s: s.replace("(2048u << 10)", "2048u * 16384u"),
            "R1-WQKV-U4-DEQUANT",
        ),
    )

    base_slots = [_SYNTH_IMMA_REPACK, _SYNTH_GROUPED_SEAMS, _SYNTH_LEAP_SEAMS, _SYNTH_GDN_HIP]
    for mname, slot, mut_fn, expected_tag in mutations:
        mutated = list(base_slots)
        mutated[slot] = mut_fn(mutated[slot])
        assert mutated[slot] != base_slots[slot], f"Meta-QA setup bug: mutation `{mname}` was a no-op"
        m_errs = audit_all_sources(*mutated)
        if not any(expected_tag in e for e in m_errs):
            errs.append(f"R6-FN[{mname}]: expected tag `{expected_tag}`, got {m_errs}")

    return errs


# =============================================================================
# Main Runner
# =============================================================================

def main() -> int:
    print("=== Wave M1 O-07 / P0-1 Adversarial QA Suite ===")

    # Always run self-verifying R4 / R5 / R6 first so test integrity is proven even in RED state.
    r4_errs = run_r4_cct_math_oracle()
    r5_errs = run_r5_counterexamples()
    r6_errs = run_r6_meta_qa()
    print(f"  [R4 CCT 0-ULP Oracle ({len(CCT_TABLE)} cases)] : {'PASS' if not r4_errs else f'FAIL ({len(r4_errs)})'}")
    print(f"  [R5 7 Constructive Counterexamples] : {'PASS' if not r5_errs else f'FAIL ({len(r5_errs)})'}")
    print(f"  [R6 Meta-QA (0 FP + 17 Mutations)]  : {'PASS' if not r6_errs else f'FAIL ({len(r6_errs)})'}")

    # Run real repository contract audits (R1, R2, R3).
    imma_src = IMMA_REPACK_HIP.read_text(encoding="utf-8")
    grouped_seams = GROUPED_SEAMS_CPP.read_text(encoding="utf-8")
    leap_seams = LEAP_SEAMS_QWEN4_CPP.read_text(encoding="utf-8")
    gdn_hip = GDN_LEAP_HIP.read_text(encoding="utf-8")

    r1_errs = audit_r1_imma_repack(imma_src)
    r2_errs = audit_r2_weak_abi_and_seams(grouped_seams, leap_seams, gdn_hip)
    r3_errs = audit_r3_gdn_inline_l2(gdn_hip)
    print(f"  [R1 imma_repack.hip Contract]       : {'PASS' if not r1_errs else f'FAIL ({len(r1_errs)})'}")
    print(f"  [R2 Weak C ABI & Fallback]          : {'PASS' if not r2_errs else f'FAIL ({len(r2_errs)})'}")
    print(f"  [R3 gdn_leap.hip Inline L2 & State] : {'PASS' if not r3_errs else f'FAIL ({len(r3_errs)})'}")

    all_errs = r4_errs + r5_errs + r6_errs + r1_errs + r2_errs + r3_errs
    if all_errs:
        print("\nDetected failures:")
        for e in all_errs:
            print(f"  - {e}")
        return 1

    print("\nALL PASS: Wave M1 O-07 / P0-1 GDN conv4+gates epilogue fusion contracts verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
