#!/usr/bin/env python3
"""
Wave M8-B2 Adversarial TDD & Constrained Combinatorial Testing (CCT) Suite
==========================================================================
Target: Eliminate MTGPU mp_21 VGPR=248/254 register-cliff blowup caused by
by-value 32-slot SeqBatch/SeqConvBatch dynamic indexing in:
  - features/leapquant-v3/src/gdn_leap.hip:
      * leap_q4_conv_norm_gates_seqs_kernel   (VGPR=254 -> 4-slot scalar <= 48)
      * leap_q4_gdn_raw_fp16_head32_512_musa_kernel<USE_SEQS=true> (VGPR=248 -> <= 128)
      * leap_q4_gdn_raw_fp16_step_seqs_fused  (dispatch n in [2,4] -> 4-slot; n > 4 -> 32-slot)

Ordered Requirement List (N = 10, mapped to Contract R1-R5):
  Q1  [R1] Compile-time 4-slot carrier (flat scalar fields or const-indexed [4]); NO 32-slot SeqBatch/SeqConvBatch by-value param
  Q2  [R1] 4-slot kernels forbid dynamic indexing on by-value struct arrays; must cover all 4 slots {0,1,2,3} via switch/ternary + 0-LMEM (0 local stack arrays)
  Q3  [R2] 4-slot conv kernel: __launch_bounds__(kHeadDim), SMEM <= 64 B (excl. block_sum_128), ATOM == 0, s >= n OOB guard, full conv4+SiLU+snap+L2+gates
  Q4  [R2] 4-slot raw_fp16 kernel: __launch_bounds__(512), SMEM <= 2,112 B (ELF <= 2,644 B <= 3 KiB cliff), ATOM == 0, s >= n OOB guard, 1-pass float4 core reuse
  Q5  [R2] step_seqs_fused: dispatch n in [2,4] (incl. n==4!) to 4-slot conv (ALL split_mode) & 4-slot raw_fp16 (split_mode <= 0); preserve n > 4 32-slot fallback (both WRITE_Q8); zero/null unused slots
  Q6  [R3] WRITE_Q8 specialization: WRITE_Q8==false never dereferences out_q8; WRITE_Q8==true offsets LeapQ8Block* by (first * d_inner) / 32 with null guard
  Q7  [R3] Snap safety: conv snap writes shifted (s0,s1,s2) strictly at r==0 when non-null; raw_fp16 sets snaps=1u iff snap!=nullptr & offsets h*kRawFp16HeadFloats safely
  Q8  [R3] #if defined(__MUSA_BUILD__) guard stack encloses new MUSA 4-slot kernels & dispatch (cuda-sm86 build safety)
  Q9  [R4] Pure-Python IEEE-754 FP32/FP16 0-ULP Oracle + Algorithm-G CCT matrix (n in {1(rows=2),2,3,4,5}, heterog rows, non-contig/shuffled first, snap masks, WRITE_Q8, output_sigmoid, OOB canaries) + 7 constructive counterexamples
  Q10 [R5] Closed-loop Meta-QA: 3 distinct legal Golden styles (0-FP) + 19 single-fault adversarial mutants (100% kill by exact rule code)

Self-contained stdlib-only suite; runnable directly, via unittest, or pytest.
"""

from __future__ import annotations

import math
import re
import struct
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GDN_HIP_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
GDN_HPP_PATH = REPO_ROOT / "features" / "leapquant-v3" / "include" / "leapquant" / "gdn_leap_gpu.hpp"

HEAD_DIM = 128
CANARY_F32_BITS = 0x7FC01234  # Distinctive quiet NaN payload canary
CANARY_U16 = 0xBEEF
CANARY_I8 = -128

_F32 = struct.Struct("<f")
_U32 = struct.Struct("<I")


# =============================================================================
# 1. Pure-Python IEEE-754 FP32 / FP16 Bit-Exact Primitives (0-ULP Oracle Base)
# =============================================================================

def f32(x: float) -> float:
    return _F32.unpack(_F32.pack(x))[0]


def f32_bits(x: float) -> int:
    return _U32.unpack(_F32.pack(x))[0]


def bits_to_f32(u: int) -> float:
    return _F32.unpack(_U32.pack(u & 0xFFFFFFFF))[0]


def f32_add(a: float, b: float) -> float:
    return _F32.unpack(_F32.pack(a + b))[0]


def f32_sub(a: float, b: float) -> float:
    return _F32.unpack(_F32.pack(a - b))[0]


def f32_mul(a: float, b: float) -> float:
    return _F32.unpack(_F32.pack(a * b))[0]


def f32_div(a: float, b: float) -> float:
    return _F32.unpack(_F32.pack(a / b))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    """Single-rounding FMA matching CUDA/MUSA fmaf(a, b, c) for FP32 inputs."""
    return _F32.unpack(_F32.pack(a * b + c))[0]


def f32_exp(x: float) -> float:
    if x > 88.72283935546875:
        return float("inf")
    if x < -103.2789306640625:
        return 0.0
    return _F32.unpack(_F32.pack(math.exp(x)))[0]


def f32_log(x: float) -> float:
    return _F32.unpack(_F32.pack(math.log(x)))[0]


def f32_sqrt(x: float) -> float:
    return _F32.unpack(_F32.pack(math.sqrt(x)))[0]


def f32_rsqrt(x: float) -> float:
    return f32_div(1.0, f32_sqrt(x))


def f32_to_f16_rn_u16(x: float) -> int:
    """IEEE-754 binary32 -> binary16 round-to-nearest-even matching __float2half_rn."""
    u = _U32.unpack(_F32.pack(x))[0]
    sign = (u >> 16) & 0x8000
    exp = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    if exp == 0xFF:
        return (sign | 0x7C00) if mant == 0 else (sign | 0x7E00 | (mant >> 13))
    unbiased = exp - 127
    if unbiased > 15:
        return sign | 0x7C00
    if unbiased < -24:
        return sign
    if unbiased < -14:
        sig = mant | 0x800000
        shift = -14 - unbiased + 13
        half_lsb = 1 << (shift - 1)
        rem = sig & ((1 << shift) - 1)
        q = sig >> shift
        if rem > half_lsb or (rem == half_lsb and (q & 1)):
            q += 1
        return sign | q
    h_exp = unbiased + 15
    rem = mant & 0x1FFF
    h_mant = mant >> 13
    if rem > 0x1000 or (rem == 0x1000 and (h_mant & 1)):
        h_mant += 1
        if h_mant == 0x400:
            h_mant = 0
            h_exp += 1
            if h_exp >= 31:
                return sign | 0x7C00
    return sign | (h_exp << 10) | h_mant


# Precomputed 65,536-entry binary16 -> FP32 table for fast, 100% exact __half2float
def _build_f16_lut() -> Tuple[float, ...]:
    lut: List[float] = [0.0] * 65536
    for h in range(65536):
        sign = (h >> 15) & 1
        exp = (h >> 10) & 0x1F
        mant = h & 0x3FF
        if exp == 0:
            if mant == 0:
                lut[h] = bits_to_f32(sign << 31)
            else:
                e = -14
                m = mant
                while (m & 0x400) == 0:
                    m <<= 1
                    e -= 1
                lut[h] = bits_to_f32((sign << 31) | ((e + 127) << 23) | ((m & 0x3FF) << 13))
        elif exp == 31:
            lut[h] = bits_to_f32((sign << 31) | 0x7F800000 | (mant << 13))
        else:
            lut[h] = bits_to_f32((sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13))
    return tuple(lut)


_F16_TO_F32_LUT = _build_f16_lut()


def f16_u16_to_f32(h: int) -> float:
    return _F16_TO_F32_LUT[h & 0xFFFF]


def dev_sigmoid(x: float) -> float:
    return f32_div(1.0, f32_add(1.0, f32_exp(f32(-x))))


def dev_output_gate(z: float, output_sigmoid: bool) -> float:
    return dev_sigmoid(z) if output_sigmoid else f32_mul(z, dev_sigmoid(z))


def block_sum_128_musa(vals: Sequence[float]) -> float:
    """Exact reduction order of block_sum_128 under __MUSA_BUILD__ (8-way + 8+8 fold)."""
    assert len(vals) == HEAD_DIM
    folded = [
        f32_add(
            f32_add(f32_add(vals[t], vals[t + 16]), f32_add(vals[t + 32], vals[t + 48])),
            f32_add(f32_add(vals[t + 64], vals[t + 80]), f32_add(vals[t + 96], vals[t + 112])),
        )
        for t in range(16)
    ]
    s0 = f32_add(
        f32_add(f32_add(folded[0], folded[1]), f32_add(folded[2], folded[3])),
        f32_add(f32_add(folded[4], folded[5]), f32_add(folded[6], folded[7])),
    )
    s1 = f32_add(
        f32_add(f32_add(folded[8], folded[9]), f32_add(folded[10], folded[11])),
        f32_add(f32_add(folded[12], folded[13]), f32_add(folded[14], folded[15])),
    )
    return f32_add(s0, s1)


def q8_1_quant_block(vals: Sequence[float]) -> Tuple[int, int, Tuple[int, ...]]:
    """Exact Q8_1 block (d_u16, s_u16, qs[32]) matching head32_512."""
    assert len(vals) == 32
    amax = 0.0
    qsum = 0.0
    for v in vals:
        av = abs(v)
        if av > amax:
            amax = av
        qsum = f32_add(qsum, v)
    d_q = f32_div(amax, 127.0) if math.isfinite(amax) else 0.0
    if not math.isfinite(d_q):
        d_q = 0.0
    inv = f32_div(127.0, amax) if amax > 0.0 else 0.0
    qs = tuple(
        0 if (amax <= 0.0 or not math.isfinite(v)) else max(-127, min(127, int(round(f32_mul(v, inv)))))
        for v in vals
    )
    fs = qsum if math.isfinite(qsum) else 0.0
    return f32_to_f16_rn_u16(d_q), f32_to_f16_rn_u16(fs), qs


# =============================================================================
# 2. C++/HIP Source Stripping, Guard-Stack Parsing & Static Contract Auditor
# =============================================================================

_TYPE_KEYWORDS = {
    "return", "else", "case", "sizeof", "alignof", "delete", "new",
    "typedef", "using", "struct", "union", "class", "enum", "template",
    "typename", "const", "constexpr", "volatile", "static", "extern",
    "inline", "register", "mutable", "if", "for", "while", "switch",
    "goto", "break", "continue", "throw", "public", "private", "protected",
}


def strip_comments_preserve_lines(src: str) -> str:
    """Replace // and /* */ comments and string literals with spaces while keeping line numbers."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            q = ch
            out.append(q)
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                elif src[i] == q:
                    out.append(q)
                    i += 1
                    break
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def compute_musa_guard_per_line(src: str) -> Tuple[List[bool], List[str]]:
    """Track preprocessor #if/#ifdef/#ifndef/#elif/#else/#endif stack per 1-based line."""
    lines = src.splitlines()
    stack: List[Optional[bool]] = []
    in_musa: List[bool] = [False] * (len(lines) + 1)
    errs: List[str] = []

    for lineno, raw in enumerate(lines, 1):
        s = raw.strip()
        if s.startswith("#"):
            m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", s)
            if m:
                kw, expr = m.group(1), m.group(2)
                if kw == "ifdef":
                    stack.append(True if re.search(r"\b__MUSA_BUILD__\b", expr) else None)
                elif kw == "ifndef":
                    stack.append(False if re.search(r"\b__MUSA_BUILD__\b", expr) else None)
                elif kw == "if":
                    if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", expr):
                        stack.append(False)
                    elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", expr):
                        stack.append(True)
                    else:
                        stack.append(None)
                elif kw == "elif":
                    if not stack:
                        errs.append(f"unmatched #elif at line {lineno}")
                    else:
                        if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr):
                            stack[-1] = False
                        elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr):
                            stack[-1] = True
                        else:
                            stack[-1] = None
                elif kw == "else":
                    if not stack:
                        errs.append(f"unmatched #else at line {lineno}")
                    else:
                        stack[-1] = (not stack[-1]) if stack[-1] is not None else None
                elif kw == "endif":
                    if not stack:
                        errs.append(f"unmatched #endif at line {lineno}")
                    else:
                        stack.pop()
        in_musa[lineno] = any(t is True for t in stack) and not any(t is False for t in stack)

    if stack:
        errs.append(f"unclosed preprocessor #if stack (depth={len(stack)})")
    return in_musa, errs


def find_matching_delim(src: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_pos, len(src)):
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


@dataclass
class FuncDef:
    name: str
    qualifiers: str
    template_hdr: str
    launch_bounds: Optional[str]
    params_raw: str
    body: str
    start_line: int
    end_line: int


def extract_functions(clean_src: str) -> List[FuncDef]:
    """Extract __global__, __device__, and host function definitions from comment-stripped source."""
    funcs: List[FuncDef] = []
    pat = re.compile(
        r"(?P<prefix>(?:template\s*<[^;{]*?>\s*)?"
        r"(?:(?:__global__|__device__|__host__|__forceinline__|inline|static)\s+)*"
        r"(?:__launch_bounds__\s*\((?P<lb>[^)]*)\)\s*)?"
        r"(?:[A-Za-z_][\w:<>,\s\*&]*?)\s+"
        r"(?:__launch_bounds__\s*\((?P<lb2>[^)]*)\)\s*)?)"
        r"(?P<name>[A-Za-z_]\w*)\s*\(",
        re.DOTALL,
    )
    pos = 0
    n = len(clean_src)
    while pos < n:
        m = pat.search(clean_src, pos)
        if not m:
            break
        name = m.group("name")
        if name in _TYPE_KEYWORDS or name.startswith("__launch_bounds__"):
            pos = m.end()
            continue
        open_paren = m.end() - 1
        close_paren = find_matching_delim(clean_src, open_paren, "(", ")")
        if close_paren < 0:
            pos = m.end()
            continue
        j = close_paren + 1
        while j < n and clean_src[j] in " \t\r\n":
            j += 1
        m_brace = re.match(r"^(?:(?:const|noexcept|override|final)\s*)*\{", clean_src[j : j + 80])
        if not m_brace:
            pos = close_paren + 1
            continue
        open_brace = j + m_brace.end() - 1
        close_brace = find_matching_delim(clean_src, open_brace, "{", "}")
        if close_brace < 0:
            pos = open_brace + 1
            continue
        prefix = m.group("prefix")
        last_sep = max(prefix.rfind(";"), prefix.rfind("}"))
        if last_sep >= 0:
            prefix = prefix[last_sep + 1 :]
        plines = prefix.splitlines()
        while plines and plines[0].lstrip().startswith("#"):
            plines.pop(0)
        prefix = "\n".join(plines).strip()

        t_m = re.search(r"template\s*<[^>]*>", prefix, re.DOTALL)
        tmpl = t_m.group(0) if t_m else ""
        lb = m.group("lb") or m.group("lb2")
        if lb is None:
            lb_m = re.search(r"__launch_bounds__\s*\(([^)]*)\)", prefix)
            lb = lb_m.group(1).strip() if lb_m else None
        else:
            lb = lb.strip()

        start_pos = m.start() + (m.group("prefix").rfind(prefix) if prefix else 0)
        funcs.append(
            FuncDef(
                name=name,
                qualifiers=prefix,
                template_hdr=tmpl,
                launch_bounds=lb,
                params_raw=clean_src[open_paren + 1 : close_paren],
                body=clean_src[open_brace + 1 : close_brace],
                start_line=clean_src.count("\n", 0, start_pos) + 1,
                end_line=clean_src.count("\n", 0, close_brace) + 1,
            )
        )
        pos = close_brace + 1
    return funcs


def parse_params(params_raw: str) -> List[Tuple[str, str]]:
    """Parse C++ parameter list into [(type_str, name), ...]."""
    parts: List[str] = []
    cur: List[str] = []
    ang = par = 0
    for ch in params_raw:
        if ch == "<":
            ang += 1
        elif ch == ">":
            ang = max(0, ang - 1)
        elif ch == "(":
            par += 1
        elif ch == ")":
            par = max(0, par - 1)
        if ch == "," and ang == 0 and par == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())

    out: List[Tuple[str, str]] = []
    for p in parts:
        p_no_def = p.split("=")[0].strip()
        if not p_no_def or p_no_def == "void":
            continue
        m = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$", p_no_def)
        if m:
            out.append((p_no_def[: m.start()].strip(), m.group(1)))
    return out


def extract_struct_defs(clean_src: str) -> Dict[str, str]:
    structs: Dict[str, str] = {}
    for m in re.finditer(r"\bstruct\s+(?:alignas\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\{", clean_src):
        end = find_matching_delim(clean_src, m.end() - 1, "{", "}")
        if end > 0:
            structs[m.group(1)] = clean_src[m.end() : end]
    return structs


def eval_const_int_expr(expr: str) -> Optional[int]:
    e = expr.strip()
    if not e:
        return None
    for k, v in (("kHeadDim", "128"), ("kStateThreads", "256"), ("LEAP_WARP_SIZE", "32"), ("kRawFp16HeadFloats", "8192")):
        e = re.sub(rf"\b{k}\b", v, e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    if not re.fullmatch(r"[\d\s\+\-\*/\(\)]+", e):
        return None
    try:
        return int(eval(e, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return None


_SCALAR_SIZES: Dict[str, int] = {
    "float": 4, "int": 4, "unsigned": 4, "uint32_t": 4, "std::uint32_t": 4,
    "int32_t": 4, "std::int32_t": 4, "int16_t": 2, "uint16_t": 2, "std::uint16_t": 2,
    "__half": 2, "half": 2, "__half2": 4, "half2": 4, "uint4": 16, "float4": 16,
    "double": 8, "int64_t": 8, "uint64_t": 8, "std::size_t": 8, "size_t": 8,
    "char": 1, "int8_t": 1, "std::int8_t": 1, "uint8_t": 1, "std::uint8_t": 1, "bool": 1,
}


def compute_static_smem_bytes(body: str) -> Tuple[int, List[str]]:
    total = 0
    notes: List[str] = []
    masked = list(body)
    for m in re.finditer(r"__shared__\s+(union|struct)\b[^{;]*\{", body):
        kind = m.group(1)
        open_b = m.end() - 1
        close_b = find_matching_delim(body, open_b, "{", "}")
        if close_b < 0:
            continue
        inner = body[open_b + 1 : close_b]
        msizes: List[int] = []
        for dm in re.finditer(
            r"\b((?:std::)?[A-Za-z_]\w*)\s+[A-Za-z_]\w*(?:\s*\[([^\]]+)\])?(?:\s*\[([^\]]+)\])?\s*;",
            inner,
        ):
            tsize = _SCALAR_SIZES.get(dm.group(1), 4)
            n1 = eval_const_int_expr(dm.group(2)) if dm.group(2) else 1
            n2 = eval_const_int_expr(dm.group(3)) if dm.group(3) else 1
            if n1 is None or n2 is None:
                notes.append(f"unresolved_smem_dim:{dm.group(0)}")
                continue
            msizes.append(tsize * n1 * n2)
        total += (max(msizes) if kind == "union" else sum(msizes)) if msizes else 0
        semi = body.find(";", close_b)
        end_mask = semi + 1 if semi > 0 else close_b + 1
        for k in range(m.start(), end_mask):
            masked[k] = " "
    rem = "".join(masked)
    for m in re.finditer(
        r"__shared__\s+(?:const\s+|volatile\s+)?((?:std::)?[A-Za-z_]\w*(?:\s*\*)*)\s+"
        r"([A-Za-z_]\w*)\s*(?:\[([^\]]+)\])?(?:\s*\[([^\]]+)\])?\s*;",
        rem,
    ):
        tname = m.group(1).strip()
        tsize = 8 if "*" in tname else _SCALAR_SIZES.get(tname, 4)
        n1 = eval_const_int_expr(m.group(3)) if m.group(3) else 1
        n2 = eval_const_int_expr(m.group(4)) if m.group(4) else 1
        if n1 is None or n2 is None:
            notes.append(f"unresolved_smem_dim:{m.group(0)}")
            continue
        total += tsize * n1 * n2
    return total, notes


def find_local_stack_arrays(body: str) -> List[str]:
    """Strip __shared__ and constexpr/static const arrays; flag any thread-local stack arrays (LMEM hazard)."""
    chars = list(body)
    for m in re.finditer(r"__shared__\s+(?:union|struct)\b[^{;]*\{", body):
        close_b = find_matching_delim(body, m.end() - 1, "{", "}")
        if close_b > 0:
            semi = body.find(";", close_b)
            end = semi + 1 if semi > 0 else close_b + 1
            for k in range(m.start(), end):
                chars[k] = " "
    cleaned = "".join(chars)
    cleaned = re.sub(r"__shared__\s+[^;]+;", " ", cleaned)
    cleaned = re.sub(r"\b(?:static\s+constexpr|constexpr|static\s+const)\b[^;]+;", " ", cleaned)
    decl_pat = re.compile(
        r"(?:^|[;{}])\s*(?:const\s+|volatile\s+)?"
        r"(?P<type>(?:std::)?(?:float|double|int|unsigned|uint\d+_t|int\d+_t|char|bool|half|__half|__half2|uint4|float4|size_t|void)"
        r"(?:\s*(?:const\s*)?\*)*)\s+"
        r"(?P<name>[A-Za-z_]\w*)\s*\[\s*(?P<sz>[^\]]+)\s*\]",
        re.MULTILINE,
    )
    return [
        f"{m.group('type').strip()} {m.group('name')}[{m.group('sz').strip()}]"
        for m in decl_pat.finditer(cleaned)
        if m.group("name") not in _TYPE_KEYWORDS
    ]


def find_dynamic_struct_array_indexing(body: str, struct_param_names: Set[str]) -> List[str]:
    """Detect `param.field[idx]` where `idx` is NOT a compile-time constant literal in {0,1,2,3}."""
    if not struct_param_names:
        return []
    alt = "|".join(re.escape(x) for x in sorted(struct_param_names))
    pat = re.compile(rf"\b({alt})\s*\.\s*([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]")
    return [
        f"{m.group(1)}.{m.group(2)}[{m.group(3).strip()}]"
        for m in pat.finditer(body)
        if not re.fullmatch(r"[0-3][uUlL]?", m.group(3).strip())
    ]


def check_four_slot_field_coverage(text: str, field_stems: Sequence[str]) -> List[str]:
    """Verify all 4 slots {0,1,2,3} are explicitly referenced for each stem (flat scalar or const [0..3])."""
    missing: List[str] = []
    for stem in field_stems:
        for k in range(4):
            pat_scalar = re.compile(rf"\b[A-Za-z_]*{stem}_?{k}\b")
            pat_const = re.compile(rf"\.\s*[A-Za-z_]*{stem}[A-Za-z_]*\s*\[\s*{k}[uUlL]?\s*\]")
            if not (pat_scalar.search(text) or pat_const.search(text)):
                missing.append(f"{stem}[slot={k}]")
    return missing


def extract_if_constexpr_blocks(body: str, cond_token: str) -> Tuple[List[str], str]:
    blocks: List[str] = []
    masked = list(body)
    pat = re.compile(rf"\bif\s+constexpr\s*\(\s*{re.escape(cond_token)}\s*\)")
    for m in pat.finditer(body):
        j = m.end()
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j >= len(body):
            continue
        if body[j] == "{":
            close_b = find_matching_delim(body, j, "{", "}")
            if close_b > 0:
                blocks.append(body[j + 1 : close_b])
                for k in range(m.start(), close_b + 1):
                    masked[k] = " "
        else:
            semi = body.find(";", j)
            if semi > 0:
                blocks.append(body[j : semi + 1])
                for k in range(m.start(), semi + 1):
                    masked[k] = " "
    return blocks, "".join(masked)


def extract_local_bool_vars(func_body: str, before_pos: int) -> Dict[str, str]:
    """Collect local `bool var = expr;` declarations defined prior to `before_pos`."""
    prefix = func_body[:before_pos]
    bvars: Dict[str, str] = {}
    for m in re.finditer(r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", prefix):
        bvars[m.group(1)] = m.group(2).strip()
    return bvars


def expand_bool_vars(expr: str, bool_vars: Dict[str, str], max_depth: int = 3) -> str:
    cur = expr
    for _ in range(max_depth):
        changed = False
        for name, rhs in bool_vars.items():
            new = re.sub(rf"\b{re.escape(name)}\b", f"({rhs})", cur)
            if new != cur:
                cur = new
                changed = True
        if not changed:
            break
    return cur


def eval_dispatch_n_condition(cond_expr: str, n_val: int) -> Optional[bool]:
    """Evaluate a C++ boolean predicate over `seqs.n` for a concrete integer `n_val`."""
    e = cond_expr.strip()
    e = re.sub(r"\b(?:SeqBatch4|SeqConvBatch4|kSeqBatch4Max|kMaxSeqs4)(?:::kMax)?\b", "4", e)
    e = re.sub(r"\bseqs\s*\.\s*n\b", "N", e)
    clauses = [c.strip() for c in e.split("&&")]
    n_clauses = [c for c in clauses if re.search(r"\bN\b", c)]
    if not n_clauses:
        return None
    py_expr = " and ".join(n_clauses).replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    if not re.fullmatch(r"[N\d\s<>=!()andor]+", py_expr):
        return None
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {"N": n_val}))  # noqa: S307
    except Exception:
        return None


def find_enclosing_if_conditions(func_body: str, needle_pos: int) -> List[str]:
    """Return enclosing `if (...)` / `else if (...)` condition expressions (and 'ELSE') around `needle_pos`."""
    stack: List[Tuple[int, Optional[str]]] = []
    i = 0
    while i < needle_pos:
        ch = func_body[i]
        if ch == "{":
            back = func_body[max(0, i - 240) : i].rstrip()
            tag: Optional[str] = None
            if back.endswith("else"):
                tag = "ELSE"
            elif back.endswith(")"):
                depth = 0
                open_p = -1
                for k in range(len(back) - 1, -1, -1):
                    if back[k] == ")":
                        depth += 1
                    elif back[k] == "(":
                        depth -= 1
                        if depth == 0:
                            open_p = k
                            break
                if open_p >= 0 and re.search(r"\bif$", back[:open_p].rstrip()):
                    tag = back[open_p + 1 : -1].strip()
            stack.append((i, tag))
        elif ch == "}":
            if stack:
                stack.pop()
        i += 1
    return [tag for _, tag in stack if tag is not None]


def collect_called_helpers(
    body: str,
    all_funcs: Dict[str, FuncDef],
    device_only: bool,
    max_depth: int = 3,
) -> Dict[str, FuncDef]:
    collected: Dict[str, FuncDef] = {}
    frontier = [body]
    for _ in range(max_depth):
        next_frontier: List[str] = []
        for text in frontier:
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^;{]*?>\s*)?\(", text):
                cname = m.group(1)
                if cname in collected:
                    continue
                fd = all_funcs.get(cname)
                if not fd or "__global__" in fd.qualifiers:
                    continue
                if device_only and "__device__" not in fd.qualifiers:
                    continue
                collected[cname] = fd
                next_frontier.append(fd.body)
        if not next_frontier:
            break
        frontier = next_frontier
    return collected


@dataclass
class AuditResult:
    violations: List[str]
    conv4_name: Optional[str] = None
    raw4_name: Optional[str] = None
    conv4_smem: int = 0
    raw4_smem: int = 0

    def codes(self) -> Set[str]:
        out: Set[str] = set()
        for v in self.violations:
            m = re.match(r"^\[([A-Z0-9_]+)\]", v)
            if m:
                out.add(m.group(1))
        return out


def audit_wave_m8b2_source(raw_src: str) -> AuditResult:
    """
    Authoritative static contract auditor for Wave M8-B2 (R1/R2/R3).
    Runs identically on live `gdn_leap.hip`, Golden implementations, and adversarial mutants.
    """
    violations: List[str] = []
    in_musa, guard_errs = compute_musa_guard_per_line(raw_src)
    for ge in guard_errs:
        violations.append(f"[R3_MUSA_GUARD] {ge}")

    clean = strip_comments_preserve_lines(raw_src)
    structs = extract_struct_defs(clean)
    funcs = extract_functions(clean)
    by_name: Dict[str, FuncDef] = {}
    for fd in funcs:
        if fd.name not in by_name or "__global__" in fd.qualifiers:
            by_name[fd.name] = fd

    conv4_cands = [
        fd for fd in funcs
        if "__global__" in fd.qualifiers and re.search(r"conv.*seqs4|seqs4.*conv", fd.name, re.IGNORECASE)
    ]
    raw4_cands = [
        fd for fd in funcs
        if "__global__" in fd.qualifiers
        and re.search(r"raw_fp16.*seqs4|head32_512.*seqs4|seqs4.*raw_fp16|seqs4.*head32", fd.name, re.IGNORECASE)
    ]

    conv4 = conv4_cands[0] if conv4_cands else None
    raw4 = raw4_cands[0] if raw4_cands else None
    fused_fn = by_name.get("leap_q4_gdn_raw_fp16_step_seqs_fused")

    if conv4 is None:
        violations.append("[R2_CONV4_KERNEL] Missing 4-slot conv_norm_gates kernel (*conv*seqs4*)")
    if raw4 is None:
        violations.append("[R2_RAW_FP16_4_KERNEL] Missing 4-slot raw_fp16 head32_512 kernel (*seqs4*)")
    if fused_fn is None:
        violations.append("[R2_DISPATCH_MISSING] Function leap_q4_gdn_raw_fp16_step_seqs_fused not found")

    def _audit_4slot_kernel(
        fd: FuncDef,
        role: str,
        required_stems: Sequence[str],
        expected_lb_pat: str,
        smem_budget_bytes: int,
        require_head32_core: bool,
    ) -> int:
        helpers = collect_called_helpers(fd.body, by_name, device_only=True)
        helpers_no_bsum = {k: v for k, v in helpers.items() if k != "block_sum_128"}
        combined_body = fd.body + "\n" + "\n".join(h.body for h in helpers_no_bsum.values())

        if fd.start_line < len(in_musa) and not in_musa[fd.start_line]:
            violations.append(
                f"[R3_MUSA_GUARD] {role} kernel `{fd.name}` (line {fd.start_line}) not under `#if defined(__MUSA_BUILD__)`"
            )

        params = parse_params(fd.params_raw)
        byval_struct_params: Set[str] = set()
        for ptype, pname in params:
            if re.search(r"\bSeqBatch\b|\bSeqConvBatch\b", ptype):
                violations.append(
                    f"[R1_NO_32SLOT_PARAM] {role} kernel `{fd.name}` takes 32-slot `{ptype} {pname}` by value!"
                )
            if "*" not in ptype and "&" not in ptype:
                base_t = re.sub(r"\b(const|volatile|struct)\b", "", ptype).strip()
                if base_t in structs or re.search(r"Batch4|Seq.*4", base_t):
                    byval_struct_params.add(pname)
                    if re.search(r"\[\s*(?:kMax|32)\s*\]", structs.get(base_t, "")):
                        violations.append(
                            f"[R1_CARRIER_SIZE] Struct `{base_t}` in `{fd.name}` contains 32-slot array!"
                        )

        for hname, hfd in helpers_no_bsum.items():
            h_struct_params: Set[str] = set()
            for ptype, pname in parse_params(hfd.params_raw):
                if "*" not in ptype:
                    base_t = re.sub(r"\b(const|volatile|struct)\b", "", ptype).replace("&", "").strip()
                    if base_t in structs or re.search(r"Batch4|Seq.*4", base_t):
                        h_struct_params.add(pname)
            for hit in find_dynamic_struct_array_indexing(hfd.body, h_struct_params):
                violations.append(
                    f"[R1_DYN_INDEX] Helper `{hname}` (from `{fd.name}`) dynamically indexes struct array: `{hit}`"
                )

        for hit in find_dynamic_struct_array_indexing(fd.body, byval_struct_params):
            violations.append(
                f"[R1_DYN_INDEX] {role} kernel `{fd.name}` dynamically indexes by-value struct array `{hit}` "
                "(triggers MTGPU mp_21 VGPR=248/254 blowup!)"
            )

        for lh in find_local_stack_arrays(combined_body):
            violations.append(
                f"[R1_LOCAL_STACK_ARRAY] {role} kernel `{fd.name}` declares non-__shared__ local array `{lh}` (violates 0 B LMEM!)"
            )

        missing_slots = check_four_slot_field_coverage(combined_body, required_stems)
        if missing_slots:
            violations.append(
                f"[R1_SLOT4_COVERAGE] {role} kernel `{fd.name}` missing 4-slot scalar selection for: {', '.join(missing_slots)}"
            )

        if not fd.launch_bounds or not re.search(expected_lb_pat, fd.launch_bounds):
            violations.append(
                f"[R2_LAUNCH_BOUNDS] {role} kernel `{fd.name}` missing __launch_bounds__({expected_lb_pat}), got `{fd.launch_bounds}`"
            )

        atom_m = re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", combined_body)
        if atom_m:
            violations.append(
                f"[R2_ZERO_ATOMIC] {role} kernel `{fd.name}` contains global atomic `{atom_m.group(0)}`"
            )

        smem_bytes, smem_notes = compute_static_smem_bytes(combined_body)
        for sn in smem_notes:
            violations.append(f"[R2_SMEM_BUDGET] {role} kernel `{fd.name}` {sn}")
        # Wave X2 (CF-06): 0-shfl raw_fp16_4 kernel adds s_red1[kHeadDim] (+512 B explicit) while
        # reclaiming 512 B implicit shuffle SMEM from mp_21 llc (ELF stays 2,644 B <= 3,072 B cliff).
        # Keep strict 2112 B budget when s_red1 is absent so arbitrary SMEM bloat mutants (M11) are still killed.
        is_x2_reclaimed = (
            role == "raw_fp16_4"
            and re.search(r"__shared__\s+float\s+s_red1\s*\[\s*kHeadDim\s*\]\s*;", combined_body) is not None
        )
        effective_budget = smem_budget_bytes + (512 if is_x2_reclaimed else 0)
        if smem_bytes > effective_budget:
            violations.append(
                f"[R2_SMEM_BUDGET] {role} kernel `{fd.name}` static SMEM = {smem_bytes} B > {effective_budget} B"
            )

        guard_m = re.search(
            r"\bif\s*\(\s*(?:(?:int\s*\(\s*blockIdx\.y\s*\)|blockIdx\.y|[A-Za-z_]\w*)\s*>=\s*[A-Za-z_][\w\.]*|"
            r"[A-Za-z_][\w\.]*\s*<=\s*(?:int\s*\(\s*blockIdx\.y\s*\)|blockIdx\.y|[A-Za-z_]\w*))\s*\)\s*return\s*;",
            fd.body,
        )
        if not guard_m:
            violations.append(f"[R2_OOB_GUARD] {role} kernel `{fd.name}` missing `if (s >= n) return;` OOB guard")
        else:
            first_for = fd.body.find("for (")
            if first_for == -1:
                first_for = fd.body.find("for(")
            if first_for >= 0 and guard_m.start() > first_for:
                violations.append(f"[R2_OOB_GUARD] {role} kernel `{fd.name}` OOB guard appears after loop start!")

        has_1pass_core = (
            "raw_fp16_dot8_decay_save" in combined_body
            and "raw_fp16_update8_dotq_from_f" in combined_body
        )
        has_streaming_m10_core = (
            "raw_fp16_dot8_decay" in combined_body
            and "raw_fp16_update8_dotq" in combined_body
            and "float4" in combined_body
            and "__floats2half2_rn" in combined_body
        )
        if require_head32_core and not (has_1pass_core or has_streaming_m10_core):
            violations.append(
                f"[R2_RAW_FP16_CORE_REUSE] {role} kernel `{fd.name}` does not reuse 1-pass or M10-A2 streaming float4 core"
            )
        return smem_bytes

    conv4_smem = 0
    raw4_smem = 0

    if conv4 is not None:
        conv4_smem = _audit_4slot_kernel(
            conv4, "conv4", ("first", "rows", "past", "snap"), r"kHeadDim|128", 64, False
        )
        c_helpers = collect_called_helpers(conv4.body, by_name, device_only=True)
        c_all = conv4.body + "\n" + "\n".join(h.body for h in c_helpers.values())
        shift_m = re.search(r"s0\s*=\s*s1\s*;\s*s1\s*=\s*s2\s*;\s*s2\s*=\s*x\s*;", c_all)
        snap_if_m = re.search(
            r"\bif\s*\([^)]*r\s*==\s*0[^)]*&&[^)]*snap[^)]*\)|\bif\s*\([^)]*snap[^)]*&&[^)]*r\s*==\s*0[^)]*\)",
            c_all,
        )
        if not shift_m:
            violations.append(f"[R3_SNAP_ORDER] conv4 `{conv4.name}` missing shift `s0=s1; s1=s2; s2=x;`")
        if not snap_if_m:
            violations.append(f"[R3_SNAP_ORDER] conv4 `{conv4.name}` missing `if (r == 0 && snap)` guard")
        elif shift_m and snap_if_m.start() < shift_m.start():
            violations.append(
                f"[R3_SNAP_ORDER] conv4 `{conv4.name}` writes conv_snap BEFORE shifting `s0=s1; s1=s2; s2=x;`!"
            )
        if "leap_gdn_gate_from" not in c_all or "dev_sigmoid" not in c_all:
            violations.append(f"[R2_CONV4_KERNEL] conv4 `{conv4.name}` missing dev_sigmoid or leap_gdn_gate_from")

    if raw4 is not None:
        raw4_smem = _audit_4slot_kernel(
            raw4, "raw_fp16_4", ("first", "rows", "state", "snap"), r"512", 2112, True
        )
        r_helpers = collect_called_helpers(raw4.body, by_name, device_only=True)
        r_all = raw4.body + "\n" + "\n".join(h.body for h in r_helpers.values())

        if not re.search(r"\bbool\s+WRITE_Q8\b", raw4.template_hdr):
            violations.append(f"[R3_WRITE_Q8_SPEC] raw_fp16_4 `{raw4.name}` must template on `bool WRITE_Q8`")
        q8_blocks, outside_q8 = extract_if_constexpr_blocks(r_all, "WRITE_Q8")
        if not q8_blocks:
            violations.append(f"[R3_WRITE_Q8_SPEC] `{raw4.name}` missing `if constexpr (WRITE_Q8)` guard")
        else:
            if "q8_1_quant" in outside_q8:
                violations.append(f"[R3_WRITE_Q8_SPEC] `q8_1_quant` leaks outside `if constexpr (WRITE_Q8)`!")
            if "q8_1_quant" not in "\n".join(q8_blocks):
                violations.append(f"[R3_WRITE_Q8_SPEC] `if constexpr (WRITE_Q8)` missing `q8_1_quant`")
            off_pat = re.compile(
                r"static_cast\s*<\s*LeapQ8Block\s*\*\s*>\s*\(\s*out_q8\s*\)\s*\+\s*\(?\s*"
                r"(?:(?:std::)?size_t\s*\(\s*first\s*\)|static_cast\s*<\s*(?:std::)?size_t\s*>\s*\(\s*first\s*\)|first)\s*"
                r"\*\s*d_inner\s*\)?\s*/\s*32"
            )
            if not off_pat.search(r_all):
                violations.append(
                    f"[R3_WRITE_Q8_OFFSET] `{raw4.name}` missing `(size_t(first) * d_inner) / 32` LeapQ8Block* offset!"
                )
            if not re.search(r"\bout_q8\s*\?|\bif\s*\(\s*(?:q8_p|out_q8)\b", r_all):
                violations.append(f"[R3_WRITE_Q8_NULL_GUARD] `{raw4.name}` missing null guard on out_q8 / q8_p")

        if not re.search(r"snap\w*\s*\?\s*1u\s*:\s*0u", r_all):
            violations.append(f"[R3_SNAP_SAFETY] `{raw4.name}` missing `snap ? 1u : 0u` snaps flag")
        # Handle `std::size_t` double-colons safely before matching ternary `: nullptr`
        if not re.search(
            r"snap\w*\s*\?\s*\(?\s*snap\w*\s*\+(?:(?!:\s*nullptr).)*?\bkRawFp16HeadFloats\b(?:(?!:\s*nullptr).)*?:\s*nullptr",
            r_all,
            re.DOTALL,
        ):
            violations.append(
                f"[R3_SNAP_SAFETY] `{raw4.name}` missing null-guarded `snap ? (snap + h * kRawFp16HeadFloats) : nullptr`"
            )

    # --- Audit host dispatcher leap_q4_gdn_raw_fp16_step_seqs_fused ---
    if fused_fn is not None:
        if fused_fn.start_line < len(in_musa) and not in_musa[fused_fn.start_line]:
            violations.append(
                f"[R3_MUSA_GUARD] `leap_q4_gdn_raw_fp16_step_seqs_fused` (line {fused_fn.start_line}) not under __MUSA_BUILD__"
            )

        fbody = fused_fn.body
        has_conv32 = bool(re.search(r"\bleap_q4_conv_norm_gates_seqs_kernel\s*<[^>]*>\s*<<<", fbody))
        has_raw32_t = bool(
            re.search(r"\bleap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<\s*true\s*,\s*false\s*,\s*true\s*>\s*<<<", fbody)
        )
        has_raw32_f = bool(
            re.search(r"\bleap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<\s*true\s*,\s*false\s*,\s*false\s*>\s*<<<", fbody)
        )
        if not (has_conv32 and has_raw32_t and has_raw32_f):
            violations.append(
                "[R2_FALLBACK_32SLOT] `step_seqs_fused` missing complete 32-slot fallback for n > 4 "
                f"(conv32={has_conv32}, raw32_q8T={has_raw32_t}, raw32_q8F={has_raw32_f})"
            )

        conv4_launch_m = re.search(rf"\b{re.escape(conv4.name)}\b[^;]*<<<", fbody) if conv4 else None
        raw4_launches = list(re.finditer(rf"\b{re.escape(raw4.name)}\s*<([^>]*)>\s*<<<", fbody)) if raw4 else []

        if conv4 is not None and conv4_launch_m is None:
            violations.append(f"[R2_DISPATCH_MISSING] `step_seqs_fused` never launches conv4 `{conv4.name}`")
        if raw4 is not None and not raw4_launches:
            violations.append(f"[R2_DISPATCH_MISSING] `step_seqs_fused` never launches raw_fp16_4 `{raw4.name}`")

        if raw4_launches:
            targs = [m.group(1) for m in raw4_launches]
            if not (any(re.search(r"\btrue\b", t) for t in targs) and any(re.search(r"\bfalse\b", t) for t in targs)):
                violations.append(
                    f"[R3_WRITE_Q8_DISPATCH] `step_seqs_fused` must dispatch both WRITE_Q8=true and WRITE_Q8=false for `{raw4.name}`"
                )

        def _check_launch_n_range(launch_pos: int, label: str) -> None:
            bool_vars = extract_local_bool_vars(fbody, launch_pos)
            conds = find_enclosing_if_conditions(fbody, launch_pos)
            expanded = [expand_bool_vars(c, bool_vars) for c in conds if c != "ELSE"]
            n_eval_ok = False
            saw_n_cond = False
            for c in expanded:
                if not re.search(r"\bseqs\s*\.\s*n\b", c):
                    continue
                saw_n_cond = True
                vals = {nv: eval_dispatch_n_condition(c, nv) for nv in (2, 3, 4, 5, 32)}
                if any(v is None for v in vals.values()):
                    continue
                if vals[2] is True and vals[3] is True and vals[4] is True and vals[5] is False and vals[32] is False:
                    n_eval_ok = True
                else:
                    violations.append(
                        f"[R2_DISPATCH_RANGE] {label} guard `{c}` has wrong seqs.n range {vals} "
                        "(must be True on {2,3,4} and False on {5,32}!)"
                    )
                    return
            if not saw_n_cond or not n_eval_ok:
                violations.append(
                    f"[R2_DISPATCH_RANGE] {label} launch not guarded by valid `seqs.n in [2,4]` predicate (enclosing={conds}, expanded={expanded})"
                )

        if conv4_launch_m is not None:
            _check_launch_n_range(conv4_launch_m.start(), "conv4")
            conv4_conds = find_enclosing_if_conditions(fbody, conv4_launch_m.start())
            if any("split_mode" in c for c in conv4_conds):
                violations.append(
                    f"[R2_CONV4_DISPATCH_ALL_SPLIT] conv4 gated by split_mode ({conv4_conds}); must run for ALL split_mode!"
                )
            split_if_m = re.search(r"\bif\s*\(\s*split_mode\s*>\s*0\s*\)", fbody)
            if split_if_m and conv4_launch_m.start() > split_if_m.start():
                violations.append(
                    "[R2_CONV4_DISPATCH_ALL_SPLIT] conv4 launch appears AFTER `if (split_mode > 0)`; "
                    "must dispatch conv4 unconditionally before split_mode branching!"
                )

        if raw4_launches:
            _check_launch_n_range(raw4_launches[0].start(), "raw_fp16_4")
            r_conds = find_enclosing_if_conditions(fbody, raw4_launches[0].start())
            if any(re.search(r"split_mode\s*>\s*0", c) for c in r_conds):
                violations.append("[R2_RAW_FP16_4_SPLIT_GUARD] raw_fp16_4 placed inside `split_mode > 0` branch!")

        # Check unused-slot zero/null init across dispatcher + called pack helpers + struct defaults
        if conv4_launch_m is not None or raw4_launches:
            pack_helpers = collect_called_helpers(fbody, by_name, device_only=False, max_depth=2)
            pack_text = fbody + "\n" + "\n".join(h.body for h in pack_helpers.values())
            has_value_init = bool(
                re.search(r"(?:SeqBatch4|SeqConvBatch4)\w*\s+[A-Za-z_]\w*\s*(?:\{\s*\}|=\s*\{\s*\})", pack_text)
                or re.search(r"seqs\.n\s*>\s*[1-3]\s*\?[^:]+:\s*(?:0|nullptr)", pack_text)
                or re.search(r"[1-3]\s*<\s*seqs\.n\s*\?[^:]+:\s*(?:0|nullptr)", pack_text)
            )
            # Also accept if both carrier structs explicitly default-initialize all members (`= 0` / `= nullptr` / `= {}`)
            sb4_def = structs.get("SeqBatch4", "")
            sc4_def = structs.get("SeqConvBatch4", "")
            struct_defaults_ok = bool(
                sb4_def and sc4_def
                and re.search(r"=\s*(?:nullptr|\{\s*\})", sb4_def)
                and re.search(r"=\s*(?:nullptr|\{\s*\})", sc4_def)
                and not re.search(r"float\s*\*\s*[A-Za-z_]\w*(?:\[[^\]]+\])?\s*;", sb4_def)
                and not re.search(r"float\s*\*\s*[A-Za-z_]\w*(?:\[[^\]]+\])?\s*;", sc4_def)
            )
            if not (has_value_init or struct_defaults_ok):
                violations.append(
                    "[R2_UNUSED_SLOT_ZERO] `step_seqs_fused` (and pack helpers) do not zero/null unused 4-slot carrier entries!"
                )

            # R2_PACK4_COMPLETENESS: host packing MUST copy all 4 slots {0,1,2,3} & all fields
            # (first, rows, state, snap, past, conv_snap) without dropping slot 3 or aliasing [2] into slot 3.
            def _has_loop_pack(txt: str, stems: Sequence[str]) -> bool:
                return all(
                    re.search(rf"\.\s*{st}\s*\[\s*[A-Za-z_]\w*\s*\]\s*=\s*[^;]*\.\s*{st}\s*\[\s*[A-Za-z_]\w*\s*\]", txt)
                    for st in stems
                )

            def _missing_flat_pack(txt: str, stems: Sequence[str]) -> List[str]:
                miss: List[str] = []
                for st in stems:
                    for k in range(4):
                        # Require `<dst>.<st>_?<k> = ... .<st>[<k>]` (rejects aliasing `state3 = s.state[2]`)
                        pat_flat = re.compile(
                            rf"\.\s*{st}_?{k}\s*=\s*[^;]*\.\s*{st}\s*\[\s*{k}[uUlL]?\s*\]"
                        )
                        pat_arr = re.compile(
                            rf"\.\s*{st}\s*\[\s*{k}[uUlL]?\s*\]\s*=\s*[^;]*\.\s*{st}\s*\[\s*{k}[uUlL]?\s*\]"
                        )
                        if not (pat_flat.search(txt) or pat_arr.search(txt)):
                            miss.append(f"{st}[{k}]")
                return miss

            all_pack_stems = ("first", "rows", "state", "snap", "past")
            if not _has_loop_pack(pack_text, all_pack_stems):
                # If dedicated pack helpers exist, audit each independently so dropping state.snap3 isn't masked by conv.snap3
                seq_pack_fn = next((h for name, h in pack_helpers.items() if "seq_batch4" in name or "seq4" in name and "conv" not in name), None)
                conv_pack_fn = next((h for name, h in pack_helpers.items() if "conv_batch4" in name or "conv4" in name), None)
                if seq_pack_fn is not None and not _has_loop_pack(seq_pack_fn.body, ("first", "rows", "state", "snap")):
                    m_seq = _missing_flat_pack(seq_pack_fn.body, ("first", "rows", "state", "snap"))
                    if m_seq:
                        violations.append(
                            f"[R2_PACK4_COMPLETENESS] `{seq_pack_fn.name}` missing/aliased 4-slot pack fields: {', '.join(m_seq)}"
                        )
                if conv_pack_fn is not None and not _has_loop_pack(conv_pack_fn.body, ("past", "snap")):
                    m_conv = _missing_flat_pack(conv_pack_fn.body, ("past", "snap"))
                    if m_conv:
                        violations.append(
                            f"[R2_PACK4_COMPLETENESS] `{conv_pack_fn.name}` missing/aliased 4-slot conv pack fields: {', '.join(m_conv)}"
                        )
                if seq_pack_fn is None or conv_pack_fn is None:
                    m_all = _missing_flat_pack(pack_text, all_pack_stems)
                    if m_all:
                        violations.append(
                            f"[R2_PACK4_COMPLETENESS] `step_seqs_fused` host pack missing/aliased 4-slot fields: {', '.join(m_all)}"
                        )

    return AuditResult(
        violations=violations,
        conv4_name=conv4.name if conv4 else None,
        raw4_name=raw4.name if raw4 else None,
        conv4_smem=conv4_smem,
        raw4_smem=raw4_smem,
    )


# =============================================================================
# 3. Bit-Exact Behavioral Oracle (32-Slot Reference vs 4-Slot Scalar Selector)
# =============================================================================

@dataclass
class GdnSeqsBuffers:
    qkv_gate: List[float]
    beta_alpha: List[float]
    conv_w: List[float]
    dt: List[float]
    a: List[float]
    o_norm: List[float]
    past: List[List[float]]
    past_snap: List[Optional[List[float]]]
    state_fp16: List[List[int]]
    state_snap: List[Optional[List[int]]]
    qkv_tmp: List[float]
    alpha_tmp: List[float]
    beta_tmp: List[float]
    out: List[float]
    out_q8: Optional[List[Tuple[int, int, Tuple[int, ...]]]]
    oob_canary: List[int]

    def clone(self) -> "GdnSeqsBuffers":
        return GdnSeqsBuffers(
            qkv_gate=list(self.qkv_gate),
            beta_alpha=list(self.beta_alpha),
            conv_w=list(self.conv_w),
            dt=list(self.dt),
            a=list(self.a),
            o_norm=list(self.o_norm),
            past=[list(p) for p in self.past],
            past_snap=[list(p) if p is not None else None for p in self.past_snap],
            state_fp16=[list(s) for s in self.state_fp16],
            state_snap=[list(s) if s is not None else None for s in self.state_snap],
            qkv_tmp=list(self.qkv_tmp),
            alpha_tmp=list(self.alpha_tmp),
            beta_tmp=list(self.beta_tmp),
            out=list(self.out),
            out_q8=list(self.out_q8) if self.out_q8 is not None else None,
            oob_canary=list(self.oob_canary),
        )


@dataclass(frozen=True)
class SeqSpec:
    first: int
    rows: int
    has_conv_snap: bool
    has_state_snap: bool


class _DeterministicRng:
    def __init__(self, seed: int) -> None:
        self.s = (seed * 1103515245 + 12345) & 0x7FFFFFFF

    def u32(self) -> int:
        self.s = (self.s * 1103515245 + 12345) & 0x7FFFFFFF
        return self.s

    def uniform(self, lo: float, hi: float) -> float:
        return f32(lo + (hi - lo) * (self.u32() / 2147483647.0))


def build_gdn_fixture(
    seq_specs: Sequence[SeqSpec],
    k_heads: int,
    v_heads: int,
    write_q8: bool,
    numeric_profile: str,
    seed: int,
) -> Tuple[GdnSeqsBuffers, int]:
    rng = _DeterministicRng(seed)
    conv_heads = 2 * k_heads + v_heads
    conv_dim = conv_heads * HEAD_DIM
    d_inner = v_heads * HEAD_DIM
    qg_stride = conv_dim + d_inner
    total_rows = max(sp.first + sp.rows for sp in seq_specs) + 1

    def _gen_val(kind: str) -> float:
        if numeric_profile == "zero_and_neg":
            r = rng.u32() % 5
            if r == 0:
                return 0.0
            if r == 1:
                return -0.0
            return rng.uniform(-1.5, -0.05)
        if numeric_profile == "extreme_gate_gt20":
            if kind == "alpha":
                return rng.uniform(21.0, 28.0) if (rng.u32() & 1) else rng.uniform(-18.0, 2.0)
            if kind == "a":
                return rng.uniform(-0.08, -0.01)
            return rng.uniform(-2.0, 2.0)
        if numeric_profile == "subnormal_fp16":
            return rng.uniform(-8e-5, 8e-5) if kind == "state" else rng.uniform(-0.25, 0.25)
        if kind == "a":
            return rng.uniform(-0.3, -0.02)
        if kind == "state":
            return rng.uniform(-0.4, 0.4)
        return rng.uniform(-1.2, 1.2)

    canary_f = bits_to_f32(CANARY_F32_BITS)
    qkv_gate = [canary_f] * (total_rows * qg_stride)
    beta_alpha = [canary_f] * (total_rows * 2 * v_heads)
    for sp in seq_specs:
        for r in range(sp.rows):
            row = sp.first + r
            base_qg = row * qg_stride
            for i in range(qg_stride):
                qkv_gate[base_qg + i] = _gen_val("qg")
            base_ba = row * (2 * v_heads)
            for h in range(v_heads):
                beta_alpha[base_ba + h] = _gen_val("beta")
                beta_alpha[base_ba + v_heads + h] = _gen_val("alpha")

    conv_w = [_gen_val("w") for _ in range(conv_dim * 4)]
    dt = [_gen_val("dt") for _ in range(v_heads)]
    a = [_gen_val("a") for _ in range(v_heads)]
    o_norm = [rng.uniform(0.4, 1.6) for _ in range(HEAD_DIM)]
    head_elems = HEAD_DIM * HEAD_DIM

    past = [[_gen_val("past") for _ in range(conv_dim * 3)] for _ in seq_specs]
    past_snap = [[canary_f] * (conv_dim * 3) if sp.has_conv_snap else None for sp in seq_specs]
    state_fp16 = [
        [f32_to_f16_rn_u16(_gen_val("state")) for _ in range(v_heads * head_elems)]
        for _ in seq_specs
    ]
    state_snap = [[CANARY_U16] * (v_heads * head_elems) if sp.has_state_snap else None for sp in seq_specs]
    q8_canary_blk = (CANARY_U16, CANARY_U16, (CANARY_I8,) * 32)

    return (
        GdnSeqsBuffers(
            qkv_gate=qkv_gate,
            beta_alpha=beta_alpha,
            conv_w=conv_w,
            dt=dt,
            a=a,
            o_norm=o_norm,
            past=past,
            past_snap=past_snap,
            state_fp16=state_fp16,
            state_snap=state_snap,
            qkv_tmp=[canary_f] * (total_rows * conv_dim),
            alpha_tmp=[canary_f] * (total_rows * v_heads),
            beta_tmp=[canary_f] * (total_rows * v_heads),
            out=[canary_f] * (total_rows * d_inner),
            out_q8=[q8_canary_blk] * ((total_rows * d_inner) // 32) if write_q8 else None,
            oob_canary=[CANARY_U16] * 16,
        ),
        total_rows,
    )


def _run_conv_single_seq(
    bufs: GdnSeqsBuffers,
    first: int,
    cnt: int,
    past_buf: List[float],
    snap_buf: Optional[List[float]],
    k_heads: int,
    v_heads: int,
    norm_eps: float,
    fault: Optional[str] = None,
) -> None:
    conv_heads = 2 * k_heads + v_heads
    conv_dim = conv_heads * HEAD_DIM
    qg_stride = conv_dim + v_heads * HEAD_DIM
    q_scale = f32_div(1.0, f32_sqrt(float(HEAD_DIM)))

    for g in range(conv_heads):
        c0 = g * HEAD_DIM
        s0 = [past_buf[3 * (c0 + tid) + 0] for tid in range(HEAD_DIM)]
        s1 = [past_buf[3 * (c0 + tid) + 1] for tid in range(HEAD_DIM)]
        s2 = [past_buf[3 * (c0 + tid) + 2] for tid in range(HEAD_DIM)]
        for r in range(cnt):
            row = first + r
            acts = [0.0] * HEAD_DIM
            qg_row = row * qg_stride + c0
            for tid in range(HEAD_DIM):
                c = c0 + tid
                x = bufs.qkv_gate[qg_row + tid]
                w_off = 4 * c
                y = f32_add(
                    f32_add(
                        f32_add(f32_mul(s0[tid], bufs.conv_w[w_off]), f32_mul(s1[tid], bufs.conv_w[w_off + 1])),
                        f32_mul(s2[tid], bufs.conv_w[w_off + 2]),
                    ),
                    f32_mul(x, bufs.conv_w[w_off + 3]),
                )
                acts[tid] = f32_mul(y, dev_sigmoid(y))
                if fault == "conv_snap_before_shift" and r == 0 and snap_buf is not None:
                    snap_buf[3 * c : 3 * c + 3] = [s0[tid], s1[tid], s2[tid]]
                s0[tid], s1[tid], s2[tid] = s1[tid], s2[tid], x
                if fault != "conv_snap_before_shift" and r == 0 and snap_buf is not None:
                    snap_buf[3 * c : 3 * c + 3] = [s0[tid], s1[tid], s2[tid]]
            dst_row = row * conv_dim + c0
            if g < k_heads:
                sq = block_sum_128_musa([f32_mul(a_i, a_i) for a_i in acts])
                denom = f32_sqrt(f32_add(sq, norm_eps))
                for tid in range(HEAD_DIM):
                    bufs.qkv_tmp[dst_row + tid] = f32_mul(f32_div(acts[tid], denom), q_scale)
            elif g < 2 * k_heads:
                sq = block_sum_128_musa([f32_mul(a_i, a_i) for a_i in acts])
                denom = f32_sqrt(f32_add(sq, norm_eps))
                for tid in range(HEAD_DIM):
                    bufs.qkv_tmp[dst_row + tid] = f32_div(acts[tid], denom)
            else:
                bufs.qkv_tmp[dst_row : dst_row + HEAD_DIM] = acts
                h = g - 2 * k_heads
                src_at = row * (2 * v_heads) + h
                dst_at = row * v_heads + h
                gv = f32_add(bufs.beta_alpha[v_heads + src_at], bufs.dt[h])
                sp_v = gv if gv > 20.0 else f32_log(f32_add(1.0, f32_exp(gv)))
                bufs.alpha_tmp[dst_at] = f32_exp(f32_mul(sp_v, bufs.a[h]))
                bufs.beta_tmp[dst_at] = dev_sigmoid(bufs.beta_alpha[src_at])
        for tid in range(HEAD_DIM):
            c = c0 + tid
            past_buf[3 * c : 3 * c + 3] = [s0[tid], s1[tid], s2[tid]]


def _run_raw_fp16_single_seq(
    bufs: GdnSeqsBuffers,
    first: int,
    cnt: int,
    state_buf: List[int],
    snap_buf: Optional[List[int]],
    k_heads: int,
    v_heads: int,
    norm_eps: float,
    output_sigmoid: bool,
    write_q8: bool,
    fault: Optional[str] = None,
) -> None:
    row_n = (2 * k_heads + v_heads) * HEAD_DIM
    d_inner = v_heads * HEAD_DIM
    qg_stride = row_n + d_inner
    head_elems = HEAD_DIM * HEAD_DIM
    snaps = 1 if snap_buf is not None else 0
    lut = _F16_TO_F32_LUT
    pack_f = _F32.pack
    unpack_f = _F32.unpack

    for h in range(v_heads):
        hk = h % k_heads
        st_off = h * head_elems
        st = state_buf[st_off : st_off + head_elems]
        for t in range(cnt):
            row_idx = first + t
            qkv_base = row_idx * row_n
            s_q = bufs.qkv_tmp[qkv_base + hk * HEAD_DIM : qkv_base + (hk + 1) * HEAD_DIM]
            s_k = bufs.qkv_tmp[qkv_base + (hk + k_heads) * HEAD_DIM : qkv_base + (hk + k_heads + 1) * HEAD_DIM]
            s_v = bufs.qkv_tmp[qkv_base + (2 * k_heads + h) * HEAD_DIM : qkv_base + (2 * k_heads + h + 1) * HEAD_DIM]
            dc = bufs.alpha_tmp[row_idx * v_heads + h]
            sh = bufs.beta_tmp[row_idx * v_heads + h]

            s_out = [0.0] * HEAD_DIM
            for r_row in range(HEAD_DIM):
                r_base = r_row * HEAD_DIM
                f_dec = [0.0] * HEAD_DIM
                lp0 = lp1 = lp2 = lp3 = 0.0
                for g_lane in range(4):
                    p_sum = 0.0
                    for p_chunk in range(4):
                        k0 = (p_chunk * 4 + g_lane) * 8
                        rb = r_base + k0
                        f0 = unpack_f(pack_f(lut[st[rb]] * dc))[0]
                        f1 = unpack_f(pack_f(lut[st[rb + 1]] * dc))[0]
                        f2 = unpack_f(pack_f(lut[st[rb + 2]] * dc))[0]
                        f3 = unpack_f(pack_f(lut[st[rb + 3]] * dc))[0]
                        f4 = unpack_f(pack_f(lut[st[rb + 4]] * dc))[0]
                        f5 = unpack_f(pack_f(lut[st[rb + 5]] * dc))[0]
                        f6 = unpack_f(pack_f(lut[st[rb + 6]] * dc))[0]
                        f7 = unpack_f(pack_f(lut[st[rb + 7]] * dc))[0]
                        f_dec[k0 : k0 + 8] = (f0, f1, f2, f3, f4, f5, f6, f7)
                        dot = unpack_f(pack_f(f0 * s_k[k0]))[0]
                        dot = unpack_f(pack_f(f1 * s_k[k0 + 1] + dot))[0]
                        dot = unpack_f(pack_f(f2 * s_k[k0 + 2] + dot))[0]
                        dot = unpack_f(pack_f(f3 * s_k[k0 + 3] + dot))[0]
                        dot = unpack_f(pack_f(f4 * s_k[k0 + 4] + dot))[0]
                        dot = unpack_f(pack_f(f5 * s_k[k0 + 5] + dot))[0]
                        dot = unpack_f(pack_f(f6 * s_k[k0 + 6] + dot))[0]
                        dot = unpack_f(pack_f(f7 * s_k[k0 + 7] + dot))[0]
                        p_sum = unpack_f(pack_f(p_sum + dot))[0]
                    if g_lane == 0:
                        lp0 = p_sum
                    elif g_lane == 1:
                        lp1 = p_sum
                    elif g_lane == 2:
                        lp2 = p_sum
                    else:
                        lp3 = p_sum
                pred = f32_add(f32_add(lp0, lp1), f32_add(lp2, lp3))
                delta = f32_mul(f32_sub(s_v[r_row], pred), sh)

                lo0 = lo1 = lo2 = lo3 = 0.0
                for g_lane in range(4):
                    o_acc = 0.0
                    for p_chunk in range(4):
                        k0 = (p_chunk * 4 + g_lane) * 8
                        rb = r_base + k0
                        for j in range(8):
                            nj = unpack_f(pack_f(delta * s_k[k0 + j] + f_dec[k0 + j]))[0]
                            o_acc = unpack_f(pack_f(nj * s_q[k0 + j] + o_acc))[0]
                            st[rb + j] = f32_to_f16_rn_u16(nj)
                    if g_lane == 0:
                        lo0 = o_acc
                    elif g_lane == 1:
                        lo1 = o_acc
                    elif g_lane == 2:
                        lo2 = o_acc
                    else:
                        lo3 = o_acc
                s_out[r_row] = f32_add(f32_add(lo0, lo1), f32_add(lo2, lo3))

            w_sums = [0.0] * 4
            for w in range(4):
                arr = [f32_mul(s_out[w * 32 + i], s_out[w * 32 + i]) for i in range(32)]
                for step in (16, 8, 4, 2, 1):
                    arr = [f32_add(arr[i], arr[i ^ step]) for i in range(32)]
                w_sums[w] = arr[0]
            o_sum = f32_add(f32_add(w_sums[0], w_sums[1]), f32_add(w_sums[2], w_sums[3]))
            inv_rms = f32_rsqrt(f32_add(f32_div(o_sum, float(HEAD_DIM)), norm_eps))

            z_base = row_idx * qg_stride + row_n + h * HEAD_DIM
            out_base = row_idx * d_inner + h * HEAD_DIM
            vals = [0.0] * HEAD_DIM
            for tid in range(HEAD_DIM):
                v = f32_mul(
                    f32_mul(f32_mul(s_out[tid], inv_rms), bufs.o_norm[tid]),
                    dev_output_gate(bufs.qkv_gate[z_base + tid], output_sigmoid),
                )
                bufs.out[out_base + tid] = v
                vals[tid] = v

            if write_q8 and bufs.out_q8 is not None:
                q8_row_blk = (
                    (t * d_inner + h * HEAD_DIM) // 32
                    if fault == "q8_missing_first_offset"
                    else out_base // 32
                )
                for b in range(4):
                    bufs.out_q8[q8_row_blk + b] = q8_1_quant_block(vals[b * 32 : (b + 1) * 32])

            snap_row_cond = (t == 0) if fault != "state_snap_wrong_row" else (t == cnt - 1)
            if snap_buf is not None and snaps == 1 and snap_row_cond:
                snap_buf[st_off : st_off + head_elems] = list(st)

        state_buf[st_off : st_off + head_elems] = st


def run_gdn_seqs_reference_32slot(
    bufs: GdnSeqsBuffers,
    seq_specs: Sequence[SeqSpec],
    k_heads: int,
    v_heads: int,
    norm_eps: float,
    output_sigmoid: bool,
    write_q8: bool,
    oob_extra_y: int = 0,
) -> Tuple[str, int, int]:
    n = len(seq_specs)
    conv_snaps = state_snaps = 0
    for s in range(n + oob_extra_y):
        if s >= n:
            continue
        sp = seq_specs[s]
        _run_conv_single_seq(bufs, sp.first, sp.rows, bufs.past[s], bufs.past_snap[s], k_heads, v_heads, norm_eps)
        if bufs.past_snap[s] is not None and sp.rows > 0:
            conv_snaps += 1
    for s in range(n + oob_extra_y):
        if s >= n:
            continue
        sp = seq_specs[s]
        _run_raw_fp16_single_seq(
            bufs, sp.first, sp.rows, bufs.state_fp16[s], bufs.state_snap[s],
            k_heads, v_heads, norm_eps, output_sigmoid, write_q8,
        )
        if bufs.state_snap[s] is not None and sp.rows > 0:
            state_snaps += 1
    return "32slot", conv_snaps, state_snaps


def run_gdn_seqs_wave_m8b2(
    bufs: GdnSeqsBuffers,
    seq_specs: Sequence[SeqSpec],
    k_heads: int,
    v_heads: int,
    norm_eps: float,
    output_sigmoid: bool,
    write_q8: bool,
    oob_extra_y: int = 0,
    fault: Optional[str] = None,
) -> Tuple[str, int, int]:
    n = len(seq_specs)
    # Matches live step_seqs_fused: after (n==1 && rows==1) early return, n <= 4 takes 4-slot scalar path
    use_4slot = (1 <= n <= 4) if fault != "dispatch_lt4" else (1 <= n < 4)
    if not use_4slot:
        return run_gdn_seqs_reference_32slot(
            bufs, seq_specs, k_heads, v_heads, norm_eps, output_sigmoid, write_q8, oob_extra_y
        )

    first_c = [seq_specs[i].first if i < n else 0 for i in range(4)]
    rows_c = [seq_specs[i].rows if i < n else 0 for i in range(4)]
    past_c: List[Optional[List[float]]] = [bufs.past[i] if i < n else None for i in range(4)]
    psnap_c: List[Optional[List[float]]] = [
        (None if fault == "drop_snap_copy" else bufs.past_snap[i]) if i < n else None for i in range(4)
    ]
    state_c: List[Optional[List[int]]] = [bufs.state_fp16[i] if i < n else None for i in range(4)]
    ssnap_c: List[Optional[List[int]]] = [
        (None if fault == "drop_snap_copy" else bufs.state_snap[i]) if i < n else None for i in range(4)
    ]

    def _select4(s: int):
        if s == 0:
            return first_c[0], rows_c[0], past_c[0], psnap_c[0], state_c[0], ssnap_c[0]
        if s == 1:
            return first_c[1], rows_c[1], past_c[1], psnap_c[1], state_c[1], ssnap_c[1]
        if s == 2:
            return first_c[2], rows_c[2], past_c[2], psnap_c[2], state_c[2], ssnap_c[2]
        if fault == "missing_case3":
            return first_c[0], rows_c[0], past_c[0], psnap_c[0], state_c[0], ssnap_c[0]
        return first_c[3], rows_c[3], past_c[3], psnap_c[3], state_c[3], ssnap_c[3]

    conv_snaps = state_snaps = 0
    for s in range(n + oob_extra_y):
        if s >= n:
            if fault == "missing_oob_guard":
                bufs.oob_canary[s % len(bufs.oob_canary)] = 0xDEAD
            continue
        first, cnt, pb, psb, _, _ = _select4(s)
        assert pb is not None
        _run_conv_single_seq(bufs, first, cnt, pb, psb, k_heads, v_heads, norm_eps, fault=fault)
        if psb is not None and cnt > 0:
            conv_snaps += 1

    for s in range(n + oob_extra_y):
        if s >= n:
            if fault == "missing_oob_guard":
                bufs.oob_canary[s % len(bufs.oob_canary)] = 0xDEAD
            continue
        first, cnt, _, _, sb, ssb = _select4(s)
        assert sb is not None
        _run_raw_fp16_single_seq(
            bufs, first, cnt, sb, ssb,
            k_heads, v_heads, norm_eps, output_sigmoid, write_q8, fault=fault,
        )
        if ssb is not None and cnt > 0:
            state_snaps += 1

    return "4slot", conv_snaps, state_snaps


def compare_buffers_0ulp(a: GdnSeqsBuffers, b: GdnSeqsBuffers) -> List[str]:
    diffs: List[str] = []

    def _cmp_f32(name: str, xs: Sequence[float], ys: Sequence[float]) -> None:
        if len(xs) != len(ys):
            diffs.append(f"{name}: len {len(xs)} != {len(ys)}")
            return
        for i, (u, v) in enumerate(zip(xs, ys)):
            if f32_bits(u) != f32_bits(v):
                diffs.append(f"{name}[{i}]: 0x{f32_bits(u):08x} != 0x{f32_bits(v):08x}")
                return

    _cmp_f32("qkv_tmp", a.qkv_tmp, b.qkv_tmp)
    _cmp_f32("alpha_tmp", a.alpha_tmp, b.alpha_tmp)
    _cmp_f32("beta_tmp", a.beta_tmp, b.beta_tmp)
    _cmp_f32("out", a.out, b.out)
    for idx, (pa, pb) in enumerate(zip(a.past, b.past)):
        _cmp_f32(f"past[{idx}]", pa, pb)
    for idx, (sa, sb) in enumerate(zip(a.past_snap, b.past_snap)):
        if (sa is None) != (sb is None):
            diffs.append(f"past_snap[{idx}]: None mismatch")
        elif sa is not None and sb is not None:
            _cmp_f32(f"past_snap[{idx}]", sa, sb)
    for idx, (sa, sb) in enumerate(zip(a.state_fp16, b.state_fp16)):
        if sa != sb:
            diffs.append(f"state_fp16[{idx}] mismatch")
    for idx, (sa, sb) in enumerate(zip(a.state_snap, b.state_snap)):
        if sa != sb:
            diffs.append(f"state_snap[{idx}] mismatch")
    if a.out_q8 != b.out_q8:
        diffs.append("out_q8 mismatch")
    if a.oob_canary != b.oob_canary:
        diffs.append(f"oob_canary corrupted: {a.oob_canary} != {b.oob_canary}")
    return diffs


def check_gap_canaries_untouched(
    bufs: GdnSeqsBuffers,
    seq_specs: Sequence[SeqSpec],
    total_rows: int,
    k_heads: int,
    v_heads: int,
) -> bool:
    owned = {sp.first + r for sp in seq_specs for r in range(sp.rows)}
    conv_dim = (2 * k_heads + v_heads) * HEAD_DIM
    d_inner = v_heads * HEAD_DIM
    q8_canary_blk = (CANARY_U16, CANARY_U16, (CANARY_I8,) * 32)
    for row in range(total_rows):
        if row in owned:
            continue
        if (
            f32_bits(bufs.qkv_tmp[row * conv_dim]) != CANARY_F32_BITS
            or f32_bits(bufs.alpha_tmp[row * v_heads]) != CANARY_F32_BITS
            or f32_bits(bufs.beta_tmp[row * v_heads]) != CANARY_F32_BITS
            or f32_bits(bufs.out[row * d_inner]) != CANARY_F32_BITS
        ):
            return False
        if bufs.out_q8 is not None and bufs.out_q8[(row * d_inner) // 32] != q8_canary_blk:
            return False
    return all(x == CANARY_U16 for x in bufs.oob_canary)


# =============================================================================
# 4. Algorithm-G Constrained Combinatorial Test (CCT) Table
# =============================================================================

@dataclass(frozen=True)
class CctRow:
    case_id: str
    subsets: Tuple[str, ...]
    firsts: Tuple[int, ...]
    rows: Tuple[int, ...]
    conv_snaps: Tuple[bool, ...]
    state_snaps: Tuple[bool, ...]
    write_q8: bool
    output_sigmoid: bool
    profile: str
    oob_extra_y: int
    expected_route: str


CCT_MATRIX: Tuple[CctRow, ...] = (
    CctRow(
        "C01_n4_hetero_2121_mixed_snap_q8_sig", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (0, 3, 5, 8), (2, 1, 2, 1), (True, False, True, False), (True, False, True, False),
        True, True, "normal", 2, "4slot",
    ),
    CctRow(
        "C02_n4_2222_reversed_first_all_snap_silu", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (9, 6, 3, 0), (2, 2, 2, 2), (True, True, True, True), (True, True, True, True),
        True, False, "extreme_gate_gt20", 1, "4slot",
    ),
    CctRow(
        "C03_n4_1111_shuffled_null_q8_asym_snap", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (4, 1, 7, 2), (1, 1, 1, 1), (False, True, False, True), (True, False, False, True),
        False, True, "zero_and_neg", 2, "4slot",
    ),
    CctRow(
        "C04_n3_121_gapped_mixed_snap_q8_sig", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (1, 4, 8), (1, 2, 1), (True, False, True), (False, True, False),
        True, True, "subnormal_fp16", 2, "4slot",
    ),
    CctRow(
        "C05_n3_212_all_null_snap_no_q8_silu", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (5, 0, 2), (2, 1, 2), (False, False, False), (False, False, False),
        False, False, "normal", 1, "4slot",
    ),
    CctRow(
        "C06_n2_11_contig_all_null_no_q8_sig", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (0, 1), (1, 1), (False, False), (False, False),
        False, True, "normal", 2, "4slot",
    ),
    CctRow(
        "C07_n2_22_gapped_all_valid_q8_sig", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (2, 6), (2, 2), (True, True), (True, True),
        True, True, "extreme_gate_gt20", 2, "4slot",
    ),
    CctRow(
        "C08_n2_12_reversed_mixed_q8_silu", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (4, 0), (1, 2), (True, False), (False, True),
        True, False, "zero_and_neg", 1, "4slot",
    ),
    CctRow(
        "C09_n2_21_noncontig_mixed_no_q8_sig", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (1, 5), (2, 1), (False, True), (True, False),
        False, True, "subnormal_fp16", 2, "4slot",
    ),
    CctRow(
        "C10_n1_rows2_single_seq_verify_4slot", ("Q1", "Q2", "Q5", "Q6", "Q7", "Q9"),
        (2,), (2,), (True,), (True,),
        True, True, "normal", 3, "4slot",
    ),
    CctRow(
        "C11_n5_fallback_32slot_hetero_mixed_q8", ("Q5", "Q6", "Q7", "Q9"),
        (0, 2, 5, 7, 10), (1, 2, 1, 2, 1), (True, False, True, False, True), (False, True, False, True, False),
        True, True, "normal", 1, "32slot",
    ),
)


# =============================================================================
# 5. Closed-Loop Meta-QA: Three Distinct Legal Goldens + 16 Single-Fault Mutants
# =============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)

struct SeqBatch4 {
    int n;
    int first0, first1, first2, first3;
    int rows0, rows1, rows2, rows3;
    float* state0;
    float* state1;
    float* state2;
    float* state3;
    float* snap0;
    float* snap1;
    float* snap2;
    float* snap3;
};

struct SeqConvBatch4 {
    float* past0;
    float* past1;
    float* past2;
    float* past3;
    float* snap0;
    float* snap1;
    float* snap2;
    float* snap3;
};

template <bool INLINE_L2_QK, bool WRITE_Q8>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_body(
    const float* __restrict__ qkv_p,
    const float* __restrict__ dec_p,
    const float* __restrict__ shr_p,
    float* __restrict__ state_h,
    float* __restrict__ snap_state_h,
    unsigned snaps,
    float* __restrict__ out_p,
    const float* __restrict__ z_p,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ q8_p,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid, std::size_t snap_stride) {
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0 = sp[g], s1 = sp[4 + g], s2 = sp[8 + g], s3 = sp[12 + g];
    for (int t = 0; t < rows; ++t) {
        float f00, f01, f02, f03, f04, f05, f06, f07;
        float pred = raw_fp16_dot8_decay_save(s0, dec_p[t], s_k, f00, f01, f02, f03, f04, f05, f06, f07);
        float delta = (s_v[row] - pred) * shr_p[t];
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq_from_f(f00, f01, f02, f03, f04, f05, f06, f07, delta, s_k, s_q, o);
        float val = o * o_norm[tid & 127] * dev_output_gate(z_p[tid & 127], output_sigmoid);
        out_p[t * d_inner + (tid & 127)] = val;
        if constexpr (WRITE_Q8) {
            if (q8_p && tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + (std::size_t(t) * d_inner) / 32;
                blocks[tid >> 5].qs[tid & 31] = strata::kernels::q8_1_quant(val, 1.0f, 1.0f);
            }
        }
        if (float* dst = leap_snap_of(snap_state_h, snap_stride, snaps, t)) {
            reinterpret_cast<uint4*>(dst)[g] = s0;
        }
    }
    sp[g] = s0;
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch4 conv,
    const SeqBatch4 seqs,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps) {
    const int g = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
    if (seq >= seqs.n) return;
    const int conv_heads = 2 * k_heads + n_head;
    if (g >= conv_heads) return;
    int first = 0, cnt = 0;
    float* past_ptr = nullptr;
    float* snap_ptr = nullptr;
    switch (seq) {
        case 0: first = seqs.first0; cnt = seqs.rows0; past_ptr = conv.past0; snap_ptr = conv.snap0; break;
        case 1: first = seqs.first1; cnt = seqs.rows1; past_ptr = conv.past1; snap_ptr = conv.snap1; break;
        case 2: first = seqs.first2; cnt = seqs.rows2; past_ptr = conv.past2; snap_ptr = conv.snap2; break;
        case 3: first = seqs.first3; cnt = seqs.rows3; past_ptr = conv.past3; snap_ptr = conv.snap3; break;
        default: return;
    }
    const std::size_t conv_dim = std::size_t(conv_heads) * kHeadDim;
    const std::size_t qg_stride = conv_dim + std::size_t(n_head) * kHeadDim;
    const int c = g * kHeadDim + tid;
    float* p = past_ptr + std::size_t(3) * c;
    const float* w = conv_w + std::size_t(4) * c;
    float s0 = p[0], s1 = p[1], s2 = p[2];
    __shared__ float part[4];
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
        const float act = y * dev_sigmoid(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_ptr) {
            float* ps = snap_ptr + std::size_t(3) * c;
            ps[0] = s0; ps[1] = s1; ps[2] = s2;
        }
        if (g < k_heads) {
            qkv_tmp[row * conv_dim + c] = act / sqrtf(block_sum_128(act * act, part) + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
        } else if (g < 2 * k_heads) {
            qkv_tmp[row * conv_dim + c] = act / sqrtf(block_sum_128(act * act, part) + norm_eps);
        } else {
            qkv_tmp[row * conv_dim + c] = act;
            if (tid == 0) {
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
    }
    p[0] = s0; p[1] = s1; p[2] = s2;
}

template <bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    const SeqBatch4 seqs,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, float eps, bool output_sigmoid) {
    const int h = int(blockIdx.x);
    const int s = int(blockIdx.y);
    if (s >= seqs.n) return;
    int first = 0, rows = 0;
    float* state_base = nullptr;
    float* snap_base = nullptr;
    switch (s) {
        case 0: first = seqs.first0; rows = seqs.rows0; state_base = seqs.state0; snap_base = seqs.snap0; break;
        case 1: first = seqs.first1; rows = seqs.rows1; state_base = seqs.state1; snap_base = seqs.snap1; break;
        case 2: first = seqs.first2; rows = seqs.rows2; state_base = seqs.state2; snap_base = seqs.snap2; break;
        case 3: first = seqs.first3; rows = seqs.rows3; state_base = seqs.state3; snap_base = seqs.snap3; break;
        default: return;
    }
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
    float* state_h = state_base + std::size_t(h) * kRawFp16HeadFloats;
    float* snap_state_h = snap_base ? (snap_base + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
    const unsigned snaps = snap_base ? 1u : 0u;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    }
    leap_q4_gdn_raw_fp16_head32_512_body<false, WRITE_Q8>(
        qkv + std::size_t(first) * row_n, decay + std::size_t(first) * std::size_t(v_heads),
        share + std::size_t(first) * std::size_t(v_heads), state_h, snap_state_h, snaps,
        out + std::size_t(first) * d_inner, z_base + std::size_t(first) * z_row_stride,
        z_row_stride, o_norm, q8_p, k_heads, v_heads, rows, eps, output_sigmoid, 0u);
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* const* past, float* const* past_snap,
    float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
    const float* dt, const float* a, const SeqBatch& seqs,
    const float* o_norm, float* out, int dim, int n_head, int k_heads,
    int rows, float norm_eps, void* stream, bool output_sigmoid, void* out_q8) {
    const int v_heads = n_head;
    const int conv_heads = 2 * k_heads + v_heads;
    const std::size_t qg_stride = std::size_t(conv_heads + v_heads) * kHeadDim;
    const float* z = qkv_gate + std::size_t(conv_heads) * kHeadDim;
    const hipStream_t st = as_stream(stream);
    const int split_mode = musa_gdn_split_v_mode();
    SeqConvBatch conv_batch{};
    for (int i = 0; i < seqs.n; ++i) {
        conv_batch.past[i] = past[i];
        conv_batch.snap[i] = past_snap ? past_snap[i] : nullptr;
    }
    const dim3 conv_grid(static_cast<unsigned>(conv_heads), static_cast<unsigned>(seqs.n));
    if (seqs.n >= 2 && seqs.n <= 4) {
        SeqBatch4 seqs4{};
        SeqConvBatch4 conv4{};
        seqs4.n = seqs.n;
        seqs4.first0 = seqs.first[0]; seqs4.rows0 = seqs.rows[0]; seqs4.state0 = seqs.state[0]; seqs4.snap0 = seqs.snap[0];
        conv4.past0 = conv_batch.past[0]; conv4.snap0 = conv_batch.snap[0];
        seqs4.first1 = seqs.first[1]; seqs4.rows1 = seqs.rows[1]; seqs4.state1 = seqs.state[1]; seqs4.snap1 = seqs.snap[1];
        conv4.past1 = conv_batch.past[1]; conv4.snap1 = conv_batch.snap[1];
        if (seqs.n > 2) {
            seqs4.first2 = seqs.first[2]; seqs4.rows2 = seqs.rows[2]; seqs4.state2 = seqs.state[2]; seqs4.snap2 = seqs.snap[2];
            conv4.past2 = conv_batch.past[2]; conv4.snap2 = conv_batch.snap[2];
        }
        if (seqs.n > 3) {
            seqs4.first3 = seqs.first[3]; seqs4.rows3 = seqs.rows[3]; seqs4.state3 = seqs.state[3]; seqs4.snap3 = seqs.snap[3];
            conv4.past3 = conv_batch.past[3]; conv4.snap3 = conv_batch.snap[3];
        }
        leap_q4_conv_norm_gates_seqs4_musa_kernel<<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv4, seqs4, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, v_heads, k_heads, norm_eps);
        if (split_mode > 0) {
            leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
        } else {
            if (out_q8 != nullptr) {
                leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride, o_norm, out_q8,
                    k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride, o_norm, nullptr,
                    k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
        return;
    }
    leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
        qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
        dt, a, v_heads, k_heads, norm_eps, 0);
    if (split_mode > 0) {
        leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
            k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
    } else {
        if (out_q8 != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, nullptr,
                k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        }
    }
}
#endif
"""

GOLDEN_STYLE_B = r"""
#if defined(__MUSA_BUILD__)

struct SeqBatch4 {
    static constexpr int kMax = 4;
    int n = 0;
    int first[4] = {};
    int rows[4] = {};
    float* state[4] = {};
    float* snap[4] = {};
};

struct SeqConvBatch4 {
    float* past[4] = {};
    float* snap[4] = {};
};

template <bool InitSkinny = false>
__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    const SeqConvBatch4 conv_batch,
    const SeqBatch4 seqs,
    float* __restrict__ qkv_tmp,
    float* __restrict__ alpha_tmp,
    float* __restrict__ beta_tmp,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    int n_head, int k_heads, float norm_eps, int rank) {
    const int g = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
    if (seq >= seqs.n) return;
    const int conv_heads = 2 * k_heads + n_head;
    if (g >= conv_heads) return;
    const int first = (seq == 0) ? seqs.first[0] : ((seq == 1) ? seqs.first[1] : ((seq == 2) ? seqs.first[2] : seqs.first[3]));
    const int cnt = (seq == 0) ? seqs.rows[0] : ((seq == 1) ? seqs.rows[1] : ((seq == 2) ? seqs.rows[2] : seqs.rows[3]));
    float* past_base = (seq == 0) ? conv_batch.past[0] : ((seq == 1) ? conv_batch.past[1] : ((seq == 2) ? conv_batch.past[2] : conv_batch.past[3]));
    float* snap_base = (seq == 0) ? conv_batch.snap[0] : ((seq == 1) ? conv_batch.snap[1] : ((seq == 2) ? conv_batch.snap[2] : conv_batch.snap[3]));
    const std::size_t conv_dim = std::size_t(conv_heads) * kHeadDim;
    const std::size_t qg_stride = conv_dim + std::size_t(n_head) * kHeadDim;
    const int c = g * kHeadDim + tid;
    float* p = past_base + std::size_t(3) * c;
    const float* w = conv_w + std::size_t(4) * c;
    float s0 = p[0], s1 = p[1], s2 = p[2];
    __shared__ float part[4];
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
        const float act = y * dev_sigmoid(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_base) {
            float* ps = snap_base + std::size_t(3) * c;
            ps[0] = s0; ps[1] = s1; ps[2] = s2;
        }
        if (g < k_heads) {
            qkv_tmp[row * conv_dim + c] = act / sqrtf(block_sum_128(act * act, part) + norm_eps) * (1.0f / sqrtf(float(kHeadDim)));
        } else if (g < 2 * k_heads) {
            qkv_tmp[row * conv_dim + c] = act / sqrtf(block_sum_128(act * act, part) + norm_eps);
        } else {
            qkv_tmp[row * conv_dim + c] = act;
            if (tid == 0) {
                const int h = g - 2 * k_heads;
                leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h,
                                   row * n_head + h, row * (2 * std::size_t(n_head)) + h);
            }
        }
    }
    p[0] = s0; p[1] = s1; p[2] = s2;
}

template <bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    const SeqBatch4 seqs,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, float eps, bool output_sigmoid) {
    const int h = int(blockIdx.x), tid = int(threadIdx.x), s = int(blockIdx.y);
    if (s >= seqs.n) return;
    const int first = (s == 0) ? seqs.first[0] : ((s == 1) ? seqs.first[1] : ((s == 2) ? seqs.first[2] : seqs.first[3]));
    const int rows = (s == 0) ? seqs.rows[0] : ((s == 1) ? seqs.rows[1] : ((s == 2) ? seqs.rows[2] : seqs.rows[3]));
    float* state_ptr = (s == 0) ? seqs.state[0] : ((s == 1) ? seqs.state[1] : ((s == 2) ? seqs.state[2] : seqs.state[3]));
    float* snap_ptr = (s == 0) ? seqs.snap[0] : ((s == 1) ? seqs.snap[1] : ((s == 2) ? seqs.snap[2] : seqs.snap[3]));
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    float* state_h = state_ptr + std::size_t(h) * kRawFp16HeadFloats;
    float* snap_state_h = snap_ptr ? (snap_ptr + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
    const unsigned snaps = snap_ptr ? 1u : 0u;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    }
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    const int row = tid >> 2, g = tid & 3;
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    for (int t = 0; t < rows; ++t) {
        float f00, f01, f02, f03, f04, f05, f06, f07;
        float pred = raw_fp16_dot8_decay_save(s0, decay[(first + t) * v_heads + h], s_k, f00, f01, f02, f03, f04, f05, f06, f07);
        float delta = (s_v[row] - pred) * share[(first + t) * v_heads + h];
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq_from_f(f00, f01, f02, f03, f04, f05, f06, f07, delta, s_k, s_q, o);
        float val = o * o_norm[tid & 127];
        out[(first + t) * d_inner + (tid & 127)] = val;
        if constexpr (WRITE_Q8) {
            if (q8_p && tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + (std::size_t(t) * d_inner) / 32;
                blocks[tid >> 5].qs[tid & 31] = strata::kernels::q8_1_quant(val, 1.0f, 1.0f);
            }
        }
        if (float* dst_snap = leap_snap_of(snap_state_h, 0u, snaps, t)) {
            reinterpret_cast<uint4*>(dst_snap)[g] = s0;
        }
    }
    sp[g] = s0;
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* const* past, float* const* past_snap,
    float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
    const float* dt, const float* a, const SeqBatch& seqs,
    const float* o_norm, float* out, int dim, int n_head, int k_heads,
    int rows, float norm_eps, void* stream, bool output_sigmoid, void* out_q8) {
    const int v_heads = n_head;
    const int conv_heads = 2 * k_heads + v_heads;
    const std::size_t qg_stride = std::size_t(conv_heads + v_heads) * kHeadDim;
    const float* z = qkv_gate + std::size_t(conv_heads) * kHeadDim;
    const hipStream_t st = as_stream(stream);
    const int split_mode = musa_gdn_split_v_mode();
    SeqConvBatch conv_batch{};
    for (int i = 0; i < seqs.n; ++i) {
        conv_batch.past[i] = past[i];
        conv_batch.snap[i] = past_snap ? past_snap[i] : nullptr;
    }
    const dim3 conv_grid(static_cast<unsigned>(conv_heads), static_cast<unsigned>(seqs.n));
    if (seqs.n >= 2 && seqs.n < 5) {
        SeqBatch4 s4{};
        SeqConvBatch4 c4{};
        s4.n = seqs.n;
        for (int i = 0; i < seqs.n; ++i) {
            s4.first[i] = seqs.first[i]; s4.rows[i] = seqs.rows[i];
            s4.state[i] = seqs.state[i]; s4.snap[i] = seqs.snap[i];
            c4.past[i] = conv_batch.past[i]; c4.snap[i] = conv_batch.snap[i];
        }
        leap_q4_conv_norm_gates_seqs4_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, c4, s4, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, v_heads, k_heads, norm_eps, 0);
        if (split_mode > 0) {
            leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
        } else {
            if (out_q8 != nullptr) {
                leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, s4, out, z, qg_stride, o_norm, out_q8,
                    k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, s4, out, z, qg_stride, o_norm, nullptr,
                    k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
        return;
    }
    leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
        qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
        dt, a, v_heads, k_heads, norm_eps, 0);
    if (split_mode > 0) {
        leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
            k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
    } else {
        if (out_q8 != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
                k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, nullptr,
                k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        }
    }
}
#endif
"""

GOLDEN_STYLE_C = r"""
#if defined(__MUSA_BUILD__)

struct SeqBatch4 {
    int n = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0;
    float* state0 = nullptr; float* state1 = nullptr; float* state2 = nullptr; float* state3 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
};
struct SeqConvBatch4 {
    float* past0 = nullptr; float* past1 = nullptr; float* past2 = nullptr; float* past3 = nullptr;
    float* snap0 = nullptr; float* snap1 = nullptr; float* snap2 = nullptr; float* snap3 = nullptr;
};

__device__ __forceinline__ int seq4_first(const SeqBatch4& b, int s) {
    switch (s) { case 0: return b.first0; case 1: return b.first1; case 2: return b.first2; default: return b.first3; }
}
__device__ __forceinline__ int seq4_rows(const SeqBatch4& b, int s) {
    switch (s) { case 0: return b.rows0; case 1: return b.rows1; case 2: return b.rows2; default: return b.rows3; }
}
__device__ __forceinline__ float* seq4_state(const SeqBatch4& b, int s) {
    switch (s) { case 0: return b.state0; case 1: return b.state1; case 2: return b.state2; default: return b.state3; }
}
__device__ __forceinline__ float* seq4_snap(const SeqBatch4& b, int s) {
    switch (s) { case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; default: return b.snap3; }
}
__device__ __forceinline__ float* conv4_past(const SeqConvBatch4& b, int s) {
    switch (s) { case 0: return b.past0; case 1: return b.past1; case 2: return b.past2; default: return b.past3; }
}
__device__ __forceinline__ float* conv4_snap(const SeqConvBatch4& b, int s) {
    switch (s) { case 0: return b.snap0; case 1: return b.snap1; case 2: return b.snap2; default: return b.snap3; }
}

inline SeqBatch4 pack_seq_batch4(const SeqBatch& s) noexcept {
    SeqBatch4 out{};
    out.n = s.n;
    if (s.n > 0) { out.first0 = s.first[0]; out.rows0 = s.rows[0]; out.state0 = s.state[0]; out.snap0 = s.snap[0]; }
    if (s.n > 1) { out.first1 = s.first[1]; out.rows1 = s.rows[1]; out.state1 = s.state[1]; out.snap1 = s.snap[1]; }
    if (s.n > 2) { out.first2 = s.first[2]; out.rows2 = s.rows[2]; out.state2 = s.state[2]; out.snap2 = s.snap[2]; }
    if (s.n > 3) { out.first3 = s.first[3]; out.rows3 = s.rows[3]; out.state3 = s.state[3]; out.snap3 = s.snap[3]; }
    return out;
}
inline SeqConvBatch4 pack_seq_conv_batch4(const SeqConvBatch& c, int n) noexcept {
    SeqConvBatch4 out{};
    if (n > 0) { out.past0 = c.past[0]; out.snap0 = c.snap[0]; }
    if (n > 1) { out.past1 = c.past[1]; out.snap1 = c.snap[1]; }
    if (n > 2) { out.past2 = c.past[2]; out.snap2 = c.snap[2]; }
    if (n > 3) { out.past3 = c.past[3]; out.snap3 = c.snap[3]; }
    return out;
}

template <bool InitSkinny>
__device__ __forceinline__ void conv_body(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* past_seq, float* snap_seq, int first, int cnt,
    float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
    const float* dt, const float* a, int n_head, int k_heads, float norm_eps) {
    const int g = blockIdx.x, tid = threadIdx.x;
    const int conv_heads = 2 * k_heads + n_head;
    if (g >= conv_heads) return;
    const std::size_t conv_dim = std::size_t(conv_heads) * kHeadDim;
    const std::size_t qg_stride = conv_dim + std::size_t(n_head) * kHeadDim;
    const int c = g * kHeadDim + tid;
    float* p = past_seq + std::size_t(3) * c;
    const float* w = conv_w + std::size_t(4) * c;
    float s0 = p[0], s1 = p[1], s2 = p[2];
    __shared__ float part[4];
    for (int r = 0; r < cnt; ++r) {
        const std::size_t row = static_cast<std::size_t>(first + r);
        const float x = qkv_gate[row * qg_stride + c];
        const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
        const float act = y * dev_sigmoid(y);
        s0 = s1; s1 = s2; s2 = x;
        if (r == 0 && snap_seq) {
            float* ps = snap_seq + std::size_t(3) * c;
            ps[0] = s0; ps[1] = s1; ps[2] = s2;
        }
        qkv_tmp[row * conv_dim + c] = act;
        if (g >= 2 * k_heads && tid == 0) {
            const int h = g - 2 * k_heads;
            leap_gdn_gate_from(alpha_tmp, beta_tmp, beta_alpha + n_head, beta_alpha, dt, a, h, row * n_head + h, row * 2 * n_head + h);
        }
    }
    p[0] = s0; p[1] = s1; p[2] = s2;
}

__global__ void __launch_bounds__(kHeadDim) leap_q4_conv_norm_gates_seqs4_kernel(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    const SeqConvBatch4 conv4, const SeqBatch4 seqs4,
    float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
    const float* dt, const float* a, int n_head, int k_heads, float norm_eps) {
    const int seq = int(blockIdx.y);
    if (seq >= seqs4.n) return;
    conv_body<false>(qkv_gate, beta_alpha, conv_w, conv4_past(conv4, seq), conv4_snap(conv4, seq),
                     seq4_first(seqs4, seq), seq4_rows(seqs4, seq), qkv_tmp, alpha_tmp, beta_tmp, dt, a, n_head, k_heads, norm_eps);
}

template <bool INLINE_L2_QK, bool WRITE_Q8>
__device__ __forceinline__ void raw_body(
    const float* qkv_p, const float* dec_p, const float* shr_p, float* state_h, float* out_p,
    const float* z_p, std::size_t z_row_stride, const float* o_norm, void* q8_p,
    int h, int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* snap_state_h, std::size_t snap_stride, unsigned snaps) {
    const int tid = int(threadIdx.x), row = tid >> 2, g = tid & 3;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    __shared__ float s_q[kHeadDim]; __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim]; __shared__ float s_out[kHeadDim]; __shared__ float s_warp[16];
    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    for (int t = 0; t < rows; ++t) {
        float f00, f01, f02, f03, f04, f05, f06, f07;
        float pred = raw_fp16_dot8_decay_save(s0, dec_p[t], s_k, f00, f01, f02, f03, f04, f05, f06, f07);
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq_from_f(f00, f01, f02, f03, f04, f05, f06, f07, (s_v[row] - pred) * shr_p[t], s_k, s_q, o);
        float val = o * o_norm[tid & 127];
        out_p[t * d_inner + (tid & 127)] = val;
        if constexpr (WRITE_Q8) {
            if (q8_p && tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + (std::size_t(t) * d_inner) / 32;
                blocks[tid >> 5].qs[tid & 31] = strata::kernels::q8_1_quant(val, 1.0f, 1.0f);
            }
        }
        if (float* dst = leap_snap_of(snap_state_h, snap_stride, snaps, t)) { reinterpret_cast<uint4*>(dst)[g] = s0; }
    }
    sp[g] = s0;
}

template <bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel(
    const float* qkv, const float* decay, const float* share, SeqBatch4 seqs4,
    float* out, const float* z_base, std::size_t z_row_stride, const float* o_norm, void* out_q8,
    int k_heads, int v_heads, float eps, bool output_sigmoid) {
    const int s = int(blockIdx.y);
    if (s >= seqs4.n) return;
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
    const int first = seq4_first(seqs4, s);
    const int rows = seq4_rows(seqs4, s);
    float* state_h = seq4_state(seqs4, s) + std::size_t(h) * kRawFp16HeadFloats;
    float* snap_base = seq4_snap(seqs4, s);
    float* snap_state_h = snap_base ? (snap_base + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
    const unsigned snaps = snap_base ? 1u : 0u;
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    }
    raw_body<false, WRITE_Q8>(qkv + std::size_t(first) * row_n, decay + std::size_t(first) * v_heads,
                              share + std::size_t(first) * v_heads, state_h, out + std::size_t(first) * d_inner,
                              z_base + std::size_t(first) * z_row_stride, z_row_stride, o_norm, q8_p,
                              h, k_heads, v_heads, rows, eps, output_sigmoid, snap_state_h, 0u, snaps);
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* const* past, float* const* past_snap, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
    const float* dt, const float* a, const SeqBatch& seqs, const float* o_norm, float* out,
    int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream, bool output_sigmoid, void* out_q8) {
    const int v_heads = n_head, conv_heads = 2 * k_heads + v_heads;
    const std::size_t qg_stride = std::size_t(conv_heads + v_heads) * kHeadDim;
    const float* z = qkv_gate + std::size_t(conv_heads) * kHeadDim;
    const hipStream_t st = as_stream(stream);
    const int split_mode = musa_gdn_split_v_mode();
    SeqConvBatch conv_batch{};
    for (int i = 0; i < seqs.n; ++i) { conv_batch.past[i] = past[i]; conv_batch.snap[i] = past_snap ? past_snap[i] : nullptr; }
    const dim3 conv_grid(static_cast<unsigned>(conv_heads), static_cast<unsigned>(seqs.n));
    const bool use_seqs4 = (seqs.n <= 4);
    const SeqBatch4 seqs4 = use_seqs4 ? pack_seq_batch4(seqs) : SeqBatch4{};
    if (use_seqs4) {
        const SeqConvBatch4 conv4 = pack_seq_conv_batch4(conv_batch, seqs.n);
        leap_q4_conv_norm_gates_seqs4_kernel<<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv4, seqs4, qkv_tmp, alpha_tmp, beta_tmp, dt, a, v_heads, k_heads, norm_eps);
    } else {
        leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp, dt, a, v_heads, k_heads, norm_eps, 0);
    }
    if (split_mode > 0) {
        leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8,
            k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u, nullptr, nullptr);
    } else if (use_seqs4) {
        if (out_q8 != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride, o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
        }
    } else {
        if (out_q8 != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride, o_norm, nullptr, k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        }
    }
}
#endif
"""


@dataclass(frozen=True)
class MutantCase:
    mutant_id: str
    base_name: str
    old: str
    new: str
    expected_code: str


MUTANT_TABLE: Tuple[MutantCase, ...] = (
    MutantCase(
        "M01_missing_case3", "A",
        "case 3: first = seqs.first3; rows = seqs.rows3; state_base = seqs.state3; snap_base = seqs.snap3; break;",
        "/* dropped case 3 */",
        "R1_SLOT4_COVERAGE",
    ),
    MutantCase(
        "M02_dyn_idx_snap", "B",
        "float* snap_ptr = (s == 0) ? seqs.snap[0] : ((s == 1) ? seqs.snap[1] : ((s == 2) ? seqs.snap[2] : seqs.snap[3]));",
        "float* snap_ptr = seqs.snap[s];",
        "R1_DYN_INDEX",
    ),
    MutantCase(
        "M03_dyn_idx_conv_past", "B",
        "float* past_base = (seq == 0) ? conv_batch.past[0] : ((seq == 1) ? conv_batch.past[1] : ((seq == 2) ? conv_batch.past[2] : conv_batch.past[3]));",
        "float* past_base = conv_batch.past[seq];",
        "R1_DYN_INDEX",
    ),
    MutantCase(
        "M04_pass_32slot_struct", "A",
        "const SeqBatch4 seqs,\n    float* __restrict__ out,",
        "const SeqBatch seqs,\n    float* __restrict__ out,",
        "R1_NO_32SLOT_PARAM",
    ),
    MutantCase(
        "M05_local_stack_array", "A",
        "uint4 s0 = sp[g], s1 = sp[4 + g], s2 = sp[8 + g], s3 = sp[12 + g];",
        "uint4 s0 = sp[g], s1 = sp[4 + g], s2 = sp[8 + g], s3 = sp[12 + g];\n    float tmp_spill[16];",
        "R1_LOCAL_STACK_ARRAY",
    ),
    MutantCase(
        "M06_dispatch_lt4_misses_4", "C",
        "const bool use_seqs4 = (seqs.n <= 4);",
        "const bool use_seqs4 = (seqs.n < 4);",
        "R2_DISPATCH_RANGE",
    ),
    MutantCase(
        "M07_missing_oob_guard", "A",
        "const int s = int(blockIdx.y);\n    if (s >= seqs.n) return;",
        "const int s = int(blockIdx.y);\n    /* removed OOB guard */",
        "R2_OOB_GUARD",
    ),
    MutantCase(
        "M08_delete_n_gt_4_fallback", "A",
        "leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true>",
        "leap_q4_gdn_raw_fp16_head32_512_seqs4_musa_kernel<true>",
        "R2_FALLBACK_32SLOT",
    ),
    MutantCase(
        "M09_conv4_gated_by_split_mode", "A",
        """        leap_q4_conv_norm_gates_seqs4_musa_kernel<<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv4, seqs4, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, v_heads, k_heads, norm_eps);
        if (split_mode > 0) {""",
        """        if (split_mode > 0) {
            leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps, 0);
        } else {
            leap_q4_conv_norm_gates_seqs4_musa_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv4, seqs4, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        }
        if (split_mode > 0) {""",
        "R2_CONV4_DISPATCH_ALL_SPLIT",
    ),
    MutantCase(
        "M10_atomic_in_raw_fp16_4", "A",
        "sp[g] = s0;",
        "if (rows < 0) atomicAdd(reinterpret_cast<unsigned*>(out_p), 1u);\n    sp[g] = s0;",
        "R2_ZERO_ATOMIC",
    ),
    MutantCase(
        "M11_smem_exceeds_2112", "B",
        "__shared__ float s_warp[16];",
        "__shared__ float s_warp[16];\n    __shared__ float s_extra[128];",
        "R2_SMEM_BUDGET",
    ),
    MutantCase(
        "M12_write_q8_missing_first_offset", "A",
        "q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;",
        "q8_p = out_q8 ? static_cast<LeapQ8Block*>(out_q8) : nullptr;",
        "R3_WRITE_Q8_OFFSET",
    ),
    MutantCase(
        "M13_conv_snap_before_shift", "A",
        """        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r == 0 && snap_ptr) {
            float* ps = snap_ptr + std::size_t(3) * c;
            ps[0] = s0; ps[1] = s1; ps[2] = s2;
        }""",
        """        if (r == 0 && snap_ptr) {
            float* ps = snap_ptr + std::size_t(3) * c;
            ps[0] = s0; ps[1] = s1; ps[2] = s2;
        }
        s0 = s1;
        s1 = s2;
        s2 = x;""",
        "R3_SNAP_ORDER",
    ),
    MutantCase(
        "M14_missing_musa_guard", "A",
        "#if defined(__MUSA_BUILD__)",
        "#if 1",
        "R3_MUSA_GUARD",
    ),
    MutantCase(
        "M15_snap_unchecked_deref", "C",
        "float* snap_state_h = snap_base ? (snap_base + std::size_t(h) * kRawFp16HeadFloats) : nullptr;",
        "float* snap_state_h = snap_base + std::size_t(h) * kRawFp16HeadFloats;",
        "R3_SNAP_SAFETY",
    ),
    MutantCase(
        "M16_uninitialized_unused_slots", "A",
        "        SeqBatch4 seqs4{};\n        SeqConvBatch4 conv4{};",
        "        SeqBatch4 seqs4;\n        SeqConvBatch4 conv4;",
        "R2_UNUSED_SLOT_ZERO",
    ),
    MutantCase(
        "M17_pack_drops_slot3", "C",
        "    if (s.n > 3) { out.first3 = s.first[3]; out.rows3 = s.rows[3]; out.state3 = s.state[3]; out.snap3 = s.snap[3]; }",
        "    /* dropped slot 3 pack */",
        "R2_PACK4_COMPLETENESS",
    ),
    MutantCase(
        "M18_pack_drops_state_snap3", "C",
        "out.state3 = s.state[3]; out.snap3 = s.snap[3];",
        "out.state3 = s.state[3];",
        "R2_PACK4_COMPLETENESS",
    ),
    MutantCase(
        "M19_pack_slot3_alias_slot2", "C",
        "out.state3 = s.state[3];",
        "out.state3 = s.state[2];",
        "R2_PACK4_COMPLETENESS",
    ),
)


# =============================================================================
# 6. Executable Test Suite (unittest / pytest / direct CLI)
# =============================================================================

class TestWaveM8B2GdnSeqsVgprCliff(unittest.TestCase):
    """Adversarial TDD & Algorithm-G CCT suite for Wave M8-B2."""

    def test_r4_algorithm_g_cct_0ulp_matrix(self) -> None:
        # Preserve exact kHeadDim=128 and 2:1 v_heads:k_heads GQA ratio
        k_heads, v_heads = 1, 2
        norm_eps = 1e-6
        signatures: List[Tuple[str, str, int, int, int, int, bool]] = []

        for idx, row in enumerate(CCT_MATRIX):
            specs = [
                SeqSpec(f, r, cs, ss)
                for f, r, cs, ss in zip(row.firsts, row.rows, row.conv_snaps, row.state_snaps)
            ]
            with self.subTest(case=row.case_id, subsets=row.subsets):
                base_bufs, total_rows = build_gdn_fixture(
                    specs, k_heads, v_heads, row.write_q8, row.profile, seed=101 + idx * 37
                )
                ref_bufs = base_bufs.clone()
                cand_bufs = base_bufs.clone()

                _, ref_cs, ref_ss = run_gdn_seqs_reference_32slot(
                    ref_bufs, specs, k_heads, v_heads, norm_eps,
                    row.output_sigmoid, row.write_q8, oob_extra_y=row.oob_extra_y,
                )
                route, cand_cs, cand_ss = run_gdn_seqs_wave_m8b2(
                    cand_bufs, specs, k_heads, v_heads, norm_eps,
                    row.output_sigmoid, row.write_q8, oob_extra_y=row.oob_extra_y,
                )

                self.assertEqual(route, row.expected_route, f"{row.case_id}: wrong route")
                self.assertEqual((cand_cs, cand_ss), (ref_cs, ref_ss), f"{row.case_id}: snap counts")
                diffs = compare_buffers_0ulp(ref_bufs, cand_bufs)
                self.assertEqual(diffs, [], f"{row.case_id}: 0-ULP mismatch: {diffs}")
                self.assertTrue(
                    check_gap_canaries_untouched(cand_bufs, specs, total_rows, k_heads, v_heads),
                    f"{row.case_id}: gap/OOB canary corrupted!",
                )
                if not row.write_q8:
                    self.assertIsNone(cand_bufs.out_q8)
                signatures.append((row.case_id, route, len(specs), sum(row.rows), cand_cs, cand_ss, True))

        self.assertEqual(len(signatures), len(CCT_MATRIX))

    def test_r4_adversarial_fault_counterexamples(self) -> None:
        """Prove 7 classic DevOps bugs are deterministically caught at 0-ULP / canary / route level."""
        k_heads, v_heads = 1, 2
        norm_eps = 1e-6
        specs4 = [
            SeqSpec(0, 2, True, True),
            SeqSpec(3, 1, False, True),
            SeqSpec(5, 2, True, False),
            SeqSpec(8, 2, True, True),
        ]
        fault_cases = [
            ("missing_case3", "4slot", "slot 3 silently aliasing slot 0"),
            ("missing_oob_guard", "4slot", "OOB blockIdx.y >= seqs.n corrupting canary"),
            ("q8_missing_first_offset", "4slot", "WRITE_Q8 missing (first*d_inner)/32 offset"),
            ("conv_snap_before_shift", "4slot", "conv_snap saved before s0=s1;s1=s2;s2=x"),
            ("state_snap_wrong_row", "4slot", "state_snap written at r==1 instead of r==0"),
            ("drop_snap_copy", "4slot", "host dispatcher dropped snap pointer copy"),
            ("dispatch_lt4", "32slot", "seqs.n < 4 missed 4-seq batch"),
        ]
        base_bufs, _ = build_gdn_fixture(
            specs4, k_heads, v_heads, write_q8=True, numeric_profile="normal", seed=777
        )
        ref_bufs = base_bufs.clone()
        run_gdn_seqs_reference_32slot(ref_bufs, specs4, k_heads, v_heads, norm_eps, True, True, oob_extra_y=2)

        for fault, exp_route, desc in fault_cases:
            with self.subTest(fault=fault, desc=desc):
                bad_bufs = base_bufs.clone()
                route, _, _ = run_gdn_seqs_wave_m8b2(
                    bad_bufs, specs4, k_heads, v_heads, norm_eps, True, True, oob_extra_y=2, fault=fault
                )
                diffs = compare_buffers_0ulp(ref_bufs, bad_bufs)
                if fault == "dispatch_lt4":
                    self.assertEqual(route, exp_route)
                    self.assertNotEqual(route, "4slot")
                else:
                    self.assertTrue(len(diffs) > 0, f"Adversarial fault `{fault}` ({desc}) escaped oracle!")

    def test_r5_meta_qa_three_golden_styles_zero_fp(self) -> None:
        goldens = (
            ("Golden_Style_A_FlatScalar_Switch", GOLDEN_STYLE_A),
            ("Golden_Style_B_Arr4_Ternary", GOLDEN_STYLE_B),
            ("Golden_Style_C_PackHelpers_UseSeqs4Bool", GOLDEN_STYLE_C),
        )
        for label, src in goldens:
            with self.subTest(golden=label):
                res = audit_wave_m8b2_source(src)
                self.assertEqual(res.violations, [], f"{label} false positive(s): {res.violations}")
                self.assertLessEqual(res.conv4_smem, 64)
                self.assertLessEqual(res.raw4_smem, 2112)

    def test_r5_meta_qa_19_single_fault_mutants_100pct_kill(self) -> None:
        bases = {"A": GOLDEN_STYLE_A, "B": GOLDEN_STYLE_B, "C": GOLDEN_STYLE_C}
        for mc in MUTANT_TABLE:
            base_src = bases[mc.base_name]
            with self.subTest(mutant=mc.mutant_id, expected=mc.expected_code):
                self.assertIn(mc.old, base_src, f"Anchor missing in Golden {mc.base_name}: {mc.mutant_id}")
                mutated = base_src.replace(mc.old, mc.new, 1)
                self.assertNotEqual(mutated, base_src)
                res = audit_wave_m8b2_source(mutated)
                codes = res.codes()
                self.assertIn(
                    mc.expected_code,
                    codes,
                    f"Mutant `{mc.mutant_id}` NOT killed with `{mc.expected_code}`! Got={sorted(codes)}, msgs={res.violations}",
                )

    def test_r1_r2_r3_live_repo_gdn_leap_contract(self) -> None:
        self.assertTrue(GDN_HIP_PATH.is_file(), f"Missing {GDN_HIP_PATH}")
        self.assertTrue(GDN_HPP_PATH.is_file(), f"Missing {GDN_HPP_PATH}")
        hpp_src = GDN_HPP_PATH.read_text(encoding="utf-8")
        self.assertIn("struct SeqBatch", hpp_src)
        self.assertIn("static constexpr int kMax = 32;", hpp_src)

        hip_src = GDN_HIP_PATH.read_text(encoding="utf-8")
        res = audit_wave_m8b2_source(hip_src)
        if res.violations:
            formatted = "\n  - ".join(res.violations)
            self.fail(
                f"Live Repo Wave M8-B2 contract audit failed with {len(res.violations)} violation(s) "
                f"on {GDN_HIP_PATH.relative_to(REPO_ROOT)}:\n  - {formatted}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
