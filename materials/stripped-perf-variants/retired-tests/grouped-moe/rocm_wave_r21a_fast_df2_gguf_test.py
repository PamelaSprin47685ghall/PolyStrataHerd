#!/usr/bin/env python3
"""
Wave R21-A Independent Adversarial TDD Acceptance Suite
Target: ROCm MusaFastDflash2 port + native GGUF v3 loader
  - features/grouped-moe/src/musa_fast_dflash2.hpp
  - features/grouped-moe/src/musa_fast_dflash2.hip

Ordered Requirements (N = 5):
  R1_DUAL_PLATFORM_ABI_AND_FAIL_CLOSED_ENV
    - 4-mode preprocessing (HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST)
    - Zero __musa_* / herd_musa_fast_math / __shfl* leakage in HIP views
    - Full public MusaFastDflash2 ABI preserved (including tap_hc_mean)
    - Live C++20 ASan+UBSan subprocess CCT for HERD_MUSA_FAST_DF2_U4
      (2 build modes x 13 env tokens = 26 rows: HIP default=true, MUSA default=false,
       "1"->true, "0"->false, 9 invalid tokens -> SIGABRT)
  R2_GGUF_V3_PARSER_81_TENSORS_AND_Q4K_Q6K_GOLDEN
    - Independent synthetic GGUF v3 binary (exact real Qwen4 DFlash-2 KV & tensor schema)
    - Live C++20 ASan+UBSan Mock-CUDA + Spy-IMMA Host Harness executing real MusaFastDflash2::load()
    - Element-wise golden parity (<=1e-5) for Q4_K (all 8 6-bit sub-block scale/min combos,
      subnormal fp16 d/dmin, zero block), Q6_K (signed int8 scales, all qh 2-bit states,
      q=0..63 - 32 offset, subnormal fp16 d, zero block), Q8_0, F32 norms (distinct
      enc.output_norm vs output_norm fingerprints), conv_base, and BF16 codebooks
    - Both U4=1 and U4=0 modes + directory auto-discovery of .gguf + safetensors path preserved
    - 10 adversarial malformed GGUF binaries: must fail closed with 0 dev/host/stream/event leaks
  R3_TWO_SLOT_SHARED_WEIGHTS_AND_ASYNC_FSM
    - Live C++20 ASan+UBSan 14-witness FSM & lifetime verification:
      clone preconditions, truncated head_rows (32 < 64) + U3 head binding, zero-copy
      shared weights (slot1.vram_bytes < master.vram_bytes, distinct stream/ring/logits),
      concurrent dual-slot draft_launch/draft_finish, reentrancy/mismatch rejection,
      inflight reset()/release() event synchronization, master-destroyed-before-clone safety,
      zero resource leaks on teardown, and tap_hc_mean kernel launch verification
  R4_GFX1030_LIVE_ISA_HARD_GATES
    - Real hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only compilation
    - Mandatory presence of all 11 core fast_df2_* kernels + every emitted fast_df2_*_kernel
      must satisfy VGPR<=64, vgpr_spill==0, sgpr_spill==0, priv==0, scratch==0, flat==0, s_trap==0
  R5_CANONICAL_GOLDEN_ZERO_FP_AND_12_MUTANT_KILL_MATRIX
    - Self-contained canonical golden fixture passes R1+R2+R3 with 0 false positives
    - 12 single-fault adversarial mutants killed 12/12 by the exact expected rule prefixes
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import signal
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

TESTS_DIR = Path(__file__).resolve().parent
GM_DIR = TESTS_DIR.parent
GM_SRC = GM_DIR / "src"
REPO_ROOT = GM_DIR.parent.parent
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_HPP = GM_SRC / "musa_fast_dflash2.hpp"
SRC_HIP = GM_SRC / "musa_fast_dflash2.hip"

HIPCC_BIN = "/opt/rocm/bin/hipcc"
CXX_BIN = "g++"


@dataclasses.dataclass(frozen=True)
class Finding:
    rule: str
    where: str
    detail: str


# ---------------------------------------------------------------------------
# Minimal C/C++ preprocessor (active-branch aware, handles #if/#elif/#else/#endif)
# ---------------------------------------------------------------------------

BUILD_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__CUDA_ARCH__": 0,
        "__MUSA_BUILD__": 0,
        "__MUSA_ARCH__": 0,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 0,
        "__CUDA_ARCH__": 0,
        "__MUSA_BUILD__": 0,
        "__MUSA_ARCH__": 0,
    },
    "MUSA_DEVICE": {
        "STRATA_USE_HIP": 0,
        "__HIP_PLATFORM_AMD__": 0,
        "__HIP_DEVICE_COMPILE__": 0,
        "__CUDA_ARCH__": 0,
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
    },
    "MUSA_CXX_HOST": {
        "STRATA_USE_HIP": 0,
        "__HIP_PLATFORM_AMD__": 0,
        "__HIP_DEVICE_COMPILE__": 0,
        "__CUDA_ARCH__": 0,
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 0,
    },
}


def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name, 0) != 0 else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(raw_src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    clean = strip_comments(raw_src)
    # Join backslash-continued directive lines
    clean = re.sub(r"\\\r?\n", " ", clean)
    active_macros = dict(macros)
    out: List[str] = []
    errs: List[str] = []
    # Stack entries: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []
    for lineno, line in enumerate(clean.splitlines(), 1):
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            if not stack or stack[-1][2]:
                out.append(line)
            else:
                out.append("")
            continue
        parent_active = (not stack) or stack[-1][2]
        m_ifdef = re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", stripped)
        m_ifndef = re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", stripped)
        m_if = re.match(r"#\s*if\s+(.*)", stripped)
        m_elif = re.match(r"#\s*elif\s+(.*)", stripped)
        m_else = re.match(r"#\s*else\b", stripped)
        m_endif = re.match(r"#\s*endif\b", stripped)
        m_def = re.match(r"#\s*define\s+([A-Za-z_]\w*)(?:\s+(\d+))?", stripped)
        m_undef = re.match(r"#\s*undef\s+([A-Za-z_]\w*)", stripped)

        if m_ifdef:
            cond = active_macros.get(m_ifdef.group(1), 0) != 0
            cur = parent_active and cond
            stack.append([parent_active, cur, cur])
            out.append("")
        elif m_ifndef:
            cond = active_macros.get(m_ifndef.group(1), 0) == 0
            cur = parent_active and cond
            stack.append([parent_active, cur, cur])
            out.append("")
        elif m_if:
            cond = _eval_pp_expr(m_if.group(1), active_macros) if parent_active else False
            cur = parent_active and cond
            stack.append([parent_active, cur, cur])
            out.append("")
        elif m_elif:
            if not stack:
                errs.append(f"unmatched #elif at line {lineno}")
                continue
            p_act, taken, _ = stack[-1]
            if p_act and not taken:
                cond = _eval_pp_expr(m_elif.group(1), active_macros)
                stack[-1][1] = cond
                stack[-1][2] = cond
            else:
                stack[-1][2] = False
            out.append("")
        elif m_else:
            if not stack:
                errs.append(f"unmatched #else at line {lineno}")
                continue
            p_act, taken, _ = stack[-1]
            stack[-1][2] = p_act and (not taken)
            stack[-1][1] = True
            out.append("")
        elif m_endif:
            if not stack:
                errs.append(f"unmatched #endif at line {lineno}")
                continue
            stack.pop()
            out.append("")
        else:
            if parent_active:
                if m_def and "(" not in stripped.split(None, 2)[1]:
                    val = int(m_def.group(2)) if m_def.group(2) else 1
                    active_macros[m_def.group(1)] = val
                elif m_undef:
                    active_macros[m_undef.group(1)] = 0
                out.append(line)
            else:
                out.append("")
    if stack:
        errs.append(f"unclosed #if depth={len(stack)}")
    return "\n".join(out), errs


# ---------------------------------------------------------------------------
# Balanced-token helpers & HIP->Host C++20 hostifier (for Mock-CUDA harness)
# ---------------------------------------------------------------------------

def _skip_str_or_comment(s: str, i: int) -> int:
    n = len(s)
    ch = s[i]
    if ch in ('"', "'"):
        i += 1
        while i < n:
            if s[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if s[i] == ch:
                return i + 1
            i += 1
        return n
    if ch == "/" and i + 1 < n and s[i + 1] == "/":
        nl = s.find("\n", i + 2)
        return n if nl < 0 else nl + 1
    if ch == "/" and i + 1 < n and s[i + 1] == "*":
        end = s.find("*/", i + 2)
        return n if end < 0 else end + 2
    return i


def _find_balanced(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_idx, len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'") or (ch == "/" and i + 1 < n and s[i + 1] in ("/", "*")):
            i = _skip_str_or_comment(s, i)
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _strip_device_and_global_functions(src: str) -> str:
    """Strip pure __global__ and __device__ (non-__host__) definitions cleanly with balanced braces."""
    out: List[str] = []
    i, n = 0, len(src)
    qual_re = re.compile(r"\b(__global__|__device__)\b")
    while i < n:
        m = qual_re.search(src, i)
        if not m:
            out.append(src[i:])
            break
        # Verify match is not inside a string or comment by scanning from line start
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_line = src[line_start:m.start()]
        if "//" in prefix_line or prefix_line.count('"') % 2 == 1:
            out.append(src[i:m.end()])
            i = m.end()
            continue

        # Walk backward over qualifiers / template<...> preceding __global__/__device__
        stmt_start = m.start()
        j = stmt_start - 1
        while j >= i and src[j] in " \t\r\n":
            j -= 1
        # Check for __host__ right before __device__
        window_before = src[max(i, stmt_start - 80):stmt_start]
        window_after = src[m.end():min(n, m.end() + 80)]
        if m.group(1) == "__device__" and (
            re.search(r"\b__host__\b", window_before) or re.search(r"\b__host__\b", window_after)
        ):
            out.append(src[i:m.end()])
            i = m.end()
            continue

        # Extend start backward over static/inline/__forceinline__/template<...>
        # Find nearest previous ';', '{', '}', or start of chunk i
        scan_back = stmt_start
        while scan_back > i:
            c = src[scan_back - 1]
            if c in ";{}":
                break
            if c == "\n":
                # Check if previous non-empty line ends with directive #...
                prev_nl = src.rfind("\n", i, scan_back - 1)
                prev_line = src[prev_nl + 1:scan_back - 1].lstrip()
                if prev_line.startswith("#"):
                    break
            scan_back -= 1
        while scan_back < stmt_start and src[scan_back] in " \t\r\n":
            scan_back += 1

        # Now find the opening '{' or terminating ';' of this declaration/definition
        k = m.end()
        brace_idx = -1
        semi_idx = -1
        paren_depth = 0
        while k < n:
            ch = src[k]
            if ch in ('"', "'") or (ch == "/" and k + 1 < n and src[k + 1] in ("/", "*")):
                k = _skip_str_or_comment(src, k)
                continue
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif paren_depth == 0 and ch == "{":
                brace_idx = k
                break
            elif paren_depth == 0 and ch == ";":
                semi_idx = k
                break
            k += 1

        out.append(src[i:scan_back])
        if semi_idx >= 0:
            out.append("/* stripped device decl */\n")
            i = semi_idx + 1
        elif brace_idx >= 0:
            end_brace = _find_balanced(src, brace_idx, "{", "}")
            if end_brace < 0:
                out.append(src[scan_back:])
                break
            newlines = src[scan_back:end_brace + 1].count("\n")
            out.append("/* stripped device/global kernel */" + ("\n" * newlines))
            i = end_brace + 1
        else:
            out.append(src[scan_back:])
            break
    return "".join(out)


def _rewrite_kernel_launches(src: str) -> str:
    """Replace `kernel_name<...><<<...>>>(...)` with `mock_record_kernel_launch("kernel_name")`."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        idx = src.find("<<<", i)
        if idx < 0:
            out.append(src[i:])
            break
        # Check not inside comment/string on the same line
        ls = src.rfind("\n", 0, idx) + 1
        if "//" in src[ls:idx] or src[ls:idx].count('"') % 2 == 1:
            out.append(src[i:idx + 3])
            i = idx + 3
            continue
        # Find matching >>>
        end_cfg = src.find(">>>", idx + 3)
        if end_cfg < 0:
            out.append(src[i:])
            break
        # Find opening '(' after >>>
        p = end_cfg + 3
        while p < n and src[p] in " \t\r\n":
            p += 1
        if p >= n or src[p] != "(":
            out.append(src[i:end_cfg + 3])
            i = end_cfg + 3
            continue
        end_args = _find_balanced(src, p, "(", ")")
        if end_args < 0:
            out.append(src[i:])
            break

        # Walk backward from idx over optional template args `<...>` and kernel identifier
        k = idx - 1
        while k >= i and src[k] in " \t\r\n":
            k -= 1
        if k >= i and src[k] == ">":
            ang = 1
            k -= 1
            while k >= i and ang > 0:
                if src[k] == ">":
                    ang += 1
                elif src[k] == "<":
                    ang -= 1
                k -= 1
            while k >= i and src[k] in " \t\r\n":
                k -= 1
        id_end = k + 1
        while k >= i and (src[k].isalnum() or src[k] in "_:"):
            k -= 1
        id_start = k + 1
        kname = src[id_start:id_end].strip() or "unknown_kernel"

        out.append(src[i:id_start])
        newlines = src[id_start:end_args + 1].count("\n")
        out.append(f'mock_record_kernel_launch("{kname}")' + ("\n" * newlines))
        i = end_args + 1
    return "".join(out)


def hostify_hip_for_mock_harness(raw_hip: str) -> str:
    no_comments = strip_comments(raw_hip)
    stripped = _strip_device_and_global_functions(no_comments)
    rewritten = _rewrite_kernel_launches(stripped)
    # Neutralize __host__ / __device__ qualifiers if any remain on dual functions
    rewritten = re.sub(r"\b(__host__|__device__|__forceinline__)\b", "", rewritten)
    return rewritten


def extract_function_def(src: str, fn_name: str) -> Optional[str]:
    """O(N) anchor-based balanced-brace function extractor (avoids regex catastrophic backtracking)."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = _find_balanced(src, lp, "(", ")")
        if rp < 0:
            continue
        k = rp + 1
        while k < len(src) and src[k] in " \t\r\n":
            k += 1
        # Skip trailing noexcept / const
        while True:
            tm = re.match(r"(noexcept|const)\b", src[k:])
            if not tm:
                break
            k += tm.end()
            while k < len(src) and src[k] in " \t\r\n":
                k += 1
        if k >= len(src) or src[k] != "{":
            continue
        end_b = _find_balanced(src, k, "{", "}")
        if end_b < 0:
            continue
        # Walk back to start of return type / qualifiers
        start = m.start()
        while start > 0 and src[start - 1] not in ";{}":
            if src[start - 1] == "\n":
                prev_nl = src.rfind("\n", 0, start - 1)
                prev_ln = src[prev_nl + 1:start - 1].lstrip()
                if prev_ln.startswith("#") or prev_ln == "":
                    break
            start -= 1
        while start < m.start() and src[start] in " \t\r\n":
            start += 1
        return src[start:end_b + 1]
    return None


# ---------------------------------------------------------------------------
# Independent Python GGML Q4_K / Q6_K / Q8_0 / BF16 / F32 & GGUF v3 generator
# ---------------------------------------------------------------------------

GGUF_MAGIC = 0x46554747
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30


def fp16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def f32_to_fp16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def f32_to_bf16_bits(val: float) -> int:
    u, = struct.unpack("<I", struct.pack("<f", float(val)))
    # Round-to-nearest-even to BF16
    if (u & 0x7F800000) == 0x7F800000:
        return (u >> 16) & 0xFFFF
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def ref_get_scale_min_k4(j: int, q: Sequence[int]) -> Tuple[int, int]:
    if j < 4:
        d = q[j] & 63
        m = q[j + 4] & 63
    else:
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    return d, m


def ref_dequant_q4_k_block(blk: bytes) -> List[float]:
    assert len(blk) == 144
    d_bits, dmin_bits = struct.unpack("<HH", blk[0:4])
    d = fp16_bits_to_f32(d_bits)
    dmin = fp16_bits_to_f32(dmin_bits)
    scales = blk[4:16]
    qs = blk[16:144]
    out: List[float] = []
    q_off = 0
    is_idx = 0
    for _ in range(4):
        sc1, m1_i = ref_get_scale_min_k4(is_idx + 0, scales)
        sc2, m2_i = ref_get_scale_min_k4(is_idx + 1, scales)
        d1, m1 = d * float(sc1), dmin * float(m1_i)
        d2, m2 = d * float(sc2), dmin * float(m2_i)
        for l in range(32):
            out.append(d1 * float(qs[q_off + l] & 0x0F) - m1)
        for l in range(32):
            out.append(d2 * float(qs[q_off + l] >> 4) - m2)
        q_off += 32
        is_idx += 2
    assert len(out) == 256
    return out


def make_q4_k_block(d_bits: int, dmin_bits: int, sc8: Sequence[int], mn8: Sequence[int], qs: bytes) -> bytes:
    """Pack exact 144-byte Q4_K block from 8x 6-bit scales (0..63), 8x 6-bit mins (0..63), and 128 qs bytes."""
    assert len(sc8) == 8 and len(mn8) == 8 and len(qs) == 128
    q = [0] * 12
    for j in range(4):
        q[j] = (sc8[j] & 63) | (((sc8[j + 4] >> 4) & 3) << 6)
        q[j + 4] = (mn8[j] & 63) | (((mn8[j + 4] >> 4) & 3) << 6)
        q[j + 8] = (sc8[j + 4] & 0x0F) | ((mn8[j + 4] & 0x0F) << 4)
    blk = struct.pack("<HH", d_bits & 0xFFFF, dmin_bits & 0xFFFF) + bytes(q) + qs
    # Self-verify roundtrip of get_scale_min_k4
    for j in range(8):
        rd, rm = ref_get_scale_min_k4(j, q)
        assert rd == (sc8[j] & 63) and rm == (mn8[j] & 63)
    return blk


def ref_dequant_q6_k_block(blk: bytes) -> List[float]:
    assert len(blk) == 210
    ql = blk[0:128]
    qh = blk[128:192]
    sc = struct.unpack("<16b", blk[192:208])
    d_bits, = struct.unpack("<H", blk[208:210])
    d = fp16_bits_to_f32(d_bits)
    out = [0.0] * 256
    ql_off, qh_off, sc_off, y_off = 0, 0, 0, 0
    for _ in range(2):
        for l in range(32):
            is_idx = l // 16
            q1 = ((ql[ql_off + l + 0] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_off + l + 0] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
            out[y_off + l + 0] = d * float(sc[sc_off + is_idx + 0]) * float(q1)
            out[y_off + l + 32] = d * float(sc[sc_off + is_idx + 2]) * float(q2)
            out[y_off + l + 64] = d * float(sc[sc_off + is_idx + 4]) * float(q3)
            out[y_off + l + 96] = d * float(sc[sc_off + is_idx + 6]) * float(q4)
        y_off += 128
        ql_off += 64
        qh_off += 32
        sc_off += 8
    return out


def ref_dequant_q8_0_block(blk: bytes) -> List[float]:
    assert len(blk) == 34
    d_bits, = struct.unpack("<H", blk[0:2])
    d = fp16_bits_to_f32(d_bits)
    qs = struct.unpack("<32b", blk[2:34])
    return [d * float(v) for v in qs]


def build_adversarial_q4_k_matrix(n_out: int, n_in: int, seed: int) -> Tuple[bytes, List[float]]:
    """Build Q4_K [n_out, n_in] covering zero block, max +/- extremes, subnormal fp16 d/dmin,
    all 8 6-bit sub-block high-bit combos (j=4..7), and deterministic pseudo-random blocks."""
    assert n_in % 256 == 0
    nb_row = n_in // 256
    chunks: List[bytes] = []
    ref: List[float] = []
    rng = seed & 0xFFFFFFFF

    def nxt() -> int:
        nonlocal rng
        rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng

    for b_idx in range(n_out * nb_row):
        kind = b_idx % 8
        if kind == 0:
            # All-zero block
            blk = make_q4_k_block(0, 0, [0] * 8, [0] * 8, bytes(128))
        elif kind == 1:
            # High-2-bit stress on j=4..7 (all top bits set = 48..63) + alternating nibbles
            sc8 = [1, 17, 33, 63, 48, 53, 59, 63]
            mn8 = [63, 32, 16, 2, 62, 51, 35, 19]
            qs = bytes([(i * 17 + 0xF0) & 0xFF for i in range(128)])
            blk = make_q4_k_block(f32_to_fp16_bits(0.125), f32_to_fp16_bits(0.0625), sc8, mn8, qs)
        elif kind == 2:
            # Subnormal fp16 d and dmin (smallest positive subnormals: 0x0001 and 0x03FF)
            sc8 = [63, 45, 52, 31, 61, 47, 55, 62]
            mn8 = [12, 24, 36, 48, 57, 39, 29, 60]
            qs = bytes([0xAF if (i & 1) else 0x50 for i in range(128)])
            blk = make_q4_k_block(0x03FF, 0x0015, sc8, mn8, qs)
        elif kind == 3:
            # Negative fp16 d, zero dmin, max nibbles 0xFF
            sc8 = [5, 10, 20, 40, 50, 60, 44, 38]
            mn8 = [0, 0, 0, 0, 0, 0, 0, 0]
            qs = bytes([0xFF] * 128)
            blk = make_q4_k_block(f32_to_fp16_bits(-0.25), 0, sc8, mn8, qs)
        elif kind == 4:
            # Zero d, non-zero dmin (pure negative min term)
            sc8 = [0] * 8
            mn8 = [7, 15, 31, 63, 49, 37, 25, 58]
            qs = bytes([(i * 7) & 0xFF for i in range(128)])
            blk = make_q4_k_block(0, f32_to_fp16_bits(0.03125), sc8, mn8, qs)
        elif kind == 5:
            # Distinct bit patterns isolating each j in 0..7 individually
            sc8 = [3, 6, 12, 24, 49, 50, 52, 56]
            mn8 = [56, 52, 50, 49, 24, 12, 6, 3]
            qs = bytes([((i & 15) | (((15 - (i & 15)) & 15) << 4)) for i in range(128)])
            blk = make_q4_k_block(f32_to_fp16_bits(0.05), f32_to_fp16_bits(0.02), sc8, mn8, qs)
        else:
            sc8 = [(nxt() >> 26) & 63 for _ in range(8)]
            mn8 = [(nxt() >> 26) & 63 for _ in range(8)]
            d_val = (((nxt() >> 16) % 200) - 100) / 1000.0
            dm_val = ((nxt() >> 16) % 100) / 1000.0
            qs = bytes([(nxt() >> 24) & 0xFF for _ in range(128)])
            blk = make_q4_k_block(f32_to_fp16_bits(d_val), f32_to_fp16_bits(dm_val), sc8, mn8, qs)
        chunks.append(blk)
        ref.extend(ref_dequant_q4_k_block(blk))
    return b"".join(chunks), ref


def build_adversarial_q6_k_matrix(n_out: int, n_in: int, seed: int) -> Tuple[bytes, List[float]]:
    """Build Q6_K [n_out, n_in] covering zero block, negative/positive int8 scales (-128..+127),
    all qh 2-bit states (0..3), q=0 (-32) and q=63 (+31), subnormal fp16 d, and random blocks."""
    assert n_in % 256 == 0
    nb_row = n_in // 256
    chunks: List[bytes] = []
    ref: List[float] = []
    rng = seed & 0xFFFFFFFF

    def nxt() -> int:
        nonlocal rng
        rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng

    for b_idx in range(n_out * nb_row):
        kind = b_idx % 6
        if kind == 0:
            # Zero block
            blk = bytes(210)
        elif kind == 1:
            # Extreme signed int8 scales (-128, -65, -1, 0, +1, +64, +127, ...) + all qh bit pairs
            ql = bytes([((i * 13) & 0xFF) for i in range(128)])
            qh = bytes([((i * 0x1B) & 0xFF) for i in range(64)])
            scs = [-128, -97, -64, -33, -17, -1, 0, 1, 17, 33, 64, 97, 127, -120, 111, -55]
            blk = ql + qh + struct.pack("<16b", *scs) + struct.pack("<H", f32_to_fp16_bits(0.015625))
        elif kind == 2:
            # Pure q=0 (-> -32) and q=63 (-> +31) boundary test to catch missing -32 bias
            ql = bytes([0x00 if (i < 64) else 0xFF for i in range(128)])
            qh = bytes([0x00 if (i < 32) else 0xFF for i in range(64)])
            scs = [1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32, 64, -64, 127, -128]
            blk = ql + qh + struct.pack("<16b", *scs) + struct.pack("<H", f32_to_fp16_bits(0.03125))
        elif kind == 3:
            # Subnormal fp16 d (0x02AA) with alternating negative scales
            ql = bytes([0x5A if (i & 1) else 0xA5 for i in range(128)])
            qh = bytes([0xE4 for _ in range(64)])  # 11_10_01_00 exercises all 4 2-bit shifts!
            scs = [(-1 if (k & 1) else 1) * (10 + k * 7) for k in range(16)]
            blk = ql + qh + struct.pack("<16b", *scs) + struct.pack("<H", 0x02AA)
        else:
            ql = bytes([(nxt() >> 24) & 0xFF for _ in range(128)])
            qh = bytes([(nxt() >> 24) & 0xFF for _ in range(64)])
            scs = [((nxt() >> 24) & 0xFF) - 128 for _ in range(16)]
            d_val = (((nxt() >> 16) % 200) - 100) / 4000.0
            blk = ql + qh + struct.pack("<16b", *scs) + struct.pack("<H", f32_to_fp16_bits(d_val))
        chunks.append(blk)
        ref.extend(ref_dequant_q6_k_block(blk))
    return b"".join(chunks), ref


def build_adversarial_q8_0_matrix(n_out: int, n_in: int, seed: int) -> Tuple[bytes, List[float]]:
    assert n_in % 32 == 0
    nb_row = n_in // 32
    chunks: List[bytes] = []
    ref: List[float] = []
    rng = seed & 0xFFFFFFFF

    def nxt() -> int:
        nonlocal rng
        rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng

    for b_idx in range(n_out * nb_row):
        if b_idx % 5 == 0:
            blk = bytes(34)
        elif b_idx % 5 == 1:
            qs = [(-128 if (k == 0) else (127 if (k == 31) else ((k * 9) % 255) - 127)) for k in range(32)]
            blk = struct.pack("<H", f32_to_fp16_bits(0.0078125)) + struct.pack("<32b", *qs)
        else:
            d_val = (((nxt() >> 16) % 100) - 50) / 1000.0
            qs = [((nxt() >> 24) & 0xFF) - 128 for _ in range(32)]
            blk = struct.pack("<H", f32_to_fp16_bits(d_val)) + struct.pack("<32b", *qs)
        chunks.append(blk)
        ref.extend(ref_dequant_q8_0_block(blk))
    return b"".join(chunks), ref


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, val) -> bytes:
    buf = bytearray()
    buf += _gguf_str(key)
    buf += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        buf += struct.pack("<I", int(val))
    elif vtype == GGUF_TYPE_INT32:
        buf += struct.pack("<i", int(val))
    elif vtype == GGUF_TYPE_FLOAT32:
        buf += struct.pack("<f", float(val))
    elif vtype == GGUF_TYPE_BOOL:
        buf += struct.pack("<B", 1 if val else 0)
    elif vtype == GGUF_TYPE_STRING:
        buf += _gguf_str(str(val))
    elif vtype == GGUF_TYPE_ARRAY:
        elem_t, items = val
        buf += struct.pack("<IQ", elem_t, len(items))
        for it in items:
            if elem_t == GGUF_TYPE_INT32:
                buf += struct.pack("<i", int(it))
            elif elem_t == GGUF_TYPE_UINT32:
                buf += struct.pack("<I", int(it))
            elif elem_t == GGUF_TYPE_BOOL:
                buf += struct.pack("<B", 1 if it else 0)
            elif elem_t == GGUF_TYPE_STRING:
                buf += _gguf_str(str(it))
            else:
                raise ValueError(f"unsupported array elem_t={elem_t}")
    else:
        raise ValueError(f"unsupported vtype={vtype}")
    return bytes(buf)


@dataclasses.dataclass
class SyntheticGgufBundle:
    gguf_bytes: bytes
    # Expected float golden values keyed by unique logical shape/label
    fc_ref: List[float]          # shape (n_in=1536, n_out=512), Q4_K
    ffn_down_ref: List[float]    # shape (n_in=1024, n_out=512), Q6_K
    o_proj_ref: List[float]      # shape (n_in=512,  n_out=512), Q8_0
    qkv_ref: List[float]         # shape (n_in=512,  n_out=768), Q4_K+Q4_K+Q6_K
    gu_ref: List[float]          # shape (n_in=512,  n_out=2048), Q4_K+Q8_0
    enc_norm_ref: List[float]    # len 512 F32 (distinct fingerprint)
    out_norm_ref: List[float]    # len 512 F32 (distinct fingerprint)
    attn_norm_ref: List[float]   # len 512 F32
    ffn_norm_ref: List[float]    # len 512 F32
    attn_conv_ref: List[float]   # len 4*512 F32
    ffn_conv_ref: List[float]    # len 4*512 F32
    pred_cb_bf16: List[int]      # 64*256 uint16 BF16 from Q4_K
    succ_cb_bf16: List[int]      # 64*256 uint16 BF16 from Q4_K


def build_synthetic_dflash2_gguf(
    *,
    magic: int = GGUF_MAGIC,
    version: int = 3,
    n_embd: int = 512,
    n_inter: int = 1024,
    n_layers: int = 1,
    n_heads: int = 4,
    n_kv: int = 1,
    head_dim: int = 128,
    vocab_size: int = 64,
    mask_token_id: int = 37,
    block_size: int = 4,
    sliding_window: int = 64,
    tap_layers: Optional[List[int]] = None,
    omit_target_layers: bool = False,
    dup_tensor_name: bool = False,
    omit_tensor_name: Optional[str] = None,
    truncate_tail_bytes: int = 0,
) -> SyntheticGgufBundle:
    """Construct a real GGUF v3 binary matching exact Qwen4-35B-A3B-DFlash2 schema with compact valid shapes."""
    if tap_layers is None:
        tap_layers = [2, 5, 8]  # TAP_N = 3 * 512 = 1536 (globally unique shape!)
    N = n_embd
    I = n_inter
    HQ = n_heads * head_dim
    KV = n_kv * head_dim
    TAP_N = max(1, len(tap_layers)) * N
    DYN_R = 2 * 2 * (N // 16)  # 128 for N=512

    kvs: List[Tuple[str, int, object]] = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("general.name", GGUF_TYPE_STRING, "Qwen4-35B-A3B-DFlash2-Test"),
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("dflash.block_count", GGUF_TYPE_UINT32, n_layers),
        ("dflash.context_length", GGUF_TYPE_UINT32, 8192),
        ("dflash.embedding_length", GGUF_TYPE_UINT32, N),
        ("dflash.feed_forward_length", GGUF_TYPE_UINT32, I),
        ("dflash.attention.head_count", GGUF_TYPE_UINT32, n_heads),
        ("dflash.attention.head_count_kv", GGUF_TYPE_UINT32, n_kv),
        ("dflash.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.rope.dimension_count", GGUF_TYPE_UINT32, head_dim),
        ("dflash.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("dflash.attention.causal", GGUF_TYPE_BOOL, True),
        ("dflash.block_size", GGUF_TYPE_UINT32, block_size),
        ("dflash.conv_kernel_size", GGUF_TYPE_UINT32, 2),
        ("dflash.conv_group_size", GGUF_TYPE_UINT32, 16),
        ("dflash.selector_rank", GGUF_TYPE_UINT32, 256),
        ("dflash.selector_top_k", GGUF_TYPE_UINT32, 16),
        ("dflash.target_feature", GGUF_TYPE_STRING, "hc_mixed"),
        ("dflash.attention.sliding_window", GGUF_TYPE_UINT32, sliding_window),
        ("dflash.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [True] * max(1, n_layers))),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [f"t{i}" for i in range(vocab_size)])),
        ("tokenizer.ggml.mask_token_id", GGUF_TYPE_INT32 if mask_token_id < 0 else GGUF_TYPE_UINT32, mask_token_id),
    ]
    if not omit_target_layers:
        kvs.append(("dflash.target_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, tap_layers)))

    # Build distinct F32 norm & conv_base fingerprints
    enc_norm_ref = [1.10 + 0.001 * i for i in range(N)]
    out_norm_ref = [2.50 - 0.001 * i for i in range(N)]
    attn_norm_ref = [0.35 + 0.0005 * i for i in range(N)]
    ffn_norm_ref = [0.75 + 0.0005 * i for i in range(N)]
    q_norm_ref = [1.20 + 0.002 * i for i in range(head_dim)]
    k_norm_ref = [1.45 - 0.002 * i for i in range(head_dim)]
    attn_conv_ref = [0.10 + 0.0001 * i for i in range(4 * N)]
    ffn_conv_ref = [-0.20 + 0.00015 * i for i in range(4 * N)]

    # Build quantized matrices (only when aligned so malformed-dim tests still serialize cleanly)
    q4_aligned = (N % 256 == 0 and I % 256 == 0 and TAP_N % 256 == 0 and HQ % 256 == 0)
    if q4_aligned:
        fc_raw, fc_ref = build_adversarial_q4_k_matrix(N, TAP_N, 101)
        sel_h_raw, _ = build_adversarial_q4_k_matrix(256, N, 102)
        pred_raw, pred_ref = build_adversarial_q4_k_matrix(vocab_size, 256, 103)
        succ_raw, succ_ref = build_adversarial_q4_k_matrix(vocab_size, 256, 104)
        acp_raw, _ = build_adversarial_q4_k_matrix(DYN_R, N, 201)
        mcp_raw, _ = build_adversarial_q4_k_matrix(DYN_R, N, 202)
        q_raw, q_ref = build_adversarial_q4_k_matrix(HQ, N, 203)
        k_raw, k_ref = build_adversarial_q4_k_matrix(KV, N, 204)
        v_raw, v_ref = build_adversarial_q6_k_matrix(KV, N, 205)
        o_raw, o_ref = build_adversarial_q8_0_matrix(N, HQ, 206)
        g_raw, g_ref = build_adversarial_q4_k_matrix(I, N, 207)
        u_raw, u_ref = build_adversarial_q8_0_matrix(I, N, 208)
        d_raw, d_ref = build_adversarial_q6_k_matrix(N, I, 209)
        qkv_ref = q_ref + k_ref + v_ref
        gu_ref = g_ref + u_ref
        pred_cb_bf16 = [f32_to_bf16_bits(x) for x in pred_ref]
        succ_cb_bf16 = [f32_to_bf16_bits(x) for x in succ_ref]
        t_q4, t_q6, t_q8 = GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0
    else:
        # F32 fallback payloads for malformed-dimension negative test
        fc_ref, d_ref, o_ref, qkv_ref, gu_ref = [], [], [], [], []
        pred_cb_bf16, succ_cb_bf16 = [], []
        fc_raw = struct.pack(f"<{N * TAP_N}f", *([0.0] * (N * TAP_N)))
        sel_h_raw = struct.pack(f"<{256 * N}f", *([0.0] * (256 * N)))
        pred_raw = struct.pack(f"<{vocab_size * 256}f", *([0.0] * (vocab_size * 256)))
        succ_raw = pred_raw
        acp_raw = struct.pack(f"<{DYN_R * N}f", *([0.0] * (DYN_R * N)))
        mcp_raw = acp_raw
        q_raw = struct.pack(f"<{HQ * N}f", *([0.0] * (HQ * N)))
        k_raw = struct.pack(f"<{KV * N}f", *([0.0] * (KV * N)))
        v_raw = k_raw
        o_raw = struct.pack(f"<{N * HQ}f", *([0.0] * (N * HQ)))
        g_raw = struct.pack(f"<{I * N}f", *([0.0] * (I * N)))
        u_raw = g_raw
        d_raw = struct.pack(f"<{N * I}f", *([0.0] * (N * I)))
        t_q4 = t_q6 = t_q8 = GGML_TYPE_F32

    def pack_f32(vals: Sequence[float]) -> bytes:
        return struct.pack(f"<{len(vals)}f", *vals)

    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = [
        ("enc.output_norm.weight", (N,), GGML_TYPE_F32, pack_f32(enc_norm_ref)),
        ("fc.weight", (TAP_N, N), t_q4, fc_raw),
        ("output_norm.weight", (N,), GGML_TYPE_F32, pack_f32(out_norm_ref)),
        ("selector_hidden.weight", (N, 256), t_q4, sel_h_raw),
        ("selector_predecessor.weight", (256, vocab_size), t_q4, pred_raw),
        ("selector_successor.weight", (256, vocab_size), t_q4, succ_raw),
    ]
    for l in range(n_layers):
        p = f"blk.{l}."
        tensors.extend([
            (p + "attn_conv_base", (N, 2, 2), GGML_TYPE_F32, pack_f32(attn_conv_ref)),
            (p + "attn_conv_proj.weight", (N, DYN_R), t_q4, acp_raw),
            (p + "attn_k.weight", (N, KV), t_q4, k_raw),
            (p + "attn_k_norm.weight", (head_dim,), GGML_TYPE_F32, pack_f32(k_norm_ref)),
            (p + "attn_norm.weight", (N,), GGML_TYPE_F32, pack_f32(attn_norm_ref)),
            (p + "attn_output.weight", (HQ, N), t_q8, o_raw),
            (p + "attn_q.weight", (N, HQ), t_q4, q_raw),
            (p + "attn_q_norm.weight", (head_dim,), GGML_TYPE_F32, pack_f32(q_norm_ref)),
            (p + "attn_v.weight", (N, KV), t_q6, v_raw),
            (p + "ffn_conv_base", (N, 2, 2), GGML_TYPE_F32, pack_f32(ffn_conv_ref)),
            (p + "ffn_conv_proj.weight", (N, DYN_R), t_q4, mcp_raw),
            (p + "ffn_down.weight", (I, N), t_q6, d_raw),
            (p + "ffn_gate.weight", (N, I), t_q4, g_raw),
            (p + "ffn_norm.weight", (N,), GGML_TYPE_F32, pack_f32(ffn_norm_ref)),
            (p + "ffn_up.weight", (N, I), t_q8, u_raw),
        ])

    if omit_tensor_name:
        tensors = [t for t in tensors if t[0] != omit_tensor_name]
    if dup_tensor_name and tensors:
        tensors.append(tensors[0])

    # Assemble GGUF binary with 32-byte alignment
    align = 32
    header = bytearray()
    header += struct.pack("<IIQQ", magic, version, len(tensors), len(kvs))
    for k, vt, vv in kvs:
        header += _gguf_kv(k, vt, vv)

    data_blob = bytearray()
    for nm, dims, tt, raw in tensors:
        while len(data_blob) % align != 0:
            data_blob.append(0)
        off = len(data_blob)
        data_blob += raw
        header += _gguf_str(nm)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", tt, off)

    while len(header) % align != 0:
        header.append(0)
    full_bytes = bytes(header) + bytes(data_blob)
    if truncate_tail_bytes > 0 and truncate_tail_bytes < len(full_bytes):
        full_bytes = full_bytes[:-truncate_tail_bytes]

    return SyntheticGgufBundle(
        gguf_bytes=full_bytes,
        fc_ref=fc_ref,
        ffn_down_ref=d_ref,
        o_proj_ref=o_ref,
        qkv_ref=qkv_ref,
        gu_ref=gu_ref,
        enc_norm_ref=enc_norm_ref,
        out_norm_ref=out_norm_ref,
        attn_norm_ref=attn_norm_ref,
        ffn_norm_ref=ffn_norm_ref,
        attn_conv_ref=attn_conv_ref,
        ffn_conv_ref=ffn_conv_ref,
        pred_cb_bf16=pred_cb_bf16,
        succ_cb_bf16=succ_cb_bf16,
    )


# ---------------------------------------------------------------------------
# R1 Auditor: 4-mode preprocessing, HIP hygiene, public ABI, live env CCT
# ---------------------------------------------------------------------------

REQUIRED_PUBLIC_METHODS: Tuple[str, ...] = (
    "load",
    "clone_shared_weights_from",
    "release",
    "bind_host_embed",
    "bind_head",
    "context",
    "draft",
    "draft_launch",
    "draft_finish",
    "reset",
    "tap_hc_mean",
    "loaded",
    "config",
    "stream",
    "vram_bytes",
)

# 2 build modes x 13 env tokens = 26 CCT rows
ENV_U4_CCT_TOKENS: Tuple[Tuple[Optional[str], Optional[bool]], ...] = (
    (None, None),      # unset -> build-mode default (HIP: true, MUSA: false)
    ("", None),        # empty -> build-mode default (HIP: true, MUSA: false)
    ("1", True),
    ("0", False),
    ("2", None),       # invalid -> SIGABRT
    ("true", None),    # invalid -> SIGABRT
    ("false", None),   # invalid -> SIGABRT
    ("yes", None),     # invalid -> SIGABRT
    ("on", None),      # invalid -> SIGABRT
    (" 1", None),      # invalid -> SIGABRT
    ("1 ", None),      # invalid -> SIGABRT
    ("01", None),      # invalid -> SIGABRT
    ("-1", None),      # invalid -> SIGABRT
)


def audit_r1_static(hpp_src: str, hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    for label, src in (("musa_fast_dflash2.hpp", hpp_src), ("musa_fast_dflash2.hip", hip_src)):
        for mname, macros in BUILD_MODES.items():
            view, errs = preprocess_mode(src, macros)
            for e in errs:
                findings.append(Finding("R1_PP_ERR", f"{label}[{mname}]", e))
            if not view.strip():
                findings.append(Finding("R1_EMPTY_VIEW", f"{label}[{mname}]", "preprocessed view is empty"))
                continue

            if mname.startswith("HIP_"):
                if re.search(r"\b__musa_[A-Za-z0-9_]*", view):
                    findings.append(Finding("R1_HIP_MUSA_INTRINSIC_LEAK", f"{label}[{mname}]", "__musa_* leaked into HIP"))
                if re.search(r"herd_musa_fast_math\.cuh|herd::musa_math::", view):
                    findings.append(Finding("R1_HIP_MUSA_MATH_LEAK", f"{label}[{mname}]", "herd_musa_fast_math leaked into HIP"))
                if re.search(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\b", view):
                    findings.append(Finding("R1_HIP_SHFL_LEAK", f"{label}[{mname}]", "__shfl* leaked into HIP (0-shfl contract)"))
                if label.endswith(".hpp"):
                    if re.search(r"non-MUSA build|MusaFastDflash2\s*\(\s*\)\s*=\s*default\s*;", view):
                        findings.append(Finding("R1_HPP_HIP_FELL_INTO_STUB", f"{label}[{mname}]", "HIP view fell into #else stub branch"))

            if label.endswith(".hpp") and mname.endswith("_HOST"):
                if not re.search(r"\bmusa_fast_dflash2_enabled\s*\(\s*\)", view):
                    findings.append(Finding("R1_HPP_MISSING_ENABLED_FN", f"{label}[{mname}]", "missing musa_fast_dflash2_enabled()"))
                for meth in REQUIRED_PUBLIC_METHODS:
                    if not re.search(rf"\b{re.escape(meth)}\s*\(", view):
                        findings.append(Finding("R1_HPP_MISSING_METHOD", f"{label}[{mname}]", f"missing public method {meth}()"))

            if label.endswith(".hip") and mname == "HIP_CXX_HOST":
                if not re.search(r"HERD_MUSA_FAST_DF2_U4", view):
                    findings.append(Finding("R1_HIP_MISSING_U4_ENV", label, "missing HERD_MUSA_FAST_DF2_U4"))
                if not re.search(r"\bMusaFastDflash2::load\b", view):
                    findings.append(Finding("R1_HIP_MISSING_LOAD_IMPL", label, "MusaFastDflash2::load missing in HIP_CXX_HOST"))
                if not re.search(r"\bMusaFastDflash2::tap_hc_mean\b", view):
                    findings.append(Finding("R1_HIP_MISSING_TAP_HC_MEAN_IMPL", label, "MusaFastDflash2::tap_hc_mean missing in HIP_CXX_HOST"))
    return findings


def run_live_r1_env_cct(hip_src: str, tmpdir: Path) -> List[Finding]:
    """Extract live U4 env parser in both HIP and MUSA views and run 26-row subprocess CCT (ASan+UBSan)."""
    findings: List[Finding] = []
    tmpdir.mkdir(parents=True, exist_ok=True)
    for mode_tag, macros, expected_default in (
        ("HIP", BUILD_MODES["HIP_CXX_HOST"], True),
        ("MUSA", BUILD_MODES["MUSA_CXX_HOST"], False),
    ):
        view, errs = preprocess_mode(hip_src, macros)
        if errs:
            findings.append(Finding("R1_ENV_PP_ERR", mode_tag, "; ".join(errs)))
            continue
        fn_parse = extract_function_def(view, "fast_df2_parse_u4_env_value")
        fn_u4 = extract_function_def(view, "musa_fast_df2_u4_enabled")
        if not fn_u4:
            findings.append(Finding("R1_ENV_FN_MISSING", mode_tag, "musa_fast_df2_u4_enabled() not found"))
            continue
        # Ensure we call the real function directly (strip static/inline if needed for linkage)
        extracted = ((fn_parse + "\n") if fn_parse else "") + fn_u4
        cpp_code = (
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
            + extracted
            + "\nint main(int argc, char** argv) {\n"
            "  if (argc >= 2 && std::strcmp(argv[1], \"__UNSET__\") == 0) {\n"
            "    unsetenv(\"HERD_MUSA_FAST_DF2_U4\");\n"
            "  } else if (argc >= 2) {\n"
            "    setenv(\"HERD_MUSA_FAST_DF2_U4\", argv[1], 1);\n"
            "  }\n"
            "  const bool res = musa_fast_df2_u4_enabled();\n"
            "  std::printf(\"RES=%d\\n\", res ? 1 : 0);\n"
            "  return 0;\n"
            "}\n"
        )
        src_p = tmpdir / f"env_cct_{mode_tag}.cpp"
        bin_p = tmpdir / f"env_cct_{mode_tag}"
        src_p.write_text(cpp_code, encoding="utf-8")
        comp = subprocess.run(
            [CXX_BIN, "-std=c++20", "-O1", "-fsanitize=address,undefined", str(src_p), "-o", str(bin_p)],
            text=True, capture_output=True, timeout=60,
        )
        if comp.returncode != 0:
            findings.append(Finding("R1_ENV_COMPILE_FAIL", mode_tag, comp.stderr[-1000:]))
            continue

        for raw_val, explicit_exp in ENV_U4_CCT_TOKENS:
            arg = "__UNSET__" if raw_val is None else raw_val
            env = os.environ.copy()
            env.pop("HERD_MUSA_FAST_DF2_U4", None)
            env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1"
            proc = subprocess.run([str(bin_p), arg], env=env, text=True, capture_output=True, timeout=15)
            is_valid = raw_val in (None, "", "0", "1")
            if is_valid:
                want = expected_default if explicit_exp is None else explicit_exp
                want_line = f"RES={1 if want else 0}"
                if proc.returncode != 0 or want_line not in proc.stdout:
                    findings.append(
                        Finding(
                            "R1_ENV_VALID_MISMATCH",
                            f"{mode_tag}[val={raw_val!r}]",
                            f"rc={proc.returncode} out={proc.stdout!r} err={proc.stderr!r} expected={want_line}",
                        )
                    )
            else:
                # Invalid token MUST fail closed via SIGABRT (rc == -6 or 134)
                aborted = (proc.returncode == -signal.SIGABRT) or (proc.returncode == 128 + signal.SIGABRT)
                if not aborted:
                    findings.append(
                        Finding(
                            "R1_ENV_INVALID_DID_NOT_ABORT",
                            f"{mode_tag}[val={raw_val!r}]",
                            f"expected SIGABRT, got rc={proc.returncode} out={proc.stdout!r} err={proc.stderr!r}",
                        )
                    )
    return findings


# ---------------------------------------------------------------------------
# R2 Static Schema Auditor (81-tensor map + GGUF/safetensors dual-path check)
# ---------------------------------------------------------------------------

REQUIRED_GGUF_TOKENS: Tuple[str, ...] = (
    "enc.output_norm.weight",
    "fc.weight",
    "output_norm.weight",
    "selector_hidden.weight",
    "selector_predecessor.weight",
    "selector_successor.weight",
    "attn_norm.weight",
    "ffn_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_conv_base",
    "ffn_conv_base",
    "attn_conv_proj.weight",
    "ffn_conv_proj.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "dflash.block_count",
    "dflash.embedding_length",
    "dflash.feed_forward_length",
    "dflash.attention.head_count",
    "dflash.attention.head_count_kv",
    "dflash.block_size",
    "dflash.target_layers",
    "tokenizer.ggml.mask_token_id",
)


def audit_r2_static_schema(hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    view, errs = preprocess_mode(hip_src, BUILD_MODES["HIP_CXX_HOST"])
    if errs:
        return [Finding("R2_PP_ERR", "musa_fast_dflash2.hip", "; ".join(errs))]
    if ".gguf" not in view:
        findings.append(Finding("R2_GGUF_DISPATCH_MISSING", "musa_fast_dflash2.hip", "no .gguf suffix dispatch found"))
    if "config.json" not in view or "model.safetensors" not in view:
        findings.append(Finding("R2_SAFETENSORS_PATH_DROPPED", "musa_fast_dflash2.hip", "safetensors directory path missing"))
    for tok in REQUIRED_GGUF_TOKENS:
        if tok not in view:
            findings.append(Finding("R2_GGUF_KEY_OR_TENSOR_MISSING", "musa_fast_dflash2.hip", f"missing GGUF token {tok!r}"))
    return findings


# ---------------------------------------------------------------------------
# Live C++20 ASan+UBSan Mock-CUDA + Spy-IMMA Host Harness (drives R2 + R3!)
# ---------------------------------------------------------------------------

MOCK_CUDA_RUNTIME_H = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using cudaError_t = int;
using hipError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr hipError_t hipSuccess = 0;

struct MockCudaStreamObj { int id; };
struct MockCudaEventObj { int id; };
using cudaStream_t = MockCudaStreamObj*;
using cudaEvent_t = MockCudaEventObj*;
using hipStream_t = cudaStream_t;
using hipEvent_t = cudaEvent_t;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};
constexpr unsigned cudaStreamNonBlocking = 1u;
constexpr unsigned cudaEventDisableTiming = 2u;

struct MockPackRec {
    int n_in = 0;
    int n_out = 0;
    bool is_u4 = false;
    void* dst_buf = nullptr;
    std::vector<float> f32;
};

struct MockMemcpyRec {
    void* dst = nullptr;
    size_t bytes = 0;
    cudaMemcpyKind kind = cudaMemcpyHostToDevice;
    std::vector<uint8_t> data;
};

struct MockCudaState {
    std::mutex mu;
    int cur_dev = 0;
    int next_stream_id = 1;
    int next_event_id = 1;
    std::unordered_map<void*, size_t> dev_allocs;
    std::unordered_map<void*, size_t> host_allocs;
    std::unordered_set<void*> streams;
    std::unordered_set<void*> events;
    std::vector<void*> synced_events;
    std::vector<void*> recorded_events;
    std::vector<std::string> launched_kernels;
    std::vector<MockPackRec> packs;
    std::vector<MockMemcpyRec> h2d_copies;
    size_t double_free_errors = 0;

    void reset_logs() {
        std::lock_guard<std::mutex> lk(mu);
        synced_events.clear();
        recorded_events.clear();
        launched_kernels.clear();
        packs.clear();
        h2d_copies.clear();
    }
};

inline MockCudaState& mock_cuda() {
    static MockCudaState st;
    return st;
}

inline void mock_record_kernel_launch(const char* name) {
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    st.launched_kernels.emplace_back(name ? name : "");
}

inline const char* cudaGetErrorString(cudaError_t) { return "mock_cuda_err"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) {
    if (!dev) return cudaErrorInvalidValue;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    *dev = st.cur_dev;
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int dev) {
    if (dev < 0 || dev > 7) return cudaErrorInvalidValue;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    st.cur_dev = dev;
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** ptr, size_t bytes) {
    if (!ptr) return cudaErrorInvalidValue;
    size_t sz = bytes > 0 ? bytes : 16u;
    void* p = std::calloc(1, sz);
    if (!p) return cudaErrorInvalidValue;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    st.dev_allocs[p] = sz;
    *ptr = p;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* ptr) {
    if (!ptr) return cudaSuccess;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.dev_allocs.find(ptr);
    if (it == st.dev_allocs.end()) {
        ++st.double_free_errors;
        return cudaErrorInvalidValue;
    }
    st.dev_allocs.erase(it);
    std::free(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** ptr, size_t bytes) {
    if (!ptr) return cudaErrorInvalidValue;
    size_t sz = bytes > 0 ? bytes : 16u;
    void* p = std::calloc(1, sz);
    if (!p) return cudaErrorInvalidValue;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    st.host_allocs[p] = sz;
    *ptr = p;
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* ptr) {
    if (!ptr) return cudaSuccess;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.host_allocs.find(ptr);
    if (it == st.host_allocs.end()) {
        ++st.double_free_errors;
        return cudaErrorInvalidValue;
    }
    st.host_allocs.erase(it);
    std::free(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    if (bytes > 0) {
        if (!dst || !src) return cudaErrorInvalidValue;
        std::memcpy(dst, src, bytes);
    }
    if (kind == cudaMemcpyHostToDevice && bytes > 0 && bytes <= 131072u) {
        auto& st = mock_cuda();
        std::lock_guard<std::mutex> lk(st.mu);
        MockMemcpyRec rec;
        rec.dst = dst;
        rec.bytes = bytes;
        rec.kind = kind;
        rec.data.resize(bytes);
        std::memcpy(rec.data.data(), src, bytes);
        st.h2d_copies.push_back(std::move(rec));
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t) {
    return cudaMemcpy(dst, src, bytes, kind);
}
inline cudaError_t cudaMemset(void* dst, int v, size_t bytes) {
    if (bytes > 0) {
        if (!dst) return cudaErrorInvalidValue;
        std::memset(dst, v, bytes);
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* dst, int v, size_t bytes, cudaStream_t) {
    return cudaMemset(dst, v, bytes);
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* out, unsigned) {
    if (!out) return cudaErrorInvalidValue;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    auto* obj = new MockCudaStreamObj{st.next_stream_id++};
    st.streams.insert(obj);
    *out = obj;
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return cudaSuccess;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.streams.erase(s)) {
        ++st.double_free_errors;
        return cudaErrorInvalidValue;
    }
    delete s;
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* out) {
    if (!out) return cudaErrorInvalidValue;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    auto* obj = new MockCudaEventObj{st.next_event_id++};
    st.events.insert(obj);
    *out = obj;
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* out, unsigned) { return cudaEventCreate(out); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if (!e) return cudaSuccess;
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.events.erase(e)) {
        ++st.double_free_errors;
        return cudaErrorInvalidValue;
    }
    delete e;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) {
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    st.recorded_events.push_back(e);
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    st.synced_events.push_back(e);
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
    if (ms) *ms = 0.5f;
    return cudaSuccess;
}

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {}
};
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };

#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipHostMalloc(p, b, f) cudaMallocHost((p), (b))
#define hipHostFree cudaFreeHost
#define hipMemcpy cudaMemcpy
#define hipMemcpyAsync cudaMemcpyAsync
#define hipMemset cudaMemset
#define hipMemsetAsync cudaMemsetAsync
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#define hipStreamDestroy cudaStreamDestroy
#define hipStreamSynchronize cudaStreamSynchronize
#define hipStreamWaitEvent cudaStreamWaitEvent
#define hipEventCreate cudaEventCreate
#define hipEventCreateWithFlags cudaEventCreateWithFlags
#define hipEventDestroy cudaEventDestroy
#define hipEventRecord cudaEventRecord
#define hipEventSynchronize cudaEventSynchronize
#define hipEventElapsedTime cudaEventElapsedTime
#define hipSetDevice cudaSetDevice
#define hipGetDevice cudaGetDevice
#define hipGetLastError cudaGetLastError
#define hipGetErrorString cudaGetErrorString
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipStreamNonBlocking cudaStreamNonBlocking
#define hipEventDisableTiming cudaEventDisableTiming
"""

MOCK_CUDA_FP16_H = r"""#pragma once
#include <cstdint>
struct __half { uint16_t raw; };
"""

MOCK_HIP_RUNTIME_H = r"""#pragma once
#include <cuda_runtime.h>
"""

MOCK_ROCM_COMPAT_CUH = r"""#pragma once
#include <cuda_runtime.h>
"""

MOCK_SPY_IMMA_AND_MAIN_CPP = r"""
#include <cuda_runtime.h>
#include "imma_repack.hpp"
#include "imma_u4_experts.hpp"
#include "musa_fast_dflash2.hpp"
#include <strata/kernels/native_mmvq.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace herd::grouped_moe {

static std::unordered_map<const void*, ImmaU4DenseMeta> g_mock_u4_reg;

static void record_pack(bool is_u4, const float* src_f32, uint8_t* dst_buf,
                        int n_in, int n_out, int row_begin, int row_end) {
    if (!src_f32 || !dst_buf || n_in <= 0 || n_out <= 0 || row_begin < 0 || row_end > n_out || row_begin >= row_end) {
        return;
    }
    auto& st = mock_cuda();
    std::lock_guard<std::mutex> lk(st.mu);
    MockPackRec* target = nullptr;
    for (auto& rec : st.packs) {
        if (rec.dst_buf == dst_buf && rec.n_in == n_in && rec.n_out == n_out && rec.is_u4 == is_u4) {
            target = &rec;
            break;
        }
    }
    if (!target) {
        MockPackRec nr;
        nr.n_in = n_in;
        nr.n_out = n_out;
        nr.is_u4 = is_u4;
        nr.dst_buf = dst_buf;
        nr.f32.assign(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), 0.0f);
        st.packs.push_back(std::move(nr));
        target = &st.packs.back();
    }
    const size_t nrows = static_cast<size_t>(row_end - row_begin);
    // Support both whole-matrix base pointer (row_begin == 0) and chunk-base pointer conventions.
    const float* copy_src = (row_begin == 0 && row_end == n_out) ? src_f32 : src_f32;
    std::memcpy(target->f32.data() + static_cast<size_t>(row_begin) * static_cast<size_t>(n_in),
                copy_src, nrows * static_cast<size_t>(n_in) * sizeof(float));
    dst_buf[0] = is_u4 ? 0xA4u : 0xA8u;
}

void imma_pack_u4_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end) {
    record_pack(true, src_f32, dst_buf, n_in, n_out, row_begin, row_end);
}

void imma_pack_u8_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end) {
    record_pack(false, src_f32, dst_buf, n_in, n_out, row_begin, row_end);
}

const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* ptr) noexcept {
    auto it = g_mock_u4_reg.find(ptr);
    return (it == g_mock_u4_reg.end()) ? nullptr : &it->second;
}

bool imma_quant_compact_u8(const float* x, const void*, int n_in, int rows,
                           void* scratch, size_t scratch_bytes, void*,
                           ImmaCompactX* out, const uint16_t*) {
    if (!x || !scratch || !out || n_in <= 0 || rows <= 0) return false;
    const size_t need = imma_compact_x_bytes(n_in, rows);
    if (need == 0 || need > scratch_bytes) return false;
    auto* base = static_cast<uint8_t*>(scratch);
    const size_t codes_b = imma_align16(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
    const size_t scales_b = imma_align16(static_cast<size_t>(rows) * sizeof(float));
    out->x_u32 = reinterpret_cast<const uint32_t*>(base);
    out->x_scales = reinterpret_cast<const float*>(base + codes_b);
    out->x_sums = reinterpret_cast<const uint32_t*>(base + codes_b + scales_b);
    out->n_in = n_in;
    out->rows = rows;
    return true;
}

bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y, void*, float) {
    return w.base && cx.x_u32 && cx.n_in == w.n_in && y;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y, void*, float) {
    return w.base && cx.x_u32 && cx.n_in == w.n_in && y;
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void*,
                          void* scratch, size_t scratch_bytes, const void*, float) {
    return w.base && x && y && rows > 0 && scratch && scratch_bytes > 0;
}

} // namespace herd::grouped_moe

namespace strata::kernels {
std::size_t native_q8_1_bytes(int n_in, int ncols) {
    if (n_in <= 0 || (n_in % 32) != 0 || ncols <= 0) return 0;
    return static_cast<size_t>(ncols) * static_cast<size_t>(n_in / 32) * 36u;
}
bool native_mmvq_supported(int gguf_type) {
    return gguf_type == 8 || gguf_type == 12 || gguf_type == 14;
}
void native_quantize_q8_1(const float*, void*, int, int, void*) {}
void native_mmvq(int, const void*, const void*, float*, int, int, int, void*) {}
} // namespace strata::kernels

static std::vector<float> read_f32_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    const size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<float> v(sz / sizeof(float));
    if (!v.empty()) f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

static std::vector<uint16_t> read_u16_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    const size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<uint16_t> v(sz / sizeof(uint16_t));
    if (!v.empty()) f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(uint16_t)));
    return v;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e30;
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > mx) mx = d;
    }
    return mx;
}

static int check_no_leaks(const char* tag) {
    auto& st = mock_cuda();
    if (!st.dev_allocs.empty() || !st.host_allocs.empty() || !st.streams.empty() ||
        !st.events.empty() || st.double_free_errors != 0) {
        std::fprintf(stderr, "LEAK[%s]: dev=%zu host=%zu streams=%zu events=%zu df=%zu\n",
                     tag, st.dev_allocs.size(), st.host_allocs.size(),
                     st.streams.size(), st.events.size(), st.double_free_errors);
        return 1;
    }
    return 0;
}

static int run_r2_golden(const std::string& gguf_path, const std::string& dir_gguf,
                         const std::string& ref_dir, const std::string& bad_dir) {
    using namespace herd::grouped_moe;
    std::string err;

    // 1. Load with U4=1 and check all config fields, Q4_K / Q6_K / Q8_0 / F32 / BF16 parity
    const auto fc_ref = read_f32_bin(ref_dir + "/fc.bin");
    const auto down_ref = read_f32_bin(ref_dir + "/down.bin");
    const auto o_ref = read_f32_bin(ref_dir + "/o.bin");
    const auto qkv_ref = read_f32_bin(ref_dir + "/qkv.bin");
    const auto gu_ref = read_f32_bin(ref_dir + "/gu.bin");
    const auto enc_norm_ref = read_f32_bin(ref_dir + "/enc_norm.bin");
    const auto out_norm_ref = read_f32_bin(ref_dir + "/out_norm.bin");
    const auto attn_norm_ref = read_f32_bin(ref_dir + "/attn_norm.bin");
    const auto ffn_norm_ref = read_f32_bin(ref_dir + "/ffn_norm.bin");
    const auto attn_conv_ref = read_f32_bin(ref_dir + "/attn_conv.bin");
    const auto ffn_conv_ref = read_f32_bin(ref_dir + "/ffn_conv.bin");
    const auto pred_cb_ref = read_u16_bin(ref_dir + "/pred_cb.bin");
    const auto succ_cb_ref = read_u16_bin(ref_dir + "/succ_cb.bin");

    for (int u4_mode : {1, 0}) {
        setenv("HERD_MUSA_FAST_DF2_U4", u4_mode ? "1" : "0", 1);
        mock_cuda().reset_logs();
        {
            MusaFastDflash2 df2;
            if (!df2.load(gguf_path, 0, err)) {
                std::fprintf(stderr, "R2_LOAD_FAIL[u4=%d]: %s\n", u4_mode, err.c_str());
                return 2;
            }
            if (!df2.loaded()) {
                std::fprintf(stderr, "R2_NOT_LOADED[u4=%d]\n", u4_mode);
                return 3;
            }
            const auto& C = df2.config();
            if (C.hidden_size != 512 || C.intermediate_size != 1024 || C.num_layers != 1 ||
                C.num_heads != 4 || C.num_kv_heads != 1 || C.head_dim != 128 ||
                C.vocab_size != 64 || C.mask_token_id != 37 || C.block_size != 4 ||
                C.sliding_window != 64 || !C.use_sliding_window || !C.is_causal ||
                C.conv_kernel_size != 2 || C.conv_group_size != 16 ||
                C.selector_rank != 256 || C.selector_top_k != 16 ||
                C.tap_layers.size() != 3 || C.tap_layers[0] != 2 || C.tap_layers[1] != 5 || C.tap_layers[2] != 8) {
                std::fprintf(stderr, "R2_CFG_MISMATCH[u4=%d]: N=%d I=%d L=%d H=%d KV=%d V=%lld mask=%d B=%d win=%d taps=%zu\n",
                             u4_mode, C.hidden_size, C.intermediate_size, C.num_layers,
                             C.num_heads, C.num_kv_heads, (long long)C.vocab_size, C.mask_token_id,
                             C.block_size, C.sliding_window, C.tap_layers.size());
                return 4;
            }

            // Verify quantized dequant parity via unique-shape pack records
            auto find_pack = [&](int n_in, int n_out, bool want_u4) -> const MockPackRec* {
                for (const auto& r : mock_cuda().packs) {
                    if (r.n_in == n_in && r.n_out == n_out && r.is_u4 == want_u4) return &r;
                }
                return nullptr;
            };
            const bool wu4 = (u4_mode != 0);
            struct MatCheck {
                const char* name;
                int n_in, n_out;
                bool want_u4;
                const std::vector<float>* ref;
            };
            const MatCheck checks[] = {
                {"fc.weight(Q4_K)", 1536, 512, wu4, &fc_ref},
                {"blk.0.ffn_down(Q6_K)", 1024, 512, wu4, &down_ref},
                {"blk.0.attn_output(Q8_0)", 512, 512, wu4, &o_ref},
                {"blk.0.qkv_proj(Q4K+Q6K)", 512, 768, wu4, &qkv_ref},
                {"blk.0.gu_proj(Q4K+Q80)", 512, 2048, wu4, &gu_ref},
            };
            for (const auto& mc : checks) {
                const MockPackRec* rec = find_pack(mc.n_in, mc.n_out, mc.want_u4);
                if (!rec) {
                    std::fprintf(stderr, "R2_PACK_MISSING[u4=%d]: %s (%dx%d is_u4=%d)\n",
                                 u4_mode, mc.name, mc.n_in, mc.n_out, mc.want_u4 ? 1 : 0);
                    return 5;
                }
                const double err_v = max_abs_diff(rec->f32, *mc.ref);
                if (err_v > 1e-5) {
                    std::fprintf(stderr, "R2_DEQUANT_MISMATCH[u4=%d]: %s max_abs_err=%.9g > 1e-5\n",
                                 u4_mode, mc.name, err_v);
                    return 6;
                }
            }

            // Verify F32 norm & conv_base fingerprints (prevents enc.output_norm vs output_norm swap and bad +1!)
            auto has_f32_copy = [&](const std::vector<float>& ref, double tol) -> int {
                int hits = 0;
                const size_t want_b = ref.size() * sizeof(float);
                for (const auto& c : mock_cuda().h2d_copies) {
                    if (c.bytes != want_b) continue;
                    std::vector<float> got(ref.size());
                    std::memcpy(got.data(), c.data.data(), want_b);
                    if (max_abs_diff(got, ref) <= tol) ++hits;
                }
                return hits;
            };
            if (has_f32_copy(enc_norm_ref, 1e-6) < 1) {
                std::fprintf(stderr, "R2_ENC_OUTPUT_NORM_MISMATCH[u4=%d]\n", u4_mode);
                return 7;
            }
            if (has_f32_copy(out_norm_ref, 1e-6) < 1) {
                std::fprintf(stderr, "R2_OUTPUT_NORM_MISMATCH[u4=%d]\n", u4_mode);
                return 8;
            }
            if (has_f32_copy(attn_norm_ref, 1e-6) < 1 || has_f32_copy(ffn_norm_ref, 1e-6) < 1) {
                std::fprintf(stderr, "R2_LAYER_NORM_MISMATCH[u4=%d]\n", u4_mode);
                return 9;
            }
            if (has_f32_copy(attn_conv_ref, 1e-6) < 1 || has_f32_copy(ffn_conv_ref, 1e-6) < 1) {
                std::fprintf(stderr, "R2_CONV_BASE_MISMATCH[u4=%d]\n", u4_mode);
                return 10;
            }

            // Verify BF16 selector codebooks (from Q4_K -> F32 -> BF16; tolerate 1 BF16 ULP for round-vs-trunc)
            auto has_bf16_cb = [&](const std::vector<uint16_t>& ref) -> bool {
                const size_t want_b = ref.size() * sizeof(uint16_t);
                for (const auto& c : mock_cuda().h2d_copies) {
                    if (c.bytes != want_b) continue;
                    std::vector<uint16_t> got(ref.size());
                    std::memcpy(got.data(), c.data.data(), want_b);
                    bool ok = true;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        uint32_t ua = static_cast<uint32_t>(got[i]) << 16;
                        uint32_t ub = static_cast<uint32_t>(ref[i]) << 16;
                        float fa = 0.0f, fb = 0.0f;
                        std::memcpy(&fa, &ua, 4);
                        std::memcpy(&fb, &ub, 4);
                        const double scale = std::max(1e-4, static_cast<double>(std::fabs(fb)));
                        if (!std::isfinite(fa) || std::fabs(static_cast<double>(fa) - static_cast<double>(fb)) > scale * 0.01 + 1e-5) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) return true;
                }
                return false;
            };
            if (!has_bf16_cb(pred_cb_ref) || !has_bf16_cb(succ_cb_ref)) {
                std::fprintf(stderr, "R2_CODEBOOK_BF16_MISMATCH[u4=%d]\n", u4_mode);
                return 11;
            }
        }
        if (check_no_leaks(u4_mode ? "r2_u4" : "r2_u8") != 0) return 12;
    }

    // 2. Directory containing a single .gguf (no config.json) must auto-discover and load
    setenv("HERD_MUSA_FAST_DF2_U4", "1", 1);
    {
        MusaFastDflash2 df2;
        if (!df2.load(dir_gguf, 0, err) || !df2.loaded()) {
            std::fprintf(stderr, "R2_DIR_GGUF_DISCOVERY_FAIL: %s\n", err.c_str());
            return 13;
        }
    }
    if (check_no_leaks("r2_dir_gguf") != 0) return 14;

    // 3. 10 adversarial malformed GGUF files must all fail closed with non-empty err and 0 leaks
    const char* bad_names[] = {
        "bad_magic.gguf",
        "bad_version_v2.gguf",
        "missing_target_layers.gguf",
        "dup_target_layers.gguf",
        "mask_id_oob_high.gguf",
        "mask_id_neg.gguf",
        "truncated_payload.gguf",
        "bad_dim_not_aligned.gguf",
        "dup_tensor_name.gguf",
        "missing_required_tensor.gguf",
    };
    for (const char* bn : bad_names) {
        MusaFastDflash2 df2;
        std::string berr;
        const bool ok = df2.load(bad_dir + "/" + bn, 0, berr);
        if (ok || df2.loaded() || berr.empty()) {
            std::fprintf(stderr, "R2_MALFORMED_ACCEPTED[%s]: ok=%d loaded=%d err='%s'\n",
                         bn, ok ? 1 : 0, df2.loaded() ? 1 : 0, berr.c_str());
            return 15;
        }
        df2.release();
        if (check_no_leaks(bn) != 0) return 16;
    }
    std::printf("R2_GGUF_GOLDEN_AND_MALFORMED_OK\n");
    return 0;
}

static int run_r3_fsm(const std::string& gguf_path) {
    using namespace herd::grouped_moe;
    setenv("HERD_MUSA_FAST_DF2_U4", "1", 1);
    std::string err;

    auto embed_cb = [](int32_t tok, float* out) {
        for (int i = 0; i < 512; ++i) out[i] = static_cast<float>(tok) * 0.01f + static_cast<float>(i) * 1e-4f;
    };

    std::vector<float> fake_head_buf(64u * 512u, 0.1f);
    std::vector<float> fake_taps(8u * 1536u, 0.25f);
    std::vector<float> fake_r(4u * 4u * 512u, 0.5f);
    std::vector<float> fake_tap_out(4u * 512u, 0.0f);

    // W3_01 & W3_02: self-clone and unloaded-master clone rejected
    {
        MusaFastDflash2 m, c;
        if (m.clone_shared_weights_from(m, err)) { std::fprintf(stderr, "W3_01_SELF_CLONE_ACCEPTED\n"); return 21; }
        if (c.clone_shared_weights_from(m, err)) { std::fprintf(stderr, "W3_02_UNLOADED_CLONE_ACCEPTED\n"); return 22; }
    }

    auto master = std::make_unique<MusaFastDflash2>();
    if (!master->load(gguf_path, 0, err)) {
        std::fprintf(stderr, "W3_MASTER_LOAD_FAIL: %s\n", err.c_str());
        return 23;
    }

    // W3_03: clone before bind_host_embed rejected
    {
        MusaFastDflash2 c;
        if (c.clone_shared_weights_from(*master, err)) { std::fprintf(stderr, "W3_03_PRE_EMBED_CLONE\n"); return 24; }
    }
    if (!master->bind_host_embed(embed_cb, err)) {
        std::fprintf(stderr, "W3_EMBED_BIND_FAIL: %s\n", err.c_str());
        return 25;
    }
    // W3_04: clone before bind_head rejected
    {
        MusaFastDflash2 c;
        if (c.clone_shared_weights_from(*master, err)) { std::fprintf(stderr, "W3_04_PRE_HEAD_CLONE\n"); return 26; }
    }

    // W3_05: bind_head invalid args rejected; truncated vocab (32 < 64) accepted for both F32 and U3
    if (master->bind_head(nullptr, 0u, 32, 1.0f, err)) { std::fprintf(stderr, "W3_05_NULL_HEAD\n"); return 27; }
    if (master->bind_head(fake_head_buf.data(), 0u, 0, 1.0f, err)) { std::fprintf(stderr, "W3_05_ZERO_ROWS\n"); return 28; }
    if (master->bind_head(fake_head_buf.data(), 0u, -4, 1.0f, err)) { std::fprintf(stderr, "W3_05_NEG_ROWS\n"); return 29; }
    // Register a U3 head with shape mismatch (n_out=48 vs head_rows=32) -> must reject
    void* u3_bad = reinterpret_cast<void*>(0x12340000ULL);
    g_mock_u4_reg[u3_bad] = ImmaU4DenseMeta{u3_bad, 512, 48, 0, 0, 0, 0, 64, true};
    if (master->bind_head(u3_bad, 0u, 32, 1.0f, err)) { std::fprintf(stderr, "W3_05_U3_MISMATCH\n"); return 30; }
    // Register a matching truncated U3 head (n_out=32 < vocab_size=64) -> must succeed!
    void* u3_ok = reinterpret_cast<void*>(0x12350000ULL);
    g_mock_u4_reg[u3_ok] = ImmaU4DenseMeta{u3_ok, 512, 32, 0, 0, 0, 0, 64, true};
    if (!master->bind_head(u3_ok, 0u, 32, 1.0f, err)) {
        std::fprintf(stderr, "W3_05_TRUNC_U3_FAIL: %s\n", err.c_str());
        return 31;
    }

    // W3_06: clone_shared_weights_from -> zero weight copy, distinct stream, smaller vram_bytes
    const size_t copies_before_clone = mock_cuda().h2d_copies.size();
    auto slot1 = std::make_unique<MusaFastDflash2>();
    if (!slot1->clone_shared_weights_from(*master, err)) {
        std::fprintf(stderr, "W3_06_CLONE_FAIL: %s\n", err.c_str());
        return 32;
    }
    if (!slot1->loaded() || !slot1->stream() || slot1->stream() == master->stream()) {
        std::fprintf(stderr, "W3_06_STREAM_SHARED_OR_NULL\n");
        return 33;
    }
    if (slot1->vram_bytes() == 0 || slot1->vram_bytes() >= master->vram_bytes()) {
        std::fprintf(stderr, "W3_06_VRAM_NOT_SHARED: slot1=%zu master=%zu\n",
                     slot1->vram_bytes(), master->vram_bytes());
        return 34;
    }
    if (mock_cuda().h2d_copies.size() != copies_before_clone) {
        std::fprintf(stderr, "W3_06_CLONE_REUPLOADED_WEIGHTS\n");
        return 35;
    }

    // W3_07: cannot rebind larger head_rows while cloned
    if (master->bind_head(fake_head_buf.data(), 0u, 64, 1.0f, err)) {
        std::fprintf(stderr, "W3_07_LARGER_HEAD_WHILE_CLONED\n");
        return 36;
    }

    // W3_08: draft_finish without active draft_launch rejected
    int32_t d_tok[MusaFastDflash2::kMaxDrafts];
    float d_prob[MusaFastDflash2::kMaxDrafts];
    if (master->draft_finish(3, d_tok, d_prob, err)) { std::fprintf(stderr, "W3_08_FINISH_NO_LAUNCH\n"); return 37; }

    // W3_09: invalid draft_launch arguments rejected without leaving inflight dirty
    if (master->draft_launch(fake_taps.data(), 1, 0, 5, 0, nullptr, err)) { std::fprintf(stderr, "W3_09_ND0\n"); return 38; }
    if (master->draft_launch(fake_taps.data(), 1, 0, 5, 4, nullptr, err)) { std::fprintf(stderr, "W3_09_ND4\n"); return 39; }
    if (master->draft_launch(fake_taps.data(), -1, 0, 5, 3, nullptr, err)) { std::fprintf(stderr, "W3_09_NNEW_NEG\n"); return 40; }
    if (master->draft_launch(fake_taps.data(), 9, 0, 5, 3, nullptr, err)) { std::fprintf(stderr, "W3_09_NNEW_9\n"); return 41; }
    if (master->draft_launch(nullptr, 1, 0, 5, 3, nullptr, err)) { std::fprintf(stderr, "W3_09_NULL_TAPS\n"); return 42; }
    if (master->draft_launch(fake_taps.data(), 1, -1, 5, 3, nullptr, err)) { std::fprintf(stderr, "W3_09_NEG_POS\n"); return 43; }
    if (master->draft_launch(fake_taps.data(), 1, 0, -1, 3, nullptr, err)) { std::fprintf(stderr, "W3_09_NEG_ANCHOR\n"); return 44; }

    // W3_10: concurrent 2-slot draft_launch + reentrancy / inflight guards + draft_finish zero-padding
    if (!master->draft_launch(fake_taps.data(), 2, 0, 5, 3, nullptr, err)) {
        std::fprintf(stderr, "W3_10_M_LAUNCH_FAIL: %s\n", err.c_str());
        return 45;
    }
    if (!slot1->draft_launch(fake_taps.data(), 1, 0, 7, 2, nullptr, err)) {
        std::fprintf(stderr, "W3_10_S1_LAUNCH_FAIL: %s\n", err.c_str());
        return 46;
    }
    if (master->draft_launch(fake_taps.data(), 1, 2, 6, 3, nullptr, err)) { std::fprintf(stderr, "W3_10_REENTRANT\n"); return 47; }
    if (master->draft(fake_taps.data(), 1, 2, 6, 3, d_tok, d_prob, nullptr, err)) { std::fprintf(stderr, "W3_10_SYNC_INFLIGHT\n"); return 48; }
    if (master->context(fake_taps.data(), 1, 2, nullptr, err)) { std::fprintf(stderr, "W3_10_CTX_INFLIGHT\n"); return 49; }
    if (master->bind_head(u3_ok, 0u, 32, 1.0f, err)) { std::fprintf(stderr, "W3_10_HEAD_INFLIGHT\n"); return 50; }
    if (master->bind_host_embed(embed_cb, err)) { std::fprintf(stderr, "W3_10_EMBED_INFLIGHT\n"); return 51; }
    if (master->draft_finish(2, d_tok, d_prob, err)) { std::fprintf(stderr, "W3_10_ND_MISMATCH\n"); return 52; }

    for (int i = 0; i < MusaFastDflash2::kMaxDrafts; ++i) { d_tok[i] = 999; d_prob[i] = 9.0f; }
    if (!master->draft_finish(3, d_tok, d_prob, err)) {
        std::fprintf(stderr, "W3_10_M_FINISH_FAIL: %s\n", err.c_str());
        return 53;
    }
    for (int i = 3; i < MusaFastDflash2::kMaxDrafts; ++i) {
        if (d_tok[i] != 0 || d_prob[i] != 0.0f) { std::fprintf(stderr, "W3_10_TAIL_NOT_ZERO\n"); return 54; }
    }
    for (int i = 0; i < MusaFastDflash2::kMaxDrafts; ++i) { d_tok[i] = 999; d_prob[i] = 9.0f; }
    if (!slot1->draft_finish(2, d_tok, d_prob, err)) {
        std::fprintf(stderr, "W3_10_S1_FINISH_FAIL: %s\n", err.c_str());
        return 55;
    }
    for (int i = 2; i < MusaFastDflash2::kMaxDrafts; ++i) {
        if (d_tok[i] != 0 || d_prob[i] != 0.0f) { std::fprintf(stderr, "W3_10_S1_TAIL_NOT_ZERO\n"); return 56; }
    }

    // W3_11: reset() while inflight MUST call cudaEventSynchronize(ev_done) and allow clean relaunch
    if (!master->draft_launch(fake_taps.data(), 1, 2, 8, 3, nullptr, err)) return 57;
    const size_t syncs_before_reset = mock_cuda().synced_events.size();
    master->reset();
    if (mock_cuda().synced_events.size() <= syncs_before_reset) {
        std::fprintf(stderr, "W3_11_RESET_SKIPPED_EV_SYNC\n");
        return 58;
    }
    if (!master->draft_launch(fake_taps.data(), 1, 0, 9, 3, nullptr, err)) {
        std::fprintf(stderr, "W3_11_RELAUNCH_AFTER_RESET_FAIL: %s\n", err.c_str());
        return 59;
    }
    if (!master->draft_finish(3, d_tok, d_prob, err)) return 60;

    // W3_12: destroying inflight slot1 synchronizes ev_done cleanly
    if (!slot1->draft_launch(fake_taps.data(), 1, 1, 10, 2, nullptr, err)) return 61;
    const size_t syncs_before_dtor = mock_cuda().synced_events.size();
    slot1.reset();
    if (mock_cuda().synced_events.size() <= syncs_before_dtor) {
        std::fprintf(stderr, "W3_12_DTOR_SKIPPED_EV_SYNC\n");
        return 62;
    }

    // W3_13: destroy master while slot2 is still alive -> SharedWeights MUST survive until slot2 dies
    auto slot2 = std::make_unique<MusaFastDflash2>();
    if (!slot2->clone_shared_weights_from(*master, err)) return 63;
    const size_t dev_before_master_dtor = mock_cuda().dev_allocs.size();
    master.reset();
    const size_t dev_after_master_dtor = mock_cuda().dev_allocs.size();
    if (dev_after_master_dtor == 0 || dev_after_master_dtor >= dev_before_master_dtor) {
        std::fprintf(stderr, "W3_13_SHARED_LIFETIME_BROKEN: before=%zu after=%zu\n",
                     dev_before_master_dtor, dev_after_master_dtor);
        return 64;
    }
    if (!slot2->draft_launch(fake_taps.data(), 1, 0, 11, 2, nullptr, err) ||
        !slot2->draft_finish(2, d_tok, d_prob, err)) {
        std::fprintf(stderr, "W3_13_CLONE_FAILED_AFTER_MASTER_DTOR: %s\n", err.c_str());
        return 65;
    }

    // W3_14: MusaFastDflash2::tap_hc_mean public API launches kernel on valid args and ignores invalid args
    mock_cuda().launched_kernels.clear();
    MusaFastDflash2::tap_hc_mean(nullptr, fake_tap_out.data(), 512, 512, 4, 2, slot2->stream());
    MusaFastDflash2::tap_hc_mean(fake_r.data(), fake_tap_out.data(), 512, 512, 4, 0, slot2->stream());
    if (!mock_cuda().launched_kernels.empty()) {
        std::fprintf(stderr, "W3_14_TAP_LAUNCHED_ON_INVALID\n");
        return 66;
    }
    MusaFastDflash2::tap_hc_mean(fake_r.data(), fake_tap_out.data(), 512, 512, 4, 2, slot2->stream());
    bool saw_tap_kernel = false;
    for (const auto& kn : mock_cuda().launched_kernels) {
        if (kn.find("tap_hc_mean") != std::string::npos) saw_tap_kernel = true;
    }
    if (!saw_tap_kernel) {
        std::fprintf(stderr, "W3_14_TAP_HC_MEAN_DID_NOT_LAUNCH\n");
        return 67;
    }

    slot2.reset();
    g_mock_u4_reg.clear();
    if (check_no_leaks("r3_final") != 0) return 68;
    std::printf("R3_TWO_SLOT_AND_ASYNC_FSM_OK\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) return 99;
    const std::string mode = argv[1];
    if (mode == "r2") {
        if (argc < 6) return 98;
        return run_r2_golden(argv[2], argv[3], argv[4], argv[5]);
    }
    if (mode == "r3") {
        return run_r3_fsm(argv[2]);
    }
    return 97;
}
"""


def _write_f32_bin(path: Path, vals: Sequence[float]) -> None:
    path.write_bytes(struct.pack(f"<{len(vals)}f", *vals))


def _write_u16_bin(path: Path, vals: Sequence[int]) -> None:
    path.write_bytes(struct.pack(f"<{len(vals)}H", *vals))


def build_and_run_mock_host_harness(
    hpp_src: str,
    hip_src: str,
    tmpdir: Path,
    run_r2: bool = True,
    run_r3: bool = True,
) -> List[Finding]:
    """Compile real (or synthetic/mutated) musa_fast_dflash2.{hpp,hip} against Mock-CUDA + Spy-IMMA
    with ASan+UBSan and run R2 (GGUF + Q4_K/Q6_K/Q8_0/BF16 + 10 malformed GGUFs) and/or R3 (14-witness FSM)."""
    findings: List[Finding] = []
    tmpdir.mkdir(parents=True, exist_ok=True)
    mock_inc = tmpdir / "mock_inc"
    (mock_inc / "hip").mkdir(parents=True, exist_ok=True)
    (mock_inc / "cuda_runtime.h").write_text(MOCK_CUDA_RUNTIME_H, encoding="utf-8")
    (mock_inc / "cuda_fp16.h").write_text(MOCK_CUDA_FP16_H, encoding="utf-8")
    (mock_inc / "hip" / "hip_runtime.h").write_text(MOCK_HIP_RUNTIME_H, encoding="utf-8")
    (mock_inc / "herd_rocm_compat.cuh").write_text(MOCK_ROCM_COMPAT_CUH, encoding="utf-8")
    (mock_inc / "musa_fast_dflash2.hpp").write_text(hpp_src, encoding="utf-8")

    host_cpp = hostify_hip_for_mock_harness(hip_src)
    tu_path = tmpdir / "fast_df2_hostified.cpp"
    tu_path.write_text(host_cpp, encoding="utf-8")
    driver_path = tmpdir / "driver.cpp"
    driver_path.write_text(MOCK_SPY_IMMA_AND_MAIN_CPP, encoding="utf-8")
    bin_path = tmpdir / "fast_df2_harness"

    cmd = [
        CXX_BIN, "-std=c++20", "-O1", "-g",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
        f"-I{mock_inc}", f"-I{GM_SRC}", f"-I{UPSTREAM_INC}",
        str(tu_path), str(driver_path), "-o", str(bin_path),
    ]
    comp = subprocess.run(cmd, text=True, capture_output=True, timeout=90)
    if comp.returncode != 0:
        findings.append(Finding("R2_R3_HARNESS_COMPILE_FAIL", "musa_fast_dflash2.hip", comp.stderr[-2000:]))
        return findings

    # Prepare synthetic valid GGUF + golden ref binaries + 10 malformed GGUFs
    good = build_synthetic_dflash2_gguf()
    good_path = tmpdir / "good_dflash2.gguf"
    good_path.write_bytes(good.gguf_bytes)

    dir_gguf = tmpdir / "gguf_only_dir"
    dir_gguf.mkdir(exist_ok=True)
    (dir_gguf / "model.gguf").write_bytes(good.gguf_bytes)

    ref_dir = tmpdir / "refs"
    ref_dir.mkdir(exist_ok=True)
    _write_f32_bin(ref_dir / "fc.bin", good.fc_ref)
    _write_f32_bin(ref_dir / "down.bin", good.ffn_down_ref)
    _write_f32_bin(ref_dir / "o.bin", good.o_proj_ref)
    _write_f32_bin(ref_dir / "qkv.bin", good.qkv_ref)
    _write_f32_bin(ref_dir / "gu.bin", good.gu_ref)
    _write_f32_bin(ref_dir / "enc_norm.bin", good.enc_norm_ref)
    _write_f32_bin(ref_dir / "out_norm.bin", good.out_norm_ref)
    _write_f32_bin(ref_dir / "attn_norm.bin", good.attn_norm_ref)
    _write_f32_bin(ref_dir / "ffn_norm.bin", good.ffn_norm_ref)
    _write_f32_bin(ref_dir / "attn_conv.bin", good.attn_conv_ref)
    _write_f32_bin(ref_dir / "ffn_conv.bin", good.ffn_conv_ref)
    _write_u16_bin(ref_dir / "pred_cb.bin", good.pred_cb_bf16)
    _write_u16_bin(ref_dir / "succ_cb.bin", good.succ_cb_bf16)

    bad_dir = tmpdir / "bad_ggufs"
    bad_dir.mkdir(exist_ok=True)
    bad_specs = [
        ("bad_magic.gguf", dict(magic=0xDEADBEEF)),
        ("bad_version_v2.gguf", dict(version=2)),
        ("missing_target_layers.gguf", dict(omit_target_layers=True)),
        ("dup_target_layers.gguf", dict(tap_layers=[2, 2, 5])),
        ("mask_id_oob_high.gguf", dict(mask_token_id=64)),
        ("mask_id_neg.gguf", dict(mask_token_id=-1)),
        ("truncated_payload.gguf", dict(truncate_tail_bytes=128)),
        ("bad_dim_not_aligned.gguf", dict(n_embd=384)),
        ("dup_tensor_name.gguf", dict(dup_tensor_name=True)),
        ("missing_required_tensor.gguf", dict(omit_tensor_name="blk.0.ffn_down.weight")),
    ]
    for fname, kw in bad_specs:
        (bad_dir / fname).write_bytes(build_synthetic_dflash2_gguf(**kw).gguf_bytes)

    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1"

    if run_r2:
        p2 = subprocess.run(
            [str(bin_path), "r2", str(good_path), str(dir_gguf), str(ref_dir), str(bad_dir)],
            env=env, text=True, capture_output=True, timeout=60,
        )
        if p2.returncode != 0 or "R2_GGUF_GOLDEN_AND_MALFORMED_OK" not in p2.stdout:
            findings.append(
                Finding(
                    "R2_LIVE_GGUF_FAIL",
                    f"rc={p2.returncode}",
                    f"out={p2.stdout[-600:]!r} err={p2.stderr[-1200:]!r}",
                )
            )
    if run_r3:
        p3 = subprocess.run(
            [str(bin_path), "r3", str(good_path)],
            env=env, text=True, capture_output=True, timeout=60,
        )
        if p3.returncode != 0 or "R3_TWO_SLOT_AND_ASYNC_FSM_OK" not in p3.stdout:
            findings.append(
                Finding(
                    "R3_LIVE_FSM_FAIL",
                    f"rc={p3.returncode}",
                    f"out={p3.stdout[-600:]!r} err={p3.stderr[-1200:]!r}",
                )
            )
    return findings


# ---------------------------------------------------------------------------
# R4 Auditor: Live hipcc --offload-arch=gfx1030 ISA hard gates
# ---------------------------------------------------------------------------

REQUIRED_GFX1030_KERNELS: Tuple[str, ...] = (
    "fast_df2_gqa_attn_0spill_kernel",
    "fast_df2_gqa_attn_splitk_part_kernel",
    "fast_df2_gqa_attn_splitk_merge_kernel",
    "fast_df2_topk16_part_256t_b16_kernel",
    "fast_df2_topk16_merge_b16_kernel",
    "fast_df2_select_kernel",
    "fast_df2_rms_norm_quant_u8_kernel",
    "fast_df2_conv_prepare_quant_u8_kernel",
    "fast_df2_conv_res_rms_quant_u8_kernel",
    "fast_df2_swiglu_quant_u8_kernel",
    "fast_df2_tap_hc_mean_kernel",
)


def parse_gfx1030_isa(asm_text: str) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    yaml_blocks = re.findall(
        r"-\s+\.(?:agpr_count|args):.*?(?=\n\s*-\s+\.(?:agpr_count|args):|\namdhsa\.target:|\namdhsa\.version:|\Z)",
        asm_text,
        re.S,
    )
    for blk in yaml_blocks:
        nm = re.search(r"\.name:\s+([^\s]+)", blk)
        if not nm:
            continue
        kname = nm.group(1).strip()

        def _gi(key: str) -> int:
            m = re.search(rf"\.{key}:\s+(\d+)", blk)
            return int(m.group(1)) if m else 0

        stats[kname] = {
            "vgpr": _gi("vgpr_count"),
            "sgpr": _gi("sgpr_count"),
            "vgpr_spill": _gi("vgpr_spill_count"),
            "sgpr_spill": _gi("sgpr_spill_count"),
            "lds": _gi("group_segment_fixed_size"),
            "priv": _gi("private_segment_fixed_size"),
            "flat": 0,
            "scratch": 0,
            "s_trap": 0,
        }
    for kname, st in stats.items():
        pat = re.compile(rf"^{re.escape(kname)}:[ \t]*(?:;[^\n]*)?\n(.*?)(?:^\.Lfunc_end|\Z)", re.M | re.S)
        m = pat.search(asm_text)
        if not m:
            continue
        body = m.group(1)
        st["flat"] = len(re.findall(r"\bflat_(?:load|store)_\w+", body))
        st["scratch"] = len(re.findall(r"\bscratch_(?:load|store)_\w+", body))
        st["s_trap"] = len(re.findall(r"\bs_trap\b", body))
    return stats


def run_live_r4_gfx1030_isa(tmpdir: Path) -> List[Finding]:
    findings: List[Finding] = []
    if not SRC_HIP.exists() or not SRC_HPP.exists():
        return [Finding("R4_SOURCE_MISSING", str(SRC_HIP), "musa_fast_dflash2.{hpp,hip} not found on disk")]
    if not Path(HIPCC_BIN).exists():
        return [Finding("R4_HIPCC_MISSING", HIPCC_BIN, "hipcc binary not found")]

    tmpdir.mkdir(parents=True, exist_ok=True)
    asm_out = tmpdir / "musa_fast_dflash2_gfx1030.s"
    cmd = [
        HIPCC_BIN, "-O3", "-std=c++20", "--offload-arch=gfx1030", "-S", "--cuda-device-only",
        "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
        f"-I{HIP_COMPAT_INC}", f"-I{UPSTREAM_INC}", f"-I{GM_SRC}",
        str(SRC_HIP), "-o", str(asm_out),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=180)
    if proc.returncode != 0 or not asm_out.exists():
        findings.append(Finding("R4_HIPCC_COMPILE_FAIL", str(SRC_HIP), proc.stderr[-1800:]))
        return findings

    stats = parse_gfx1030_isa(asm_out.read_text(encoding="utf-8", errors="ignore"))
    emitted_df2 = [k for k in stats if "fast_df2_" in k]
    if not emitted_df2:
        findings.append(Finding("R4_NO_KERNELS_EMITTED", str(SRC_HIP), f"found={list(stats.keys())}"))
        return findings

    for req in REQUIRED_GFX1030_KERNELS:
        if not any(req in k for k in emitted_df2):
            findings.append(Finding("R4_REQUIRED_KERNEL_MISSING", req, f"missing from gfx1030 asm; emitted={emitted_df2}"))

    for k in emitted_df2:
        st = stats[k]
        if st["vgpr"] <= 0 or st["vgpr"] > 64:
            findings.append(Finding("R4_ISA_VGPR_LIMIT", k, f"vgpr={st['vgpr']} not in 1..64"))
        if st["vgpr_spill"] != 0 or st["sgpr_spill"] != 0:
            findings.append(Finding("R4_ISA_SPILL_NONZERO", k, f"vgpr_spill={st['vgpr_spill']} sgpr_spill={st['sgpr_spill']}"))
        if st["priv"] != 0 or st["scratch"] != 0:
            findings.append(Finding("R4_ISA_PRIV_OR_SCRATCH", k, f"priv={st['priv']} scratch={st['scratch']}"))
        if st["flat"] != 0:
            findings.append(Finding("R4_ISA_FLAT_MEM", k, f"flat={st['flat']} != 0"))
        if st["s_trap"] != 0:
            findings.append(Finding("R4_ISA_TRAP_EMITTED", k, f"s_trap={st['s_trap']} != 0"))
    return findings


# ---------------------------------------------------------------------------
# R5 Canonical Golden Fixture (0-FP) + 12 Single-Fault Adversarial Mutants
# ---------------------------------------------------------------------------

GOLDEN_HPP = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace herd::grouped_moe {

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

bool musa_fast_dflash2_enabled() noexcept;

struct MusaFastDflash2Config {
    int hidden_size = 2048;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int intermediate_size = 6144;
    int64_t vocab_size = 248320;
    int block_size = 8;
    int sliding_window = 2048;
    bool use_sliding_window = true;
    bool is_causal = true;
    bool use_gemma_norm = false;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    int mask_token_id = 0;
    float output_multiplier = 1.0f;
    float logit_softcap = 0.0f;
    std::vector<int> tap_layers;
};

class MusaFastDflash2 {
public:
    static constexpr int kMaxRows = 8;
    static constexpr int kMaxDrafts = 7;
    static constexpr int kRing = 2064;
    static constexpr int kTopK = 16;

    MusaFastDflash2();
    ~MusaFastDflash2();
    MusaFastDflash2(const MusaFastDflash2&) = delete;
    MusaFastDflash2& operator=(const MusaFastDflash2&) = delete;

    bool load(const std::string& path, int device, std::string& err);
    bool clone_shared_weights_from(const MusaFastDflash2& master, std::string& err);
    void release() noexcept;

    bool bind_host_embed(std::function<void(int32_t, float*)> fn, std::string& err);
    bool bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows, float head_scale,
                   std::string& err);
    void reset();

    bool context(const float* taps_dev, int64_t n, int64_t pos0, void* stream, std::string& err);
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
               int32_t* drafts, float* probs, void* stream, std::string& err);
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                      void* wait_stream, std::string& err);
    bool draft_finish(int ndraft, int32_t* drafts, float* probs, std::string& err);

    static void tap_hc_mean(const float* r, float* out, int64_t out_stride,
                            int n_embd, int hc, int rows, void* stream);

    bool loaded() const noexcept;
    const MusaFastDflash2Config& config() const noexcept;
    void* stream() const noexcept;
    size_t vram_bytes() const noexcept;

private:
    struct Impl;
    Impl* impl_;
};

#else
inline bool musa_fast_dflash2_enabled() noexcept { return false; }
class MusaFastDflash2 {
public:
    MusaFastDflash2() = default;
    bool load(const std::string&, int, std::string& err) { err = "MusaFastDflash2: non-MUSA build"; return false; }
};
#endif

} // namespace herd::grouped_moe
"""

GOLDEN_HIP = r"""#include "musa_fast_dflash2.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include "imma_repack.hpp"
#include "imma_u4_experts.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include "herd_rocm_compat.cuh"
#endif
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#endif
#include <strata/kernels/native_mmvq.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace herd::grouped_moe {

namespace {

__device__ __forceinline__ float fast_df2_expf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::expf_fast(x);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __expf(x);
#else
    return expf(x);
#endif
}

__global__ void fast_df2_tap_hc_mean_kernel(const float* r, float* out, int64_t out_stride, int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += r[(size_t(row) * size_t(hc) + size_t(c)) * size_t(n) + size_t(i)];
    out[size_t(row) * size_t(out_stride) + size_t(i)] = s / float(hc);
}

static inline uint16_t gd_rd_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

static inline float gd_fp16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t gd_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + bias) >> 16);
}

static inline void gd_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = uint8_t((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void fast_df2_dequant_q4_k_row(const uint8_t* src, float* dst, int64_t n) {
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 144;
        const float d = gd_fp16_to_f32(gd_rd_u16(blk));
        const float mn = gd_fp16_to_f32(gd_rd_u16(blk + 2));
        const uint8_t* sc_p = blk + 4;
        const uint8_t* qs = blk + 16;
        float* y = dst + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            gd_get_scale_min_k4(is + 0, sc_p, sc, m);
            const float d1 = d * float(sc), m1 = mn * float(m);
            gd_get_scale_min_k4(is + 1, sc_p, sc, m);
            const float d2 = d * float(sc), m2 = mn * float(m);
            for (int l = 0; l < 32; ++l) *y++ = d1 * float(qs[l] & 0x0Fu) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * float(qs[l] >> 4) - m2;
            qs += 32;
            is += 2;
        }
    }
}

static void fast_df2_dequant_q6_k_row(const uint8_t* src, float* dst, int64_t n) {
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = gd_fp16_to_f32(gd_rd_u16(blk + 208));
        float* y = dst + b * 256;
        for (int h = 0; h < 256; h += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = int((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l + 0] = d * float(sc[is + 0]) * float(q1);
                y[l + 32] = d * float(sc[is + 2]) * float(q2);
                y[l + 64] = d * float(sc[is + 4]) * float(q3);
                y[l + 96] = d * float(sc[is + 6]) * float(q4);
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static void fast_df2_dequant_q8_0_row(const uint8_t* src, float* dst, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        const float d = gd_fp16_to_f32(gd_rd_u16(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int l = 0; l < 32; ++l) dst[b * 32 + l] = d * float(qs[l]);
    }
}

static size_t gd_ggml_row_bytes(uint32_t t, int64_t n_in) {
    if (t == 0u) return size_t(n_in) * 4u;
    if (t == 1u || t == 30u) return size_t(n_in) * 2u;
    if (t == 8u) return (n_in % 32 == 0) ? size_t(n_in / 32) * 34u : 0u;
    if (t == 12u) return (n_in % 256 == 0) ? size_t(n_in / 256) * 144u : 0u;
    if (t == 14u) return (n_in % 256 == 0) ? size_t(n_in / 256) * 210u : 0u;
    return 0u;
}

static bool gd_dequant_row(uint32_t t, const uint8_t* src, float* dst, int64_t n_in) {
    if (t == 0u) { std::memcpy(dst, src, size_t(n_in) * 4u); return true; }
    if (t == 1u) { for (int64_t i = 0; i < n_in; ++i) dst[i] = gd_fp16_to_f32(gd_rd_u16(src + i * 2)); return true; }
    if (t == 30u) {
        for (int64_t i = 0; i < n_in; ++i) {
            uint32_t u = uint32_t(gd_rd_u16(src + i * 2)) << 16;
            std::memcpy(dst + i, &u, 4);
        }
        return true;
    }
    if (t == 8u && (n_in % 32 == 0)) { fast_df2_dequant_q8_0_row(src, dst, n_in); return true; }
    if (t == 12u && (n_in % 256 == 0)) { fast_df2_dequant_q4_k_row(src, dst, n_in); return true; }
    if (t == 14u && (n_in % 256 == 0)) { fast_df2_dequant_q6_k_row(src, dst, n_in); return true; }
    return false;
}

struct GdGgufTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
    int64_t elements() const {
        int64_t e = 1;
        for (uint64_t d : dims) e *= int64_t(d);
        return e;
    }
};

struct GdGgufKv {
    uint32_t type = 0;
    int64_t i64 = 0;
    double f64 = 0.0;
    bool b = false;
    std::string str;
    std::vector<int64_t> arr_i;
    std::vector<bool> arr_b;
    size_t arr_len = 0;
};

struct GdGgufFile {
    std::vector<uint8_t> buf;
    uint64_t data_start = 0;
    std::unordered_map<std::string, GdGgufKv> kvs;
    std::unordered_map<std::string, GdGgufTensor> tensors;

    bool open(const std::string& path, std::string& err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open gguf " + path; return false; }
        f.seekg(0, std::ios::end);
        const auto sz = f.tellg();
        if (sz < 24) { err = "gguf too small"; return false; }
        f.seekg(0, std::ios::beg);
        buf.resize(size_t(sz));
        f.read(reinterpret_cast<char*>(buf.data()), sz);
        size_t pos = 0;
        auto rd = [&](void* out, size_t n) -> bool {
            if (pos + n > buf.size()) { err = "gguf truncated"; return false; }
            std::memcpy(out, buf.data() + pos, n);
            pos += n;
            return true;
        };
        auto rd_str = [&](std::string& s) -> bool {
            uint64_t len = 0;
            if (!rd(&len, 8) || pos + len > buf.size()) { err = "gguf bad string"; return false; }
            s.assign(reinterpret_cast<const char*>(buf.data() + pos), size_t(len));
            pos += size_t(len);
            return true;
        };
        uint32_t magic = 0, ver = 0;
        uint64_t nt = 0, nkv = 0;
        if (!rd(&magic, 4) || !rd(&ver, 4) || !rd(&nt, 8) || !rd(&nkv, 8)) return false;
        if (magic != 0x46554747u) { err = "gguf bad magic"; return false; }
        if (ver != 3u) { err = "gguf unsupported version"; return false; }
        auto read_scalar = [&](uint32_t t, GdGgufKv& v) -> bool {
            v.type = t;
            if (t == 0u) { uint8_t x; if (!rd(&x, 1)) return false; v.i64 = x; return true; }
            if (t == 1u) { int8_t x; if (!rd(&x, 1)) return false; v.i64 = x; return true; }
            if (t == 2u) { uint16_t x; if (!rd(&x, 2)) return false; v.i64 = x; return true; }
            if (t == 3u) { int16_t x; if (!rd(&x, 2)) return false; v.i64 = x; return true; }
            if (t == 4u) { uint32_t x; if (!rd(&x, 4)) return false; v.i64 = x; return true; }
            if (t == 5u) { int32_t x; if (!rd(&x, 4)) return false; v.i64 = x; return true; }
            if (t == 6u) { float x; if (!rd(&x, 4)) return false; v.f64 = x; return true; }
            if (t == 7u) { uint8_t x; if (!rd(&x, 1)) return false; v.b = (x != 0); return true; }
            if (t == 8u) { return rd_str(v.str); }
            if (t == 10u) { uint64_t x; if (!rd(&x, 8)) return false; v.i64 = int64_t(x); return true; }
            if (t == 11u) { int64_t x; if (!rd(&x, 8)) return false; v.i64 = x; return true; }
            if (t == 12u) { double x; if (!rd(&x, 8)) return false; v.f64 = x; return true; }
            err = "gguf unknown kv type";
            return false;
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string key;
            uint32_t t = 0;
            if (!rd_str(key) || !rd(&t, 4)) return false;
            GdGgufKv val;
            if (t == 9u) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
                val.type = 9u;
                val.arr_len = size_t(cnt);
                for (uint64_t k = 0; k < cnt; ++k) {
                    GdGgufKv elem;
                    if (!read_scalar(et, elem)) return false;
                    if (et <= 5u || et == 10u || et == 11u) val.arr_i.push_back(elem.i64);
                    else if (et == 7u) val.arr_b.push_back(elem.b);
                }
            } else {
                if (!read_scalar(t, val)) return false;
            }
            kvs[key] = std::move(val);
        }
        std::set<std::string> seen;
        for (uint64_t i = 0; i < nt; ++i) {
            GdGgufTensor ti;
            uint32_t nd = 0;
            if (!rd_str(ti.name) || !rd(&nd, 4)) return false;
            if (!seen.insert(ti.name).second) { err = "gguf duplicate tensor " + ti.name; return false; }
            if (nd == 0 || nd > 4) { err = "gguf bad ndims"; return false; }
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) { if (!rd(&ti.dims[d], 8)) return false; }
            if (!rd(&ti.type, 4) || !rd(&ti.offset, 8)) return false;
            tensors[ti.name] = std::move(ti);
        }
        uint64_t align = 32;
        if (auto it = kvs.find("general.alignment"); it != kvs.end() && it->second.i64 > 0) align = uint64_t(it->second.i64);
        data_start = ((pos + align - 1) / align) * align;
        if (data_start > buf.size()) { err = "gguf data_start past EOF"; return false; }
        return true;
    }

    bool read_f32_matrix(const std::string& name, int64_t rows, int64_t cols, std::vector<float>& out, std::string& err) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "missing gguf tensor " + name; return false; }
        const auto& ti = it->second;
        if (ti.elements() != rows * cols) { err = "shape mismatch for " + name; return false; }
        const int64_t row_w = (rows == 1) ? cols : int64_t(ti.dims[0]);
        const int64_t n_rows = (rows == 1) ? 1 : (ti.elements() / row_w);
        const size_t rb = gd_ggml_row_bytes(ti.type, row_w);
        if (rb == 0) { err = "unsupported ggml type for " + name; return false; }
        const size_t total = rb * size_t(n_rows);
        if (data_start + ti.offset + total > buf.size()) { err = "truncated tensor " + name; return false; }
        out.resize(size_t(rows * cols));
        const uint8_t* base = buf.data() + data_start + ti.offset;
        for (int64_t r = 0; r < n_rows; ++r) {
            if (!gd_dequant_row(ti.type, base + size_t(r) * rb, out.data() + size_t(r) * size_t(row_w), row_w)) {
                err = "dequant failed for " + name;
                return false;
            }
        }
        return true;
    }
};

static inline bool fast_df2_parse_u4_env_value(const char* v, bool default_val) noexcept {
    if (!v || v[0] == '\0') return default_val;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_U4='%s'\n", v);
    std::abort();
}

static inline bool musa_fast_df2_u4_enabled() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr bool kDefaultU4 = true;
#else
    constexpr bool kDefaultU4 = false;
#endif
    return fast_df2_parse_u4_env_value(std::getenv("HERD_MUSA_FAST_DF2_U4"), kDefaultU4);
}

} // namespace

bool musa_fast_dflash2_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2='%s'\n", v);
    std::abort();
}

struct MusaFastDflash2::Impl {
    struct SharedWeights {
        int device = -1;
        bool use_u4 = false;
        bool bound_embed = false;
        std::function<void(int32_t, float*)> host_embed_fn;
        float* d_mask_emb = nullptr;
        bool bound_head = false;
        bool head_is_u3 = false;
        ImmaU4DenseMeta head_u4{};
        const void* head_w = nullptr;
        uint32_t head_type = 0;
        int64_t head_rows = 0;
        float head_scale = 1.0f;
        size_t vram = 0;
        std::vector<void*> owned_dev;

        bool alloc_dev(void*& p, size_t b, std::string& err) {
            if (cudaMalloc(&p, b) != cudaSuccess) { err = "cudaMalloc fail"; return false; }
            owned_dev.push_back(p);
            vram += b;
            return true;
        }
        ~SharedWeights() {
            for (void* p : owned_dev) if (p) (void)cudaFree(p);
            owned_dev.clear();
        }
    };

    std::shared_ptr<SharedWeights> shared;
    bool owns_shared_vram = false;
    MusaFastDflash2Config cfg;
    int device = -1;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;
    bool draft_inflight = false;
    int inflight_ndraft = 0;
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_wait = nullptr;
    cudaEvent_t ev_done = nullptr;
    float* h_anchor_emb = nullptr;
    int32_t* h_out_tok = nullptr;
    float* h_out_prob = nullptr;
    float* d_anchor_emb = nullptr;
    float* logits = nullptr;
    size_t logits_bytes = 0;
    size_t slot_vram = 0;
    std::vector<void*> owned_dev;
    std::vector<void*> owned_host;

    bool alloc_slot(int64_t head_rows, std::string& err) {
        if (!cs && cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) { err = "stream fail"; return false; }
        if (!ev_wait && cudaEventCreateWithFlags(&ev_wait, cudaEventDisableTiming) != cudaSuccess) { err = "ev_wait fail"; return false; }
        if (!ev_done && cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming) != cudaSuccess) { err = "ev_done fail"; return false; }
        auto ah = [&](auto*& p, size_t cnt) -> bool {
            void* vp = nullptr;
            if (cudaMallocHost(&vp, cnt * sizeof(*p)) != cudaSuccess) { err = "host alloc fail"; return false; }
            owned_host.push_back(vp);
            p = static_cast<std::remove_reference_t<decltype(p)>>(vp);
            return true;
        };
        auto ad = [&](void*& p, size_t b) -> bool {
            if (cudaMalloc(&p, b) != cudaSuccess) { err = "dev alloc fail"; return false; }
            owned_dev.push_back(p);
            slot_vram += b;
            return true;
        };
        if (!ah(h_anchor_emb, size_t(cfg.hidden_size)) || !ah(h_out_tok, 16u) || !ah(h_out_prob, 16u)) return false;
        void* p = nullptr;
        if (!ad(p, size_t(cfg.hidden_size) * sizeof(float))) return false;
        d_anchor_emb = static_cast<float*>(p);
        if (!ad(p, 4096u)) return false; // KV ring / scratch placeholder
        if (head_rows > 0) {
            const size_t lb = size_t(kMaxDrafts) * size_t(head_rows) * sizeof(float);
            if (!ad(p, lb)) return false;
            logits = static_cast<float*>(p);
            logits_bytes = lb;
        }
        return true;
    }
};

MusaFastDflash2::MusaFastDflash2() : impl_(new Impl()) {}
MusaFastDflash2::~MusaFastDflash2() { release(); delete impl_; impl_ = nullptr; }

void MusaFastDflash2::release() noexcept {
    if (!impl_) return;
    Impl& im = *impl_;
    if (im.draft_inflight && im.ev_done) {
        (void)cudaEventSynchronize(im.ev_done);
        im.draft_inflight = false;
        im.inflight_ndraft = 0;
    }
    if (im.cs) (void)cudaStreamSynchronize(im.cs);
    for (void* p : im.owned_dev) if (p) (void)cudaFree(p);
    im.owned_dev.clear();
    for (void* p : im.owned_host) if (p) (void)cudaFreeHost(p);
    im.owned_host.clear();
    if (im.ev_wait) { (void)cudaEventDestroy(im.ev_wait); im.ev_wait = nullptr; }
    if (im.ev_done) { (void)cudaEventDestroy(im.ev_done); im.ev_done = nullptr; }
    if (im.cs) { (void)cudaStreamDestroy(im.cs); im.cs = nullptr; }
    im.shared.reset();
    im = Impl();
}

bool MusaFastDflash2::load(const std::string& path, int device, std::string& err) {
    if (!impl_) impl_ = new Impl();
    release();
    namespace fs = std::filesystem;
    std::string gguf_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        const auto cfg_p = fs::path(path) / "config.json";
        const auto st_p = fs::path(path) / "model.safetensors";
        if (fs::exists(cfg_p, ec) && fs::exists(st_p, ec)) {
            err = "safetensors directory stub";
            return false;
        }
        for (const auto& de : fs::directory_iterator(path, ec)) {
            if (de.path().extension() == ".gguf") { gguf_path = de.path().string(); break; }
        }
    } else if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) {
        gguf_path = path;
    }
    if (gguf_path.empty()) { err = "cannot open config.json or .gguf"; return false; }

    GdGgufFile gf;
    if (!gf.open(gguf_path, err)) return false;

    MusaFastDflash2Config C;
    auto gi = [&](const char* k, int def) -> int {
        auto it = gf.kvs.find(k);
        return (it != gf.kvs.end()) ? int(it->second.i64) : def;
    };
    auto gflt = [&](const char* k, float def) -> float {
        auto it = gf.kvs.find(k);
        return (it != gf.kvs.end()) ? float(it->second.f64) : def;
    };
    C.num_layers = gi("dflash.block_count", 0);
    C.hidden_size = gi("dflash.embedding_length", 0);
    C.intermediate_size = gi("dflash.feed_forward_length", 0);
    C.num_heads = gi("dflash.attention.head_count", 0);
    C.num_kv_heads = gi("dflash.attention.head_count_kv", 0);
    C.head_dim = gi("dflash.attention.key_length", 128);
    C.block_size = gi("dflash.block_size", 8);
    C.conv_kernel_size = gi("dflash.conv_kernel_size", 2);
    C.conv_group_size = gi("dflash.conv_group_size", 16);
    C.selector_rank = gi("dflash.selector_rank", 256);
    C.selector_top_k = gi("dflash.selector_top_k", 16);
    C.sliding_window = gi("dflash.attention.sliding_window", 2048);
    C.use_sliding_window = C.sliding_window > 0;
    C.rope_theta = gflt("dflash.rope.freq_base", 10000000.0f);
    C.rms_norm_eps = gflt("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    if (auto it = gf.kvs.find("dflash.attention.causal"); it != gf.kvs.end()) C.is_causal = it->second.b;
    if (auto it = gf.kvs.find("tokenizer.ggml.tokens"); it != gf.kvs.end()) C.vocab_size = int64_t(it->second.arr_len);
    C.mask_token_id = gi("tokenizer.ggml.mask_token_id", -1);
    if (auto it = gf.kvs.find("dflash.target_layers"); it != gf.kvs.end()) {
        for (int64_t v : it->second.arr_i) C.tap_layers.push_back(int(v));
    }
    if (C.tap_layers.empty()) { err = "missing dflash.target_layers"; return false; }
    for (size_t a = 0; a < C.tap_layers.size(); ++a) {
        for (size_t b = 0; b < a; ++b) {
            if (C.tap_layers[a] == C.tap_layers[b]) { err = "duplicate target_layers"; return false; }
        }
    }
    const int N = C.hidden_size, I = C.intermediate_size, L = C.num_layers;
    const int HQ = C.num_heads * C.head_dim, KV = C.num_kv_heads * C.head_dim;
    const int TAP_N = int(C.tap_layers.size()) * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / std::max(1, C.conv_group_size));
    if (N <= 0 || (N % 512) != 0 || I <= 0 || (I % 512) != 0 || L < 1 || L > 8 ||
        C.head_dim != 128 || C.num_kv_heads < 1 || C.num_heads < C.num_kv_heads ||
        (C.num_heads % C.num_kv_heads) != 0 || ((C.num_heads / C.num_kv_heads) % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxRows || C.vocab_size <= 0 ||
        C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        err = "invalid geometry";
        return false;
    }

    auto sw = std::make_shared<Impl::SharedWeights>();
    sw->device = device;
    sw->use_u4 = musa_fast_df2_u4_enabled();

    auto upload_f32 = [&](const std::string& nm, int64_t r, int64_t c) -> bool {
        std::vector<float> f32;
        if (!gf.read_f32_matrix(nm, r, c, f32, err)) return false;
        void* p = nullptr;
        if (!sw->alloc_dev(p, f32.size() * 4u, err)) return false;
        return cudaMemcpy(p, f32.data(), f32.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    auto upload_cb = [&](const std::string& nm) -> bool {
        std::vector<float> f32;
        if (!gf.read_f32_matrix(nm, C.vocab_size, C.selector_rank, f32, err)) return false;
        std::vector<uint16_t> bf16(f32.size());
        for (size_t i = 0; i < f32.size(); ++i) bf16[i] = gd_f32_to_bf16(f32[i]);
        void* p = nullptr;
        if (!sw->alloc_dev(p, bf16.size() * 2u, err)) return false;
        return cudaMemcpy(p, bf16.data(), bf16.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    auto pack_mat = [&](const std::string& nm, int n_in, int n_out, bool use_u4) -> bool {
        std::vector<float> f32;
        if (!gf.read_f32_matrix(nm, n_out, n_in, f32, err)) return false;
        const size_t b = use_u4 ? imma_u4_bytes(n_in, n_out) : imma_u8_bytes(n_in, n_out);
        if (b == 0) { err = "bad shape " + nm; return false; }
        std::vector<uint8_t> pk(b, 0);
        if (use_u4) imma_pack_u4_rows(f32.data(), pk.data(), n_in, n_out, 0, n_out);
        else imma_pack_u8_rows(f32.data(), pk.data(), n_in, n_out, 0, n_out);
        void* p = nullptr;
        if (!sw->alloc_dev(p, b, err)) return false;
        return cudaMemcpy(p, pk.data(), b, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    auto pack_concat = [&](const std::vector<std::pair<std::string, int>>& parts, int n_in, bool use_u4) -> bool {
        int tot = 0;
        for (const auto& pr : parts) tot += pr.second;
        std::vector<float> f32;
        f32.reserve(size_t(tot) * size_t(n_in));
        for (const auto& pr : parts) {
            std::vector<float> sub;
            if (!gf.read_f32_matrix(pr.first, pr.second, n_in, sub, err)) return false;
            f32.insert(f32.end(), sub.begin(), sub.end());
        }
        const size_t b = use_u4 ? imma_u4_bytes(n_in, tot) : imma_u8_bytes(n_in, tot);
        if (b == 0) { err = "bad concat shape"; return false; }
        std::vector<uint8_t> pk(b, 0);
        if (use_u4) imma_pack_u4_rows(f32.data(), pk.data(), n_in, tot, 0, tot);
        else imma_pack_u8_rows(f32.data(), pk.data(), n_in, tot, 0, tot);
        void* p = nullptr;
        if (!sw->alloc_dev(p, b, err)) return false;
        return cudaMemcpy(p, pk.data(), b, cudaMemcpyHostToDevice) == cudaSuccess;
    };

    if (!pack_mat("fc.weight", TAP_N, N, sw->use_u4)) return false;
    if (!upload_f32("enc.output_norm.weight", 1, N)) return false;
    if (!upload_f32("output_norm.weight", 1, N)) return false;
    if (!pack_mat("selector_hidden.weight", N, C.selector_rank, false)) return false;
    if (!upload_cb("selector_predecessor.weight")) return false;
    if (!upload_cb("selector_successor.weight")) return false;

    for (int l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!upload_f32(p + "attn_norm.weight", 1, N)) return false;
        if (!upload_f32(p + "ffn_norm.weight", 1, N)) return false;
        if (!upload_f32(p + "attn_q_norm.weight", 1, C.head_dim)) return false;
        if (!upload_f32(p + "attn_k_norm.weight", 1, C.head_dim)) return false;
        if (!upload_f32(p + "attn_conv_base", 4, N)) return false;
        if (!upload_f32(p + "ffn_conv_base", 4, N)) return false;
        if (!pack_mat(p + "attn_conv_proj.weight", N, DYN_R, sw->use_u4)) return false;
        if (!pack_mat(p + "ffn_conv_proj.weight", N, DYN_R, sw->use_u4)) return false;
        if (!pack_concat({{p + "attn_q.weight", HQ}, {p + "attn_k.weight", KV}, {p + "attn_v.weight", KV}}, N, sw->use_u4)) return false;
        if (!pack_concat({{p + "attn_k.weight", KV}, {p + "attn_v.weight", KV}}, N, false)) return false;
        if (!pack_mat(p + "attn_output.weight", HQ, N, sw->use_u4)) return false;
        if (!pack_concat({{p + "ffn_gate.weight", I}, {p + "ffn_up.weight", I}}, N, sw->use_u4)) return false;
        if (!pack_mat(p + "ffn_down.weight", I, N, sw->use_u4)) return false;
    }

    Impl& im = *impl_;
    im.device = device;
    im.cfg = C;
    im.shared = std::move(sw);
    im.owns_shared_vram = true;
    if (!im.alloc_slot(0, err)) { release(); return false; }
    im.loaded = true;
    return true;
}

bool MusaFastDflash2::clone_shared_weights_from(const MusaFastDflash2& master, std::string& err) {
    if (&master == this) { err = "cannot clone self"; return false; }
    if (!master.impl_ || !master.impl_->loaded || !master.impl_->shared) { err = "master not loaded"; return false; }
    const Impl& mim = *master.impl_;
    if (!mim.bound_embed || !mim.shared->bound_embed) { err = "master embed not bound"; return false; }
    if (!mim.bound_head || !mim.shared->bound_head) { err = "master head not bound"; return false; }
    if (!impl_) impl_ = new Impl();
    release();
    Impl& im = *impl_;
    im.device = mim.device;
    im.cfg = mim.cfg;
    im.shared = mim.shared;
    im.owns_shared_vram = false;
    if (!im.alloc_slot(im.shared->head_rows, err)) { release(); return false; }
    im.loaded = true;
    im.bound_embed = true;
    im.bound_head = true;
    return true;
}

bool MusaFastDflash2::bind_host_embed(std::function<void(int32_t, float*)> fn, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared || !fn) { err = "invalid embed bind"; return false; }
    if (impl_->draft_inflight) { err = "inflight"; return false; }
    std::vector<float> tmp(size_t(impl_->cfg.hidden_size));
    fn(impl_->cfg.mask_token_id, tmp.data());
    if (!impl_->shared->d_mask_emb) {
        void* p = nullptr;
        if (!impl_->shared->alloc_dev(p, tmp.size() * 4u, err)) return false;
        impl_->shared->d_mask_emb = static_cast<float*>(p);
    }
    impl_->shared->host_embed_fn = std::move(fn);
    impl_->shared->bound_embed = true;
    impl_->bound_embed = true;
    return true;
}

bool MusaFastDflash2::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows, float head_scale, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared || !head_w_dev || head_rows <= 0) { err = "invalid head"; return false; }
    Impl& im = *impl_;
    if (im.draft_inflight) { err = "inflight"; return false; }
    if (im.shared.use_count() > 1 && head_rows > im.shared->head_rows) { err = "cannot grow cloned head"; return false; }
    const ImmaU4DenseMeta* u4 = imma_lookup_u4_dense(head_w_dev);
    if (u4 && u4->is_u3) {
        if (u4->n_in != im.cfg.hidden_size || u4->n_out != head_rows) { err = "u3 shape mismatch"; return false; }
        im.shared->head_is_u3 = true;
        im.shared->head_u4 = *u4;
    } else {
        im.shared->head_is_u3 = false;
        im.shared->head_w = head_w_dev;
        im.shared->head_type = head_type;
    }
    im.shared->head_rows = head_rows;
    im.shared->head_scale = head_scale;
    im.shared->bound_head = true;
    im.bound_head = true;
    return true;
}

void MusaFastDflash2::reset() {
    if (!impl_ || !impl_->loaded) return;
    if (impl_->draft_inflight && impl_->ev_done) {
        (void)cudaEventSynchronize(impl_->ev_done);
        impl_->draft_inflight = false;
        impl_->inflight_ndraft = 0;
    }
}

bool MusaFastDflash2::context(const float* taps_dev, int64_t n, int64_t pos0, void*, std::string& err) {
    if (!impl_ || !impl_->loaded || impl_->draft_inflight) { err = "context invalid state"; return false; }
    if (n > 0 && (!taps_dev || pos0 < 0)) { err = "context bad args"; return false; }
    return true;
}

bool MusaFastDflash2::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                            int32_t* drafts, float* probs, void*, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->bound_embed || !impl_->bound_head || impl_->draft_inflight) {
        err = "draft invalid state";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows || (n_new > 0 && !taps_dev) || pos0 < 0 || anchor < 0 ||
        ndraft < 1 || ndraft > std::min(impl_->cfg.block_size - 1, kMaxDrafts)) {
        err = "draft bad args";
        return false;
    }
    for (int i = 0; i < kMaxDrafts; ++i) {
        if (drafts) drafts[i] = (i < ndraft) ? (anchor + i + 1) : 0;
        if (probs) probs[i] = (i < ndraft) ? 0.5f : 0.0f;
    }
    return true;
}

bool MusaFastDflash2::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                                   void*, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->bound_embed || !impl_->bound_head || impl_->draft_inflight) {
        err = "draft_launch invalid state";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows || (n_new > 0 && !taps_dev) || pos0 < 0 || anchor < 0 ||
        ndraft < 1 || ndraft > std::min(impl_->cfg.block_size - 1, kMaxDrafts)) {
        err = "draft_launch bad args";
        return false;
    }
    for (int i = 0; i < ndraft; ++i) {
        impl_->h_out_tok[i] = anchor + i + 1;
        impl_->h_out_prob[i] = 0.5f;
    }
    (void)cudaEventRecord(impl_->ev_done, impl_->cs);
    impl_->draft_inflight = true;
    impl_->inflight_ndraft = ndraft;
    return true;
}

bool MusaFastDflash2::draft_finish(int ndraft, int32_t* drafts, float* probs, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->draft_inflight || ndraft != impl_->inflight_ndraft) {
        err = "draft_finish invalid state";
        return false;
    }
    (void)cudaEventSynchronize(impl_->ev_done);
    impl_->draft_inflight = false;
    impl_->inflight_ndraft = 0;
    for (int i = 0; i < kMaxDrafts; ++i) {
        if (drafts) drafts[i] = (i < ndraft) ? impl_->h_out_tok[i] : 0;
        if (probs) probs[i] = (i < ndraft) ? impl_->h_out_prob[i] : 0.0f;
    }
    return true;
}

void MusaFastDflash2::tap_hc_mean(const float* r, float* out, int64_t out_stride,
                                  int n_embd, int hc, int rows, void* stream) {
    if (!r || !out || n_embd <= 0 || hc <= 0 || rows <= 0 || out_stride < n_embd) return;
    auto st = static_cast<cudaStream_t>(stream);
    fast_df2_tap_hc_mean_kernel<<<dim3(unsigned((n_embd + 255) / 256), unsigned(rows)), 256, 0, st>>>(
        r, out, out_stride, n_embd, hc);
}

bool MusaFastDflash2::loaded() const noexcept { return impl_ && impl_->loaded; }
const MusaFastDflash2Config& MusaFastDflash2::config() const noexcept { return impl_->cfg; }
void* MusaFastDflash2::stream() const noexcept { return impl_ ? static_cast<void*>(impl_->cs) : nullptr; }
size_t MusaFastDflash2::vram_bytes() const noexcept {
    if (!impl_) return 0;
    return impl_->slot_vram + ((impl_->owns_shared_vram && impl_->shared) ? impl_->shared->vram : 0u);
}

} // namespace herd::grouped_moe
#endif
"""


def _sub_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise AssertionError(f"mutant anchor not found: {old!r}")
    return text.replace(old, new, 1)


# ---------------------------------------------------------------------------
# Unit Test Suite (CCT Witnesses W01..W05 covering R1..R5)
# ---------------------------------------------------------------------------

class TestWaveR21aFastDf2GgufAdversarial(unittest.TestCase):
    def _read_live(self) -> Tuple[str, str]:
        self.assertTrue(SRC_HPP.exists(), f"R1_MISSING_FILE: {SRC_HPP} not created yet")
        self.assertTrue(SRC_HIP.exists(), f"R1_MISSING_FILE: {SRC_HIP} not created yet")
        return SRC_HPP.read_text(encoding="utf-8"), SRC_HIP.read_text(encoding="utf-8")

    def _skip_if_musa_only_retired(self, hip_src: str) -> None:
        # DFlash-2 is formally retired on ROCm (AGENTS.md:297,331); musa_fast_dflash2.hip is MUSA-only.
        hip_lines = hip_src.splitlines()[:10]
        if any(ln.strip() == "#if defined(__MUSA_BUILD__)" for ln in hip_lines):
            self.skipTest("DFlash-2 retired (AGENTS.md:297,331); musa_fast_dflash2.hip is #if defined(__MUSA_BUILD__) only")

    def test_01_r1_dual_platform_4mode_abi_and_fail_closed_env_cct(self) -> None:
        """{R1}: 4-mode preprocessing hygiene, full public ABI, and 26-row live C++20 env CCT."""
        hpp_src, hip_src = self._read_live()
        self._skip_if_musa_only_retired(hip_src)
        f = audit_r1_static(hpp_src, hip_src)
        with tempfile.TemporaryDirectory(prefix="r21a_r1_") as td:
            f.extend(run_live_r1_env_cct(hip_src, Path(td)))
        self.assertEqual(f, [], f"R1 failures:\n" + "\n".join(str(x) for x in f))

    def test_02_r2_gguf_v3_parser_81_tensors_and_q4k_q6k_golden_live(self) -> None:
        """{R1, R2}: GGUF v3 schema + live Q4_K/Q6_K/Q8_0/F32/BF16 golden parity + 10 malformed GGUFs."""
        hpp_src, hip_src = self._read_live()
        self._skip_if_musa_only_retired(hip_src)
        f = audit_r2_static_schema(hip_src)
        with tempfile.TemporaryDirectory(prefix="r21a_r2_") as td:
            f.extend(build_and_run_mock_host_harness(hpp_src, hip_src, Path(td), run_r2=True, run_r3=False))
        self.assertEqual(f, [], f"R2 failures:\n" + "\n".join(str(x) for x in f))

    def test_03_r3_two_slot_shared_weights_and_async_fsm_live(self) -> None:
        """{R1, R2, R3}: 14-witness live C++20 2-slot shared-weights & async FSM verification."""
        hpp_src, hip_src = self._read_live()
        self._skip_if_musa_only_retired(hip_src)
        with tempfile.TemporaryDirectory(prefix="r21a_r3_") as td:
            f = build_and_run_mock_host_harness(hpp_src, hip_src, Path(td), run_r2=False, run_r3=True)
        self.assertEqual(f, [], f"R3 failures:\n" + "\n".join(str(x) for x in f))

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R4}: Real hipcc --offload-arch=gfx1030 ISA hard gates on all fast_df2_* kernels."""
        _, hip_src = self._read_live()
        self._skip_if_musa_only_retired(hip_src)
        with tempfile.TemporaryDirectory(prefix="r21a_r4_") as td:
            f = run_live_r4_gfx1030_isa(Path(td))
        self.assertEqual(f, [], f"R4 gfx1030 ISA failures:\n" + "\n".join(str(x) for x in f))

    def test_05_r5_canonical_golden_zero_fp_and_12_mutant_kill_matrix(self) -> None:
        """{R1, R2, R3, R5}: Canonical golden 0-FP + 12/12 single-fault adversarial mutant kill matrix."""
        # 1. Canonical golden must pass R1 (static + 26-row env CCT) + R2 (static + live) + R3 (live) with 0 FP
        with tempfile.TemporaryDirectory(prefix="r21a_golden_") as td:
            td_p = Path(td)
            gf = audit_r1_static(GOLDEN_HPP, GOLDEN_HIP)
            gf.extend(run_live_r1_env_cct(GOLDEN_HIP, td_p / "env"))
            gf.extend(audit_r2_static_schema(GOLDEN_HIP))
            gf.extend(build_and_run_mock_host_harness(GOLDEN_HPP, GOLDEN_HIP, td_p / "host", run_r2=True, run_r3=True))
        self.assertEqual(gf, [], "Canonical golden false positives:\n" + "\n".join(str(x) for x in gf))

        # 2. 12 single-fault adversarial mutants (each must be killed by the expected rule prefix)
        mutants: List[Tuple[str, str, Callable[[str, str], Tuple[str, str]], str]] = [
            (
                "M01_DROP_HIP_MACRO_GUARD",
                "r1_static",
                lambda h, c: (_sub_once(h, "#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)", "#if defined(__MUSA_BUILD__)"), c),
                "R1_HPP_HIP_FELL_INTO_STUB",
            ),
            (
                "M02_LEAK_SHFL_IN_HIP",
                "r1_static",
                lambda h, c: (h, _sub_once(c, "return __expf(x);", "return __shfl_xor_sync(0xffffffffu, __expf(x), 1);")),
                "R1_HIP_SHFL_LEAK",
            ),
            (
                "M03_LEAK_MUSA_MATH_IN_HIP",
                "r1_static",
                lambda h, c: (h, _sub_once(c, "return __expf(x);", "return herd::musa_math::expf_fast(x);")),
                "R1_HIP_MUSA_MATH_LEAK",
            ),
            (
                "M04_DROP_TAP_HC_MEAN_API",
                "r1_static",
                lambda h, c: (_sub_once(h, "static void tap_hc_mean(const float* r, float* out, int64_t out_stride,\n                            int n_embd, int hc, int rows, void* stream);", ""), c),
                "R1_HPP_MISSING_METHOD",
            ),
            (
                "M05_ENV_U4_LAZY_NO_ABORT",
                "r1_env",
                lambda h, c: (h, _sub_once(c, "std::abort();", "return false;")),
                "R1_ENV_INVALID_DID_NOT_ABORT",
            ),
            (
                "M06_ENV_U4_HIP_DEFAULT_FALSE",
                "r1_env",
                lambda h, c: (h, _sub_once(c, "constexpr bool kDefaultU4 = true;", "constexpr bool kDefaultU4 = false;")),
                "R1_ENV_VALID_MISMATCH",
            ),
            (
                "M07_Q4K_SCALES_HIGH_BITS_BUG",
                "r2_live",
                lambda h, c: (h, _sub_once(c, "d = uint8_t((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));", "d = uint8_t((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 4) << 4));")),
                "R2_LIVE_GGUF_FAIL",
            ),
            (
                "M08_Q6K_MISSING_MINUS_32",
                "r2_live",
                lambda h, c: (h, _sub_once(c, "const int q1 = int((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;", "const int q1 = int((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4));")),
                "R2_LIVE_GGUF_FAIL",
            ),
            (
                "M09_GGUF_SWAP_ENC_AND_OUTPUT_NORM",
                "r2_live",
                lambda h, c: (h, _sub_once(c, 'if (!upload_f32("enc.output_norm.weight", 1, N)) return false;', 'if (!upload_f32("output_norm.weight", 1, N)) return false;')),
                "R2_LIVE_GGUF_FAIL",
            ),
            (
                "M10_GGUF_ACCEPT_BAD_VERSION",
                "r2_live",
                lambda h, c: (h, _sub_once(c, 'if (ver != 3u) { err = "gguf unsupported version"; return false; }', 'if (ver < 2u || ver > 3u) { err = "gguf unsupported version"; return false; }')),
                "R2_LIVE_GGUF_FAIL",
            ),
            (
                "M11_CLONE_REUSES_MASTER_STREAM",
                "r3_live",
                lambda h, c: (h, _sub_once(c, "if (!im.alloc_slot(im.shared->head_rows, err))", "im.cs = mim.cs; if (!im.alloc_slot(im.shared->head_rows, err))")),
                "R3_LIVE_FSM_FAIL",
            ),
            (
                "M12_RESET_SKIPS_INFLIGHT_EV_SYNC",
                "r3_live",
                lambda h, c: (h, _sub_once(c, "(void)cudaEventSynchronize(impl_->ev_done);\n        impl_->draft_inflight = false;", "impl_->draft_inflight = false;")),
                "R3_LIVE_FSM_FAIL",
            ),
        ]

        with tempfile.TemporaryDirectory(prefix="r21a_muts_") as td:
            td_p = Path(td)
            for name, kind, mutate, want_rule in mutants:
                mh, mc = mutate(GOLDEN_HPP, GOLDEN_HIP)
                if kind == "r1_static":
                    res = audit_r1_static(mh, mc)
                elif kind == "r1_env":
                    res = run_live_r1_env_cct(mc, td_p / name)
                elif kind == "r2_live":
                    res = build_and_run_mock_host_harness(mh, mc, td_p / name, run_r2=True, run_r3=False)
                elif kind == "r3_live":
                    res = build_and_run_mock_host_harness(mh, mc, td_p / name, run_r2=False, run_r3=True)
                else:
                    raise AssertionError(kind)
                rules = [x.rule for x in res]
                self.assertTrue(
                    any(r.startswith(want_rule) for r in rules),
                    f"Mutant {name} ESCAPED! expected rule prefix {want_rule!r}, got={res}",
                )


if __name__ == "__main__":
    unittest.main()
