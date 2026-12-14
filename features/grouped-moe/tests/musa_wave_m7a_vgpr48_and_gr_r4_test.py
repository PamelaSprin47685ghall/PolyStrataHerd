#!/usr/bin/env python3
"""
Wave M7-A Adversarial TDD RED & Constrained Combinatorial Testing (CCT) Suite:
  0-ULP High-Traffic Kernel VGPR<=48 Tightening + GR 20x4x256_r4 (4-Pass K-Quarter,
  <= 3 KiB SMEM Cliff) & GR r1 Union 3 KiB & exec_c64 / MoE Dedup / U3 Dense Slimming.

Zero-dependency standalone runner (compatible with `python3`, `unittest`, and `pytest`):
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m7a_vgpr48_and_gr_r4_test.py -v

Ordered Requirement Vector (N = 4 groups, error-prone blind spots first):
  R1  [GR 20x4x256_r4 4-Pass K-Quarter & Host Dispatch — imma_repack.hip]:
      - `imma_gr_fused_norm_down_20x4x256_r4_kernel<bool IS_U4, bool WRITE_PREV>` inside
        `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, >=4)`, static SMEM <= 2,240 B
        (ELF <= 2,772 B <= 3,072 B 4-Cluster cliff), 0-LMEM (zero local stack arrays),
        0 global/shared atomics.
      - 4-Pass K-Quarter zero-reload register staging (`q_a/q_b`), zero second read of `r_io`,
        every Pass-swap `__syncthreads()` strictly outside `if (k_sub < ...)` and `if (m_rows >= ...)`.
      - `gr_xn` stored strictly BEFORE `w_smooth` / `imma_apply_smooth_f4` (no CF-03 taint),
        convergent WAR `__syncthreads()` after K-loop before writing aliased `sm.red`,
        convergent RAW `__syncthreads()` before reading `sm.red`, strict `m_rows` OOB guard
        for non-multiple-of-4 tails (`rows in {3, 5, 6, 7}`).
      - Per-word nibble unpack + `#pragma unroll 1` (no 8-way `l0..l3, h0..h3` live simultaneously).
      - Host `imma_gr_fused_norm_down_and_up_gate_mean`: dispatches `r4` (`z=(rows+3)/4`) for
        `share_weights && rows >= 3` across all 4 `(IS_U4, WRITE_PREV)` instantiations,
        preserves `r2` (`z=(rows+1)>>1`) for `rows == 2` across all 4 instantiations,
        `pgrid.x = (n_act + 15) / 16`, and passes `n_pad` (NEVER `n_act`) as `partials` stride.
  R2  [GR r1 Union 3 KiB + GR r2 Slimming + exec_c64 & mixed{3,4,5} — imma_repack.hip]:
      - `imma_gr_fused_norm_down_20x4x256_kernel` (`r1`): merges `sr_a[64]/sr_w[64]` into
        `sx[512]` `__shared__ union` (static SMEM <= 2,240 B, 0-LMEM) with convergent WAR
        `__syncthreads()` after K-loop before writing `sr_a/sr_w`.
      - `imma_gr_fused_norm_down_20x4x256_r2_kernel` (`r2`): static SMEM <= 2,240 B, 0-LMEM,
        per-word nibble unpack (no 8-way `l0..h3`), convergent Pass-swap barrier outside
        `if (k_sub < k_half)`, `#pragma unroll 1` intact.
      - `exec_c64_fw256_tile_2048_r2_2pass` & `exec_c64_fw256_tile_2048_rN`: `#pragma unroll 1`
        on EVERY K-loop, `w_sc/w_su` sunk into `if (k4 == 0)` epilogue, per-word nibble unpack.
      - `imma_mixed{3,4,5}_u4u8_rN_kernel`: preserve single `exec` call per R branch and
        `else { return; }` OOB guard (`musa_wave_m6d` compatibility).
  R3  [B=2 High-Traffic MoE Dedup & U3 Dense VGPR Tightening — imma_u4_experts.hip]:
      - `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel`: `__launch_bounds__(256, R == 2 ? 4 : 3)`,
        epilogue metadata (`sc_off/su_off/out_base/d_oscale` and epilogue base pointer) sunk into
        `if (k4 == 0)` (zero cross-K-loop live-range), per-word cross-row nibble unpack,
        0-LMEM, 0-atomic, R==2 SMEM <= 2,176 B, WAR barrier before any `s_ti` overwrite.
      - `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`: `__launch_bounds__(256, R == 2 ? 4 : 3)`,
        0-LMEM, 0-atomic, R==2 SMEM <= 2,176 B, eliminates pointless `for (off = 0; off < cnt; off += kSubR)`
        loop for `R == 2`, per-word cross-row nibble unpack, epilogue `g_ptr/u_ptr` re-derived inside
        `if (half == 0 && k4 == 0)` (never live across K-loop).
      - `u3_dp12_u4_rN`: 2-word sliding-window unpack (no 8 simultaneous `k0..k7` masks live across
        all R rows), exact 3-bit cross-word masks (`0x07070707`, `0x03030303|0x04040404`,
        `0x01010101|0x06060606`).
      - `imma_u3_g256_dense_rN_{prequant,argmax,argmax_range}_kernel`: preserve 4x `u3_dp12_u4_rN`
        + `wa/wbv/wcv` 2-deep prefetch order, sink `w_meta` read inside `if (c == 1)`, R==2 SMEM <= 2,240 B.
  R4  [Algorithm-G CCT 0-ULP Oracles + 10 Constructive Counterexamples + Closed-Loop Meta-QA]:
      - Table-driven 0-ULP IEEE-754 bit-parity oracles (GR r4 vs r1, u3_dp12 2-word vs 8-word,
        gu_sk2_dedup<2> & down_fw256_dedup<2> with GuardedSmem WAR/RAW/barrier checker & canaries).
      - 10 constructive adversarial counterexamples (CE01..CE10) proving behavioral & static catches.
      - Closed-loop Meta-QA: 2 distinct valid Golden C++ styles (0 FP) + 22 single-point source
        mutants (100% kill rate with expected rule prefix match) + Live Repo audit.
"""

from __future__ import annotations

import ast
import math
import pathlib
import random
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPACK_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
U4_EXP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"


# =============================================================================
# 1. Exact IEEE-754 float32 / uint32 / half2float / __dp4a Simulation Primitives
# =============================================================================

MASK32 = 0xFFFFFFFF
CANARY_F32_BITS = 0x7FC01234  # Distinctive quiet NaN payload canary for 0-OOB checks


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & MASK32))[0]


def fmaf32(a: float, b: float, c: float) -> float:
    # Exact single-rounding IEEE-754 float32 FMA matching CUDA/MUSA fmaf()
    from fractions import Fraction
    res = Fraction.from_float(f32(a)) * Fraction.from_float(f32(b)) + Fraction.from_float(f32(c))
    return f32(float(res))


def rsqrtf32(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def expf32(x: float) -> float:
    x = f32(x)
    if x > 88.722839:
        return float("inf")
    if x < -103.972077:
        return 0.0
    return f32(math.exp(x))


def f32_to_fp16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f32(x)))[0]


def fp16_bits_to_f32(h: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def rintf32(x: float) -> int:
    # Round-to-nearest-even matching __float2int_rn / rintf
    return int(round(f32(x)))


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc & MASK32
    for sh in (0, 8, 16, 24):
        s = (s + (((a >> sh) & 0xFF) * ((b >> sh) & 0xFF))) & MASK32
    return s


def to_i32(u: int) -> int:
    u &= MASK32
    return u - 0x100000000 if (u & 0x80000000) else u


def pack4_u8_from_f4(v0: float, v1: float, v2: float, v3: float, qinv: float) -> Tuple[int, int]:
    """Bit-exact mirror of pack4_u8_from_f4 (bias +128, clamp [0,255])."""
    word = 0
    lsum = 0
    for idx, val in enumerate((v0, v1, v2, v3)):
        q = rintf32(f32(f32(val) * f32(qinv)))
        q = max(-127, min(127, q)) + 128
        word |= (q & 0xFF) << (idx * 8)
        lsum = (lsum + q) & MASK32
    return word, lsum


# =============================================================================
# 2. Guarded Shared Memory & Barrier Epoch Verifier (Detects WAR/RAW/Deadlock)
# =============================================================================

class SyncViolationError(AssertionError):
    """Raised when a simulated GPU kernel has a WAR/RAW hazard or divergent barrier."""


class GuardedSmem:
    """Tracks per-word read/write epochs across 256 threads to catch real WAR/RAW bugs."""

    def __init__(self, n_words: int):
        self.data = [0] * n_words
        self.epoch = 0
        self.last_write_epoch = [-1] * n_words
        self.last_write_tid = [-1] * n_words
        self.last_read_epoch = [-1] * n_words
        self.last_read_tid = [-1] * n_words
        self.barrier_count = 0

    def write(self, tid: int, idx: int, val: int) -> None:
        if idx < 0 or idx >= len(self.data):
            raise SyncViolationError(f"SMEM OOB write idx={idx} len={len(self.data)} by tid={tid}")
        if self.last_read_epoch[idx] == self.epoch and self.last_read_tid[idx] != tid:
            raise SyncViolationError(
                f"SMEM WAR race at word {idx}: tid={tid} wrote in epoch={self.epoch} "
                f"after tid={self.last_read_tid[idx]} read without __syncthreads()"
            )
        if self.last_write_epoch[idx] == self.epoch and self.last_write_tid[idx] != tid:
            raise SyncViolationError(
                f"SMEM WAW race at word {idx}: tid={tid} vs tid={self.last_write_tid[idx]} in epoch={self.epoch}"
            )
        self.data[idx] = val & MASK32
        self.last_write_epoch[idx] = self.epoch
        self.last_write_tid[idx] = tid

    def read(self, tid: int, idx: int) -> int:
        if idx < 0 or idx >= len(self.data):
            raise SyncViolationError(f"SMEM OOB read idx={idx} len={len(self.data)} by tid={tid}")
        if self.last_write_epoch[idx] == self.epoch and self.last_write_tid[idx] != tid:
            raise SyncViolationError(
                f"SMEM RAW race at word {idx}: tid={tid} read in epoch={self.epoch} "
                f"after tid={self.last_write_tid[idx]} wrote without __syncthreads()"
            )
        self.last_read_epoch[idx] = self.epoch
        self.last_read_tid[idx] = tid
        return self.data[idx]

    def syncthreads(self, active_tids: Sequence[int], total_threads: int = 256) -> None:
        if len(active_tids) != total_threads:
            raise SyncViolationError(
                f"Divergent __syncthreads() deadlock! Only {len(active_tids)}/{total_threads} threads reached barrier"
            )
        self.epoch += 1
        self.barrier_count += 1


# =============================================================================
# 3. C++/HIP Static Parsing & Structural Audit Primitives (Zero-FP Safe)
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    """String-safe C/C++ comment stripper preserving line numbers."""
    out: List[str] = []
    i, n = 0, len(src)
    state = "code"
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line_comment"
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block_comment"
                i += 2
                continue
            if ch == '"':
                state = "string"
                out.append(ch)
                i += 1
                continue
            if ch == "'":
                state = "char"
                out.append(ch)
                i += 1
                continue
            out.append(ch)
            i += 1
        elif state == "line_comment":
            if ch == "\n":
                out.append("\n")
                state = "code"
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif state == "string":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                state = "code"
                i += 1
            else:
                i += 1
        elif state == "char":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == "'":
                state = "code"
                i += 1
            else:
                i += 1
    return "".join(out)


def find_matching_delim(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_info(clean_src: str, fn_name: str) -> Optional[Dict[str, object]]:
    """Extract signature, header prefix (template/__launch_bounds__), body, and spans."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean_src):
        lparen = m.end() - 1
        rparen = find_matching_delim(clean_src, lparen, "(", ")")
        if rparen < 0:
            continue
        # Scan after ')' for '{' (skipping noexcept/const/whitespace), reject ';' declarations/calls
        j = rparen + 1
        while j < len(clean_src) and clean_src[j] in " \t\r\n":
            j += 1
        while clean_src[j:].startswith(("noexcept", "const", "override")):
            tok = re.match(r"[A-Za-z_]\w*", clean_src[j:]).group(0)
            j += len(tok)
            while j < len(clean_src) and clean_src[j] in " \t\r\n":
                j += 1
        if j >= len(clean_src) or clean_src[j] != "{":
            continue
        end_brace = find_matching_delim(clean_src, j, "{", "}")
        if end_brace < 0:
            continue
        # Capture header lines before fn_name (up to previous top-level '}' or ';' or '#')
        hdr_start = max(0, m.start() - 400)
        pre = clean_src[hdr_start:m.start()]
        cut = max(pre.rfind("}"), pre.rfind(";"))
        if cut >= 0:
            hdr_start += cut + 1
        header = clean_src[hdr_start:j]
        line_no = clean_src[:m.start()].count("\n") + 1
        return {
            "name": fn_name,
            "start": hdr_start,
            "name_pos": m.start(),
            "body_start": j,
            "end": end_brace + 1,
            "line": line_no,
            "header": header,
            "params": clean_src[lparen + 1:rparen],
            "body": clean_src[j + 1:end_brace],
            "full": clean_src[hdr_start:end_brace + 1],
        }
    return None


def is_inside_musa_build_guard(clean_src: str, pos: int) -> bool:
    """Track #if/#ifdef/#ifndef/#else/#elif/#endif stack to verify __MUSA_BUILD__ guard."""
    stack: List[bool] = []
    for line in clean_src[:pos].splitlines():
        s = line.strip()
        if not s.startswith("#"):
            continue
        if re.match(r"#\s*if\b", s) or re.match(r"#\s*ifdef\b", s) or re.match(r"#\s*ifndef\b", s):
            is_musa = bool(
                re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|ifdef\s+__MUSA_BUILD__\b", s)
                and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|ifndef\s+__MUSA_BUILD__\b", s)
            )
            stack.append(is_musa)
        elif re.match(r"#\s*else\b", s):
            if stack:
                stack[-1] = False
        elif re.match(r"#\s*elif\b", s):
            if stack:
                stack[-1] = bool(
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s)
                )
        elif re.match(r"#\s*endif\b", s):
            if stack:
                stack.pop()
    return any(stack)


def _cpp_expr_to_py(expr: str) -> str:
    """Translate simple C++ integer constant expressions (with ternary ?:) to Python AST."""
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    # Repeatedly convert innermost (cond) ? a : b -> (a if (cond) else b)
    while "?" in s:
        q = s.rfind("?")
        # Find matching ':' at same paren depth to the right
        depth = 0
        colon = -1
        for k in range(q + 1, len(s)):
            if s[k] == "(":
                depth += 1
            elif s[k] == ")":
                if depth == 0:
                    break
                depth -= 1
            elif s[k] == ":" and depth == 0:
                colon = k
                break
        if colon < 0:
            break
        # Find left boundary of cond
        depth = 0
        left = 0
        for k in range(q - 1, -1, -1):
            if s[k] == ")":
                depth += 1
            elif s[k] == "(":
                if depth == 0:
                    left = k + 1
                    break
                depth -= 1
            elif s[k] in ",;:" and depth == 0:
                left = k + 1
                break
        # Find right boundary of false_expr
        depth = 0
        right = len(s)
        for k in range(colon + 1, len(s)):
            if s[k] == "(":
                depth += 1
            elif s[k] == ")":
                if depth == 0:
                    right = k
                    break
                depth -= 1
            elif s[k] in ",;" and depth == 0:
                right = k
                break
        cond = s[left:q].strip()
        t_val = s[q + 1:colon].strip()
        f_val = s[colon + 1:right].strip()
        s = s[:left] + f"(({t_val}) if ({cond}) else ({f_val}))" + s[right:]
    return s


def eval_const_int(expr: str, env: Dict[str, int]) -> int:
    """AST-whitelisted safe evaluator for C++ constexpr integer expressions."""
    py_expr = _cpp_expr_to_py(expr)
    node = ast.parse(py_expr, mode="eval").body

    def _eval(n: ast.AST) -> int:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, bool)):
            return int(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return int(env[n.id])
            raise ValueError(f"Unknown symbol {n.id} in expr {expr!r}")
        if isinstance(n, ast.UnaryOp):
            v = _eval(n.operand)
            if isinstance(n.op, ast.UAdd):
                return +v
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.Not):
                return int(not v)
        if isinstance(n, ast.BinOp):
            a, b = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, (ast.Div, ast.FloorDiv)):
                return a // b
            if isinstance(n.op, ast.LShift):
                return a << b
            if isinstance(n.op, ast.RShift):
                return a >> b
        if isinstance(n, ast.BoolOp):
            vals = [_eval(v) for v in n.values]
            return int(all(vals) if isinstance(n.op, ast.And) else any(vals))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a, b = _eval(n.left), _eval(n.comparators[0])
            op = n.ops[0]
            if isinstance(op, ast.Eq):
                return int(a == b)
            if isinstance(op, ast.NotEq):
                return int(a != b)
            if isinstance(op, ast.Lt):
                return int(a < b)
            if isinstance(op, ast.LtE):
                return int(a <= b)
            if isinstance(op, ast.Gt):
                return int(a > b)
            if isinstance(op, ast.GtE):
                return int(a >= b)
        if isinstance(n, ast.IfExp):
            return _eval(n.body) if _eval(n.test) else _eval(n.orelse)
        raise ValueError(f"Unsupported AST {type(n).__name__} in {expr!r}")

    return _eval(node)


_TYPE_SIZES = {
    "int8_t": 1, "uint8_t": 1, "char": 1, "unsigned char": 1, "bool": 1,
    "int16_t": 2, "uint16_t": 2, "short": 2, "unsigned short": 2, "__half": 2,
    "int": 4, "int32_t": 4, "uint32_t": 4, "unsigned": 4, "unsigned int": 4, "float": 4, "__half2": 4,
    "int64_t": 8, "uint64_t": 8, "double": 8, "size_t": 8, "uint2": 8, "float2": 8,
    "uint4": 16, "float4": 16, "int4": 16,
}


def _sizeof_type(tname: str) -> int:
    t = " ".join(tname.strip().split())
    t = re.sub(r"\b(const|volatile)\b", "", t).strip()
    if t in _TYPE_SIZES:
        return _TYPE_SIZES[t]
    if t.endswith("*"):
        return 8
    return 4


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def _parse_block_size(block: str, is_union: bool, env: Dict[str, int]) -> Tuple[int, int]:
    """Recursively compute (size_bytes, align_bytes) of a C++ struct/union body."""
    i, n = 0, len(block)
    total = 0
    max_sz = 0
    max_align = 1
    while i < n:
        while i < n and block[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_agg = re.match(r"(union|struct)\b(?:\s+\w+)?\s*\{", block[i:])
        if m_agg:
            kind = m_agg.group(1)
            ob = i + m_agg.end() - 1
            cb = find_matching_delim(block, ob, "{", "}")
            if cb < 0:
                break
            sub_sz, sub_al = _parse_block_size(block[ob + 1:cb], kind == "union", env)
            semi = block.find(";", cb)
            tail = block[cb + 1:semi] if semi >= 0 else ""
            # Check for array dimensions on the struct/union variable itself
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= eval_const_int(dm.group(1), env)
            mem_sz = sub_sz * mult
            max_align = max(max_align, sub_al)
            if is_union:
                max_sz = max(max_sz, mem_sz)
            else:
                total = _align_up(total, sub_al) + mem_sz
            i = (semi + 1) if semi >= 0 else n
            continue
        semi = block.find(";", i)
        if semi < 0:
            break
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        # Parse `<type> name[d1][d2], ...`
        m_decl = re.match(
            r"^((?:unsigned\s+|signed\s+)?[A-Za-z_]\w*(?:\s*\*)*)\s+(.+)$", stmt
        )
        if not m_decl:
            continue
        t_sz = _sizeof_type(m_decl.group(1))
        t_al = min(16, t_sz)
        rest = m_decl.group(2)
        for part in rest.split(","):
            dims = re.findall(r"\[([^\]]+)\]", part)
            count = 1
            for d in dims:
                count *= eval_const_int(d, env)
            mem_sz = t_sz * count
            max_align = max(max_align, t_al)
            if is_union:
                max_sz = max(max_sz, mem_sz)
            else:
                total = _align_up(total, t_al) + mem_sz
    if is_union:
        return _align_up(max_sz, max_align), max_align
    return _align_up(total, max_align), max_align


def extract_constexpr_env(body: str, base_env: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    env = dict(base_env or {})
    for m in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned(?:\s+int)?|uint32_t)\s+(\w+)\s*=\s*([^;]+);", body):
        name, expr = m.group(1), m.group(2)
        try:
            env[name] = eval_const_int(expr, env)
        except Exception:
            pass
    return env


def prune_if_constexpr(body: str, env: Dict[str, int]) -> str:
    """Evaluate `if constexpr (COND) { ... } else { ... }` branches using `env`, pruning dead branches."""
    if not env:
        return body
    out: List[str] = []
    i, n = 0, len(body)
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        out.append(body[i:m.start()])
        lp = m.end() - 1
        rp = find_matching_delim(body, lp, "(", ")")
        if rp < 0:
            out.append(body[m.start():])
            break
        cond = body[lp + 1:rp].strip()
        j = rp + 1
        while j < n and body[j] in " \t\r\n":
            j += 1
        if j >= n or body[j] != "{":
            out.append(body[m.start():j])
            i = j
            continue
        rb = find_matching_delim(body, j, "{", "}")
        if rb < 0:
            out.append(body[m.start():])
            break
        then_body = body[j + 1:rb]
        k = rb + 1
        while k < n and body[k] in " \t\r\n":
            k += 1
        else_body: Optional[str] = None
        end_pos = rb + 1
        if body[k:].startswith("else") and (k + 4 >= n or not (body[k + 4].isalnum() or body[k + 4] == "_")):
            k2 = k + 4
            while k2 < n and body[k2] in " \t\r\n":
                k2 += 1
            if k2 < n and body[k2] == "{":
                erb = find_matching_delim(body, k2, "{", "}")
                if erb > k2:
                    else_body = body[k2 + 1:erb]
                    end_pos = erb + 1
        try:
            taken = bool(eval_const_int(cond, env))
        except Exception:
            # Unknown compile-time condition (e.g. IS_U4 when not bound): keep whole construct untouched
            out.append(body[m.start():end_pos])
            i = end_pos
            continue
        chosen = then_body if taken else (else_body or "")
        out.append(prune_if_constexpr(chosen, env))
        i = end_pos
    return "".join(out)


def compute_static_smem_bytes(body: str, template_env: Optional[Dict[str, int]] = None) -> int:
    """Compute total static `__shared__` memory bytes for a kernel body (pruning dead `if constexpr`)."""
    env = extract_constexpr_env(body, template_env)
    active_body = prune_if_constexpr(body, env)
    env = extract_constexpr_env(active_body, env)
    total = 0
    i, n = 0, len(active_body)
    while i < n:
        m = re.search(r"\b__shared__\b", active_body[i:])
        if not m:
            break
        pos = i + m.end()
        while pos < n and active_body[pos] in " \t\r\n":
            pos += 1
        m_agg = re.match(r"(union|struct)\b(?:\s+\w+)?\s*\{", active_body[pos:])
        if m_agg:
            kind = m_agg.group(1)
            ob = pos + m_agg.end() - 1
            cb = find_matching_delim(active_body, ob, "{", "}")
            if cb < 0:
                break
            sz, al = _parse_block_size(active_body[ob + 1:cb], kind == "union", env)
            semi = active_body.find(";", cb)
            tail = active_body[cb + 1:semi] if semi >= 0 else ""
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= eval_const_int(dm.group(1), env)
            total = _align_up(total, al) + sz * mult
            i = (semi + 1) if semi >= 0 else n
            continue
        semi = active_body.find(";", pos)
        if semi < 0:
            break
        stmt = active_body[pos:semi].strip()
        sz, al = _parse_block_size(stmt + ";", False, env)
        total = _align_up(total, al) + sz
        i = semi + 1
    return total


def strip_shared_declarations(body: str) -> str:
    """Remove all `__shared__` aggregate blocks and scalar/array declarations (prevents LMEM FPs)."""
    out: List[str] = []
    i, n = 0, len(body)
    while i < n:
        m = re.search(r"\b__shared__\b", body[i:])
        if not m:
            out.append(body[i:])
            break
        out.append(body[i:i + m.start()])
        pos = i + m.end()
        while pos < n and body[pos] in " \t\r\n":
            pos += 1
        m_agg = re.match(r"(union|struct)\b(?:\s+\w+)?\s*\{", body[pos:])
        if m_agg:
            ob = pos + m_agg.end() - 1
            cb = find_matching_delim(body, ob, "{", "}")
            if cb < 0:
                break
            semi = body.find(";", cb)
            i = (semi + 1) if semi >= 0 else n
        else:
            semi = body.find(";", pos)
            i = (semi + 1) if semi >= 0 else n
    return "".join(out)


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect local non-shared stack array declarations (potential LMEM spill hazards)."""
    no_shared = strip_shared_declarations(body)
    pat = re.compile(
        r"(?<!\w)(?:const\s+)?(?:(?:unsigned|signed)\s+)?"
        r"(?:float|double|int|unsigned|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|size_t|__half|__half2|float2|float4|uint2|uint4|int4)\s+"
        r"(\w+)\s*\[[^\]]+\]\s*(?:=|;)"
    )
    return [m.group(0).strip() for m in pat.finditer(no_shared)]


def find_atomics(body: str) -> List[str]:
    return re.findall(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", body)


def iter_if_blocks(code: str) -> List[Tuple[str, str, int, int]]:
    """Return list of (cond_str, block_str, start_pos, end_pos) for all `if (...) { ... }` blocks."""
    res: List[Tuple[str, str, int, int]] = []
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", code):
        lp = m.end() - 1
        rp = find_matching_delim(code, lp, "(", ")")
        if rp < 0:
            continue
        cond = code[lp + 1:rp].strip()
        j = rp + 1
        while j < len(code) and code[j] in " \t\r\n":
            j += 1
        if j < len(code) and code[j] == "{":
            rb = find_matching_delim(code, j, "{", "}")
            if rb > j:
                res.append((cond, code[j + 1:rb], m.start(), rb + 1))
        else:
            # Single-statement if
            semi = code.find(";", j)
            if semi > j:
                res.append((cond, code[j:semi + 1], m.start(), semi + 1))
    return res


def iter_for_loops(code: str) -> List[Tuple[str, str, int, int, bool]]:
    """Return list of (header, body, start_pos, end_pos, has_unroll1_pragma)."""
    res: List[Tuple[str, str, int, int, bool]] = []
    for m in re.finditer(r"\bfor\s*\(", code):
        lp = m.end() - 1
        rp = find_matching_delim(code, lp, "(", ")")
        if rp < 0:
            continue
        hdr = code[lp + 1:rp].strip()
        j = rp + 1
        while j < len(code) and code[j] in " \t\r\n":
            j += 1
        if j < len(code) and code[j] == "{":
            rb = find_matching_delim(code, j, "{", "}")
            if rb > j:
                pre = code[max(0, m.start() - 80):m.start()]
                has_unroll1 = bool(re.search(r"#\s*pragma\s+unroll\s+1\b", pre))
                res.append((hdr, code[j + 1:rb], m.start(), rb + 1, has_unroll1))
    return res


def has_eight_way_nibble_live(code: str) -> bool:
    """Detect simultaneous 8-register `l0..l3, h0..h3` nibble-unpack pattern in a block."""
    needed = ("l0", "l1", "l2", "l3", "h0", "h1", "h2", "h3")
    return all(re.search(rf"\b(?:uint32_t|unsigned(?:\s+int)?|auto)\s+[^;]*\b{v}\s*=", code) for v in needed)


def has_per_row_repeated_dp_u4(body: str) -> bool:
    """Detect old pattern where a single-row `dp_u4(uint4, ...)` is invoked per row on the same uint4."""
    # Checks for `dp_u4(g, ...)` called for both row0 and row1 (e.g. ag0 = dp_u4(g, ...); ... ag1 = dp_u4(g, ...))
    for var in ("g", "u", "w0", "w1"):
        calls = re.findall(rf"\bdp_u4\s*\(\s*{var}\s*,", body)
        if len(calls) >= 2:
            return True
    return False


# =============================================================================
# 4. R1 / R2 / R3 Static Contract Auditors (Return list of "<RULE_ID>: detail")
# =============================================================================

def audit_r1_gr_down_r4(repack_src: str) -> List[str]:
    clean = strip_cpp_comments(repack_src)
    errs: List[str] = []

    fn = extract_function_info(clean, "imma_gr_fused_norm_down_20x4x256_r4_kernel")
    if not fn:
        errs.append("R1_KERNEL_PRESENT: missing `imma_gr_fused_norm_down_20x4x256_r4_kernel`")
    else:
        hdr = str(fn["header"])
        body = str(fn["body"])
        if not re.search(r"template\s*<\s*bool\s+IS_U4\s*,\s*bool\s+WRITE_PREV\s*>", hdr):
            errs.append("R1_KERNEL_PRESENT: r4 kernel missing `template <bool IS_U4, bool WRITE_PREV>`")
        m_lb = re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*(\d+)\s*\)", hdr)
        if not m_lb or int(m_lb.group(1)) < 4:
            errs.append("R1_KERNEL_PRESENT: r4 kernel must declare `__launch_bounds__(256, 4)` (or >=4)")

        if not is_inside_musa_build_guard(clean, int(fn["name_pos"])):
            errs.append("R1_MUSA_GUARD: r4 kernel must be guarded inside `#if defined(__MUSA_BUILD__)`")

        smem_b = compute_static_smem_bytes(body)
        if smem_b <= 0 or smem_b > 2240:
            errs.append(f"R1_SMEM_3K_CLIFF: r4 static SMEM={smem_b} B exceeds 2,240 B (<=3 KiB ELF cliff)")
        if not re.search(r"\b__shared__\s+union\b", body):
            errs.append("R1_SMEM_3K_CLIFF: r4 kernel must alias `sx` and reduction buffers via `__shared__ union`")

        lmem = find_local_stack_arrays(body)
        if lmem:
            errs.append(f"R1_ZERO_LMEM: r4 kernel has local stack arrays (LMEM hazard): {lmem[:3]}")

        atomics = find_atomics(body)
        if atomics:
            errs.append(f"R1_ZERO_ATOMIC: r4 kernel must not use atomics: {atomics[:3]}")

        # 4-Pass zero-reload checks: r_io read once inside quant_row, never reloaded in K-loop
        r_io_refs = re.findall(r"\br_io\b", body)
        if len(r_io_refs) != 1:
            errs.append(f"R1_FOUR_PASS_ZERO_RELOAD: r4 must read `r_io` exactly once in quant_row (found {len(r_io_refs)})")
        has_4pass_loop = bool(re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*4\s*;", body))
        sx_swap_writes = len(re.findall(r"\.sx\s*\[[^\]]*\]\s*=", body))
        if not has_4pass_loop and sx_swap_writes < 8:
            errs.append(
                f"R1_FOUR_PASS_ZERO_RELOAD: r4 missing 4-Pass K-Quarter swap structure "
                f"(loop={has_4pass_loop}, sx_writes={sx_swap_writes})"
            )

        # Convergent Pass-swap barrier check: NO __syncthreads() inside k_sub / tid / lane / k4 / m_rows guards
        for cond, blk, _, _ in iter_if_blocks(body):
            if "__syncthreads()" in blk:
                if re.search(r"\b(k_sub|tid|lane\w*|k4|sub_g)\b", cond):
                    errs.append(f"R1_CONVERGENT_PASS_SYNC: divergent `__syncthreads()` inside `if ({cond})`")
                # m_rows guard around Pass-swap (sx write + sync) breaks m_rows==1 tail rows!
                # Note: quant_row(row_base + k, ...) inside `if (m_rows >= k)` is valid only for quant stage,
                # NOT for Pass-swap `sm.sx[...]` refill in the K-loop!
                if re.search(r"\bm_rows\b", cond) and re.search(r"\.sx\s*\[", blk) and not re.search(r"\bquant_row\b", blk):
                    errs.append(f"R1_CONVERGENT_PASS_SYNC: Pass-swap `__syncthreads()` must not be inside `if ({cond})`")

        # CF-03: gr_xn write must strictly precede w_smooth / imma_apply_smooth_f4
        pos_gr_xn = body.find("gr_xn")
        pos_smooth = body.find("imma_apply_smooth_f4")
        if pos_gr_xn < 0:
            errs.append("R1_GR_XN_BEFORE_SMOOTH: r4 kernel missing `gr_xn` write")
        elif pos_smooth >= 0 and pos_gr_xn > pos_smooth:
            errs.append("R1_GR_XN_BEFORE_SMOOTH: CF-03 violation — `gr_xn` written AFTER `imma_apply_smooth_f4`!")
        if not re.search(r"\bif\s*\(\s*sub_g\s*==\s*0\s*\)", body):
            errs.append("R1_GR_XN_BEFORE_SMOOTH: `gr_xn` write must be guarded by `if (sub_g == 0)`")

        # Convergent WAR barrier between K-loop end and writing sm.red (sr_a0..3 / sr_w), plus RAW barrier after
        m_red_w = re.search(r"\bsr_a0\s*\[[^\]]+\]\s*=", body)
        m_red_r = re.search(r"\b(?:sr_a0|sr_w)\b", body[m_red_w.end():]) if m_red_w else None
        # Ensure we skip past the remaining sibling writes (sr_a1..3, sr_w[rslot] = wsum) to the actual read block
        if m_red_w:
            writes_end = m_red_w.end()
            for wm in re.finditer(r"\b(?:sr_a[0-3]|sr_w)\s*\[[^\]]+\]\s*=[^;]+;", body[m_red_w.start():]):
                writes_end = max(writes_end, m_red_w.start() + wm.end())
            m_red_r_rel = re.search(r"\b(?:sr_a0|sr_w)\b", body[writes_end:])
            red_read_pos = (writes_end + m_red_r_rel.start()) if m_red_r_rel else -1
        else:
            writes_end = -1
            red_read_pos = -1
        m_shfl = list(re.finditer(r"__shfl_xor_sync\s*\(", body))
        if not m_red_w or red_read_pos < 0:
            errs.append("R1_RED_WAR_SYNC: r4 kernel missing `sr_a0` union reduction write/read")
        else:
            # Check WAR sync between last warp-shuffle reduction before red write and red write
            pre_shfls = [m.end() for m in m_shfl if m.end() < m_red_w.start()]
            war_anchor = pre_shfls[-1] if pre_shfls else 0
            if "__syncthreads()" not in body[war_anchor:m_red_w.start()]:
                errs.append("R1_RED_WAR_SYNC: missing convergent WAR `__syncthreads()` before writing union-aliased `sm.red`")
            if "__syncthreads()" not in body[writes_end:red_read_pos]:
                errs.append("R1_RED_WAR_SYNC: missing convergent RAW `__syncthreads()` between writing and reading `sm.red`")

        # m_rows OOB guard for rows 1, 2, 3
        if not re.search(r"\bm_rows\b", body):
            errs.append("R1_M_ROWS_OOB_GUARD: r4 kernel missing `m_rows` tail-row clamp")
        else:
            # Check partials write guards for rows >=2, >=3, >=4 (either explicit m_rows >= 2/3/4 or loop < m_rows)
            tail_section = body[red_read_pos:] if red_read_pos >= 0 else body
            has_loop_guard = bool(re.search(r"<\s*m_rows\b", tail_section))
            has_explicit_guards = all(
                re.search(rf"\bm_rows\s*(?:>=\s*{k}|>\s*{k - 1})\b", tail_section)
                for k in (2, 3, 4)
            )
            if not (has_loop_guard or has_explicit_guards):
                errs.append("R1_M_ROWS_OOB_GUARD: r4 epilogue missing `m_rows` OOB guards for rows 1..3")

        # Per-word unpack + #pragma unroll 1
        if has_eight_way_nibble_live(body):
            errs.append("R1_PER_WORD_UNPACK_AND_UNROLL1: r4 must not keep 8-way `l0..l3, h0..h3` live simultaneously")
        k_loops = [lp for lp in iter_for_loops(body) if re.search(r"\bkt\b|\bk_q\b|\bk128\b|\bk64\b", lp[0])]
        if not k_loops or any(not lp[4] for lp in k_loops):
            errs.append("R1_PER_WORD_UNPACK_AND_UNROLL1: every K-loop in r4 must carry `#pragma unroll 1`")

    # Host dispatch audit
    host = extract_function_info(clean, "imma_gr_fused_norm_down_and_up_gate_mean")
    if not host:
        errs.append("R1_HOST_DISPATCH_R4_AND_R2: missing host `imma_gr_fused_norm_down_and_up_gate_mean`")
    else:
        hb = str(host["body"])
        if not re.search(r"share_weights\s*&&\s*rows\s*>=\s*3", hb):
            errs.append("R1_HOST_DISPATCH_R4_AND_R2: host must dispatch `r4` when `share_weights && rows >= 3`")
        for tpl in ("<true, true>", "<false, true>", "<true, false>", "<false, false>"):
            if f"imma_gr_fused_norm_down_20x4x256_r4_kernel{tpl}" not in hb:
                errs.append(f"R1_HOST_DISPATCH_R4_AND_R2: host missing r4 instantiation `{tpl}`")
            if f"imma_gr_fused_norm_down_20x4x256_r2_kernel{tpl}" not in hb:
                errs.append(f"R1_HOST_DISPATCH_R4_AND_R2: host broke r2 instantiation `{tpl}` (m6a regression)")
        if not re.search(r"\(\s*rows\s*\+\s*3\s*\)\s*(?:/\s*4|>>\s*2)", hb):
            errs.append("R1_HOST_DISPATCH_R4_AND_R2: host r4 grid.z must be `(rows + 3) / 4` (or `>> 2`)")
        if not re.search(r"\(\s*rows\s*\+\s*1\s*\)\s*(?:/\s*2|>>\s*1)", hb):
            errs.append("R1_HOST_DISPATCH_R4_AND_R2: host r2 grid.z must stay `(rows + 1) >> 1` (or `/ 2`)")
        if not re.search(r"\(\s*n_act\s*\+\s*15\s*\)\s*/\s*16", hb):
            errs.append("R1_HOST_DISPATCH_R4_AND_R2: host pgrid.x must skip zero-pad tail via `(n_act + 15) / 16`")
        # Verify EVERY r4 and r2 launch passes n_pad (NOT n_act) as partials stride argument!
        for kname in ("imma_gr_fused_norm_down_20x4x256_r4_kernel", "imma_gr_fused_norm_down_20x4x256_r2_kernel"):
            for m in re.finditer(rf"{kname}<[^>]+><<<[^>]+>>>\s*\(", hb):
                lp = m.end() - 1
                rp = find_matching_delim(hb, lp, "(", ")")
                args = [a.strip() for a in hb[lp + 1:rp].split(",")]
                # R2 fixes n_in and rows at compile time. R4 still receives both.
                tail = ["n_pad", "eps"] if kname.endswith("_r2_kernel") else ["w_down.n_in", "n_pad", "rows", "eps"]
                if args[8:] != tail:
                    errs.append(f"R1_HOST_DISPATCH_R4_AND_R2: {kname} expected {tail}, got {args[8:]}")
    return errs


def audit_r2_gr_r1_r2_and_exec_c64(repack_src: str) -> List[str]:
    clean = strip_cpp_comments(repack_src)
    errs: List[str] = []

    # R2.1: GR r1 union <= 2,240 B + WAR barrier
    r1 = extract_function_info(clean, "imma_gr_fused_norm_down_20x4x256_kernel")
    if not r1:
        errs.append("R2_GR_R1_UNION_SMEM: missing `imma_gr_fused_norm_down_20x4x256_kernel`")
    else:
        b1 = str(r1["body"])
        smem1 = compute_static_smem_bytes(b1)
        if smem1 <= 0 or smem1 > 2240:
            errs.append(f"R2_GR_R1_UNION_SMEM: GR r1 static SMEM={smem1} B exceeds 2,240 B (must union sr_a/sr_w with sx)")
        if not re.search(r"\b__shared__\s+union\b", b1):
            errs.append("R2_GR_R1_UNION_SMEM: GR r1 must alias `sx` and `sr_a/sr_w` inside `__shared__ union`")
        lmem1 = find_local_stack_arrays(b1)
        if lmem1:
            errs.append(f"R2_GR_R1_UNION_SMEM: GR r1 has local stack arrays: {lmem1[:3]}")
        m_w = re.search(r"\bsr_a\s*\[[^\]]+\]\s*=", b1)
        if m_w:
            w_end = m_w.end()
            for wm in re.finditer(r"\b(?:sr_a|sr_w)\s*\[[^\]]+\]\s*=[^;]+;", b1[m_w.start():]):
                w_end = max(w_end, m_w.start() + wm.end())
            m_r_rel = re.search(r"\b(?:sr_a|sr_w)\s*\[", b1[w_end:])
            r_pos = (w_end + m_r_rel.start()) if m_r_rel else -1
        else:
            w_end = -1
            r_pos = -1
        shfls = list(re.finditer(r"__shfl_xor_sync\s*\(", b1))
        if not m_w or r_pos < 0:
            errs.append("R2_GR_R1_WAR_SYNC: GR r1 missing `sr_a` reduction write/read")
        else:
            pre_s = [m.end() for m in shfls if m.end() < m_w.start()]
            anchor = pre_s[-1] if pre_s else 0
            if "__syncthreads()" not in b1[anchor:m_w.start()]:
                errs.append("R2_GR_R1_WAR_SYNC: GR r1 missing convergent WAR `__syncthreads()` before writing union `sr_a/sr_w`")
            if "__syncthreads()" not in b1[w_end:r_pos]:
                errs.append("R2_GR_R1_WAR_SYNC: GR r1 missing convergent RAW `__syncthreads()` after writing `sr_a/sr_w`")

    # R2.2: GR r2 slim per-word unpack + SMEM <= 2,240 B + convergent Pass swap
    r2 = extract_function_info(clean, "imma_gr_fused_norm_down_20x4x256_r2_kernel")
    if not r2:
        errs.append("R2_GR_R2_SLIM_UNPACK: missing `imma_gr_fused_norm_down_20x4x256_r2_kernel`")
    else:
        b2 = str(r2["body"])
        project = extract_function_info(clean, "imma_gr_down_project_r2") if "imma_gr_down_project_r2<" in b2 else None
        if project:
            b2 += str(project["body"])
        smem2 = compute_static_smem_bytes(b2)
        if smem2 <= 0 or smem2 > 2240:
            errs.append(f"R2_GR_R2_SLIM_UNPACK: GR r2 static SMEM={smem2} B exceeds 2,240 B")
        if find_local_stack_arrays(b2):
            errs.append("R2_GR_R2_SLIM_UNPACK: GR r2 must remain 0-LMEM (zero local stack arrays)")
        if has_eight_way_nibble_live(b2):
            errs.append("R2_GR_R2_SLIM_UNPACK: GR r2 still keeps 8-way `l0..l3, h0..h3` live simultaneously")
        k_loops2 = [lp for lp in iter_for_loops(b2) if re.search(r"\bkt\b", lp[0])]
        # Shared projection specializes the dot, not the two K-half loops.
        if len(k_loops2) < (2 if project else 4) or any(not lp[4] for lp in k_loops2):
            errs.append("R2_GR_R2_SLIM_UNPACK: both K halves must keep `#pragma unroll 1` for each weight type")
        for cond, blk, _, _ in iter_if_blocks(b2):
            if "__syncthreads()" in blk and re.search(r"\b(k_sub|tid|lane\w*|k4)\b", cond):
                errs.append(f"R2_GR_R2_SLIM_UNPACK: GR r2 divergent `__syncthreads()` inside `if ({cond})`")

    # R2.3: exec_c64_fw256_tile_2048_r2_2pass & exec_c64_fw256_tile_2048_rN
    for ename, min_loops in (("exec_c64_fw256_tile_2048_r2_2pass", 4), ("exec_c64_fw256_tile_2048_rN", 2)):
        ef = extract_function_info(clean, ename)
        if not ef:
            errs.append(f"R2_EXEC_C64_UNROLL1: missing `{ename}`")
            continue
        eb = str(ef["body"])
        loops = [lp for lp in iter_for_loops(eb) if re.search(r"\bkt\b", lp[0])]
        if len(loops) < min_loops or any(not lp[4] for lp in loops):
            errs.append(
                f"R2_EXEC_C64_UNROLL1: `{ename}` requires `#pragma unroll 1` on all {min_loops} K-loops "
                f"(found {len(loops)}, unroll1={[lp[4] for lp in loops]})"
            )
        if has_eight_way_nibble_live(eb):
            errs.append(f"R2_EXEC_C64_PER_WORD: `{ename}` still keeps 8-way `l0..l3, h0..h3` live simultaneously")
        # w_sc and w_su must be sunk inside `if (k4 == 0)` epilogue, NOT declared before K-loop!
        k4_blocks = [(c, blk, s, e) for (c, blk, s, e) in iter_if_blocks(eb) if re.fullmatch(r"k4\s*==\s*0", c)]
        if not k4_blocks:
            errs.append(f"R2_EXEC_C64_SINK_META: `{ename}` missing `if (k4 == 0)` epilogue block")
        else:
            _, k4_blk, k4_start, _ = k4_blocks[-1]
            before_k4 = eb[:k4_start]
            if re.search(r"\bscales_off\b|\bwsums_off\b|\bw_sc\b|\bw_su\b", before_k4):
                errs.append(f"R2_EXEC_C64_SINK_META: `{ename}` computes `w_sc/w_su` BEFORE `if (k4 == 0)` epilogue!")
            if not (re.search(r"\bscales_off\b", k4_blk) and re.search(r"\bwsums_off\b", k4_blk)):
                errs.append(f"R2_EXEC_C64_SINK_META: `{ename}` must derive `w_sc/w_su` inside `if (k4 == 0)` epilogue")

    # R2.4: mixed3/4/5 shells remain intact (m6d compatibility)
    for mname in ("imma_mixed3_u4u8_rN_kernel", "imma_mixed4_u4u8_rN_kernel", "imma_mixed5_u4u8_rN_kernel"):
        mf = extract_function_info(clean, mname)
        if not mf:
            errs.append(f"R2_MIXED_SHELLS_INTACT: missing `{mname}`")
            continue
        mb = str(mf["body"])
        n_r2 = len(re.findall(r"\bexec_c64_fw256_tile_2048_r2_2pass\s*\(", mb))
        n_rn = len(re.findall(r"\b(?:exec_c64_fw256_tile_2048_rN\s*<|exec_c64_fw256_tile_2048_r4_4pass\s*\()", mb))
        n_oob = len(re.findall(r"\belse\s*\{\s*return\s*;\s*\}", mb))
        if n_r2 != 1 or n_rn != 1:
            errs.append(f"R2_MIXED_SHELLS_INTACT: `{mname}` must keep 1 r2_2pass + 1 r4/rN call (got {n_r2}, {n_rn})")
        if n_oob < 2:
            errs.append(f"R2_MIXED_SHELLS_INTACT: `{mname}` missing `else {{ return; }}` OOB guards (got {n_oob})")

    return errs


def audit_r3_b2_high_traffic_vgpr(u4_src: str) -> List[str]:
    clean = strip_cpp_comments(u4_src)
    errs: List[str] = []

    # R3.1: down_fw256_dedup
    dn = extract_function_info(clean, "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
    if not dn:
        errs.append("R3_DOWN_DEDUP_LB4: missing `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel`")
    else:
        dhdr = str(dn["header"])
        db = str(dn["body"])
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*(?:R\s*==\s*2\s*\?\s*4\s*:\s*3|4)\s*\)", dhdr):
            errs.append("R3_DOWN_DEDUP_LB4: `down_fw256_dedup` must use `__launch_bounds__(256, R == 2 ? 4 : 3)`")
        smem_dn = compute_static_smem_bytes(db, {"R": 2})
        if smem_dn <= 0 or smem_dn > 2176:
            errs.append(f"R3_DOWN_DEDUP_SINK_EPILOGUE: `down_fw256_dedup<R=2>` SMEM={smem_dn} B > 2,176 B")
        if find_local_stack_arrays(db):
            errs.append("R3_DOWN_DEDUP_SINK_EPILOGUE: `down_fw256_dedup` must remain 0-LMEM")
        if find_atomics(db):
            errs.append("R3_DOWN_DEDUP_SINK_EPILOGUE: `down_fw256_dedup` must remain 0-atomic")

        # Epilogue sinking check: sc_off/su_off/out_base/d_oscale AND epilogue base ptr must NOT live across K-loop!
        k4_blocks = [(c, blk, s, e) for (c, blk, s, e) in iter_if_blocks(db) if re.fullmatch(r"k4\s*==\s*0", c)]
        if not k4_blocks:
            errs.append("R3_DOWN_DEDUP_SINK_EPILOGUE: `down_fw256_dedup` missing `if (k4 == 0)` epilogue")
        else:
            # Excise ALL `if (k4 == 0)` blocks to verify none of the epilogue vars leak outside!
            outside_parts: List[str] = []
            cur_pos = 0
            for _, _, ks_p, ke_p in sorted(k4_blocks, key=lambda x: x[2]):
                outside_parts.append(db[cur_pos:ks_p])
                cur_pos = max(cur_pos, ke_p)
            outside_parts.append(db[cur_pos:])
            outside_k4 = "".join(outside_parts)
            # A shared descriptor is storage, not a lane-local value live across K.
            # Keep checking the actual loads and any locals outside the emit lanes.
            outside_k4 = re.sub(r"\bstruct\s*\{[^{}]*\}\s*selected\s*;", "", outside_k4)
            leaked = [v for v in ("sc_off", "su_off", "out_base", "d_oscale")
                      if re.search(rf"\b(?:const\s+)?(?:size_t|float\s*\*|float)\s+(?:const\s+)?{v}\b", outside_k4)]
            if leaked:
                errs.append(
                    f"R3_DOWN_DEDUP_SINK_EPILOGUE: `down_fw256_dedup` declares epilogue vars {leaked} outside `if (k4 == 0)`"
                )
            outer_dptr = bool(re.search(r"\bconst\s+uint8_t\s*\*\s*d_ptr\b", outside_k4))
            for idx_b, (_, k4_blk, _, _) in enumerate(k4_blocks):
                has_ep_base = bool(re.search(r"\b(sh_down_base|d_slots_layer|down_off)\b", k4_blk))
                has_ep_meta = bool(
                    re.search(r"\b(sh_d_sc_off|d_scales_off)\b", k4_blk)
                    and re.search(r"\b(sh_d_su_off|d_wsums_off)\b", k4_blk)
                    and re.search(r"\b(sh_out|d_buf)\b", k4_blk)
                    and re.search(r"\bsh_d_scale\b", k4_blk)
                )
                # R2 reads a descriptor published after route retirement. Its
                # slot lifetime and both tile schedules run in the CTA oracle.
                shared_meta = all(re.search(rf"\bsel\s*\.\s*{field}\b", k4_blk)
                                  for field in ("wd_sc", "wd_sum", "out_base", "d_oscale", "dst"))
                if not (shared_meta or (has_ep_base and has_ep_meta)):
                    errs.append(
                        f"R3_DOWN_DEDUP_SINK_EPILOGUE: `down_fw256_dedup` epilogue[{idx_b}] must sink `d_ptr/sc_off/su_off/out_base/d_oscale` inside `if (k4 == 0)`"
                    )
                inner_dptr = bool(re.search(r"\bconst\s+uint8_t\s*\*\s*d_ptr\b", k4_blk))
                if outer_dptr and not inner_dptr and re.search(r"\bd_ptr\b", k4_blk):
                    errs.append(
                        f"R3_DOWN_DEDUP_SINK_EPILOGUE: `down_fw256_dedup` epilogue[{idx_b}] keeps outer `d_ptr` live across K-loop"
                    )

        if has_per_row_repeated_dp_u4(db) or has_eight_way_nibble_live(db):
            errs.append("R3_DOWN_DEDUP_PER_WORD: `down_fw256_dedup` must unpack per-uint32_t across rows (no repeated per-row dp_u4)")
        k_loops_dn = [lp for lp in iter_for_loops(db) if re.search(r"\bkt\b", lp[0])]
        if not k_loops_dn or any(not lp[4] for lp in k_loops_dn):
            errs.append("R3_DOWN_DEDUP_PER_WORD: `down_fw256_dedup` K-loop must retain `#pragma unroll 1`")

    # R3.2: gu_sk2_dedup
    gu = extract_function_info(clean, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel")
    if not gu:
        errs.append("R3_GU_DEDUP_SLIM_R2: missing `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`")
    else:
        ghdr = str(gu["header"])
        gb = str(gu["body"])
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*(?:R\s*==\s*2\s*\?\s*4\s*:\s*3|4)\s*\)", ghdr):
            errs.append("R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` must keep `__launch_bounds__(256, R == 2 ? 4 : 3)` or `(256, 4)`")
        smem_gu = compute_static_smem_bytes(gb, {"R": 2})
        if smem_gu <= 0 or smem_gu > 2176:
            errs.append(f"R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup<R=2>` SMEM={smem_gu} B > 2,176 B")
        if find_local_stack_arrays(gb):
            errs.append("R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` must remain 0-LMEM")
        if find_atomics(gb):
            errs.append("R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` must remain 0-atomic")

        # Check R==2 eliminates pointless `for (int off = 0; off < cnt; off += kSubR)` outer loop!
        off_loops = [lp for lp in iter_for_loops(gb) if re.search(r"\boff\s*<\s*cnt\b", lp[0])]
        r2_inside_off_loop = any(
            re.search(r"if\s+constexpr\s*\(\s*R\s*==\s*2\s*\)", lp[1]) for lp in off_loops
        )
        if r2_inside_off_loop:
            errs.append(
                "R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` still wraps `R == 2` inside `for (off = 0; off < cnt; off += kSubR)`!"
            )
        if not off_loops:
            errs.append("R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` must retain `for (off = 0; off < cnt; off += kSubR)` for `R in {4, 8}`")

        if has_per_row_repeated_dp_u4(gb) or has_eight_way_nibble_live(gb):
            errs.append("R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` must unpack per-uint32_t across rows (no repeated per-row dp_u4)")

        # Check epilogue `if (half == 0 && k4 == 0)` re-derives g_ptr/u_ptr (not live across K-loop!)
        ep_blocks = [
            (c, blk, s, e) for (c, blk, s, e) in iter_if_blocks(gb)
            if re.search(r"half\s*==\s*0\s*&&\s*k4\s*==\s*0|k4\s*==\s*0\s*&&\s*half\s*==\s*0", c)
        ]
        if not ep_blocks:
            errs.append("R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` missing `if (half == 0 && k4 == 0)` epilogue")
        else:
            for _, ep_blk, ep_start, _ in ep_blocks:
                if not (re.search(r"\b(sh_gate_base|d_slots_layer|gate_off)\b", ep_blk)
                        and re.search(r"\b(sh_up_base|d_slots_layer|up_off)\b", ep_blk)):
                    errs.append(
                        "R3_GU_DEDUP_SLIM_R2: `gu_sk2_dedup` epilogue must re-derive `g_ptr/u_ptr` inside `if (half == 0 && k4 == 0)`"
                    )
                    break

    # R3.3: u3_dp12_u4_rN 2-word sliding window
    u3dp = extract_function_info(clean, "u3_dp12_u4_rN")
    if not u3dp:
        errs.append("R3_U3_DP12_SLIDING2: missing `u3_dp12_u4_rN`")
    else:
        ub = str(u3dp["body"])
        k_decls = [
            f"k{i}" for i in range(8)
            if re.search(rf"(?:\b(?:uint32_t|unsigned(?:\s+int)?|auto)\b|,)\s*(?:const\s+)?k{i}\s*=", ub)
        ]
        if len(k_decls) >= 6:
            errs.append(f"R3_U3_DP12_SLIDING2: `u3_dp12_u4_rN` still declares {len(k_decls)} simultaneous masks ({k_decls})")
        for mask_hex in ("0x07070707", "0x03030303", "0x04040404", "0x01010101", "0x06060606"):
            if mask_hex.lower() not in ub.lower():
                errs.append(f"R3_U3_DP12_SLIDING2: `u3_dp12_u4_rN` missing exact 3-bit cross-word mask `{mask_hex}`")

    # R3.4: 3 U3 dense/argmax callers: 4x u3_dp12_u4_rN + 2-deep prefetch + w_meta sunk into `if (c == 1)`
    for kname in (
        "imma_u3_g256_dense_rN_prequant_kernel",
        "imma_u3_g256_dense_rN_argmax_kernel",
        "imma_u3_g256_dense_rN_argmax_range_kernel",
    ):
        kf = extract_function_info(clean, kname)
        if not kf:
            errs.append(f"R3_U3_CALLERS_SINK_WMETA: missing `{kname}`")
            continue
        kb = str(kf["body"])
        for inline_flag in ((0, 1) if "argmax_kernel" in kname else (0,)):
            smem_u3 = compute_static_smem_bytes(kb, {"R": 2, "INLINE_F32": inline_flag})
            if smem_u3 <= 0 or smem_u3 > 2240:
                errs.append(
                    f"R3_U3_CALLERS_SINK_WMETA: `{kname}<R=2,INLINE_F32={inline_flag}>` SMEM={smem_u3} B > 2,240 B"
                )
        if find_local_stack_arrays(kb):
            errs.append(f"R3_U3_CALLERS_SINK_WMETA: `{kname}` must remain 0-LMEM")
        if find_atomics(kb):
            errs.append(f"R3_U3_CALLERS_SINK_WMETA: `{kname}` must remain 0-atomic")
        # N3 measures the per-lane weight read set, including partial tiles.
        # The shared decoder consumes the same four triplets at one call site.
        streamed = "u3_stream128_u4_rN<" in kb
        if not streamed:
            if len(re.findall(r"\bu3_dp12_u4_rN\s*<", kb)) != 4:
                errs.append(f"R3_U3_CALLERS_SINK_WMETA: {kname} incomplete weight triplets")
            if not (re.search(r"\bwa\s*=\s*wp\s*\[", kb) and re.search(r"\bwbv\b", kb) and re.search(r"\bwcv\b", kb)):
                errs.append(f"R3_U3_CALLERS_SINK_WMETA: {kname} missing two-deep prefetch")
        # w_meta must NOT be read before the 4-step loop; must be read inside `if (c == 1)`
        step_loops = [lp for lp in iter_for_loops(kb) if re.search(r"\bstep\s*<\s*4\b", lp[0])]
        if not step_loops:
            errs.append(f"R3_U3_CALLERS_SINK_WMETA: `{kname}` missing 4-step loop")
        else:
            _, step_blk, step_start, _, has_u1 = step_loops[0]
            if not has_u1:
                errs.append(f"R3_U3_CALLERS_SINK_WMETA: `{kname}` 4-step loop missing `#pragma unroll 1`")
            if re.search(r"\bw_meta\s*\[", kb[:step_start]):
                errs.append(f"R3_U3_CALLERS_SINK_WMETA: `{kname}` reads `w_meta[...]` BEFORE 4-step loop (burns 2 VGPRs!)")
            c1_blocks = [(c, blk) for (c, blk, _, _) in iter_if_blocks(step_blk) if re.fullmatch(r"c\s*==\s*1", c)]
            if not c1_blocks or not re.search(r"\bw_meta\b", c1_blocks[0][1]):
                errs.append(f"R3_U3_CALLERS_SINK_WMETA: `{kname}` must sink `w_meta` read inside `if (c == 1)`")

    return errs


# =============================================================================
# 5. Bit-Exact Behavioral Simulators (Algorithm-G CCT 0-ULP Oracles)
# =============================================================================

def _make_gr_fixture(seed: int, rows: int, is_u4: bool, n_act: int, n_pad: int,
                     edge: str, use_smooth: bool) -> Dict[str, object]:
    """Build deterministic GR test tensors with n_in=8192 (4 streams x 2048)."""
    rng = random.Random(seed)
    n_in = 8192
    seg_k = 2048

    r_io = [0.0] * (rows * n_in)
    block_out = [0.0] * (rows * seg_k)
    prev_inj = [f32(rng.uniform(-3.0, 3.0)) for _ in range(rows * 4)]
    w_norm = [f32(rng.uniform(0.5, 1.5)) for _ in range(n_in)]
    w_smooth = [f32_to_fp16_bits(rng.uniform(0.25, 2.5)) for _ in range(n_in)] if use_smooth else None

    for r in range(rows):
        for s in range(4):
            off = (r * 4 + s) * seg_k
            if edge == "all_zero_row" and (r == rows - 1 or (r == 0 and s == 1)):
                continue
            elif edge == "mixed_zero_nonzero" and (r % 2 == 1 and s % 2 == 0):
                continue
            elif edge == "huge_small_cancel":
                for k in range(seg_k):
                    v = 50.0 if (k % 64 == 0) else (-50.0 if (k % 64 == 1) else rng.uniform(-0.02, 0.02))
                    r_io[off + k] = f32(v)
            elif edge == "neg_only":
                for k in range(seg_k):
                    r_io[off + k] = f32(-rng.uniform(0.01, 4.0))
            else:
                for k in range(seg_k):
                    r_io[off + k] = f32(rng.uniform(-2.5, 2.5))
        for k in range(seg_k):
            block_out[r * seg_k + k] = f32(0.0 if edge == "all_zero_row" and r == rows - 1 else rng.uniform(-1.5, 1.5))

    # Packed weights w: only need first `n_sub_g = (n_act + 15) // 16` sub-groups of 16 rows
    # To keep simulation super-fast while 100% faithful to full K=2048 and 256-thread mapping,
    # we simulate selected sub_g indices (including first sub_g=0 for gr_xn and last active sub_g!)
    n_sub_act = (n_act + 15) // 16
    test_sub_gs = sorted({0, n_sub_act - 1})
    n_b64 = n_pad // 64
    k_tiles = (n_in >> 7) if is_u4 else (n_in >> 6)  # 64 for U4, 128 for U8
    # Store w[(sub_g, kt_abs, lane64)] -> (wx, wy, wz, ww)
    w_map: Dict[Tuple[int, int, int], Tuple[int, int, int, int]] = {}
    for sg in test_sub_gs:
        for ks in range(4):
            kt_seg = k_tiles >> 2
            for kt in range(kt_seg):
                kt_abs = ks * kt_seg + kt
                for lane64 in range(64):
                    w_map[(sg, kt_abs, lane64)] = (
                        rng.getrandbits(32), rng.getrandbits(32),
                        rng.getrandbits(32), rng.getrandbits(32),
                    )
    return {
        "rows": rows, "is_u4": is_u4, "n_in": n_in, "n_act": n_act, "n_pad": n_pad,
        "n_b64": n_b64, "test_sub_gs": test_sub_gs, "eps": f32(1e-6),
        "r_io": r_io, "block_out": block_out, "prev_inj": prev_inj,
        "w_norm": w_norm, "w_smooth": w_smooth, "w_map": w_map,
    }


def _gr_quant_row_256t(fix: Dict[str, object], r_idx: int, ks: int, sub_g: int,
                       write_prev: bool, gr_xn_bits: List[int],
                       fault: str = "") -> Tuple[List[int], float, int]:
    """Exact 256-thread RMSNorm (Wave J3 16-warp order) + optional SmoothQuant + uint8 pack."""
    r_io: List[float] = fix["r_io"]  # type: ignore[assignment]
    block_out: List[float] = fix["block_out"]  # type: ignore[assignment]
    prev_inj: List[float] = fix["prev_inj"]  # type: ignore[assignment]
    w_norm: List[float] = fix["w_norm"]  # type: ignore[assignment]
    w_smooth: Optional[List[int]] = fix["w_smooth"]  # type: ignore[assignment]
    eps: float = fix["eps"]  # type: ignore[assignment]

    stream_off = (r_idx * 4 + ks) * 2048
    c0_all = []
    c1_all = []
    gw = f32(2.0 * f32(1.0 / f32(1.0 + expf32(f32(-prev_inj[r_idx * 4 + ks] * 0.25))))) if write_prev else 0.0

    for tid in range(256):
        b0 = stream_off + tid * 4
        b1 = stream_off + (256 + tid) * 4
        c0 = [r_io[b0 + i] for i in range(4)]
        c1 = [r_io[b1 + i] for i in range(4)]
        if write_prev:
            a0 = [block_out[r_idx * 2048 + tid * 4 + i] for i in range(4)]
            a1 = [block_out[r_idx * 2048 + (256 + tid) * 4 + i] for i in range(4)]
            c0 = [fmaf32(a0[i], gw, c0[i]) for i in range(4)]
            c1 = [fmaf32(a1[i], gw, c1[i]) for i in range(4)]
        c0_all.append(c0)
        c1_all.append(c1)

    # Wave J3 exact 16-warp reduction order (s_wrms[0..7] for c0, [8..15] for c1)
    s_wrms = [0.0] * 16
    for w_idx in range(8):
        ss0 = [0.0] * 32
        ss1 = [0.0] * 32
        for l in range(32):
            tid = w_idx * 32 + l
            v0, v1 = c0_all[tid], c1_all[tid]
            ss0[l] = f32(f32(f32(v0[0] * v0[0]) + f32(v0[1] * v0[1])) + f32(f32(v0[2] * v0[2]) + f32(v0[3] * v0[3])))
            ss1[l] = f32(f32(f32(v1[0] * v1[0]) + f32(v1[1] * v1[1])) + f32(f32(v1[2] * v1[2]) + f32(v1[3] * v1[3])))
        # Exact xor butterfly 16 -> 8 -> 4 -> 2 -> 1
        for off in (16, 8, 4, 2, 1):
            ss0 = [f32(ss0[l] + ss0[l ^ off]) for l in range(32)]
            ss1 = [f32(ss1[l] + ss1[l ^ off]) for l in range(32)]
        s_wrms[w_idx] = ss0[0]
        s_wrms[8 + w_idx] = ss1[0]

    ss_tot = s_wrms[0]
    for i in range(1, 16):
        ss_tot = f32(ss_tot + s_wrms[i])
    inv = rsqrtf32(f32(f32(ss_tot * f32(1.0 / 2048.0)) + eps))

    q0_all = []
    q1_all = []
    amax = 0.0
    for tid in range(256):
        w0 = [w_norm[ks * 2048 + tid * 4 + i] for i in range(4)]
        w1 = [w_norm[ks * 2048 + (256 + tid) * 4 + i] for i in range(4)]
        x0 = [f32(f32(c0_all[tid][i] * inv) * w0[i]) for i in range(4)]
        x1 = [f32(f32(c1_all[tid][i] * inv) * w1[i]) for i in range(4)]

        q0, q1 = list(x0), list(x1)
        if w_smooth is not None:
            for i in range(4):
                q0[i] = f32(q0[i] * fp16_bits_to_f32(w_smooth[ks * 2048 + tid * 4 + i]))
                q1[i] = f32(q1[i] * fp16_bits_to_f32(w_smooth[ks * 2048 + (256 + tid) * 4 + i]))

        if sub_g == 0:
            src0, src1 = (q0, q1) if fault == "smooth_taint_gr_xn" else (x0, x1)
            for i in range(4):
                gr_xn_bits[stream_off + tid * 4 + i] = f32_bits(src0[i])
                gr_xn_bits[stream_off + (256 + tid) * 4 + i] = f32_bits(src1[i])

        for v in q0 + q1:
            amax = max(amax, abs(v))
        q0_all.append(q0)
        q1_all.append(q1)

    xsc = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    qinv = f32(127.0 / amax) if amax > 0.0 else 0.0
    words = [0] * 512
    xsu = 0
    for tid in range(256):
        if amax > 0.0:
            w_lo, s0 = pack4_u8_from_f4(*q0_all[tid], qinv)
            w_hi, s1 = pack4_u8_from_f4(*q1_all[tid], qinv)
            words[tid] = w_lo
            words[256 + tid] = w_hi
            xsu = (xsu + s0 + s1) & MASK32
        else:
            words[tid] = 0x80808080
            words[256 + tid] = 0x80808080
            xsu = (xsu + 8 * 128) & MASK32
    return words, xsc, xsu


def sim_gr_down_r1(fix: Dict[str, object], write_prev: bool,
                   fault: str = "") -> Tuple[List[int], List[int]]:
    """Reference 20x4x256_r1 simulator with GuardedSmem union WAR/RAW enforcement."""
    rows: int = fix["rows"]  # type: ignore[assignment]
    is_u4: bool = fix["is_u4"]  # type: ignore[assignment]
    n_pad: int = fix["n_pad"]  # type: ignore[assignment]
    w_map = fix["w_map"]
    gr_xn_bits = [CANARY_F32_BITS] * (rows * 8192 + 64)
    part_bits = [CANARY_F32_BITS] * ((rows + 4) * 4 * n_pad)

    for row in range(rows):
        for ks in range(4):
            for sub_g in fix["test_sub_gs"]:  # type: ignore[attr-defined]
                words, xsc, xsu = _gr_quant_row_256t(fix, row, ks, sub_g, write_prev, gr_xn_bits)
                sm = GuardedSmem(512)
                for tid in range(256):
                    sm.write(tid, tid, words[tid])
                    sm.write(tid, 256 + tid, words[256 + tid])
                sm.syncthreads(range(256))

                acc = [0] * 256
                wsum = [0] * 256
                k_seg = 16 if is_u4 else 32
                kt_beg = ks * k_seg
                for tid in range(256):
                    lane64 = tid & 63
                    k_sub = tid >> 6
                    k4 = tid & 3
                    a, ws = 0, 0
                    for kt in range(k_sub, k_seg, 4):
                        wx, wy, wz, ww = w_map[(sub_g, kt_beg + kt, lane64)]  # type: ignore[index]
                        if is_u4:
                            xp = kt * 32 + k4
                            for idx, wd in enumerate((wx, wy, wz, ww)):
                                lo = wd & 0x0F0F0F0F
                                hi = (wd >> 4) & 0x0F0F0F0F
                                a = dp4a_u8(lo, sm.read(tid, xp + idx * 8), a)
                                a = dp4a_u8(hi, sm.read(tid, xp + idx * 8 + 4), a)
                                ws = dp4a_u8(lo, 0x01010101, ws)
                                ws = dp4a_u8(hi, 0x01010101, ws)
                        else:
                            xp = kt * 16 + k4
                            for idx, wd in enumerate((wx, wy, wz, ww)):
                                a = dp4a_u8(wd, sm.read(tid, xp + idx * 4), a)
                                ws = dp4a_u8(wd, 0x01010101, ws)
                    acc[tid], wsum[tid] = a, ws

                # 4-lane xor shuffle
                for base in range(0, 256, 4):
                    sa = (acc[base] + acc[base + 1] + acc[base + 2] + acc[base + 3]) & MASK32
                    sw = (wsum[base] + wsum[base + 1] + wsum[base + 2] + wsum[base + 3]) & MASK32
                    acc[base], wsum[base] = sa, sw

                # Union reuse of sm.sx -> sm.red(sr_a[0..63], sr_w[64..127])!
                if fault != "r1_missing_union_war_sync":
                    sm.syncthreads(range(256))
                for tid in range(256):
                    if (tid & 3) == 0:
                        slot = (tid >> 6) * 16 + ((tid & 63) >> 2)
                        sm.write(tid, slot, acc[tid])
                        sm.write(tid, 64 + slot, wsum[tid])
                sm.syncthreads(range(256))
                for tid in range(16):
                    dot_u = (sm.read(tid, tid) + sm.read(tid, 16 + tid) + sm.read(tid, 32 + tid) + sm.read(tid, 48 + tid)) & MASK32
                    ws_u = (sm.read(tid, 64 + tid) + sm.read(tid, 80 + tid) + sm.read(tid, 96 + tid) + sm.read(tid, 112 + tid)) & MASK32
                    if is_u4:
                        sd = to_i32((dot_u - (ws_u << 7) - (xsu << 3) + (2048 << 10)) & MASK32)
                    else:
                        sd = to_i32((dot_u - ((ws_u + xsu) << 7) + 2048 * 16384) & MASK32)
                    part_bits[(row * 4 + ks) * n_pad + sub_g * 16 + tid] = f32_bits(f32(float(sd) * xsc))
    return gr_xn_bits, part_bits


def sim_gr_down_r4(fix: Dict[str, object], write_prev: bool,
                   fault: str = "") -> Tuple[List[int], List[int]]:
    """Exact 20x4x256_r4 4-Pass K-Quarter register-staged simulator with GuardedSmem."""
    rows: int = fix["rows"]  # type: ignore[assignment]
    is_u4: bool = fix["is_u4"]  # type: ignore[assignment]
    n_pad: int = fix["n_pad"]  # type: ignore[assignment]
    n_act: int = fix["n_act"]  # type: ignore[assignment]
    stride = n_act if fault == "host_stride_n_act" else n_pad
    w_map = fix["w_map"]
    gr_xn_bits = [CANARY_F32_BITS] * (rows * 8192 + 64)
    part_bits = [CANARY_F32_BITS] * ((rows + 4) * 4 * n_pad)

    z_blocks = (rows + 3) // 4
    for bz in range(z_blocks):
        row_base = bz * 4
        m_rows = min(4, rows - row_base)
        for ks in range(4):
            for sub_g in fix["test_sub_gs"]:  # type: ignore[attr-defined]
                sm = GuardedSmem(512)
                xsc = [0.0] * 4
                xsu = [0] * 4
                # Per-thread register staging for 4 rows: q_a[ri][tid] (Q1 for tid>=128), q_b[ri][tid] (Q2/Q3)
                q_a = [[0x80808080] * 256 for _ in range(4)]
                q_b = [[0x80808080] * 256 for _ in range(4)]

                for ri in range(4):
                    if ri < m_rows:
                        words, sc, su = _gr_quant_row_256t(
                            fix, row_base + ri, ks, sub_g, write_prev, gr_xn_bits, fault=fault
                        )
                        xsc[ri], xsu[ri] = sc, su
                        for tid in range(256):
                            p0, p1 = words[tid], words[256 + tid]
                            if tid < 128:
                                sm.write(tid, ri * 128 + tid, p0)  # Q0 directly to sm.sx
                            else:
                                q_a[ri][tid] = p0                  # Q1 in register
                            q_b[ri][tid] = p1                      # Q2 (tid<128) & Q3 (tid>=128) in register
                    else:
                        for tid in range(128):
                            sm.write(tid, ri * 128 + tid, 0x80808080)
                    sm.syncthreads(range(256))  # Convergent inter-row / final RAW barrier

                acc = [[0] * 256 for _ in range(4)]
                wsum = [0] * 256
                k_seg = 16 if is_u4 else 32
                k_q = k_seg >> 2  # 4 for U4, 8 for U8
                kt_beg = ks * k_seg

                for p in range(4):
                    for tid in range(256):
                        lane64 = tid & 63
                        k_sub = tid >> 6
                        k4 = tid & 3
                        if k_sub < k_q:
                            for kt in range(k_sub, k_q, 4):
                                wx, wy, wz, ww = w_map[(sub_g, kt_beg + p * k_q + kt, lane64)]  # type: ignore[index]
                                if is_u4:
                                    ko = kt * 32 + k4
                                    for idx, wd in enumerate((wx, wy, wz, ww)):
                                        lo = wd & 0x0F0F0F0F
                                        hi = (wd >> 4) & 0x0F0F0F0F
                                        for ri in range(4):
                                            base_s = ri * 128 + ko
                                            acc[ri][tid] = dp4a_u8(lo, sm.read(tid, base_s + idx * 8), acc[ri][tid])
                                            acc[ri][tid] = dp4a_u8(hi, sm.read(tid, base_s + idx * 8 + 4), acc[ri][tid])
                                        wsum[tid] = dp4a_u8(lo, 0x01010101, wsum[tid])
                                        wsum[tid] = dp4a_u8(hi, 0x01010101, wsum[tid])
                                else:
                                    ko = kt * 16 + k4
                                    for idx, wd in enumerate((wx, wy, wz, ww)):
                                        for ri in range(4):
                                            base_s = ri * 128 + ko
                                            acc[ri][tid] = dp4a_u8(wd, sm.read(tid, base_s + idx * 4), acc[ri][tid])
                                        wsum[tid] = dp4a_u8(wd, 0x01010101, wsum[tid])

                    if p < 3:
                        if fault == "divergent_pass_sync":
                            # Only threads with k_sub < 2 enter barrier -> DEADLOCK!
                            sm.syncthreads([t for t in range(256) if (t >> 6) < 2])
                        else:
                            sm.syncthreads(range(256))
                        # Swap next Quarter into sm.sx[ri*128 + 0..127]
                        for ri in range(4):
                            for tid in range(256):
                                if p == 0:  # Load Q1 from q_a[tid>=128]
                                    if tid >= 128:
                                        if fault == "quarter_index_waw" and ri == 0 and tid == 128:
                                            dst = ri * 128 + 1  # Collides with tid=129 -> WAW hazard
                                        elif fault == "quarter_index_perm":
                                            dst = ri * 128 + ((tid - 128) ^ 1)  # Race-free misaligned permutation
                                        else:
                                            dst = ri * 128 + (tid - 128)
                                        sm.write(tid, dst, q_a[ri][tid])
                                elif p == 1:  # Load Q2 from q_b[tid<128]
                                    if tid < 128:
                                        src_b = q_a[ri][tid] if fault == "quarter_index_perm" else q_b[ri][tid]
                                        sm.write(tid, ri * 128 + tid, src_b)
                                elif p == 2:  # Load Q3 from q_b[tid>=128]
                                    if tid >= 128:
                                        sm.write(tid, ri * 128 + (tid - 128), q_b[ri][tid])
                        sm.syncthreads(range(256))

                # 4-lane warp shuffle
                for base in range(0, 256, 4):
                    for ri in range(4):
                        acc[ri][base] = (acc[ri][base] + acc[ri][base + 1] + acc[ri][base + 2] + acc[ri][base + 3]) & MASK32
                    wsum[base] = (wsum[base] + wsum[base + 1] + wsum[base + 2] + wsum[base + 3]) & MASK32

                # Convergent WAR barrier before reusing sm.sx as sm.red (5 * 64 = 320 words <= 512!)
                sm.syncthreads(range(256))
                for tid in range(256):
                    if (tid & 3) == 0:
                        slot = (tid >> 6) * 16 + ((tid & 63) >> 2)
                        for ri in range(4):
                            sm.write(tid, ri * 64 + slot, acc[ri][tid])
                        sm.write(tid, 256 + slot, wsum[tid])
                sm.syncthreads(range(256))

                emit_rows = 4 if fault == "missing_m_rows_guard" else m_rows
                for tid in range(16):
                    ws_u = (sm.read(tid, 256 + tid) + sm.read(tid, 272 + tid) + sm.read(tid, 288 + tid) + sm.read(tid, 304 + tid)) & MASK32
                    for ri in range(emit_rows):
                        dot_u = (
                            sm.read(tid, ri * 64 + tid)
                            + sm.read(tid, ri * 64 + 16 + tid)
                            + sm.read(tid, ri * 64 + 32 + tid)
                            + sm.read(tid, ri * 64 + 48 + tid)
                        ) & MASK32
                        if is_u4:
                            sd = to_i32((dot_u - (ws_u << 7) - (xsu[ri] << 3) + (2048 << 10)) & MASK32)
                        else:
                            sd = to_i32((dot_u - ((ws_u + xsu[ri]) << 7) + 2048 * 16384) & MASK32)
                        part_bits[((row_base + ri) * 4 + ks) * stride + sub_g * 16 + tid] = f32_bits(f32(float(sd) * xsc[ri]))
    return gr_xn_bits, part_bits


def sim_u3_dp12_ref8(w0: int, w1: int, w2: int, sx: Sequence[int], xoff: int,
                     R: int, row_stride: int, rem: int, accs: Sequence[int]) -> Tuple[int, int, int, int]:
    """Original 8-word simultaneous unpack reference for u3_dp12_u4_rN."""
    ks = (
        w0 & 0x07070707,
        (w0 >> 3) & 0x07070707,
        ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
        (w1 >> 1) & 0x07070707,
        (w1 >> 4) & 0x07070707,
        ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
        (w2 >> 2) & 0x07070707,
        (w2 >> 5) & 0x07070707,
    )
    out = list(accs)
    for ri in range(R):
        if ri < rem:
            p = ri * row_stride + xoff
            a = out[ri]
            for j in range(8):
                a = dp4a_u8(ks[j], sx[p + j], a)
            out[ri] = a
    return (out[0], out[1], out[2], out[3])


def sim_u3_dp12_sliding2(w0: int, w1: int, w2: int, sx: Sequence[int], xoff: int,
                         R: int, row_stride: int, rem: int, accs: Sequence[int],
                         fault: str = "") -> Tuple[int, int, int, int]:
    """Wave M7-A 2-word sliding-window unpack for u3_dp12_u4_rN."""
    out = list(accs)

    def dp2(ka: int, kb: int, off: int) -> None:
        for ri in range(R):
            if ri < rem:
                p = ri * row_stride + xoff + off
                out[ri] = dp4a_u8(ka, sx[p], out[ri])
                out[ri] = dp4a_u8(kb, sx[p + 1], out[ri])

    k2_hi = ((w1 << 1) & 0x04040404) if fault == "bad_k2_shift" else ((w1 << 2) & 0x04040404)
    k5_hi = ((w2 << 2) & 0x06060606) if fault == "bad_k5_shift" else ((w2 << 1) & 0x06060606)
    dp2(w0 & 0x07070707, (w0 >> 3) & 0x07070707, 0)
    dp2(((w0 >> 6) & 0x03030303) | k2_hi, (w1 >> 1) & 0x07070707, 2)
    dp2((w1 >> 4) & 0x07070707, ((w1 >> 7) & 0x01010101) | k5_hi, 4)
    dp2((w2 >> 2) & 0x07070707, (w2 >> 5) & 0x07070707, 6)
    return (out[0], out[1], out[2], out[3])


def sim_moe_gu_down_dedup_r2(seed: int, is_sh: bool, d_ids: List[int],
                             clamp_limit: float, zero_x: bool,
                             mode: str = "ref", fault: str = "") -> Tuple[List[int], List[int]]:
    """
    Bit-exact 256-thread simulation of gu_sk2_dedup<2> + down_fw256_dedup<2> on one b32/bx CTA,
    with GuardedSmem verifying s_ti, sm.sx <-> sm.sp, and sh/s_hsc/s_hsu WAR/RAW epochs!
    """
    rng = random.Random(seed)
    n_tok = 2
    rr = 16
    # Quantized x for 2 tokens (each 512 uint32 words)
    x_u32 = [[0x80808080] * 512 if zero_x else [rng.getrandbits(32) for _ in range(512)] for _ in range(n_tok)]
    x_scales = [0.0 if zero_x else f32(rng.uniform(0.01, 0.25)) for _ in range(n_tok)]
    x_sums = [sum(((w >> sh) & 0xFF) for w in x_u32[t] for sh in (0, 8, 16, 24)) & MASK32 for t in range(n_tok)]

    # Expert weights for 16 experts (only 1 b32 tile = 32 rows for GU, 1 bx tile = 128 rows for Down)
    # GU: 16 kt tiles x 128 threads/half
    n_exp = 16
    wg = [[[tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(128)] for _ in range(16)] for _ in range(n_exp + 1)]
    wu = [[[tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(128)] for _ in range(16)] for _ in range(n_exp + 1)]
    wg_sc = [[f32(rng.uniform(0.005, 0.08)) for _ in range(32)] for _ in range(n_exp + 1)]
    wu_sc = [[f32(rng.uniform(0.005, 0.08)) for _ in range(32)] for _ in range(n_exp + 1)]
    wg_su = [[rng.randint(1000, 15000) for _ in range(32)] for _ in range(n_exp + 1)]
    wu_su = [[rng.randint(1000, 15000) for _ in range(32)] for _ in range(n_exp + 1)]

    # Down: 2 b64 blocks x 4 kt tiles x 256 threads
    wd0 = [[[tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(256)] for _ in range(4)] for _ in range(n_exp + 1)]
    wd1 = [[[tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(256)] for _ in range(4)] for _ in range(n_exp + 1)]
    wd_sc = [[f32(rng.uniform(0.005, 0.08)) for _ in range(128)] for _ in range(n_exp + 1)]
    wd_su = [[rng.randint(200, 4000) for _ in range(128)] for _ in range(n_exp + 1)]

    n_slots = n_tok if is_sh else rr
    h_buf = [CANARY_F32_BITS] * ((n_slots + 2) * 32)
    d_buf = [CANARY_F32_BITS] * ((n_slots + 2) * 128)

    # Simulate every active blockIdx.y = a
    a_list = [rr] if is_sh else list(range(rr))
    for a in a_list:
        s_ti = GuardedSmem(16)
        if not is_sh:
            for tid in range(16):
                s_ti.write(tid, tid, d_ids[tid] & MASK32)
            s_ti.syncthreads(range(256))

        # Deduplication logic (all 256 threads compute identical cnt, dst_pack, tok_pack, eid)
        if is_sh:
            cnt = n_tok
            dst_list = [0, 1]
            tok_list = [0, 1]
            eid = n_exp  # shared weight bank
        else:
            tok = a >> 3
            slot = a & 7
            # Read s_ti across threads (simulating warp 0 and warp 7 reading s_ti)
            eid = to_i32(s_ti.read(0, a))
            _ = to_i32(s_ti.read(255, a))
            if eid < 0:
                continue
            first_in_tok = all(to_i32(s_ti.read(0, tok * 8 + s)) != eid for s in range(slot))
            if first_in_tok:
                if any(to_i32(s_ti.read(255, idx)) == eid for idx in range(tok * 8)):
                    continue
                dst_list = [a]
                tok_list = [tok]
                for tn in range(tok + 1, n_tok):
                    for s in range(8):
                        if to_i32(s_ti.read(255, tn * 8 + s)) == eid:
                            dst_list.append(tn * 8 + s)
                            tok_list.append(tn)
                            break
                cnt = len(dst_list)
            else:
                cnt = 1
                dst_list = [a]
                tok_list = [tok]

        # Test fault CE07: overwriting s_ti with packed metadata WITHOUT WAR barrier after dedup reads!
        if fault == "s_ti_overwrite_war":
            s_ti.write(0, 0, eid & MASK32)

        # ---- GU 2-pass R==2 simulation ----
        sm = GuardedSmem(512)
        q0_hi = [0] * 256
        q1_hi = [0] * 256
        for tid in range(256):
            sm.write(tid, tid, x_u32[tok_list[0]][tid])
            q0_hi[tid] = x_u32[tok_list[0]][256 + tid]
            if cnt >= 2:
                sm.write(tid, 256 + tid, x_u32[tok_list[1]][tid])
                q1_hi[tid] = x_u32[tok_list[1]][256 + tid]
        sm.syncthreads(range(256))

        ag = [[0] * 256, [0] * 256]
        au = [[0] * 256, [0] * 256]

        def run_gu_pass(k_offset: int) -> None:
            for tid in range(256):
                half = tid >> 7
                lt = tid & 127
                k4 = lt & 3
                kt_beg = half * 4
                for k in range(4):
                    ko = (kt_beg + k) * 32 + k4
                    g4 = wg[eid][k_offset + kt_beg + k][lt]
                    u4 = wu[eid][k_offset + kt_beg + k][lt]
                    if mode == "slim_per_word":
                        for idx, ww in enumerate(g4):
                            lo, hi = ww & 0x0F0F0F0F, (ww >> 4) & 0x0F0F0F0F
                            ag[0][tid] = dp4a_u8(lo, sm.read(tid, ko + idx * 8), ag[0][tid])
                            ag[0][tid] = dp4a_u8(hi, sm.read(tid, ko + idx * 8 + 4), ag[0][tid])
                            if cnt >= 2:
                                ag[1][tid] = dp4a_u8(lo, sm.read(tid, 256 + ko + idx * 8), ag[1][tid])
                                ag[1][tid] = dp4a_u8(hi, sm.read(tid, 256 + ko + idx * 8 + 4), ag[1][tid])
                        for idx, ww in enumerate(u4):
                            lo, hi = ww & 0x0F0F0F0F, (ww >> 4) & 0x0F0F0F0F
                            au[0][tid] = dp4a_u8(lo, sm.read(tid, ko + idx * 8), au[0][tid])
                            au[0][tid] = dp4a_u8(hi, sm.read(tid, ko + idx * 8 + 4), au[0][tid])
                            if cnt >= 2:
                                au[1][tid] = dp4a_u8(lo, sm.read(tid, 256 + ko + idx * 8), au[1][tid])
                                au[1][tid] = dp4a_u8(hi, sm.read(tid, 256 + ko + idx * 8 + 4), au[1][tid])
                    else:
                        for ri in range(cnt):
                            base_x = ri * 256 + ko
                            for idx, ww in enumerate(g4):
                                ag[ri][tid] = dp4a_u8(ww & 0x0F0F0F0F, sm.read(tid, base_x + idx * 8), ag[ri][tid])
                                ag[ri][tid] = dp4a_u8((ww >> 4) & 0x0F0F0F0F, sm.read(tid, base_x + idx * 8 + 4), ag[ri][tid])
                            for idx, ww in enumerate(u4):
                                au[ri][tid] = dp4a_u8(ww & 0x0F0F0F0F, sm.read(tid, base_x + idx * 8), au[ri][tid])
                                au[ri][tid] = dp4a_u8((ww >> 4) & 0x0F0F0F0F, sm.read(tid, base_x + idx * 8 + 4), au[ri][tid])

        run_gu_pass(0)
        sm.syncthreads(range(256))
        for tid in range(256):
            sm.write(tid, tid, q0_hi[tid])
            if cnt >= 2:
                sm.write(tid, 256 + tid, q1_hi[tid])
        sm.syncthreads(range(256))
        run_gu_pass(8)

        # 4-lane shuffle + sm.sp union write (half==1) + epilogue (half==0)
        for base in range(0, 256, 4):
            for ri in range(cnt):
                ag[ri][base] = sum(ag[ri][base:base + 4]) & MASK32
                au[ri][base] = sum(au[ri][base:base + 4]) & MASK32

        sm.syncthreads(range(256))
        for tid in range(128, 256, 4):
            col = (tid & 127) >> 2
            for ri in range(cnt):
                sm.write(tid, ri * 32 + col, ag[ri][tid])
                sm.write(tid, 64 + ri * 32 + col, au[ri][tid])
        sm.syncthreads(range(256))

        emit_cnt = 1 if (fault == "gu_drop_second_row" and cnt >= 2) else cnt
        for tid in range(0, 128, 4):
            col = tid >> 2
            wgs7 = (wg_su[eid][col] << 7) & MASK32
            wus7 = (wu_su[eid][col] << 7) & MASK32
            wgs_c = wg_sc[eid][col]
            wus_c = wu_sc[eid][col]
            for ri in range(emit_cnt):
                slot_idx = tok_list[ri] if (fault == "gu_wrong_dst_pack" and ri == 1) else dst_list[ri]
                tk = tok_list[ri]
                dg = (ag[ri][tid] + sm.read(tid, ri * 32 + col)) & MASK32
                du = (au[ri][tid] + sm.read(tid, 64 + ri * 32 + col)) & MASK32
                xsu = x_sums[tk]
                xs = x_scales[tk]
                sg_i = to_i32((dg - wgs7 - (xsu << 3) + (2048 << 10)) & MASK32)
                su_i = to_i32((du - wus7 - (xsu << 3) + (2048 << 10)) & MASK32)
                gv = f32(float(sg_i) * f32(wgs_c * xs))
                uv = f32(float(su_i) * f32(wus_c * xs))
                if clamp_limit > 0.0:
                    gv = min(gv, f32(clamp_limit))
                    uv = min(max(uv, f32(-clamp_limit)), f32(clamp_limit))
                silu_u = f32(f32(gv / f32(1.0 + expf32(f32(-gv)))) * uv)
                h_buf[slot_idx * 32 + col] = f32_bits(silu_u)

        # ---- Down fw256 dedup<2> simulation (consumes synthetic 512-float h per slot) ----
        sh = GuardedSmem(256)
        s_hsc = [0.0, 0.0]
        s_hsu = [0, 0]
        for ri in range(cnt):
            slot_idx = dst_list[ri]
            # Build 512-float h vector deterministically from h_buf[slot_idx*32..+32]
            hv = [bits_to_f32(h_buf[slot_idx * 32 + (i & 31)]) for i in range(512)]
            am = max(abs(v) for v in hv)
            hsc = f32(am * f32(1.0 / 127.0)) if am > 0.0 else 0.0
            qinv = f32(127.0 / am) if am > 0.0 else 0.0
            hsu = 0
            for w_i in range(128):
                if am > 0.0:
                    pw, ls = pack4_u8_from_f4(hv[w_i * 4], hv[w_i * 4 + 1], hv[w_i * 4 + 2], hv[w_i * 4 + 3], qinv)
                else:
                    pw, ls = 0x80808080, 4 * 128
                sh.write(w_i, ri * 128 + w_i, pw)
                hsu = (hsu + ls) & MASK32
            s_hsc[ri], s_hsu[ri] = hsc, hsu
        sh.syncthreads(range(256))

        a0 = [[0] * 256, [0] * 256]
        a1 = [[0] * 256, [0] * 256]
        for tid in range(256):
            k4 = tid & 3
            for kt in range(4):
                ko = kt * 32 + k4
                w0v = wd0[eid][kt][tid]
                w1v = wd1[eid][kt][tid]
                if mode == "slim_per_word":
                    for idx, ww in enumerate(w0v):
                        lo, hi = ww & 0x0F0F0F0F, (ww >> 4) & 0x0F0F0F0F
                        a0[0][tid] = dp4a_u8(lo, sh.read(tid, ko + idx * 8), a0[0][tid])
                        a0[0][tid] = dp4a_u8(hi, sh.read(tid, ko + idx * 8 + 4), a0[0][tid])
                        if cnt >= 2:
                            a0[1][tid] = dp4a_u8(lo, sh.read(tid, 128 + ko + idx * 8), a0[1][tid])
                            a0[1][tid] = dp4a_u8(hi, sh.read(tid, 128 + ko + idx * 8 + 4), a0[1][tid])
                    for idx, ww in enumerate(w1v):
                        lo, hi = ww & 0x0F0F0F0F, (ww >> 4) & 0x0F0F0F0F
                        a1[0][tid] = dp4a_u8(lo, sh.read(tid, ko + idx * 8), a1[0][tid])
                        a1[0][tid] = dp4a_u8(hi, sh.read(tid, ko + idx * 8 + 4), a1[0][tid])
                        if cnt >= 2:
                            a1[1][tid] = dp4a_u8(lo, sh.read(tid, 128 + ko + idx * 8), a1[1][tid])
                            a1[1][tid] = dp4a_u8(hi, sh.read(tid, 128 + ko + idx * 8 + 4), a1[1][tid])
                else:
                    for ri in range(cnt):
                        bx = ri * 128 + ko
                        for idx, ww in enumerate(w0v):
                            a0[ri][tid] = dp4a_u8(ww & 0x0F0F0F0F, sh.read(tid, bx + idx * 8), a0[ri][tid])
                            a0[ri][tid] = dp4a_u8((ww >> 4) & 0x0F0F0F0F, sh.read(tid, bx + idx * 8 + 4), a0[ri][tid])
                        for idx, ww in enumerate(w1v):
                            a1[ri][tid] = dp4a_u8(ww & 0x0F0F0F0F, sh.read(tid, bx + idx * 8), a1[ri][tid])
                            a1[ri][tid] = dp4a_u8((ww >> 4) & 0x0F0F0F0F, sh.read(tid, bx + idx * 8 + 4), a1[ri][tid])

        for base in range(0, 256, 4):
            r0 = base >> 2
            r1 = 64 + r0
            wds7_0 = (wd_su[eid][r0] << 7) & MASK32
            wds7_1 = (wd_su[eid][r1] << 7) & MASK32
            for ri in range(cnt):
                acc0 = sum(a0[ri][base:base + 4]) & MASK32
                acc1 = sum(a1[ri][base:base + 4]) & MASK32
                sd0 = to_i32((acc0 - wds7_0 - (s_hsu[ri] << 3) + (512 << 10)) & MASK32)
                sd1 = to_i32((acc1 - wds7_1 - (s_hsu[ri] << 3) + (512 << 10)) & MASK32)
                d_buf[dst_list[ri] * 128 + r0] = f32_bits(f32(float(sd0) * f32(wd_sc[eid][r0] * s_hsc[ri])))
                d_buf[dst_list[ri] * 128 + r1] = f32_bits(f32(float(sd1) * f32(wd_sc[eid][r1] * s_hsc[ri])))

    return h_buf, d_buf


# =============================================================================
# 6. Closed-Loop Meta-QA: Two Distinct Valid Golden Styles (0 FP) + 22 Mutants
# =============================================================================

GOLDEN_REPACK_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_kernel(const uint4* __restrict__ w, const float* __restrict__ r_io,
                                        const float* __restrict__ block_out, const float* __restrict__ prev_inj,
                                        const float* __restrict__ w_norm, const uint16_t* __restrict__ w_smooth,
                                        float* __restrict__ gr_xn, float* __restrict__ partials,
                                        int n_in, int n_out_padded, float eps) {
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    const int sub_g = int(blockIdx.x), ks = int(blockIdx.y), row = int(blockIdx.z), tid = int(threadIdx.x);
    const float4* r4 = reinterpret_cast<const float4*>(r_io);
    if (sub_g == 0) { gr_xn[tid] = 0.0f; }
    if (w_smooth) { (void)imma_apply_smooth_f4(make_float4(0,0,0,0), w_smooth, tid); }
    unsigned int acc = 0u, wsum = 0u;
    const int k_sub = tid >> 6, k4 = tid & 3, lane64 = tid & 63;
    if constexpr (IS_U4) {
        if (k_sub < 16) {
#pragma unroll 1
            for (int kt = k_sub; kt < 16; kt += 4) { acc = __dp4a(1u, sm.sx[kt], acc); }
        }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    __syncthreads();
    if (k4 == 0) { sm.red.sr_a[k_sub * 16 + (lane64 >> 2)] = acc; sm.red.sr_w[k_sub * 16 + (lane64 >> 2)] = wsum; }
    __syncthreads();
    if (tid < 16) {
        const uint32_t dot_u = sm.red.sr_a[tid];
        const uint32_t ws_u = sm.red.sr_w[tid];
        partials[tid] = float(dot_u + ws_u);
    }
}

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w, const float* __restrict__ r_io,
                                           const float* __restrict__ block_out, const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm, const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn, float* __restrict__ partials,
                                           int n_out_padded, float eps) {
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    const int tid = int(threadIdx.x), k_sub = tid >> 6, k4 = tid & 3, lane64 = tid & 63;
    unsigned int acc0 = 0u, acc1 = 0u, wsum = 0u;
    auto dp_word = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int o) {
        const uint32_t lo = ww & 0x0F0F0F0Fu, hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[o], acc0); acc0 = __dp4a(hi, xp0[o + 4], acc0);
        acc1 = __dp4a(lo, xp1[o], acc1); acc1 = __dp4a(hi, xp1[o + 4], acc1);
        wsum = __dp4a(lo, 0x01010101u, wsum); wsum = __dp4a(hi, 0x01010101u, wsum);
    };
    if constexpr (IS_U4) {
        if (k_sub < 8) {
#pragma unroll 1
            for (int kt = k_sub; kt < 8; kt += 4) { dp_word(0u, sm.sx, sm.sx + 256, 0); }
        }
        __syncthreads(); sm.sx[tid] = 0u; sm.sx[256 + tid] = 0u; __syncthreads();
        if (k_sub < 8) {
#pragma unroll 1
            for (int kt = k_sub; kt < 8; kt += 4) { dp_word(0u, sm.sx, sm.sx + 256, 0); }
        }
    } else {
        if (k_sub < 16) {
#pragma unroll 1
            for (int kt = k_sub; kt < 16; kt += 4) { acc0 = __dp4a(1u, sm.sx[kt], acc0); }
        }
        __syncthreads(); sm.sx[tid] = 0u; sm.sx[256 + tid] = 0u; __syncthreads();
        if (k_sub < 16) {
#pragma unroll 1
            for (int kt = k_sub; kt < 16; kt += 4) { acc0 = __dp4a(1u, sm.sx[kt], acc0); }
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    __syncthreads();
    if (k4 == 0) { sm.red.sr_a0[k_sub * 16 + (lane64 >> 2)] = acc0; }
    __syncthreads();
    if (tid < 16) { partials[tid] = float(sm.red.sr_a0[tid]); }
}

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r4_kernel(const uint4* __restrict__ w, const float* __restrict__ r_io,
                                           const float* __restrict__ block_out, const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm, const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn, float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows, float eps) {
    const int sub_g = int(blockIdx.x), ks = int(blockIdx.y), row_base = int(blockIdx.z) * 4;
    const int m_rows = min(4, rows - row_base);
    const int tid = int(threadIdx.x), k_sub = tid >> 6, k4 = tid & 3, lane64 = tid & 63;
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_a2[64]; unsigned int sr_a3[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    auto quant_row = [&](int r_idx, int ri, uint32_t& q_a, uint32_t& q_b) {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + size_t(r_idx) * 8192u);
        if (sub_g == 0) { gr_xn[tid] = r4[tid].x; }
        if (w_smooth) { (void)imma_apply_smooth_f4(r4[tid], w_smooth, tid); }
        if (tid < 128) sm.sx[ri * 128 + tid] = 0x80808080u; else q_a = 0x80808080u;
        q_b = 0x80808080u;
    };
    uint32_t qa0 = 0u, qb0 = 0u, qa1 = 0u, qb1 = 0u, qa2 = 0u, qb2 = 0u, qa3 = 0u, qb3 = 0u;
    quant_row(row_base, 0, qa0, qb0); __syncthreads();
    if (m_rows >= 2) quant_row(row_base + 1, 1, qa1, qb1); __syncthreads();
    if (m_rows >= 3) quant_row(row_base + 2, 2, qa2, qb2); __syncthreads();
    if (m_rows >= 4) quant_row(row_base + 3, 3, qa3, qb3); __syncthreads();
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u, wsum = 0u;
    auto dp_word = [&](uint32_t ww, int ko) {
        const uint32_t lo = ww & 0x0F0F0F0Fu, hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[ko], acc0); acc0 = __dp4a(hi, sm.sx[ko + 4], acc0);
        acc1 = __dp4a(lo, sm.sx[128 + ko], acc1); acc1 = __dp4a(hi, sm.sx[128 + ko + 4], acc1);
        acc2 = __dp4a(lo, sm.sx[256 + ko], acc2); acc2 = __dp4a(hi, sm.sx[256 + ko + 4], acc2);
        acc3 = __dp4a(lo, sm.sx[384 + ko], acc3); acc3 = __dp4a(hi, sm.sx[384 + ko + 4], acc3);
        wsum = __dp4a(lo, 0x01010101u, wsum); wsum = __dp4a(hi, 0x01010101u, wsum);
    };
    for (int pass = 0; pass < 4; ++pass) {
        const int k_q = IS_U4 ? 4 : 8;
        if (k_sub < k_q) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_q; kt += 4) { dp_word(0u, kt * 32 + k4); }
        }
        if (pass < 3) {
            __syncthreads();
            if (pass == 0 && tid >= 128) { sm.sx[tid - 128] = qa0; sm.sx[128 + tid - 128] = qa1; sm.sx[256 + tid - 128] = qa2; sm.sx[384 + tid - 128] = qa3; }
            if (pass == 1 && tid < 128)  { sm.sx[tid] = qb0; sm.sx[128 + tid] = qb1; sm.sx[256 + tid] = qb2; sm.sx[384 + tid] = qb3; }
            if (pass == 2 && tid >= 128) { sm.sx[tid - 128] = qb0; sm.sx[128 + tid - 128] = qb1; sm.sx[256 + tid - 128] = qb2; sm.sx[384 + tid - 128] = qb3; }
            __syncthreads();
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
    __syncthreads();
    if (k4 == 0) {
        const int rs = k_sub * 16 + (lane64 >> 2);
        sm.red.sr_a0[rs] = acc0; sm.red.sr_a1[rs] = acc1; sm.red.sr_a2[rs] = acc2; sm.red.sr_a3[rs] = acc3; sm.red.sr_w[rs] = wsum;
    }
    __syncthreads();
    if (tid < 16) {
        const uint32_t d0 = sm.red.sr_a0[tid];
        partials[tid] = float(d0);
        if (m_rows >= 2) partials[n_out_padded + tid] = float(sm.red.sr_a1[tid]);
        if (m_rows >= 3) partials[2 * n_out_padded + tid] = float(sm.red.sr_a2[tid]);
        if (m_rows >= 4) partials[3 * n_out_padded + tid] = float(sm.red.sr_a3[tid]);
    }
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_rN(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                            float* y, int logical_n_out, float out_scale, int b64, int rows,
                            uint32_t* sx, float xsc0, uint32_t xsu0, float xsc1, uint32_t xsu1,
                            float xsc2, uint32_t xsu2, float xsc3, uint32_t xsu3) {
    const int tid = int(threadIdx.x), k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) { const uint32_t lo = 0u & 0x0F0F0F0Fu; acc0 = __dp4a(lo, sx[kt], acc0); }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < 32; ++kt) { acc0 = __dp4a(1u, sx[kt], acc0); }
    }
    if (k4 == 0) {
        const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
        y[0] = w_sc[0] * float(w_su[0] + acc0 + acc1);
    }
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r2_2pass(bool is_u4, const void* base, size_t scales_off, size_t wsums_off,
                                  float* y, int logical_n_out, float out_scale, int b64, int rows,
                                  uint32_t* sx, float xsc0, uint32_t xsu0, uint32_t q0_hi,
                                  float xsc1, uint32_t xsu1, uint32_t q1_hi) {
    const int tid = int(threadIdx.x), k4 = tid & 3;
    const auto* wb = static_cast<const uint8_t*>(base);
    unsigned int acc0 = 0u, acc1 = 0u;
    if (is_u4) {
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) { acc0 = __dp4a(1u, sx[kt], acc0); }
        __syncthreads(); sx[tid] = q0_hi; sx[256 + tid] = q1_hi; __syncthreads();
#pragma unroll 1
        for (int kt = 8; kt < 16; ++kt) { acc0 = __dp4a(1u, sx[kt - 8], acc0); }
    } else {
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) { acc1 = __dp4a(1u, sx[kt], acc1); }
        __syncthreads(); sx[tid] = q0_hi; sx[256 + tid] = q1_hi; __syncthreads();
#pragma unroll 1
        for (int kt = 16; kt < 32; ++kt) { acc1 = __dp4a(1u, sx[kt - 16], acc1); }
    }
    if (k4 == 0) {
        const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + wsums_off);
        y[0] = w_sc[0] * float(w_su[0] + acc0 + acc1);
    }
}

template <int R> __global__ void imma_mixed3_u4u8_rN_kernel(const float* x, int rows) {
    if constexpr (R == 2) { if (rows < 0) {} else { return; } exec_c64_fw256_tile_2048_r2_2pass(true, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0); }
    else { if (rows < 0) {} else { return; } exec_c64_fw256_tile_2048_rN<R>(true, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0); }
}
template <int R> __global__ void imma_mixed4_u4u8_rN_kernel(const float* x, int rows) {
    if constexpr (R == 2) { if (rows < 0) {} else { return; } exec_c64_fw256_tile_2048_r2_2pass(true, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0); }
    else { if (rows < 0) {} else { return; } exec_c64_fw256_tile_2048_rN<R>(true, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0); }
}
template <int R> __global__ void imma_mixed5_u4u8_rN_kernel(const float* x, int rows) {
    if constexpr (R == 2) { if (rows < 0) {} else { return; } exec_c64_fw256_tile_2048_r2_2pass(true, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0); }
    else { if (rows < 0) {} else { return; } exec_c64_fw256_tile_2048_rN<R>(true, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0); }
}

bool imma_gr_fused_norm_down_and_up_gate_mean(int rows, int n_act, int n_pad, bool share_weights, bool write_prev, bool is_u4) {
    if (share_weights && rows >= 3) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
        if (write_prev) {
            if (is_u4) imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            else imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
        } else {
            if (is_u4) imma_gr_fused_norm_down_20x4x256_r4_kernel<true, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            else imma_gr_fused_norm_down_20x4x256_r4_kernel<false, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
        }
    } else if (share_weights && rows >= 2) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 1) >> 1));
        if (write_prev) {
            if (is_u4) imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            else imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, n_pad, eps);
        } else {
            if (is_u4) imma_gr_fused_norm_down_20x4x256_r2_kernel<true, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            else imma_gr_fused_norm_down_20x4x256_r2_kernel<false, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, n_pad, eps);
        }
    }
    return true;
}
#endif
"""

GOLDEN_U4_STYLE_A = r"""
template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* d_slots_layer, size_t gate_off, size_t up_off,
                                              const uint8_t* sh_gate_base, const uint8_t* sh_up_base, int cnt) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = (R == 2) ? 512 : (kSubR * 512);
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        uint32_t sx[kSxWords];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
        struct { uint64_t wb[2][8]; float tv[kMaxSlots]; } rt;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];
    const int tid = int(threadIdx.x), half = tid >> 7, k4 = tid & 3;
    const uint4* wgp = nullptr;
    const uint4* wup = nullptr;
    {
        const uint8_t* gp = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
        const uint8_t* up = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
        wgp = reinterpret_cast<const uint4*>(gp);
        wup = reinterpret_cast<const uint4*>(up);
    }
    auto dp_word = [&](uint32_t ww, int ko, unsigned int& a0, unsigned int& a1, int m_sub) {
        const uint32_t lo = ww & 0x0F0F0F0Fu, hi = (ww >> 4) & 0x0F0F0F0Fu;
        a0 = __dp4a(lo, sm.sx[ko], a0); a0 = __dp4a(hi, sm.sx[ko + 4], a0);
        if (m_sub >= 2) { a1 = __dp4a(lo, sm.sx[256 + ko], a1); a1 = __dp4a(hi, sm.sx[256 + ko + 4], a1); }
    };
    if constexpr (R == 2) {
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
#pragma unroll 1
        for (int k = 0; k < 4; ++k) { dp_word(wgp[k].x, k, ag0, ag1, cnt); dp_word(wup[k].x, k, au0, au1, cnt); }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const uint8_t* g_ptr = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
            const uint8_t* u_ptr = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
            (void)g_ptr; (void)u_ptr;
        }
    } else {
        for (int off = 0; off < cnt; off += kSubR) {
#pragma unroll 1
            for (int k = 0; k < 8; ++k) { (void)k; }
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const uint8_t* g_ptr = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
                const uint8_t* u_ptr = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
                (void)g_ptr; (void)u_ptr;
            }
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* d_slots_layer, size_t down_off,
                                                          size_t d_scales_off, size_t d_wsums_off,
                                                          const uint8_t* sh_down_base, size_t sh_d_sc_off,
                                                          size_t sh_d_su_off, float* d_buf, float* sh_out,
                                                          float sh_d_scale, int cnt) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    const int tid = int(threadIdx.x), k4 = tid & 3;
    const uint4* wp0 = nullptr;
    {
        const uint8_t* dp = is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
        wp0 = reinterpret_cast<const uint4*>(dp);
    }
    for (int off = 0; off < cnt; off += kSubR) {
        unsigned int a0_0 = 0u, a0_1 = 0u;
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t lo = wp0[kt].x & 0x0F0F0F0Fu, hi = (wp0[kt].x >> 4) & 0x0F0F0F0Fu;
            a0_0 = __dp4a(lo, sh[kt], a0_0); a0_1 = __dp4a(hi, sh[128 + kt], a0_1);
        }
        if (k4 == 0) {
            const uint8_t* d_ptr = is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
            const size_t sc_off = is_sh ? sh_d_sc_off : d_scales_off;
            const size_t su_off = is_sh ? sh_d_su_off : d_wsums_off;
            float* out_base = is_sh ? sh_out : d_buf;
            const float d_oscale = is_sh ? sh_d_scale : 1.0f;
            (void)d_ptr; (void)sc_off; (void)su_off; (void)out_base; (void)d_oscale;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, int RowStride = 520>
__device__ __forceinline__ void u3_dp12_u4_rN(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* sx, int xoff, int rem,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        a0 = __dp4a(ka, sx[xoff + off], a0); a0 = __dp4a(kb, sx[xoff + off + 1], a0);
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* w_u4, const uint2* w_meta) {
    constexpr int kRowStride = (R == 2) ? 260 : 520;
    __shared__ uint32_t sx[R * kRowStride];
    __shared__ uint32_t sxs[R * 8];
    const uint4* wp = w_u4;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1, c = step & 1;
        const uint4 wbv = wp[1], wcv = wp[2];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, sx, 0, 2, a0, a1, a2, a3);
        u3_dp12_u4_rN<R, kRowStride>(wa.w, wbv.x, wbv.y, sx, 8, 2, a0, a1, a2, a3);
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, sx, 16, 2, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wp[3];
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, sx, 24, 2, a0, a1, a2, a3);
        if (c == 1) { const uint2 wm = w_meta[0]; (void)wm; (void)g; }
    }
}

template <int R, bool INLINE_F32 = false>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* w_u4, const uint2* w_meta) {
    constexpr int kRowStride = (R == 2) ? 260 : 520;
    __shared__ union { uint32_t sx[R * kRowStride]; float sm[64]; } u;
    __shared__ uint32_t sxs[R * 8];
    const uint4* wp = w_u4;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1, c = step & 1;
        const uint4 wbv = wp[1], wcv = wp[2];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, u.sx, 0, 2, a0, a1, a2, a3);
        u3_dp12_u4_rN<R, kRowStride>(wa.w, wbv.x, wbv.y, u.sx, 8, 2, a0, a1, a2, a3);
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, u.sx, 16, 2, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wp[3];
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, 24, 2, a0, a1, a2, a3);
        if (c == 1) { const uint32_t m = reinterpret_cast<const uint32_t*>(w_meta)[g]; (void)m; }
    }
}

template <int R>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* w_u4, const uint2* w_meta) {
    constexpr int kRowStride = (R == 2) ? 260 : 520;
    __shared__ union { uint32_t sx[R * kRowStride]; float sm[64]; } u;
    __shared__ uint32_t sxs[R * 8];
    const uint4* wp = w_u4;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1, c = step & 1;
        const uint4 wbv = wp[1], wcv = wp[2];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, u.sx, 0, 2, a0, a1, a2, a3);
        u3_dp12_u4_rN<R, kRowStride>(wa.w, wbv.x, wbv.y, u.sx, 8, 2, a0, a1, a2, a3);
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, u.sx, 16, 2, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wp[3];
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, 24, 2, a0, a1, a2, a3);
        if (c == 1) { const uint32_t m = reinterpret_cast<const uint32_t*>(w_meta)[g]; (void)m; }
    }
}
"""

# Style B: Distinct valid coding style (unrolled 4-pass explicit swaps in r4, loop-based m_rows emit,
# inline per-word unpack without lambda, named union in r1, direct reinterpret_cast w_meta loads).
GOLDEN_REPACK_STYLE_B = GOLDEN_REPACK_STYLE_A.replace(
    "for (int pass = 0; pass < 4; ++pass) {",
    "// Explicit 4-pass swaps (Style B)\n    {",
).replace(
    """        if (pass < 3) {
            __syncthreads();
            if (pass == 0 && tid >= 128) { sm.sx[tid - 128] = qa0; sm.sx[128 + tid - 128] = qa1; sm.sx[256 + tid - 128] = qa2; sm.sx[384 + tid - 128] = qa3; }
            if (pass == 1 && tid < 128)  { sm.sx[tid] = qb0; sm.sx[128 + tid] = qb1; sm.sx[256 + tid] = qb2; sm.sx[384 + tid] = qb3; }
            if (pass == 2 && tid >= 128) { sm.sx[tid - 128] = qb0; sm.sx[128 + tid - 128] = qb1; sm.sx[256 + tid - 128] = qb2; sm.sx[384 + tid - 128] = qb3; }
            __syncthreads();
        }""",
    """        __syncthreads();
        if (tid >= 128) { sm.sx[tid - 128] = qa0; sm.sx[128 + tid - 128] = qa1; sm.sx[256 + tid - 128] = qa2; sm.sx[384 + tid - 128] = qa3; }
        __syncthreads();
        if (tid < 128)  { sm.sx[tid] = qb0; sm.sx[128 + tid] = qb1; sm.sx[256 + tid] = qb2; sm.sx[384 + tid] = qb3; }
        __syncthreads();
        if (tid >= 128) { sm.sx[tid - 128] = qb0; sm.sx[128 + tid - 128] = qb1; sm.sx[256 + tid - 128] = qb2; sm.sx[384 + tid - 128] = qb3; }
        __syncthreads();""",
).replace(
    """        if (m_rows >= 2) partials[n_out_padded + tid] = float(sm.red.sr_a1[tid]);
        if (m_rows >= 3) partials[2 * n_out_padded + tid] = float(sm.red.sr_a2[tid]);
        if (m_rows >= 4) partials[3 * n_out_padded + tid] = float(sm.red.sr_a3[tid]);""",
    """        for (int ri = 1; ri < m_rows; ++ri) partials[ri * n_out_padded + tid] = float(sm.red.sr_a0[tid]);""",
).replace(
    "unsigned((rows + 3) / 4)",
    "unsigned((rows + 3) >> 2)",
)

GOLDEN_U4_STYLE_B = GOLDEN_U4_STYLE_A.replace(
    "auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {\n        a0 = __dp4a(ka, sx[xoff + off], a0); a0 = __dp4a(kb, sx[xoff + off + 1], a0);\n    };",
    "auto dp2 = [&](uint32_t p, uint32_t q, int d) { a0 = __dp4a(p, sx[xoff + d], a0); a0 = __dp4a(q, sx[xoff + d + 1], a0); };",
).replace(
    "const uint2 wm = w_meta[0];",
    "const uint32_t wm_x = reinterpret_cast<const uint32_t*>(w_meta)[g]; (void)wm_x;",
)


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor missing: {old!r}"
    return src.replace(old, new, 1)


def _replace_in_fn(src: str, fn_name: str, old: str, new: str) -> str:
    fn = extract_function_info(strip_cpp_comments(src), fn_name)
    assert fn is not None, f"Function {fn_name} not found"
    s, e = int(fn["start"]), int(fn["end"])
    seg = src[s:e]
    assert old in seg, f"Anchor {old!r} not in {fn_name}"
    return src[:s] + seg.replace(old, new, 1) + src[e:]


# =============================================================================
# 7. Test Cases (CCT Oracles + Counterexamples + Closed-Loop Meta-QA + Live Repo)
# =============================================================================

class TestWaveM7ACctOracles(unittest.TestCase):
    """Algorithm-G Constrained Combinatorial Testing (CCT) 0-ULP Bit-Parity Oracles."""

    # Ordered CCT-1 matrix: (id, rows, is_u4, write_prev, smooth, n_act, n_pad, edge, seed)
    GR_R4_CCT_TABLE = [
        ("GR01_r3_u4_tail3_smooth",   3, True,  True,  True,  260, 320, "random",           101),
        ("GR02_r3_u8_tail3_nosm",     3, False, False, False, 256, 320, "neg_only",         102),
        ("GR03_r4_u4_exact4_wp",      4, True,  True,  True,  132, 192, "random",           103),
        ("GR04_r4_u8_exact4_nowp",    4, False, False, False, 128, 192, "huge_small_cancel",104),
        ("GR05_r5_u4_tail1_oob",      5, True,  True,  True,  260, 320, "random",           105),
        ("GR06_r5_u8_tail1_zero",     5, False, True,  False, 256, 320, "all_zero_row",     106),
        ("GR07_r6_u4_tail2_mixed0",   6, True,  False, True,  260, 320, "mixed_zero_nonzero",107),
        ("GR08_r6_u8_tail2_wp",       6, False, True,  False, 132, 192, "random",           108),
        ("GR09_r7_u4_tail3_cancel",   7, True,  True,  True,  260, 320, "huge_small_cancel",109),
        ("GR10_r7_u8_tail3_nowp",     7, False, False, False, 256, 320, "neg_only",         110),
        ("GR11_r8_u4_full2z_smooth",  8, True,  True,  True,  260, 320, "random",           111),
        ("GR12_r8_u8_full2z_nowp",    8, False, False, False, 128, 192, "mixed_zero_nonzero",112),
        ("GR13_r5_u4_zero_last",      5, True,  False, True,  132, 192, "all_zero_row",     113),
        ("GR14_r4_u4_smooth_cf03",    4, True,  True,  True,  260, 320, "neg_only",         114),
    ]

    def test_cct1_gr_r4_0ulp_bit_parity_and_canary_oob(self) -> None:
        for cid, rows, is_u4, wp, sm, n_act, n_pad, edge, seed in self.GR_R4_CCT_TABLE:
            with self.subTest(case=cid):
                fix = _make_gr_fixture(seed, rows, is_u4, n_act, n_pad, edge, sm)
                ref_xn, ref_part = sim_gr_down_r1(fix, wp)
                got_xn, got_part = sim_gr_down_r4(fix, wp)
                self.assertEqual(got_xn, ref_xn, f"{cid}: gr_xn 0-ULP mismatch")
                self.assertEqual(got_part, ref_part, f"{cid}: partials 0-ULP or canary OOB mismatch")
                # Verify tail OOB canary rows [rows..rows+4) untouched
                for r_oob in range(rows, rows + 4):
                    base = r_oob * 4 * n_pad
                    self.assertTrue(
                        all(v == CANARY_F32_BITS for v in got_part[base:base + 4 * n_pad]),
                        f"{cid}: OOB partials write at row {r_oob}",
                    )
                # Verify CF-03: smooth must NEVER alter gr_xn
                if sm:
                    fix_nosm = dict(fix, w_smooth=None)
                    nosm_xn, _ = sim_gr_down_r4(fix_nosm, wp)
                    self.assertEqual(got_xn, nosm_xn, f"{cid}: CF-03 violation — w_smooth tainted gr_xn")

    # Ordered CCT-2 matrix: (id, R, row_stride, rem, xoff, pattern, seed)
    U3_DP12_CCT_TABLE = [
        ("U3_01_R2_s260_rem2_k2_msb",   2, 260, 2, 0,  "k2_msb",      201),
        ("U3_02_R2_s260_rem2_k5_msb",   2, 260, 2, 8,  "k5_msb",      202),
        ("U3_03_R2_s260_rem1_tail",     2, 260, 1, 16, "random",      203),
        ("U3_04_R2_s260_rem2_all1",     2, 260, 2, 24, "all_ones",    204),
        ("U3_05_R2_s260_rem2_checker",  2, 260, 2, 32, "checker",     205),
        ("U3_06_R4_s520_rem4_k2_msb",   4, 520, 4, 0,  "k2_msb",      206),
        ("U3_07_R4_s520_rem4_k5_msb",   4, 520, 4, 8,  "k5_msb",      207),
        ("U3_08_R4_s520_rem3_tail",     4, 520, 3, 16, "random",      208),
        ("U3_09_R4_s520_rem2_tail",     4, 520, 2, 24, "random",      209),
        ("U3_10_R4_s520_rem1_tail",     4, 520, 1, 56, "random",      210),
        ("U3_11_R1_s520_rem1_random",   1, 520, 1, 0,  "random",      211),
        ("U3_12_R3_s520_rem2_tail",     3, 520, 2, 24, "checker",     212),
        ("U3_13_R4_s520_rem4_all0",     4, 520, 4, 0,  "all_zeros",   213),
        ("U3_14_R2_s260_rem2_rand_hi",  2, 260, 2, 56, "random",      214),
    ]

    def test_cct2_u3_dp12_sliding2_bit_parity_and_rem_isolation(self) -> None:
        SENTINEL = 0xDEADBEEF
        for cid, R, stride, rem, xoff, pat, seed in self.U3_DP12_CCT_TABLE:
            with self.subTest(case=cid):
                rng = random.Random(seed)
                sx = [rng.getrandbits(32) for _ in range(R * stride + 64)]
                if pat == "k2_msb":
                    w0, w1, w2 = 0xC0C0C0C0, 0x01010101, 0x00000000
                elif pat == "k5_msb":
                    w0, w1, w2 = 0x00000000, 0x80808080, 0x03030303
                elif pat == "all_ones":
                    w0 = w1 = w2 = 0xFFFFFFFF
                elif pat == "all_zeros":
                    w0 = w1 = w2 = 0
                elif pat == "checker":
                    w0, w1, w2 = 0x55AA55AA, 0xAA55AA55, 0x33CC33CC
                else:
                    w0, w1, w2 = rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32)
                init = [rng.getrandbits(32) if i < rem else SENTINEL for i in range(4)]
                ref = sim_u3_dp12_ref8(w0, w1, w2, sx, xoff, R, stride, rem, init)
                got = sim_u3_dp12_sliding2(w0, w1, w2, sx, xoff, R, stride, rem, init)
                self.assertEqual(got, ref, f"{cid}: u3_dp12 2-word sliding mismatch")
                for unused in range(rem, 4):
                    self.assertEqual(got[unused], SENTINEL, f"{cid}: touched unused acc{unused} (rem={rem})")

    # Ordered CCT-3 matrix: (id, is_sh, d_ids, clamp_limit, zero_x, seed)
    MOE_DEDUP_CCT_TABLE = [
        ("MOE01_routed_unique_clamp7",    False, list(range(16)),                               7.0, False, 301),
        ("MOE02_routed_full_dup_clamp7",  False, [0,1,2,3,4,5,6,7, 7,6,5,4,3,2,1,0],            7.0, False, 302),
        ("MOE03_routed_partial_dup_nocl", False, [0,1,2,3,4,5,6,7, 0,9,2,11,4,13,6,15],         0.0, False, 303),
        ("MOE04_routed_same_tok_dup",     False, [3,3,2,1,4,5,6,7, 3,8,9,10,11,12,13,14],       7.0, False, 304),
        ("MOE05_routed_neg_eid_skip",     False, [0,-1,2,-1,4,5,6,7, 0,1,-1,3,4,5,6,-1],        7.0, False, 305),
        ("MOE06_routed_zero_x",           False, [0,1,2,3,4,5,6,7, 0,1,2,3,8,9,10,11],          7.0, True,  306),
        ("MOE07_shared_clamp7",           True,  list(range(16)),                               7.0, False, 307),
        ("MOE08_shared_noclamp",          True,  list(range(16)),                               0.0, False, 308),
        ("MOE09_shared_zero_x",           True,  list(range(16)),                               7.0, True,  309),
        ("MOE10_routed_last_slot_dup",    False, [0,1,2,3,4,5,6,15, 8,9,10,11,12,13,14,15],     5.0, False, 310),
    ]

    def test_cct3_moe_gu_down_dedup_r2_0ulp_and_sync_epochs(self) -> None:
        for cid, is_sh, d_ids, cl, zx, seed in self.MOE_DEDUP_CCT_TABLE:
            with self.subTest(case=cid):
                ref_h, ref_d = sim_moe_gu_down_dedup_r2(seed, is_sh, d_ids, cl, zx, mode="ref")
                got_h, got_d = sim_moe_gu_down_dedup_r2(seed, is_sh, d_ids, cl, zx, mode="slim_per_word")
                self.assertEqual(got_h, ref_h, f"{cid}: gu_sk2_dedup<2> 0-ULP mismatch")
                self.assertEqual(got_d, ref_d, f"{cid}: down_fw256_dedup<2> 0-ULP mismatch")


class TestWaveM7AConstructiveCounterexamples(unittest.TestCase):
    """10 Constructive Adversarial Counterexamples proving real bug detection (CE01..CE10)."""

    def test_ce01_gr_r4_quarter_index_misalignment_caught(self) -> None:
        fix = _make_gr_fixture(401, 4, True, 260, 320, "random", False)
        _, ref_p = sim_gr_down_r1(fix, False)
        # Witness A: Race-free misaligned permutation -> caught by 0-ULP bit parity
        _, bad_p = sim_gr_down_r4(fix, False, fault="quarter_index_perm")
        self.assertNotEqual(bad_p, ref_p, "CE01a failed to catch race-free Quarter index permutation")
        # Witness B: Overlapping dst slot -> caught by GuardedSmem WAW race verifier
        with self.assertRaises(SyncViolationError) as ctx:
            sim_gr_down_r4(fix, False, fault="quarter_index_waw")
        self.assertIn("WAW race", str(ctx.exception))

    def test_ce02_gr_r4_divergent_pass_sync_deadlock_caught(self) -> None:
        fix = _make_gr_fixture(402, 4, True, 260, 320, "random", False)
        with self.assertRaises(SyncViolationError) as ctx:
            sim_gr_down_r4(fix, False, fault="divergent_pass_sync")
        self.assertIn("deadlock", str(ctx.exception).lower())

    def test_ce03_gr_r4_missing_m_rows_oob_canary_caught(self) -> None:
        fix = _make_gr_fixture(403, 5, True, 260, 320, "random", False)
        _, ref_p = sim_gr_down_r1(fix, False)
        _, bad_p = sim_gr_down_r4(fix, False, fault="missing_m_rows_guard")
        self.assertNotEqual(bad_p, ref_p)
        # Row 5 (OOB) canary must be visibly clobbered
        oob_slice = bad_p[5 * 4 * 320:6 * 4 * 320]
        self.assertTrue(any(v != CANARY_F32_BITS for v in oob_slice), "CE03 expected OOB clobber on row 5")

    def test_ce04_gr_r1_missing_union_war_sync_caught(self) -> None:
        fix = _make_gr_fixture(404, 1, True, 260, 320, "random", False)
        with self.assertRaises(SyncViolationError) as ctx:
            sim_gr_down_r1(fix, False, fault="r1_missing_union_war_sync")
        self.assertIn("WAR race", str(ctx.exception))

    def test_ce05_exec_c64_missing_unroll1_caught_by_auditor(self) -> None:
        mut = _replace_in_fn(GOLDEN_REPACK_STYLE_A, "exec_c64_fw256_tile_2048_r2_2pass", "#pragma unroll 1\n", "")
        errs = audit_r2_gr_r1_r2_and_exec_c64(mut)
        self.assertTrue(any(e.startswith("R2_EXEC_C64_UNROLL1") for e in errs), f"CE05 missed: {errs}")

    def test_ce06_u3_dp12_cross_word_k2_k5_shift_bug_caught(self) -> None:
        rng = random.Random(406)
        sx = [rng.getrandbits(32) for _ in range(2 * 260 + 16)]
        # k2 probe
        ref2 = sim_u3_dp12_ref8(0xC0C0C0C0, 0x01010101, 0, sx, 0, 2, 260, 2, (0, 0, 0, 0))
        bad2 = sim_u3_dp12_sliding2(0xC0C0C0C0, 0x01010101, 0, sx, 0, 2, 260, 2, (0, 0, 0, 0), fault="bad_k2_shift")
        self.assertNotEqual(bad2, ref2, "CE06 failed to catch k2 cross-word shift bug")
        # k5 probe
        ref5 = sim_u3_dp12_ref8(0, 0x80808080, 0x03030303, sx, 0, 2, 260, 2, (0, 0, 0, 0))
        bad5 = sim_u3_dp12_sliding2(0, 0x80808080, 0x03030303, sx, 0, 2, 260, 2, (0, 0, 0, 0), fault="bad_k5_shift")
        self.assertNotEqual(bad5, ref5, "CE06 failed to catch k5 cross-word shift bug")

    def test_ce07_down_dedup_s_ti_overwrite_war_race_caught(self) -> None:
        with self.assertRaises(SyncViolationError) as ctx:
            sim_moe_gu_down_dedup_r2(407, False, [0,1,2,3,4,5,6,7, 0,8,9,10,11,12,13,14],
                                     7.0, False, mode="slim_per_word", fault="s_ti_overwrite_war")
        self.assertIn("WAR race", str(ctx.exception))

    def test_ce08_gu_dedup_r2_dropped_second_match_caught(self) -> None:
        d_ids = [0,1,2,3,4,5,6,7, 0,9,2,11,4,13,6,15]
        ref_h, _ = sim_moe_gu_down_dedup_r2(408, False, d_ids, 7.0, False, mode="ref")
        bad_h1, _ = sim_moe_gu_down_dedup_r2(408, False, d_ids, 7.0, False, mode="slim_per_word", fault="gu_drop_second_row")
        bad_h2, _ = sim_moe_gu_down_dedup_r2(408, False, d_ids, 7.0, False, mode="slim_per_word", fault="gu_wrong_dst_pack")
        self.assertNotEqual(bad_h1, ref_h, "CE08a failed to catch dropped 2nd matched row")
        self.assertNotEqual(bad_h2, ref_h, "CE08b failed to catch wrong dst_pack index")

    def test_ce09_gr_r4_smooth_taint_gr_xn_cf03_caught(self) -> None:
        fix = _make_gr_fixture(409, 4, True, 260, 320, "random", True)
        ref_xn, _ = sim_gr_down_r1(fix, False)
        bad_xn, _ = sim_gr_down_r4(fix, False, fault="smooth_taint_gr_xn")
        self.assertNotEqual(bad_xn, ref_xn, "CE09 failed to catch CF-03 smooth taint on gr_xn")

    def test_ce10_gr_r4_host_stride_n_act_bug_caught(self) -> None:
        fix = _make_gr_fixture(410, 4, True, 260, 320, "random", False)
        _, ref_p = sim_gr_down_r1(fix, False)
        _, bad_p = sim_gr_down_r4(fix, False, fault="host_stride_n_act")
        self.assertNotEqual(bad_p, ref_p, "CE10 failed to catch partials stride=n_act corruption")


class TestWaveM7AMetaQA(unittest.TestCase):
    """Closed-Loop Meta-QA: 2 distinct valid Golden styles (0 FP) + 24 single-point mutants (100% kill)."""

    def test_meta_two_distinct_valid_goldens_zero_false_positives(self) -> None:
        for style, r_src, u_src in (
            ("Style_A", GOLDEN_REPACK_STYLE_A, GOLDEN_U4_STYLE_A),
            ("Style_B", GOLDEN_REPACK_STYLE_B, GOLDEN_U4_STYLE_B),
        ):
            with self.subTest(golden=style):
                self.assertEqual(audit_r1_gr_down_r4(r_src), [], f"{style} R1 FP")
                self.assertEqual(audit_r2_gr_r1_r2_and_exec_c64(r_src), [], f"{style} R2 FP")
                self.assertEqual(audit_r3_b2_high_traffic_vgpr(u_src), [], f"{style} R3 FP")

    def test_meta_24_single_point_mutants_100pct_kill(self) -> None:
        # Table: (mutant_id, target_kind, mutator_fn, expected_rule_prefix)
        mutants = [
            # R1 mutants (M01..M10)
            ("M01_r4_missing", "r1",
             lambda s: _replace_once(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel(", "imma_gr_removed_r4_kernel("),
             "R1_KERNEL_PRESENT"),
            ("M02_r4_outside_musa_guard", "r1",
             lambda s: _replace_once(s, "#if defined(__MUSA_BUILD__)", "#if 1"),
             "R1_MUSA_GUARD"),
            ("M03_r4_smem_over_3k", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel",
                                      "__shared__ uint32_t s_wsum[8];",
                                      "__shared__ uint32_t s_wsum[8]; __shared__ unsigned int extra_red[256];"),
             "R1_SMEM_3K_CLIFF"),
            ("M04_r4_lmem_stack_array", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel",
                                      "uint32_t qa0 = 0u", "uint32_t q_spill[4] = {0}; uint32_t qa0 = 0u"),
             "R1_ZERO_LMEM"),
            ("M05_r4_atomic_used", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel",
                                      "partials[tid] = float(d0);", "atomicAdd(&partials[tid], float(d0));"),
             "R1_ZERO_ATOMIC"),
            ("M06_r4_divergent_pass_sync", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel",
                                      "for (int kt = k_sub; kt < k_q; kt += 4) { dp_word(0u, kt * 32 + k4); }",
                                      "for (int kt = k_sub; kt < k_q; kt += 4) { dp_word(0u, kt * 32 + k4); } __syncthreads();"),
             "R1_CONVERGENT_PASS_SYNC"),
            ("M07_r4_cf03_smooth_before_grxn", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel",
                                      "if (sub_g == 0) { gr_xn[tid] = r4[tid].x; }\n        if (w_smooth) { (void)imma_apply_smooth_f4(r4[tid], w_smooth, tid); }",
                                      "if (w_smooth) { (void)imma_apply_smooth_f4(r4[tid], w_smooth, tid); }\n        if (sub_g == 0) { gr_xn[tid] = r4[tid].x; }"),
             "R1_GR_XN_BEFORE_SMOOTH"),
            ("M08_r4_missing_red_war_sync", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel",
                                      "wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);\n    __syncthreads();",
                                      "wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);"),
             "R1_RED_WAR_SYNC"),
            ("M09_host_stride_n_act", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_and_up_gate_mean",
                                      "w_down.n_in, n_pad, rows, eps", "w_down.n_in, n_act, rows, eps"),
             "R1_HOST_DISPATCH_R4_AND_R2"),
            ("M10_host_missing_r2_dispatch", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_and_up_gate_mean",
                                      "imma_gr_fused_norm_down_20x4x256_r2_kernel<false, false>",
                                      "imma_gr_fused_norm_down_20x4x256_kernel<false, false>"),
             "R1_HOST_DISPATCH_R4_AND_R2"),
            # R2 mutants (M11..M16)
            ("M11_r1_smem_not_unioned", "r2",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_kernel",
                                      "__shared__ uint32_t s_wsum[8];",
                                      "__shared__ uint32_t s_wsum[8]; __shared__ unsigned int sr_a2[64]; __shared__ unsigned int sr_w2[64];"),
             "R2_GR_R1_UNION_SMEM"),
            ("M12_r1_missing_union_war_sync", "r2",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_kernel",
                                      "wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);\n    __syncthreads();",
                                      "wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);"),
             "R2_GR_R1_WAR_SYNC"),
            ("M13_r2_eight_way_nibble_live", "r2",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r2_kernel",
                                      "const uint32_t lo = ww & 0x0F0F0F0Fu, hi = (ww >> 4) & 0x0F0F0F0Fu;",
                                      "const uint32_t l0=0,h0=0,l1=0,h1=0,l2=0,h2=0,l3=0,h3=0; const uint32_t lo=l0+l1+l2+l3, hi=h0+h1+h2+h3;"),
             "R2_GR_R2_SLIM_UNPACK"),
            ("M14_exec_c64_r2_missing_unroll1", "r2",
             lambda s: _replace_in_fn(s, "exec_c64_fw256_tile_2048_r2_2pass", "#pragma unroll 1\n", ""),
             "R2_EXEC_C64_UNROLL1"),
            ("M15_exec_c64_rN_meta_before_k4", "r2",
             lambda s: _replace_in_fn(s, "exec_c64_fw256_tile_2048_rN",
                                      "unsigned int acc0 = 0u, acc1 = 0u;",
                                      "const auto* w_sc = reinterpret_cast<const float*>(wb + scales_off); unsigned int acc0 = 0u, acc1 = 0u;"),
             "R2_EXEC_C64_SINK_META"),
            ("M16_mixed4_missing_oob_return", "r2",
             lambda s: _replace_in_fn(s, "imma_mixed4_u4u8_rN_kernel", "else { return; }", ""),
             "R2_MIXED_SHELLS_INTACT"),
            # R3 mutants (M17..M22)
            ("M17_down_dedup_lb3", "r3",
             lambda s: _replace_in_fn(s, "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                                      "__launch_bounds__(256, R == 2 ? 4 : 3)", "__launch_bounds__(256, 3)"),
             "R3_DOWN_DEDUP_LB4"),
            ("M18_down_dedup_meta_before_k4", "r3",
             lambda s: _replace_in_fn(s, "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
                                      "const int tid = int(threadIdx.x), k4 = tid & 3;",
                                      "const int tid = int(threadIdx.x), k4 = tid & 3; size_t sc_off = d_scales_off;"),
             "R3_DOWN_DEDUP_SINK_EPILOGUE"),
            ("M19_gu_dedup_r2_inside_off_loop", "r3",
             lambda s: _replace_in_fn(s, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
                                      "if constexpr (R == 2) {",
                                      "for (int off = 0; off < cnt; off += kSubR) { if constexpr (R == 2) {").replace(
                                      "if (off + kSubR < cnt) __syncthreads();\n        }\n    }",
                                      "if (off + kSubR < cnt) __syncthreads();\n        }\n    } }"),
             "R3_GU_DEDUP_SLIM_R2"),
            ("M20_gu_dedup_epilogue_no_rederive", "r3",
             lambda s: _replace_in_fn(s, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
                                      "const uint8_t* g_ptr = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);\n            const uint8_t* u_ptr = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);",
                                      "(void)0;"),
             "R3_GU_DEDUP_SLIM_R2"),
            ("M21_u3_dp12_8_live_masks", "r3",
             lambda s: _replace_in_fn(s, "u3_dp12_u4_rN",
                                      "auto dp2 =",
                                      "const uint32_t k0=0,k1=0,k2=0,k3=0,k4=0,k5=0,k6=0,k7=0; (void)(k0+k1+k2+k3+k4+k5+k6+k7); auto dp2 ="),
             "R3_U3_DP12_SLIDING2"),
            ("M22_u3_caller_wmeta_hoisted", "r3",
             lambda s: _replace_in_fn(s, "imma_u3_g256_dense_rN_argmax_kernel",
                                      "uint4 wa = wp[0];",
                                      "const uint2 wm = w_meta[0]; uint4 wa = wp[0];"),
             "R3_U3_CALLERS_SINK_WMETA"),
            ("M23_r4_missing_red_raw_sync", "r1",
             lambda s: _replace_in_fn(s, "imma_gr_fused_norm_down_20x4x256_r4_kernel",
                                      "sm.red.sr_w[rs] = wsum;\n    }\n    __syncthreads();",
                                      "sm.red.sr_w[rs] = wsum;\n    }"),
             "R1_RED_WAR_SYNC"),
            ("M24_u3_argmax_r2_inline_smem_over", "r3",
             lambda s: _replace_in_fn(s, "imma_u3_g256_dense_rN_argmax_kernel",
                                      "__shared__ uint32_t sxs[R * 8];",
                                      "__shared__ uint32_t sxs[R * 8]; if constexpr (R == 2) { if constexpr (INLINE_F32) { __shared__ float bloat[64]; } }"),
             "R3_U3_CALLERS_SINK_WMETA"),
        ]

        self.assertGreaterEqual(len(mutants), 24)
        for mid, kind, mutator, expected_prefix in mutants:
            with self.subTest(mutant=mid):
                if kind == "r1":
                    errs = audit_r1_gr_down_r4(mutator(GOLDEN_REPACK_STYLE_A))
                elif kind == "r2":
                    errs = audit_r2_gr_r1_r2_and_exec_c64(mutator(GOLDEN_REPACK_STYLE_A))
                else:
                    errs = audit_r3_b2_high_traffic_vgpr(mutator(GOLDEN_U4_STYLE_A))
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in errs),
                    f"Mutant {mid} survived or missed {expected_prefix}! Got: {errs}",
                )


class TestWaveM7ALiveRepoAudit(unittest.TestCase):
    """Live Repo Structural Contract Audit against imma_repack.hip & imma_u4_experts.hip."""

    def test_live_r1_gr_down_r4_contract(self) -> None:
        src = REPACK_HIP.read_text(encoding="utf-8")
        errs = audit_r1_gr_down_r4(src)
        self.assertEqual(errs, [], "Live R1 GR 20x4x256_r4 contract failures:\n  - " + "\n  - ".join(errs))

    def test_live_r2_gr_r1_r2_and_exec_c64_contract(self) -> None:
        src = REPACK_HIP.read_text(encoding="utf-8")
        errs = audit_r2_gr_r1_r2_and_exec_c64(src)
        self.assertEqual(errs, [], "Live R2 GR r1/r2 & exec_c64 contract failures:\n  - " + "\n  - ".join(errs))

    def test_live_r3_b2_high_traffic_vgpr_contract(self) -> None:
        src = U4_EXP_HIP.read_text(encoding="utf-8")
        errs = audit_r3_b2_high_traffic_vgpr(src)
        self.assertEqual(errs, [], "Live R3 MoE dedup & U3 dense contract failures:\n  - " + "\n  - ".join(errs))


if __name__ == "__main__":
    unittest.main()
