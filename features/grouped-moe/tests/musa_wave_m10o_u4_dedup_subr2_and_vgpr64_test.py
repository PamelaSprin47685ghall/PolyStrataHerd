#!/usr/bin/env python3
"""Wave M10-O1 + M10-O2 Adversarial QA Suite:
U4 MoE Dedup <=64 VGPR Cliff (R==2 + INLINE_TOP8) & Standalone SubR=2 B=4/8 Kernels.

Ordered Requirements (R1..R6):
  R1 (O1 INLINE_TOP8 Unroll Guard):
     - Both `R == 2` and `R == 4` `for (int j = 0; j < 8; ++j)` loops inside
       `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`'s `if constexpr (INLINE_TOP8)`
       MUST be immediately preceded by `#pragma unroll 1`.
  R2 (O1 R==2 Single-Ptr + Epilogue VGPR Shrink + 0-Race + m8a1 Fence Compatibility):
     - `dp_u4_r2` uses a single SMEM base pointer `xp` (no redundant `xp1` param; accesses
       `xp[off]`/`xp[off + 4]` and `xp[256 + off]`/`xp[256 + off + 4]`).
     - R==2 parks `s_ti[0] = eid`, `s_ti[1] = dt_sub`, `s_ti[2] = m_sub` inside `if (tid == 0)`
       strictly AFTER convergent `sm.sx` load `__syncthreads()` (0 WAR race) and BEFORE
       convergent RAW `__syncthreads()` ahead of epilogue.
     - R==2 K-loop uses `has1` (no `m_sub`/`is_sh`/`half`/`lt`/`k4`/`kt_beg` live across K-loop);
       epilogue `if (half == 0 && k4 == 0)` recomputes `ep_is_sh` (`HAS_SHARED && blockIdx.y == rr`)
       and `ep_has1` (`s_ti[2] >= 2`) locally without leaking outer `is_sh`/`m_sub`/`eid`/`dt_sub`.
     - Preserves 100% `musa_wave_m8a1` R1 contract (pre-loop `g = wgp[0]; u = wup[0];`,
       `#pragma unroll 1` on `pass < 2` and `k < 4`, `ptr += 256u; ... = ptr[0]` inside
       `if (k + 1 < 4)`, `else if (pass == 0)` keeping `8u * 256u` literal evaluating to +1280,
       `asm volatile("" ::: "memory")` between `g` reload and `dp_u4_r2(u)`, post-kloop
       `half`/`lt`/`k4` recompute, static SMEM <= 2,112 B, 0 LMEM arrays, 0 global atomics).
  R3 (O2 Standalone SubR=2 GU Kernel):
     - `imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, HAS_SHARED>` inside
       `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, 4)`, `static_assert(R == 3 || R == 4 || R == 8)`,
       fixed `kSubR == 2`, static SMEM <= 2,176 B (R=3,4) / <= 2,304 B (R=8) (<= 3,072 B cliff),
       0 LMEM arrays, 0 global atomics.
     - Each chunk restarts its weight reads. The production CTA witness in
       `musa_wave_n14d_subr2_tiles_test.py` checks the address sequence in both layouts.
     - 64-bit `dst_pack`/`tok_pack`, 2-Pass K-Half with `asm volatile("" ::: "memory")`,
       full WAR/RAW barrier chain (`sm.sx` load, `pass == 0` double sync, `sm.sx -> sm.sp` WAR,
       `sm.sp` RAW, `if (off + kSubR < cnt) __syncthreads();`), and WAR-safe `s_ti` residency.
  R4 (O2 Standalone SubR=2 Down Kernel):
     - `imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, HAS_SHARED>` inside
       `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, 4)`, `static_assert(R == 3 || R == 4 || R == 8)`,
       fixed `kSubR == 2`, static SMEM <= 1,232 B (R=3,4) / <= 1,360 B (R=8) (<= 3,072 B cliff)
       [Historical 4 B-accounting limits, superseded by true 512 B accounting; see the
       DOWN_SMEM accounting-deviation note at `audit_r4_subr2_down` — limits intentionally
       unchanged, deviation stays RED],
       separate non-aliased `s_wmax`/`s_wsum` (prevents C99 NoAlias UB + WAR), 0 LMEM, 0 atomics.
     - Outer `off` loop quantizes <= 2 rows per chunk via `u4_quant_h512_256t`, single-ptr `dp_u4_r2`
       with +128 stride, non-mutated `wp0`/`wp1`, `k4 == 0` epilogue emitting 1..2 rows, and
       convergent `if (off + kSubR < cnt) __syncthreads();`.
  R5 (O2 Zero-Pollution Dispatch & Default-OFF Guard):
     - `imma_musa_moe_dedup_subr2_enabled()` reads `HERD_MUSA_MOE_DEDUP_SUBR2` and defaults OFF
       (true only when `v && v[0] == '1'`).
     - Standalone helper `imma_launch_moe_dedup_subr2_compute<R>` whose name NEVER contains
       `route` (preserves `musa_wave_l5` preroute scanner), with `static_assert(R == 3 || R == 4 || R == 8)`
       launching both `subr2` GU & Down kernels (`HAS_SHARED = true/false`).
     - `imma_launch_moe_dedup_rN<R>` adds ZERO new `<<<>>>` launches to its own body, preserves
       legacy `kSubR=4` launches, and invokes `imma_launch_moe_dedup_subr2_compute<R>(...)` +
       `return;` strictly AFTER `if (do_inline_route)` pre-route under `if constexpr (R >= 3)`
       and `imma_musa_moe_dedup_subr2_enabled()`.
  R6 (Algorithm G Constrained Combinatorial Testing Oracle + Quantitative Witnesses + Meta-QA):
     - Table-driven 0-ULP bit-exact Python behavioral oracle across `R in {4, 8}` x `cnt in 1..R`
       x `HAS_SHARED` x routing/clamp/activation edges + `R==2` single-ptr/epilogue oracle.
     - 5 quantitative counterexample witnesses proving silent failure modes (including wgp drift
       passing `cnt <= 2` and blowing up `cnt >= 3`, wrong pass0 delta, odd tail drop, 32-bit
       pack truncation for `R=8, cnt >= 5`, and `s_ti` WAR corruption).
     - Closed-loop Meta-QA: 2 heterogeneous legal C++ style Goldens (0% FP) + 36 targeted
       single-point adversarial mutants (100% kill rate, 0% FN) + Live Repo audit.
"""

from __future__ import annotations

import ast
import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

U32_MASK = 0xFFFFFFFF
U64_MASK = 0xFFFFFFFFFFFFFFFF


# =============================================================================
# Part 1: C++/HIP Structural Lexer & Static Analysis Utilities (stdlib only)
# =============================================================================


def strip_comments_preserve_asm_memory(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals (incl. asm barriers) & line count."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
        elif ch == "'":
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == "'":
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j < 0:
                break
            out.append("\n")
            i = j + 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j < 0:
                out.append("\n" * src[i:].count("\n"))
                break
            out.append("\n" * src[i : j + 2].count("\n"))
            i = j + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_matching(src: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching `close_ch` for `src[open_pos] == open_ch`, skipping strings."""
    if open_pos < 0 or open_pos >= len(src) or src[open_pos] != open_ch:
        return -1
    depth = 0
    i = open_pos
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


@dataclass(frozen=True)
class ExtractedFunction:
    name: str
    decl_start: int
    name_pos: int
    header: str
    params: str
    body_start: int
    body_end: int
    body: str


def extract_function(clean_src: str, fn_name: str) -> Optional[ExtractedFunction]:
    """Extract function definition header, parameter list, and brace-balanced body."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean_src):
        lparen = m.end() - 1
        rparen = find_matching(clean_src, lparen, "(", ")")
        if rparen < 0:
            continue
        tail = clean_src[rparen + 1 :]
        mt = re.match(r"\s*(?:const\b\s*)?(?:noexcept\b\s*)?\{", tail)
        if not mt:
            continue
        lbrace = rparen + 1 + mt.end() - 1
        rbrace = find_matching(clean_src, lbrace, "{", "}")
        if rbrace < 0:
            continue
        # Walk back up to 500 chars to capture template<...> / __global__ / __launch_bounds__
        search_lo = max(0, m.start() - 500)
        prefix = clean_src[search_lo : m.start()]
        # Trim after the last closing brace or semicolon that precedes the declaration
        cut = max(prefix.rfind("}"), prefix.rfind(";"))
        decl_start = search_lo + cut + 1 if cut >= 0 else search_lo
        header = clean_src[decl_start : lbrace].strip()
        params = clean_src[lparen + 1 : rparen]
        body = clean_src[lbrace + 1 : rbrace]
        return ExtractedFunction(
            name=fn_name,
            decl_start=decl_start,
            name_pos=m.start(),
            header=header,
            params=params,
            body_start=lbrace + 1,
            body_end=rbrace,
            body=body,
        )
    return None


def is_inside_musa_build(clean_src: str, pos: int) -> bool:
    """Evaluate preprocessor #if/#elif/#else/#endif stack at `pos` for positive __MUSA_BUILD__ guard."""
    # Each stack frame is a bool: True iff this active branch requires __MUSA_BUILD__.
    stack: List[bool] = []
    cur = 0
    for line in clean_src.splitlines(keepends=True):
        if cur >= pos:
            break
        s = line.strip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)$", s)
            m_elif = re.match(r"#\s*elif\b(.*)$", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_if:
                kind, expr = m_if.group(1), m_if.group(2)
                if kind == "ifdef":
                    is_musa = bool(re.search(r"\b__MUSA_BUILD__\b", expr))
                elif kind == "ifndef":
                    is_musa = False
                else:
                    is_musa = bool(
                        re.search(r"\b__MUSA_BUILD__\b", expr)
                        and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                        and not re.search(r"!\s*__MUSA_BUILD__\b", expr)
                    )
                stack.append(is_musa)
            elif m_elif and stack:
                expr = m_elif.group(1)
                stack[-1] = bool(
                    re.search(r"\b__MUSA_BUILD__\b", expr)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
            elif m_else and stack:
                # Flip positive __MUSA_BUILD__ guard to False on #else branch.
                if stack[-1]:
                    stack[-1] = False
            elif m_endif and stack:
                stack.pop()
        cur += len(line)
    return any(stack)


def eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate integer C++ constant expression (stripping u/U/ULL suffixes)."""
    cleaned = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)\b", r"\1", expr.strip())
    cleaned = re.sub(r"\b(?:size_t|int|unsigned|uint32_t|int32_t)\s*\(([^()]+)\)", r"(\1)", cleaned)
    node = ast.parse(cleaned, mode="eval").body

    def _ev(nd: ast.AST) -> int:
        if isinstance(nd, ast.Constant) and isinstance(nd.value, int):
            return int(nd.value)
        if isinstance(nd, ast.Name):
            if nd.id in env:
                return int(env[nd.id])
            raise ValueError(f"Unknown symbol `{nd.id}` in `{expr}`")
        if isinstance(nd, ast.UnaryOp):
            v = _ev(nd.operand)
            if isinstance(nd.op, ast.UAdd):
                return +v
            if isinstance(nd.op, ast.USub):
                return -v
        if isinstance(nd, ast.BinOp):
            l, r = _ev(nd.left), _ev(nd.right)
            if isinstance(nd.op, ast.Add):
                return l + r
            if isinstance(nd.op, ast.Sub):
                return l - r
            if isinstance(nd.op, ast.Mult):
                return l * r
            if isinstance(nd.op, (ast.FloorDiv, ast.Div)):
                return l // r
            if isinstance(nd.op, ast.LShift):
                return l << r
            if isinstance(nd.op, ast.RShift):
                return l >> r
        raise ValueError(f"Unsupported AST in `{expr}`")

    return _ev(node)


_TYPE_SIZES: Dict[str, int] = {
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "bool": 1,
    "short": 2,
    "unsigned short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "long long": 8,
    "unsigned long long": 8,
    "uint2": 8,
    "float2": 8,
    "uint4": 16,
    "float4": 16,
    # Wave X2 zero-shuffle SMEM reduction union: three 512 B arms
    # (float f[128] / uint32_t u[128] / uint16_t u16[256]); anchored by
    # static_assert(sizeof(U4Red128Smem) == 512u) at
    # features/grouped-moe/src/imma_u4_experts.hip:149-154.
    "U4Red128Smem": 512,
}


def _eval_bool_expr(expr: str, env: Dict[str, int]) -> bool:
    """Evaluate a pure integer boolean C++ condition against the target env.

    Supports comparisons (==, !=, <, <=, >, >=, chained), &&/||/! and integer
    arithmetic operands. Unknown symbols raise ValueError so unsupported
    forms fail loudly instead of being silently mis-evaluated.
    """
    e = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)\b", r"\1", expr.strip())
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    node = ast.parse(e, mode="eval").body

    def _ev(nd: ast.AST):
        if isinstance(nd, ast.Constant) and isinstance(nd.value, (int, bool)):
            return nd.value
        if isinstance(nd, ast.Name):
            if nd.id in env:
                return int(env[nd.id])
            raise ValueError(f"Unknown symbol `{nd.id}` in condition `{expr}`")
        if isinstance(nd, ast.BoolOp):
            vals = [_ev(v) for v in nd.values]
            return all(vals) if isinstance(nd.op, ast.And) else any(vals)
        if isinstance(nd, ast.UnaryOp):
            v = _ev(nd.operand)
            if isinstance(nd.op, ast.Not):
                return not v
            if isinstance(nd.op, ast.USub):
                return -v
            if isinstance(nd.op, ast.UAdd):
                return +v
        if isinstance(nd, ast.Compare):
            left = _ev(nd.left)
            for op, comp in zip(nd.ops, nd.comparators):
                right = _ev(comp)
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                else:
                    raise ValueError(f"Unsupported comparison in `{expr}`")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(nd, ast.BinOp):
            l, r = _ev(nd.left), _ev(nd.right)
            if isinstance(nd.op, ast.Add):
                return l + r
            if isinstance(nd.op, ast.Sub):
                return l - r
            if isinstance(nd.op, ast.Mult):
                return l * r
            if isinstance(nd.op, (ast.FloorDiv, ast.Div)):
                return l // r
            if isinstance(nd.op, ast.Mod):
                return l % r
            if isinstance(nd.op, ast.LShift):
                return l << r
            if isinstance(nd.op, ast.RShift):
                return l >> r
        raise ValueError(f"Unsupported AST in condition `{expr}`")

    return bool(_ev(node))


def _split_top_level_ternary(expr: str) -> Optional[Tuple[str, str, str]]:
    """Split `cond ? then : else` at the outermost ternary operator."""
    depth = 0
    tdepth = 0
    qpos = -1
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch == "?":
            if qpos < 0:
                qpos = i
            tdepth += 1
        elif depth == 0 and ch == ":" and tdepth > 0:
            tdepth -= 1
            if tdepth == 0 and qpos >= 0:
                return expr[:qpos], expr[qpos + 1:i], expr[i + 1:]
    return None


def _eval_constexpr_expr(expr: str, env: Dict[str, int]) -> int:
    """Evaluate an integer constexpr expression, resolving nested ternaries."""
    parts = _split_top_level_ternary(expr.strip())
    if parts is not None:
        cond, then_expr, else_expr = parts
        branch = then_expr if _eval_bool_expr(cond, env) else else_expr
        return _eval_constexpr_expr(branch, env)
    return eval_int_expr(expr, env)


def _collect_constexpr_ints(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"\bconstexpr\s+(?:int|unsigned(?:\s+int)?|size_t)\s+(\w+)\s*=\s*([^;]+);", body):
        name, raw_expr = m.group(1), m.group(2).strip()
        # Handle ternaries with equality or comparison conditions, e.g.
        # `(R == 2) ? 2 : 4` and `(R <= 3) ? 2 : 4`, evaluated at the
        # target R in base_env (never a hardcoded stub).
        try:
            env[name] = _eval_constexpr_expr(raw_expr, env)
        except Exception:
            pass
    return env


def _sizeof_decl_block(block: str, env: Dict[str, int], is_union: bool) -> int:
    """Compute byte size of a struct/union body supporting nested struct/union and 1D/2D arrays."""
    sizes: List[int] = []
    i = 0
    n = len(block)
    while i < n:
        while i < n and block[i].isspace():
            i += 1
        if i >= n:
            break
        m_agg = re.match(r"(union|struct)\b\s*(?:\w+\s*)?\{", block[i:])
        if m_agg:
            kind = m_agg.group(1)
            lb = i + m_agg.end() - 1
            rb = find_matching(block, lb, "{", "}")
            if rb < 0:
                break
            inner_sz = _sizeof_decl_block(block[lb + 1 : rb], env, is_union=(kind == "union"))
            semi = block.find(";", rb + 1)
            tail = block[rb + 1 : semi] if semi >= 0 else ""
            mul = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mul *= eval_int_expr(dm.group(1), env)
            sizes.append(inner_sz * mul)
            i = (semi + 1) if semi >= 0 else n
            continue
        semi = block.find(";", i)
        if semi < 0:
            break
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        # Match `<type> <var> [dim1][dim2]...`
        m_field = re.match(
            r"(?:const\s+|volatile\s+)?((?:unsigned\s+|signed\s+)?(?:long\s+long|int|short|char)|[A-Za-z_]\w*)\s+(\w+)((?:\s*\[[^\]]+\])*)$",
            stmt,
        )
        if m_field:
            tname = re.sub(r"\s+", " ", m_field.group(1).strip())
            elem_sz = _TYPE_SIZES.get(tname, 4)
            mul = 1
            for dm in re.finditer(r"\[([^\]]+)\]", m_field.group(3)):
                mul *= eval_int_expr(dm.group(1), env)
            sizes.append(elem_sz * mul)
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def compute_static_smem_bytes(body: str, base_env: Dict[str, int]) -> int:
    """Compute total static `__shared__` memory bytes declared in kernel body."""
    env = _collect_constexpr_ints(body, base_env)
    total = 0
    i = 0
    n = len(body)
    for m in re.finditer(r"\b__shared__\b", body):
        pos = m.end()
        if pos < i:
            continue
        rest = body[pos:]
        m_agg = re.match(r"\s*(union|struct)\b\s*(?:\w+\s*)?\{", rest)
        if m_agg:
            kind = m_agg.group(1)
            lb = pos + m_agg.end() - 1
            rb = find_matching(body, lb, "{", "}")
            if rb < 0:
                continue
            semi = body.find(";", rb + 1)
            inner_sz = _sizeof_decl_block(body[lb + 1 : rb], env, is_union=(kind == "union"))
            tail = body[rb + 1 : semi] if semi >= 0 else ""
            mul = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mul *= eval_int_expr(dm.group(1), env)
            total += inner_sz * mul
            i = (semi + 1) if semi >= 0 else n
        else:
            semi = body.find(";", pos)
            if semi < 0:
                continue
            stmt = body[pos:semi].strip()
            total += _sizeof_decl_block(stmt + ";", env, is_union=False)
            i = semi + 1
    return total


def find_global_atomics(body: str) -> List[str]:
    return re.findall(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", body)


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ stack-allocated arrays inside a kernel body (causes LMEM spill)."""
    # Remove __shared__ union/struct/array declarations before scanning.
    scrubbed: List[str] = []
    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"\b__shared__\b", body[i:])
        if not m:
            scrubbed.append(body[i:])
            break
        scrubbed.append(body[i : i + m.start()])
        pos = i + m.end()
        m_agg = re.match(r"\s*(?:union|struct)\b\s*(?:\w+\s*)?\{", body[pos:])
        if m_agg:
            lb = pos + m_agg.end() - 1
            rb = find_matching(body, lb, "{", "}")
            semi = body.find(";", rb + 1) if rb >= 0 else -1
            i = (semi + 1) if semi >= 0 else n
        else:
            semi = body.find(";", pos)
            i = (semi + 1) if semi >= 0 else n
    text = "".join(scrubbed)
    found: List[str] = []
    pat = re.compile(
        r"\b(?:float|double|int|unsigned(?:\s+int)?|int8_t|uint8_t|int16_t|uint16_t|"
        r"int32_t|uint32_t|int64_t|uint64_t|half|__half|uint2|uint4|float2|float4)\s+"
        r"(\w+)\s*\[[^\]]+\]\s*(?:=|;)"
    )
    for m in pat.finditer(text):
        # Exclude `constexpr` / `static const` lookup tables if any, flag mutable stack arrays.
        line_start = text.rfind("\n", 0, m.start()) + 1
        prefix = text[line_start : m.start()]
        if re.search(r"\b(?:constexpr|__constant__)\b", prefix):
            continue
        found.append(m.group(0).strip())
    return found


def find_asm_memory_barriers(segment: str) -> List[int]:
    """Return start offsets of `asm [volatile] ("" ::: "memory")` compiler barriers."""
    pat = re.compile(r'\b(?:__)?asm(?:__)?\s+(?:volatile\s*)?\(\s*""\s*:\s*:\s*:\s*"memory"\s*\)')
    return [m.start() for m in pat.finditer(segment)]


def find_top_level_syncthreads(segment: str) -> List[int]:
    """Return offsets of unconditional convergent `__syncthreads()` in `segment`.

    Allows bare `{ ... }` scoping blocks, while rejecting `__syncthreads()` inside
    `if`/`else`/`for`/`while`/`switch` branches or loops (divergent or conditional).
    """
    positions: List[int] = []
    i = 0
    n = len(segment)
    # Stack tracks whether each open `{` belongs to a control-flow construct (True) or bare scope (False).
    ctrl_stack: List[bool] = []
    pending_ctrl_stmt = False
    while i < n:
        ch = segment[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if segment[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if segment[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        # Control-flow keywords with parenthesized conditions
        m_kw = re.match(r"\b(if|for|while|switch)\b", segment[i:])
        if m_kw:
            j = i + m_kw.end()
            # Handle `if constexpr (...)`
            m_ce = re.match(r"\s*constexpr\b", segment[j:])
            if m_kw.group(1) == "if" and m_ce:
                j += m_ce.end()
            while j < n and segment[j].isspace():
                j += 1
            if j < n and segment[j] == "(":
                rp = find_matching(segment, j, "(", ")")
                if rp >= 0:
                    pending_ctrl_stmt = True
                    i = rp + 1
                    continue
        m_else = re.match(r"\belse\b", segment[i:])
        if m_else:
            pending_ctrl_stmt = True
            i += m_else.end()
            continue
        if ch == "{":
            ctrl_stack.append(pending_ctrl_stmt)
            pending_ctrl_stmt = False
            i += 1
            continue
        if ch == "}":
            if ctrl_stack:
                ctrl_stack.pop()
            pending_ctrl_stmt = False
            i += 1
            continue
        if ch == ";":
            pending_ctrl_stmt = False
            i += 1
            continue
        m_sync = re.match(r"\b__syncthreads\s*\(\s*\)\s*;", segment[i:])
        if m_sync:
            if not any(ctrl_stack) and not pending_ctrl_stmt:
                positions.append(i)
            pending_ctrl_stmt = False
            i += m_sync.end()
            continue
        # Advance identifier or single punctuation char
        m_id = re.match(r"[A-Za-z_]\w*", segment[i:])
        if m_id:
            i += m_id.end()
        else:
            i += 1
    return positions


def has_unroll1_before(src: str, pos: int) -> bool:
    """Return True iff the immediately preceding non-empty line before `pos` is `#pragma unroll 1`."""
    prefix = src[:pos].rstrip()
    last_nl = prefix.rfind("\n")
    last_line = prefix[last_nl + 1 :].strip() if last_nl >= 0 else prefix.strip()
    return bool(re.fullmatch(r"#\s*pragma\s+unroll\s+1\b", last_line))


def extract_if_constexpr_branch(
    body: str, cond_regex: str, body_must_contain: Optional[str] = None
) -> Optional[Tuple[int, int, str, Optional[Tuple[int, int, str]]]]:
    """Extract `if constexpr (<cond>) { ... } [else { ... }]`.

    Returns `(then_start, then_end, then_body, else_tuple_or_None)`.
    """
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    for m in pat.finditer(body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not re.search(cond_regex, cond):
            continue
        rest = body[rp + 1 :]
        ml = re.match(r"\s*\{", rest)
        if not ml:
            continue
        lb = rp + 1 + ml.end() - 1
        rb = find_matching(body, lb, "{", "}")
        if rb < 0:
            continue
        then_body = body[lb + 1 : rb]
        if body_must_contain and not re.search(body_must_contain, then_body):
            continue
        else_info: Optional[Tuple[int, int, str]] = None
        me = re.match(r"\s*else\s*\{", body[rb + 1 :])
        if me:
            elb = rb + 1 + me.end() - 1
            erb = find_matching(body, elb, "{", "}")
            if erb >= 0:
                else_info = (elb + 1, erb, body[elb + 1 : erb])
        return (lb + 1, rb, then_body, else_info)
    return None


def extract_for_loop(
    body: str, header_regex: str
) -> Optional[Tuple[int, int, str, str, bool]]:
    """Find `for (<header>) { <body> }` matching `header_regex`.

    Returns `(for_start, body_end_after_rbrace, header, loop_body, has_unroll_1)`.
    """
    pat = re.compile(r"\bfor\s*\(")
    for m in pat.finditer(body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        hdr = body[lp + 1 : rp]
        if not re.search(header_regex, hdr):
            continue
        ml = re.match(r"\s*\{", body[rp + 1 :])
        if not ml:
            continue
        lb = rp + 1 + ml.end() - 1
        rb = find_matching(body, lb, "{", "}")
        if rb < 0:
            continue
        return (m.start(), rb + 1, hdr, body[lb + 1 : rb], has_unroll1_before(body, m.start()))
    return None


def iter_calls(segment: str, fn_name: str) -> List[Tuple[int, int, str]]:
    """Return `(start, end_after_rparen, args_str)` for each call `fn_name(...)`."""
    out: List[Tuple[int, int, str]] = []
    for m in re.finditer(rf"\b{re.escape(fn_name)}\s*\(", segment):
        lp = m.end() - 1
        rp = find_matching(segment, lp, "(", ")")
        if rp >= 0:
            out.append((m.start(), rp + 1, segment[lp + 1 : rp]))
    return out


def split_top_level_commas(s: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    angle = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "<" and depth == 0:
            angle += 1
        elif ch == ">" and depth == 0 and angle > 0:
            angle -= 1
        elif ch == "," and depth == 0 and angle == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def extract_kernel_launches(body: str) -> List[Dict[str, object]]:
    """Extract all CUDA/HIP/MUSA `kernel[<tpl>]<<<cfg>>>(...)` launches from `body`."""
    launches: List[Dict[str, object]] = []
    for m in re.finditer(r"<<<", body):
        cfg_start = m.end()
        cfg_end = body.find(">>>", cfg_start)
        if cfg_end < 0:
            continue
        cfg = body[cfg_start:cfg_end].strip()
        # Walk backwards across optional `<...>` template args and identifier
        p = m.start() - 1
        while p >= 0 and body[p].isspace():
            p -= 1
        tpl = ""
        if p >= 0 and body[p] == ">":
            ad = 0
            q = p
            while q >= 0:
                if body[q] == ">":
                    ad += 1
                elif body[q] == "<":
                    ad -= 1
                    if ad == 0:
                        tpl = body[q + 1 : p].strip()
                        p = q - 1
                        break
                q -= 1
        while p >= 0 and body[p].isspace():
            p -= 1
        end_id = p + 1
        while p >= 0 and (body[p].isalnum() or body[p] == "_"):
            p -= 1
        name = body[p + 1 : end_id]
        if name:
            launches.append({"name": name, "tpl": tpl, "cfg": cfg, "pos": p + 1})
    return launches


# =============================================================================
# Part 2: Wave M10-O1 + M10-O2 Static Contract Auditor (R1..R5)
# =============================================================================


def _extract_lambda_params(body: str, lambda_name: str) -> Optional[Tuple[str, str]]:
    """Extract `(params, lambda_body)` for `auto <lambda_name> = [...](params) { body };`."""
    m = re.search(rf"\bauto\s+{re.escape(lambda_name)}\s*=\s*\[[^\]]*\]\s*\(", body)
    if not m:
        return None
    lp = m.end() - 1
    rp = find_matching(body, lp, "(", ")")
    if rp < 0:
        return None
    ml = re.match(r"\s*\{", body[rp + 1 :])
    if not ml:
        return None
    lb = rp + 1 + ml.end() - 1
    rb = find_matching(body, lb, "{", "}")
    if rb < 0:
        return None
    return (body[lp + 1 : rp], body[lb + 1 : rb])


def _extract_launch_bounds(header: str) -> Optional[Tuple[int, Optional[int]]]:
    m = re.search(r"__launch_bounds__\s*\(([^)]+)\)", header)
    if not m:
        return None
    parts = split_top_level_commas(m.group(1))
    try:
        t = eval_int_expr(parts[0], {})
    except Exception:
        return None
    b = None
    if len(parts) >= 2:
        try:
            b = eval_int_expr(parts[1], {})
        except Exception:
            b = None
    return (t, b)


def _check_wmax_wsum_not_union_aliased(body: str) -> bool:
    """Return True iff `s_wmax` and `s_wsum` are NOT declared inside the same `union` block."""
    for m in re.finditer(r"\b__shared__\s+union\b[^{]*\{", body):
        lb = m.end() - 1
        rb = find_matching(body, lb, "{", "}")
        if rb > lb:
            ub = body[lb + 1 : rb]
            if re.search(r"\bs_wmax\b", ub) and re.search(r"\bs_wsum\b", ub):
                return False
    return True


def audit_r1_r2_o1_dedup_gu(clean: str) -> List[str]:
    """Audit R1 (INLINE_TOP8 unroll1) and R2 (R==2 single-ptr + epilogue shrink + m8a1 fence)."""
    errs: List[str] = []
    kname = "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
    fn = extract_function(clean, kname)
    if fn is None:
        return [f"R1_GU_MISSING: `{kname}` not found"]

    if not is_inside_musa_build(clean, fn.name_pos):
        errs.append(f"R2_M8A1_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
    if find_global_atomics(fn.body):
        errs.append(f"R2_M8A1_ATOMIC: `{kname}` violates mp_21 0-atomic law")
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        errs.append(f"R2_M8A1_LMEM: `{kname}` declares local stack array(s) {lmem}")

    for inline_t8 in (0, 1):
        smem = compute_static_smem_bytes(fn.body, {"R": 2, "HAS_SHARED": 1, "INLINE_TOP8": inline_t8})
        if smem <= 0 or smem > 2112:
            errs.append(f"R2_M8A1_SMEM_OVER_2112: INLINE_TOP8={inline_t8} static SMEM={smem} B > 2,112 B")

    # Legacy kSubR mapping must be evaluated at the target R (never stubbed):
    # R=3 -> 2 (rows=3 extension), R=4 -> 4. The legacy `(R == 2) ? 2 : 4`
    # form and wrong bounds such as `(R <= 2)` / `(R <= 4)` are killed here.
    for r_val, exp_ksubr in ((3, 2), (4, 4)):
        kenv = _collect_constexpr_ints(fn.body, {"R": r_val, "HAS_SHARED": 1, "INLINE_TOP8": 0})
        if kenv.get("kSubR") != exp_ksubr:
            errs.append(f"R2_KSUBR_LEGACY_MAPPING: R={r_val} kSubR={kenv.get('kSubR')}, expected {exp_ksubr}")

    # ---- R1: INLINE_TOP8 both R==2 and R==4 `for (int j = 0; j < 8; ++j)` need `#pragma unroll 1` ----
    it8 = extract_if_constexpr_branch(fn.body, r"\bINLINE_TOP8\b")
    if it8 is None:
        errs.append("R1_INLINE_TOP8_MISSING: missing `if constexpr (INLINE_TOP8)` branch")
    else:
        _, _, it8_body, _ = it8
        r2_rt = extract_if_constexpr_branch(it8_body, r"\bR\s*==\s*2\b")
        if r2_rt is None:
            errs.append("R1_INLINE_TOP8_R2_MISSING: missing `if constexpr (R == 2)` inside INLINE_TOP8")
        else:
            _, _, r2_rt_body, r4_rt_else = r2_rt
            j_r2 = extract_for_loop(r2_rt_body, r"\bj\s*<\s*8\b")
            if j_r2 is None:
                errs.append("R1_INLINE_TOP8_R2_LOOP_MISSING: missing `for (... j < 8 ...)` in INLINE_TOP8 R==2")
            elif not j_r2[4]:
                errs.append("R1_INLINE_TOP8_R2_NO_UNROLL1: INLINE_TOP8 R==2 `j < 8` loop missing `#pragma unroll 1`")

            if r4_rt_else is None:
                errs.append("R1_INLINE_TOP8_R4_MISSING: missing R==4 `else` branch inside INLINE_TOP8")
            else:
                j_r4 = extract_for_loop(r4_rt_else[2], r"\bj\s*<\s*8\b")
                if j_r4 is None:
                    errs.append("R1_INLINE_TOP8_R4_LOOP_MISSING: missing `for (... j < 8 ...)` in INLINE_TOP8 R==4")
                elif not j_r4[4]:
                    errs.append("R1_INLINE_TOP8_R4_NO_UNROLL1: INLINE_TOP8 R==4 `j < 8` loop missing `#pragma unroll 1`")

    # ---- R2.1: `dp_u4_r2` single SMEM base pointer (eliminate redundant xp1 VGPR) ----
    dp_info = _extract_lambda_params(fn.body, "dp_u4_r2")
    if dp_info is None:
        errs.append("R2_DP_U4_R2_MISSING: missing `dp_u4_r2` lambda")
    else:
        dp_params_raw, dp_body = dp_info
        dp_params = split_top_level_commas(dp_params_raw)
        ptr_params = [p for p in dp_params if "*" in p]
        if len(ptr_params) != 1:
            errs.append(
                f"R2_DP_U4_R2_DUAL_PTR: `dp_u4_r2` must take exactly 1 SMEM pointer param (got {len(ptr_params)}: {ptr_params})"
            )
        else:
            # Extract pointer param identifier
            pm = re.search(r"(\w+)\s*$", ptr_params[0])
            pname = pm.group(1) if pm else "xp"
            if not re.search(rf"\b{re.escape(pname)}\s*\[\s*(?:256\s*\+\s*\w+|\w+\s*\+\s*256)\s*\]", dp_body):
                errs.append(
                    f"R2_DP_U4_R2_NO_256_STRIDE: single-ptr `dp_u4_r2` must index row-1 at `{pname}[256 + off]`"
                )
            if not re.search(
                rf"\b{re.escape(pname)}\s*\[\s*(?:256\s*\+\s*\w+\s*\+\s*4|\w+\s*\+\s*256\s*\+\s*4|260\s*\+\s*\w+|\w+\s*\+\s*260)\s*\]",
                dp_body,
            ):
                errs.append(
                    f"R2_DP_U4_R2_NO_256_HI_STRIDE: single-ptr `dp_u4_r2` must index hi-nibble row-1 at `{pname}[256 + off + 4]`"
                )

    # ---- R2.2..R2.5: Main `if constexpr (R == 2)` K-loop & epilogue ----
    r2_info = extract_if_constexpr_branch(fn.body, r"\bR\s*==\s*2\b", body_must_contain=r"\bdp_u4_r2\b")
    if r2_info is None:
        return errs + ["R2_NO_R2_BRANCH: missing main `if constexpr (R == 2)` branch"]
    r2_start, _, r2_body, _ = r2_info

    pass_loop = extract_for_loop(r2_body, r"\bpass\s*<\s*2\b")
    if pass_loop is None:
        return errs + ["R2_M8A1_NO_PASS_LOOP: missing `for (int pass = 0; pass < 2; ++pass)`"]
    p_start, p_end, _, p_body, p_u1 = pass_loop
    if not p_u1:
        errs.append("R2_M8A1_PASS_NO_UNROLL1: R==2 `pass < 2` loop missing `#pragma unroll 1`")

    stripes = re.search(r"\bconstexpr\s+int\s+stripes\s*=\s*SPLIT_PROJ\s*\?\s*(\d+)\s*:\s*(\d+)\s*;", r2_body[:p_start])
    k_bound = "stripes" if stripes else "4"
    if stripes and stripes.groups() != ("8", "4"):
        errs.append("R2_M8A1_BAD_K_ADVANCE_WGP: split/default passes must visit 8/4 stripes")
    k_loop = extract_for_loop(p_body, rf"\bk\s*<\s*{k_bound}\b")
    if k_loop is None:
        return errs + [f"R2_M8A1_NO_K_LOOP: missing `for (int k = 0; k < {k_bound}; ++k)`"]
    _, _, _, k_body, k_u1 = k_loop
    if not k_u1:
        errs.append("R2_M8A1_K_NO_UNROLL1: R==2 `k < 4` loop missing `#pragma unroll 1`")

    pre_pass = r2_body[:p_start]
    post_kloop = r2_body[p_end:]

    # Verify dp_u4_r2 calls in k-loop pass 5 args (single ptr) + asm barrier between g reload & u
    dp_calls = iter_calls(k_body, "dp_u4_r2")
    if len(dp_calls) != 2:
        errs.append(f"R2_M8A1_DP_CALL_COUNT: expected 2 `dp_u4_r2` calls in k-loop, got {len(dp_calls)}")
    else:
        for idx, (_, _, args_str) in enumerate(dp_calls):
            if len(split_top_level_commas(args_str)) != 5:
                errs.append(
                    f"R2_DP_U4_R2_DUAL_PTR_CALL_{idx}: `dp_u4_r2` call must pass 5 args (single SMEM ptr), got `{args_str}`"
                )
        g_call, u_call = dp_calls[0], dp_calls[1]
        between = k_body[g_call[1] : u_call[0]]
        asms = find_asm_memory_barriers(between)
        g_reloads = [m.end() for m in re.finditer(r"\bg\s*=\s*wgp\s*\[\s*0\s*\]", between)]
        if not asms:
            errs.append('R2_M8A1_MISSING_ASM_BARRIER: missing `asm volatile("" ::: "memory")` between g and u')
        elif g_reloads and asms[-1] < max(g_reloads):
            errs.append("R2_M8A1_ASM_BEFORE_G_RELOAD: asm memory barrier must sit AFTER `g = wgp[0]` reload")

    # Pre-loop priming + advancing ptr + m8a1/m5a2/l5/cdm9f-v2 compatibility
    u_prime = r"\bu\s*=\s*(?:SPLIT_PROJ\s*\?\s*uint4\{\}\s*:\s*)?wup\s*\[\s*0\s*\]"
    g_primed = bool(re.search(r"\bg\s*=\s*wgp\s*\[\s*0\s*\]", pre_pass))
    u_primed = bool(re.search(u_prime, pre_pass))
    u_inloop_load = bool(re.search(r"\b(?:const\s+)?uint4\s+u\s*=\s*wup\s*\[\s*0\s*\]", k_body))
    if not (g_primed and (u_primed or u_inloop_load)):
        errs.append("R2_M8A1_NO_PRIMING: missing pre-loop `g = wgp[0]` and `u = wup[0]` (or in-loop `const uint4 u = wup[0]`)")
    for ptr in ("wgp", "wup"):
        for idx_m in re.finditer(rf"\b{ptr}\s*\[\s*([^\]]+)\]", k_body):
            if idx_m.group(1).strip() not in ("0", "0u", "0U"):
                errs.append(f"R2_M8A1_NONZERO_PTR_IDX: `{ptr}[{idx_m.group(1).strip()}]` inside k-loop")
        ptr_bound = k_bound if ptr == "wgp" else "4"
        short_guard = r"|k\s*<\s*3" if ptr_bound == "4" else ""
        require_reload = (ptr == "wgp") or u_primed
        reload_tail = rf"[^}}]*=\s*{ptr}\s*\[\s*0\s*\]" if require_reload else ""
        inc_k = re.search(
            rf"if\s*\(\s*(?:k\s*\+\s*1\s*<\s*{ptr_bound}{short_guard})\s*\)\s*\{{[^}}]*\b{ptr}\s*\+=\s*([^;]+);{reload_tail}",
            k_body,
        )
        if inc_k is None or eval_int_expr(inc_k.group(1), {}) != 256:
            errs.append(f"R2_M8A1_BAD_K_ADVANCE_{ptr.upper()}: missing `if (k + 1 < 4) {{ {ptr} += 256u; ... }}`")
        inc_p = re.search(
            rf"else\s+if\s*\(\s*pass\s*==\s*0\s*\)\s*\{{[^}}]*\b{ptr}\s*\+=\s*([^;]+);{reload_tail}",
            k_body,
        )
        if inc_p is None:
            errs.append(f"R2_M8A1_MISSING_PASS_ADVANCE_{ptr.upper()}: missing `else if (pass == 0)` {ptr} advance")
        else:
            rhs = inc_p.group(1)
            try:
                step_p = eval_int_expr(rhs, {"stripes": 4} if stripes else {})
                split_step = eval_int_expr(rhs, {"stripes": 8}) if stripes and ptr == "wgp" else None
            except Exception:
                step_p = -1
                split_step = None
            if step_p != 1280:
                errs.append(f"R2_M8A1_WRONG_PASS_STEP_{ptr.upper()}: expected +1280, got `{rhs.strip()}` ({step_p})")
            if stripes and ptr == "wgp":
                if split_step != 256:
                    errs.append(f"R2_M8A1_WRONG_PASS_STEP_WGP: split path must advance one stripe, got {split_step}")
            elif not stripes and not re.search(r"8u?\s*\*\s*256u?", rhs):
                errs.append(f"R2_M8A1_PASS_LITERAL_{ptr.upper()}: `{rhs.strip()}` must retain `8u * 256u` literal")

    # Park `s_ti[0] = eid`, `s_ti[1] = dt_sub`, `s_ti[2] = m_sub` under `if (tid == 0)` with WAR + RAW syncs
    sti_w0 = re.search(r"\bs_ti\s*\[\s*0\s*\]\s*=\s*([^;]+);", pre_pass)
    sti_w1 = re.search(r"\bs_ti\s*\[\s*1\s*\]\s*=\s*([^;]+);", pre_pass)
    sti_w2 = re.search(r"\bs_ti\s*\[\s*2\s*\]\s*=\s*([^;]+);", pre_pass)
    if sti_w0 is None or sti_w1 is None:
        errs.append("R2_STI01_PARK_MISSING: R==2 must park `eid` and `dt_sub` into `s_ti[0..1]`")
    if sti_w2 is None:
        errs.append("R2_STI2_MSUB_MISSING: R==2 must park `m_sub` (or `cnt`) into `s_ti[2]` before K-loop")
    if sti_w0 and sti_w1 and sti_w2:
        if "eid" not in sti_w0.group(1) or "dt_sub" not in sti_w1.group(1):
            errs.append("R2_STI01_BAD_VALUES: expected `s_ti[0] = eid` and `s_ti[1] = dt_sub`")
        if not re.search(r"\b(?:m_sub|cnt|row_cnt)\b", sti_w2.group(1)):
            errs.append(f"R2_STI2_BAD_VALUE: expected `s_ti[2] = m_sub` (or row count), got `{sti_w2.group(0)}`")

        first_w = min(sti_w0.start(), sti_w1.start(), sti_w2.start())
        last_w = max(sti_w0.end(), sti_w1.end(), sti_w2.end())
        tid0_ok = False
        for tm in re.finditer(r"\bif\s*\(\s*tid\s*==\s*0\s*\)\s*\{", pre_pass):
            tb_end = find_matching(pre_pass, tm.end() - 1, "{", "}")
            if tm.end() <= first_w and last_w <= tb_end:
                tid0_ok = True
                break
        if not tid0_ok:
            errs.append("R2_STI_NO_TID0_GUARD: `s_ti[0..2]` writes must be guarded by `if (tid == 0) { ... }`")

        # WAR check: convergent `__syncthreads()` strictly between last dedup `s_ti[...]` read and `s_ti[0..2]` write
        before_r2 = fn.body[:r2_start]
        dedup_reads = [m.end() for m in re.finditer(r"\bs_ti\s*\[", before_r2)]
        last_sti_read_abs = dedup_reads[-1] if dedup_reads else 0
        pre_r2_syncs = find_top_level_syncthreads(fn.body[last_sti_read_abs:r2_start])
        in_r2_syncs = find_top_level_syncthreads(pre_pass[:first_w])
        if not pre_r2_syncs and not in_r2_syncs:
            errs.append(
                "R2_STI_WAR_RACE: FATAL WAR RACE! `s_ti[0..2]` overwritten with zero convergent `__syncthreads()` "
                "after dedup `s_ti[...]` reads!"
            )
        if not find_top_level_syncthreads(r2_body[last_w:]):
            errs.append("R2_STI_RAW_NO_SYNC: missing convergent `__syncthreads()` between `s_ti[0..2]` write and epilogue")

    # Cross-K-loop scalar shrink: forbid `half`/`lt`/`k4`/`kt_beg`/`is_sh` inside K-loop,
    # and forbid carrying BOTH `m_sub` and `has1` simultaneously across K-loop (wasted VGPR).
    leaked_k = [v for v in ("half", "lt", "k4", "kt_beg", "is_sh") if re.search(rf"\b{v}\b", p_body)]
    if re.search(r"\bm_sub\b", p_body) and re.search(r"\bhas1\b", p_body):
        leaked_k.append("m_sub+has1_both")
    if leaked_k:
        errs.append(f"R2_KLOOP_LIVE_VAR_LEAK: R==2 K-loop references {leaked_k} (must keep single predicate & precomputed `ko_base`)")

    # Post-K-loop recompute + epilogue local `ep_is_sh` & `ep_has1` (no outer `is_sh`/`m_sub`)
    recomp_half = re.search(r"\b(?:const\s+)?int\s+half\s*=\s*tid\s*>>\s*7\s*;", post_kloop)
    recomp_lt = re.search(r"\b(?:const\s+)?int\s+lt\s*=\s*tid\s*&\s*127\s*;", post_kloop)
    recomp_k4 = re.search(r"\b(?:const\s+)?int\s+k4\s*=\s*(?:lt|tid)\s*&\s*3\s*;", post_kloop)
    ep_m = re.search(r"\bif\s*\(\s*half\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*\{", post_kloop)
    if not (recomp_half and recomp_lt and recomp_k4 and ep_m):
        errs.append("R2_M8A1_EPILOGUE_RECOMPUTE: missing post-kloop `half`/`lt`/`k4` recompute or `if (half == 0 && k4 == 0)`")
    else:
        ep_close = find_matching(post_kloop, ep_m.end() - 1, "{", "}")
        ep_blk = post_kloop[ep_m.end() : ep_close] if ep_close > 0 else ""
        # Require reloading s_ti[0], s_ti[1], s_ti[2]
        for idx in (0, 1, 2):
            if not re.search(rf"\bs_ti\s*\[\s*{idx}\s*\]", ep_blk):
                errs.append(f"R2_EPILOGUE_NO_STI{idx}_RELOAD: epilogue must reload `s_ti[{idx}]`")
        # Require local recomputation of `HAS_SHARED && ... blockIdx.y ... == (0|rr)`
        if not re.search(r"\bHAS_SHARED\s*&&\s*\(?\s*(?:int\s*\(\s*)?blockIdx\.y\s*\)?\s*==\s*(?:0|rr)\s*\)?", ep_blk):
            errs.append("R2_EPILOGUE_NO_LOCAL_IS_SH: epilogue must locally recompute `HAS_SHARED && (int(blockIdx.y) == 0|rr)`")
        # Forbid referencing outer `is_sh` (unless locally redeclared as `bool is_sh = HAS_SHARED && ...`)
        local_redecl_is_sh = re.search(
            r"\b(?:const\s+)?bool\s+is_sh\s*=\s*HAS_SHARED\s*&&", ep_blk
        )
        if re.search(r"\bis_sh\b", ep_blk) and not local_redecl_is_sh:
            errs.append("R2_EPILOGUE_STALE_IS_SH: epilogue references outer `is_sh` instead of locally recomputed `ep_is_sh`")
        # Forbid referencing outer `m_sub`/`has1`/`eid`/`dt_sub`/`dst_pack`/`tok_pack`
        if re.search(r"\bm_sub\b", ep_blk) or re.search(r"\bhas1\b", ep_blk):
            errs.append(
                "R2_EPILOGUE_STALE_MSUB: epilogue references outer `m_sub`/`has1` instead of reloading `s_ti[2] >= 2`"
            )
        stale_other = [v for v in ("eid", "dt_sub", "dst_pack", "tok_pack") if re.search(rf"\b{v}\b", ep_blk)]
        if stale_other:
            errs.append(f"R2_EPILOGUE_STALE_SCALARS: epilogue references cross-loop {stale_other}")

    return errs


def audit_r3_subr2_gu(clean: str) -> List[str]:
    """Audit R3 (`imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, HAS_SHARED>`)."""
    errs: List[str] = []
    kname = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
    fn = extract_function(clean, kname)
    if fn is None:
        return [f"R3_SUBR2_GU_MISSING: `{kname}` not found"]

    if not is_inside_musa_build(clean, fn.name_pos):
        errs.append(f"R3_SUBR2_GU_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
    if "__global__" not in fn.header:
        errs.append(f"R3_SUBR2_GU_NOT_GLOBAL: `{kname}` missing `__global__`")
    lb = _extract_launch_bounds(fn.header)
    if lb != (256, 4):
        errs.append(f"R3_SUBR2_GU_LAUNCH_BOUNDS: expected `__launch_bounds__(256, 4)`, got {lb}")

    # `static_assert(R == 3 || R == 4 || R == 8)` (rows=3 extension; forbid R == 2)
    sa_m = re.search(r"\bstatic_assert\s*\(([^;]+)\)\s*;", fn.body)
    if sa_m is None:
        errs.append("R3_SUBR2_GU_STATIC_ASSERT: missing `static_assert(R == 3 || R == 4 || R == 8)`")
    else:
        sa_cond = split_top_level_commas(sa_m.group(1))[0]
        if not (
            re.search(r"\bR\s*==\s*3\b", sa_cond)
            and re.search(r"\bR\s*==\s*4\b", sa_cond)
            and re.search(r"\bR\s*==\s*8\b", sa_cond)
            and not re.search(r"\bR\s*==\s*2\b", sa_cond)
        ):
            errs.append(f"R3_SUBR2_GU_STATIC_ASSERT: expected `R == 3 || R == 4 || R == 8`, got `{sa_cond}`")

    # kSubR == 2 (if declared)
    ksub_m = re.search(r"\bconstexpr\s+int\s+kSubR\s*=\s*([^;]+);", fn.body)
    if ksub_m is not None:
        try:
            if eval_int_expr(ksub_m.group(1), {}) != 2:
                errs.append(f"R3_SUBR2_GU_KSUBR: expected `kSubR == 2`, got `{ksub_m.group(1).strip()}`")
        except Exception:
            errs.append(f"R3_SUBR2_GU_KSUBR: non-constant kSubR `{ksub_m.group(1).strip()}`")

    if find_global_atomics(fn.body):
        errs.append(f"R3_SUBR2_GU_ATOMIC: `{kname}` violates mp_21 0-atomic law")
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        errs.append(f"R3_SUBR2_GU_LMEM: `{kname}` declares local stack array(s) {lmem}")

    # Static SMEM bounds: R=4 <= 2,176 B, R=8 <= 2,304 B (<= 3,072 B cliff)
    for r_val, limit in ((3, 2176), (4, 2176), (8, 2304)):
        smem = compute_static_smem_bytes(fn.body, {"R": r_val, "HAS_SHARED": 1})
        if smem <= 0 or smem > limit or smem > 3072:
            errs.append(f"R3_SUBR2_GU_SMEM_R{r_val}: static SMEM={smem} B exceeds {limit} B (3 KiB cliff)")

    # 64-bit `dst_pack` & `tok_pack` (required for R=8, cnt in 5..8 -> shifts up to 48..56)
    u64_decls = re.findall(r"\buint64_t\b([^;]+);", fn.body)
    u64_decl_text = " ; ".join(u64_decls)
    for pk in ("dst_pack", "tok_pack"):
        if not re.search(rf"\b{pk}\b", u64_decl_text):
            errs.append(f"R3_SUBR2_GU_PACK_NOT_U64: `{pk}` must be declared `uint64_t` for R=8 (cnt up to 8)")

    # Outer chunk loop `for (int off = 0; off < cnt; off += 2/kSubR)`
    off_loop = extract_for_loop(fn.body, r"\boff\s*<\s*cnt\b")
    if off_loop is None:
        return errs + ["R3_SUBR2_GU_NO_OFF_LOOP: missing outer `for (int off = 0; off < cnt; off += kSubR/2)`"]
    off_start, _, off_hdr, off_body, off_u1 = off_loop
    if not off_u1:
        errs.append("R3_SUBR2_GU_OFF_NO_UNROLL1: outer `off < cnt` loop missing `#pragma unroll 1`")
    if not re.search(r"\boff\s*\+=\s*(?:2|kSubR)\b", off_hdr):
        errs.append(f"R3_SUBR2_GU_OFF_STEP: outer loop must step by 2/kSubR, got `{off_hdr}`")

    # s_ti residency safety: after initial `s_ti[tid] = ...` load, any write to `s_ti[...]` MUST
    # occur strictly after all dedup `s_ti[...]` reads AND after an unconditional convergent `__syncthreads()`.
    before_off = fn.body[:off_start]
    # Find end of initial `if (!is_sh) { ... s_ti[tid] = ...; __syncthreads(); }` load block
    init_load = re.search(r"\bs_ti\s*\[\s*tid\s*\]\s*=(?!=)", before_off)
    scan_from = init_load.end() if init_load else 0
    # Any write `s_ti[...] = ...` (excluding `==`) after initial load:
    extra_sti_writes = list(re.finditer(r"\bs_ti\s*\[[^\]]+\]\s*=(?!=)", fn.body[scan_from:]))
    if extra_sti_writes:
        first_w_abs = scan_from + extra_sti_writes[0].start()
        dedup_reads = [
            m.end()
            for m in re.finditer(r"\bs_ti\s*\[[^\]]+\]", fn.body[scan_from:first_w_abs])
            if not re.match(r"\s*=(?!=)", fn.body[scan_from + m.end() :])
        ]
        last_read_abs = (scan_from + dedup_reads[-1]) if dedup_reads else scan_from
        # Also verify no dedup reads happen AFTER the extra write (skipping write sites themselves)
        later_reads = [
            m.start()
            for m in re.finditer(r"\bs_ti\s*\[[^\]]+\]", fn.body[first_w_abs:off_start])
            if not re.match(r"\s*=(?!=)", fn.body[first_w_abs + m.end() :])
        ]
        if later_reads or not find_top_level_syncthreads(fn.body[last_read_abs:first_w_abs]):
            errs.append(
                "R3_SUBR2_GU_STI_UNSAFE_WRITE: `s_ti[...]` overwritten before dedup completes or without convergent WAR `__syncthreads()`"
            )

    # A weight base outside the chunk loop must not advance across chunks.
    outer_wptrs = re.findall(
        r"\bconst\s+uint4\s*\*\s*(?:const\s+)?(\w+)\s*=[^;]*\breinterpret_cast\s*<\s*const\s+uint4\s*\*\s*>",
        before_off,
    )
    for ptr in outer_wptrs:
        if re.search(rf"\b{re.escape(ptr)}\s*(?:\+=|-=|=(?!=))|\+\+\s*{re.escape(ptr)}\b|\b{re.escape(ptr)}\s*\+\+", off_body):
            errs.append(f"R3_SUBR2_GU_MUTATES_OUTER_WGP: weight base `{ptr}` changes across chunks")

    # Locate the tile loop to check the pass transition and barriers.
    pass_loop = extract_for_loop(off_body, r"\bpass\s*<\s*2\b")
    if pass_loop is None:
        return errs + ["R3_SUBR2_GU_NO_PASS_LOOP: missing `for (int pass = 0; pass < 2; ++pass)` inside `off` loop"]
    p_start, p_end, _, p_body, p_u1 = pass_loop
    if not p_u1:
        errs.append("R3_SUBR2_GU_PASS_NO_UNROLL1: `pass < 2` loop missing `#pragma unroll 1`")

    k_loop = extract_for_loop(p_body, r"\bk\s*<")
    if k_loop is None:
        return errs + ["R3_SUBR2_GU_NO_K_LOOP: missing tile loop inside the pass loop"]
    _, k_end, _, k_body, k_u1 = k_loop
    if not k_u1:
        errs.append("R3_SUBR2_GU_K_NO_UNROLL1: tile loop missing `#pragma unroll 1`")

    pre_pass = off_body[:p_start]
    post_pass = off_body[p_end:]

    # Compiler GVN barrier between g and u inside k-loop
    dp_calls = iter_calls(k_body, "dp_u4_r2")
    if len(dp_calls) != 2:
        errs.append(f"R3_SUBR2_GU_DP_CALL_COUNT: expected 2 `dp_u4_r2` calls in k-loop, got {len(dp_calls)}")
    else:
        between = k_body[dp_calls[0][1] : dp_calls[1][0]]
        if not find_asm_memory_barriers(between):
            errs.append('R3_SUBR2_GU_MISSING_ASM_BARRIER: missing `asm volatile("" ::: "memory")` between g and u')

    # Convergent barriers:
    # (a) sm.sx load RAW barrier before pass loop
    if not find_top_level_syncthreads(pre_pass):
        errs.append("R3_SUBR2_GU_MISSING_SX_LOAD_SYNC: missing convergent `__syncthreads()` after `sm.sx` load")
    # (b) pass == 0 page swap requires TWO convergent `__syncthreads()` (WAR before write, RAW after write)
    m_p0 = re.search(r"\bif\s*\(\s*pass\s*==\s*0\s*\)\s*\{", p_body[k_end:])
    if m_p0 is None:
        errs.append("R3_SUBR2_GU_PASS0_SWAP_MISSING: missing `if (pass == 0)` sm.sx page swap")
    else:
        lb = k_end + m_p0.end() - 1
        rb = find_matching(p_body, lb, "{", "}")
        p0_blk = p_body[lb + 1 : rb] if rb > lb else ""
        p0_syncs = find_top_level_syncthreads(p0_blk)
        sx_write = re.search(r"\bsm\.sx\s*\[", p0_blk)
        if len(p0_syncs) < 2 or sx_write is None or not (p0_syncs[0] < sx_write.start() and p0_syncs[-1] > sx_write.start()):
            errs.append(
                "R3_SUBR2_GU_PASS0_SYNC_MISSING: `if (pass == 0)` page swap requires convergent `__syncthreads()` BOTH before and after writing `sm.sx`"
            )
    # (c) sm.sx -> sm.sp WAR + sm.sp RAW barriers in post_pass
    post_syncs = find_top_level_syncthreads(post_pass)
    sp_write = re.search(r"\bsm\.sp\.sp_[gu]\s*\[", post_pass)
    if len(post_syncs) < 2 or sp_write is None or not (post_syncs[0] < sp_write.start() and post_syncs[-1] > sp_write.start()):
        errs.append(
            "R3_SUBR2_GU_SP_BARRIER_MISSING: post-pass requires convergent WAR `__syncthreads()` before `sm.sp` write and RAW `__syncthreads()` after"
        )
    # (d) Inter-chunk WAR barrier `if (off + kSubR < cnt) __syncthreads();` (or `off + 2 < cnt`)
    if not re.search(
        r"\bif\s*\(\s*(?:off\s*\+\s*(?:kSubR|2)\s*<\s*cnt|(?:kSubR|2)\s*\+\s*off\s*<\s*cnt)\s*\)\s*(?:\{\s*)?__syncthreads\s*\(\s*\)\s*;",
        post_pass,
    ):
        errs.append(
            "R3_SUBR2_GU_MISSING_INTER_CHUNK_SYNC: missing convergent inter-chunk WAR barrier `if (off + kSubR < cnt) __syncthreads();`"
        )

    return errs


def audit_r4_subr2_down(clean: str) -> List[str]:
    """Audit R4 (`imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, HAS_SHARED>`)."""
    errs: List[str] = []
    kname = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
    fn = extract_function(clean, kname)
    if fn is None:
        return [f"R4_SUBR2_DOWN_MISSING: `{kname}` not found"]

    if not is_inside_musa_build(clean, fn.name_pos):
        errs.append(f"R4_SUBR2_DOWN_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
    if "__global__" not in fn.header:
        errs.append(f"R4_SUBR2_DOWN_NOT_GLOBAL: `{kname}` missing `__global__`")
    lb = _extract_launch_bounds(fn.header)
    if lb != (256, 4):
        errs.append(f"R4_SUBR2_DOWN_LAUNCH_BOUNDS: expected `__launch_bounds__(256, 4)`, got {lb}")

    sa_m = re.search(r"\bstatic_assert\s*\(([^;]+)\)\s*;", fn.body)
    if sa_m is None:
        errs.append("R4_SUBR2_DOWN_STATIC_ASSERT: missing `static_assert(R == 3 || R == 4 || R == 8)`")
    else:
        sa_cond = split_top_level_commas(sa_m.group(1))[0]
        if not (
            re.search(r"\bR\s*==\s*3\b", sa_cond)
            and re.search(r"\bR\s*==\s*4\b", sa_cond)
            and re.search(r"\bR\s*==\s*8\b", sa_cond)
            and not re.search(r"\bR\s*==\s*2\b", sa_cond)
        ):
            errs.append(f"R4_SUBR2_DOWN_STATIC_ASSERT: expected `R == 3 || R == 4 || R == 8`, got `{sa_cond}`")

    ksub_m = re.search(r"\bconstexpr\s+int\s+kSubR\s*=\s*([^;]+);", fn.body)
    if ksub_m is not None:
        try:
            if eval_int_expr(ksub_m.group(1), {}) != 2:
                errs.append(f"R4_SUBR2_DOWN_KSUBR: expected `kSubR == 2`, got `{ksub_m.group(1).strip()}`")
        except Exception:
            errs.append(f"R4_SUBR2_DOWN_KSUBR: non-constant kSubR `{ksub_m.group(1).strip()}`")

    if find_global_atomics(fn.body):
        errs.append(f"R4_SUBR2_DOWN_ATOMIC: `{kname}` violates mp_21 0-atomic law")
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        errs.append(f"R4_SUBR2_DOWN_LMEM: `{kname}` declares local stack array(s) {lmem}")

    if not _check_wmax_wsum_not_union_aliased(fn.body):
        errs.append(
            "R4_SUBR2_DOWN_WMAX_WSUM_ALIASED: `s_wmax` and `s_wsum` MUST be separate non-union shared arrays "
            "(union aliasing triggers C99 NoAlias UB + WAR race in `u4_quant_h512_256t`)"
        )

    # DOWN_SMEM accounting deviation (2026-12-17 disposition, option (b) — limits KEPT, RED preserved):
    # The limits below (R=3,4: 1232 B; R=8: 1360 B) were authored for the legacy 4 B accounting
    # of `s_red` (unknown-type default 4). True accounting counts `U4Red128Smem` as 512 B
    # (`_TYPE_SIZES` above; anchored by `static_assert(sizeof(U4Red128Smem) == 512u)` at
    # `imma_u4_experts.hip:149-154`, declaration `__shared__ U4Red128Smem s_red` at
    # `imma_u4_experts.hip:7501`), so every R value gains a constant +508 B:
    #   legacy counts        R3=1204, R4=1236, R8=1364  (R3 passes, R4/R8 already +4 B over)
    #   true counts          R3=1712, R4=1744, R8=1872  (all <= 3072 B cliff, AGENTS.md:385)
    #   +508-corrected line  R3=1740, R4=1740, R8=1868  (R4/R8 still +4 B over -> NOT an
    #                        equivalent regression line; derivation: 1232+508=1740, 1360+508=1868)
    # Because the corrected line does not reproduce the historical pass/fail shape, the limits
    # are deliberately NOT shifted (no magnitude-fitted loosening, no threshold > 3072 change).
    # The three R4_SUBR2_DOWN_SMEM_* errors below are a known accounting-deviation RED, kept
    # verbatim until the kernel/limits are reconciled on source evidence. The hard 3072 B
    # cliff check in the same condition is unchanged.
    for r_val, limit in ((3, 1232), (4, 1232), (8, 1360)):
        smem = compute_static_smem_bytes(fn.body, {"R": r_val, "HAS_SHARED": 1})
        if smem <= 0 or smem > limit or smem > 3072:
            errs.append(f"R4_SUBR2_DOWN_SMEM_R{r_val}: static SMEM={smem} B exceeds {limit} B")

    if not re.search(r"\buint64_t\s+dst_pack\b", fn.body):
        errs.append("R4_SUBR2_DOWN_PACK_NOT_U64: `dst_pack` must be `uint64_t` for R=8")

    # Outer `off` loop: either `off < cnt` in the header (Golden form) or an
    # empty header condition with an explicit `off >= cnt_cur` break guard
    # (live SERIAL_TILE form). The step must remain kSubR/2 either way.
    off_loop = extract_for_loop(fn.body, r"\boff\s*\+=")
    if off_loop is None:
        return errs + ["R4_SUBR2_DOWN_NO_OFF_LOOP: missing outer `for (int off = 0; off < cnt; off += kSubR/2)`"]
    off_start, _, off_hdr, off_body, off_u1 = off_loop
    _off_parts = [p.strip() for p in off_hdr.split(";")]
    _off_cond = _off_parts[1] if len(_off_parts) > 1 else ""
    if _off_cond:
        if not re.search(r"\boff\s*<\s*cnt(?:_cur)?\b", _off_cond):
            return errs + ["R4_SUBR2_DOWN_NO_OFF_LOOP: missing outer `for (int off = 0; off < cnt; off += kSubR/2)`"]
    elif not re.search(r"\bif\s*\(\s*off\s*>=\s*cnt(?:_cur)?\s*\)\s*break\s*;", off_body):
        return errs + ["R4_SUBR2_DOWN_NO_OFF_LOOP: missing outer break guard `if (off >= cnt_cur) break;`"]
    if not off_u1:
        errs.append("R4_SUBR2_DOWN_OFF_NO_UNROLL1: outer `off < cnt` loop missing `#pragma unroll 1`")
    if not re.search(r"\boff\s*\+=\s*(?:2|kSubR)\b", off_hdr):
        errs.append(f"R4_SUBR2_DOWN_OFF_STEP: outer loop must step by 2/kSubR, got `{off_hdr}`")

    # Quantize <= 2 rows per chunk. Three equivalent live/Golden forms:
    # (a) Golden: two `u4_quant_h512_256t` calls (row 0 + guarded row 1);
    # (b) live PREQUANT_H: direct sh loads for idx0 (row 0) and idx1 (row 1)
    #     plus s_hsc/s_hsu writes for both rows;
    # (c) live inline: `u4_quant_*_256t_smem128` calls targeting sh+0*128
    #     (row 0) and sh+1*128 (row 1).
    if re.search(r"\b(?:s_hsc|s_hsu)\s*\[\s*[23]\s*\]", off_body):
        errs.append("R4_SUBR2_DOWN_OVER_2_ROWS: `s_hsc`/`s_hsu` indexes >= 2 inside SubR=2 kernel")
    q_calls = iter_calls(off_body, "u4_quant_h512_256t")
    _preq_direct = bool(
        re.search(r"PREQUANT_H", off_body)
        and re.search(r"sh\[tid\]\s*=\s*hu_p\[size_t\(idx0\)", off_body)
        and re.search(r"sh\[tid\]\s*=\s*hu_p\[size_t\(idx1\)", off_body)
        and re.search(r"s_hsc\[0\]\s*=", off_body)
        and re.search(r"s_hsu\[1\]\s*=", off_body)
    )
    _smem_q = iter_calls(off_body, "u4_quant_h512_256t_smem128") + iter_calls(off_body, "u4_quant_h256_256t_smem128")
    _smem_args = [c[2] for c in _smem_q]
    _smem128_ok = bool(_smem_q) and any("0 * 128" in a for a in _smem_args) and any("1 * 128" in a for a in _smem_args)
    if not (1 <= len(q_calls) <= 2 or _preq_direct or _smem128_ok):
        errs.append(f"R4_SUBR2_DOWN_QUANT_ROW_COUNT: expected 2 `u4_quant_h512_256t` calls (row 0 + guarded row 1), got {len(q_calls)}")

    # K-loop: Golden fixes the bound at 4 (`kt < 4`); live SERIAL_TILE form
    # bounds it by the per-tile k128 count (`kt < k128_cur`, where
    # k128_cur = k128_init = 4 for routed rows / sh_n_ff>>7 for shared).
    kt_loop = extract_for_loop(off_body, r"\bkt\s*<\s*(?:4|k128_cur)\b")
    if kt_loop is None:
        return errs + ["R4_SUBR2_DOWN_NO_KT_LOOP: missing `for (int kt = 0; kt < 4; ++kt)`"]
    kt_start, kt_end, _, kt_body, kt_u1 = kt_loop
    if not kt_u1:
        errs.append("R4_SUBR2_DOWN_KT_NO_UNROLL1: `kt < 4` loop missing `#pragma unroll 1`")

    # Convergent barrier between quantize and kt loop (top-level sync in the
    # off body before the kt loop / project lambda, or immediately after the
    # quant block when the kt loop lives inside the project lambda).
    if not find_top_level_syncthreads(off_body[:kt_start]) and not re.search(
        r"u4_quant_.*_256t_smem128\(p[01],.*?\)\s*;[^}]*__syncthreads\s*\(\s*\)\s*;", off_body, re.S
    ):
        errs.append("R4_SUBR2_DOWN_MISSING_QUANT_SYNC: missing convergent `__syncthreads()` after `u4_quant_h512_256t`")

    # Outer weight pointers `wp0`/`wp1` must NOT be mutated inside `off` loop
    outer_wptrs = re.findall(
        r"\bconst\s+uint4\s*\*\s*(?:const\s+)?(\w+)\s*=", fn.body[:off_start]
    ) + re.findall(
        r"\bHERD_GLOBAL_PTR\(const\s+uint4\)\s+const\s+(\w+)\s*=", fn.body[:off_start]
    )
    for ptr in outer_wptrs:
        if re.search(rf"\b{re.escape(ptr)}\s*(?:\+=|-=|=(?!=))|\+\+\s*{re.escape(ptr)}\b|\b{re.escape(ptr)}\s*\+\+", off_body):
            errs.append(f"R4_SUBR2_DOWN_MUTATES_OUTER_WP: outer weight pointer `{ptr}` mutated inside `off` loop")

    # Single-ptr `dp_u4_r2` with +128 stride
    dp_info = _extract_lambda_params(fn.body, "dp_u4_r2")
    if dp_info is not None:
        dp_params = split_top_level_commas(dp_info[0])
        ptr_params = [p for p in dp_params if "*" in p]
        if len(ptr_params) != 1:
            errs.append(f"R4_SUBR2_DOWN_DP_DUAL_PTR: `dp_u4_r2` should take 1 SMEM pointer, got {len(ptr_params)}")

    # Epilogue `if (k4 == 0)` + inter-chunk WAR barrier `if (off + kSubR < cnt) __syncthreads();`
    post_kt = off_body[kt_end:]
    if not re.search(r"\bif\s*\(\s*k4\s*==\s*0\s*\)\s*\{", post_kt):
        errs.append("R4_SUBR2_DOWN_MISSING_EPILOGUE: missing `if (k4 == 0)` epilogue")
    if not re.search(
        r"\bif\s*\(\s*(?:off\s*\+\s*(?:kSubR|2)\s*<\s*cnt|(?:kSubR|2)\s*\+\s*off\s*<\s*cnt)\s*\)\s*(?:\{\s*)?__syncthreads\s*\(\s*\)\s*;",
        post_kt,
    ):
        errs.append(
            "R4_SUBR2_DOWN_MISSING_INTER_CHUNK_SYNC: missing convergent inter-chunk WAR barrier `if (off + kSubR < cnt) __syncthreads();`"
        )

    return errs


def audit_r5_dispatch_isolation(clean: str) -> List[str]:
    """Audit R5 (default-OFF env toggle, route-free helper name, 0-pollution dedup_rN)."""
    errs: List[str] = []

    # R5.1: Toggle function `imma_musa_moe_dedup_subr2_enabled()` reads `HERD_MUSA_MOE_DEDUP_SUBR2`, default ON (Wave M10-P2)
    tog = extract_function(clean, "imma_musa_moe_dedup_subr2_enabled")
    if tog is None:
        errs.append("R5_TOGGLE_MISSING: missing `imma_musa_moe_dedup_subr2_enabled()`")
    else:
        if '"HERD_MUSA_MOE_DEDUP_SUBR2"' not in tog.body:
            errs.append('R5_TOGGLE_ENV_NAME: toggle must read `std::getenv("HERD_MUSA_MOE_DEDUP_SUBR2")`')
        # Default ON check (Wave M10-P2): must match `!(v && v[0] == '0')` or `!v || v[0] != '0'`, NEVER opt-in `== '1'` or `return false;`
        if re.search(r"\[\s*0\s*\]\s*==\s*'1'|return\s+false\s*;", tog.body):
            errs.append("R5_TOGGLE_NOT_DEFAULT_ON: `imma_musa_moe_dedup_subr2_enabled()` appears default-OFF instead of default-ON `!= '0'`")
        if not re.search(r"\[\s*0\s*\]\s*(?:==|!=)\s*'0'", tog.body):
            errs.append("R5_TOGGLE_NO_OPT_OUT_0: `imma_musa_moe_dedup_subr2_enabled()` must support `=0` fallback")

    # R5.2: Standalone dispatcher helper inside `imma_launch_moe_dedup_rN`
    dedup_fn = extract_function(clean, "imma_launch_moe_dedup_rN")
    if dedup_fn is None:
        return errs + ["R5_DEDUP_RN_MISSING: missing `imma_launch_moe_dedup_rN`"]

    # Check ALL launches directly inside `imma_launch_moe_dedup_rN`: ZERO subr2 launches allowed!
    direct_launches = extract_kernel_launches(dedup_fn.body)
    allowed_direct = {
        "imma_u4_route_top8_batch_kernel",
        "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
        "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
        "imma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel",
    }
    for L in direct_launches:
        if L["name"] not in allowed_direct:
            errs.append(
                f"R5_DEDUP_RN_POLLUTED_LAUNCH: `imma_launch_moe_dedup_rN` directly launches `{L['name']}` "
                "(must delegate to standalone helper so legacy launch-set audits stay 0-pollution!)"
            )
    # Legacy kSubR=4 GU and Down launches must remain intact
    direct_names = {L["name"] for L in direct_launches}
    if "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel" not in direct_names:
        errs.append("R5_LEGACY_GU_REMOVED: legacy `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel` launch removed")
    if "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel" not in direct_names:
        errs.append("R5_LEGACY_DOWN_REMOVED: legacy `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel` launch removed")

    # Detect any helper call referencing subr2 inside `imma_launch_moe_dedup_rN`
    subr2_calls = list(re.finditer(r"\b([A-Za-z_]\w*subr2\w*)\s*<\s*R\s*>\s*\(", dedup_fn.body, re.I))
    if not subr2_calls:
        errs.append("R5_SUBR2_HELPER_CALL_MISSING: `imma_launch_moe_dedup_rN` never calls `imma_launch_moe_dedup_subr2_compute<R>(...)`")
        return errs

    helper_name = subr2_calls[0].group(1)
    call_pos = subr2_calls[0].start()
    if re.search(r"route", helper_name, re.I):
        errs.append(
            f"R5_HELPER_NAME_POLLUTES_ROUTE: helper `{helper_name}` contains `route` substring "
            "(pollutes `musa_wave_l5` preroute helper regex!)"
        )

    # Verify ordering: `imma_u4_route_top8_batch_kernel` pre-route MUST precede the subr2 helper call
    preroute_m = re.search(r"\bimma_u4_route_top8_batch_kernel\s*<<<", dedup_fn.body)
    if preroute_m is None:
        errs.append("R5_PREROUTE_MISSING: `imma_u4_route_top8_batch_kernel` missing in `imma_launch_moe_dedup_rN`")
    elif call_pos < preroute_m.end():
        errs.append(
            "R5_SUBR2_BEFORE_PREROUTE: subr2 dispatch precedes `if (do_inline_route)` Top-8 pre-route kernel!"
        )

    # Verify `if constexpr (R >= 3)` (or `R == 3 || R == 4 || R == 8`) + `imma_musa_moe_dedup_subr2_enabled()` + immediate `return;`
    # Locate enclosing `if constexpr (...)` block containing `call_pos`
    guarded_constexpr = False
    for m_ce in re.finditer(r"\bif\s+constexpr\s*\(([^)]+)\)\s*\{", dedup_fn.body):
        cond = m_ce.group(1)
        if not (
            re.search(r"\bR\s*>=\s*3\b|\bR\s*>\s*2\b", cond)
            or (re.search(r"\bR\s*==\s*3\b", cond) and re.search(r"\bR\s*==\s*4\b", cond) and re.search(r"\bR\s*==\s*8\b", cond))
        ):
            continue
        lb = m_ce.end() - 1
        rb = find_matching(dedup_fn.body, lb, "{", "}")
        if lb < call_pos < rb:
            blk = dedup_fn.body[lb + 1 : rb]
            has_tog = bool(re.search(r"\bimma_musa_moe_dedup_subr2_enabled\s*\(\s*\)", blk))
            # Check `return;` after the helper call inside the same toggle block
            rel_call = call_pos - (lb + 1)
            lp_call = blk.find("(", rel_call)
            rp_call = find_matching(blk, lp_call, "(", ")") if lp_call >= 0 else -1
            after_call = blk[rp_call + 1 :] if rp_call >= 0 else ""
            has_ret = bool(re.match(r"\s*;\s*return\s*;", after_call))
            if has_tog and has_ret:
                guarded_constexpr = True
            break
    if not guarded_constexpr:
        errs.append(
            "R5_SUBR2_GUARD_OR_RETURN: subr2 call must be inside `if constexpr (R >= 3)` + "
            "`if (imma_musa_moe_dedup_subr2_enabled())` and immediately followed by `return;`"
        )

    # Inspect the standalone helper body itself
    hfn = extract_function(clean, helper_name)
    if hfn is None:
        errs.append(f"R5_HELPER_DEF_MISSING: definition of `{helper_name}` not found")
    else:
        if not re.search(r"\bstatic_assert\s*\(\s*R\s*==\s*3\s*\|\|\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\)", hfn.body):
            errs.append(f"R5_HELPER_STATIC_ASSERT: `{helper_name}` missing `static_assert(R == 3 || R == 4 || R == 8)`")
        hl = extract_kernel_launches(hfn.body)
        gu_l = [L for L in hl if L["name"] == "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"]
        dn_l = [L for L in hl if L["name"] == "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"]
        if len(gu_l) < 2:
            errs.append(f"R5_HELPER_GU_LAUNCHES: `{helper_name}` must launch `subr2` GU for both HAS_SHARED=true/false")
        if len(dn_l) < 2:
            errs.append(f"R5_HELPER_DOWN_LAUNCHES: `{helper_name}` must launch `subr2` Down for both HAS_SHARED=true/false")

    return errs


def audit_wave_m10o(hip_src: str) -> List[str]:
    """Run complete Wave M10-O1 + M10-O2 static contract audit (R1..R5)."""
    clean = strip_comments_preserve_asm_memory(hip_src)
    errs: List[str] = []
    errs.extend(audit_r1_r2_o1_dedup_gu(clean))
    errs.extend(audit_r3_subr2_gu(clean))
    errs.extend(audit_r4_subr2_down(clean))
    errs.extend(audit_r5_dispatch_isolation(clean))
    return errs


# =============================================================================
# Part 3: Algorithm G CCT Bit-Exact Numerical Oracle & Quantitative Witnesses
# =============================================================================


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def i32(x: int) -> int:
    v = x & U32_MASK
    return v - 0x100000000 if (v & 0x80000000) else v


def rint_even(x: float) -> int:
    """IEEE-754 round-to-nearest-even matching `__float2int_rn`."""
    return int(round(f32(x)))


def dp4a(a: int, b: int, c: int) -> int:
    """Unsigned-byte-wise dot product matching MUSA/CUDA `__dp4a(uint32, uint32, uint32)` for 4-bit x 8-bit U4/U8."""
    acc = c & U32_MASK
    for shift in (0, 8, 16, 24):
        acc = (acc + ((a >> shift) & 0xFF) * ((b >> shift) & 0xFF)) & U32_MASK
    return acc


def pack_u4_contig64_block(w_u4_rows: Sequence[Sequence[int]], k_dim: int) -> Tuple[List[Tuple[int, int, int, int]], List[int]]:
    """Pack `64` rows x `k_dim` unsigned 4-bit weights (0..15) into the exact Contig64 uint4 layout.

    Layout matching `imma_u4_experts.hip`:
      - `n_kt = k_dim // 128`
      - For each `kt in 0..n_kt-1`, 256 `uint4` words indexed by `lane = row_in_64 * 4 + k4` (`0..255`).
      - Inside each `uint4` (`w.x, w.y, w.z, w.w`), word `wi` (`0..3`, `off = wi * 8`) packs:
          * low nibble byte `b`: weight at `k = kt * 128 + (off + k4) * 4 + b`
          * high nibble byte `b`: weight at `k = kt * 128 + (off + 4 + k4) * 4 + b`
        Notice how `dp_u4_r2` multiplies `lo` by `xp[off]` and `hi` by `xp[off + 4]` where
        `xp = sx + kt * 32 + k4` (each `uint32` word holds 4 consecutive K bytes)!
    Returns `(flat_uint4_list, row_wsums)`.
    """
    assert len(w_u4_rows) == 64
    n_kt = k_dim // 128
    buf: List[Tuple[int, int, int, int]] = [(0, 0, 0, 0)] * (n_kt * 256)
    wsums = [sum(row) for row in w_u4_rows]
    for r in range(64):
        row = w_u4_rows[r]
        for kt in range(n_kt):
            base_k = kt * 128
            for k4 in range(4):
                words = [0, 0, 0, 0]
                for wi in range(4):
                    off = wi * 8
                    ww = 0
                    for b in range(4):
                        k_lo = base_k + (off + k4) * 4 + b
                        k_hi = base_k + (off + 4 + k4) * 4 + b
                        lo_nib = row[k_lo] & 0xF
                        hi_nib = row[k_hi] & 0xF
                        ww |= ((lo_nib | (hi_nib << 4)) & 0xFF) << (b * 8)
                    words[wi] = ww
                buf[kt * 256 + r * 4 + k4] = (words[0], words[1], words[2], words[3])
    return buf, wsums


def dedup_route_plan(d_ids: Sequence[int], n: int, a: int, is_sh: bool, pack_bits: int = 64) -> Tuple[int, int, int, int]:
    """Exact software model of CTA-level dedup in both `kSubR=4` and `subr2` kernels.

    Returns `(cnt, eid, dst_pack, tok_pack)`. `cnt == 0` means CTA early-exits.
    `pack_bits=32` models the W4 counterexample bug (32-bit truncation).
    """
    mask = (1 << pack_bits) - 1
    if is_sh:
        return (n, 0, 0x0706050403020100 & mask, 0x0706050403020100 & mask)
    tok = a >> 3
    slot = a & 7
    eid = d_ids[a]
    if eid < 0:
        return (0, eid, 0, 0)
    first_in_tok = True
    for s in range(slot):
        if d_ids[tok * 8 + s] == eid:
            first_in_tok = False
    if first_in_tok:
        for idx in range(tok * 8):
            if d_ids[idx] == eid:
                return (0, eid, 0, 0)
        cnt = 1
        dst_pack = a & mask
        tok_pack = tok & mask
        for tn in range(tok + 1, n):
            for s in range(8):
                if d_ids[tn * 8 + s] == eid:
                    da = tn * 8 + s
                    sh = cnt * 8
                    if sh < pack_bits:
                        dst_pack = (dst_pack | ((da << sh) & mask)) & mask
                        tok_pack = (tok_pack | ((tn << sh) & mask)) & mask
                    cnt += 1
                    break
        return (cnt, eid, dst_pack, tok_pack)
    return (1, eid, a & mask, tok & mask)


def swiglu_emit(
    dg: int,
    du: int,
    wgs7: int,
    wus7: int,
    wgs_c: float,
    wus_c: float,
    xsu: int,
    xs: float,
    cl: float,
) -> float:
    sg_i = i32((dg - wgs7 - ((xsu << 3) & U32_MASK) + (2048 << 10)) & U32_MASK)
    su_i = i32((du - wus7 - ((xsu << 3) & U32_MASK) + (2048 << 10)) & U32_MASK)
    gv = f32(f32(float(sg_i)) * f32(wgs_c * xs))
    uv = f32(f32(float(su_i)) * f32(wus_c * xs))
    if cl > 0.0:
        gv = min(gv, f32(cl))
        uv = min(max(uv, f32(-cl)), f32(cl))
    # Clamp exp input cleanly against Python OverflowError while matching IEEE/MUSA float32
    exp_arg = -gv
    if exp_arg > 88.0:
        sig = 0.0
    elif exp_arg < -88.0:
        sig = 1.0
    else:
        sig = f32(1.0 / f32(1.0 + f32(math.exp(exp_arg))))
    return f32(f32(gv * sig) * uv)


def u4_quant_h512_model(h_row: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact Python model of `u4_quant_h512_256t` (512 float -> 128 uint32, hsc, hsu)."""
    assert len(h_row) == 512
    row_amax = 0.0
    for v in h_row:
        av = abs(f32(v))
        if av > row_amax:
            row_amax = av
    hsc = f32(row_amax * f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
    hinv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
    sh = [0] * 128
    hsu = 0
    for w_idx in range(128):
        word = 0
        for b in range(4):
            v = f32(h_row[w_idx * 4 + b])
            if row_amax > 0.0:
                q = max(-127, min(127, rint_even(f32(v * hinv))))
                u = (q + 128) & 0xFF
            else:
                u = 0x80
            word |= u << (b * 8)
            hsu = (hsu + u) & U32_MASK
        sh[w_idx] = word
    return sh, hsc, hsu


def sim_gu_ksubr4_ref(
    g_u4: Sequence[Tuple[int, int, int, int]],
    u_u4: Sequence[Tuple[int, int, int, int]],
    wg_sc: Sequence[float],
    wg_sum: Sequence[int],
    wu_sc: Sequence[float],
    wu_sum: Sequence[int],
    x_u32: Sequence[Sequence[int]],
    x_scales: Sequence[float],
    x_sums: Sequence[int],
    cnt: int,
    dst_pack: int,
    tok_pack: int,
    cl: float,
    g_oscale: float = 1.0,
    u_oscale: float = 1.0,
    row_count: int = 32,
) -> Dict[int, List[float]]:
    """Exact model of legacy `kSubR=4` 4-Pass Split-K=2 K-Quarter GU kernel (b32=0 -> rows 0..31)."""
    out: Dict[int, List[float]] = {}
    for off in range(0, cnt, 4):
        m_sub = min(4, cnt - off)
        d_sub = (dst_pack >> (off * 8)) & 0xFFFFFFFF
        t_sub = (tok_pack >> (off * 8)) & 0xFFFFFFFF
        tks = [(t_sub >> (m * 8)) & 0xFF for m in range(m_sub)]
        dsts = [(d_sub >> (m * 8)) & 0xFF for m in range(m_sub)]
        for row in range(row_count):
            wgs7 = (wg_sum[row] << 7) & U32_MASK
            wus7 = (wu_sum[row] << 7) & U32_MASK
            wgs_c = f32(wg_sc[row] * g_oscale)
            wus_c = f32(wu_sc[row] * u_oscale)
            # Split-K=2: half=0 does kt=0..7, half=1 does kt=8..15; 4 passes of 2 kt each
            ag_h = [[0] * m_sub, [0] * m_sub]
            au_h = [[0] * m_sub, [0] * m_sub]
            for half in (0, 1):
                for p in range(4):
                    for k_local in range(2):
                        kt = half * 8 + p * 2 + k_local
                        for k4 in range(4):
                            lane = row * 4 + k4
                            gw = g_u4[kt * 256 + lane]
                            uw = u_u4[kt * 256 + lane]
                            ko = kt * 32 + k4
                            for m in range(m_sub):
                                xr = x_u32[tks[m]]
                                for wi in range(4):
                                    w_off = wi * 8
                                    gww, uww = gw[wi], uw[wi]
                                    ag_h[half][m] = dp4a(gww & 0x0F0F0F0F, xr[ko + w_off], ag_h[half][m])
                                    ag_h[half][m] = dp4a((gww >> 4) & 0x0F0F0F0F, xr[ko + w_off + 4], ag_h[half][m])
                                    au_h[half][m] = dp4a(uww & 0x0F0F0F0F, xr[ko + w_off], au_h[half][m])
                                    au_h[half][m] = dp4a((uww >> 4) & 0x0F0F0F0F, xr[ko + w_off + 4], au_h[half][m])
            for m in range(m_sub):
                dg = (ag_h[0][m] + ag_h[1][m]) & U32_MASK
                du = (au_h[0][m] + au_h[1][m]) & U32_MASK
                val = swiglu_emit(dg, du, wgs7, wus7, wgs_c, wus_c, x_sums[tks[m]], x_scales[tks[m]], cl)
                out.setdefault(dsts[m], [0.0] * row_count)[row] = val
    return out


def sim_gu_subr2(
    g_u4: Sequence[Tuple[int, int, int, int]],
    u_u4: Sequence[Tuple[int, int, int, int]],
    wg_sc: Sequence[float],
    wg_sum: Sequence[int],
    wu_sc: Sequence[float],
    wu_sum: Sequence[int],
    x_u32: Sequence[Sequence[int]],
    x_scales: Sequence[float],
    x_sums: Sequence[int],
    cnt: int,
    dst_pack: int,
    tok_pack: int,
    cl: float,
    g_oscale: float = 1.0,
    u_oscale: float = 1.0,
    row_count: int = 32,
    *,
    bug_mutate_outer_wgp: bool = False,
    bug_wrong_pass0_delta: bool = False,
    bug_drop_odd_tail: bool = False,
) -> Dict[int, List[float]]:
    """Exact model of Wave M10-O2 `subr2` 2-Pass K-Half GU kernel (+ optional bug injection for witnesses)."""
    out: Dict[int, List[float]] = {}
    pass0_delta = (8 * 256) if bug_wrong_pass0_delta else (8 * 256 - 3 * 256)
    limit = (cnt - (cnt & 1)) if bug_drop_odd_tail else cnt
    # Track persistent outer pointer drift if `bug_mutate_outer_wgp` is enabled
    outer_drift = [0, 0]
    for off in range(0, limit, 2):
        m_sub = min(2, cnt - off)
        has1 = m_sub >= 2
        d_sub = (dst_pack >> (off * 8)) & 0xFFFF
        t_sub = (tok_pack >> (off * 8)) & 0xFFFF
        tk0 = t_sub & 0xFF
        tk1 = (t_sub >> 8) & 0xFF
        dst0 = d_sub & 0xFF
        dst1 = (d_sub >> 8) & 0xFF

        for row in range(row_count):
            wgs7 = (wg_sum[row] << 7) & U32_MASK
            wus7 = (wu_sum[row] << 7) & U32_MASK
            wgs_c = f32(wg_sc[row] * g_oscale)
            wus_c = f32(wu_sc[row] * u_oscale)

            ag_h = [[0, 0], [0, 0]]
            au_h = [[0, 0], [0, 0]]
            for half in (0, 1):
                kt_beg = half * 4
                for k4 in range(4):
                    lane = row * 4 + k4
                    base_idx = kt_beg * 256 + lane
                    # Correct kernel resets wg_it = wgp each chunk; buggy kernel carries drift across chunks!
                    wgp_idx = base_idx + (outer_drift[half] if bug_mutate_outer_wgp else 0)
                    wup_idx = base_idx + (outer_drift[half] if bug_mutate_outer_wgp else 0)
                    g_val = g_u4[wgp_idx % len(g_u4)]
                    u_val = u_u4[wup_idx % len(u_u4)]
                    a0g = a1g = a0u = a1u = 0
                    for p in range(2):
                        # sm.sx holds K[0..1023] in pass 0 (words 0..255) and K[1024..2047] in pass 1 (words 256..511)
                        sx0 = x_u32[tk0][p * 256 : (p + 1) * 256]
                        sx1 = x_u32[tk1][p * 256 : (p + 1) * 256] if has1 else sx0
                        sx = list(sx0) + list(sx1)
                        ko_base = kt_beg * 32 + k4
                        for k in range(4):
                            ko = ko_base + k * 32
                            # Single-ptr `dp_u4_r2(g, sx + ko, ...)`
                            for wi in range(4):
                                w_off = wi * 8
                                gww = g_val[wi]
                                a0g = dp4a(gww & 0x0F0F0F0F, sx[ko + w_off], a0g)
                                a0g = dp4a((gww >> 4) & 0x0F0F0F0F, sx[ko + w_off + 4], a0g)
                                if has1:
                                    a1g = dp4a(gww & 0x0F0F0F0F, sx[256 + ko + w_off], a1g)
                                    a1g = dp4a((gww >> 4) & 0x0F0F0F0F, sx[256 + ko + w_off + 4], a1g)
                            if k + 1 < 4:
                                wgp_idx += 256
                                g_val = g_u4[wgp_idx % len(g_u4)]
                            elif p == 0:
                                wgp_idx += pass0_delta
                                g_val = g_u4[wgp_idx % len(g_u4)]
                            for wi in range(4):
                                w_off = wi * 8
                                uww = u_val[wi]
                                a0u = dp4a(uww & 0x0F0F0F0F, sx[ko + w_off], a0u)
                                a0u = dp4a((uww >> 4) & 0x0F0F0F0F, sx[ko + w_off + 4], a0u)
                                if has1:
                                    a1u = dp4a(uww & 0x0F0F0F0F, sx[256 + ko + w_off], a1u)
                                    a1u = dp4a((uww >> 4) & 0x0F0F0F0F, sx[256 + ko + w_off + 4], a1u)
                            if k + 1 < 4:
                                wup_idx += 256
                                u_val = u_u4[wup_idx % len(u_u4)]
                            elif p == 0:
                                wup_idx += pass0_delta
                                u_val = u_u4[wup_idx % len(u_u4)]
                    ag_h[half][0] = (ag_h[half][0] + a0g) & U32_MASK
                    au_h[half][0] = (au_h[half][0] + a0u) & U32_MASK
                    if has1:
                        ag_h[half][1] = (ag_h[half][1] + a1g) & U32_MASK
                        au_h[half][1] = (au_h[half][1] + a1u) & U32_MASK

            dg0 = (ag_h[0][0] + ag_h[1][0]) & U32_MASK
            du0 = (au_h[0][0] + au_h[1][0]) & U32_MASK
            out.setdefault(dst0, [0.0] * row_count)[row] = swiglu_emit(
                dg0, du0, wgs7, wus7, wgs_c, wus_c, x_sums[tk0], x_scales[tk0], cl
            )
            if has1:
                dg1 = (ag_h[0][1] + ag_h[1][1]) & U32_MASK
                du1 = (au_h[0][1] + au_h[1][1]) & U32_MASK
                out.setdefault(dst1, [0.0] * row_count)[row] = swiglu_emit(
                    dg1, du1, wgs7, wus7, wgs_c, wus_c, x_sums[tk1], x_scales[tk1], cl
                )
        if bug_mutate_outer_wgp:
            # All lanes in a chunk finish with outer pointer drifted by 3*256 + pass0_delta + 3*256 = 2816 uint4s!
            step_per_chunk = 3 * 256 + pass0_delta + 3 * 256
            outer_drift[0] += step_per_chunk
            outer_drift[1] += step_per_chunk
    return out


def sim_down_generic(
    d_u4_0: Sequence[Tuple[int, int, int, int]],
    d_u4_1: Sequence[Tuple[int, int, int, int]],
    wd_sc: Sequence[float],
    wd_sum: Sequence[int],
    h_rows: Dict[int, Sequence[float]],
    cnt: int,
    dst_pack: int,
    chunk_size: int,
    d_oscale: float = 1.0,
    rows_per_block: int = 16,
) -> Dict[int, List[float]]:
    """Exact model of `down_fw256_dedup` for both `chunk_size=4` (legacy) and `chunk_size=2` (subr2)."""
    out: Dict[int, List[float]] = {}
    for off in range(0, cnt, chunk_size):
        m_sub = min(chunk_size, cnt - off)
        dsts = [(dst_pack >> ((off + m) * 8)) & 0xFF for m in range(m_sub)]
        sh_all: List[int] = []
        hscs: List[float] = []
        hsus: List[int] = []
        for m in range(m_sub):
            sh_m, hsc_m, hsu_m = u4_quant_h512_model(h_rows[dsts[m]])
            sh_all.extend(sh_m)
            hscs.append(hsc_m)
            hsus.append(hsu_m)

        for r_local in range(rows_per_block):
            r0, r1 = r_local, 64 + r_local
            wds7_0 = (wd_sum[r0] << 7) & U32_MASK
            wds7_1 = (wd_sum[r1] << 7) & U32_MASK
            wds_c0 = f32(wd_sc[r0] * d_oscale)
            wds_c1 = f32(wd_sc[r1] * d_oscale)
            acc0 = [0] * m_sub
            acc1 = [0] * m_sub
            for kt in range(4):
                for k4 in range(4):
                    lane = r_local * 4 + k4
                    w0 = d_u4_0[kt * 256 + lane]
                    w1 = d_u4_1[kt * 256 + lane]
                    ko = kt * 32 + k4
                    for m in range(m_sub):
                        base = m * 128 + ko
                        for wi in range(4):
                            w_off = wi * 8
                            ww0, ww1 = w0[wi], w1[wi]
                            acc0[m] = dp4a(ww0 & 0x0F0F0F0F, sh_all[base + w_off], acc0[m])
                            acc0[m] = dp4a((ww0 >> 4) & 0x0F0F0F0F, sh_all[base + w_off + 4], acc0[m])
                            acc1[m] = dp4a(ww1 & 0x0F0F0F0F, sh_all[base + w_off], acc1[m])
                            acc1[m] = dp4a((ww1 >> 4) & 0x0F0F0F0F, sh_all[base + w_off + 4], acc1[m])
            for m in range(m_sub):
                sd0 = i32((acc0[m] - wds7_0 - ((hsus[m] << 3) & U32_MASK) + (512 << 10)) & U32_MASK)
                sd1 = i32((acc1[m] - wds7_1 - ((hsus[m] << 3) & U32_MASK) + (512 << 10)) & U32_MASK)
                dst_vec = out.setdefault(dsts[m], [0.0] * (2 * rows_per_block))
                dst_vec[r_local] = f32(f32(float(sd0)) * f32(wds_c0 * hscs[m]))
                dst_vec[rows_per_block + r_local] = f32(f32(float(sd1)) * f32(wds_c1 * hscs[m]))
    return out


class CCTRow(NamedTuple):
    name: str
    R: int
    n: int
    has_shared: bool
    route_kind: str  # unique | cross_tok_dedup | same_tok_dup | neg1_eid | shared_full
    target_cnt: int
    clamp: float
    act_kind: str  # normal | zero_row | saturated


# Algorithm G Constrained Combinatorial Testing table (14 error-prone-first feasible rows)
# Covers R in {4, 8} x all cnt in 1..R (emphasizing odd tails 3,5,7 & 64-bit upper half 5..8)
# x HAS_SHARED in {False, True} x routing anomalies x clamp x activation extremes.
CCT_CASES: Tuple[CCTRow, ...] = (
    CCTRow("R4_cnt1_unique_noclamp",        4, 4, False, "unique",          1, 0.0,  "normal"),
    CCTRow("R4_cnt2_dedup_tightclamp",      4, 4, False, "cross_tok_dedup", 2, 1.25, "normal"),
    CCTRow("R4_cnt3_odd_tail_wideclamp",    4, 4, False, "cross_tok_dedup", 3, 7.0,  "normal"),
    CCTRow("R4_cnt4_full_dedup_saturated",  4, 4, False, "cross_tok_dedup", 4, 1.25, "saturated"),
    CCTRow("R4_shared_cnt3_partial_n",      4, 3, True,  "shared_full",     3, 7.0,  "normal"),
    CCTRow("R4_shared_cnt4_zero_row",       4, 4, True,  "shared_full",     4, 0.0,  "zero_row"),
    CCTRow("R4_same_tok_dup_isolated",      4, 4, False, "same_tok_dup",    1, 1.25, "normal"),
    CCTRow("R4_neg1_eid_early_exit",        4, 4, False, "neg1_eid",        0, 0.0,  "normal"),
    CCTRow("R8_cnt3_odd_tail_noclamp",      8, 8, False, "cross_tok_dedup", 3, 0.0,  "normal"),
    CCTRow("R8_cnt5_hi32_odd_tail",         8, 8, False, "cross_tok_dedup", 5, 1.25, "normal"),
    CCTRow("R8_cnt6_hi32_even_saturated",   8, 8, False, "cross_tok_dedup", 6, 7.0,  "saturated"),
    CCTRow("R8_cnt7_hi32_odd_zero_row",     8, 8, False, "cross_tok_dedup", 7, 1.25, "zero_row"),
    CCTRow("R8_cnt8_full_64bit_shift48",    8, 8, False, "cross_tok_dedup", 8, 7.0,  "normal"),
    CCTRow("R8_shared_cnt8_full_noclamp",   8, 8, True,  "shared_full",     8, 0.0,  "normal"),
)


# =============================================================================
# Part 4: Closed-Loop Meta-QA Fixtures (2 Heterogeneous Legal Goldens + 28 Mutants)
# =============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)

template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(
    const void* const* __restrict__ d_slots_layer,
    const float* __restrict__ rl, int n_expert,
    int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
    const uint32_t* __restrict__ x_u32, const float* __restrict__ x_scales, const uint32_t* __restrict__ x_sums,
    float* __restrict__ h_buf, size_t gate_off, size_t up_off, size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    constexpr int kSubR = (R <= 3) ? 2 : 4;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            uint64_t wb[2][8];
            float tv[kMaxSlots];
        } rt;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];

    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            if constexpr (R <= 4) {
                if (tid < kMaxSlots) s_ti[tid] = -1;
                if constexpr (R == 2) {
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        __syncthreads();
                    }
                    __syncthreads();
                } else {
#pragma unroll 1
                    for (int j = 0; j < 8; ++j) {
                        __syncthreads();
                    }
                    __syncthreads();
                }
            }
        } else {
            if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
            __syncthreads();
        }
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
        tok_pack = 0x0706050403020100ULL;
    } else {
        eid = s_ti[a];
        if (eid < 0) return;
        cnt = 1;
        dst_pack = uint64_t(a);
        tok_pack = uint64_t(a >> 3);
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int kt_beg = (R == 2) ? (half * 4) : (half * 8);
    const uint4* wgp = reinterpret_cast<const uint4*>(g_ptr0) + size_t(kt_beg) * 256u;
    const uint4* wup = reinterpret_cast<const uint4*>(u_ptr0) + size_t(kt_beg) * 256u;

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off], a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off], a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };

    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
        const uint32_t* x0 = x_u32 + size_t((dt_sub >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        const uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (m_sub >= 2) {
            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = int32_t(dt_sub);
            s_ti[2] = m_sub;
        }
        const bool has1 = (m_sub >= 2);
        const int ko_base = kt_beg * 32 + k4;
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
        uint4 u = wup[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int ko = ko_base + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                if (k + 1 < 4) { wgp += 256u; g = wgp[0]; } else if (pass == 0) { wgp += 8u * 256u - 3u * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r2(u, sm.sx + ko, au0, au1, has1);
                if (k + 1 < 4) { wup += 256u; u = wup[0]; } else if (pass == 0) { wup += 8u * 256u - 3u * 256u; u = wup[0]; }
            }
            if (pass == 0) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (has1) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            __syncthreads();
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                sm.sp.sp_g[0 * 32 + col] = ag0; sm.sp.sp_u[0 * 32 + col] = au0;
                if (has1) { sm.sp.sp_g[1 * 32 + col] = ag1; sm.sp.sp_u[1 * 32 + col] = au1; }
            }
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == rr);
                const bool ep_has1 = (s_ti[2] >= 2);
                const int ep_eid = s_ti[0];
                const uint32_t ep_dt = uint32_t(s_ti[1]);
                (void)col; (void)ep_is_sh; (void)ep_has1; (void)ep_eid; (void)ep_dt;
            }
        }
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(
    const void* const* __restrict__ d_slots_layer, const int32_t* __restrict__ d_ids,
    const uint32_t* __restrict__ x_u32, const float* __restrict__ x_scales, const uint32_t* __restrict__ x_sums,
    float* __restrict__ h_buf, size_t gate_off, size_t up_off, size_t gu_scales_off, size_t gu_wsums_off,
    int n, int rr, float clamp_limit,
    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n; dst_pack = 0x0706050403020100ULL; tok_pack = 0x0706050403020100ULL;
    } else {
        eid = s_ti[a];
        if (eid < 0) return;
        cnt = 1; dst_pack = uint64_t(a); tok_pack = uint64_t(a >> 3);
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const int kt_beg = half0 * 4;
    const uint4* const wgp = reinterpret_cast<const uint4*>(g_ptr0) + size_t(kt_beg) * 256u;
    const uint4* const wup = reinterpret_cast<const uint4*>(u_ptr0) + size_t(kt_beg) * 256u;
    const int ko_base = kt_beg * 32 + k4_0;

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off], a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[256 + off], a1);
                a1 = __dp4a(hi, xp[256 + off + 4], a1);
            }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        const int m_sub = min(kSubR, cnt - off);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = uint32_t((dst_pack >> (off * 8)) & 0xFFFFu);
        const uint32_t t_sub = uint32_t((tok_pack >> (off * 8)) & 0xFFFFu);
        const uint32_t* x0 = x_u32 + size_t(t_sub & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        const uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (has1) {
            const uint32_t* x1 = x_u32 + size_t((t_sub >> 8) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        const uint4* wg_it = wgp;
        const uint4* wu_it = wup;
        uint4 g = wg_it[0];
        uint4 u = wu_it[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int ko = ko_base + k * 32;
                dp_u4_r2(g, sm.sx + ko, ag0, ag1, has1);
                if (k + 1 < 4) { wg_it += 256u; g = wg_it[0]; } else if (pass == 0) { wg_it += 8u * 256u - 3u * 256u; g = wg_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r2(u, sm.sx + ko, au0, au1, has1);
                if (k + 1 < 4) { wu_it += 256u; u = wu_it[0]; } else if (pass == 0) { wu_it += 8u * 256u - 3u * 256u; u = wu_it[0]; }
            }
            if (pass == 0) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (has1) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        {
            const int half = tid >> 7;
            const int lt = tid & 127;
            const int k4 = lt & 3;
            __syncthreads();
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                sm.sp.sp_g[0 * 32 + col] = ag0; sm.sp.sp_u[0 * 32 + col] = au0;
                if (has1) { sm.sp.sp_g[1 * 32 + col] = ag1; sm.sp.sp_u[1 * 32 + col] = au1; }
            }
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                (void)col; (void)d_sub; (void)b32;
            }
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(
    const void* const* __restrict__ d_slots_layer, const int32_t* __restrict__ d_ids,
    const float* __restrict__ h_buf, float* __restrict__ d_buf,
    size_t down_off, size_t d_scales_off, size_t d_wsums_off, int n_embd, int n, int rr,
    const uint8_t* __restrict__ sh_down_base, size_t sh_d_sc_off, size_t sh_d_su_off,
    const float* __restrict__ sh_h_buf, float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];

    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) { cnt = n; dst_pack = 0x0706050403020100ULL; }
    else { eid = s_ti[a]; if (eid < 0) return; cnt = 1; dst_pack = uint64_t(a); }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* const wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid);
    const uint4* const wp1 = wp0 + 4u * 256u;

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,
                       unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off], a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            if (has1) {
                a1 = __dp4a(lo, xp[128 + off], a1);
                a1 = __dp4a(hi, xp[128 + off + 4], a1);
            }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        const int m_sub = min(kSubR, cnt - off);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = uint32_t((dst_pack >> (off * 8)) & 0xFFFFu);
        {
            const float* h_base = is_sh ? sh_h_buf : h_buf;
            float hsc = 0.0f; uint32_t hsu = 0u;
            u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh + 0 * 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (has1) {
                u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 1 * 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
        }
        __syncthreads();
        unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
        uint4 w0 = wp0[0];
        uint4 w1 = wp1[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int ko = kt * 32 + k4;
            dp_u4_r2(w0, sh + ko, a0_0, a0_1, has1);
            if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];
            dp_u4_r2(w1, sh + ko, a1_0, a1_1, has1);
            if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];
        }
        if (k4 == 0) {
            (void)a0_0; (void)a0_1; (void)a1_0; (void)a1_1; (void)n_embd; (void)sh_out;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_SUBR2");
        return !(v && v[0] == '0');
    }();
    return on;
}

template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer, int n, int rr, int y_gu, int y_dn,
    bool run_sh_gu, bool append_sh, cudaStream_t st) {
    static_assert(R == 3 || R == 4 || R == 8);
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true><<<dim3(16, y_dn), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false><<<dim3(16, y_dn), 256, 0, st>>>(d_slots_layer);
    }
}

template <int R>
static inline void imma_launch_moe_dedup_rN(
    const void* const* d_slots_layer, int n, int rr, int y_gu, int y_dn,
    bool do_inline_route, bool run_sh_gu, bool append_sh, cudaStream_t st) {
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(d_slots_layer);
    }
    if constexpr (R >= 3) {
        if (imma_musa_moe_dedup_subr2_enabled()) {
            imma_launch_moe_dedup_subr2_compute<R>(d_slots_layer, n, rr, y_gu, y_dn, run_sh_gu, append_sh, st);
            return;
        }
    }
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true><<<dim3(16, y_dn), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false><<<dim3(16, y_dn), 256, 0, st>>>(d_slots_layer);
    }
}

#endif
"""

# Heterogeneous legal C++ style Golden B: different variable names, literal `off += 2`,
# `if constexpr (R >= 3)`, `k < 3` guard, and safe WAR-synced `s_ti[0]` reuse in subr2_gu.
GOLDEN_STYLE_B = r"""
#ifdef __MUSA_BUILD__

template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* d_slots_layer, int n, int rr) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8);
    constexpr int kSubR = (R <= 3) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    const int tid = int(threadIdx.x);
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
        struct { uint64_t wb[2][8]; float tv[kMaxSlots]; } rt;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];
    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            if constexpr (R == 2) {
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) { __syncthreads(); }
            } else {
                #pragma unroll 1
                for (int j = 0; j < 8; ++j) { __syncthreads(); }
            }
        } else {
            if (tid < kMaxSlots) s_ti[tid] = -1;
            __syncthreads();
        }
    }
    int eid = is_sh ? 0 : s_ti[a];
    int cnt = is_sh ? n : 1;
    uint64_t dst_pack = 0ULL, tok_pack = 0ULL;
    const uint4* wgp = reinterpret_cast<const uint4*>(d_slots_layer[eid]);
    const uint4* wup = reinterpret_cast<const uint4*>(d_slots_layer[eid]);
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp_smem, unsigned int& a0, unsigned int& a1, bool has1) {
        auto step_w = [&](uint32_t ww, int off) {
            a0 = __dp4a(ww & 0x0F0F0F0Fu, xp_smem[off], a0);
            a0 = __dp4a((ww >> 4) & 0x0F0F0F0Fu, xp_smem[off + 4], a0);
            if (has1) {
                a1 = __dp4a(ww & 0x0F0F0F0Fu, xp_smem[off + 256], a1);
                a1 = __dp4a((ww >> 4) & 0x0F0F0F0Fu, xp_smem[off + 256 + 4], a1);
            }
        };
        step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
    };
    if constexpr (R == 2) {
        const int row_cnt = min(2, cnt);
        const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu);
        sm.sx[tid] = 0u;
        __syncthreads();
        if (tid == 0) { s_ti[0] = eid; s_ti[1] = int32_t(dt_sub); s_ti[2] = row_cnt; }
        const int ko_base = (tid >> 7) * 128 + (tid & 3);
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        uint4 g = wgp[0], u = wup[0];
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                dp_u4_r2(g, sm.sx + ko_base + k * 32, ag0, ag1, row_cnt >= 2);
                if (k < 3) { wgp += 256u; g = wgp[0]; } else if (pass == 0) { wgp += 8u * 256u - 3u * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r2(u, sm.sx + ko_base + k * 32, au0, au1, row_cnt >= 2);
                if (k < 3) { wup += 256u; u = wup[0]; } else if (pass == 0) { wup += 8u * 256u - 3u * 256u; u = wup[0]; }
            }
            if (pass == 0) { __syncthreads(); sm.sx[tid] = 0u; __syncthreads(); }
        }
        const int half = tid >> 7;
        const int lt = tid & 127;
        const int k4 = lt & 3;
        __syncthreads();
        if (half == 1 && k4 == 0) { sm.sp.sp_g[lt >> 2] = ag0; sm.sp.sp_u[lt >> 2] = au0; }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const bool ep_shared = HAS_SHARED && (blockIdx.y == rr);
            const bool ep_two = (s_ti[2] > 1);
            const int ep_e = s_ti[0];
            const uint32_t ep_d = uint32_t(s_ti[1]);
            (void)ep_shared; (void)ep_two; (void)ep_e; (void)ep_d;
        }
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* d_slots_layer, const int32_t* d_ids, int n, int rr) {
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kMaxSlots = R * 8;
    const int tid = int(threadIdx.x);
    const int a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sp_g[64]; unsigned int sp_u[64]; } sp;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];
    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }
    int eid = is_sh ? 0 : s_ti[a];
    int cnt = is_sh ? n : 1;
    uint64_t dst_pack = 0ULL, tok_pack = 0ULL;
    // Safe WAR-synced reuse of s_ti[0] after dedup completes (legal alternative style!)
    __syncthreads();
    if (tid == 0) { s_ti[0] = eid; }
    const uint4* const g_base_ptr = reinterpret_cast<const uint4*>(d_slots_layer[eid]);
    const uint4* const u_base_ptr = reinterpret_cast<const uint4*>(d_slots_layer[eid]);
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1, bool has1) {
        a0 = __dp4a(w.x, xp[0], a0); if (has1) a1 = __dp4a(w.x, xp[256], a1);
    };
    #pragma unroll 1
    for (int off = 0; off < cnt; off += 2) {
        const bool has1 = (cnt - off) >= 2;
        sm.sx[tid] = 0u;
        __syncthreads();
        const uint4* g_it = g_base_ptr;
        const uint4* u_it = u_base_ptr;
        uint4 g = g_it[0], u = u_it[0];
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                dp_u4_r2(g, sm.sx + k * 32, ag0, ag1, has1);
                if (k < 3) { g_it += 256u; g = g_it[0]; } else if (pass == 0) { g_it += 1280u; g = g_it[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r2(u, sm.sx + k * 32, au0, au1, has1);
                if (k < 3) { u_it += 256u; u = u_it[0]; } else if (pass == 0) { u_it += 1280u; u = u_it[0]; }
            }
            if (pass == 0) { __syncthreads(); sm.sx[tid] = 1u; __syncthreads(); }
        }
        __syncthreads();
        if ((tid >> 7) == 1 && (tid & 3) == 0) { sm.sp.sp_g[(tid & 127) >> 2] = ag0; sm.sp.sp_u[(tid & 127) >> 2] = au0; }
        __syncthreads();
        if (off + 2 < cnt) { __syncthreads(); }
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* d_slots_layer, const int32_t* d_ids, int n, int rr) {
    static_assert(R == 3 || R == 4 || R == 8);
    constexpr int kMaxSlots = R * 8;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const bool is_sh = HAS_SHARED && (int(blockIdx.y) == rr);
    __shared__ int32_t s_ti[kMaxSlots];
    __shared__ uint32_t sh[256];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[2];
    __shared__ uint32_t s_hsu[2];
    if (!is_sh) { if (tid < kMaxSlots) s_ti[tid] = d_ids[tid]; __syncthreads(); }
    int cnt = n; uint64_t dst_pack = 0ULL;
    const uint4* const wp0 = reinterpret_cast<const uint4*>(d_slots_layer[0]);
    const uint4* const wp1 = wp0 + 1024u;
    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1, bool has1) {
        a0 = __dp4a(w.x, xp[0], a0); if (has1) a1 = __dp4a(w.x, xp[128], a1);
    };
    #pragma unroll 1
    for (int off = 0; off < cnt; off += 2) {
        const bool has1 = (cnt - off) >= 2;
        float hsc = 0.0f; uint32_t hsu = 0u;
        u4_quant_h512_256t(nullptr, sh, s_wmax, s_wsum, tid, hsc, hsu);
        if (has1) u4_quant_h512_256t(nullptr, sh + 128, s_wmax, s_wsum, tid, hsc, hsu);
        __syncthreads();
        unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
        uint4 w0 = wp0[0], w1 = wp1[0];
        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            dp_u4_r2(w0, sh + kt * 32 + k4, a0_0, a0_1, has1);
            if (kt < 3) w0 = wp0[(kt + 1) * 256];
            dp_u4_r2(w1, sh + kt * 32 + k4, a1_0, a1_1, has1);
            if (kt < 3) w1 = wp1[(kt + 1) * 256];
        }
        if (k4 == 0) { (void)dst_pack; (void)s_hsc; (void)s_hsu; }
        if (2 + off < cnt) __syncthreads();
    }
}

static inline bool imma_musa_moe_dedup_subr2_enabled() noexcept {
    const char* env_v = std::getenv("HERD_MUSA_MOE_DEDUP_SUBR2");
    return (env_v == nullptr) || (env_v[0] != '0');
}

template <int R>
static inline void imma_launch_moe_dedup_subr2_dispatch(const void* const* d_slots_layer, bool run_sh_gu, bool append_sh, cudaStream_t st) {
    static_assert(R == 3 || R == 4 || R == 8);
    if (run_sh_gu) imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, 1), 256, 0, st>>>(d_slots_layer);
    else imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false><<<dim3(16, 1), 256, 0, st>>>(d_slots_layer);
    if (append_sh) imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true><<<dim3(16, 1), 256, 0, st>>>(d_slots_layer);
    else imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false><<<dim3(16, 1), 256, 0, st>>>(d_slots_layer);
}

template <int R>
static inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer, bool do_inline_route, bool run_sh_gu, bool append_sh, cudaStream_t st) {
    if (do_inline_route) { imma_u4_route_top8_batch_kernel<<<1, 256, 0, st>>>(d_slots_layer); }
    if constexpr (R >= 3) {
        if (imma_musa_moe_dedup_subr2_enabled()) {
            imma_launch_moe_dedup_subr2_dispatch<R>(d_slots_layer, run_sh_gu, append_sh, st);
            return;
        }
    }
    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, 1), 256, 0, st>>>(d_slots_layer);
    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false><<<dim3(16, 1), 256, 0, st>>>(d_slots_layer);
}

#endif
"""


def _replace_once(src: str, old: str, new: str) -> str:
    idx = src.find(old)
    assert idx >= 0, f"Mutant anchor not found: {old!r}"
    return src[:idx] + new + src[idx + len(old) :]


def _replace_nth(src: str, old: str, new: str, nth: int) -> str:
    pos = -1
    for _ in range(nth):
        pos = src.find(old, pos + 1)
        assert pos >= 0, f"Mutant anchor #{nth} not found: {old!r}"
    return src[:pos] + new + src[pos + len(old) :]


class MutantSpec(NamedTuple):
    name: str
    expected_rule_prefix: str
    mutate: object  # Callable[[str], str]


MUTANTS: Tuple[MutantSpec, ...] = (
    # ---- R1: INLINE_TOP8 unroll1 ----
    MutantSpec(
        "M01_R1_DROP_UNROLL1_R2",
        "R1_INLINE_TOP8_R2_NO_UNROLL1",
        lambda s: _replace_nth(s, "#pragma unroll 1\n                    for (int j = 0; j < 8; ++j)", "for (int j = 0; j < 8; ++j)", 1),
    ),
    MutantSpec(
        "M02_R1_DROP_UNROLL1_R4",
        "R1_INLINE_TOP8_R4_NO_UNROLL1",
        lambda s: _replace_nth(s, "#pragma unroll 1\n                    for (int j = 0; j < 8; ++j)", "for (int j = 0; j < 8; ++j)", 2),
    ),
    # ---- R2: O1 R==2 single-ptr + s_ti[2] + epilogue shrink + m8a1 fence ----
    MutantSpec(
        "M03_R2_KEEP_DUAL_PTR_XP1",
        "R2_DP_U4_R2_DUAL_PTR",
        lambda s: _replace_once(
            s,
            "auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp,",
            "auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp0, const uint32_t* xp1,",
        ),
    ),
    MutantSpec(
        "M04_R2_DROP_STI2_MSUB",
        "R2_STI2_MSUB_MISSING",
        lambda s: _replace_once(s, "s_ti[2] = m_sub;", "// dropped s_ti[2]"),
    ),
    MutantSpec(
        "M05_R2_STI_WAR_RACE",
        "R2_STI_WAR_RACE",
        lambda s: _replace_once(
            s,
            "__syncthreads();\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n            s_ti[2] = m_sub;\n        }",
            "if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n            s_ti[2] = m_sub;\n        }\n        __syncthreads();",
        ),
    ),
    MutantSpec(
        "M06_R2_EPILOGUE_LEAK_IS_SH",
        "R2_EPILOGUE_STALE_IS_SH",
        lambda s: _replace_once(
            s,
            "const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == rr);",
            "const bool ep_is_sh = is_sh;",
        ),
    ),
    MutantSpec(
        "M07_R2_EPILOGUE_LEAK_MSUB",
        "R2_EPILOGUE_STALE_MSUB",
        lambda s: _replace_once(
            s,
            "const bool ep_has1 = (s_ti[2] >= 2);",
            "const bool ep_has1 = (m_sub >= 2);",
        ),
    ),
    MutantSpec(
        "M08_R2_DROP_ASM_BARRIER",
        "R2_M8A1_MISSING_ASM_BARRIER",
        lambda s: _replace_nth(s, 'asm volatile("" ::: "memory");', "// removed asm", 1),
    ),
    MutantSpec(
        "M09_R2_DROP_8U_256U_LITERAL",
        "R2_M8A1_PASS_LITERAL_WGP",
        lambda s: _replace_once(s, "wgp += 8u * 256u - 3u * 256u;", "wgp += 1280u;"),
    ),
    # ---- R3: O2 SubR=2 GU kernel ----
    MutantSpec(
        "M10_R3_SUBR2_GU_MUTATE_WGP",
        "R3_SUBR2_GU_MUTATES_OUTER_WGP",
        lambda s: _replace_once(
            s,
            "if (k + 1 < 4) { wg_it += 256u; g = wg_it[0]; } else if (pass == 0) { wg_it += 8u * 256u - 3u * 256u; g = wg_it[0]; }",
            "if (k + 1 < 4) { wgp += 256u; g = wgp[0]; } else if (pass == 0) { wgp += 8u * 256u - 3u * 256u; g = wgp[0]; }",
        ),
    ),
    MutantSpec(
        "M11_R3_SUBR2_GU_DROP_INTER_CHUNK_SYNC",
        "R3_SUBR2_GU_MISSING_INTER_CHUNK_SYNC",
        lambda s: _replace_nth(s, "if (off + kSubR < cnt) __syncthreads();", "// dropped inter-chunk WAR", 1),
    ),
    MutantSpec(
        "M12_R3_SUBR2_GU_DROP_PASS0_SWAP_SYNC",
        "R3_SUBR2_GU_PASS0_SYNC_MISSING",
        lambda s: _replace_nth(
            s,
            "if (pass == 0) {\n                __syncthreads();\n                sm.sx[tid] = q0_hi;",
            "if (pass == 0) {\n                sm.sx[tid] = q0_hi;",
            2,
        ),
    ),
    MutantSpec(
        "M13_R3_SUBR2_GU_DROP_ASM_BARRIER",
        "R3_SUBR2_GU_MISSING_ASM_BARRIER",
        lambda s: _replace_nth(s, 'asm volatile("" ::: "memory");', "// dropped subr2 asm", 2),
    ),
    MutantSpec(
        "M14_R3_SUBR2_GU_WRONG_LAUNCH_BOUNDS",
        "R3_SUBR2_GU_LAUNCH_BOUNDS",
        lambda s: _replace_once(
            s,
            "__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
            "__global__ void __launch_bounds__(256, 2)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
        ),
    ),
    MutantSpec(
        "M15_R3_SUBR2_GU_WRONG_STATIC_ASSERT",
        "R3_SUBR2_GU_STATIC_ASSERT",
        lambda s: _replace_nth(s, "static_assert(R == 3 || R == 4 || R == 8);", "static_assert(R == 2 || R == 3 || R == 4 || R == 8);", 1),
    ),
    MutantSpec(
        "M16_R3_SUBR2_GU_SMEM_OVER_3KB",
        "R3_SUBR2_GU_SMEM_R4",
        lambda s: _replace_nth(s, "constexpr int kSxWords = 512;", "constexpr int kSxWords = 1024;", 2),
    ),
    MutantSpec(
        "M17_R3_SUBR2_GU_LOCAL_ARRAY_LMEM",
        "R3_SUBR2_GU_LMEM",
        lambda s: _replace_once(
            s,
            "const uint4* wg_it = wgp;",
            "float spill_tmp[8]; const uint4* wg_it = wgp;",
        ),
    ),
    MutantSpec(
        "M18_R3_SUBR2_GU_GLOBAL_ATOMIC",
        "R3_SUBR2_GU_ATOMIC",
        lambda s: _replace_once(
            s,
            "(void)col; (void)d_sub; (void)b32;",
            "atomicAdd(h_buf, 1.0f); (void)col; (void)d_sub; (void)b32;",
        ),
    ),
    MutantSpec(
        "M19_R3_SUBR2_GU_STI_CLOBBER_NO_WAR",
        "R3_SUBR2_GU_STI_UNSAFE_WRITE",
        lambda s: _replace_nth(
            s,
            "eid = s_ti[a];\n        if (eid < 0) return;",
            "eid = s_ti[a];\n        if (tid == 0) s_ti[0] = eid;\n        if (eid < 0) return;",
            2,
        ),
    ),
    MutantSpec(
        "M20_R3_SUBR2_GU_OUTSIDE_MUSA_BUILD",
        "R3_SUBR2_GU_MUSA_GUARD",
        lambda s: _replace_once(
            s,
            "template <int R, bool HAS_SHARED>\n__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
            "#endif\ntemplate <int R, bool HAS_SHARED>\n__global__ void __launch_bounds__(256, 4)\nimma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
        ) + "\n#if defined(__MUSA_BUILD__)\n#endif\n",
    ),
    # ---- R4: O2 SubR=2 Down kernel ----
    MutantSpec(
        "M21_R4_SUBR2_DOWN_DROP_INTER_CHUNK_SYNC",
        "R4_SUBR2_DOWN_MISSING_INTER_CHUNK_SYNC",
        lambda s: _replace_nth(s, "if (off + kSubR < cnt) __syncthreads();", "// dropped down inter-chunk WAR", 2),
    ),
    MutantSpec(
        "M22_R4_SUBR2_DOWN_KSUBR4_BLOAT",
        "R4_SUBR2_DOWN_KSUBR",
        lambda s: _replace_nth(s, "constexpr int kSubR = 2;", "constexpr int kSubR = 4;", 2),
    ),
    MutantSpec(
        "M23_R4_SUBR2_DOWN_UNION_WMAX_WSUM",
        "R4_SUBR2_DOWN_WMAX_WSUM_ALIASED",
        lambda s: _replace_once(
            s,
            "__shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];",
            "__shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } wu;",
        ),
    ),
    # ---- R5: Zero-pollution dispatch & default-ON guard (Wave M10-P2) ----
    MutantSpec(
        "M24_R5_DEFAULT_OFF_ENV",
        "R5_TOGGLE_NOT_DEFAULT_ON",
        lambda s: _replace_once(s, "return !(v && v[0] == '0');", "return v && v[0] == '1';"),
    ),
    MutantSpec(
        "M25_R5_HELPER_NAME_HAS_ROUTE",
        "R5_HELPER_NAME_POLLUTES_ROUTE",
        lambda s: s.replace("imma_launch_moe_dedup_subr2_compute", "imma_launch_moe_dedup_subr2_route_compute"),
    ),
    MutantSpec(
        "M26_R5_SKIP_PREROUTE_ORDER",
        "R5_SUBR2_BEFORE_PREROUTE",
        lambda s: _replace_once(
            s,
            "if (do_inline_route) {\n        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(d_slots_layer);\n    }\n    if constexpr (R >= 3) {\n        if (imma_musa_moe_dedup_subr2_enabled()) {\n            imma_launch_moe_dedup_subr2_compute<R>(d_slots_layer, n, rr, y_gu, y_dn, run_sh_gu, append_sh, st);\n            return;\n        }\n    }",
            "if constexpr (R >= 3) {\n        if (imma_musa_moe_dedup_subr2_enabled()) {\n            imma_launch_moe_dedup_subr2_compute<R>(d_slots_layer, n, rr, y_gu, y_dn, run_sh_gu, append_sh, st);\n            return;\n        }\n    }\n    if (do_inline_route) {\n        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(d_slots_layer);\n    }",
        ),
    ),
    MutantSpec(
        "M27_R5_DIRECT_INLINE_LAUNCH_IN_DEDUP_RN",
        "R5_DEDUP_RN_POLLUTED_LAUNCH",
        lambda s: _replace_once(
            s,
            "imma_launch_moe_dedup_subr2_compute<R>(d_slots_layer, n, rr, y_gu, y_dn, run_sh_gu, append_sh, st);",
            "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);",
        ),
    ),
    MutantSpec(
        "M28_R5_NO_CONSTEXPR_R_GE_4",
        "R5_SUBR2_GUARD_OR_RETURN",
        lambda s: _replace_once(s, "if constexpr (R >= 3) {", "if (R >= 4) {"),
    ),
    MutantSpec(
        "M29_R2_KLOOP_LEAK_IS_SH",
        "R2_KLOOP_LIVE_VAR_LEAK",
        lambda s: _replace_once(
            s,
            "if (has1) sm.sx[256 + tid] = q1_hi;",
            "if (has1 || is_sh) sm.sx[256 + tid] = q1_hi;",
        ),
    ),
    MutantSpec(
        "M30_R3_SUBR2_GU_32BIT_PACK",
        "R3_SUBR2_GU_PACK_NOT_U64",
        lambda s: _replace_nth(s, "uint64_t dst_pack = 0ULL;", "uint32_t dst_pack = 0u;", 2),
    ),
    # ---- R=3 extension: legacy kSubR mapping + subr2 R==3 admission ----
    MutantSpec(
        "M31_LEGACY_KSUBR_EQ2_FORM",
        "R2_KSUBR_LEGACY_MAPPING",
        lambda s: _replace_once(s, "constexpr int kSubR = (R <= 3) ? 2 : 4;", "constexpr int kSubR = (R == 2) ? 2 : 4;"),
    ),
    MutantSpec(
        "M32_LEGACY_KSUBR_LE2_FORM",
        "R2_KSUBR_LEGACY_MAPPING",
        lambda s: _replace_once(s, "constexpr int kSubR = (R <= 3) ? 2 : 4;", "constexpr int kSubR = (R <= 2) ? 2 : 4;"),
    ),
    MutantSpec(
        "M33_LEGACY_KSUBR_LE4_FORM",
        "R2_KSUBR_LEGACY_MAPPING",
        lambda s: _replace_once(s, "constexpr int kSubR = (R <= 3) ? 2 : 4;", "constexpr int kSubR = (R <= 4) ? 2 : 4;"),
    ),
    MutantSpec(
        "M34_R3_SUBR2_GU_DELETE_R3",
        "R3_SUBR2_GU_STATIC_ASSERT",
        lambda s: _replace_nth(s, "static_assert(R == 3 || R == 4 || R == 8);", "static_assert(R == 4 || R == 8);", 1),
    ),
    MutantSpec(
        "M35_R5_GUARD_CONSTEXPR_R_GE_4",
        "R5_SUBR2_GUARD_OR_RETURN",
        lambda s: _replace_once(
            s,
            "if constexpr (R >= 3) {\n        if (imma_musa_moe_dedup_subr2_enabled()) {\n            imma_launch_moe_dedup_subr2_compute<R>",
            "if constexpr (R >= 4) {\n        if (imma_musa_moe_dedup_subr2_enabled()) {\n            imma_launch_moe_dedup_subr2_compute<R>",
        ),
    ),
    MutantSpec(
        "M36_R5_HELPER_DELETE_R3",
        "R5_HELPER_STATIC_ASSERT",
        lambda s: _replace_nth(s, "static_assert(R == 3 || R == 4 || R == 8);", "static_assert(R == 4 || R == 8);", 3),
    ),
)


# =============================================================================
# Part 5: Unit Tests (CCT Oracle, Counterexample Witnesses, Meta-QA, Live Repo)
# =============================================================================


class TestWaveM10OCCTOracleAndWitnesses(unittest.TestCase):
    """R6.1: Algorithm G Constrained Combinatorial Testing (0-ULP Oracle + 5 Quantitative Witnesses)."""

    @classmethod
    def setUpClass(cls) -> None:
        rng = random.Random(20261211)
        # Deterministic 64-row Contig64 U4 Gate/Up (K=2048) & Down (K=512 x 2 b64 blocks) weights
        g_rows = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(64)]
        u_rows = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(64)]
        d0_rows = [[rng.randint(0, 15) for _ in range(512)] for _ in range(64)]
        d1_rows = [[rng.randint(0, 15) for _ in range(512)] for _ in range(64)]

        cls.g_u4, cls.wg_sum = pack_u4_contig64_block(g_rows, 2048)
        cls.u_u4, cls.wu_sum = pack_u4_contig64_block(u_rows, 2048)
        cls.d0_u4, wd_sum0 = pack_u4_contig64_block(d0_rows, 512)
        cls.d1_u4, wd_sum1 = pack_u4_contig64_block(d1_rows, 512)
        cls.wd_sum = wd_sum0 + wd_sum1

        cls.wg_sc = [f32(rng.uniform(0.008, 0.035)) for _ in range(64)]
        cls.wu_sc = [f32(rng.uniform(0.008, 0.035)) for _ in range(64)]
        cls.wd_sc = [f32(rng.uniform(0.010, 0.040)) for _ in range(128)]

        # Build 8 quantized token activations (512 uint32 = 2048 uint8 bytes each)
        cls.x_sets: Dict[str, Tuple[List[List[int]], List[float], List[int]]] = {}
        for kind in ("normal", "zero_row", "saturated"):
            xs_u32: List[List[int]] = []
            xs_sc: List[float] = []
            xs_su: List[int] = []
            for t in range(8):
                if kind == "zero_row" and t % 2 == 1:
                    words = [0x80808080] * 512
                    xs_u32.append(words)
                    xs_sc.append(0.0)
                    xs_su.append(2048 * 128)
                else:
                    words = []
                    xsum = 0
                    for _ in range(512):
                        w = 0
                        for b in range(4):
                            val = (1 if (t + b) & 1 else 255) if kind == "saturated" else rng.randint(1, 255)
                            w |= val << (b * 8)
                            xsum += val
                        words.append(w)
                    xs_u32.append(words)
                    xs_sc.append(f32(rng.uniform(0.005, 0.025)))
                    xs_su.append(xsum)
            cls.x_sets[kind] = (xs_u32, xs_sc, xs_su)

    def _build_routing_ids(self, row: CCTRow) -> Tuple[List[int], int]:
        """Construct concrete `d_ids` (length R*8) and target CTA `a` matching `row`."""
        rr = row.n * 8
        d_ids = [100 + i for i in range(row.R * 8)]  # distinct baseline expert ids
        if row.route_kind == "shared_full":
            return d_ids, rr
        if row.route_kind == "neg1_eid":
            d_ids[3] = -1
            return d_ids, 3
        if row.route_kind == "same_tok_dup":
            # Token 0 has duplicate expert 42 at slots 1 and 5 -> slot 5 gets !first_in_tok (cnt=1)
            d_ids[1] = 42
            d_ids[5] = 42
            return d_ids, 5
        if row.route_kind == "unique":
            return d_ids, 2
        # cross_tok_dedup: inject expert 77 across `target_cnt` tokens at varied slot indices
        for t in range(row.target_cnt):
            slot = (t * 3 + 1) & 7
            d_ids[t * 8 + slot] = 77
        return d_ids, 1

    def test_cct_subr2_vs_ksubr4_bit_exact_0ulp(self) -> None:
        """All 14 Algorithm G CCT rows match legacy kSubR=4 at strictly 0-ULP (GU + Inline-q512 Down)."""
        rng = random.Random(998244353)
        for row in CCT_CASES:
            with self.subTest(case=row.name):
                d_ids, a = self._build_routing_ids(row)
                cnt, _, dst_pack, tok_pack = dedup_route_plan(d_ids, row.n, a, is_sh=row.has_shared)
                self.assertEqual(cnt, row.target_cnt, f"{row.name}: dedup cnt mismatch")

                x_u32, x_sc, x_su = self.x_sets[row.act_kind]
                g_os = 0.85 if row.has_shared else 1.0
                u_os = 1.15 if row.has_shared else 1.0
                d_os = 0.90 if row.has_shared else 1.0

                gu_ref = sim_gu_ksubr4_ref(
                    self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                    x_u32, x_sc, x_su, cnt, dst_pack, tok_pack, row.clamp, g_os, u_os, row_count=8,
                )
                gu_sub2 = sim_gu_subr2(
                    self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                    x_u32, x_sc, x_su, cnt, dst_pack, tok_pack, row.clamp, g_os, u_os, row_count=8,
                )
                self.assertEqual(set(gu_ref.keys()), set(gu_sub2.keys()), f"{row.name}: GU dst key set mismatch")
                for dst_idx in gu_ref:
                    for r in range(8):
                        self.assertEqual(
                            f32_bits(gu_ref[dst_idx][r]),
                            f32_bits(gu_sub2[dst_idx][r]),
                            f"{row.name}: GU 0-ULP mismatch at dst={dst_idx}, row={r}",
                        )

                # Down projection (512-element h_rows derived from GU outputs + deterministic fill)
                h_rows: Dict[int, List[float]] = {}
                for dst_idx, gvec in gu_sub2.items():
                    if row.act_kind == "zero_row" and (dst_idx & 1):
                        h_rows[dst_idx] = [0.0] * 512
                    else:
                        h_rows[dst_idx] = [
                            gvec[i] if i < len(gvec) else f32(rng.uniform(-2.0, 2.0)) for i in range(512)
                        ]
                dn_ref = sim_down_generic(
                    self.d0_u4, self.d1_u4, self.wd_sc, self.wd_sum, h_rows, cnt, dst_pack,
                    chunk_size=4, d_oscale=d_os, rows_per_block=8,
                )
                dn_sub2 = sim_down_generic(
                    self.d0_u4, self.d1_u4, self.wd_sc, self.wd_sum, h_rows, cnt, dst_pack,
                    chunk_size=2, d_oscale=d_os, rows_per_block=8,
                )
                self.assertEqual(set(dn_ref.keys()), set(dn_sub2.keys()), f"{row.name}: Down dst key set mismatch")
                for dst_idx in dn_ref:
                    for r in range(16):
                        self.assertEqual(
                            f32_bits(dn_ref[dst_idx][r]),
                            f32_bits(dn_sub2[dst_idx][r]),
                            f"{row.name}: Down 0-ULP mismatch at dst={dst_idx}, row={r}",
                        )

    def test_r2_single_ptr_and_sti2_epilogue_equivalence(self) -> None:
        """Verify R==2 single-ptr dp_u4_r2 + s_ti[2] epilogue reload matches kSubR=4 for cnt in {1, 2}."""
        x_u32, x_sc, x_su = self.x_sets["normal"]
        for has_sh in (False, True):
            for cnt in (1, 2):
                d_ids = [10, 20, 30, 40, 50, 60, 70, 80, 10, 21, 31, 41, 51, 61, 71, 81]
                a = 16 if has_sh else (0 if cnt == 2 else 1)
                n_tok = cnt if has_sh else 2
                got_cnt, eid, dst_pack, tok_pack = dedup_route_plan(d_ids, n_tok, a, is_sh=has_sh)
                self.assertEqual(got_cnt, cnt)
                # Model s_ti[0..2] parking + epilogue local recomputation
                s_ti_parked = (eid, (dst_pack & 0xFFFF) | ((tok_pack & 0xFFFF) << 16), min(2, got_cnt))
                ep_is_sh = has_sh and (a == 16)
                ep_has1 = s_ti_parked[2] >= 2
                self.assertEqual(ep_is_sh, has_sh)
                self.assertEqual(ep_has1, cnt == 2)

                ref = sim_gu_ksubr4_ref(
                    self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                    x_u32, x_sc, x_su, got_cnt, dst_pack, tok_pack, 1.25, row_count=8,
                )
                sub2 = sim_gu_subr2(
                    self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                    x_u32, x_sc, x_su, got_cnt, dst_pack, tok_pack, 1.25, row_count=8,
                )
                for k in ref:
                    self.assertEqual([f32_bits(v) for v in ref[k]], [f32_bits(v) for v in sub2[k]])

    def test_witness_w1_wgp_drift_silent_for_cnt_le_2_catastrophic_for_cnt_ge_3(self) -> None:
        """Witness W1: Mutating outer `wgp`/`wup` silently passes cnt in {1, 2} and corrupts cnt >= 3!"""
        x_u32, x_sc, x_su = self.x_sets["normal"]
        # cnt=1 and cnt=2: single chunk -> outer pointer drift never triggers -> 0.0 error (stealthy trap!)
        for safe_cnt in (1, 2):
            dst_pack = 0x0706050403020100
            tok_pack = 0x0706050403020100
            ref = sim_gu_ksubr4_ref(
                self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                x_u32, x_sc, x_su, safe_cnt, dst_pack, tok_pack, 0.0, row_count=8,
            )
            buggy = sim_gu_subr2(
                self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                x_u32, x_sc, x_su, safe_cnt, dst_pack, tok_pack, 0.0, row_count=8,
                bug_mutate_outer_wgp=True,
            )
            max_err = max(abs(ref[d][r] - buggy[d][r]) for d in ref for r in range(8))
            self.assertEqual(max_err, 0.0, f"W1 expected stealthy 0-err at cnt={safe_cnt}")

        # cnt=3 and cnt=5: chunk #2 starts at drifted wgp (+2816 uint4 words) -> catastrophic corruption!
        for fail_cnt in (3, 5):
            dst_pack = 0x0706050403020100
            tok_pack = 0x0706050403020100
            ref = sim_gu_ksubr4_ref(
                self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                x_u32, x_sc, x_su, fail_cnt, dst_pack, tok_pack, 0.0, row_count=8,
            )
            buggy = sim_gu_subr2(
                self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                x_u32, x_sc, x_su, fail_cnt, dst_pack, tok_pack, 0.0, row_count=8,
                bug_mutate_outer_wgp=True,
            )
            # Chunk 0 (dst 0,1) still matches, chunk >=1 (dst 2..fail_cnt-1) diverges catastrophically!
            chunk0_err = max(abs(ref[d][r] - buggy[d][r]) for d in (0, 1) for r in range(8))
            chunk1_err = max(abs(ref[d][r] - buggy[d][r]) for d in range(2, fail_cnt) for r in range(8))
            self.assertEqual(chunk0_err, 0.0)
            self.assertGreater(chunk1_err, 1e-2, f"W1 must witness huge drift error at cnt={fail_cnt}")

    def test_witness_w2_wrong_pass0_delta(self) -> None:
        """Witness W2: Using `+8*256` instead of `+8*256 - 3*256` (+1280) corrupts Pass 1 weights."""
        x_u32, x_sc, x_su = self.x_sets["normal"]
        ref = sim_gu_ksubr4_ref(
            self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
            x_u32, x_sc, x_su, 2, 0x0100, 0x0100, 0.0, row_count=8,
        )
        buggy = sim_gu_subr2(
            self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
            x_u32, x_sc, x_su, 2, 0x0100, 0x0100, 0.0, row_count=8,
            bug_wrong_pass0_delta=True,
        )
        max_err = max(abs(ref[d][r] - buggy[d][r]) for d in ref for r in range(8))
        self.assertGreater(max_err, 1e-2)

    def test_witness_w3_odd_tail_dropped(self) -> None:
        """Witness W3: Loop `off + 2 <= cnt` silently passes even cnt and drops odd tail rows (3, 5, 7)."""
        x_u32, x_sc, x_su = self.x_sets["normal"]
        for even_cnt in (2, 4):
            got = sim_gu_subr2(
                self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                x_u32, x_sc, x_su, even_cnt, 0x0706050403020100, 0x0706050403020100, 0.0,
                row_count=4, bug_drop_odd_tail=True,
            )
            self.assertEqual(len(got), even_cnt)
        for odd_cnt in (3, 5, 7):
            got = sim_gu_subr2(
                self.g_u4, self.u_u4, self.wg_sc, self.wg_sum, self.wu_sc, self.wu_sum,
                x_u32, x_sc, x_su, odd_cnt, 0x0706050403020100, 0x0706050403020100, 0.0,
                row_count=4, bug_drop_odd_tail=True,
            )
            self.assertNotIn(odd_cnt - 1, got, f"W3 expected missing tail dst {odd_cnt - 1}")
            self.assertEqual(len(got), odd_cnt - 1)

    def test_witness_w4_32bit_pack_truncation_at_r8_cnt_ge_5(self) -> None:
        """Witness W4: 32-bit `dst_pack` passes R=4 (`cnt <= 4`) but corrupts R=8 (`cnt >= 5`)."""
        d_ids = [100 + i for i in range(64)]
        for t in range(8):
            d_ids[t * 8 + 2] = 99
        cnt64, _, dp64, tp64 = dedup_route_plan(d_ids, 8, 2, is_sh=False, pack_bits=64)
        cnt32, _, dp32, tp32 = dedup_route_plan(d_ids, 8, 2, is_sh=False, pack_bits=32)
        self.assertEqual(cnt64, 8)
        self.assertEqual(cnt32, 8)
        # First 4 slots (off 0..3) match identically
        self.assertEqual(dp64 & 0xFFFFFFFF, dp32 & 0xFFFFFFFF)
        # Slots 4..7 vanish to 0 in 32-bit pack -> overwrites dst 0 and drops slots 34, 42, 50, 58!
        self.assertEqual((dp32 >> 32) & 0xFFFFFFFF, 0)
        self.assertEqual([(dp64 >> (i * 8)) & 0xFF for i in range(4, 8)], [34, 42, 50, 58])
        self.assertEqual([(tp64 >> (i * 8)) & 0xFF for i in range(4, 8)], [4, 5, 6, 7])

    def test_witness_w5_sti_war_race_clobbers_other_warps(self) -> None:
        """Witness W5: Overwriting `s_ti[0..2]` before WAR `__syncthreads()` corrupts Warp 1..7 dedup."""
        # Token 0 slots 0..7 = [12, 13, 14, 15, 16, 17, 18, 19], Token 1 slot 0 = 12 (dup of slot 0!)
        # For CTA a=1 (eid=13), Warp 0 races ahead and parks s_ti[0]=13, s_ti[1]=dt_sub, s_ti[2]=1
        # while Warp 1..7 haven't finished reading s_ti[0..15]:
        clean_sti = [12, 13, 14, 15, 16, 17, 18, 19, 12, 21, 22, 23, 24, 25, 26, 27]
        # Legitimate CTA a=1 sees eid=13, first_in_tok=True (s_ti[0]==12 != 13), cnt=1
        c_ok, e_ok, _, _ = dedup_route_plan(clean_sti, 2, a=1, is_sh=False)
        self.assertEqual((c_ok, e_ok), (1, 13))
        # After WAR clobber by Warp 0: s_ti[0] becomes 13, s_ti[1] becomes 0x00000001 (dt_sub!), s_ti[2] becomes 1
        raced_sti = list(clean_sti)
        raced_sti[0] = 13
        raced_sti[1] = 0x00000001
        raced_sti[2] = 1
        c_bad, e_bad, _, _ = dedup_route_plan(raced_sti, 2, a=1, is_sh=False)
        # Warp 1..7 read corrupted eid=1 (instead of 13) -> completely wrong expert weights loaded!
        self.assertNotEqual(e_bad, e_ok)
        self.assertEqual((c_bad, e_bad), (1, 1))


class TestWaveM10OMetaQA(unittest.TestCase):
    """R6.2: Closed-Loop Meta-QA (2 Heterogeneous Legal Goldens 0% FP + 36 Mutants 100% Kill)."""

    def test_golden_style_a_zero_false_positives(self) -> None:
        errs = audit_wave_m10o(GOLDEN_STYLE_A)
        self.assertEqual(errs, [], f"GOLDEN_STYLE_A false positive(s): {errs}")

    def test_golden_style_b_zero_false_positives(self) -> None:
        errs = audit_wave_m10o(GOLDEN_STYLE_B)
        self.assertEqual(errs, [], f"GOLDEN_STYLE_B false positive(s): {errs}")

    def test_all_36_targeted_mutants_killed_with_exact_diagnostics(self) -> None:
        self.assertEqual(len(MUTANTS), 36)
        for m in MUTANTS:
            with self.subTest(mutant=m.name):
                mutated = m.mutate(GOLDEN_STYLE_A)
                self.assertNotEqual(mutated, GOLDEN_STYLE_A, f"{m.name}: mutation produced no-op")
                errs = audit_wave_m10o(mutated)
                self.assertTrue(
                    any(e.startswith(m.expected_rule_prefix) for e in errs),
                    f"{m.name}: expected violation starting with `{m.expected_rule_prefix}`, got {errs}",
                )


class TestWaveM10OLiveRepo(unittest.TestCase):
    """Live Repo Contract Audit against `features/grouped-moe/src/imma_u4_experts.hip`."""

    def test_live_imma_u4_experts_hip_satisfies_wave_m10o_r1_to_r5(self) -> None:
        self.assertTrue(U4_HIP_PATH.is_file(), f"Missing target HIP file: {U4_HIP_PATH}")
        src = U4_HIP_PATH.read_text(encoding="utf-8")
        errs = audit_wave_m10o(src)
        self.assertEqual(
            errs,
            [],
            "Live `imma_u4_experts.hip` Wave M10-O1+O2 contract violations:\n  - " + "\n  - ".join(errs),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
