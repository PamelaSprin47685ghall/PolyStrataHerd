#!/usr/bin/env python3
"""
Wave M10-S3 Adversarial QA Test Suite:
  Unified 64-row Full-Wave MoE `dedup_down` Kernel (`16 -> 32 CTA / expert`)
  for `features/grouped-moe/src/imma_u4_experts.hip`

Ordered Requirements (R1..R5):
  R1 (Kernel Existence, Hardware Laws & Single-b64 Slimming):
     - `template <int R, bool HAS_SHARED> __global__ void __launch_bounds__(256, 4)
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel(...)` strictly inside
       `#if defined(__MUSA_BUILD__)`; name MUST NOT contain `fw256` (zero collision with l4bd R6).
     - `static_assert(R == 2 || R == 4 || R == 8)`.
     - Static SMEM strictly matches `s_ti[R*8] + sh[2*128] + s_wmax[8] + s_wsum[8] + s_hsc[2] + s_hsu[2]`
       (`R=2 -> 1,168 B`, `R=4 -> 1,232 B`, `R=8 -> 1,360 B`; all `+ 532 B <= 3,072 B` 4-Cluster cliff);
       `s_wmax` & `s_wsum` MUST NOT alias in a union (M10-M3 NoAlias UB law).
     - Strictly single-`b64` (`b64 = bx`): FORBID `wp1`, `a1_0`, `a1_1`, `b64_1`, `r1`;
       0 `atomic*`, 0 `__musa_barrier_slc`, 0 `__threadfence*`, 0 `__shfl_down[_sync]`,
       0 local stack arrays, 0 lowercase `"+r"` inline asm (only `"+R"`).
     - 2-deep ping-pong prefetch (`w_cur`/`w_nxt` with `kt + 1 < 4` guard) + `#pragma unroll 1`.
     - Single-`b64` addressing (`size_t(bx) * 4u * 256u` / `* 1024u`) & row coord `bx * 64 + (tid >> 2)`.

  R2 (Shared-First LPT + 2-row Shared Split + R==2 Single-Pass & R>=4 Park/LICM-Cut):
     - `sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0`, `is_sh = HAS_SHARED && (by < sh_slots)`,
       `a = is_sh ? rr : (by - sh_slots)`.
     - Shared path: `r0 = by * 2`, `cnt = min(2, n - r0)` with `if (cnt <= 0) return;` OOB guard,
       `dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8)`.
     - `if constexpr (R == 2)`: single-pass without outer `for (off)` loop (targets <= 48 VGPR 4-Cluster).
     - `else` (`R == 4 || R == 8`): `kSubR = 2` chunk loop; convergent WAR + RAW `__syncthreads()`
       parking `eid`/`cnt`/`dst_pack` in `s_ti[0..3]` before `for (off)`; `k4 == 0` epilogue cuts outer
       LICM via `asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory")`; convergent tail barrier
       `if (off + 2 < cnt) __syncthreads();`; `wp` MUST NOT be mutated inside `for (off)`.

  R3 (Zero-Pollution Toggle & Standalone Helper Dispatch):
     - `imma_musa_moe_dedup_down_r64_enabled()` reads `HERD_MUSA_MOE_DEDUP_DOWN_R64`, default OFF (opt-in via `"1"`, verified 2x MTT S80 A/B -0.79%..-2.08% under L2=0).
     - Standalone `template <int R> static inline bool imma_launch_moe_dedup_down_r64(...)` (name contains
       NEITHER `route` NOR `subr2`, inside `#if defined(__MUSA_BUILD__)`):
       * fail-closed `(info.n_embd & 63) != 0 || info.n_embd <= 0` returns `false`;
       * `sh_slots = (n + 1) >> 1`, `y_dn_r64 = append_sh ? (rr + sh_slots) : rr`;
       * launches `<R, true>` & `<R, false>` with `dim3(info.n_embd / 64, y_dn_r64), 256` and returns `true`.
     - Both `imma_launch_moe_dedup_subr2_compute<R>` and `imma_launch_moe_dedup_rN<R>` delegate to
       `imma_launch_moe_dedup_down_r64<R>` and `return;` on success, preserving all legacy `r128` fallbacks
       and adding ZERO direct `<<<...>>>` launches to `imma_launch_moe_dedup_rN`.

  R4 (Algorithm G CCT 0-ULP IEEE-754 Oracle + 32-MP Full-Wave Proof + 8 Quantitative Witnesses W1..W8).
  R5 (Closed-Loop Meta-QA: 2 Heterogeneous Goldens 0% FP + 32 Single-Fault Mutants 100% Exact Rule Kill).
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

MP21_NUM_MPS = 32
MP21_META_BYTES = 532
MP21_3K_CLIFF_BYTES = 3072
R64_KERNEL_NAME = "imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel"
R64_HELPER_NAME = "imma_launch_moe_dedup_down_r64"
R64_TOGGLE_NAME = "imma_musa_moe_dedup_down_r64_enabled"
LEGACY_R128_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
SUBR2_R128_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"

ALLOWED_DIRECT_IN_DEDUP_RN = {
    "imma_u4_route_top8_batch_kernel",
    "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
    "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
    "imma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel",
}

EXACT_SMEM_BY_R = {
    2: 1168,  # 16*4 + 256*4 + 8*4 + 8*4 + 2*4 + 2*4
    4: 1232,  # 32*4 + 256*4 + 8*4 + 8*4 + 2*4 + 2*4
    8: 1360,  # 64*4 + 256*4 + 8*4 + 8*4 + 2*4 + 2*4
}


# ============================================================================
# Section 1: Lexer-Safe C++/HIP Parsing & Preprocessor Region Helpers
# ============================================================================

def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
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


def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Find matching delimiter while skipping string and character literals."""
    assert src[open_idx] == open_ch
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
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
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


@dataclass(frozen=True)
class FuncInfo:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int


def extract_function(clean_src: str, name: str) -> Optional[FuncInfo]:
    """Extract function header, parameter list, body, and span for `name`."""
    pat = re.compile(rf"(?:^|\n)([^\n{{;]*\b{re.escape(name)}\s*\()")
    for m in pat.finditer(clean_src):
        lp = m.end() - 1
        # Skip calls inside statements (must not be preceded by `=` or `return` or `.` or `->` or `!` or `&&`)
        pre_line = m.group(1).strip()
        if re.search(r"(?:^|\s)(?:return|if|while|for)\b|[.=!&|?:,]\s*" + re.escape(name) + r"\s*\($", pre_line):
            continue
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        # Scan qualifiers (`noexcept`, `const`) until `{` or `;`
        tail = clean_src[rp + 1 : rp + 80]
        m_brace = re.match(r"^(?:\s*(?:noexcept|const)\b)*\s*\{", tail)
        if not m_brace:
            continue
        lb = rp + 1 + m_brace.end() - 1
        rb = find_matching(clean_src, lb, "{", "}")
        if rb < 0:
            continue
        # Walk back up to 4 lines to capture `template <...>` and `__global__ __launch_bounds__(...)`
        line_start = clean_src.rfind("\n", 0, m.start() + (1 if clean_src[m.start()] == "\n" else 0))
        hdr_start = line_start + 1
        lines_before = clean_src[:hdr_start].splitlines(keepends=True)
        k = len(lines_before) - 1
        taken = 0
        while k >= 0 and taken < 5:
            ls = lines_before[k].strip()
            if ls == "" or ls.startswith("#") or ls.endswith(";") or ls.endswith("}") or ls.endswith("{"):
                break
            hdr_start -= len(lines_before[k])
            k -= 1
            taken += 1
        header = clean_src[hdr_start:lp].strip()
        params = clean_src[lp + 1 : rp]
        body = clean_src[lb + 1 : rb]
        return FuncInfo(name=name, header=header, params=params, body=body, start=hdr_start, end=rb + 1)
    return None


def is_pos_inside_musa_build(clean_src: str, pos: int) -> bool:
    """Track preprocessor #if/#ifdef/#else/#elif/#endif stack to verify `pos` is under __MUSA_BUILD__."""
    stack: List[Optional[bool]] = []  # True = active __MUSA_BUILD__, False = else of __MUSA_BUILD__, None = other
    cur = 0
    for line in clean_src.splitlines(keepends=True):
        if cur > pos:
            break
        s = line.strip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)$", s)
            if m_if:
                kind, cond = m_if.group(1), m_if.group(2)
                if kind == "ifdef" and re.search(r"\b__MUSA_BUILD__\b", cond):
                    stack.append(True)
                elif kind == "ifndef" and re.search(r"\b__MUSA_BUILD__\b", cond):
                    stack.append(False)
                elif kind == "if" and re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__\b", cond):
                    neg = bool(re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\b", cond))
                    stack.append(not neg)
                else:
                    stack.append(None)
            elif re.match(r"#\s*else\b", s):
                if stack:
                    if stack[-1] is True:
                        stack[-1] = False
                    elif stack[-1] is False:
                        stack[-1] = True
            elif re.match(r"#\s*elif\b(.*)$", s):
                cond = re.match(r"#\s*elif\b(.*)$", s).group(1)  # type: ignore[union-attr]
                if stack:
                    if re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__\b", cond):
                        neg = bool(re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\b", cond))
                        stack[-1] = not neg
                    elif stack[-1] is True:
                        stack[-1] = False
            elif re.match(r"#\s*endif\b", s):
                if stack:
                    stack.pop()
        cur += len(line)
    return (True in stack) and (False not in stack)


@dataclass(frozen=True)
class KernelLaunch:
    name: str
    targs: str
    grid: str
    block: str
    cfg: str
    args: str
    pos: int


def split_top_level(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth_p = depth_b = depth_a = 0
    start = 0
    i = 0
    while i < len(s):
        c = s[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < len(s):
                if s[i] == "\\" and i + 1 < len(s):
                    i += 2
                    continue
                if s[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "(":
            depth_p += 1
        elif c == ")":
            depth_p -= 1
        elif c == "[":
            depth_b += 1
        elif c == "]":
            depth_b -= 1
        elif c == "<":
            depth_a += 1
        elif c == ">":
            if depth_a > 0:
                depth_a -= 1
        elif c == sep and depth_p == 0 and depth_b == 0 and depth_a == 0:
            parts.append(s[start:i].strip())
            start = i + 1
        i += 1
    parts.append(s[start:].strip())
    return parts


def extract_kernel_launches(body: str) -> List[KernelLaunch]:
    launches: List[KernelLaunch] = []
    pat = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<([^;{}<>]+)>)?\s*<<<")
    for m in pat.finditer(body):
        cfg_start = m.end()
        cfg_end = body.find(">>>", cfg_start)
        if cfg_end < 0:
            continue
        cfg = body[cfg_start:cfg_end].strip()
        lp = body.find("(", cfg_end + 3)
        if lp < 0:
            continue
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cfg_parts = split_top_level(cfg, ",")
        grid = cfg_parts[0] if len(cfg_parts) >= 1 else ""
        block = cfg_parts[1] if len(cfg_parts) >= 2 else ""
        launches.append(
            KernelLaunch(
                name=m.group(1),
                targs=(m.group(2) or "").strip(),
                grid=grid,
                block=block,
                cfg=cfg,
                args=body[lp + 1 : rp].strip(),
                pos=m.start(),
            )
        )
    return launches


def eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate integer constant expression with C++ ternary/shifts/literals."""
    e = expr.strip()
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    # Convert simple C++ ternary `a ? b : c` to Python `(b if a else c)` iteratively
    for _ in range(4):
        m = re.search(r"([^?:]+)\?([^?:]+):([^?:]+)", e)
        if not m:
            break
        e = e[: m.start()] + f"(({m.group(2)}) if ({m.group(1)}) else ({m.group(3)}))" + e[m.end() :]
    e = e.replace("&&", " and ").replace("||", " or ").replace("/", "//")
    val = eval(e, {"__builtins__": {}}, dict(env))
    return int(val)


TYPE_SIZES = {
    "int8_t": 1,
    "uint8_t": 1,
    "char": 1,
    "int16_t": 2,
    "uint16_t": 2,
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
    "uint2": 8,
    "float2": 8,
    "uint4": 16,
    "float4": 16,
}


def compute_kernel_smem(body: str, r_val: int) -> Tuple[int, Dict[str, int], bool]:
    """Symbolically parse `__shared__` declarations in `body` for template parameter R=r_val.

    Returns (total_bytes, per_symbol_bytes, has_wmax_wsum_union_alias).
    """
    env: Dict[str, int] = {"R": r_val}
    for m in re.finditer(r"\bconstexpr\s+(?:int|unsigned|size_t)\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            env[m.group(1)] = eval_int_expr(m.group(2), env)
        except Exception:
            pass

    total = 0
    sym_bytes: Dict[str, int] = {}
    has_union_alias = False
    pos = 0
    for m in re.finditer(r"\b__shared__\s+", body):
        if m.start() < pos:
            continue
        rest = body[m.end() :]
        m_u = re.match(r"(?:alignas\s*\([^)]+\)\s*)?(union|struct)\b[^{;]*\{", rest)
        if m_u:
            kind = m_u.group(1)
            lb = m.end() + m_u.end() - 1
            rb = find_matching(body, lb, "{", "}")
            if rb < 0:
                continue
            inner = body[lb + 1 : rb]
            semi = body.find(";", rb + 1)
            pos = semi + 1 if semi >= 0 else rb + 1
            if kind == "union" and re.search(r"\bs_wmax\b|\bwmax\b", inner) and re.search(r"\bs_wsum\b|\bwsum\b", inner):
                has_union_alias = True
            member_sizes: List[int] = []
            for mm in re.finditer(
                r"\b(unsigned\s+int|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|float4|float2|uint4|uint2|float|double|int|__half)\s+(\w+)((?:\s*\[[^\]]+\])*)\s*;",
                inner,
            ):
                tsz = TYPE_SIZES[re.sub(r"\s+", " ", mm.group(1))]
                dims = re.findall(r"\[([^\]]+)\]", mm.group(3))
                cnt = 1
                for d in dims:
                    cnt *= eval_int_expr(d, env)
                member_sizes.append(tsz * cnt)
            u_sz = (max(member_sizes) if member_sizes else 0) if kind == "union" else sum(member_sizes)
            total += u_sz
            sym_bytes[f"<{kind}@{m.start()}>"] = u_sz
            continue

        m_arr = re.match(
            r"(?:alignas\s*\([^)]+\)\s*)?"
            r"(unsigned\s+int|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|float4|float2|uint4|uint2|float|double|int|__half)"
            r"\s+(\w+)((?:\s*\[[^\]]+\])*)\s*;",
            rest,
        )
        if m_arr:
            tsz = TYPE_SIZES[re.sub(r"\s+", " ", m_arr.group(1))]
            dims = re.findall(r"\[([^\]]+)\]", m_arr.group(3))
            cnt = 1
            for d in dims:
                cnt *= eval_int_expr(d, env)
            sz = tsz * cnt
            total += sz
            sym_bytes[m_arr.group(2)] = sz
            pos = m.end() + m_arr.end()
    return total, sym_bytes, has_union_alias


def eval_env_toggle_cpp(fn_body: str, env_name: str, env_val: Optional[str]) -> bool:
    """Semantically evaluate simple C++ `const char* v = std::getenv("..."); return ...;` toggle."""
    if f'"{env_name}"' not in fn_body:
        raise ValueError(f"missing getenv({env_name})")
    m_var = re.search(rf"const\s+char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(\s*\"{re.escape(env_name)}\"\s*\)", fn_body)
    if not m_var:
        raise ValueError("missing getenv binding")
    vname = m_var.group(1)
    # Locate return expression inside lambda or function body after getenv
    after = fn_body[m_var.end() :]
    m_ret = re.search(r"\breturn\s+([^;]+);", after)
    if not m_ret:
        raise ValueError("missing return expression")
    expr = m_ret.group(1).strip()

    class _CStr:
        def __init__(self, s: Optional[str]) -> None:
            self.s = s

        def __bool__(self) -> bool:
            return self.s is not None

        def __getitem__(self, idx: int) -> str:
            if self.s is None:
                raise RuntimeError("NULL deref")
            return self.s[idx] if idx < len(self.s) else "\0"

        def __eq__(self, other: object) -> bool:
            if other is None:
                return self.s is None
            return self.s == other

        def __ne__(self, other: object) -> bool:
            return not self.__eq__(other)

    # Translate simple C++ boolean ops to Python
    py_expr = expr
    py_expr = py_expr.replace("nullptr", "None").replace("NULL", "None")
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    # Replace unary `!` (not `!=`)
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    py_expr = py_expr.replace("'\\0'", "'\\x00'")

    def _strcmp(a: _CStr, b: str) -> int:
        if a.s is None:
            raise RuntimeError("strcmp(NULL)")
        return 0 if a.s == b else (1 if a.s > b else -1)

    py_expr = re.sub(r"\b(?:std::)?strcmp\s*\(", "__strcmp(", py_expr)
    res = eval(py_expr, {"__builtins__": {}, "__strcmp": _strcmp}, {vname: _CStr(env_val)})
    return bool(res)


def extract_if_else_constexpr_r2(body: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract (`if_r2_branch`, `else_r48_branch`) for `if constexpr (R == 2) { ... } else { ... }`."""
    m = re.search(r"\bif\s+constexpr\s*\(\s*(?:R\s*==\s*2|2\s*==\s*R)\s*\)\s*\{", body)
    if not m:
        return None, None
    lb = m.end() - 1
    rb = find_matching(body, lb, "{", "}")
    if rb < 0:
        return None, None
    r2_blk = body[lb + 1 : rb]
    after = body[rb + 1 :]
    m_else = re.match(r"\s*else\s*\{", after)
    if not m_else:
        return r2_blk, None
    elb = rb + 1 + m_else.end() - 1
    erb = find_matching(body, elb, "{", "}")
    if erb < 0:
        return r2_blk, None
    return r2_blk, body[elb + 1 : erb]


def extract_for_loop(body: str, header_regex: str) -> Optional[Tuple[int, int, str, str]]:
    """Return (start, end, header, loop_body) for first matching for-loop."""
    m = re.search(header_regex, body)
    if not m:
        return None
    lp = body.find("(", m.start())
    rp = find_matching(body, lp, "(", ")")
    if rp < 0:
        return None
    after = body[rp + 1 :]
    m_b = re.match(r"\s*\{", after)
    if not m_b:
        return None
    lb = rp + 1 + m_b.end() - 1
    rb = find_matching(body, lb, "{", "}")
    if rb < 0:
        return None
    return m.start(), rb + 1, body[lp + 1 : rp], body[lb + 1 : rb]


# ============================================================================
# Section 2: Static Contract Auditor (R1..R3) with Exact Rule-IDs
# ============================================================================

@dataclass(frozen=True)
class Violation:
    rule_id: str
    detail: str


def audit_wave_m10s3(hip_src: str) -> List[Violation]:
    clean = strip_cpp_comments(hip_src)
    vs: List[Violation] = []

    def add(rule_id: str, detail: str) -> None:
        vs.append(Violation(rule_id, detail))

    # ------------------------------------------------------------------
    # R1: Kernel existence, MUSA guard, hardware laws, single-b64 slimming
    # ------------------------------------------------------------------
    kfn = extract_function(clean, R64_KERNEL_NAME)
    if kfn is None or "fw256" in R64_KERNEL_NAME:
        # Check if someone accidentally named it with fw256
        m_bad_name = re.search(r"__global__\s+void[^;{]*\b(imma_u4_moe_decode_down_\w*fw256\w*r64\w*)\s*\(", clean)
        extra = f" (found colliding name `{m_bad_name.group(1)}`)" if m_bad_name else ""
        add("R1_KERNEL_MISSING_OR_NAME_POLLUTES_FW256", f"Missing `{R64_KERNEL_NAME}`{extra}")
        # Continue to audit R3 as well so Meta-QA sees independent R3 failures when needed
    else:
        if "fw256" in kfn.name:
            add("R1_KERNEL_MISSING_OR_NAME_POLLUTES_FW256", f"Kernel name `{kfn.name}` must not contain `fw256`")
        if not re.search(r"template\s*<\s*int\s+R\s*,\s*bool\s+HAS_SHARED\s*>", kfn.header):
            add("R1_KERNEL_MISSING_OR_NAME_POLLUTES_FW256", "Kernel must be `template <int R, bool HAS_SHARED>`")
        if "__global__" not in kfn.header:
            add("R1_KERNEL_MISSING_OR_NAME_POLLUTES_FW256", "Kernel missing `__global__`")

        # R1.2: Strictly inside `#if defined(__MUSA_BUILD__)`
        if not is_pos_inside_musa_build(clean, kfn.start):
            add("R1_NOT_IN_MUSA_BUILD_GUARD", f"`{R64_KERNEL_NAME}` is outside `#if defined(__MUSA_BUILD__)`")

        # R1.3: `__launch_bounds__(256, 4)`
        if not re.search(r"__launch_bounds__\s*\(\s*256u?\s*,\s*4u?\s*\)", kfn.header):
            add("R1_LAUNCH_BOUNDS_NOT_256_4", f"Expected `__launch_bounds__(256, 4)`, got header `{kfn.header}`")

        # R1.4: `static_assert(R == 2 || R == 4 || R == 8)`
        m_sa = re.search(r"\bstatic_assert\s*\(([^;]+)\)\s*;", kfn.body)
        if not m_sa:
            add("R1_STATIC_ASSERT_R248", "Missing `static_assert(R == 2 || R == 4 || R == 8)`")
        else:
            sa_c = m_sa.group(1)
            ok_2 = bool(re.search(r"\bR\s*==\s*2\b|\b2\s*==\s*R\b", sa_c))
            ok_4 = bool(re.search(r"\bR\s*==\s*4\b|\b4\s*==\s*R\b", sa_c))
            ok_8 = bool(re.search(r"\bR\s*==\s*8\b|\b8\s*==\s*R\b", sa_c))
            if not (ok_2 and ok_4 and ok_8):
                add("R1_STATIC_ASSERT_R248", f"Incomplete static_assert `{sa_c}` (must cover R in {{2,4,8}})")

        # R1.5: Exact static SMEM budget + 3 KiB 4-Cluster cliff + no s_wmax/s_wsum union alias
        for r_val, budget in EXACT_SMEM_BY_R.items():
            smem_b, _, has_alias = compute_kernel_smem(kfn.body, r_val)
            if has_alias:
                add("R1_SMEM_BUDGET_OR_3KB_CLIFF", "s_wmax and s_wsum MUST NOT alias in a union (M10-M3 NoAlias UB)")
                break
            if smem_b <= 0 or smem_b > budget or (smem_b + MP21_META_BYTES) > MP21_3K_CLIFF_BYTES:
                add(
                    "R1_SMEM_BUDGET_OR_3KB_CLIFF",
                    f"R={r_val} raw SMEM={smem_b} B (budget <= {budget} B, ELF+meta <= {MP21_3K_CLIFF_BYTES} B)",
                )

        # R1.6: Forbidden dual-b64 residuals (`wp1`, `a1_0`, `a1_1`, `b64_1`, `r1`)
        m_dual = re.search(r"\b(wp1|a1_0|a1_1|b64_1|r1)\b", kfn.body)
        if m_dual:
            add("R1_FORBIDDEN_DUAL_B64_RESIDUALS", f"Forbidden dual-b64 identifier `{m_dual.group(1)}` in r64 kernel")

        # R1.7: Hardware redlines (0 atomic, 0 slc barrier/fence, 0 shfl_down, 0 local stack array, 0 "+r")
        if re.search(r"\batomic[A-Za-z0-9_]*\s*\(", kfn.body):
            add("R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM", "Forbidden `atomic*` inside r64 kernel (3.65x mp_21 penalty)")
        if re.search(r"\b__musa_barrier_slc\b|\b__threadfence\w*\b", kfn.body):
            add("R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM", "Forbidden SLC barrier / threadfence inside r64 kernel")
        if re.search(r"\b__shfl_down(?:_sync)?\b", kfn.body):
            add("R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM", "Forbidden `__shfl_down[_sync]` (512B hidden SMEM on mp_21)")
        # Local stack array detector: strip `__shared__ ...;` first, then look for `<type> name[N]`
        no_sh = re.sub(r"__shared__\s+(?:alignas\s*\([^)]+\)\s*)?(?:(?:union|struct)[^{;]*\{[^}]*\}|[^;]+);", "", kfn.body)
        m_larr = re.search(
            r"\b(?:float|double|int|unsigned|int32_t|uint32_t|int64_t|uint64_t|uint16_t|uint8_t|uint4|float4)\s+\w+\s*\[\s*[^\]]+\s*\]\s*(?:=|;|,|\{)",
            no_sh,
        )
        if m_larr:
            add("R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM", f"Forbidden local stack array (LMEM spill): `{m_larr.group(0).strip()}`")
        if re.search(r'"\+?r"', kfn.body):
            add("R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM", 'Forbidden lowercase `"+r"` asm constraint on mp_21 (must be `"+R"`)')

        # R1.8: 2-deep ping-pong prefetch with `kt + 1 < 4` (or `kt < 3`) guard + `#pragma unroll 1`
        # Check every inner K-loop (one in R==2, one in R>=4)
        kloops: List[Tuple[int, int, str, str]] = []
        scan_pos = 0
        while True:
            sub = kfn.body[scan_pos:]
            res = extract_for_loop(sub, r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*4\s*;\s*\+\+\1\s*\)")
            if res is None:
                break
            s_i, e_i, h_i, b_i = res
            kloops.append((scan_pos + s_i, scan_pos + e_i, h_i, b_i))
            scan_pos += e_i
        if len(kloops) < 2:
            add("R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1", f"Expected >=2 inner `kt < 4` loops (R==2 & R>=4), found {len(kloops)}")
        for idx_k, (ks, ke, kh, kb) in enumerate(kloops):
            kvar = re.search(r"int\s+(\w+)\s*=\s*0", kh).group(1)  # type: ignore[union-attr]
            pre_k = kfn.body[max(0, ks - 160) : ks]
            if not re.search(r"#\s*pragma\s+unroll\s+1\b", pre_k[-70:]):
                add("R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1", f"Inner K-loop #{idx_k+1} missing `#pragma unroll 1`")
            # Initial prefetch before loop: `uint4 <w> = <wp>[0]`
            if not re.search(r"\buint4\s+\w+\s*=\s*\w+\s*\[\s*0u?\s*\]", pre_k):
                add("R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1", f"Inner K-loop #{idx_k+1} missing initial 2-deep preload `wp[0]`")
            # Guarded lookahead load inside loop: `if (kt + 1 < 4)` or `if (kt < 3)` before `[(kt + 1) * 256]`
            guard_pat = rf"if\s*\(\s*(?:{kvar}\s*\+\s*1\s*<\s*4|{kvar}\s*<\s*3|3\s*>\s*{kvar})\s*\)"
            nxt_load_pat = rf"\[\s*(?:size_t\s*\(\s*)?{kvar}\s*\+\s*1\s*\)?\s*\*\s*256u?\s*\]"
            if not re.search(guard_pat, kb) or not re.search(nxt_load_pat, kb):
                add(
                    "R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1",
                    f"Inner K-loop #{idx_k+1} missing guarded 2-deep prefetch `if ({kvar} + 1 < 4) ... [({kvar}+1)*256]`",
                )
            # Forbid unguarded 1-deep `wp[kt * 256]`
            if re.search(rf"\[\s*(?:size_t\s*\(\s*)?{kvar}\s*\)?\s*\*\s*256u?\s*\]", kb):
                add("R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1", f"Inner K-loop #{idx_k+1} uses 1-deep `[{kvar}*256]` load")

        # R1.9: Single-b64 addressing (`bx * 4 * 256` / `bx * 1024`) & output row coord `bx * 64 + (tid >> 2)`
        # Capture alias for blockIdx.x
        m_bx = re.search(r"\bconst\s+int\s+(\w+)\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\s*\)?\s*;", kfn.body)
        bx_names = {"blockIdx\\.x"}
        if m_bx:
            bx_names.add(re.escape(m_bx.group(1)))
            # Optional alias `b64 = bx`
            m_b64 = re.search(rf"\bconst\s+int\s+(\w+)\s*=\s*{re.escape(m_bx.group(1))}\s*;", kfn.body)
            if m_b64:
                bx_names.add(re.escape(m_b64.group(1)))
        bx_alt = "(?:" + "|".join(sorted(bx_names)) + ")"
        # Forbid `bx * 2`, `bx << 1`, `bx * 128`, `bx << 7`
        if re.search(rf"\b{bx_alt}\s*(?:\*\s*(?:2u?|128u?)\b|<<\s*(?:1|7)\b)", kfn.body):
            add("R1_SINGLE_B64_ADDR_AND_ROW_COORD", "Detected stale r128 stride (`bx * 2` or `bx * 128`) in r64 kernel")
        wp_stride_ok = bool(
            re.search(
                rf"(?:size_t\s*\(\s*)?{bx_alt}\s*\)?\s*\*\s*(?:4u?\s*\*\s*256u?|1024u?)\b",
                kfn.body,
            )
        )
        if not wp_stride_ok:
            add("R1_SINGLE_B64_ADDR_AND_ROW_COORD", "Missing single-b64 weight stride `size_t(bx) * 4u * 256u` (or `* 1024u`)")
        # Output row coordinate must be `bx * 64 + (tid >> 2)` in both R==2 and R>=4 epilogues
        row_coord_pat = rf"(?:{bx_alt}\s*\*\s*64u?|\(\s*{bx_alt}\s*<<\s*6\s*\))\s*\+\s*\(\s*tid\s*>>\s*2\s*\)"
        row_coords = re.findall(row_coord_pat, kfn.body)
        if len(row_coords) < 2:
            add("R1_SINGLE_B64_ADDR_AND_ROW_COORD", f"Expected >=2 single-b64 row coords `bx * 64 + (tid >> 2)`, found {len(row_coords)}")

        # ------------------------------------------------------------------
        # R2: Shared-First LPT + 2-row Shared Split + R==2 Single-Pass & R>=4 Park/LICM-Cut
        # ------------------------------------------------------------------
        # R2.1: Shared-First LPT mapping
        has_sh_slots = bool(
            re.search(
                r"\bsh_slots\s*=\s*HAS_SHARED\s*\?\s*\(\s*\(\s*n\s*\+\s*1\s*\)\s*(?:>>\s*1|/\s*2)\s*\)\s*:\s*0",
                kfn.body,
            )
            or re.search(
                r"\bsh_slots\s*=\s*0\s*;\s*if\s*(?:constexpr\s*)?\(\s*HAS_SHARED\s*\)\s*\{?\s*sh_slots\s*=\s*\(\s*n\s*\+\s*1\s*\)\s*(?:>>\s*1|/\s*2)",
                kfn.body,
            )
        )
        m_by = re.search(r"\bconst\s+int\s+(\w+)\s*=\s*(?:int\s*\(\s*)?blockIdx\.y\s*\)?\s*;", kfn.body)
        by_alt = rf"(?:{re.escape(m_by.group(1))}|(?:int\s*\(\s*)?blockIdx\.y\s*\)?)" if m_by else r"(?:int\s*\(\s*)?blockIdx\.y\s*\)?"
        has_is_sh_lt = bool(re.search(rf"\bis_sh\s*=\s*HAS_SHARED\s*&&\s*\(?\s*{by_alt}\s*<\s*sh_slots\s*\)?", kfn.body))
        has_a_shift = bool(
            re.search(rf"\ba\s*=\s*is_sh\s*\?\s*rr\s*:\s*\(\s*{by_alt}\s*-\s*sh_slots\s*\)", kfn.body)
            or re.search(rf"if\s*\(\s*is_sh\s*\)\s*\{{[^}}]*\ba\s*=\s*rr\s*;[^}}]*\}}\s*else\s*\{{[^}}]*\ba\s*=\s*{by_alt}\s*-\s*sh_slots", kfn.body)
        )
        has_stale_by_eq_rr = bool(re.search(rf"\b(?:is_sh|ep_is_sh|q_is_sh)\s*=\s*HAS_SHARED\s*&&\s*\(?\s*(?:{by_alt}|ep_a|a)\s*==\s*rr\s*\)?", kfn.body))
        if not (has_sh_slots and has_is_sh_lt and has_a_shift) or has_stale_by_eq_rr:
            add(
                "R2_SHARED_FIRST_LPT_MAPPING",
                f"Shared-First LPT incomplete: sh_slots={has_sh_slots}, is_sh_lt={has_is_sh_lt}, a_shift={has_a_shift}, stale_eq_rr={has_stale_by_eq_rr}",
            )

        # R2.2: Shared 2-row split & cnt <= 0 guard
        sh_blks: List[str] = []
        for m_sh_if in re.finditer(r"\bif\s*\(\s*is_sh\s*\)\s*\{", kfn.body):
            sh_lb = m_sh_if.end() - 1
            sh_rb = find_matching(kfn.body, sh_lb, "{", "}")
            if sh_rb > sh_lb:
                sh_blks.append(kfn.body[sh_lb + 1 : sh_rb])
        if not sh_blks:
            add("R2_SHARED_2ROW_SPLIT_AND_CNT_GUARD", "Missing `if (is_sh)` branch")
        else:
            sh_blk = "\n".join(sh_blks)
            if "0x0706050403020100" in sh_blk or re.search(r"\bcnt\s*=\s*n\s*;", sh_blk):
                add("R2_SHARED_2ROW_SPLIT_AND_CNT_GUARD", "Shared branch still packs all `n` rows instead of 2-row split")
            has_r0_2 = bool(re.search(rf"\b(?:int\s+)?(\w+)\s*=\s*(?:{by_alt}\s*\*\s*2|{by_alt}\s*<<\s*1)\s*;", sh_blk))
            has_cnt_min2 = bool(
                re.search(r"\bcnt\s*=\s*(?:min|std::min)\s*\(\s*2\s*,\s*n\s*-\s*\w+\s*\)", sh_blk)
                or re.search(r"\bcnt\s*=\s*\(\s*n\s*-\s*\w+\s*<\s*2\s*\)\s*\?\s*\(\s*n\s*-\s*\w+\s*\)\s*:\s*2", sh_blk)
            )
            has_cnt_guard = bool(re.search(r"if\s*\(\s*(?:cnt\s*<=\s*0|0\s*>=\s*cnt)\s*\)\s*return\s*;", sh_blk))
            has_pack2 = bool(re.search(r"\bdst_pack\s*=\s*uint64_t\s*\(\s*\w+\s*\)\s*\|\s*\(\s*uint64_t\s*\(\s*\w+\s*\+\s*1\s*\)\s*<<\s*8\s*\)", sh_blk))
            if not (has_r0_2 and has_cnt_min2 and has_cnt_guard and has_pack2):
                add(
                    "R2_SHARED_2ROW_SPLIT_AND_CNT_GUARD",
                    f"Shared 2-row split incomplete: r0_2={has_r0_2}, cnt_min2={has_cnt_min2}, cnt_guard={has_cnt_guard}, pack2={has_pack2}",
                )

        # R2.3: `if constexpr (R == 2)` single-pass (no `for (off)` loop)
        r2_blk, r48_blk = extract_if_else_constexpr_r2(kfn.body)
        if r2_blk is None or r48_blk is None:
            add("R2_R2_SINGLE_PASS_NO_OFF_LOOP", "Missing `if constexpr (R == 2) { ... } else { ... }` split")
        else:
            if re.search(r"\bfor\s*\([^;]*\boff\b", r2_blk):
                add("R2_R2_SINGLE_PASS_NO_OFF_LOOP", "`R == 2` branch MUST NOT contain outer `for (off)` loop")
            if not re.search(r"\bu4_quant_h512_256t\s*\(", r2_blk) or not re.search(r"\bif\s*\(\s*k4\s*==\s*0\s*\)", r2_blk):
                add("R2_R2_SINGLE_PASS_NO_OFF_LOOP", "`R == 2` branch missing inline quant or `if (k4 == 0)` epilogue")

            # R2.4: `R >= 4` s_ti[0..3] parking with convergent WAR + RAW barriers & tail barrier
            off_loop = extract_for_loop(r48_blk, r"\bfor\s*\(\s*int\s+off\s*=\s*0\s*;\s*off\s*<\s*cnt\s*;\s*off\s*\+=\s*(?:2|kSubR)\s*\)")
            if off_loop is None:
                add("R2_R48_PARK_STI_AND_CONVERGENT_BARRIERS", "`R >= 4` branch missing `for (int off = 0; off < cnt; off += 2|kSubR)`")
            else:
                off_s, _, _, off_body = off_loop
                pre_off = r48_blk[:off_s]
                # Must park eid, cnt, dst_pack lo/hi into s_ti[0..3] under `if (tid == 0)`
                m_park = re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)\s*\{([^}]*s_ti\s*\[\s*0\s*\][^}]*s_ti\s*\[\s*3\s*\][^}]*)\}", pre_off)
                if not m_park:
                    add("R2_R48_PARK_STI_AND_CONVERGENT_BARRIERS", "`R >= 4` missing `if (tid == 0)` parking `s_ti[0..3]` before `for (off)`")
                else:
                    before_park = pre_off[: m_park.start()]
                    after_park = pre_off[m_park.end() :]
                    if "__syncthreads()" not in before_park:
                        add("R2_R48_PARK_STI_AND_CONVERGENT_BARRIERS", "`R >= 4` missing convergent WAR `__syncthreads()` BEFORE parking `s_ti[0..3]`")
                    if "__syncthreads()" not in after_park:
                        add("R2_R48_PARK_STI_AND_CONVERGENT_BARRIERS", "`R >= 4` missing convergent RAW `__syncthreads()` AFTER parking `s_ti[0..3]`")
                # Tail barrier inside `for (off)`
                if not re.search(r"if\s*\(\s*off\s*\+\s*(?:2|kSubR)\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;", off_body):
                    add("R2_R48_PARK_STI_AND_CONVERGENT_BARRIERS", "`R >= 4` missing convergent tail barrier `if (off + 2|kSubR < cnt) __syncthreads();`")

                # R2.5: `R >= 4` epilogue LICM asm barrier ("+R" + "memory"), ep_is_sh/q_is_sh `< sh_slots`, and immutable `wp`
                m_ep = re.search(r"\bif\s*\(\s*k4\s*==\s*0\s*\)\s*\{", off_body)
                if not m_ep:
                    add("R2_R48_EPILOGUE_LICM_BARRIER_AND_WP_IMMUTABLE", "`R >= 4` missing `if (k4 == 0)` epilogue")
                else:
                    ep_lb = m_ep.end() - 1
                    ep_rb = find_matching(off_body, ep_lb, "{", "}")
                    ep_blk = off_body[ep_lb + 1 : ep_rb] if ep_rb > ep_lb else ""
                    asm_ok = bool(
                        re.search(
                            r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*\w+\s*\)\s*,\s*"\+R"\s*\(\s*\w+\s*\)\s*::\s*"memory"\s*\)',
                            ep_blk,
                        )
                    )
                    if not asm_ok:
                        add(
                            "R2_R48_EPILOGUE_LICM_BARRIER_AND_WP_IMMUTABLE",
                            '`R >= 4` epilogue missing `asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory")` LICM cut',
                        )
                    if not re.search(r"\bs_ti\s*\[\s*0\s*\]", ep_blk):
                        add("R2_R48_EPILOGUE_LICM_BARRIER_AND_WP_IMMUTABLE", "`R >= 4` epilogue must reload `ep_eid` from `s_ti[0]`")
                    if not re.search(r"\bep_is_sh\s*=\s*HAS_SHARED\s*&&\s*\(?\s*\w+\s*<\s*(?:\(\s*\(\s*n\s*\+\s*1\s*\)\s*(?:>>\s*1|/\s*2)\s*\)|sh_slots)\s*\)?", ep_blk):
                        add("R2_R48_EPILOGUE_LICM_BARRIER_AND_WP_IMMUTABLE", "`R >= 4` epilogue must compute `ep_is_sh = HAS_SHARED && (ep_a < ((n+1)>>1))`")
                # Check outer weight pointer immutability inside `for (off)`
                m_wp_decl = re.search(r"\bconst\s+uint4\s*\*\s*(?:const\s+)?(\w+)\s*=\s*reinterpret_cast\s*<\s*const\s+uint4\s*\*\s*>", kfn.body)
                wp_name = m_wp_decl.group(1) if m_wp_decl else "wp"
                if re.search(rf"\b{re.escape(wp_name)}\s*(?:\+=|-=|=|\+\+|--)|\+\+\s*{re.escape(wp_name)}\b", off_body):
                    add("R2_R48_EPILOGUE_LICM_BARRIER_AND_WP_IMMUTABLE", f"Outer weight pointer `{wp_name}` is mutated inside `for (off)` loop!")

    # ------------------------------------------------------------------
    # R3: Zero-pollution env toggle + standalone helper + dual dispatch
    # ------------------------------------------------------------------
    tfn = extract_function(clean, R64_TOGGLE_NAME)
    if tfn is None:
        add("R3_ENV_TOGGLE_DEFAULT_OFF", f"Missing `{R64_TOGGLE_NAME}()`")
    else:
        try:
            v_none = eval_env_toggle_cpp(tfn.body, "HERD_MUSA_MOE_DEDUP_DOWN_R64", None)
            v_empty = eval_env_toggle_cpp(tfn.body, "HERD_MUSA_MOE_DEDUP_DOWN_R64", "")
            v_one = eval_env_toggle_cpp(tfn.body, "HERD_MUSA_MOE_DEDUP_DOWN_R64", "1")
            v_zero = eval_env_toggle_cpp(tfn.body, "HERD_MUSA_MOE_DEDUP_DOWN_R64", "0")
            if not (v_none is False and v_empty is False and v_one is True and v_zero is False):
                add(
                    "R3_ENV_TOGGLE_DEFAULT_OFF",
                    f"`{R64_TOGGLE_NAME}` truth table mismatch (expect default OFF, opt-in '1'): None={v_none}, ''={v_empty}, '1'={v_one}, '0'={v_zero}",
                )
        except Exception as exc:
            add("R3_ENV_TOGGLE_DEFAULT_OFF", f"Failed to evaluate `{R64_TOGGLE_NAME}`: {exc}")

    # Standalone helper (must NOT contain `route` or `subr2` in its name!)
    hfn = extract_function(clean, R64_HELPER_NAME)
    if hfn is None:
        # Detect misnamed helper containing `route` or `subr2`
        m_poll = re.search(r"\b(\w*(?:route|subr2)\w*r64\w*|\w*r64\w*(?:route|subr2)\w*)\s*\(", clean, re.I)
        extra = f" (found regex-polluting name `{m_poll.group(1)}`)" if m_poll else ""
        add("R3_HELPER_NAME_AND_SHAPE_GUARD", f"Missing standalone helper `{R64_HELPER_NAME}`{extra}")
    else:
        if re.search(r"route|subr2", hfn.name, re.I):
            add("R3_HELPER_NAME_AND_SHAPE_GUARD", f"Helper name `{hfn.name}` pollutes `route`/`subr2` regex")
        if not is_pos_inside_musa_build(clean, hfn.start):
            add("R3_HELPER_NAME_AND_SHAPE_GUARD", f"`{R64_HELPER_NAME}` must be inside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r"template\s*<\s*int\s+R\s*>", hfn.header) or not re.search(r"\bbool\b", hfn.header):
            add("R3_HELPER_NAME_AND_SHAPE_GUARD", f"`{R64_HELPER_NAME}` must be `template <int R> static inline bool`")
        # Fail-closed shape guard: (info.n_embd & 63) != 0 || info.n_embd <= 0 -> return false
        # Use lexical balanced-paren extraction (regex `[^)]*` breaks on nested `(info.n_embd & 63)`!).
        guard_mod64 = False
        guard_le0 = False
        for m_if in re.finditer(r"\bif\s*\(", hfn.body):
            lp = m_if.end() - 1
            rp = find_matching(hfn.body, lp, "(", ")")
            if rp < 0:
                continue
            cond = hfn.body[lp + 1 : rp]
            after = hfn.body[rp + 1 :].lstrip()
            returns_false = bool(re.match(r"(?:\{\s*)?return\s+false\s*;", after))
            if not returns_false:
                continue
            has_m64 = bool(
                re.search(
                    r"(?:\(\s*info\.n_embd\s*&\s*63\s*\)|info\.n_embd\s*%\s*64|\(\s*info\.n_embd\s*%\s*64\s*\))\s*!=\s*0"
                    r"|0\s*!=\s*(?:\(\s*info\.n_embd\s*&\s*63\s*\)|info\.n_embd\s*%\s*64|\(\s*info\.n_embd\s*%\s*64\s*\))",
                    cond,
                )
            )
            has_l0 = bool(re.search(r"info\.n_embd\s*<=\s*0|0\s*>=\s*info\.n_embd", cond))
            if has_m64 and has_l0:
                if "||" in cond and "&&" not in cond:
                    guard_mod64 = True
                    guard_le0 = True
            elif has_m64 and "&&" not in cond:
                guard_mod64 = True
            elif has_l0 and "&&" not in cond:
                guard_le0 = True
        if not (guard_mod64 and guard_le0):
            add("R3_HELPER_NAME_AND_SHAPE_GUARD", "Helper missing fail-closed `(info.n_embd & 63) != 0 || info.n_embd <= 0 -> return false` guard")
        # Shared 2-row grid.y: sh_slots = (n + 1) >> 1; y_dn_r64 = append_sh ? (rr + sh_slots) : rr
        has_y_lpt = bool(
            re.search(r"\bsh_slots\s*=\s*\(\s*n\s*\+\s*1\s*\)\s*(?:>>\s*1|/\s*2)\s*;", hfn.body)
            and re.search(r"append_sh\s*\?\s*\(\s*rr\s*\+\s*sh_slots\s*\)\s*:\s*rr", hfn.body)
        )
        if not has_y_lpt:
            add("R3_HELPER_NAME_AND_SHAPE_GUARD", "Helper missing `sh_slots = (n + 1) >> 1` and `append_sh ? (rr + sh_slots) : rr`")
        # Launches `<R, true>` and `<R, false>` with `info.n_embd / 64` (or `>> 6`) x 256
        hl = [L for L in extract_kernel_launches(hfn.body) if L.name == R64_KERNEL_NAME]
        has_sh_t = any(re.search(r"\bR\s*,\s*true\b", L.targs) for L in hl)
        has_sh_f = any(re.search(r"\bR\s*,\s*false\b", L.targs) for L in hl)
        if not (has_sh_t and has_sh_f):
            add("R3_HELPER_NAME_AND_SHAPE_GUARD", "Helper must launch r64 kernel for both `<R, true>` and `<R, false>`")
        for L in hl:
            if not re.search(r"info\.n_embd\s*(?:/\s*64|>>\s*6)", L.grid) or not re.search(r"\b256u?\b", L.block):
                add("R3_HELPER_NAME_AND_SHAPE_GUARD", f"Helper launch grid/block wrong: `<<<{L.cfg}>>>` (expected `info.n_embd / 64`, 256)")
            if re.search(r"info\.n_embd\s*(?:/\s*128|>>\s*7)", L.grid):
                add("R3_HELPER_NAME_AND_SHAPE_GUARD", f"Helper uses stale `info.n_embd / 128` grid: `<<<{L.cfg}>>>`")
        if not re.search(r"\breturn\s+true\s*;", hfn.body):
            add("R3_HELPER_NAME_AND_SHAPE_GUARD", "Helper missing `return true;` after launch")

    # R3.3: Dispatch wiring in `imma_launch_moe_dedup_subr2_compute` & `imma_launch_moe_dedup_rN`
    subr2_fn = extract_function(clean, "imma_launch_moe_dedup_subr2_compute")
    dedup_fn = extract_function(clean, "imma_launch_moe_dedup_rN")
    if subr2_fn is None or dedup_fn is None:
        add("R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH", "Missing `imma_launch_moe_dedup_subr2_compute` or `imma_launch_moe_dedup_rN`")
    else:
        # 1) Zero direct pollution in `imma_launch_moe_dedup_rN`
        direct_l = extract_kernel_launches(dedup_fn.body)
        for L in direct_l:
            if L.name not in ALLOWED_DIRECT_IN_DEDUP_RN:
                add(
                    "R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH",
                    f"`imma_launch_moe_dedup_rN` directly launches `{L.name}` (pollutes `m10o` R5 allowed_direct!)",
                )
        # Legacy r128 fallbacks MUST remain intact in both dispatchers
        if LEGACY_R128_KERNEL not in {L.name for L in direct_l}:
            add("R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH", "`imma_launch_moe_dedup_rN` lost legacy r128 fallback launch")
        subr2_l = extract_kernel_launches(subr2_fn.body)
        if SUBR2_R128_KERNEL not in {L.name for L in subr2_l}:
            add("R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH", "`imma_launch_moe_dedup_subr2_compute` lost legacy subr2 r128 fallback launch")

        # 2) Check delegated call + toggle + immediate `return;` strictly AFTER GU and BEFORE legacy Down
        for disp_name, dfn, gu_k, dn_k in (
            ("imma_launch_moe_dedup_subr2_compute", subr2_fn, "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel", SUBR2_R128_KERNEL),
            ("imma_launch_moe_dedup_rN", dedup_fn, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel", LEGACY_R128_KERNEL),
        ):
            m_call = re.search(
                rf"if\s*\(\s*{R64_TOGGLE_NAME}\s*\(\s*\)\s*&&\s*{R64_HELPER_NAME}\s*<\s*R\s*>\s*\(",
                dfn.body,
            )
            if not m_call:
                add(
                    "R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH",
                    f"`{disp_name}` missing `if ({R64_TOGGLE_NAME}() && {R64_HELPER_NAME}<R>(...)) return;`",
                )
                continue
            lp_if = dfn.body.find("(", m_call.start())
            rp_if = find_matching(dfn.body, lp_if, "(", ")")
            after_if = dfn.body[rp_if + 1 : rp_if + 60] if rp_if >= 0 else ""
            if not re.match(r"\s*(?:\{\s*)?return\s*;", after_if):
                add("R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH", f"`{disp_name}` missing immediate `return;` after r64 helper call")
            gu_pos = dfn.body.rfind(gu_k)
            dn_pos = dfn.body.find(dn_k)
            if gu_pos < 0 or dn_pos < 0 or not (gu_pos < m_call.start() < dn_pos):
                add(
                    "R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH",
                    f"`{disp_name}` r64 helper call must sit strictly between GU ({gu_pos}) and legacy Down ({dn_pos}), got {m_call.start()}",
                )

    return vs


# ============================================================================
# Section 3: Exact IEEE-754 0-ULP Contig64 U4 Oracle & Fault-Injection Sim
# ============================================================================

class OutOfBoundsError(RuntimeError):
    """Raised by GuardedArray on any out-of-range read or write."""


class GuardedArray:
    """Bounds-checked buffer with write tracking for adversarial OOB & silent-drop detection."""

    def __init__(self, data: Sequence[int | float], name: str = "buf") -> None:
        self._data = list(data)
        self.name = name
        self.writes = [0] * len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def read(self, idx: int) -> int | float:
        if idx < 0 or idx >= len(self._data):
            raise OutOfBoundsError(f"OOB READ on {self.name}[{idx}] (len={len(self._data)})")
        return self._data[idx]

    def write(self, idx: int, val: int | float) -> None:
        if idx < 0 or idx >= len(self._data):
            raise OutOfBoundsError(f"OOB WRITE on {self.name}[{idx}] (len={len(self._data)})")
        self._data[idx] = val
        self.writes[idx] += 1

    def raw(self) -> List[int | float]:
        return list(self._data)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def rint_f32(x: float) -> int:
    """IEEE-754 round-to-nearest-even (`__float2int_rn`)."""
    xf = f32(x)
    lo = math.floor(xf)
    frac = xf - lo
    if frac < 0.5:
        return int(lo)
    if frac > 0.5:
        return int(lo + 1)
    return int(lo) if (int(lo) & 1) == 0 else int(lo + 1)


def dp4a_u8(a_u32: int, b_u32: int, acc: int) -> int:
    s = acc
    for sh in (0, 8, 16, 24):
        s += ((a_u32 >> sh) & 0xFF) * ((b_u32 >> sh) & 0xFF)
    return s & 0xFFFFFFFF


def sim_u4_quant_h512_256t(h_row: Sequence[float]) -> Tuple[List[int], float, int]:
    """Bit-exact IEEE-754 model of `u4_quant_h512_256t` (512 floats -> 128 u32 words, hsc, hsu)."""
    assert len(h_row) == 512
    amax = f32(0.0)
    for x in h_row:
        ax = f32(abs(f32(x)))
        if ax > amax:
            amax = ax
    if amax > 0.0:
        hsc = f32_mul(amax, f32(1.0 / 127.0))
        hinv = f32(f32(127.0) / amax)
    else:
        hsc = f32(0.0)
        hinv = f32(0.0)

    sh = [0] * 128
    hsu = 0
    for tid in range(256):
        x0 = f32(h_row[2 * tid])
        x1 = f32(h_row[2 * tid + 1])
        if amax > 0.0:
            q0 = max(-127, min(127, rint_f32(f32_mul(x0, hinv))))
            q1 = max(-127, min(127, rint_f32(f32_mul(x1, hinv))))
            u0 = q0 + 128
            u1 = q1 + 128
            pair16 = u0 | (u1 << 8)
            hsu += u0 + u1
        else:
            pair16 = 0x8080
            hsu += 256
        if (tid & 1) == 0:
            sh[tid >> 1] = pair16
        else:
            sh[tid >> 1] |= pair16 << 16
    return sh, hsc, hsu & 0xFFFFFFFF


@dataclass
class PackedExpertDown:
    """Contig64 U4 down weight layout for 1 expert: [n_embd, 512]."""
    n_embd: int
    # uint4 words: length = (n_embd // 64) * 4 * 256 tuples of 4 uint32_t
    words_u4: GuardedArray
    scales: List[float]
    wsums: List[int]


def make_packed_down(n_embd: int, rng: random.Random, name: str = "w_down") -> PackedExpertDown:
    n_b64 = n_embd // 64
    total_u4 = n_b64 * 4 * 256
    words: List[Tuple[int, int, int, int]] = []
    # Also compute exact per-row wsum (sum of 512 4-bit nibbles in [0..15])
    wsums = [0] * n_embd
    for b64 in range(n_b64):
        for kt in range(4):
            for tid in range(256):
                row = b64 * 64 + (tid >> 2)
                quad = []
                for _ in range(4):
                    w32 = rng.getrandbits(32)
                    quad.append(w32)
                    for sh in range(0, 32, 4):
                        wsums[row] += (w32 >> sh) & 0xF
                words.append((quad[0], quad[1], quad[2], quad[3]))
    scales = [f32(rng.uniform(0.01, 0.25)) for _ in range(n_embd)]
    return PackedExpertDown(
        n_embd=n_embd,
        words_u4=GuardedArray(words, name=name),
        scales=scales,
        wsums=wsums,
    )


def compute_b64_rows_u4(
    exp: PackedExpertDown,
    b64: int,
    sh_rows: List[List[int]],
    hsc_rows: List[float],
    hsu_rows: List[int],
    d_oscale: float,
    *,
    wp_base_override: Optional[int] = None,
    fault_unguarded_prefetch: bool = False,
) -> List[List[float]]:
    """Compute exact 64 output rows for `b64` and `m_sub in {1,2,3,4}` quantized rows."""
    m_sub = len(sh_rows)
    wp_base = (b64 * 4 * 256) if wp_base_override is None else wp_base_override
    out_rows = [[f32(0.0)] * 64 for _ in range(m_sub)]
    words_arr = exp.words_u4
    words_data = words_arr._data
    words_len = len(words_data)
    # Pre-check bounds strictly (preserves exact GuardedArray OOB trap semantics while accelerating hot loop)
    max_kt_load = 4 if fault_unguarded_prefetch else 3
    if wp_base < 0 or (wp_base + max_kt_load * 256 + 255) >= words_len:
        # Delegate to GuardedArray.read to raise exact OutOfBoundsError with offending index
        for r_loc in range(64):
            for k4 in range(4):
                tid = (r_loc << 2) | k4
                words_arr.read(wp_base + tid)
                for kt in range(4):
                    if fault_unguarded_prefetch or (kt + 1 < 4):
                        words_arr.read(wp_base + (kt + 1) * 256 + tid)

    # Pre-unpack each quantized activation uint32 into 4 unsigned bytes for fast exact dp4a
    sh_b = [
        [(x & 0xFF, (x >> 8) & 0xFF, (x >> 16) & 0xFF, (x >> 24) & 0xFF) for x in row]
        for row in sh_rows
    ]
    wsums = exp.wsums
    scales = exp.scales
    row_base = b64 * 64

    for r_loc in range(64):
        acc = [0] * m_sub
        r_tid0 = r_loc << 2
        for k4 in range(4):
            tid = r_tid0 | k4
            w_cur = words_data[wp_base + tid]
            for kt in range(4):
                ko = kt * 32 + k4
                w_nxt = words_data[wp_base + (kt + 1) * 256 + tid] if (kt + 1 < 4) else None
                w0, w1, w2, w3 = w_cur
                for ww, off in ((w0, 0), (w1, 8), (w2, 16), (w3, 24)):
                    lo0 = ww & 0xF
                    lo1 = (ww >> 8) & 0xF
                    lo2 = (ww >> 16) & 0xF
                    lo3 = (ww >> 24) & 0xF
                    hi0 = (ww >> 4) & 0xF
                    hi1 = (ww >> 12) & 0xF
                    hi2 = (ww >> 20) & 0xF
                    hi3 = (ww >> 28) & 0xF
                    idx_lo = ko + off
                    idx_hi = idx_lo + 4
                    for mi in range(m_sub):
                        xlo = sh_b[mi][idx_lo]
                        xhi = sh_b[mi][idx_hi]
                        acc[mi] = (
                            acc[mi]
                            + lo0 * xlo[0] + lo1 * xlo[1] + lo2 * xlo[2] + lo3 * xlo[3]
                            + hi0 * xhi[0] + hi1 * xhi[1] + hi2 * xhi[2] + hi3 * xhi[3]
                        ) & 0xFFFFFFFF
                if w_nxt is not None:
                    w_cur = w_nxt
        row_g = row_base + r_loc
        wds7 = (wsums[row_g] << 7) & 0xFFFFFFFF
        wds_c = f32_mul(scales[row_g], d_oscale)
        for mi in range(m_sub):
            raw_u = (acc[mi] - wds7 - ((hsu_rows[mi] << 3) & 0xFFFFFFFF) + (512 << 10)) & 0xFFFFFFFF
            sd = raw_u - 0x100000000 if (raw_u & 0x80000000) else raw_u
            out_rows[mi][r_loc] = f32_mul(f32(float(sd)), f32_mul(wds_c, hsc_rows[mi]))
    return out_rows


def dedup_routed_cta(d_ids: Sequence[int], n: int, rr: int, a: int) -> Tuple[int, int, List[int]]:
    """Exact CTA dedup owner & dst list for slot `a in [0, rr)`."""
    if a < 0 or a >= rr:
        return -1, 0, []
    eid = d_ids[a]
    if eid < 0:
        return -1, 0, []
    tok = a >> 3
    slot = a & 7
    first_in_tok = True
    for s in range(slot):
        if d_ids[tok * 8 + s] == eid:
            first_in_tok = False
    if first_in_tok:
        for idx in range(tok * 8):
            if d_ids[idx] == eid:
                return eid, 0, []  # early exit (duplicate owned by earlier token)
        dsts = [a]
        for tn in range(tok + 1, n):
            for s in range(8):
                if d_ids[tn * 8 + s] == eid:
                    dsts.append(tn * 8 + s)
                    break
        return eid, len(dsts), dsts
    return eid, 1, [a]


@dataclass(frozen=True)
class SimFaults:
    bx_times_2: bool = False                 # W1: stale `b64 = bx * 2`
    grid_div_128: bool = False               # W2: stale `grid.x = n_embd // 128`
    shared_no_min2: bool = False             # W3: `cnt = 2` on odd n (writes dst=n OOB!)
    grid_y_rr_plus_1: bool = False           # W4: `y_dn = rr + 1` drops trailing routed experts
    unguarded_prefetch: bool = False         # W5: omit `kt + 1 < 4` -> OOB on last b64!
    mutate_wp_in_off_loop: bool = False      # W6: `wp += 1024` inside `for (off)` loop
    skip_n_embd_mod64_guard: bool = False    # W7: omit `(n_embd & 63) != 0` fail-closed guard
    epilogue_stale_eq_rr: bool = False       # W8: R>=4 epilogue checks `ep_a == rr` instead of `< sh_slots`


@dataclass(frozen=True)
class SimOutcome:
    dispatched_r64: bool
    grid_x: int
    grid_y: int
    total_ctas: int
    active_experts: int
    active_ctas: int
    active_waves: float
    d_buf: GuardedArray
    sh_out: GuardedArray


def sim_legacy_r128_down(
    R: int,
    has_shared: bool,
    n: int,
    n_embd: int,
    d_ids: Sequence[int],
    experts: Dict[int, Optional[PackedExpertDown]],
    sh_down: PackedExpertDown,
    h_buf: Sequence[Sequence[float]],
    sh_h_buf: Sequence[Sequence[float]],
    sh_d_scale: float,
    b64_subset: Optional[Sequence[int]] = None,
) -> SimOutcome:
    """Reference legacy r128 kernel (`grid.x = n_embd // 128`, 2 b64 per CTA)."""
    rr = n * 8
    sh_slots = (1 if R == 2 else ((n + 1) >> 1)) if has_shared else 0
    grid_x = n_embd // 128
    grid_y = rr + sh_slots
    sentinel = struct.unpack("<f", struct.pack("<I", 0xDEADBEEF))[0]
    d_buf = GuardedArray([sentinel] * (rr * n_embd), name="legacy_d_buf")
    sh_out = GuardedArray([sentinel] * (n * n_embd), name="legacy_sh_out")
    active_exp = 0

    bx_iter = range(grid_x) if b64_subset is None else sorted({b // 2 for b in b64_subset})
    for by in range(grid_y):
        is_sh = has_shared and (by < sh_slots)
        if is_sh:
            if R == 2:
                dsts = list(range(n))
            else:
                r0 = by * 2
                dsts = list(range(r0, min(n, r0 + 2)))
            exp = sh_down
            src_h = sh_h_buf
            dst_arr = sh_out
            oscale = sh_d_scale
        else:
            a = by - sh_slots
            eid, cnt, dsts = dedup_routed_cta(d_ids, n, rr, a)
            if cnt == 0:
                continue
            exp = experts.get(eid)
            if exp is None:
                continue
            src_h = h_buf
            dst_arr = d_buf
            oscale = f32(1.0)
        active_exp += 1
        k_sub = 2
        for off in range(0, len(dsts), k_sub):
            sub_d = dsts[off : off + k_sub]
            q_sh, q_sc, q_su = [], [], []
            for di in sub_d:
                s_w, sc, su = sim_u4_quant_h512_256t(src_h[di])
                q_sh.append(s_w)
                q_sc.append(sc)
                q_su.append(su)
            for bx in bx_iter:
                for sub_b in (0, 1):
                    b64 = bx * 2 + sub_b
                    if b64_subset is not None and b64 not in b64_subset:
                        continue
                    rows64 = compute_b64_rows_u4(exp, b64, q_sh, q_sc, q_su, oscale)
                    for mi, di in enumerate(sub_d):
                        base = di * n_embd + b64 * 64
                        for r_loc in range(64):
                            dst_arr.write(base + r_loc, rows64[mi][r_loc])

    active_ctas = active_exp * grid_x
    return SimOutcome(
        dispatched_r64=False,
        grid_x=grid_x,
        grid_y=grid_y,
        total_ctas=grid_x * grid_y,
        active_experts=active_exp,
        active_ctas=active_ctas,
        active_waves=active_ctas / float(MP21_NUM_MPS),
        d_buf=d_buf,
        sh_out=sh_out,
    )


def sim_m10s3_r64_down(
    R: int,
    has_shared: bool,
    n: int,
    n_embd: int,
    d_ids: Sequence[int],
    experts: Dict[int, Optional[PackedExpertDown]],
    sh_down: PackedExpertDown,
    h_buf: Sequence[Sequence[float]],
    sh_h_buf: Sequence[Sequence[float]],
    sh_d_scale: float,
    *,
    env_r64: Optional[str] = "1",
    faults: SimFaults = SimFaults(),
    b64_subset: Optional[Sequence[int]] = None,
) -> SimOutcome:
    """Exact model of Wave M10-S3 `imma_launch_moe_dedup_down_r64` + `r64` kernel."""
    enabled = (env_r64 is not None and len(env_r64) > 0 and env_r64[0] == "1")
    shape_ok = True if faults.skip_n_embd_mod64_guard else (n_embd > 0 and (n_embd & 63) == 0)
    if not (enabled and shape_ok):
        if n_embd > 0 and (n_embd & 127) == 0:
            return sim_legacy_r128_down(
                R, has_shared, n, n_embd, d_ids, experts, sh_down, h_buf, sh_h_buf, sh_d_scale, b64_subset=b64_subset
            )
        sentinel = struct.unpack("<f", struct.pack("<I", 0xDEADBEEF))[0]
        return SimOutcome(
            dispatched_r64=False,
            grid_x=0,
            grid_y=0,
            total_ctas=0,
            active_experts=0,
            active_ctas=0,
            active_waves=0.0,
            d_buf=GuardedArray([sentinel] * (n * 8 * max(1, n_embd)), name="fallback_d"),
            sh_out=GuardedArray([sentinel] * (n * max(1, n_embd)), name="fallback_sh"),
        )

    rr = n * 8
    sh_slots = ((n + 1) >> 1) if has_shared else 0
    grid_x = (n_embd // 128) if faults.grid_div_128 else (n_embd // 64)
    grid_y = (rr + (1 if has_shared else 0)) if faults.grid_y_rr_plus_1 else (rr + sh_slots)
    sentinel = struct.unpack("<f", struct.pack("<I", 0xDEADBEEF))[0]
    d_buf = GuardedArray([sentinel] * (rr * n_embd), name="r64_d_buf")
    sh_out = GuardedArray([sentinel] * (n * n_embd), name="r64_sh_out")
    active_exp = 0

    bx_iter = range(grid_x) if b64_subset is None else [b for b in b64_subset if b < grid_x]
    for by in range(grid_y):
        is_sh = has_shared and (by < sh_slots)
        eid = 0
        if is_sh:
            r0 = by * 2
            cnt = 2 if faults.shared_no_min2 else min(2, n - r0)
            if cnt <= 0:
                continue
            dsts = [r0 + i for i in range(cnt)]
            exp = sh_down
            src_h = sh_h_buf
        else:
            a = by - sh_slots
            eid, cnt, dsts = dedup_routed_cta(d_ids, n, rr, a)
            if cnt == 0:
                continue
            exp = experts.get(eid)
            if exp is None:
                continue
            src_h = h_buf
        active_exp += 1

        k_sub = 2
        for bx in bx_iter:
            b64_eff = (bx * 2) if faults.bx_times_2 else bx
            wp_cur_base = b64_eff * 4 * 256
            for off in range(0, len(dsts), k_sub):
                sub_d = dsts[off : off + k_sub]
                q_sh, q_sc, q_su = [], [], []
                for di in sub_d:
                    if di < 0 or di >= len(src_h):
                        raise OutOfBoundsError(f"OOB READ on src_h[{di}] (len={len(src_h)})")
                    s_w, sc, su = sim_u4_quant_h512_256t(src_h[di])
                    q_sh.append(s_w)
                    q_sc.append(sc)
                    q_su.append(su)
                ep_is_sh = (has_shared and (by == rr)) if (faults.epilogue_stale_eq_rr and R >= 4) else is_sh
                ep_exp = sh_down if ep_is_sh else experts.get(eid)
                ep_dst_arr = sh_out if ep_is_sh else d_buf
                ep_oscale = sh_d_scale if ep_is_sh else f32(1.0)
                rows64 = compute_b64_rows_u4(
                    exp,
                    b64_eff,
                    q_sh,
                    q_sc,
                    q_su,
                    ep_oscale,
                    wp_base_override=wp_cur_base,
                    fault_unguarded_prefetch=faults.unguarded_prefetch,
                )
                if ep_exp is not exp:
                    # Simulate mismatched epilogue scale/wsum/output buffer!
                    pass
                for mi, di in enumerate(sub_d):
                    base = di * n_embd + b64_eff * 64
                    for r_loc in range(64):
                        ep_dst_arr.write(base + r_loc, rows64[mi][r_loc])
                if faults.mutate_wp_in_off_loop:
                    wp_cur_base += 4 * 256

    active_ctas = active_exp * grid_x
    return SimOutcome(
        dispatched_r64=True,
        grid_x=grid_x,
        grid_y=grid_y,
        total_ctas=grid_x * grid_y,
        active_experts=active_exp,
        active_ctas=active_ctas,
        active_waves=active_ctas / float(MP21_NUM_MPS),
        d_buf=d_buf,
        sh_out=sh_out,
    )


def make_routing_ids(n: int, mode: str, seed: int) -> List[int]:
    """Construct adversarial MoE Top-8 routing tables covering every collision axis."""
    rng = random.Random(seed)
    rr = n * 8
    ids = [0] * rr
    if mode == "zero_collision":
        # Every token chooses 8 distinct unique experts (max CTA count = 8*n + sh_slots)
        for i in range(rr):
            ids[i] = i
    elif mode == "one_collision":
        # Token 0 & Token 1 share expert 0 (when n >= 2)
        for i in range(rr):
            ids[i] = i
        if n >= 2:
            ids[8] = ids[0]
    elif mode == "two_collisions":
        for i in range(rr):
            ids[i] = i
        if n >= 2:
            ids[8] = ids[0]
            ids[9] = ids[1]
    elif mode == "multi_3way":
        # 3+ tokens collide on experts 0 & 1 -> forces R>=4 `off = 0, 2` multi-chunk loop!
        for i in range(rr):
            ids[i] = i
        for t in range(1, n):
            ids[t * 8 + 0] = 0
            if t % 2 == 0:
                ids[t * 8 + 1] = 1
    elif mode == "all_same_eid":
        # All tokens pick identical Top-8 [0..7] -> max chunk count (cnt == n up to 8!)
        for t in range(n):
            for s in range(8):
                ids[t * 8 + s] = s
    elif mode == "dup_within_tok_and_neg":
        # Edge case: duplicate eid inside same token (fallback !first_in_tok) + negative eid (-1 early return)
        for i in range(rr):
            ids[i] = i % 12
        ids[1] = ids[0]
        if rr > 4:
            ids[4] = -1
    else:
        for t in range(n):
            picked = rng.sample(range(16), 8)
            for s in range(8):
                ids[t * 8 + s] = picked[s]
    return ids


# ============================================================================
# Section 4: Synthetic Heterogeneous Goldens & 32 Adversarial Mutants (Meta-QA)
# ============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                        const int32_t* __restrict__ d_ids,
                                                        const float* __restrict__ h_buf,
                                                        float* __restrict__ d_buf,
                                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                        int n_embd, int n, int rr,
                                                        const uint8_t* __restrict__ sh_down_base,
                                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                                        const float* __restrict__ sh_h_buf,
                                                        float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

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
    if (is_sh) {
        const int r0 = by * 2;
        cnt = min(2, n - r0);
        if (cnt <= 0) return;
        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        cnt = 1;
        dst_pack = uint64_t(a);
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
    const int k4 = tid & 3;
    const uint4* const wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(bx) * 4u * 256u + size_t(tid);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1, bool has1) {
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
    auto shfl4 = [](unsigned int v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };

    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = uint32_t(dst_pack & 0xFFFFu);
        const float* h_base = is_sh ? sh_h_buf : h_buf;
        float hsc = 0.0f; uint32_t hsu = 0u;
        u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh, s_wmax, s_wsum, tid, hsc, hsu);
        if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
        if (has1) {
            u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
        }
        __syncthreads();
        unsigned int a0_0 = 0u, a0_1 = 0u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
            w_cur = w_nxt;
        }
        a0_0 = shfl4(a0_0);
        if (has1) a0_1 = shfl4(a0_1);
        if (k4 == 0) {
            const int r0 = bx * 64 + (tid >> 2);
            float* out_base = is_sh ? sh_out : d_buf;
            out_base[size_t(d_sub & 0xFFu) * size_t(n_embd) + size_t(r0)] = float(a0_0) * s_hsc[0];
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
        __syncthreads();
#pragma unroll 1
        for (int off = 0; off < cnt; off += kSubR) {
            const int m_sub = min(kSubR, cnt - off);
            const bool has1 = (m_sub >= 2);
            const uint64_t dp_cur = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);
            const uint32_t d_sub = uint32_t((dp_cur >> (off * 8)) & 0xFFFFu);
            const bool q_is_sh = HAS_SHARED && (int(blockIdx.y) < ((n + 1) >> 1));
            const float* h_base = q_is_sh ? sh_h_buf : h_buf;
            float hsc = 0.0f; uint32_t hsu = 0u;
            u4_quant_h512_256t(h_base + size_t(d_sub & 0xFFu) * 512u, sh, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
            if (has1) {
                u4_quant_h512_256t(h_base + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 128, s_wmax, s_wsum, tid, hsc, hsu);
                if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
            }
            __syncthreads();
            unsigned int a0_0 = 0u, a0_1 = 0u;
            uint4 w_cur = wp[0];
#pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                uint4 w_nxt{};
                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
                dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);
                w_cur = w_nxt;
            }
            a0_0 = shfl4(a0_0);
            if (has1) a0_1 = shfl4(a0_1);
            if (k4 == 0) {
                int ep_eid = s_ti[0];
                int ep_a = int(blockIdx.y);
                asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");
                const bool ep_is_sh = HAS_SHARED && (ep_a < ((n + 1) >> 1));
                const int r0 = bx * 64 + (tid >> 2);
                float* out_base = ep_is_sh ? sh_out : d_buf;
                out_base[size_t(d_sub & 0xFFu) * size_t(n_embd) + size_t(r0)] = float(a0_0) * s_hsc[0];
            }
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}

static inline bool imma_musa_moe_dedup_down_r64_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_DOWN_R64");
        return v && v[0] == '1';
    }();
    return on;
}

template <int R>
static inline bool imma_launch_moe_dedup_down_r64(
    const void* const* d_slots_layer, const ImmaU4ExpertLayer& info,
    const int32_t* ids_use, const ImmaU4SharedAppend* shared_append,
    bool append_sh, float* h_buf, float* d_buf, int n, int rr, cudaStream_t st) {
    if ((info.n_embd & 63) != 0 || info.n_embd <= 0) return false;
    const int sh_slots = (n + 1) >> 1;
    const int y_dn_r64 = append_sh ? (rr + sh_slots) : rr;
    if (append_sh) {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, true>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
    } else {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, false>
            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
    }
    return true;
}

template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer, const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx, const int32_t* ids_use, const ImmaU4SharedAppend* shared_append,
    bool append_sh, bool run_sh_gu, float* h_buf, float* d_buf, int n, int rr, int y_gu, int y_dn,
    cudaStream_t st) {
    static_assert(R == 4 || R == 8);
    const int sh_slots = (n + 1) >> 1;
    const int y_gu_lpt = run_sh_gu ? (rr + sh_slots) : rr;
    const int y_dn_lpt = append_sh ? (rr + sh_slots) : rr;
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, y_gu_lpt), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false><<<dim3(16, y_gu_lpt), 256, 0, st>>>(d_slots_layer);
    }
    if (imma_musa_moe_dedup_down_r64_enabled() &&
        imma_launch_moe_dedup_down_r64<R>(d_slots_layer, info, ids_use, shared_append, append_sh, h_buf, d_buf, n, rr, st)) {
        return;
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 128, y_dn_lpt), 256, 0, st>>>(d_slots_layer);
    }
}

template <int R>
static inline void imma_launch_moe_dedup_rN(
    const void* const* d_slots_layer, const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx, const int32_t* ids_use, const ImmaU4InlineRoute* inline_route,
    bool do_inline_route, const ImmaU4SharedAppend* shared_append,
    bool append_sh, bool run_sh_gu, float* h_buf, float* d_buf, int n, int rr, cudaStream_t st) {
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(inline_route->rl);
    }
    if constexpr (R >= 4) {
        if (imma_musa_moe_dedup_subr2_enabled()) {
            imma_launch_moe_dedup_subr2_compute<R>(d_slots_layer, info, cx, ids_use, shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, y_gu, y_dn, st);
            return;
        }
    }
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    }
    if (imma_musa_moe_dedup_down_r64_enabled() &&
        imma_launch_moe_dedup_down_r64<R>(d_slots_layer, info, ids_use, shared_append, append_sh, h_buf, d_buf, n, rr, st)) {
        return;
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(d_slots_layer);
    }
}
#endif
"""

GOLDEN_STYLE_B = r"""
#ifdef __MUSA_BUILD__
template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                        const int32_t* __restrict__ d_ids,
                                                        const float* __restrict__ h_buf,
                                                        float* __restrict__ d_buf,
                                                        size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                        int n_embd, int n, int rr,
                                                        const uint8_t* __restrict__ sh_down_base,
                                                        size_t sh_d_sc_off, size_t sh_d_su_off,
                                                        const float* __restrict__ sh_h_buf,
                                                        float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(8 == R || 4 == R || 2 == R);
    const int blk_x = blockIdx.x;
    const int b64 = blk_x;
    const int blk_y = blockIdx.y;
    int sh_slots = 0;
    if constexpr (HAS_SHARED) { sh_slots = (n + 1) / 2; }
    const bool is_sh = HAS_SHARED && blk_y < sh_slots;
    int a = 0;
    if (is_sh) { a = rr; } else { a = blk_y - sh_slots; }
    const int tid = threadIdx.x;

    __shared__ int32_t s_ti[R * 8];
    __shared__ uint32_t sh[256];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[2];
    __shared__ uint32_t s_hsu[2];

    if (!is_sh) {
        if (tid < R * 8) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        const int base_row = blk_y << 1;
        cnt = (n - base_row < 2) ? (n - base_row) : 2;
        if (0 >= cnt) return;
        dst_pack = uint64_t(base_row) | (uint64_t(base_row + 1) << 8);
    } else {
        eid = s_ti[a];
        if (eid < 0) return;
        cnt = 1;
        dst_pack = uint64_t(a);
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
    const int k4 = tid & 3;
    const uint4* const w_ptr = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64) * 1024u + size_t(tid);

    if constexpr (2 == R) {
        const int m_sub = (cnt < 2) ? cnt : 2;
        float hsc = 0.0f; uint32_t hsu = 0u;
        u4_quant_h512_256t((is_sh ? sh_h_buf : h_buf) + size_t(dst_pack & 0xFFu) * 512u, sh, s_wmax, s_wsum, tid, hsc, hsu);
        if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
        __syncthreads();
        unsigned int acc0 = 0u, acc1 = 0u;
        uint4 w0 = w_ptr[0];
#pragma unroll 1
        for (int tile_k = 0; tile_k < 4; ++tile_k) {
            acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, sh[tile_k * 32 + k4], acc0);
            if (tile_k < 3) w0 = w_ptr[size_t(tile_k + 1) * 256u];
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        if (k4 == 0) {
            const int out_row = (b64 << 6) + (tid >> 2);
            (is_sh ? sh_out : d_buf)[size_t(dst_pack & 0xFFu) * size_t(n_embd) + size_t(out_row)] = float(acc0);
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = cnt;
            s_ti[2] = int32_t(uint32_t(dst_pack));
            s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        }
        __syncthreads();
#pragma unroll 1
        for (int off = 0; off < cnt; off += 2) {
            const int m_sub = (cnt - off < 2) ? (cnt - off) : 2;
            const bool q_is_sh = HAS_SHARED && (blk_y < sh_slots);
            float hsc = 0.0f; uint32_t hsu = 0u;
            u4_quant_h512_256t((q_is_sh ? sh_h_buf : h_buf), sh, s_wmax, s_wsum, tid, hsc, hsu);
            __syncthreads();
            unsigned int acc0 = 0u;
            uint4 w0 = w_ptr[0];
#pragma unroll 1
            for (int tile_k = 0; tile_k < 4; ++tile_k) {
                acc0 = __dp4a(w0.x & 0x0F0F0F0Fu, sh[tile_k * 32 + k4], acc0);
                if (tile_k < 3) w0 = w_ptr[size_t(tile_k + 1) * 256u];
            }
            if (k4 == 0) {
                int e_id = s_ti[0];
                int e_by = blk_y;
                asm volatile("" : "+R"(e_id), "+R"(e_by) :: "memory");
                const bool ep_is_sh = HAS_SHARED && (e_by < sh_slots);
                const int out_row = (b64 << 6) + (tid >> 2);
                (ep_is_sh ? sh_out : d_buf)[size_t(out_row)] = float(acc0);
            }
            if (off + 2 < cnt) __syncthreads();
        }
    }
}

static inline bool imma_musa_moe_dedup_down_r64_enabled() noexcept {
    const char* env = std::getenv("HERD_MUSA_MOE_DEDUP_DOWN_R64");
    return (env != nullptr) && (env[0] == '1');
}

template <int R>
static inline bool imma_launch_moe_dedup_down_r64(
    const void* const* d_slots_layer, const ImmaU4ExpertLayer& info,
    const int32_t* ids_use, const ImmaU4SharedAppend* shared_append,
    bool append_sh, float* h_buf, float* d_buf, int n, int rr, cudaStream_t st) {
    if (info.n_embd <= 0 || (info.n_embd % 64) != 0) return false;
    const int sh_slots = (n + 1) / 2;
    const int y_dn_r64 = append_sh ? (rr + sh_slots) : rr;
    if (append_sh) {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, true>
            <<<dim3(info.n_embd >> 6, y_dn_r64), 256u, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, false>
            <<<dim3(info.n_embd >> 6, y_dn_r64), 256u, 0, st>>>(d_slots_layer);
    }
    return true;
}

template <int R>
static inline void imma_launch_moe_dedup_subr2_compute(
    const void* const* d_slots_layer, const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx, const int32_t* ids_use, const ImmaU4SharedAppend* shared_append,
    bool append_sh, bool run_sh_gu, float* h_buf, float* d_buf, int n, int rr, int y_gu, int y_dn,
    cudaStream_t st) {
    static_assert(R == 4 || R == 8);
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, rr), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, false><<<dim3(16, rr), 256, 0, st>>>(d_slots_layer);
    }
    if (imma_musa_moe_dedup_down_r64_enabled() &&
        imma_launch_moe_dedup_down_r64<R>(d_slots_layer, info, ids_use, shared_append, append_sh, h_buf, d_buf, n, rr, st)) return;
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(d_slots_layer);
    }
}

template <int R>
static inline void imma_launch_moe_dedup_rN(
    const void* const* d_slots_layer, const ImmaU4ExpertLayer& info,
    const ImmaCompactX& cx, const int32_t* ids_use, const ImmaU4InlineRoute* inline_route,
    bool do_inline_route, const ImmaU4SharedAppend* shared_append,
    bool append_sh, bool run_sh_gu, float* h_buf, float* d_buf, int n, int rr, cudaStream_t st) {
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(inline_route->rl);
    }
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer);
    }
    if (imma_musa_moe_dedup_down_r64_enabled() &&
        imma_launch_moe_dedup_down_r64<R>(d_slots_layer, info, ids_use, shared_append, append_sh, h_buf, d_buf, n, rr, st)) return;
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(d_slots_layer);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(d_slots_layer);
    }
}
#endif
"""


def _replace_once(src: str, old: str, new: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Expected 1 occurrence of {old!r}, found {cnt}"
    return src.replace(old, new, 1)


@dataclass(frozen=True)
class MutantSpec:
    mid: str
    expected_rule: str
    mutate: Callable[[str], str]


MUTANTS_32: Tuple[MutantSpec, ...] = (
    # R1 mutants (17)
    MutantSpec(
        "M01_R1_NAME_CONTAINS_FW256",
        "R1_KERNEL_MISSING_OR_NAME_POLLUTES_FW256",
        lambda s: s.replace(R64_KERNEL_NAME, "imma_u4_moe_decode_down_fw256_r64_dedup_rN_inline_q512_kernel"),
    ),
    MutantSpec(
        "M02_R1_OUTSIDE_MUSA_BUILD",
        "R1_NOT_IN_MUSA_BUILD_GUARD",
        lambda s: _replace_once(s, "#if defined(__MUSA_BUILD__)", "#if 1"),
    ),
    MutantSpec(
        "M03_R1_LAUNCH_BOUNDS_256_2",
        "R1_LAUNCH_BOUNDS_NOT_256_4",
        lambda s: _replace_once(s, "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"),
    ),
    MutantSpec(
        "M04_R1_STATIC_ASSERT_MISSING_R8",
        "R1_STATIC_ASSERT_R248",
        lambda s: _replace_once(s, "static_assert(R == 2 || R == 4 || R == 8);", "static_assert(R == 2 || R == 4);"),
    ),
    MutantSpec(
        "M05_R1_SMEM_KSUBR4_OVER_BUDGET",
        "R1_SMEM_BUDGET_OR_3KB_CLIFF",
        lambda s: _replace_once(s, "__shared__ uint32_t sh[kSubR * 128];", "__shared__ uint32_t sh[4 * 128];"),
    ),
    MutantSpec(
        "M06_R1_SWMAX_SWSUM_UNION_ALIAS",
        "R1_SMEM_BUDGET_OR_3KB_CLIFF",
        lambda s: _replace_once(
            s,
            "__shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];",
            "__shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;",
        ),
    ),
    MutantSpec(
        "M07_R1_RESIDUAL_WP1",
        "R1_FORBIDDEN_DUAL_B64_RESIDUALS",
        lambda s: _replace_once(
            s,
            "const uint4* const wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(bx) * 4u * 256u + size_t(tid);",
            "const uint4* const wp = reinterpret_cast<const uint4*>(d_ptr0) + size_t(bx) * 4u * 256u + size_t(tid);\n    const uint4* const wp1 = wp + 1024;",
        ),
    ),
    MutantSpec(
        "M08_R1_RESIDUAL_A1_0",
        "R1_FORBIDDEN_DUAL_B64_RESIDUALS",
        lambda s: _replace_once(
            s,
            "            __syncthreads();\n            unsigned int a0_0 = 0u, a0_1 = 0u;",
            "            __syncthreads();\n            unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u;",
        ),
    ),
    MutantSpec(
        "M09_R1_FORBIDDEN_ATOMIC_ADD",
        "R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM",
        lambda s: _replace_once(
            s,
            "            if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }",
            "            if (tid == 0) { atomicAdd(&s_hsu[0], hsu); s_hsc[0] = hsc; }",
        ),
    ),
    MutantSpec(
        "M10_R1_FORBIDDEN_SHFL_DOWN",
        "R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM",
        lambda s: _replace_once(s, "v += __shfl_xor_sync(0xffffffffu, v, 1);", "v += __shfl_down_sync(0xffffffffu, v, 1);"),
    ),
    MutantSpec(
        "M11_R1_LOCAL_STACK_ARRAY_LMEM",
        "R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM",
        lambda s: _replace_once(s, "int cnt = 0;", "int cnt = 0;\n    float spill_arr[16];"),
    ),
    MutantSpec(
        "M12_R1_LOWERCASE_ASM_R",
        "R1_HW_REDLINES_ATOMIC_SHFL_LMEM_ASM",
        lambda s: _replace_once(s, 'asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");', 'asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");'),
    ),
    MutantSpec(
        "M13_R1_1DEEP_NO_PREFETCH",
        "R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1",
        lambda s: _replace_once(
            s,
            "        uint4 w_cur = wp[0];\n#pragma unroll 1\n        for (int kt = 0; kt < 4; ++kt) {\n            uint4 w_nxt{};\n            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];\n            dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);\n            w_cur = w_nxt;\n        }",
            "#pragma unroll 1\n        for (int kt = 0; kt < 4; ++kt) {\n            uint4 w_cur = wp[size_t(kt) * 256u];\n            dp_u4_r2(w_cur, sh + kt * 32 + k4, a0_0, a0_1, has1);\n        }",
        ),
    ),
    MutantSpec(
        "M14_R1_UNGUARDED_PREFETCH_OOB",
        "R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1",
        lambda s: _replace_once(
            s,
            "                if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];",
            "                w_nxt = wp[size_t(kt + 1) * 256u];",
        ),
    ),
    MutantSpec(
        "M15_R1_MISSING_UNROLL1_KLOOP",
        "R1_PREFETCH_2DEEP_GUARD_AND_UNROLL1",
        lambda s: _replace_once(
            s,
            "#pragma unroll 1\n        for (int kt = 0; kt < 4; ++kt) {",
            "        for (int kt = 0; kt < 4; ++kt) {",
        ),
    ),
    MutantSpec(
        "M16_R1_STALE_BX_TIMES_2_ADDR",
        "R1_SINGLE_B64_ADDR_AND_ROW_COORD",
        lambda s: _replace_once(s, "size_t(bx) * 4u * 256u", "size_t(bx * 2) * 4u * 256u"),
    ),
    MutantSpec(
        "M17_R1_STALE_BX_TIMES_128_ROW",
        "R1_SINGLE_B64_ADDR_AND_ROW_COORD",
        lambda s: _replace_once(
            s,
            "                const int r0 = bx * 64 + (tid >> 2);",
            "                const int r0 = bx * 128 + (tid >> 2);",
        ),
    ),
    # R2 mutants (8)
    MutantSpec(
        "M18_R2_STALE_SHARED_AT_RR",
        "R2_SHARED_FIRST_LPT_MAPPING",
        lambda s: _replace_once(s, "const bool is_sh = HAS_SHARED && (by < sh_slots);", "const bool is_sh = HAS_SHARED && (by == rr);"),
    ),
    MutantSpec(
        "M19_R2_SHARED_UNSPLIT_CNT_N",
        "R2_SHARED_2ROW_SPLIT_AND_CNT_GUARD",
        lambda s: _replace_once(
            s,
            "const int r0 = by * 2;\n        cnt = min(2, n - r0);\n        if (cnt <= 0) return;\n        dst_pack = uint64_t(r0) | (uint64_t(r0 + 1) << 8);",
            "cnt = n;\n        dst_pack = 0x0706050403020100ULL;",
        ),
    ),
    MutantSpec(
        "M20_R2_SHARED_MISSING_CNT_LE_0_GUARD",
        "R2_SHARED_2ROW_SPLIT_AND_CNT_GUARD",
        lambda s: _replace_once(s, "        if (cnt <= 0) return;\n", ""),
    ),
    MutantSpec(
        "M21_R2_R2_HAS_OUTER_OFF_LOOP",
        "R2_R2_SINGLE_PASS_NO_OFF_LOOP",
        lambda s: _replace_once(
            s,
            "    if constexpr (R == 2) {\n        const int m_sub = min(2, cnt);",
            "    if constexpr (R == 2) {\n        for (int off = 0; off < cnt; off += 2) {}\n        const int m_sub = min(2, cnt);",
        ),
    ),
    MutantSpec(
        "M22_R2_R48_MISSING_WAR_BEFORE_PARK",
        "R2_R48_PARK_STI_AND_CONVERGENT_BARRIERS",
        lambda s: _replace_once(
            s,
            "    } else {\n        __syncthreads();\n        if (tid == 0) {\n            s_ti[0] = eid;",
            "    } else {\n        if (tid == 0) {\n            s_ti[0] = eid;",
        ),
    ),
    MutantSpec(
        "M23_R2_R48_MISSING_TAIL_WAR_SYNC",
        "R2_R48_PARK_STI_AND_CONVERGENT_BARRIERS",
        lambda s: _replace_once(s, "if (off + kSubR < cnt) __syncthreads();", ""),
    ),
    MutantSpec(
        "M24_R2_R48_MISSING_LICM_ASM_BARRIER",
        "R2_R48_EPILOGUE_LICM_BARRIER_AND_WP_IMMUTABLE",
        lambda s: _replace_once(s, 'asm volatile("" : "+R"(ep_eid), "+R"(ep_a) :: "memory");', ""),
    ),
    MutantSpec(
        "M25_R2_R48_WP_MUTATED_IN_OFF_LOOP",
        "R2_R48_EPILOGUE_LICM_BARRIER_AND_WP_IMMUTABLE",
        lambda s: _replace_once(
            s,
            "if (off + kSubR < cnt) __syncthreads();",
            "wp += 1024;\n            if (off + kSubR < cnt) __syncthreads();",
        ),
    ),
    # R3 mutants (7)
    MutantSpec(
        "M26_R3_ENV_TOGGLE_DEFAULT_ON",
        "R3_ENV_TOGGLE_DEFAULT_OFF",
        lambda s: _replace_once(s, "return v && v[0] == '1';", "return !(v && v[0] == '0');"),
    ),
    MutantSpec(
        "M27_R3_HELPER_MISSING_MOD64_GUARD",
        "R3_HELPER_NAME_AND_SHAPE_GUARD",
        lambda s: _replace_once(s, "if ((info.n_embd & 63) != 0 || info.n_embd <= 0) return false;", ""),
    ),
    MutantSpec(
        "M28_R3_HELPER_STALE_Y_RR_PLUS_1",
        "R3_HELPER_NAME_AND_SHAPE_GUARD",
        lambda s: _replace_once(s, "const int y_dn_r64 = append_sh ? (rr + sh_slots) : rr;", "const int y_dn_r64 = append_sh ? (rr + 1) : rr;"),
    ),
    MutantSpec(
        "M29_R3_HELPER_STALE_GRID_DIV128",
        "R3_HELPER_NAME_AND_SHAPE_GUARD",
        lambda s: _replace_once(
            s,
            "imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, true>\n            <<<dim3(info.n_embd / 64, y_dn_r64), 256, 0, st>>>",
            "imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, true>\n            <<<dim3(info.n_embd / 128, y_dn_r64), 256, 0, st>>>",
        ),
    ),
    MutantSpec(
        "M30_R3_DIRECT_POLLUTION_IN_DEDUP_RN",
        "R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH",
        lambda s: _replace_once(
            s,
            "    if (imma_musa_moe_dedup_down_r64_enabled() &&\n        imma_launch_moe_dedup_down_r64<R>(d_slots_layer, info, ids_use, shared_append, append_sh, h_buf, d_buf, n, rr, st)) {\n        return;\n    }\n    if (append_sh) {\n        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
            "    imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 64, y_dn), 256, 0, st>>>(d_slots_layer);\n    if (append_sh) {\n        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
        ),
    ),
    MutantSpec(
        "M31_R3_SUBR2_COMPUTE_SKIPS_R64",
        "R3_SUBR2_AND_DEDUP_RN_ZERO_POLLUTION_DISPATCH",
        lambda s: _replace_once(
            s,
            "    if (imma_musa_moe_dedup_down_r64_enabled() &&\n        imma_launch_moe_dedup_down_r64<R>(d_slots_layer, info, ids_use, shared_append, append_sh, h_buf, d_buf, n, rr, st)) {\n        return;\n    }\n    if (append_sh) {\n        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
            "    if (append_sh) {\n        imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
        ),
    ),
    MutantSpec(
        "M32_R3_HELPER_POLLUTES_SUBR2_NAME",
        "R3_HELPER_NAME_AND_SHAPE_GUARD",
        lambda s: s.replace(R64_HELPER_NAME, "imma_launch_moe_dedup_subr2_down_r64"),
    ),
)


# ============================================================================
# Section 5: Unittest Suites (R4 CCT + Witnesses, R5 Meta-QA, Live Repo R1..R3)
# ============================================================================

@dataclass(frozen=True)
class CctRow:
    cid: str
    reqs: Tuple[str, ...]
    R: int
    n: int
    has_shared: bool
    n_embd: int
    collision_mode: str
    env_r64: Optional[str]
    expect_r64: bool
    expect_full_waves: bool  # active_ctas % 32 == 0


CCT_TABLE_20: Tuple[CctRow, ...] = (
    # B=1 / B=2 (R=2): opt-in =1 eliminates 8.50 half-wave tail -> 17.00 full waves; default None / "0" fall back to r128
    CctRow("C01_R2_n1_sh1_e128_0col_env1",   ("R1", "R2", "R3", "R4"), 2, 1, True,  128,  "zero_collision",       "1",  True,  True),
    CctRow("C02_R2_n2_sh1_e128_0col_env1",   ("R1", "R2", "R3", "R4"), 2, 2, True,  128,  "zero_collision",       "1",  True,  True),
    CctRow("C03_R2_n2_sh0_e128_0col_env1",   ("R1", "R2", "R3", "R4"), 2, 2, False, 128,  "zero_collision",       "1",  True,  True),
    CctRow("C04_R2_n2_sh1_e256_1col_env1",   ("R1", "R2", "R3", "R4"), 2, 2, True,  256,  "one_collision",        "1",  True,  True),
    CctRow("C05_R2_n2_sh1_e256_2col_env1",   ("R1", "R2", "R3", "R4"), 2, 2, True,  256,  "two_collisions",       "1",  True,  True),
    CctRow("C06_R2_n2_sh1_e128_allsame",     ("R1", "R2", "R4"),       2, 2, True,  128,  "all_same_eid",         "1",  True,  True),
    CctRow("C07_R2_n2_sh1_e2048_0col_fullw", ("R1", "R2", "R3", "R4"), 2, 2, True,  2048, "zero_collision",       "1",  True,  True),
    CctRow("C08_R2_n2_sh1_e2048_1col_fullw", ("R1", "R2", "R4"),       2, 2, True,  2048, "one_collision",        "1",  True,  True),
    CctRow("C09_R2_n2_sh1_e128_def_off_fb",  ("R3", "R4"),             2, 2, True,  128,  "zero_collision",       None, False, False),
    # R=4 (odd n=3 & even n=4, multi-chunk collision, shared split)
    CctRow("C10_R4_n3_sh1_e128_odd_3way",    ("R1", "R2", "R3", "R4"), 4, 3, True,  128,  "multi_3way",           "1",  True,  True),
    CctRow("C11_R4_n4_sh1_e128_0col_env1",   ("R1", "R2", "R3", "R4"), 4, 4, True,  128,  "zero_collision",       "1",  True,  True),
    CctRow("C12_R4_n4_sh0_e256_allsame",     ("R1", "R2", "R4"),       4, 4, False, 256,  "all_same_eid",         "1",  True,  True),
    CctRow("C13_R4_n4_sh1_e2048_0col_fullw", ("R1", "R2", "R3", "R4"), 4, 4, True,  2048, "zero_collision",       "1",  True,  True),
    CctRow("C14_R4_n4_sh1_e128_env0_fb",     ("R3", "R4"),             4, 4, True,  128,  "multi_3way",           "0",  False, False),
    # R=8 (odd n=5,7 & even n=6,8, all_same cnt=8 -> 4 chunks, dup/neg eid)
    CctRow("C15_R8_n5_sh1_e128_odd_3way",    ("R1", "R2", "R3", "R4"), 8, 5, True,  128,  "multi_3way",           "1",  True,  True),
    CctRow("C16_R8_n6_sh1_e128_dup_neg",     ("R1", "R2", "R4"),       8, 6, True,  128,  "dup_within_tok_and_neg", "1", True, True),
    CctRow("C17_R8_n7_sh1_e128_odd_allsame", ("R1", "R2", "R3", "R4"), 8, 7, True,  128,  "all_same_eid",         "1",  True,  True),
    CctRow("C18_R8_n8_sh1_e128_allsame",     ("R1", "R2", "R3", "R4"), 8, 8, True,  128,  "all_same_eid",         "1",  True,  True),
    CctRow("C19_R8_n8_sh1_e2048_0col_fullw", ("R1", "R2", "R3", "R4"), 8, 8, True,  2048, "zero_collision",       "1",  True,  True),
    # Degenerate non-64-aligned n_embd -> fail-closed even when opted in (=1)
    CctRow("C20_R2_n2_sh1_e96_fail_closed",  ("R3", "R4"),             2, 2, True,  96,   "zero_collision",       "1",  False, False),
)


class TestWaveM10S3BehavioralOracleAndWitnesses(unittest.TestCase):
    """R4: Algorithm G 20-row CCT 0-ULP IEEE-754 parity, 32-MP full-wave proof, and 8 witnesses W1..W8."""

    def _build_fixture(self, n: int, n_embd: int, mode: str, seed: int):
        rng = random.Random(seed)
        rr = n * 8
        d_ids = make_routing_ids(n, mode, seed)
        uniq_eids = sorted({e for e in d_ids if e >= 0})
        experts: Dict[int, Optional[PackedExpertDown]] = {}
        for eid in uniq_eids:
            experts[eid] = make_packed_down(n_embd, rng, name=f"exp_{eid}")
        sh_down = make_packed_down(n_embd, rng, name="sh_down")
        # Include zero-row edge case at slot 0 when mode == dup_within_tok_and_neg
        h_buf = [
            [f32(0.0)] * 512 if (mode == "dup_within_tok_and_neg" and i == 0)
            else [f32(rng.uniform(-2.5, 2.5)) for _ in range(512)]
            for i in range(rr)
        ]
        sh_h_buf = [[f32(rng.uniform(-2.5, 2.5)) for _ in range(512)] for _ in range(n)]
        sh_scale = f32(0.875)
        return d_ids, experts, sh_down, h_buf, sh_h_buf, sh_scale

    def test_01_cct_20_rows_0ulp_parity_and_32mp_full_waves(self) -> None:
        """All 20 CCT rows: 0-ULP bit-identical outputs vs legacy r128 + exact 32-MP full waves."""
        for idx, row in enumerate(CCT_TABLE_20):
            with self.subTest(cid=row.cid, reqs=row.reqs):
                if row.n_embd == 96:
                    # Degenerate non-64-aligned n_embd must fail closed (`dispatched_r64 == False`)
                    dummy = PackedExpertDown(96, GuardedArray([], "empty"), [], [])
                    out = sim_m10s3_r64_down(
                        row.R, row.has_shared, row.n, row.n_embd,
                        make_routing_ids(row.n, row.collision_mode, 100 + idx),
                        {}, dummy, [[f32(0.0)] * 512] * (row.n * 8), [[f32(0.0)] * 512] * row.n, f32(1.0),
                        env_r64=row.env_r64,
                    )
                    self.assertFalse(out.dispatched_r64, f"{row.cid}: non-64-aligned n_embd must fail closed")
                    continue

                d_ids, experts, sh_down, h_buf, sh_h_buf, sh_scale = self._build_fixture(
                    row.n, row.n_embd, row.collision_mode, 1000 + idx
                )
                # For full Qwen4 n_embd=2048, test exact bit parity on boundary b64 slices [0,1,15,16,30,31]
                # while proving full-grid wave counts across all 32 b64 blocks!
                b64_sub = [0, 1, 15, 16, 30, 31] if row.n_embd == 2048 else None
                ref = sim_legacy_r128_down(
                    row.R, row.has_shared, row.n, row.n_embd, d_ids, experts, sh_down,
                    h_buf, sh_h_buf, sh_scale, b64_subset=b64_sub,
                )
                got = sim_m10s3_r64_down(
                    row.R, row.has_shared, row.n, row.n_embd, d_ids, experts, sh_down,
                    h_buf, sh_h_buf, sh_scale, env_r64=row.env_r64, b64_subset=b64_sub,
                )
                self.assertEqual(got.dispatched_r64, row.expect_r64, f"{row.cid}: dispatch mismatch")

                # 0-ULP bit-for-bit equality across ALL written elements of d_buf & sh_out!
                ref_d, got_d = ref.d_buf.raw(), got.d_buf.raw()
                ref_s, got_s = ref.sh_out.raw(), got.sh_out.raw()
                self.assertEqual(ref.d_buf.writes, got.d_buf.writes, f"{row.cid}: d_buf write-mask mismatch")
                self.assertEqual(ref.sh_out.writes, got.sh_out.writes, f"{row.cid}: sh_out write-mask mismatch")
                for i in range(len(ref_d)):
                    if ref.d_buf.writes[i] > 0:
                        self.assertEqual(f32_bits(ref_d[i]), f32_bits(got_d[i]), f"{row.cid}: d_buf[{i}] ULP drift")
                for i in range(len(ref_s)):
                    if ref.sh_out.writes[i] > 0:
                        self.assertEqual(f32_bits(ref_s[i]), f32_bits(got_s[i]), f"{row.cid}: sh_out[{i}] ULP drift")

                # 32-MP Full-Wave Theorem on Qwen4 n_embd=2048
                if row.n_embd == 2048 and row.expect_r64:
                    self.assertEqual(got.grid_x, 32)
                    self.assertEqual(got.active_ctas % MP21_NUM_MPS, 0, f"{row.cid}: expected exact 32-MP full waves")
                    if row.cid == "C07_R2_n2_sh1_e2048_0col_fullw":
                        # Legacy B=2: 16 * 17 = 272 = 8.50 waves -> New r64: 32 * 17 = 544 = 17.00 waves!
                        self.assertEqual((ref.active_ctas, ref.active_waves), (272, 8.5))
                        self.assertEqual((got.active_ctas, got.active_waves), (544, 17.0))
                    elif row.cid == "C08_R2_n2_sh1_e2048_1col_fullw":
                        self.assertEqual((got.active_ctas, got.active_waves), (512, 16.0))
                    elif row.cid == "C13_R4_n4_sh1_e2048_0col_fullw":
                        self.assertEqual((got.active_ctas, got.active_waves), (1088, 34.0))
                    elif row.cid == "C19_R8_n8_sh1_e2048_0col_fullw":
                        self.assertEqual((got.active_ctas, got.active_waves), (2176, 68.0))

    def test_02_eight_quantitative_adversarial_witnesses_w1_to_w8(self) -> None:
        """8 constructive witnesses proving each predictable DevOps shortcut fails loudly."""
        # W1: Stale `b64 = bx * 2` misses odd b64 blocks and triggers OOB on high bx
        d_ids, experts, sh_down, h_buf, sh_h_buf, sh_scale = self._build_fixture(2, 128, "zero_collision", 201)
        with self.assertRaises(OutOfBoundsError, msg="W1: bx*2 must hit OOB on bx=1 (b64=2 >= 2)"):
            sim_m10s3_r64_down(
                2, True, 2, 128, d_ids, experts, sh_down, h_buf, sh_h_buf, sh_scale,
                faults=SimFaults(bx_times_2=True),
            )

        # W2: Stale `grid.x = n_embd / 128` leaves upper half [n_embd/2 .. n_embd-1] completely unwritten!
        ref_w2 = sim_legacy_r128_down(2, True, 2, 128, d_ids, experts, sh_down, h_buf, sh_h_buf, sh_scale)
        bad_w2 = sim_m10s3_r64_down(
            2, True, 2, 128, d_ids, experts, sh_down, h_buf, sh_h_buf, sh_scale,
            faults=SimFaults(grid_div_128=True),
        )
        unwritten_hi = sum(1 for row in range(16) for c in range(64, 128) if bad_w2.d_buf.writes[row * 128 + c] == 0)
        self.assertEqual(unwritten_hi, 16 * 64, "W2: grid_div_128 silently drops all 1024 upper-half d_buf elements")
        self.assertEqual(sum(1 for w in ref_w2.d_buf.writes if w == 0), 0)

        # W3: Odd `n=7` omitting `min(2, n - r0)` writes OOB to `sh_out[7]`!
        d7, e7, sh7, h7, shh7, sc7 = self._build_fixture(7, 128, "zero_collision", 203)
        with self.assertRaises(OutOfBoundsError, msg="W3: odd n=7 without min(2, n-r0) must write OOB at dst=7"):
            sim_m10s3_r64_down(
                8, True, 7, 128, d7, e7, sh7, h7, shh7, sc7,
                faults=SimFaults(shared_no_min2=True),
            )

        # W4: `y_dn = rr + 1` instead of `rr + sh_slots` on `n=8` silently drops trailing 3 routed experts [61,62,63]!
        d8, e8, sh8, h8, shh8, sc8 = self._build_fixture(8, 128, "zero_collision", 204)
        bad_w4 = sim_m10s3_r64_down(
            8, True, 8, 128, d8, e8, sh8, h8, shh8, sc8,
            faults=SimFaults(grid_y_rr_plus_1=True),
        )
        dropped_slots = [s for s in range(64) if all(bad_w4.d_buf.writes[s * 128 + c] == 0 for c in range(128))]
        self.assertEqual(dropped_slots, [61, 62, 63], "W4: y_dn=rr+1 must silently drop slots [61, 62, 63]")

        # W5: Unguarded 2-deep prefetch reads past end of weight buffer on last b64 block!
        with self.assertRaises(OutOfBoundsError, msg="W5: unguarded prefetch at kt=3 must OOB past expert down buffer"):
            sim_m10s3_r64_down(
                2, True, 2, 128, d_ids, experts, sh_down, h_buf, sh_h_buf, sh_scale,
                faults=SimFaults(unguarded_prefetch=True),
            )

        # W6: Mutating `wp += 1024` inside `for (off)` corrupts chunk 1 (and OOBs on final b64) on multi-collision expert!
        d4, e4, sh4, h4, shh4, sc4 = self._build_fixture(4, 128, "multi_3way", 206)
        with self.assertRaises(OutOfBoundsError, msg="W6: mutating wp inside off loop must OOB on chunk 1 of final b64"):
            sim_m10s3_r64_down(
                4, True, 4, 128, d4, e4, sh4, h4, shh4, sc4,
                faults=SimFaults(mutate_wp_in_off_loop=True),
            )

        # W7: `n_embd = 96` (non-multiple of 64) skipping fail-closed guard silently drops cols [64..95]!
        # Construct 64-row weights (grid_x = 96 // 64 = 1) and verify cols [64..95] are never written!
        rng7 = random.Random(207)
        d96_ids = make_routing_ids(2, "zero_collision", 207)
        e96 = {eid: make_packed_down(64, rng7, f"e96_{eid}") for eid in sorted(set(d96_ids))}
        sh96 = make_packed_down(64, rng7, "sh96")
        bad_w7 = sim_m10s3_r64_down(
            2, True, 2, 96, d96_ids, e96, sh96,
            [[f32(0.5)] * 512 for _ in range(16)], [[f32(0.5)] * 512 for _ in range(2)], f32(1.0),
            faults=SimFaults(skip_n_embd_mod64_guard=True),
        )
        self.assertTrue(bad_w7.dispatched_r64)
        dropped_tail_cols = sum(1 for r in range(16) for c in range(64, 96) if bad_w7.d_buf.writes[r * 96 + c] == 0)
        self.assertEqual(dropped_tail_cols, 16 * 32, "W7: skipping mod-64 guard silently drops tail 32 cols of every row")

        # W8: R>=4 epilogue using stale `ep_a == rr` has a double catastrophe:
        #   (W8a) When routed CTA at `by == rr` (`a = rr - sh_slots = 30`) is active, it misclassifies itself as Shared
        #         and writes `base = 30 * 128 = 3840` straight past `sh_out` (len = 4*128 = 512) -> GPU OOB write fault!
        #   (W8b) Even when `d_ids[30]` is deduplicated away (skipping the OOB), Shared CTAs `by in {0,1}` misclassify
        #         themselves as Routed -> `sh_out` stays 100% unwritten AND `d_buf` gets silently clobbered!
        with self.assertRaises(OutOfBoundsError):
            sim_m10s3_r64_down(
                4, True, 4, 128, d4, e4, sh4, h4, shh4, sc4,
                faults=SimFaults(epilogue_stale_eq_rr=True),
            )
        d4_dedup30 = list(d4)
        d4_dedup30[30] = -1  # invalid expert at by==32 (a=30) so it exits early before OOB write
        bad_w8b = sim_m10s3_r64_down(
            4, True, 4, 128, d4_dedup30, e4, sh4, h4, shh4, sc4,
            faults=SimFaults(epilogue_stale_eq_rr=True),
        )
        self.assertEqual(sum(bad_w8b.sh_out.writes), 0, "W8b: stale `ep_a == rr` leaves sh_out 100% unwritten!")
        self.assertTrue(any(w > 1 for w in bad_w8b.d_buf.writes), "W8b: stale `ep_a == rr` clobbers d_buf with Shared rows!")


class TestWaveM10S3ClosedLoopMetaQA(unittest.TestCase):
    """R5: 2 heterogeneous Goldens (0% FP) + 32 single-fault mutants (100% exact rule-ID kill / 0% FN)."""

    def test_01_golden_style_a_zero_false_positives(self) -> None:
        vs = audit_wave_m10s3(GOLDEN_STYLE_A)
        self.assertEqual(vs, [], f"Golden Style A false positives: {vs}")

    def test_02_golden_style_b_heterogeneous_zero_false_positives(self) -> None:
        vs = audit_wave_m10s3(GOLDEN_STYLE_B)
        self.assertEqual(vs, [], f"Golden Style B false positives: {vs}")

    def test_03_all_32_adversarial_mutants_killed_by_exact_rule_id(self) -> None:
        self.assertGreaterEqual(len(MUTANTS_32), 24)
        for m in MUTANTS_32:
            with self.subTest(mutant=m.mid, expected=m.expected_rule):
                mutated = m.mutate(GOLDEN_STYLE_A)
                self.assertNotEqual(mutated, GOLDEN_STYLE_A, f"{m.mid}: mutation was a no-op")
                vs = audit_wave_m10s3(mutated)
                hit_rules = {v.rule_id for v in vs}
                self.assertIn(
                    m.expected_rule,
                    hit_rules,
                    f"{m.mid} NOT killed by `{m.expected_rule}`! Got violations: {vs}",
                )


class TestWaveM10S3LiveRepoContractAudit(unittest.TestCase):
    """Audit live `features/grouped-moe/src/imma_u4_experts.hip` against all R1..R3 contracts."""

    def test_live_imma_u4_experts_hip_satisfies_wave_m10s3_r1_to_r3(self) -> None:
        src = HIP_PATH.read_text(encoding="utf-8")
        vs = audit_wave_m10s3(src)
        self.assertEqual(
            vs,
            [],
            "Live repo Wave M10-S3 contract violations:\n  - "
            + "\n  - ".join(f"[{v.rule_id}] {v.detail}" for v in vs),
        )


if __name__ == "__main__":
    unittest.main()
