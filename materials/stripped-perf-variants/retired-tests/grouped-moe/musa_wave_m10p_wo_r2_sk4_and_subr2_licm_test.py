#!/usr/bin/env python3
"""Wave M10-P Adversarial QA Suite (Slices P1 & P2):
  P1: 40-layer `wo` `r2` 64x512T Split-K=4 Expansion + Anti-8-VGPR Mask Hoarding
      (`imma_u4_c64_fw512_sk2_inline_{f32,mulsig}_4096_r2_kernel` & launch sites)
  P2: `HERD_MUSA_MOE_DEDUP_SUBR2` Default-ON + `s_ti` Parking + Epilogue LICM Barrier
      (`imma_musa_moe_dedup_subr2_enabled`, `subr2` GU & Down kernels)

Ordered Requirements (R1..R6):
  R1 (P1 `wo` `r2` 64x512T Split-K=4 Kernel Contract — f32 & mulsig twins):
     - Inside `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(512, 2)`, 0 global atomics,
       0 local stack arrays (0 B LMEM), 0 `__shfl_down_sync` (512 B hidden SMEM cliff on mp_21).
     - `r1`-aligned 64-CTA Split-K=4 geometry: `b32 = blockIdx.x`, `b64 = b32 >> 1`,
       `sub = b32 & 1`, `k_sub = tid >> 7`, `l128 = tid & 127`, `k4 = l128 & 3`,
       `lane256 = sub * 128 + l128` (or `(sub << 7) | l128`).
     - Static SMEM <= 2,048 B (`sm.sx[512]` unioned with `sp0[96]` + `sp1[96]` = 768 B);
       forbids `sx[1024]`.
     - Zero-reload 4-pass loop (`for (int pass = 0; pass < 4; ++pass)` + `#pragma unroll 1`),
       inner `for (int kt = 0; kt < 2; ++kt)` (4 k_sub x 2 tiles = 8 tiles/pass, 32 tiles total),
       2-deep cross-pass prefetch with strict tail OOB guard on `pass == 3 && kt == 1`,
       zero global `x`/`att`/`qg` reload or `__expf` recomputation inside 4-pass.
     - Anti-8-VGPR mask hoarding + single SMEM pointer: forbids declaring `l0..l3, h0..h3`
       simultaneously and forbids dual `xp0`/`xp1` SMEM pointers; requires per-uint32 in-place
       nibble unpack using single `xp[off]` / `xp[256 + off]`.
     - Full convergent barrier chain: inter-pass WAR, post-stage RAW, pre-`sm.sp` WAR, post-`sm.sp` RAW.
     - 4-way Split-K reduction: `k_sub > 0 && k4 == 0` writes `(k_sub - 1) * 32 + (l128 >> 2)`;
       `k_sub == 0 && k4 == 0` merges `acc + sp[col] + sp[32+col] + sp[64+col]`,
       `row = b32 * 32 + col`, guards `row < logical_n_out` & `1 < rows`, preserves `4096u << 10`.
  R2 (P1 Launch Grid Parity & `r4` Anti-OOB Isolation):
     - `imma_u4_dense_decode` (`rows == 2`) & `imma_u4_dense_decode_mulsig` (`rows == 2`)
       launch `<<<n_pad / 32, 512, 0, st>>>` (64 CTAs, matching `r1`).
     - Both `r4` launches strictly remain `<<<n_pad / 64, 512, 0, st>>>` (prevents 2x OOB writes).
  R3 (P2 `SUBR2` Default-ON Toggle & 0-Pollution Dispatch):
     - `imma_musa_moe_dedup_subr2_enabled()` reads `HERD_MUSA_MOE_DEDUP_SUBR2` and defaults ON:
       `unset -> True`, `"" -> True`, `"1" -> True`, `"0" -> False`.
     - `imma_launch_moe_dedup_rN` adds 0 direct `subr2` launches, keeps standalone route-free
       `imma_launch_moe_dedup_subr2_compute<R>` + `return;` after pre-route under `R >= 4`,
       and retains legacy `kSubR=4` fallback kernels.
  R4 (P2 `SUBR2` GU & Down `s_ti` Parking + Epilogue LICM Barrier + Safety Fences):
     - Zero SMEM growth (GU: `R=4 <= 2,176 B`, `R=8 <= 2,304 B`; Down: `R=4 <= 1,232 B`,
       `R=8 <= 1,360 B`), separate non-union `s_wmax`/`s_wsum`, 0 LMEM, 0 atomics, 0 `__shfl_down_sync`.
     - Convergent WAR `__syncthreads()` strictly after all dedup `s_ti` reads and before
       `if (tid == 0)` parking writes (GU: 6 slots `eid, cnt, dst_lo, dst_hi, tok_lo, tok_hi`;
       Down: 4 slots `eid, cnt, dst_lo, dst_hi`), followed by convergent RAW `__syncthreads()`
       strictly before `for (int off = 0; ...)` reads parked slots.
     - Unsigned bit-31-safe `s_ti` unpacking (`uint32_t(s_ti[...])`, never direct signed
       `uint64_t(s_ti[...])` or signed right shift) and zero outer `dst_pack`/`tok_pack` reads
       inside `off` loop.
     - Epilogue (GU `if (half == 0 && k4 == 0)`, Down `if (k4 == 0)`) reloads `ep_eid` from `s_ti`
       (never outer `eid`) and executes `asm volatile` LICM barrier BEFORE `d_slots_layer[ep_eid]`
       and epilogue scale/sum/out_base derivation.
     - Outer `off` loop preserves `#pragma unroll 1`, non-mutated outer weight pointers with
       per-chunk local iterators (GU), and trailing `if (off + kSubR < cnt) __syncthreads();`.
  R5 (Algorithm G Constrained Combinatorial Testing 0-ULP Oracles + Quantitative Witnesses):
     - P1 Oracle (14 CCT rows): `mode x rows x (logical_n_out, n_pad) x pathology x out_scale`
       verifying 0-ULP bit-exact parity between 64x512T Split-K=4 4-pass and 32x512T Split-K=2,
       plus 4 quantitative failure witnesses (`sub*128`, `half*4` OOB, tail prefetch OOB, drop `sp[64+col]`).
     - P2 Oracle (16 CCT rows): `R in {4,8} x cnt in 1..R x HAS_SHARED x bit31_stress` verifying
       bit-exact 64-bit `s_ti` split/unpack parity, plus 3 quantitative witnesses (bit-31 signed
       extension poisoning high 32 bits, high-32 drop passing `R=4` and failing `R=8 cnt>=5`,
       and missing WAR `s_ti` race corrupting dedup).
  R6 (Closed-Loop Meta-QA: 0% FP / 0% FN + Live Repo Audit):
     - 2 heterogeneous legal C++ Goldens (0 violations) + 30 targeted single-point adversarial
       mutants covering R1..R4 (30/30 kill rate) + live `imma_u4_experts.hip` audit.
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
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

U32_MASK = 0xFFFFFFFF
U64_MASK = 0xFFFFFFFFFFFFFFFF


# =============================================================================
# Part 1: C++/HIP Structural Lexer & Static Analysis Utilities (stdlib only)
# =============================================================================


def strip_comments_preserve_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and line count."""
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
    """Find matching close delimiter for `src[open_pos] == open_ch`, skipping string/char literals."""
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


def split_top_level_commas(text: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    p = b = c = a = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                cur.append(text[i])
                if text[i] == "\\" and i + 1 < n:
                    cur.append(text[i + 1])
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            p += 1
        elif ch == ")":
            p = max(0, p - 1)
        elif ch == "[":
            b += 1
        elif ch == "]":
            b = max(0, b - 1)
        elif ch == "{":
            c += 1
        elif ch == "}":
            c = max(0, c - 1)
        elif ch == "<":
            a += 1
        elif ch == ">" and a > 0:
            a -= 1
        elif ch == "," and p == 0 and b == 0 and c == 0 and a == 0:
            parts.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


class ExtractedFn(NamedTuple):
    name: str
    header: str
    params: str
    body: str
    start_pos: int
    name_pos: int
    end_pos: int


def extract_function(clean: str, fn_name: str) -> Optional[ExtractedFn]:
    """Extract function definition header, parameter list, and brace body."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        lp = m.end() - 1
        rp = find_matching(clean, lp, "(", ")")
        if rp < 0:
            continue
        k = rp + 1
        while k < len(clean):
            ws = re.match(r"\s+", clean[k:])
            if ws:
                k += ws.end()
                continue
            qual = re.match(r"\b(?:noexcept|const|override|final)\b(?:\s*\([^)]*\))?", clean[k:])
            if qual:
                k += qual.end()
                continue
            break
        if k >= len(clean) or clean[k] != "{":
            continue
        rb = find_matching(clean, k, "{", "}")
        if rb < 0:
            continue
        # Walk backward to find start of header (template / __global__ / static inline)
        h_start = m.start()
        prev_semi = clean.rfind(";", 0, h_start)
        prev_rb = clean.rfind("}", 0, h_start)
        prev_pp = -1
        for ppm in re.finditer(r"(?m)^\s*#[^\n]*\n", clean[:h_start]):
            prev_pp = ppm.end()
        cut = max(prev_semi + 1, prev_rb + 1, prev_pp, 0)
        header = clean[cut : m.start()].strip()
        return ExtractedFn(
            name=fn_name,
            header=header,
            params=clean[lp + 1 : rp],
            body=clean[k + 1 : rb],
            start_pos=cut,
            name_pos=m.start(),
            end_pos=rb + 1,
        )
    return None


def is_inside_musa_build(clean: str, pos: int) -> bool:
    """Check whether `pos` is guarded by an active `#if defined(__MUSA_BUILD__)`."""
    stack: List[bool] = []
    for m in re.finditer(r"(?m)^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", clean[:pos]):
        kw = m.group(1)
        cond = m.group(2)
        if kw == "if":
            is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", cond)) and not bool(
                re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond)
            )
            stack.append(is_musa)
        elif kw == "ifdef":
            stack.append("__MUSA_BUILD__" in cond)
        elif kw == "ifndef":
            stack.append(False)
        elif kw == "elif":
            if stack:
                stack[-1] = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", cond)) and not bool(
                    re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond)
                )
        elif kw == "else":
            if stack:
                stack[-1] = False
        elif kw == "endif":
            if stack:
                stack.pop()
    return any(stack)


def extract_launch_bounds(header: str) -> Optional[Tuple[int, int]]:
    m = re.search(r"__launch_bounds__\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)", header)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)) if m.group(2) else 1


def eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate simple C++ integer constant expressions."""
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = re.sub(r"\b0x([0-9a-fA-F]+)[uUlL]*\b", r"0x\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])!(?!=)", " not ", s)
    # Handle single ternary `cond ? a : b`
    if "?" in s and ":" in s:
        q = s.find("?")
        c = s.find(":", q + 1)
        cond_v = eval_int_expr(s[:q], env)
        return eval_int_expr(s[q + 1 : c], env) if cond_v else eval_int_expr(s[c + 1 :], env)
    node = ast.parse(s, mode="eval").body

    def _ev(n: ast.AST) -> int:
        if isinstance(n, ast.Constant):
            return int(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            raise KeyError(n.id)
        if isinstance(n, ast.UnaryOp):
            v = _ev(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            if isinstance(n.op, ast.Not):
                return int(not v)
        if isinstance(n, ast.BinOp):
            l, r = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, (ast.FloorDiv, ast.Div)):
                return l // r
            if isinstance(n.op, ast.Mod):
                return l % r
            if isinstance(n.op, ast.LShift):
                return l << r
            if isinstance(n.op, ast.RShift):
                return l >> r
            if isinstance(n.op, ast.BitOr):
                return l | r
            if isinstance(n.op, ast.BitAnd):
                return l & r
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            l, r = _ev(n.left), _ev(n.comparators[0])
            op = n.ops[0]
            if isinstance(op, ast.Eq):
                return int(l == r)
            if isinstance(op, ast.NotEq):
                return int(l != r)
            if isinstance(op, ast.Lt):
                return int(l < r)
            if isinstance(op, ast.LtE):
                return int(l <= r)
            if isinstance(op, ast.Gt):
                return int(l > r)
            if isinstance(op, ast.GtE):
                return int(l >= r)
        raise ValueError(f"Unsupported AST in `{expr}`")

    return _ev(node)


_SCALAR_TYPE_SIZES = {
    "char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "__half": 2,
    "half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "size_t": 8,
    "uint2": 8,
    "uint4": 16,
    "float4": 16,
}


def _collect_constexpr_ints(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"\bconstexpr\s+(?:unsigned\s+)?(?:int|int32_t|uint32_t|size_t)\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            env[m.group(1)] = eval_int_expr(m.group(2), env)
        except Exception:
            pass
    return env


def _sizeof_member_block(block: str, env: Dict[str, int], is_union: bool) -> int:
    total = 0
    max_sz = 0
    i = 0
    n = len(block)
    while i < n:
        ws = re.match(r"\s+", block[i:])
        if ws:
            i += ws.end()
            continue
        m_comp = re.match(r"\b(struct|union)\s*(?:\w+\s*)?\{", block[i:])
        if m_comp:
            lb = i + m_comp.end() - 1
            rb = find_matching(block, lb, "{", "}")
            if rb < 0:
                break
            inner_sz = _sizeof_member_block(block[lb + 1 : rb], env, m_comp.group(1) == "union")
            semi = block.find(";", rb)
            if semi < 0:
                semi = rb + 1
            tail = block[rb + 1 : semi]
            mult = 1
            for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                mult *= eval_int_expr(dm.group(1), env)
            sz = inner_sz * mult
            total += sz
            max_sz = max(max_sz, sz)
            i = semi + 1
            continue
        semi = block.find(";", i)
        if semi < 0:
            break
        decl = block[i:semi].strip()
        i = semi + 1
        if not decl:
            continue
        m_var = re.match(
            r"^(unsigned\s+int|unsigned|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|"
            r"int64_t|uint64_t|size_t|float4|float|double|__half|half|uint4|uint2|int|short|char)\s+(.+)$",
            decl,
        )
        if not m_var:
            continue
        elem_sz = _SCALAR_TYPE_SIZES[re.sub(r"\s+", " ", m_var.group(1))]
        for item in split_top_level_commas(m_var.group(2)):
            dims = re.findall(r"\[\s*([^\]]+)\s*\]", item)
            cnt = 1
            for d in dims:
                cnt *= eval_int_expr(d, env)
            sz = elem_sz * cnt
            total += sz
            max_sz = max(max_sz, sz)
    return max_sz if is_union else total


def compute_static_smem_bytes(body: str, base_env: Dict[str, int]) -> int:
    """Compute exact static `__shared__` allocation bytes in a kernel body."""
    env = _collect_constexpr_ints(body, base_env)
    total = 0
    pos = 0
    for m in re.finditer(r"\b__shared__\s+", body):
        if m.start() < pos:
            continue
        p = m.end()
        m_comp = re.match(r"(union|struct)\s*(?:\w+\s*)?\{", body[p:])
        if m_comp:
            lb = p + m_comp.end() - 1
            rb = find_matching(body, lb, "{", "}")
            if rb < 0:
                continue
            sz = _sizeof_member_block(body[lb + 1 : rb], env, m_comp.group(1) == "union")
            semi = body.find(";", rb)
            if semi < 0:
                semi = rb + 1
            tail = body[rb + 1 : semi]
            mult = 1
            for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                mult *= eval_int_expr(dm.group(1), env)
            total += sz * mult
            pos = semi + 1
        else:
            semi = body.find(";", p)
            if semi < 0:
                continue
            total += _sizeof_member_block(body[p : semi + 1], env, False)
            pos = semi + 1
    return total


def find_global_atomics(body: str) -> List[str]:
    return re.findall(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", body)


def find_shfl_down(body: str) -> List[str]:
    return re.findall(r"\b__shfl_down(?:_sync)?\b", body)


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local array declarations (cause mp_21 LMEM spill)."""
    no_shared = re.sub(r"\b__shared__\s+(?:union|struct)\s*(?:\w+\s*)?\{", "__SHARED_BLK__{", body)
    # Remove __shared__ compound blocks
    cleaned: List[str] = []
    i = 0
    n = len(no_shared)
    while i < n:
        idx = no_shared.find("__SHARED_BLK__{", i)
        if idx < 0:
            cleaned.append(no_shared[i:])
            break
        cleaned.append(no_shared[i:idx])
        lb = idx + len("__SHARED_BLK__")
        rb = find_matching(no_shared, lb, "{", "}")
        semi = no_shared.find(";", rb) if rb >= 0 else -1
        i = (semi + 1) if semi >= 0 else (rb + 1 if rb >= 0 else n)
    text = "".join(cleaned)
    text = re.sub(r"\b__shared__\s+[^;]+;", "", text)
    text = re.sub(r"\bstatic\s+(?:constexpr\s+|const\s+)?[^;]+;", "", text)
    hits: List[str] = []
    pat = re.compile(
        r"\b(?:const\s+)?(?:unsigned\s+int|unsigned|int8_t|uint8_t|int16_t|uint16_t|"
        r"int32_t|uint32_t|int64_t|uint64_t|float|double|__half|half|uint4|float4|int)\s+"
        r"([A-Za-z_]\w*)\s*\[[^\]]+\]"
    )
    for m in pat.finditer(text):
        hits.append(m.group(1))
    return hits


def extract_for_loop(body: str, cond_regex: str) -> Optional[Tuple[int, int, str, str, bool]]:
    """Return `(start, end, header, loop_body, has_unroll_1)` for first matching `for (...)`."""
    for m in re.finditer(r"\bfor\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        hdr = body[lp + 1 : rp]
        if not re.search(cond_regex, hdr):
            continue
        k = rp + 1
        while k < len(body) and body[k].isspace():
            k += 1
        if k >= len(body) or body[k] != "{":
            continue
        rb = find_matching(body, k, "{", "}")
        if rb < 0:
            continue
        pre = body[max(0, m.start() - 120) : m.start()]
        has_u1 = bool(re.search(r"#\s*pragma\s+unroll\s+1\s*$", pre))
        return m.start(), rb + 1, hdr, body[k + 1 : rb], has_u1
    return None


def find_top_level_syncthreads(segment: str) -> List[int]:
    """Return offsets of `__syncthreads()` at brace-depth 0 OR inside `if (pass > 0)` / `if (!is_sh)` uniform guards."""
    positions: List[int] = []
    depth = 0
    i = 0
    n = len(segment)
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
        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and segment.startswith("__syncthreads", i):
            m = re.match(r"__syncthreads\s*\(\s*\)", segment[i:])
            if m:
                # Reject if immediately preceded by a thread-divergent `if (... tid ...)` without braces
                pre = segment[max(0, i - 64) : i]
                if not re.search(r"\bif\s*\([^)]*\btid\b[^)]*\)\s*$", pre):
                    positions.append(i)
                i += m.end()
                continue
        i += 1
    return positions


def find_convergent_syncthreads(segment: str) -> List[int]:
    """Find convergent `__syncthreads()` (top-level or inside CTA-uniform `if (!is_sh)` / `if (pass > 0)`),
    strictly rejecting any `__syncthreads()` nested inside `if (... tid ...)` or `if (... half ...)`."""
    positions: List[int] = []
    # Track brace stack with whether each block is divergent (mentions tid/lt/k4/half/k_sub/head/lane)
    div_stack: List[bool] = []
    i = 0
    n = len(segment)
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
        if ch == "{":
            pre = segment[max(0, i - 120) : i]
            m_if = re.search(r"\bif\s*\(([^)]*)\)\s*$", pre)
            is_div = False
            if m_if:
                cond = m_if.group(1)
                if re.search(r"\b(?:tid|lt|k4|half|k_sub|l128|l256|head|lane|warp)\b", cond):
                    is_div = True
            div_stack.append(is_div)
            i += 1
            continue
        if ch == "}":
            if div_stack:
                div_stack.pop()
            i += 1
            continue
        if segment.startswith("__syncthreads", i):
            m = re.match(r"__syncthreads\s*\(\s*\)", segment[i:])
            if m:
                pre = segment[max(0, i - 80) : i]
                inline_div = bool(
                    re.search(r"\bif\s*\([^)]*\b(?:tid|lt|k4|half|k_sub|l128|l256|head|lane|warp)\b[^)]*\)\s*$", pre)
                )
                if not any(div_stack) and not inline_div:
                    positions.append(i)
                i += m.end()
                continue
        i += 1
    return positions


def extract_kernel_launches(body: str) -> List[Dict[str, str]]:
    """Extract all `kernel_name<tpl><<<grid, block, ...>>>(...)` calls in `body`."""
    out: List[Dict[str, str]] = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<([^>]*)>)?\s*<<<", body):
        name = m.group(1)
        tpl = (m.group(2) or "").strip()
        start = m.end()
        end = body.find(">>>", start)
        if end < 0:
            continue
        cfg = split_top_level_commas(body[start:end])
        grid = cfg[0] if len(cfg) >= 1 else ""
        block = cfg[1] if len(cfg) >= 2 else ""
        out.append({"name": name, "tpl": tpl, "grid": grid, "block": block, "pos": str(m.start())})
    return out


def extract_if_block(body: str, cond_regex: str) -> Optional[Tuple[int, int, str]]:
    """Extract first `if (<cond_regex>) { ... }` block as `(start, end, inner_body)`."""
    for m in re.finditer(r"\bif\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not re.search(cond_regex, cond):
            continue
        k = rp + 1
        while k < len(body) and body[k].isspace():
            k += 1
        if k < len(body) and body[k] == "{":
            rb = find_matching(body, k, "{", "}")
            if rb >= 0:
                return m.start(), rb + 1, body[k + 1 : rb]
    return None


def _is_div32(expr: str) -> bool:
    s = re.sub(r"\s+", "", expr)
    return bool(re.search(r"n_pad/32\b|n_pad>>5\b", s))


def _is_div64(expr: str) -> bool:
    s = re.sub(r"\s+", "", expr)
    return bool(re.search(r"n_pad/64\b|n_pad>>6\b", s))


def _check_wmax_wsum_separate(body: str) -> bool:
    """Verify `s_wmax` and `s_wsum` are separate non-union `__shared__` arrays."""
    has_wmax = bool(re.search(r"\b__shared__\s+float\s+s_wmax\s*\[", body))
    has_wsum = bool(re.search(r"\b__shared__\s+(?:uint32_t|unsigned\s+int)\s+s_wsum\s*\[", body))
    if not (has_wmax and has_wsum):
        return False
    # Reject if any union contains both s_wmax and s_wsum
    for m in re.finditer(r"\b__shared__\s+union\s*(?:\w+\s*)?\{", body):
        lb = m.end() - 1
        rb = find_matching(body, lb, "{", "}")
        if rb > lb:
            ub = body[lb + 1 : rb]
            if "s_wmax" in ub and "s_wsum" in ub:
                return False
    return True


def _eval_default_on_toggle_body(body: str, env_val: Optional[str]) -> Optional[bool]:
    """Evaluate simple C++ `std::getenv(...)` boolean toggle semantics on a sample env value."""
    # Support standard patterns:
    #   1) `return !(v && v[0] == '0');`
    #   2) `return !v || v[0] != '0';` / `return !v || !*v || v[0] != '0';`
    #   3) `if (v && v[0] == '0') return false; return true;`
    #   4) `return v && v[0] == '1';` (default OFF -> must fail R3)
    #   5) `return true;` / `return false;` (hardcoded -> must fail R3)
    b = re.sub(r"\s+", " ", body)
    # Find variable bound to getenv
    mv = re.search(r"const\s+char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(", b)
    if not mv:
        if re.search(r"\breturn\s+true\s*;", b):
            return True
        if re.search(r"\breturn\s+false\s*;", b):
            return False
        return None
    vname = mv.group(1)
    # Extract body of lambda or function after getenv
    after = b[mv.end() :]
    semi = after.find(";")
    if semi < 0:
        return None
    tail = after[semi + 1 :]
    # Trim trailing `return on;` outside lambda if present
    lam_end = tail.find("}();")
    if lam_end >= 0:
        tail = tail[:lam_end]

    v_truthy = env_val is not None
    v_nonempty = bool(env_val)
    c0 = env_val[0] if env_val else "\0"

    def eval_cond(expr: str) -> Optional[bool]:
        e = expr.strip()
        while e.startswith("(") and find_matching(e, 0, "(", ")") == len(e) - 1:
            e = e[1:-1].strip()
        # Operator precedence: lowest `||`, then `&&`, then unary `!`
        def split_op(s: str, op: str) -> List[str]:
            parts: List[str] = []
            cur: List[str] = []
            d = 0
            i = 0
            while i < len(s):
                if s[i] == "(":
                    d += 1
                elif s[i] == ")":
                    d -= 1
                elif d == 0 and s[i : i + 2] == op:
                    parts.append("".join(cur).strip())
                    cur = []
                    i += 2
                    continue
                cur.append(s[i])
                i += 1
            parts.append("".join(cur).strip())
            return parts

        or_parts = split_op(e, "||")
        if len(or_parts) > 1:
            acc = False
            for p in or_parts:
                rv = eval_cond(p)
                if rv is None:
                    return None
                acc = acc or rv
            return acc
        and_parts = split_op(e, "&&")
        if len(and_parts) > 1:
            acc = True
            for p in and_parts:
                rv = eval_cond(p)
                if rv is None:
                    return None
                acc = acc and rv
            return acc
        if e.startswith("!"):
            inner = eval_cond(e[1:])
            return (not inner) if inner is not None else None

        if e == vname or e == f"{vname} != nullptr":
            return v_truthy
        if e == f"{vname} == nullptr":
            return not v_truthy
        if e in (f"*{vname}", f"{vname}[0] != '\\0'", f"{vname}[0]"):
            return v_nonempty
        if e in (f"!*{vname}", f"{vname}[0] == '\\0'"):
            return not v_nonempty
        mc = re.match(rf"^{re.escape(vname)}\s*\[\s*0\s*\]\s*(==|!=)\s*'(.)'$", e)
        if mc:
            if not v_truthy:
                return False if mc.group(1) == "==" else True
            return (c0 == mc.group(2)) if mc.group(1) == "==" else (c0 != mc.group(2))
        if e == "true":
            return True
        if e == "false":
            return False
        return None

    # Handle `if (<cond>) return <bool>; return <bool>;`
    m_if_ret = re.search(r"\bif\s*\(([^)]+)\)\s*return\s+(true|false)\s*;\s*return\s+(true|false)\s*;", tail)
    if m_if_ret:
        cv = eval_cond(m_if_ret.group(1))
        if cv is None:
            return None
        return (m_if_ret.group(2) == "true") if cv else (m_if_ret.group(3) == "true")

    m_ret = re.search(r"\breturn\s+([^;]+);", tail)
    if m_ret:
        return eval_cond(m_ret.group(1))
    return None


# =============================================================================
# Part 2: Live Source Contract Auditors (R1..R4)
# =============================================================================


def audit_r1_wo_r2_sk4(clean: str) -> List[str]:
    """Audit R1: `wo` `r2` 64x512T Split-K=4 + anti-8-VGPR mask hoarding (f32 & mulsig twins)."""
    errs: List[str] = []
    for kname, is_mulsig in (
        ("imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel", False),
        ("imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel", True),
    ):
        tag = "MULSIG" if is_mulsig else "F32"
        fn = extract_function(clean, kname)
        if fn is None:
            errs.append(f"R1_{tag}_MISSING: `{kname}` not found")
            continue

        if not is_inside_musa_build(clean, fn.name_pos):
            errs.append(f"R1_{tag}_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
        lb = extract_launch_bounds(fn.header)
        if lb != (512, 2):
            errs.append(f"R1_{tag}_LAUNCH_BOUNDS: expected `__launch_bounds__(512, 2)`, got {lb}")
        if find_global_atomics(fn.body):
            errs.append(f"R1_{tag}_ATOMIC: `{kname}` violates mp_21 0-atomic law")
        if find_shfl_down(fn.body):
            errs.append(f"R1_{tag}_SHFL_DOWN: `{kname}` uses `__shfl_down_sync` (512 B hidden SMEM cliff on mp_21)")
        lmem = find_local_stack_arrays(fn.body)
        if lmem:
            errs.append(f"R1_{tag}_LMEM: `{kname}` declares local stack array(s) {lmem}")

        smem_b = compute_static_smem_bytes(fn.body, {})
        if smem_b <= 0 or smem_b > 2048:
            errs.append(f"R1_{tag}_SMEM_OVER_2048: `{kname}` static SMEM={smem_b} B (must be <= 2048 B)")
        if re.search(r"\bsx\s*\[\s*1024\s*\]", fn.body):
            errs.append(f"R1_{tag}_SX1024_FORBIDDEN: `{kname}` declares `sx[1024]`")
        if not (re.search(r"\bsp0\s*\[\s*96\s*\]", fn.body) and re.search(r"\bsp1\s*\[\s*96\s*\]", fn.body)):
            errs.append(f"R1_{tag}_SP96_MISSING: `{kname}` must declare `sp0[96]` and `sp1[96]` for 4-way Split-K")

        # 64-CTA Split-K=4 geometry matching r1
        geo_checks = [
            ("b32", r"\bb32\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\b"),
            ("b64", r"\bb64\s*=\s*b32\s*(?:>>\s*1|/\s*2)\b"),
            ("sub", r"\bsub\s*=\s*b32\s*&\s*1\b"),
            ("k_sub", r"\bk_sub\s*=\s*tid\s*(?:>>\s*7|/\s*128)\b"),
            ("l128", r"\bl128\s*=\s*tid\s*&\s*127\b"),
            ("k4", r"\bk4\s*=\s*l128\s*&\s*3\b"),
            ("lane256", r"\blane256\s*=\s*(?:sub\s*\*\s*128|\(\s*sub\s*<<\s*7\s*\))\s*[+|]\s*l128\b"),
        ]
        for gname, gpat in geo_checks:
            if not re.search(gpat, fn.body):
                errs.append(f"R1_{tag}_GEO_{gname.upper()}: `{kname}` missing Split-K=4 geometry `{gname}`")

        # 4-pass zero-reload loop + inner kt < 2 loop
        pass_loop = extract_for_loop(fn.body, r"\bpass\s*<\s*4\b")
        if pass_loop is None:
            errs.append(f"R1_{tag}_NO_4PASS_LOOP: `{kname}` missing `for (int pass = 0; pass < 4; ++pass)`")
            continue
        p_start, p_end, _, p_body, p_u1 = pass_loop
        if not p_u1:
            errs.append(f"R1_{tag}_4PASS_NO_UNROLL1: 4-pass loop missing `#pragma unroll 1`")

        # Zero global reload inside 4-pass
        if not is_mulsig:
            if re.search(r"\bx4\s*\[|\bx\s*\+", p_body):
                errs.append(f"R1_{tag}_RELOADS_GLOBAL_X: `{kname}` reloads global `x` inside 4-pass loop")
            has_stage = bool(
                re.search(
                    r"(?:\(\s*tid\s*>>\s*8\s*\)|\(\s*k_sub\s*>>\s*1\s*\))\s*==\s*\(\s*pass\s*&\s*1\s*\)",
                    p_body,
                )
            )
            if not (has_stage and all(q in p_body for q in ("q00", "q01", "q10", "q11"))):
                errs.append(f"R1_{tag}_BAD_STAGING: `{kname}` missing 4-pass `q00/q01/q10/q11` staging")
        else:
            if re.search(r"\b(?:a4|g4)\s*\[|__expf\s*\(|expf\s*\(", p_body):
                errs.append(f"R1_{tag}_RELOAD_OR_EXPF: `{kname}` reloads `att/qg` or calls `expf` in 4-pass")
            if not (
                re.search(r"\(\s*head\s*>>\s*2\s*\)\s*==\s*pass\b", p_body)
                and re.search(r"\bhead\s*&\s*3\b", p_body)
            ):
                errs.append(f"R1_{tag}_BAD_4HEAD_STAGE: `{kname}` missing 4-head/pass staging")

        kt_loop = extract_for_loop(p_body, r"\bkt\s*<\s*2\b")
        if kt_loop is None:
            errs.append(f"R1_{tag}_NO_KT2_LOOP: `{kname}` missing inner `for (int kt = 0; kt < 2; ++kt)` (Split-K=4 = 2 tiles/pass)")
            continue
        kt_s, kt_e, _, kt_body, kt_u1 = kt_loop
        if not kt_u1:
            errs.append(f"R1_{tag}_KT2_NO_UNROLL1: inner `kt < 2` loop missing `#pragma unroll 1`")

        # Convergent staging RAW barrier & inter-pass WAR barrier
        pre_kt = p_body[:kt_s]
        post_kt = p_body[kt_e:]
        if not find_convergent_syncthreads(pre_kt):
            errs.append(f"R1_{tag}_MISSING_STAGE_RAW_SYNC: missing convergent `__syncthreads()` after staging `sm.sx`")
        first_sx_w = pre_kt.find("sm.sx")
        has_pre_war = first_sx_w > 0 and bool(find_convergent_syncthreads(pre_kt[:first_sx_w]))
        has_post_war = bool(find_convergent_syncthreads(post_kt))
        if not (has_pre_war or has_post_war):
            errs.append(f"R1_{tag}_MISSING_INTER_PASS_WAR_SYNC: missing convergent WAR `__syncthreads()` between passes")

        # Exact Split-K=4 sm.sx index: (k_sub * 2 + kt) * 32 + k4 (reject stale SK2 `half * 4`)
        if re.search(r"\bhalf\s*\*\s*4\b", fn.body):
            errs.append(f"R1_{tag}_STALE_HALF4: `{kname}` retains stale SK2 `half * 4` indexing")
        if not re.search(r"\(\s*k_sub\s*\*\s*2\s*\+\s*kt\s*\)\s*\*\s*32\s*\+\s*k4\b", kt_body):
            errs.append(f"R1_{tag}_BAD_KO_INDEX: must compute `ko = (k_sub * 2 + kt) * 32 + k4`")

        # Initial w_cur prefetch must index `k_sub * 2` (either in wp_base or in initial w_cur load)
        if not re.search(r"\bk_sub\s*\*\s*2\b", fn.body[:p_start]):
            errs.append(f"R1_{tag}_INIT_WCUR_NO_KSUB2: initial `w_cur` / `wp_base` missing `k_sub * 2` tile offset")

        # 2-deep cross-pass prefetch + strict tail guard on pass == 3 && kt == 1
        has_pref = bool(re.search(r"\bw_nxt\b", kt_body)) and bool(
            re.search(r"\bkt\s*==\s*0\b|\bkt\s*\+\s*1\s*<\s*2\b|\bkt\s*<\s*1\b", kt_body)
        )
        has_tail_guard = bool(re.search(r"\bpass\s*\+\s*1\s*<\s*4\b|\bpass\s*<\s*3\b", kt_body))
        if not (has_pref and has_tail_guard):
            errs.append(
                f"R1_{tag}_PREFETCH_OR_TAIL_GUARD: missing 2-deep cross-pass prefetch or `pass + 1 < 4` tail OOB guard"
            )

        # Anti-8-VGPR mask hoarding: forbid declaring l0..l3 + h0..h3 simultaneously
        hoarded = re.findall(r"\b(?:l[0-3]|h[0-3])\s*=", kt_body)
        if len(set(hoarded)) >= 4:
            errs.append(
                f"R1_{tag}_8VGPR_MASK_HOARDING: `{kname}` hoards 8 nibble masks ({sorted(set(hoarded))}) inside `kt` loop"
            )

        # Single SMEM pointer check (forbid dual xp0/xp1 pointers; require single pointer +256 stride)
        smem_ptr_decls = re.findall(r"\bconst\s+uint32_t\s*\*\s*(?:const\s+)?(\w+)\s*=\s*sm\.sx\b", kt_body)
        if len(smem_ptr_decls) >= 2 or ("xp0" in kt_body and "xp1" in kt_body):
            errs.append(
                f"R1_{tag}_DUAL_SMEM_PTR: `{kname}` maintains dual SMEM pointers (`xp0`/`xp1`); must use single `xp` with `+ 256`"
            )
        # Verify single-ptr +256 access exists either in kt_body or in helper lambda defined before pass_loop
        has_single_ptr_256 = bool(re.search(r"\[\s*256\s*\+|\[\s*\w+\s*\+\s*256\b", fn.body[:p_end]))
        if not has_single_ptr_256:
            errs.append(f"R1_{tag}_NO_SINGLE_PTR_256_STRIDE: missing single-pointer `+ 256` row-1 SMEM indexing")
        # If a lambda `dp_u4_r2` or similar is called in kt_body, ensure it takes <= 1 pointer param
        for lm in re.finditer(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\(([^)]*)\)", fn.body[:p_end]):
            lname, lparams = lm.group(1), lm.group(2)
            if lname in kt_body:
                ptrs = [p for p in split_top_level_commas(lparams) if "*" in p]
                if len(ptrs) > 1:
                    errs.append(f"R1_{tag}_LAMBDA_DUAL_PTR: helper `{lname}` takes {len(ptrs)} SMEM pointers (must be 1)")

        # Post-pass barriers and 4-way Split-K reduction
        tail = fn.body[p_end:]
        tail_syncs = find_convergent_syncthreads(tail)
        sp_w = re.search(r"\bsm\.sp\.sp[01]\s*\[", tail)
        if len(tail_syncs) < 2 or sp_w is None or not (tail_syncs[0] < sp_w.start() and tail_syncs[-1] > sp_w.start()):
            errs.append(
                f"R1_{tag}_SP_BARRIERS: missing convergent WAR `__syncthreads()` before `sm.sp` write and RAW after"
            )

        # k_sub > 0 write into (k_sub - 1) * 32 + (l128 >> 2)
        if not (
            re.search(r"\bk_sub\s*(?:>\s*0|!=\s*0)\b", tail)
            and re.search(r"\(\s*k_sub\s*-\s*1\s*\)\s*\*\s*32\s*\+\s*\(\s*l128\s*>>\s*2\s*\)", tail)
        ):
            errs.append(f"R1_{tag}_KSUB_WRITE: missing `k_sub > 0` write to `(k_sub - 1) * 32 + (l128 >> 2)`")

        # k_sub == 0 4-way merge (col, 32+col, 64+col) + row = b32 * 32 + col + bounds + 4096u << 10
        if not re.search(r"\bk_sub\s*==\s*0\b", tail):
            errs.append(f"R1_{tag}_KSUB0_MISSING: missing `k_sub == 0` epilogue reduction")
        for sp_arr in ("sp0", "sp1"):
            has_c0 = bool(re.search(rf"\bsm\.sp\.{sp_arr}\s*\[\s*col\s*\]", tail))
            has_c32 = bool(re.search(rf"\bsm\.sp\.{sp_arr}\s*\[\s*(?:32\s*\+\s*col|col\s*\+\s*32)\s*\]", tail))
            has_c64 = bool(re.search(rf"\bsm\.sp\.{sp_arr}\s*\[\s*(?:64\s*\+\s*col|col\s*\+\s*64)\s*\]", tail))
            if not (has_c0 and has_c32 and has_c64):
                errs.append(f"R1_{tag}_4WAY_MERGE_{sp_arr.upper()}: incomplete 4-way merge (need `col`, `32+col`, `64+col`)")
        if not re.search(r"\brow\s*=\s*(?:b32\s*\*\s*32|\(\s*b32\s*<<\s*5\s*\))\s*\+\s*col\b", tail):
            errs.append(f"R1_{tag}_ROW_EXPR: epilogue must compute `row = b32 * 32 + col` (NOT `b64 * 64 + col`)")
        if not re.search(r"\brow\s*<\s*logical_n_out\b", tail):
            errs.append(f"R1_{tag}_ROW_GUARD: missing `if (row < logical_n_out)` guard")
        if not re.search(r"\b(?:1\s*<\s*rows|rows\s*>\s*1|rows\s*>=\s*2)\b", tail):
            errs.append(f"R1_{tag}_ROWS1_GUARD: missing `if (1 < rows)` guard for row-1 store")
        if not re.search(r"4096u?\s*<<\s*10", tail):
            errs.append(f"R1_{tag}_BIAS_MISSING: missing exact `4096u << 10` dequant bias")

    return errs


def audit_r2_wo_r2_launch_grids(clean: str) -> List[str]:
    """Audit R2: `wo` `r2` launches `n_pad / 32` (64 CTAs) while `r4` strictly stays `n_pad / 64`."""
    errs: List[str] = []
    specs = [
        (
            "imma_u4_dense_decode",
            "F32",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
        ),
        (
            "imma_u4_dense_decode_mulsig",
            "MULSIG",
            "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel",
            "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel",
            "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
        ),
    ]
    for fn_name, tag, k_r1, k_r2, k_r4 in specs:
        fn = extract_function(clean, fn_name)
        if fn is None:
            errs.append(f"R2_{tag}_FN_MISSING: `{fn_name}` not found")
            continue
        if not is_inside_musa_build(clean, fn.name_pos):
            errs.append(f"R2_{tag}_MUSA_GUARD: `{fn_name}` outside `#if defined(__MUSA_BUILD__)`")
        launches = {L["name"]: L for L in extract_kernel_launches(fn.body)}
        for kname, expect_div32, label in (
            (k_r1, True, "R1"),
            (k_r2, True, "R2"),
            (k_r4, False, "R4"),
        ):
            L = launches.get(kname)
            if L is None:
                errs.append(f"R2_{tag}_{label}_LAUNCH_MISSING: `{kname}` launch missing in `{fn_name}`")
                continue
            if L["block"].strip() != "512":
                errs.append(f"R2_{tag}_{label}_BLOCK: `{kname}` expected 512T, got `{L['block']}`")
            if expect_div32:
                if not _is_div32(L["grid"]) or _is_div64(L["grid"]):
                    errs.append(
                        f"R2_{tag}_{label}_GRID_NOT_DIV32: `{kname}` MUST launch `n_pad / 32` (64 CTAs), got `{L['grid']}`"
                    )
            else:
                if not _is_div64(L["grid"]) or _is_div32(L["grid"]):
                    errs.append(
                        f"R2_{tag}_{label}_GRID_NOT_DIV64: `{kname}` MUST remain `n_pad / 64` (2x OOB write risk!), got `{L['grid']}`"
                    )
    return errs


def audit_r3_subr2_default_on_dispatch(clean: str) -> List[str]:
    """Audit R3: `HERD_MUSA_MOE_DEDUP_SUBR2` default-ON toggle & 0-pollution dispatch."""
    errs: List[str] = []
    tog = extract_function(clean, "imma_musa_moe_dedup_subr2_enabled")
    if tog is None:
        errs.append("R3_TOGGLE_MISSING: `imma_musa_moe_dedup_subr2_enabled()` not found")
    else:
        if '"HERD_MUSA_MOE_DEDUP_SUBR2"' not in tog.body:
            errs.append('R3_TOGGLE_ENV_MISSING: must read `std::getenv("HERD_MUSA_MOE_DEDUP_SUBR2")`')
        matrix = [
            ("unset", None, True),
            ("empty", "", True),
            ("one", "1", True),
            ("zero", "0", False),
        ]
        for label, val, exp in matrix:
            got = _eval_default_on_toggle_body(tog.body, val)
            if got is not exp:
                errs.append(
                    f"R3_TOGGLE_SEMANTICS_{label.upper()}: `HERD_MUSA_MOE_DEDUP_SUBR2={val!r}` expected {exp}, got {got}"
                )

    dedup_fn = extract_function(clean, "imma_launch_moe_dedup_rN")
    if dedup_fn is None:
        return errs + ["R3_DEDUP_RN_MISSING: `imma_launch_moe_dedup_rN` not found"]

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
                f"R3_DEDUP_RN_POLLUTED: `imma_launch_moe_dedup_rN` directly launches `{L['name']}` "
                "(must stay inside standalone `imma_launch_moe_dedup_subr2_compute`)"
            )
    direct_names = {L["name"] for L in direct_launches}
    if "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel" not in direct_names:
        errs.append("R3_LEGACY_GU_FALLBACK_REMOVED: missing legacy `kSubR=4` GU fallback in `imma_launch_moe_dedup_rN`")
    if "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel" not in direct_names:
        errs.append("R3_LEGACY_DOWN_FALLBACK_REMOVED: missing legacy `kSubR=4` Down fallback in `imma_launch_moe_dedup_rN`")

    subr2_calls = list(re.finditer(r"\b([A-Za-z_]\w*subr2\w*)\s*<\s*R\s*>\s*\(", dedup_fn.body, re.I))
    if not subr2_calls:
        errs.append("R3_SUBR2_HELPER_CALL_MISSING: `imma_launch_moe_dedup_rN` never delegates to `subr2` helper")
        return errs
    hname = subr2_calls[0].group(1)
    call_pos = subr2_calls[0].start()
    if re.search(r"route", hname, re.I):
        errs.append(f"R3_HELPER_NAME_ROUTE: helper `{hname}` contains `route` substring")
    preroute_m = re.search(r"\bimma_u4_route_top8_batch_kernel\s*<<<", dedup_fn.body)
    if preroute_m is None or call_pos < preroute_m.end():
        errs.append("R3_SUBR2_ORDER: subr2 helper call must occur strictly after `imma_u4_route_top8_batch_kernel`")

    guarded = False
    for m_ce in re.finditer(r"\bif\s+constexpr\s*\(([^)]+)\)\s*\{", dedup_fn.body):
        cond = m_ce.group(1)
        if not (
            re.search(r"\bR\s*>=\s*4\b|\bR\s*>\s*2\b", cond)
            or (re.search(r"\bR\s*==\s*4\b", cond) and re.search(r"\bR\s*==\s*8\b", cond))
        ):
            continue
        lb = m_ce.end() - 1
        rb = find_matching(dedup_fn.body, lb, "{", "}")
        if lb < call_pos < rb:
            blk = dedup_fn.body[lb + 1 : rb]
            rel_call = call_pos - (lb + 1)
            lp = blk.find("(", rel_call)
            rp = find_matching(blk, lp, "(", ")") if lp >= 0 else -1
            after_call = blk[rp + 1 :] if rp >= 0 else ""
            if "imma_musa_moe_dedup_subr2_enabled()" in blk and re.match(r"\s*;\s*return\s*;", after_call):
                guarded = True
            break
    if not guarded:
        errs.append("R3_SUBR2_GUARD: helper call must be inside `if constexpr (R >= 4)` + toggle + immediate `return;`")
    return errs


def _audit_single_subr2_kernel(
    clean: str,
    kname: str,
    tag: str,
    smem_limits: Tuple[int, int],
    min_park_slots: int,
    need_tok_pack: bool,
    epilogue_cond_regex: str,
    need_wmax_separate: bool,
) -> List[str]:
    errs: List[str] = []
    fn = extract_function(clean, kname)
    if fn is None:
        return [f"R4_{tag}_MISSING: `{kname}` not found"]

    if not is_inside_musa_build(clean, fn.name_pos):
        errs.append(f"R4_{tag}_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
    if extract_launch_bounds(fn.header) != (256, 4):
        errs.append(f"R4_{tag}_LAUNCH_BOUNDS: expected `__launch_bounds__(256, 4)`")
    if find_global_atomics(fn.body):
        errs.append(f"R4_{tag}_ATOMIC: violates 0-atomic law")
    if find_shfl_down(fn.body):
        errs.append(f"R4_{tag}_SHFL_DOWN: uses `__shfl_down_sync` (512 B hidden SMEM cliff)")
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        errs.append(f"R4_{tag}_LMEM: declares local stack array(s) {lmem}")
    if need_wmax_separate and not _check_wmax_wsum_separate(fn.body):
        errs.append(f"R4_{tag}_WMAX_WSUM_UNION: `s_wmax` and `s_wsum` must be separate non-union arrays")

    for r_val, lim in ((4, smem_limits[0]), (8, smem_limits[1])):
        sb = compute_static_smem_bytes(fn.body, {"R": r_val, "HAS_SHARED": 1})
        if sb <= 0 or sb > lim or sb > 3072:
            errs.append(f"R4_{tag}_SMEM_R{r_val}: static SMEM={sb} B exceeds {lim} B")

    # Outer chunk loop: accepts `off < cnt` OR `off < s_ti[...]`
    off_loop = extract_for_loop(fn.body, r"\boff\s*<\s*(?:cnt|s_ti\s*\[[^\]]+\])")
    if off_loop is None:
        return errs + [f"R4_{tag}_NO_OFF_LOOP: missing outer `for (int off = 0; off < cnt/s_ti[...]; off += kSubR/2)`"]
    off_start, _, off_hdr, off_body, off_u1 = off_loop
    if not off_u1:
        errs.append(f"R4_{tag}_OFF_NO_UNROLL1: outer `off` loop missing `#pragma unroll 1`")
    if not re.search(r"\boff\s*\+=\s*(?:2|kSubR)\b", off_hdr):
        errs.append(f"R4_{tag}_OFF_STEP: outer loop must step by `kSubR` or `2`, got `{off_hdr}`")

    # Non-mutated outer weight pointers check (matches both reinterpret_cast & derived `wp1 = wp0 + ...`)
    before_off = fn.body[:off_start]
    outer_wptrs = re.findall(
        r"\bconst\s+uint4\s*\*\s*(?:const\s+)?(\w+)\s*=",
        before_off,
    )
    if len(outer_wptrs) < 2:
        errs.append(f"R4_{tag}_MISSING_OUTER_WPTRS: expected 2 outer `const uint4*` base pointers, got {outer_wptrs}")
    else:
        for ptr in outer_wptrs[:2]:
            if re.search(rf"\b{re.escape(ptr)}\s*(?:\+=|-=|=(?!=))|\+\+\s*{re.escape(ptr)}\b|\b{re.escape(ptr)}\s*\+\+", off_body):
                errs.append(f"R4_{tag}_MUTATES_OUTER_WP: outer weight pointer `{ptr}` mutated inside `off` loop")
        if need_tok_pack:
            # GU advances local wg_it/wu_it pointers per chunk
            for ptr in outer_wptrs[:2]:
                if not re.search(rf"\bconst\s+uint4\s*\*\s*\w+\s*=\s*{re.escape(ptr)}\s*;", off_body):
                    errs.append(f"R4_{tag}_NO_LOCAL_IT_PTR: GU must reset per-chunk local pointer from `{ptr}`")

    # Trailing convergent inter-chunk WAR barrier
    if not re.search(
        r"\bif\s*\(\s*(?:off\s*\+\s*(?:kSubR|2)\s*<\s*(?:cnt|s_ti\s*\[[^\]]+\])|(?:kSubR|2)\s*\+\s*off\s*<\s*(?:cnt|s_ti\s*\[[^\]]+\]))\s*\)\s*(?:\{\s*)?__syncthreads\s*\(\s*\)\s*;",
        off_body,
    ):
        errs.append(f"R4_{tag}_MISSING_INTER_CHUNK_SYNC: missing `if (off + kSubR < cnt) __syncthreads();`")

    # ---- s_ti Parking Verification (WAR barrier -> if (tid == 0) park writes -> RAW barrier -> off loop) ----
    route_ids = r"\bs_ti"
    alias = re.search(r"\bauto\s*&\s*s_ti\s*=\s*(\w+)\s*\.\s*ids\s*;", before_off)
    if alias:
        route_ids = rf"\b(?:s_ti|{re.escape(alias[1])}\s*\.\s*ids)"
    init_load = re.search(rf"{route_ids}\s*\[\s*tid\s*\]\s*=(?!=)", before_off)
    if init_load is None:
        errs.append(f"R4_{tag}_NO_INIT_STI_LOAD: missing initial `s_ti[tid] = ...` load")
        return errs
    scan_from = init_load.end()
    after_init = before_off[scan_from:]

    # Locate all parking writes `s_ti[<idx>] = ...` after initial load
    park_writes = list(re.finditer(rf"{route_ids}\s*\[\s*([^\]]+)\s*\]\s*=(?!=)([^;]+);", after_init))
    if not park_writes:
        errs.append(f"R4_{tag}_NO_STI_PARKING: missing `s_ti[0..{min_park_slots - 1}]` parking before `for (off)` loop")
    else:
        first_w_rel = park_writes[0].start()
        last_w_rel = park_writes[-1].end()
        first_w_abs = scan_from + first_w_rel
        last_w_abs = scan_from + last_w_rel

        # Distinct parked slot indices
        park_indices = {re.sub(r"\s+", "", m.group(1)) for m in park_writes}
        if len(park_indices) < min_park_slots:
            errs.append(
                f"R4_{tag}_INSUFFICIENT_PARK_SLOTS: expected >= {min_park_slots} parked `s_ti` slots, got {sorted(park_indices)}"
            )

        # Must park inside `if (tid == 0)` guard so only thread 0 writes
        tid0_block = None
        for m_t0 in re.finditer(r"\bif\s*\(\s*(?:tid\s*==\s*0|0\s*==\s*tid)\s*\)\s*\{", before_off):
            lb = m_t0.end() - 1
            rb = find_matching(before_off, lb, "{", "}")
            if lb < first_w_abs and last_w_abs <= rb:
                tid0_block = (m_t0.start(), rb + 1, before_off[lb + 1 : rb])
                break
        if tid0_block is None:
            errs.append(f"R4_{tag}_PARK_NOT_IN_TID0: all `s_ti` parking writes must reside inside `if (tid == 0) {{ ... }}`")
            park_block_start = first_w_abs
            park_block_end = last_w_abs
            park_text = before_off[first_w_abs:last_w_abs]
        else:
            park_block_start, park_block_end, park_text = tid0_block

        # Verify parked values cover eid, cnt, dst_pack (lo + hi >> 32), and for GU tok_pack (lo + hi >> 32)
        for req_sym in ("eid", "cnt", "dst_pack") + (("tok_pack",) if need_tok_pack else ()):
            if not re.search(rf"\b{req_sym}\b", park_text):
                errs.append(f"R4_{tag}_PARK_MISSING_{req_sym.upper()}: `s_ti` parking missing `{req_sym}`")
        if not re.search(r"\bdst_pack\s*>>\s*32\b", park_text):
            errs.append(f"R4_{tag}_PARK_MISSING_DST_HI32: `s_ti` parking drops high 32 bits (`dst_pack >> 32`) for R=8")
        if need_tok_pack and not re.search(r"\btok_pack\s*>>\s*32\b", park_text):
            errs.append(f"R4_{tag}_PARK_MISSING_TOK_HI32: `s_ti` parking drops high 32 bits (`tok_pack >> 32`) for R=8")

        # Convergent WAR barrier strictly AFTER last dedup read of `s_ti` and BEFORE parking writes
        dedup_reads = [
            scan_from + m.end()
            for m in re.finditer(rf"{route_ids}\s*\[[^\]]+\]", before_off[scan_from:park_block_start])
            if not re.match(r"\s*=(?!=)", before_off[scan_from + m.end() :])
        ]
        last_dedup_read = dedup_reads[-1] if dedup_reads else scan_from
        if not find_convergent_syncthreads(before_off[last_dedup_read:park_block_start]):
            errs.append(
                f"R4_{tag}_MISSING_PARK_WAR_SYNC: missing convergent WAR `__syncthreads()` between dedup `s_ti` reads and parking writes"
            )

        # Convergent RAW barrier strictly AFTER `if (tid == 0)` parking block and BEFORE `for (off)` loop
        if not find_convergent_syncthreads(before_off[park_block_end:off_start]):
            errs.append(
                f"R4_{tag}_MISSING_PARK_RAW_SYNC: missing convergent RAW `__syncthreads()` after `s_ti` parking before `for (off)` loop"
            )

    # ---- Unsigned Bit-31-Safe Unpacking & No Outer dst_pack/tok_pack Leaks in `off` Loop ----
    outer_reads = off_body
    if alias:
        # A volatile view of the selected descriptor reads the parked bits, not the outer scalars.
        views = re.findall(rf"\bconst\s+volatile\s+auto\s*&\s*(\w+)\s*=\s*{re.escape(alias[1])}\s*\.\s*selected\s*;", off_body)
        for view in set(views):
            outer_reads = re.sub(rf"\b{re.escape(view)}\s*\.\s*(?:dst_pack|tok_pack)\b", "", outer_reads)
    if re.search(r"\bdst_pack\b", outer_reads):
        errs.append(f"R4_{tag}_OUTER_DST_PACK_LEAK: `off` loop still reads outer `dst_pack` instead of parked `s_ti`")
    if need_tok_pack and re.search(r"\btok_pack\b", outer_reads):
        errs.append(f"R4_{tag}_OUTER_TOK_PACK_LEAK: `off` loop still reads outer `tok_pack` instead of parked `s_ti`")

    # Bit-31 sign extension bug checks!
    if re.search(
        r"\buint64_t\s*\(\s*s_ti\s*\[|\(\s*uint64_t\s*\)\s*s_ti\s*\[|static_cast\s*<\s*uint64_t\s*>\s*\(\s*s_ti\s*\[",
        off_body,
    ):
        errs.append(
            f"R4_{tag}_SIGN_EXTEND_U64: FATAL bit-31 sign extension `uint64_t(s_ti[...])` without `uint32_t(...)` cast!"
        )
    if re.search(r"(?<!uint32_t\()\bs_ti\s*\[[^\]]+\]\s*>>", off_body):
        errs.append(f"R4_{tag}_SIGNED_RSHIFT_STI: arithmetic right shift on signed `int32_t s_ti[...]` without `uint32_t(...)`")
    if not re.search(r"\buint32_t\s*\(\s*s_ti\s*\[|static_cast\s*<\s*uint32_t\s*>\s*\(\s*s_ti\s*\[|\(\s*uint32_t\s*\)\s*s_ti\s*\[", off_body):
        errs.append(f"R4_{tag}_NO_U32_STI_UNPACK: `off` loop must unpack parked `s_ti` via `uint32_t(s_ti[...])`")

    # ---- Epilogue `s_ti` Reload + `asm volatile` LICM Barrier ----
    ep_blk = extract_if_block(off_body, epilogue_cond_regex)
    if ep_blk is None:
        errs.append(f"R4_{tag}_NO_EPILOGUE: missing epilogue `{epilogue_cond_regex}` inside `off` loop")
        return errs
    _, _, ep_body = ep_blk

    # Must reload ep_eid from s_ti[...] and use it in d_slots_layer[...]
    m_ep_eid = re.search(r"\b(?:const\s+)?(?:int|int32_t)\s+(\w+)\s*=\s*s_ti\s*\[[^\]]+\]\s*;", ep_body)
    if m_ep_eid is None:
        errs.append(f"R4_{tag}_EP_NO_STI_EID_RELOAD: epilogue must reload `ep_eid` from `s_ti[...]`")
    else:
        ep_eid_var = m_ep_eid.group(1)
        if re.search(r"\bd_slots_layer\s*\[\s*eid\s*\]", ep_body) and ep_eid_var != "eid":
            errs.append(f"R4_{tag}_EP_USES_OUTER_EID: epilogue indexes `d_slots_layer[eid]` instead of reloaded `{ep_eid_var}`")
        if not re.search(rf"\bd_slots_layer\s*\[\s*{re.escape(ep_eid_var)}\s*\]", ep_body):
            errs.append(f"R4_{tag}_EP_RELOAD_UNUSED: reloaded `{ep_eid_var}` not used to index `d_slots_layer[...]`")

    # `asm volatile` LICM barrier must appear BEFORE `d_slots_layer[...]`
    m_slots = re.search(r"\bd_slots_layer\s*\[", ep_body)
    asm_matches = list(re.finditer(r"\b(?:__asm__|asm)\s+(?:__volatile__|volatile)\s*\(", ep_body))
    if not asm_matches:
        errs.append(f"R4_{tag}_EP_MISSING_LICM_ASM: epilogue missing `asm volatile` LICM barrier before `d_slots_layer[...]`")
    else:
        first_asm = asm_matches[0]
        if m_slots is not None and first_asm.start() > m_slots.start():
            errs.append(
                f"R4_{tag}_EP_LICM_ASM_TOO_LATE: `asm volatile` appears AFTER `d_slots_layer[...]` (cannot block LICM!)"
            )
        lp = first_asm.end() - 1
        rp = find_matching(ep_body, lp, "(", ")")
        asm_args = ep_body[lp + 1 : rp] if rp > lp else ""
        if not ('"memory"' in asm_args or '"+r"' in asm_args or '"+' in asm_args):
            errs.append(f"R4_{tag}_EP_WEAK_LICM_ASM: `asm volatile` lacks `\"+r\"` operand or `\"memory\"` clobber")

    return errs


def audit_r4_subr2_parking_and_licm(clean: str) -> List[str]:
    errs: List[str] = []
    errs.extend(
        _audit_single_subr2_kernel(
            clean=clean,
            kname="imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
            tag="SUBR2_GU",
            smem_limits=(2176, 2304),
            min_park_slots=6,
            need_tok_pack=True,
            epilogue_cond_regex=r"\bhalf\s*==\s*0\s*&&\s*k4\s*==\s*0\b",
            need_wmax_separate=False,
        )
    )
    errs.extend(
        _audit_single_subr2_kernel(
            clean=clean,
            kname="imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
            tag="SUBR2_DOWN",
            smem_limits=(1232, 1360),
            min_park_slots=4,
            need_tok_pack=False,
            epilogue_cond_regex=r"^\s*k4\s*==\s*0\s*$",
            need_wmax_separate=True,
        )
    )
    return errs


def audit_all_m10p(src: str) -> List[str]:
    clean = strip_comments_preserve_strings(src)
    errs: List[str] = []
    errs.extend(audit_r1_wo_r2_sk4(clean))
    errs.extend(audit_r2_wo_r2_launch_grids(clean))
    errs.extend(audit_r3_subr2_default_on_dispatch(clean))
    errs.extend(audit_r4_subr2_parking_and_licm(clean))
    return errs


# =============================================================================
# Part 3: Algorithm G CCT 0-ULP Behavioral Oracles & Quantitative Witnesses (R5)
# =============================================================================


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def f32_sig(x: float) -> float:
    # Clamp exponent smoothly to avoid Python OverflowError on extreme negatives
    nx = -f32(x)
    if nx > 88.722839:
        return 0.0
    if nx < -88.722839:
        return 1.0
    return f32_div(1.0, f32_add(1.0, f32(math.exp(nx))))


def round_to_nearest_even_i32(x: float) -> int:
    # Matches CUDA/HIP __float2int_rn (IEEE-754 round-to-nearest-even)
    return int(round(f32(x)))


def u4_pack4_u8_sim(vals: Sequence[float], inv: float) -> Tuple[int, int]:
    """Exact bit-for-bit simulation of `u4_pack4_u8(float4, inv, lsum)`."""
    word = 0
    lsum = 0
    for j in range(4):
        q = round_to_nearest_even_i32(f32_mul(vals[j], inv))
        if q < -127:
            q = -127
        elif q > 127:
            q = 127
        u = (q + 128) & 0xFF
        word |= u << (j * 8)
        lsum += u
    return word, lsum


def dp4a_u8(a: int, b: int, c: int) -> int:
    """Exact unsigned 4x uint8 dot-product accumulate (`__dp4a` on 4-bit low/high nibbles x uint8)."""
    s = (
        ((a & 0xFF) * (b & 0xFF))
        + (((a >> 8) & 0xFF) * ((b >> 8) & 0xFF))
        + (((a >> 16) & 0xFF) * ((b >> 16) & 0xFF))
        + (((a >> 24) & 0xFF) * ((b >> 24) & 0xFF))
    )
    return (c + s) & U32_MASK


def i32_from_u32(v: int) -> int:
    v &= U32_MASK
    return v - 0x100000000 if (v & 0x80000000) else v


class OOBReadError(RuntimeError):
    pass


class OOBWriteError(RuntimeError):
    pass


class CheckedWeightBuf:
    """Strict bounds-checked Contig64 `w_u4` backing buffer that catches pass==3 && kt==1 OOB prefetch."""

    def __init__(self, n_pad: int, seed: int) -> None:
        self.n_b64 = n_pad // 64
        self.total_u4 = self.n_b64 * 32 * 256
        self.seed = seed

    def load(self, idx: int) -> Tuple[int, int, int, int]:
        if idx < 0 or idx >= self.total_u4:
            raise OOBReadError(f"w_u4 OOB read at uint4 index {idx} (total={self.total_u4})")
        # Deterministic fast bijective hash -> 4 uint32 nibble-packed words
        h = ((idx + 1) * 0x9E3779B1 ^ (self.seed * 0x85EBCA77)) & U64_MASK
        w0 = (h ^ (h >> 17)) & U32_MASK
        h = ((h * 0xC2B2AE3D) + 1) & U64_MASK
        w1 = (h ^ (h >> 15)) & U32_MASK
        h = ((h * 0x27D4EB2F) + 3) & U64_MASK
        w2 = (h ^ (h >> 13)) & U32_MASK
        h = ((h * 0x165667B1) + 7) & U64_MASK
        w3 = (h ^ (h >> 11)) & U32_MASK
        return (w0, w1, w2, w3)


def make_wo_inputs(
    mode: str, pathology: str, rows: int, seed: int
) -> Tuple[List[List[float]], Optional[List[List[float]]]]:
    """Construct deterministic 4096-dim inputs for `f32` or `mulsig` (`att`, `qg`)."""
    rng = random.Random(seed)
    x_rows: List[List[float]] = []
    qg_rows: Optional[List[List[float]]] = [] if mode == "mulsig" else None

    for r in range(rows):
        if pathology == "all_zero_row0" and r == 0:
            x = [0.0] * 4096
        elif pathology == "all_zero_row1" and r == 1:
            x = [0.0] * 4096
        elif pathology == "single_tiny_nonzero":
            x = [0.0] * 4096
            x[3075 if r == 0 else 4095] = f32(1e-5 * (1 if r == 0 else -1))
        elif pathology == "saturated_large":
            x = [f32((1.0 if ((i + r) % 3) else -1.0) * 1e4 * rng.uniform(0.1, 1.0)) for i in range(4096)]
        elif pathology == "head_alternating_16h":
            x = [f32(((i // 256) % 2 * 2 - 1) * ((i % 256) + 1) * 0.01 * (r + 1)) for i in range(4096)]
        else:
            x = [f32(rng.uniform(-2.5, 2.5)) for _ in range(4096)]
        x_rows.append(x)

        if mode == "mulsig":
            assert qg_rows is not None
            # qg has 16 heads x 512 floats; gate lives in [head*512 + 256 .. head*512 + 511]
            qg = [0.0] * 8192
            for h in range(16):
                base = h * 512 + 256
                for d in range(256):
                    if pathology == "neg_extreme_gate":
                        qg[base + d] = f32(-25.0 if (h + d + r) % 2 == 0 else 18.0)
                    elif pathology == "head_alternating_16h":
                        qg[base + d] = f32((h - 7.5) * 0.5 + (r * 0.25))
                    else:
                        qg[base + d] = f32(rng.uniform(-4.0, 4.0))
            qg_rows.append(qg)

    return x_rows, qg_rows


def quantize_4096_rows(
    mode: str, x_rows: List[List[float]], qg_rows: Optional[List[List[float]]], rows: int
) -> Tuple[List[float], List[int], List[List[int]], List[List[int]]]:
    """Exact 512-thread quantization shared by both SK2 reference and SK4 target."""
    xsc = [0.0, 0.0]
    xsu = [0, 0]
    q0 = [[0x80808080] * 512, [0x80808080] * 512]
    q1 = [[0x80808080] * 512, [0x80808080] * 512]

    for r_slot in range(2):
        r_src = r_slot if r_slot < rows else 0
        # Build per-thread (v0, v1) matching exact kernel thread layout
        v0_arr: List[Tuple[float, float, float, float]] = []
        v1_arr: List[Tuple[float, float, float, float]] = []
        row_amax = 0.0
        for tid in range(512):
            if mode == "f32":
                xr = x_rows[r_src]
                o0 = tid * 4
                o1 = (512 + tid) * 4
                v0 = (xr[o0], xr[o0 + 1], xr[o0 + 2], xr[o0 + 3])
                v1 = (xr[o1], xr[o1 + 1], xr[o1 + 2], xr[o1 + 3])
            else:
                assert qg_rows is not None
                head = tid >> 5
                lane = tid & 31
                xr = x_rows[r_src]
                gr = qg_rows[r_src]
                ao0 = head * 256 + lane * 4
                ao1 = head * 256 + (32 + lane) * 4
                go0 = head * 512 + 256 + lane * 4
                go1 = head * 512 + 256 + (32 + lane) * 4
                v0 = tuple(f32_mul(xr[ao0 + j], f32_sig(gr[go0 + j])) for j in range(4))
                v1 = tuple(f32_mul(xr[ao1 + j], f32_sig(gr[go1 + j])) for j in range(4))
            v0_arr.append(v0)
            v1_arr.append(v1)
            for val in v0 + v1:
                av = abs(val)
                if av > row_amax:
                    row_amax = av
        row_amax = f32(row_amax)
        xsc[r_slot] = f32_mul(row_amax, f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0
        inv = f32_div(127.0, row_amax) if row_amax > 0.0 else 0.0
        tot_sum = 0
        for tid in range(512):
            if row_amax > 0.0:
                w0, s0 = u4_pack4_u8_sim(v0_arr[tid], inv)
                w1, s1 = u4_pack4_u8_sim(v1_arr[tid], inv)
                q0[r_slot][tid] = w0
                q1[r_slot][tid] = w1
                tot_sum = (tot_sum + s0 + s1) & U32_MASK
            else:
                q0[r_slot][tid] = 0x80808080
                q1[r_slot][tid] = 0x80808080
                tot_sum = (tot_sum + 8 * 128) & U32_MASK
        xsu[r_slot] = tot_sum

    return xsc, xsu, q0, q1


def _stage_sx_4pass(
    mode: str, pass_id: int, q0: List[List[int]], q1: List[List[int]]
) -> List[int]:
    """Build exact 512-word `sm.sx` for pass `pass_id in 0..3`."""
    sx = [0] * 512
    if mode == "f32":
        for tid in range(512):
            if (tid >> 8) == (pass_id & 1):
                idx = tid & 255
                sx[idx] = q1[0][tid] if pass_id >= 2 else q0[0][tid]
                sx[256 + idx] = q1[1][tid] if pass_id >= 2 else q0[1][tid]
    else:
        for tid in range(512):
            head = tid >> 5
            lane = tid & 31
            if (head >> 2) == pass_id:
                hloc = head & 3
                sx[hloc * 64 + lane] = q0[0][tid]
                sx[hloc * 64 + 32 + lane] = q1[0][tid]
                sx[256 + hloc * 64 + lane] = q0[1][tid]
                sx[256 + hloc * 64 + 32 + lane] = q1[1][tid]
    return sx


def sim_wo_r2_sk2_reference(
    mode: str,
    wbuf: CheckedWeightBuf,
    w_scales: Sequence[float],
    w_sums: Sequence[int],
    x_rows: List[List[float]],
    qg_rows: Optional[List[List[float]]],
    logical_n_out: int,
    rows: int,
    out_scale: float,
    sample_rows: Sequence[int],
) -> Dict[Tuple[int, int], int]:
    """Reference 32x512T Split-K=2 4-pass kernel (exact old geometry) returning `{(r, row): f32_bits}`."""
    xsc, xsu, q0, q1 = quantize_4096_rows(mode, x_rows, qg_rows, rows)
    sx_passes = [_stage_sx_4pass(mode, p, q0, q1) for p in range(4)]
    out: Dict[Tuple[int, int], int] = {}

    for row in sample_rows:
        if row >= logical_n_out:
            continue
        b64 = row >> 6
        col = row & 63
        tot0 = 0
        tot1 = 0
        for half in range(2):
            for k4 in range(4):
                l256 = col * 4 + k4
                wp_base = b64 * 32 * 256 + l256
                acc0 = 0
                acc1 = 0
                for p in range(4):
                    sx = sx_passes[p]
                    wp_p = wp_base + (p * 8 + half * 4) * 256
                    for kt in range(4):
                        w = wbuf.load(wp_p + kt * 256)
                        ko = (half * 4 + kt) * 32 + k4
                        for wi, off in ((w[0], 0), (w[1], 8), (w[2], 16), (w[3], 24)):
                            lo = wi & 0x0F0F0F0F
                            hi = (wi >> 4) & 0x0F0F0F0F
                            acc0 = dp4a_u8(lo, sx[ko + off], acc0)
                            acc0 = dp4a_u8(hi, sx[ko + off + 4], acc0)
                            acc1 = dp4a_u8(lo, sx[256 + ko + off], acc1)
                            acc1 = dp4a_u8(hi, sx[256 + ko + off + 4], acc1)
                tot0 = (tot0 + acc0) & U32_MASK
                tot1 = (tot1 + acc1) & U32_MASK
        ws = f32_mul(w_scales[row], out_scale)
        wsu7 = (w_sums[row] << 7) & U32_MASK
        sd0 = i32_from_u32(tot0 - wsu7 - ((xsu[0] << 3) & U32_MASK) + (4096 << 10))
        out[(0, row)] = f32_bits(f32_mul(f32(float(sd0)), f32_mul(ws, xsc[0])))
        if 1 < rows:
            sd1 = i32_from_u32(tot1 - wsu7 - ((xsu[1] << 3) & U32_MASK) + (4096 << 10))
            out[(1, row)] = f32_bits(f32_mul(f32(float(sd1)), f32_mul(ws, xsc[1])))
    return out


def sim_wo_r2_sk4_target(
    mode: str,
    wbuf: CheckedWeightBuf,
    w_scales: Sequence[float],
    w_sums: Sequence[int],
    x_rows: List[List[float]],
    qg_rows: Optional[List[List[float]]],
    logical_n_out: int,
    rows: int,
    out_scale: float,
    sample_rows: Sequence[int],
    *,
    bug_sub_no_128: bool = False,
    bug_ksub_half4: bool = False,
    bug_no_tail_guard: bool = False,
    bug_drop_sp64: bool = False,
) -> Dict[Tuple[int, int], int]:
    """Exact 64x512T Split-K=4 4-pass kernel simulation (with injectable failure-mode witnesses)."""
    xsc, xsu, q0, q1 = quantize_4096_rows(mode, x_rows, qg_rows, rows)
    sx_passes = [_stage_sx_4pass(mode, p, q0, q1) for p in range(4)]
    out: Dict[Tuple[int, int], int] = {}

    # Group sampled rows by CTA `b32 = row >> 5` so we exercise exact CTA geometry (incl. out-of-bounds col guards)
    by_cta: Dict[int, List[int]] = {}
    for row in sample_rows:
        by_cta.setdefault(row >> 5, []).append(row & 31)

    for b32, cols in by_cta.items():
        b64 = b32 >> 1
        sub = b32 & 1
        for col in cols:
            sp0 = [0] * 3
            sp1 = [0] * 3
            acc0_k0 = 0
            acc1_k0 = 0
            for k_sub in range(4):
                shfl0 = 0
                shfl1 = 0
                for k4 in range(4):
                    l128 = col * 4 + k4
                    lane256 = (sub + l128) if bug_sub_no_128 else (sub * 128 + l128)
                    wp_base = b64 * 32 * 256 + lane256
                    w_cur = wbuf.load(wp_base + (k_sub * 2) * 256)
                    acc0 = 0
                    acc1 = 0
                    for p in range(4):
                        sx = sx_passes[p]
                        wp_p = wp_base + (p * 8 + k_sub * 2) * 256
                        for kt in range(2):
                            if kt + 1 < 2:
                                w_nxt = wbuf.load(wp_p + (kt + 1) * 256)
                            elif bug_no_tail_guard or (p + 1 < 4):
                                w_nxt = wbuf.load(wp_base + ((p + 1) * 8 + k_sub * 2) * 256)
                            else:
                                w_nxt = (0, 0, 0, 0)
                            ko = ((k_sub * 4 + kt) * 32 + k4) if bug_ksub_half4 else ((k_sub * 2 + kt) * 32 + k4)
                            for wi, off in ((w_cur[0], 0), (w_cur[1], 8), (w_cur[2], 16), (w_cur[3], 24)):
                                lo = wi & 0x0F0F0F0F
                                hi = (wi >> 4) & 0x0F0F0F0F
                                if ko + off + 4 >= 256 or 256 + ko + off + 4 >= 512:
                                    raise IndexError(f"sm.sx OOB access ko={ko} off={off}")
                                acc0 = dp4a_u8(lo, sx[ko + off], acc0)
                                acc0 = dp4a_u8(hi, sx[ko + off + 4], acc0)
                                acc1 = dp4a_u8(lo, sx[256 + ko + off], acc1)
                                acc1 = dp4a_u8(hi, sx[256 + ko + off + 4], acc1)
                            w_cur = w_nxt
                    shfl0 = (shfl0 + acc0) & U32_MASK
                    shfl1 = (shfl1 + acc1) & U32_MASK
                if k_sub > 0:
                    sp0[k_sub - 1] = shfl0
                    sp1[k_sub - 1] = shfl1
                else:
                    acc0_k0 = shfl0
                    acc1_k0 = shfl1

            row = b32 * 32 + col
            if row < logical_n_out:
                ws = f32_mul(w_scales[row], out_scale)
                wsu7 = (w_sums[row] << 7) & U32_MASK
                if bug_drop_sp64:
                    tot0 = (acc0_k0 + sp0[0] + sp0[1]) & U32_MASK
                    tot1 = (acc1_k0 + sp1[0] + sp1[1]) & U32_MASK
                else:
                    tot0 = (acc0_k0 + sp0[0] + sp0[1] + sp0[2]) & U32_MASK
                    tot1 = (acc1_k0 + sp1[0] + sp1[1] + sp1[2]) & U32_MASK
                sd0 = i32_from_u32(tot0 - wsu7 - ((xsu[0] << 3) & U32_MASK) + (4096 << 10))
                out[(0, row)] = f32_bits(f32_mul(f32(float(sd0)), f32_mul(ws, xsc[0])))
                if 1 < rows:
                    sd1 = i32_from_u32(tot1 - wsu7 - ((xsu[1] << 3) & U32_MASK) + (4096 << 10))
                    out[(1, row)] = f32_bits(f32_mul(f32(float(sd1)), f32_mul(ws, xsc[1])))
            else:
                # Explicitly ensure no write occurs for row >= logical_n_out
                if (0, row) in out or (1, row) in out:
                    raise OOBWriteError(f"Write beyond logical_n_out={logical_n_out} at row={row}")
    return out


def sim_sti_pack_unpack(
    dst_pack: int,
    tok_pack: int,
    cnt: int,
    eid: int,
    *,
    bug_sign_extend_u64: bool = False,
    bug_drop_hi32: bool = False,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Simulate storing 64-bit `dst_pack`/`tok_pack` into signed `int32_t s_ti[0..5]` and reading back
    both via (a) reconstructed `uint64_t` and (b) direct per-word `s_ti[base + (off >> 2)]`."""
    s_ti = [
        i32_from_u32(eid),
        i32_from_u32(cnt),
        i32_from_u32(dst_pack & U32_MASK),
        0 if bug_drop_hi32 else i32_from_u32((dst_pack >> 32) & U32_MASK),
        i32_from_u32(tok_pack & U32_MASK),
        0 if bug_drop_hi32 else i32_from_u32((tok_pack >> 32) & U32_MASK),
    ]

    def signed_to_u64_bug(v_i32: int) -> int:
        # C++ `uint64_t(int32_t_val)` sign-extends bit 31 across bits 32..63!
        return (v_i32 & U64_MASK)

    def unsigned_to_u64_ok(v_i32: int) -> int:
        # C++ `uint64_t(uint32_t(int32_t_val))` zero-extends!
        return v_i32 & U32_MASK

    conv = signed_to_u64_bug if bug_sign_extend_u64 else unsigned_to_u64_ok

    # Mode A: Reconstruct 64-bit packs and extract per chunk `off = 0, 2, 4, 6`
    rec_dst = (conv(s_ti[2]) | (conv(s_ti[3]) << 32)) & U64_MASK
    rec_tok = (conv(s_ti[4]) | (conv(s_ti[5]) << 32)) & U64_MASK
    seq_a: List[Tuple[int, int]] = []
    for off in range(0, s_ti[1], 2):
        m_sub = min(2, s_ti[1] - off)
        d_sub = (rec_dst >> (off * 8)) & 0xFFFF
        t_sub = (rec_tok >> (off * 8)) & 0xFFFF
        seq_a.append((d_sub & 0xFF, t_sub & 0xFF))
        if m_sub >= 2:
            seq_a.append(((d_sub >> 8) & 0xFF, (t_sub >> 8) & 0xFF))

    # Mode B: Direct 32-bit word selection `s_ti[2 + (off >> 2)]` (zero 64-bit VGPR pair)
    seq_b: List[Tuple[int, int]] = []
    for off in range(0, s_ti[1], 2):
        m_sub = min(2, s_ti[1] - off)
        w_idx = off >> 2
        shift = (off & 3) * 8
        d_w = s_ti[2 + w_idx] & U32_MASK
        t_w = s_ti[4 + w_idx] & U32_MASK
        d_sub = (d_w >> shift) & 0xFFFF
        t_sub = (t_w >> shift) & 0xFFFF
        seq_b.append((d_sub & 0xFF, t_sub & 0xFF))
        if m_sub >= 2:
            seq_b.append(((d_sub >> 8) & 0xFF, (t_sub >> 8) & 0xFF))

    return seq_a, seq_b


# =============================================================================
# Part 4: Heterogeneous Legal Goldens & 30 Single-Point Mutants (R6 Meta-QA)
# =============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                const float* __restrict__ w_scales,
                                                const uint32_t* __restrict__ w_sums,
                                                const float* __restrict__ x,
                                                float* __restrict__ y,
                                                int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r_src) * 4096u);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[512 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(v0, inv, lsum);
            oq1 = u4_pack4_u8(v1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off], a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            a1 = __dp4a(lo, xp[256 + off], a1);
            a1 = __dp4a(hi, xp[256 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((tid >> 8) == (pass & 1)) {
            const int idx = tid & 255;
            sm.sx[idx] = (pass >= 2) ? q01 : q00;
            sm.sx[256 + idx] = (pass >= 2) ? q11 : q10;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[size_t(kt + 1) * 256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            dp_u4_r2(w_cur, sm.sx + ko, acc0, acc1);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int slot = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[slot] = acc0;
        sm.sp.sp1[slot] = acc1;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const float* __restrict__ att,
                                                   const float* __restrict__ qg,
                                                   float* __restrict__ y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    const int lane256 = sub * 128 + l128;

    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
        } sp;
    } sm;

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q00 = 0x80808080u, q01 = 0x80808080u;
    uint32_t q10 = 0x80808080u, q11 = 0x80808080u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1) {
        const int r_src = (r_slot < rows) ? r_slot : 0;
        const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r_src) * 4096u + size_t(head) * 256u);
        const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r_src) * 8192u + size_t(head) * 512u + 256u);
        const float4 av0 = a4[lane], av1 = a4[32 + lane];
        const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
        const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
        const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
        float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        const float row_amax = u4_block_max_512_shfl(am, sm.s_wmax);
        __syncthreads();
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            oq0 = u4_pack4_u8(y0, inv, lsum);
            oq1 = u4_pack4_u8(y1, inv, lsum);
        } else {
            oq0 = 0x80808080u;
            oq1 = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = u4_block_sum_512_shfl(lsum, sm.s_wsum);
        __syncthreads();
    };
    quant_row(0, xsc0, xsu0, q00, q01);
    quant_row(1, xsc1, xsu1, q10, q11);

    auto dp_u4_r2 = [](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1) {
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0 = __dp4a(lo, xp[off], a0);
            a0 = __dp4a(hi, xp[off + 4], a0);
            a1 = __dp4a(lo, xp[256 + off], a1);
            a1 = __dp4a(hi, xp[256 + off + 4], a1);
        };
        step_w(w.x, 0);
        step_w(w.y, 8);
        step_w(w.z, 16);
        step_w(w.w, 24);
    };

    const uint4* wp_base = w_u4 + size_t(b64) * 32u * 256u + size_t(lane256);
    unsigned int acc0 = 0u, acc1 = 0u;
    uint4 w_cur = wp_base[size_t(k_sub * 2) * 256u];

#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 2) == pass) {
            const int hloc = head & 3;
            sm.sx[0 * 256 + hloc * 64 + lane] = q00;
            sm.sx[0 * 256 + hloc * 64 + 32 + lane] = q01;
            sm.sx[1 * 256 + hloc * 64 + lane] = q10;
            sm.sx[1 * 256 + hloc * 64 + 32 + lane] = q11;
        }
        __syncthreads();
        const uint4* wp_p = wp_base + size_t(pass * 8 + k_sub * 2) * 256u;
#pragma unroll 1
        for (int kt = 0; kt < 2; ++kt) {
            uint4 w_nxt{};
            if (kt + 1 < 2) w_nxt = wp_p[size_t(kt + 1) * 256u];
            else if (pass + 1 < 4) w_nxt = wp_base[size_t((pass + 1) * 8 + k_sub * 2) * 256u];
            const int ko = (k_sub * 2 + kt) * 32 + k4;
            dp_u4_r2(w_cur, sm.sx + ko, acc0, acc1);
            w_cur = w_nxt;
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __syncthreads();
    if (k_sub > 0 && k4 == 0) {
        const int slot = (k_sub - 1) * 32 + (l128 >> 2);
        sm.sp.sp0[slot] = acc0;
        sm.sp.sp1[slot] = acc1;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        const int col = l128 >> 2;
        const int row = b32 * 32 + col;
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t tot0 = acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col];
            y[row] = float(int32_t(tot0 - wsu7 - (xsu0 << 3) + (4096u << 10))) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t tot1 = acc1 + sm.sp.sp1[col] + sm.sp.sp1[32 + col] + sm.sp.sp1[64 + col];
                y[size_t(logical_n_out) + size_t(row)] =
                    float(int32_t(tot1 - wsu7 - (xsu1 << 3) + (4096u << 10))) * (ws * xsc1);
            }
        }
    }
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, const void* xq,
                          float* y, int rows, void* stream, float out_scale) {
    const int n_pad = w.n_out_padded;
    if (rows >= 1 && rows <= 4 && !xq && x && w.n_in == 4096 && n_pad >= 1024) {
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(w_u4, w_sc, w_su, x, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        }
        return true;
    }
    return false;
}

bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale) {
    const int n_pad = w.n_out_padded;
    if (rows <= 4) {
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(w_u4, w_sc, w_su, att, qg, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
        }
        return true;
    }
    return false;
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                    const int32_t* __restrict__ d_ids,
                                                    const uint32_t* __restrict__ x_u32,
                                                    const float* __restrict__ x_scales,
                                                    const uint32_t* __restrict__ x_sums,
                                                    float* __restrict__ h_buf,
                                                    size_t gate_off, size_t up_off,
                                                    size_t gu_scales_off, size_t gu_wsums_off,
                                                    int n, int rr, float clamp_limit,
                                                    const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                    const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                    float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 4 || R == 8);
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
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
        tok_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        if (eid < 0) return;
        for (int idx = 0; idx < tok * 8; ++idx) {
            if (s_ti[idx] == eid) return;
        }
        cnt = 1;
        dst_pack = uint64_t(a);
        tok_pack = uint64_t(tok);
    }

    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
    const int half0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k4_0 = lt0 & 3;
    const size_t w_base = size_t(b32 >> 1) * 16u * 256u + size_t((b32 & 1) * 128 + lt0) + size_t(half0 * 4) * 256u;
    const uint4* const wgp = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* const wup = reinterpret_cast<const uint4*>(u_ptr0) + w_base;
    const int ko_base = half0 * 128 + k4_0;

    __syncthreads();
    if (tid == 0) {
        s_ti[0] = eid;
        s_ti[1] = cnt;
        s_ti[2] = int32_t(uint32_t(dst_pack & 0xFFFFFFFFULL));
        s_ti[3] = int32_t(uint32_t(dst_pack >> 32));
        s_ti[4] = int32_t(uint32_t(tok_pack & 0xFFFFFFFFULL));
        s_ti[5] = int32_t(uint32_t(tok_pack >> 32));
    }
    __syncthreads();

#pragma unroll 1
    for (int off = 0; off < cnt; off += kSubR) {
        const int m_sub = min(kSubR, s_ti[1] - off);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = (uint32_t(s_ti[2 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;
        const uint32_t t_sub = (uint32_t(s_ti[4 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;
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
        const int half = tid >> 7;
        const int lt = tid & 127;
        const int k4 = lt & 3;
        __syncthreads();
        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            sm.sp.sp_g[col] = ag0; sm.sp.sp_u[col] = au0;
            if (has1) { sm.sp.sp_g[32 + col] = ag1; sm.sp.sp_u[32 + col] = au1; }
        }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            int ep_eid = s_ti[0];
            int ep_a = int(blockIdx.y);
            asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");
            const bool ep_is_sh = HAS_SHARED && (ep_a == rr);
            const uint8_t* ep_base = ep_is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
            const uint8_t* g_ptr = ep_is_sh ? sh_gate_base : (ep_base + gate_off);
            const uint8_t* u_ptr = ep_is_sh ? sh_up_base : (ep_base + up_off);
            (void)g_ptr; (void)u_ptr;
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                                const int32_t* __restrict__ d_ids,
                                                                const float* __restrict__ h_buf,
                                                                float* __restrict__ d_buf,
                                                                size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                                int n_embd, int n, int rr,
                                                                const uint8_t* __restrict__ sh_down_base,
                                                                size_t sh_d_sc_off, size_t sh_d_su_off,
                                                                const float* __restrict__ sh_h_buf,
                                                                float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 4 || R == 8);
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
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
    } else {
        eid = s_ti[a];
        if (eid < 0) return;
        cnt = 1;
        dst_pack = uint64_t(a);
    }

    const uint8_t* d_ptr0 = is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const uint4* const wp0 = reinterpret_cast<const uint4*>(d_ptr0) + size_t(b64_0) * 4u * 256u + size_t(tid);
    const uint4* const wp1 = wp0 + 4u * 256u;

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
        const int m_sub = min(kSubR, s_ti[1] - off);
        const bool has1 = (m_sub >= 2);
        const uint32_t d_sub = (uint32_t(s_ti[2 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;
        float hsc = 0.0f;
        uint32_t hsu = 0u;
        u4_quant_h512_256t(h_buf + size_t(d_sub & 0xFFu) * 512u, sh, s_wmax, s_wsum, tid, hsc, hsu);
        if (tid == 0) { s_hsc[0] = hsc; s_hsu[0] = hsu; }
        if (has1) {
            u4_quant_h512_256t(h_buf + size_t((d_sub >> 8) & 0xFFu) * 512u, sh + 128, s_wmax, s_wsum, tid, hsc, hsu);
            if (tid == 0) { s_hsc[1] = hsc; s_hsu[1] = hsu; }
        }
        __syncthreads();
        unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
        uint4 w0 = wp0[0], w1 = wp1[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int ko = kt * 32 + k4;
            if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];
            if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];
            (void)ko;
        }
        if (k4 == 0) {
            int ep_eid = s_ti[0];
            int ep_a = int(blockIdx.y);
            asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");
            const bool ep_is_sh = HAS_SHARED && (ep_a == rr);
            const uint8_t* d_ptr = ep_is_sh ? sh_down_base
                                            : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);
            (void)d_ptr;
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
static inline void imma_launch_moe_dedup_subr2_compute(cudaStream_t st) {
    imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, y_gu), 256, 0, st>>>();
    imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, true><<<dim3(16, y_dn), 256, 0, st>>>();
}

template <int R>
static inline void imma_launch_moe_dedup_rN(cudaStream_t st) {
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>();
    }
    if constexpr (R >= 4) {
        if (imma_musa_moe_dedup_subr2_enabled()) {
            imma_launch_moe_dedup_subr2_compute<R>(st);
            return;
        }
    }
    imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false><<<dim3(16, y_gu), 256, 0, st>>>();
    imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true><<<dim3(16, y_dn), 256, 0, st>>>();
}

#endif
"""


def build_golden_style_b() -> str:
    """Heterogeneous legal Style B: alternative shift/div syntax, post-kt WAR barrier,
    `uint64_t(uint32_t(s_ti[...]))` 64-bit reconstruction, `!v || v[0] != '0'` toggle,
    and `for (int off = 0; off < s_ti[1]; off += 2)`."""
    s = GOLDEN_STYLE_A
    s = s.replace("const int b64 = b32 >> 1;", "const int b64 = b32 / 2;")
    s = s.replace("const int k_sub = tid >> 7;", "const int k_sub = tid / 128;")
    s = s.replace("const int lane256 = sub * 128 + l128;", "const int lane256 = (sub << 7) | l128;")
    s = s.replace("if ((tid >> 8) == (pass & 1)) {", "if ((k_sub >> 1) == (pass & 1)) {")
    # Move inter-pass WAR sync to end of pass loop
    s = s.replace("        if (pass > 0) __syncthreads();\n", "")
    s = s.replace(
        "            w_cur = w_nxt;\n        }\n    }",
        "            w_cur = w_nxt;\n        }\n        if (pass < 3) __syncthreads();\n    }",
    )
    # Alternative default-ON toggle syntax
    s = s.replace("return !(v && v[0] == '0');", "return !v || v[0] != '0';")
    # Alternative 64-bit unsigned-safe reconstruction in GU & Down
    s = s.replace(
        "for (int off = 0; off < cnt; off += kSubR) {",
        "for (int off = 0; off < s_ti[1]; off += 2) {",
    )
    s = s.replace(
        "if (off + kSubR < cnt) __syncthreads();",
        "if (off + 2 < s_ti[1]) __syncthreads();",
    )
    s = s.replace(
        "const uint32_t d_sub = (uint32_t(s_ti[2 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;\n"
        "        const uint32_t t_sub = (uint32_t(s_ti[4 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;",
        "const uint64_t dp_u64 = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);\n"
        "        const uint64_t tp_u64 = uint64_t(uint32_t(s_ti[4])) | (uint64_t(uint32_t(s_ti[5])) << 32);\n"
        "        const uint32_t d_sub = uint32_t((dp_u64 >> (off * 8)) & 0xFFFFu);\n"
        "        const uint32_t t_sub = uint32_t((tp_u64 >> (off * 8)) & 0xFFFFu);",
    )
    s = s.replace(
        "const uint32_t d_sub = (uint32_t(s_ti[2 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;",
        "const uint64_t dp_u64 = uint64_t(uint32_t(s_ti[2])) | (uint64_t(uint32_t(s_ti[3])) << 32);\n"
        "        const uint32_t d_sub = uint32_t((dp_u64 >> (off * 8)) & 0xFFFFu);",
    )
    return s


def _replace_in_fn(src: str, fn_name: str, old: str, new: str) -> str:
    clean = strip_comments_preserve_strings(src)
    fn = extract_function(clean, fn_name)
    assert fn is not None, f"Mutant target `{fn_name}` missing"
    seg = src[fn.start_pos : fn.end_pos]
    assert old in seg, f"Pattern {old!r} not found in `{fn_name}`"
    return src[: fn.start_pos] + seg.replace(old, new, 1) + src[fn.end_pos :]


def build_mutants() -> List[Tuple[str, str, str]]:
    """Return 30 targeted single-point adversarial mutants: `(id, expected_err_substr, mutated_src)`."""
    G = GOLDEN_STYLE_A
    F32 = "imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel"
    MS = "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel"
    GU = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
    DN = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"

    return [
        # ---- R1: wo r2 64x512T Split-K=4 (12 mutants) ----
        ("M01_f32_r2_still_sk2", "R1_F32_NO_KT2_LOOP", _replace_in_fn(G, F32, "for (int kt = 0; kt < 2; ++kt)", "for (int kt = 0; kt < 4; ++kt)")),
        ("M02_mulsig_r2_still_sk2", "R1_MULSIG_NO_KT2_LOOP", _replace_in_fn(G, MS, "for (int kt = 0; kt < 2; ++kt)", "for (int kt = 0; kt < 4; ++kt)")),
        ("M03_f32_r2_smem_1024", "R1_F32_SMEM_OVER_2048", _replace_in_fn(G, F32, "uint32_t sx[512];", "uint32_t sx[1024];")),
        (
            "M04_f32_r2_8vgpr_mask_hoard",
            "R1_F32_8VGPR_MASK_HOARDING",
            _replace_in_fn(
                G,
                F32,
                "dp_u4_r2(w_cur, sm.sx + ko, acc0, acc1);",
                "const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;\n"
                "            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;\n"
                "            dp_u4_r2(w_cur, sm.sx + ko, acc0, acc1); (void)l0;(void)h0;(void)l1;(void)h1;",
            ),
        ),
        (
            "M05_mulsig_r2_dual_xp_ptrs",
            "R1_MULSIG_DUAL_SMEM_PTR",
            _replace_in_fn(
                G,
                MS,
                "dp_u4_r2(w_cur, sm.sx + ko, acc0, acc1);",
                "const uint32_t* xp0 = sm.sx + ko; const uint32_t* xp1 = sm.sx + 256 + ko;\n"
                "            dp_u4_r2(w_cur, xp0, acc0, acc1); (void)xp1;",
            ),
        ),
        ("M06_f32_r2_missing_pass_war", "R1_F32_MISSING_INTER_PASS_WAR_SYNC", _replace_in_fn(G, F32, "if (pass > 0) __syncthreads();", "")),
        (
            "M07_mulsig_r2_missing_tail_guard",
            "R1_MULSIG_PREFETCH_OR_TAIL_GUARD",
            _replace_in_fn(G, MS, "else if (pass + 1 < 4) w_nxt =", "else w_nxt ="),
        ),
        (
            "M08_f32_r2_drop_sp64",
            "R1_F32_4WAY_MERGE_SP0",
            _replace_in_fn(G, F32, "acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col] + sm.sp.sp0[64 + col]", "acc0 + sm.sp.sp0[col] + sm.sp.sp0[32 + col]"),
        ),
        ("M09_mulsig_r2_wrong_row_b64", "R1_MULSIG_ROW_EXPR", _replace_in_fn(G, MS, "const int row = b32 * 32 + col;", "const int row = b64 * 64 + col;")),
        (
            "M10_f32_r2_reloads_x_in_pass",
            "R1_F32_RELOADS_GLOBAL_X",
            _replace_in_fn(G, F32, "sm.sx[idx] = (pass >= 2) ? q01 : q00;", "sm.sx[idx] = uint32_t(x4[tid].x);"),
        ),
        (
            "M11_mulsig_r2_shfl_down",
            "R1_MULSIG_SHFL_DOWN",
            _replace_in_fn(G, MS, "__shfl_xor_sync(0xffffffffu, acc0, 1)", "__shfl_down_sync(0xffffffffu, acc0, 1)"),
        ),
        (
            "M12_f32_r2_atomic_or_lmem",
            "R1_F32_LMEM",
            _replace_in_fn(G, F32, "unsigned int acc0 = 0u, acc1 = 0u;", "unsigned int acc0 = 0u, acc1 = 0u; float tmp_arr[4];"),
        ),
        # ---- R2: Launch Grids & r4 Anti-OOB (4 mutants) ----
        (
            "M13_dense_r2_still_div64",
            "R2_F32_R2_GRID_NOT_DIV32",
            _replace_in_fn(G, "imma_u4_dense_decode", "r2_kernel<<<n_pad / 32, 512", "r2_kernel<<<n_pad / 64, 512"),
        ),
        (
            "M14_mulsig_r2_still_div64",
            "R2_MULSIG_R2_GRID_NOT_DIV32",
            _replace_in_fn(G, "imma_u4_dense_decode_mulsig", "r2_kernel<<<n_pad / 32, 512", "r2_kernel<<<n_pad / 64, 512"),
        ),
        (
            "M15_dense_r4_oob_div32",
            "R2_F32_R4_GRID_NOT_DIV64",
            _replace_in_fn(G, "imma_u4_dense_decode", "r4_kernel<<<n_pad / 64, 512", "r4_kernel<<<n_pad / 32, 512"),
        ),
        (
            "M16_mulsig_r4_oob_div32",
            "R2_MULSIG_R4_GRID_NOT_DIV64",
            _replace_in_fn(G, "imma_u4_dense_decode_mulsig", "r4_kernel<<<n_pad / 64, 512", "r4_kernel<<<n_pad / 32, 512"),
        ),
        # ---- R3: SUBR2 Default-ON & 0-Pollution Dispatch (4 mutants) ----
        (
            "M17_subr2_still_default_off",
            "R3_TOGGLE_SEMANTICS_UNSET",
            _replace_in_fn(G, "imma_musa_moe_dedup_subr2_enabled", "return !(v && v[0] == '0');", "return v && v[0] == '1';"),
        ),
        (
            "M18_subr2_cannot_disable_0",
            "R3_TOGGLE_SEMANTICS_ZERO",
            _replace_in_fn(G, "imma_musa_moe_dedup_subr2_enabled", "return !(v && v[0] == '0');", "return true;"),
        ),
        (
            "M19_subr2_pollutes_dedup_rN",
            "R3_DEDUP_RN_POLLUTED",
            _replace_in_fn(
                G,
                "imma_launch_moe_dedup_rN",
                "imma_launch_moe_dedup_subr2_compute<R>(st);",
                "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, true><<<dim3(16, y_gu), 256, 0, st>>>();",
            ),
        ),
        (
            "M20_subr2_drops_ksubr4_fallback",
            "R3_LEGACY_GU_FALLBACK_REMOVED",
            _replace_in_fn(
                G,
                "imma_launch_moe_dedup_rN",
                "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false><<<dim3(16, y_gu), 256, 0, st>>>();",
                "",
            ),
        ),
        # ---- R4: SUBR2 GU & Down Parking + Epilogue LICM Barrier (10 mutants) ----
        (
            "M21_gu_missing_park_war_sync",
            "R4_SUBR2_GU_MISSING_PARK_WAR_SYNC",
            _replace_in_fn(G, GU, "    __syncthreads();\n    if (tid == 0) {", "    if (tid == 0) {"),
        ),
        (
            "M22_gu_missing_park_raw_sync",
            "R4_SUBR2_GU_MISSING_PARK_RAW_SYNC",
            _replace_in_fn(G, GU, "        s_ti[5] = int32_t(uint32_t(tok_pack >> 32));\n    }\n    __syncthreads();", "        s_ti[5] = int32_t(uint32_t(tok_pack >> 32));\n    }"),
        ),
        (
            "M23_gu_drops_hi32_pack",
            "R4_SUBR2_GU_PARK_MISSING_DST_HI32",
            _replace_in_fn(G, GU, "s_ti[3] = int32_t(uint32_t(dst_pack >> 32));", "s_ti[3] = 0;"),
        ),
        (
            "M24_gu_sign_extend_u64",
            "R4_SUBR2_GU_SIGN_EXTEND_U64",
            _replace_in_fn(
                G,
                GU,
                "const uint32_t d_sub = (uint32_t(s_ti[2 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;",
                "const uint32_t d_sub = uint32_t(((uint64_t(s_ti[2]) | (uint64_t(s_ti[3]) << 32)) >> (off * 8)) & 0xFFFFu);",
            ),
        ),
        (
            "M25_gu_epilogue_uses_outer_eid",
            "R4_SUBR2_GU_EP_USES_OUTER_EID",
            _replace_in_fn(G, GU, "d_slots_layer[ep_eid]", "d_slots_layer[eid]"),
        ),
        (
            "M26_gu_epilogue_missing_licm_asm",
            "R4_SUBR2_GU_EP_MISSING_LICM_ASM",
            _replace_in_fn(G, GU, 'asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");', ""),
        ),
        (
            "M27_down_missing_park_war_sync",
            "R4_SUBR2_DOWN_MISSING_PARK_WAR_SYNC",
            _replace_in_fn(G, DN, "    __syncthreads();\n    if (tid == 0) {", "    if (tid == 0) {"),
        ),
        (
            "M28_down_missing_park_raw_sync",
            "R4_SUBR2_DOWN_MISSING_PARK_RAW_SYNC",
            _replace_in_fn(G, DN, "        s_ti[3] = int32_t(uint32_t(dst_pack >> 32));\n    }\n    __syncthreads();", "        s_ti[3] = int32_t(uint32_t(dst_pack >> 32));\n    }"),
        ),
        (
            "M29_down_epilogue_asm_too_late",
            "R4_SUBR2_DOWN_EP_LICM_ASM_TOO_LATE",
            _replace_in_fn(
                G,
                DN,
                '            asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");\n'
                '            const bool ep_is_sh = HAS_SHARED && (ep_a == rr);\n'
                '            const uint8_t* d_ptr = ep_is_sh ? sh_down_base\n'
                '                                            : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);',
                '            const bool ep_is_sh = HAS_SHARED && (ep_a == rr);\n'
                '            const uint8_t* d_ptr = ep_is_sh ? sh_down_base\n'
                '                                            : (static_cast<const uint8_t*>(d_slots_layer[ep_eid]) + down_off);\n'
                '            asm volatile("" : "+r"(ep_eid), "+r"(ep_a) :: "memory");',
            ),
        ),
        (
            "M30_down_union_wmax_wsum",
            "R4_SUBR2_DOWN_WMAX_WSUM_UNION",
            _replace_in_fn(
                G,
                DN,
                "__shared__ float s_wmax[8];\n    __shared__ uint32_t s_wsum[8];",
                "__shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;",
            ),
        ),
        (
            "M31_down_mutates_outer_wp1",
            "R4_SUBR2_DOWN_MUTATES_OUTER_WP",
            _replace_in_fn(
                G,
                DN,
                "if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];",
                "if (kt + 1 < 4) { wp1 += 256u; w1 = wp1[0]; }",
            ),
        ),
        (
            "M32_gu_signed_rshift_sti",
            "R4_SUBR2_GU_SIGNED_RSHIFT_STI",
            _replace_in_fn(
                G,
                GU,
                "const uint32_t d_sub = (uint32_t(s_ti[2 + (off >> 2)]) >> ((off & 3) * 8)) & 0xFFFFu;",
                "const uint32_t d_sub = (s_ti[2 + (off >> 2)] >> ((off & 3) * 8)) & 0xFFFFu;",
            ),
        ),
    ]


# =============================================================================
# Part 5: Unittest Suite (R5 CCT Oracles + Witnesses, R6 Meta-QA & Live Audit)
# =============================================================================


class TestWaveM10PAdversarialQA(unittest.TestCase):
    # ---- R5A: Algorithm G CCT 0-ULP Behavioral Oracle for P1 (14 rows) ----
    def test_r5a_p1_wo_r2_sk4_cct_0ulp_oracle(self) -> None:
        # Compact table-driven CCT covering mode x rows x (logical_n_out, n_pad) x pathology x out_scale
        cct_rows = [
            # (id, mode, rows, logical_n_out, n_pad, pathology, out_scale, seed)
            ("P1_01", "f32",    2, 2048, 2048, "normal_mixed",         1.0,    101),
            ("P1_02", "mulsig", 2, 2048, 2048, "normal_mixed",         1.0,    102),
            ("P1_03", "f32",    1, 2048, 2048, "normal_mixed",         0.375,  103),
            ("P1_04", "mulsig", 1, 2048, 2048, "normal_mixed",        -0.125,  104),
            ("P1_05", "f32",    2, 2016, 2048, "all_zero_row0",        1.0,    105),
            ("P1_06", "mulsig", 2, 2016, 2048, "all_zero_row1",        0.5,    106),
            ("P1_07", "f32",    2, 1024, 1024, "single_tiny_nonzero",  1.0,    107),
            ("P1_08", "mulsig", 2, 1024, 1024, "single_tiny_nonzero",  1.0,    108),
            ("P1_09", "f32",    2, 1055, 1088, "saturated_large",      0.25,   109),
            ("P1_10", "mulsig", 2, 1055, 1088, "saturated_large",     -0.25,   110),
            ("P1_11", "mulsig", 2, 2048, 2048, "neg_extreme_gate",     1.0,    111),
            ("P1_12", "mulsig", 2, 1055, 1088, "head_alternating_16h", 1.0,    112),
            ("P1_13", "f32",    1, 1055, 1088, "head_alternating_16h", 1.0,    113),
            ("P1_14", "f32",    2, 1024, 1024, "all_zero_row1",       -0.125,  114),
        ]
        for cid, mode, rows, n_out, n_pad, patho, oscale, seed in cct_rows:
            with self.subTest(case=cid, mode=mode, rows=rows, n_out=n_out, patho=patho):
                rng = random.Random(seed + 777)
                wbuf = CheckedWeightBuf(n_pad, seed)
                w_scales = [f32(rng.uniform(0.01, 0.25)) for _ in range(n_pad)]
                w_sums = [rng.randint(1000, 50000) for _ in range(n_pad)]
                x_rows, qg_rows = make_wo_inputs(mode, patho, rows, seed)

                # Sample rows covering b32=0 (sub=0), b32=1 (sub=1), b32=2 (b64=1), tail CTA & OOB tail
                if cid in ("P1_01", "P1_02"):
                    # Full 64-row coverage of first b64 (both sub=0 & sub=1 CTAs) + tail CTA
                    sample_rows = list(range(64)) + [n_out - 33, n_out - 32, n_out - 1]
                else:
                    sample_rows = sorted(
                        set(
                            [0, 1, 15, 31, 32, 33, 47, 63, 64, 95]
                            + [max(0, n_out - 33), max(0, n_out - 2), n_out - 1]
                            + ([n_out, min(n_pad - 1, n_out + 1)] if n_out < n_pad else [])
                        )
                    )

                ref = sim_wo_r2_sk2_reference(
                    mode, wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, rows, f32(oscale), sample_rows
                )
                got = sim_wo_r2_sk4_target(
                    mode, wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, rows, f32(oscale), sample_rows
                )
                self.assertEqual(got, ref, f"[{cid}] 0-ULP mismatch between SK4 and SK2 reference")
                # Explicitly verify row-1 is absent when rows == 1 and OOB rows absent when n_out < n_pad
                if rows == 1:
                    self.assertFalse(any(r == 1 for r, _ in got), f"[{cid}] leaked row-1 output when rows==1")
                if n_out < n_pad:
                    self.assertFalse(any(row >= n_out for _, row in got), f"[{cid}] wrote beyond logical_n_out={n_out}")

    # ---- R5B: 4 Quantitative Counterexample Witnesses for P1 ----
    def test_r5b_p1_quantitative_witnesses(self) -> None:
        n_out, n_pad = 1024, 1024
        wbuf = CheckedWeightBuf(n_pad, 2026)
        rng = random.Random(2026)
        w_scales = [f32(rng.uniform(0.05, 0.2)) for _ in range(n_pad)]
        w_sums = [rng.randint(2000, 30000) for _ in range(n_pad)]
        x_rows, qg_rows = make_wo_inputs("mulsig", "normal_mixed", 2, 2026)

        # W1: `sub` without *128 passes on b32=0 (sub=0), explodes on b32=1 (sub=1)
        ref_b0 = sim_wo_r2_sk2_reference("mulsig", wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, 2, 1.0, [0, 7])
        bug_b0 = sim_wo_r2_sk4_target("mulsig", wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, 2, 1.0, [0, 7], bug_sub_no_128=True)
        self.assertEqual(bug_b0, ref_b0, "W1 precondition: b32=0 (sub=0) coincides")
        ref_b1 = sim_wo_r2_sk2_reference("mulsig", wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, 2, 1.0, [32, 39])
        bug_b1 = sim_wo_r2_sk4_target("mulsig", wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, 2, 1.0, [32, 39], bug_sub_no_128=True)
        self.assertNotEqual(bug_b1, ref_b1, "W1 must fail on b32=1 (sub=1)")

        # W2: `k_sub * 4 + kt` copy-paste from SK2 triggers sm.sx OOB immediately
        with self.assertRaises(IndexError):
            sim_wo_r2_sk4_target("mulsig", wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, 2, 1.0, [0], bug_ksub_half4=True)

        # W3: Missing `pass + 1 < 4` tail guard triggers OOB weight read on last b64
        with self.assertRaises(OOBReadError):
            sim_wo_r2_sk4_target("mulsig", wbuf, w_scales, w_sums, x_rows, qg_rows, n_out, 2, 1.0, [n_out - 1], bug_no_tail_guard=True)

        # W4: Dropping `sp[64 + col]` (k_sub==3) drops 1/4 of K + zero-point bias, causing massive divergence
        x_hi_act = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(4096)] for _ in range(2)]
        ref_hi = sim_wo_r2_sk2_reference("f32", wbuf, w_scales, w_sums, x_hi_act, None, n_out, 2, 1.0, [0, 32])
        bug_hi = sim_wo_r2_sk4_target("f32", wbuf, w_scales, w_sums, x_hi_act, None, n_out, 2, 1.0, [0, 32], bug_drop_sp64=True)
        self.assertNotEqual(bug_hi, ref_hi, "W4 must fail when 4th Split-K slice is dropped")
        v_ref = struct.unpack("<f", struct.pack("<I", ref_hi[(0, 0)]))[0]
        v_bug = struct.unpack("<f", struct.pack("<I", bug_hi[(0, 0)]))[0]
        self.assertGreater(abs(v_ref - v_bug), 1.0, "W4 quantitative divergence should be massive")

    # ---- R5C: Algorithm G CCT Bit-Exact Oracle for P2 `s_ti` 32-bit Split/Unpack (16 rows) ----
    def test_r5c_p2_sti_pack_unpack_cct_oracle(self) -> None:
        # 16 rows covering R in {4, 8} x cnt in 1..R x HAS_SHARED x bit31_stress
        cct_rows = [
            # (id, R, cnt, has_shared, bit31_stress)
            ("P2_01", 4, 1, False, False),
            ("P2_02", 4, 2, False, False),
            ("P2_03", 4, 3, False, False),
            ("P2_04", 4, 4, False, False),
            ("P2_05", 4, 4, True,  False),
            ("P2_06", 4, 4, False, True),
            ("P2_07", 8, 1, False, False),
            ("P2_08", 8, 2, False, False),
            ("P2_09", 8, 3, False, False),
            ("P2_10", 8, 4, False, False),
            ("P2_11", 8, 5, False, False),
            ("P2_12", 8, 6, False, False),
            ("P2_13", 8, 7, False, False),
            ("P2_14", 8, 8, False, False),
            ("P2_15", 8, 8, True,  False),
            ("P2_16", 8, 8, False, True),
        ]
        for cid, R, cnt, has_sh, bit31 in cct_rows:
            with self.subTest(case=cid, R=R, cnt=cnt, has_sh=has_sh, bit31=bit31):
                if has_sh:
                    dst_pack = 0x0706050403020100
                    tok_pack = 0x0706050403020100
                    expected = [(i, i) for i in range(cnt)]
                    eid = 0
                else:
                    expected = []
                    dst_pack = 0
                    tok_pack = 0
                    for k in range(cnt):
                        tok = k
                        # When bit31_stress is enabled, set bit 7 on byte 3 (k==3) -> bit 31 of low u32 == 1!
                        da = (0x80 | (k * 7 + 3)) if (bit31 and k == 3) else (k * 8 + ((k * 3 + 1) & 7))
                        tk = (0x80 | tok) if (bit31 and k == 3) else tok
                        dst_pack |= (da & 0xFF) << (k * 8)
                        tok_pack |= (tk & 0xFF) << (k * 8)
                        expected.append((da & 0xFF, tk & 0xFF))
                    eid = 173
                seq_a, seq_b = sim_sti_pack_unpack(dst_pack, tok_pack, cnt, eid)
                self.assertEqual(seq_a, expected, f"[{cid}] Mode A 64-bit reconstruct mismatch")
                self.assertEqual(seq_b, expected, f"[{cid}] Mode B direct u32 word unpack mismatch")

    # ---- R5D: 3 Quantitative Counterexample Witnesses for P2 ----
    def test_r5d_p2_quantitative_witnesses(self) -> None:
        # W_P2_1: Signed `int32_t -> uint64_t` bit-31 sign extension hides when byte3 < 0x80, poisons hi32 when byte3 >= 0x80!
        dst_safe = 0x0706050403020100
        tok_safe = 0x0706050403020100
        a_safe, _ = sim_sti_pack_unpack(dst_safe, tok_safe, 8, 12, bug_sign_extend_u64=True)
        self.assertEqual(a_safe, [(i, i) for i in range(8)], "W_P2_1 precondition: bit31==0 hides sign-extend bug")

        dst_bit31 = 0x0706050483020100  # byte 3 = 0x83 -> s_ti[2] < 0 (bit 31 == 1)!
        tok_bit31 = 0x0706050483020100
        a_ok, b_ok = sim_sti_pack_unpack(dst_bit31, tok_bit31, 8, 12, bug_sign_extend_u64=False)
        a_bug, _ = sim_sti_pack_unpack(dst_bit31, tok_bit31, 8, 12, bug_sign_extend_u64=True)
        self.assertEqual(a_ok, b_ok)
        # Signed extension ORs 0xFFFFFFFF into bits 32..63 -> slots 4..7 all become 0xFF!
        self.assertEqual([d for d, _ in a_bug[4:]], [0xFF, 0xFF, 0xFF, 0xFF], "W_P2_1 must poison slots 4..7 to 0xFF")
        self.assertNotEqual(a_bug, a_ok)

        # W_P2_2: Dropping hi32 passes R=4 (cnt=4), zeros out slots 4..7 on R=8 (cnt=8)!
        a_r4_drop, _ = sim_sti_pack_unpack(dst_safe, tok_safe, 4, 12, bug_drop_hi32=True)
        self.assertEqual(a_r4_drop, [(i, i) for i in range(4)], "W_P2_2 precondition: R=4 passes despite dropped hi32")
        a_r8_drop, _ = sim_sti_pack_unpack(dst_safe, tok_safe, 8, 12, bug_drop_hi32=True)
        self.assertEqual([d for d, _ in a_r8_drop[4:]], [0, 0, 0, 0], "W_P2_2 must collapse R=8 slots 4..7 to 0")

        # W_P2_3: Missing WAR __syncthreads() before tid==0 parking corrupts warp 7 dedup scan of s_ti[0..5]
        # Scenario: tok0 has experts [10, 20, 30, 40, 50, 60, 70, 80], tok1 slot 0 has expert 10 (must early-exit)
        # and tok1 slot 1 has expert 12 (unique, must run with cnt=1).
        d_ids = [10, 20, 30, 40, 50, 60, 70, 80, 10, 12, 13, 14, 15, 16, 17, 18]

        def run_dedup(s_ti_snapshot: Sequence[int], a: int, n: int) -> Tuple[bool, int]:
            tok, slot = a >> 3, a & 7
            eid = s_ti_snapshot[a]
            for s in range(slot):
                if s_ti_snapshot[tok * 8 + s] == eid:
                    return True, 1
            for idx in range(tok * 8):
                if s_ti_snapshot[idx] == eid:
                    return False, 0  # duplicate early exit
            cnt = 1
            for tn in range(tok + 1, n):
                for s in range(8):
                    if s_ti_snapshot[tn * 8 + s] == eid:
                        cnt += 1
                        break
            return True, cnt

        # Clean dedup for CTA a=9 (tok1 slot1, eid=12): MUST NOT early-exit!
        clean_run, clean_cnt = run_dedup(d_ids, a=9, n=2)
        self.assertEqual((clean_run, clean_cnt), (True, 1))
        # Racing warp 0 already overwrote s_ti[0]=12 (eid) before warp 7 scanned idx=0..7!
        raced_sti = list(d_ids)
        raced_sti[0] = 12  # parked eid overwrote s_ti[0] without WAR barrier!
        raced_run, raced_cnt = run_dedup(raced_sti, a=9, n=2)
        self.assertEqual((raced_run, raced_cnt), (False, 0), "W_P2_3 must prove missing WAR causes spurious early-exit")

    # ---- R6A: Meta-QA 0% FP on 2 Heterogeneous Legal Goldens ----
    def test_r6a_meta_qa_goldens_zero_fp(self) -> None:
        errs_a = audit_all_m10p(GOLDEN_STYLE_A)
        self.assertEqual(errs_a, [], f"GOLDEN_STYLE_A had false positives:\n" + "\n".join(errs_a))

        golden_b = build_golden_style_b()
        errs_b = audit_all_m10p(golden_b)
        self.assertEqual(errs_b, [], f"GOLDEN_STYLE_B had false positives:\n" + "\n".join(errs_b))

    # ---- R6B: Meta-QA 30/30 Targeted Adversarial Mutant Kill Rate (0% FN) ----
    def test_r6b_meta_qa_mutants_zero_fn(self) -> None:
        mutants = build_mutants()
        self.assertGreaterEqual(len(mutants), 24)
        for mid, exp_substr, msrc in mutants:
            with self.subTest(mutant=mid, expect=exp_substr):
                errs = audit_all_m10p(msrc)
                self.assertTrue(
                    any(exp_substr in e for e in errs),
                    f"Mutant `{mid}` survived or missed `{exp_substr}`! Got errors: {errs}",
                )

    # ---- Live Repository Audit (R1..R4 against `features/grouped-moe/src/imma_u4_experts.hip`) ----
    def test_live_repo_r1_wo_r2_sk4(self) -> None:
        clean = strip_comments_preserve_strings(U4_HIP_PATH.read_text(encoding="utf-8"))
        errs = audit_r1_wo_r2_sk4(clean)
        self.assertEqual(errs, [], "Live R1 (`wo` `r2` 64x512T Split-K=4) violations:\n  " + "\n  ".join(errs))

    def test_live_repo_r2_wo_r2_launch_grids(self) -> None:
        clean = strip_comments_preserve_strings(U4_HIP_PATH.read_text(encoding="utf-8"))
        errs = audit_r2_wo_r2_launch_grids(clean)
        self.assertEqual(errs, [], "Live R2 (`wo` `r2` launch grids / `r4` anti-OOB) violations:\n  " + "\n  ".join(errs))

    def test_live_repo_r3_subr2_default_on_dispatch(self) -> None:
        clean = strip_comments_preserve_strings(U4_HIP_PATH.read_text(encoding="utf-8"))
        errs = audit_r3_subr2_default_on_dispatch(clean)
        self.assertEqual(errs, [], "Live R3 (`SUBR2` default-ON & 0-pollution dispatch) violations:\n  " + "\n  ".join(errs))

    def test_live_repo_r4_subr2_parking_and_licm(self) -> None:
        clean = strip_comments_preserve_strings(U4_HIP_PATH.read_text(encoding="utf-8"))
        errs = audit_r4_subr2_parking_and_licm(clean)
        self.assertEqual(errs, [], "Live R4 (`SUBR2` GU/Down `s_ti` parking + epilogue LICM) violations:\n  " + "\n  ".join(errs))


if __name__ == "__main__":
    unittest.main()
