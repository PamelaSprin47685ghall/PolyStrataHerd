#!/usr/bin/env python3
"""Wave M10-Q3 Adversarial TDD Test Suite:
30-Layer Qwen4 GDN Raw-FP16 Zero-Atomic Split-V (64x512T V2 / 128x256T V4)
+ Commutative Scalar inv_rms Fusion in wo (imma_u4_dense_decode_gdn_scale).

Ordered Requirements (R1..R5):
  R1  GDN Split-V 1-pass state-only kernel (`leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel`)
      + launcher (`leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN`) in
      `features/leapquant-v3/src/gdn_leap.hip` & `include/leapquant/gdn_leap_gpu.hpp`:
      - Strictly inside `#if defined(__MUSA_BUILD__)`; supports only `<2, 512>` (64x512T,
        static SMEM <= 1,600 B, `__launch_bounds__(512, 2)`) and `<4, 256>` (128x256T,
        static SMEM <= 1,344 B, `__launch_bounds__(256, 4)`).
      - 8 threads/row 1-pass state layout (`local_r = tid >> 3`, `g = tid & 7`), strictly
        2x `uint4` per thread (`sp[g]`, `sp[8 + g]`, NO 4x `uint4` `s2/s3` or dynamic stack
        array -> 0 B/thread LMEM), reusing `raw_fp16_dot8_decay` / `raw_fp16_update8_dotq`
        with 3-step `__shfl_xor_sync` (NO `__shfl_down_sync`).
      - Strictly 0 `atomic*`, 0 `__musa_barrier_slc`, 0 `__threadfence`, all
        `__syncthreads()` strictly convergent with RAW/WAR protection across `t`.
      - Emits exact 4x32-row partial sum-of-squares `ss_out[(t * v_heads + h) * 4 + seg]`
        (V2: `seg = sub_v * 2 + (tid >> 5)`; V4: `seg = sub_v` with `tid < 32` single-warp
        5-step XOR reduction) and commutative pre-scaled output
        `o_val * on_val * dev_output_gate(z_val, output_sigmoid)` (1x exact `expf`, NO `rsqrtf`).
      - Preserves `snap_state`, final `sp[g]/sp[8+g]` state writeback, existing
        `head32_512` / `state_only_r1` / `state_only_rN`, and legacy `musa_gdn_split_v_mode() == 0`.

  R2  wo scalar `inv_rms` fused U4 decode kernels
      (`imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r{1,2,4}_kernel`) + dispatcher
      (`imma_u4_dense_decode_gdn_scale`) in `features/grouped-moe/src/imma_u4_experts.{hpp,hip}`:
      - 3 pure-addition kernels inside `#if defined(__MUSA_BUILD__)`, static SMEM <= 2,048 B
        (`sm.sx[512]` union), `__launch_bounds__(512, 2)`, 0 `atomic*`, 0 `__musa_barrier_slc`,
        0 `__shfl_down_sync`, 0 redundant `expf`/`__expf`/`dev_output_gate`.
      - Warp-uniform head mapping: `v0 = x4[tid]` scales with `h0 = tid >> 5` (heads 0..15)
        and `v1 = x4[512 + tid]` scales with `16 + h0` (heads 16..31), row stride 32 `float4`s
        per row (`r_src * 32`).
      - Exact pairwise 4-segment `inv_rms = rsqrtf(((s.x + s.y) + (s.z + s.w)) / 128.0f + eps)`
        applied to `v0` and `v1` BEFORE `row_amax` / `xsc` / `u4_pack4_u8`.
      - Grid launch: `r1` -> `n_pad / 32` (64x512T SK4), `r2` -> `n_pad / 32` (64x512T SK4,
        preserving Wave M10-P), `r4` -> `n_pad / 64` (32x512T SK2).
      - Dispatcher guards: `rows in [1, 4]`, `!w.is_u3`, `w.n_in == 4096`, `n_pad >= 1024`,
        `x_scaled` and `ss` 16B aligned (`& 15u == 0u`). Existing `inline_f32_4096_r{1,2,4}`
        preserved intact.

  R3  L2 acyclic Poka-Yoke C ABI & `seams_qwen4.cpp` wiring:
      - Zero `#include` from `leapquant-v3` into `grouped-moe`.
      - `grouped-moe/src/seams.cpp` exports `extern "C" __attribute__((visibility("default")))`
        `herd_imma_has_u4_gdn_scale_wo` and `herd_imma_u4_dense_gdn_scale_decode`, both sharing
        admission checks (`!tp2_lookup_dense`, `imma_lookup_u4_dense`, `!is_u3`, `smooth_off == 0`,
        `n_in == 4096`, `n_out == meta->n_out`, `n_out >= 1024`, `rows in [1, 4]`).
      - `leapquant-v3/src/seams_qwen4.cpp` binds both via `extern "C" __attribute__((weak))`
        + `dlsym(RTLD_DEFAULT, ...)`.
      - `HERD_MUSA_GDN_VSPLIT_WO` defaults strictly to `0`; only exact `"2"` -> 2 and `"4"` -> 4
        are accepted (`None`, `""`, `"0"`, `"1"`, `"20"`, `"42"`, `"2abc"`, `"bad"` -> 0).
      - Reuses `e->q8_` as `ss_buf` (0 `cudaMalloc`/`musaMalloc`) gated on `raw_wo_q8 == nullptr`,
        `e->v_heads_ == 32`, `e->q8_ != nullptr`, 16B alignments, and both probe + decode symbol.
      - Post-state failure is fail-closed (`std::abort()`), never silently falling back to
        `e->lin(b.wo, ...)` after `b.s` was already mutated.
      - Existing `state_only_r1` / `state_only_rN` + `e->lin(b.wo)` fallback preserved intact.

  R4  Commutative FP32 numerical simulation oracle + Algorithm G Constrained Combinatorial
      Testing (CCT) table + quantitative fault-injection counterexample witnesses.

  R5  Meta-QA closed-loop self-audit: >= 2 heterogeneous valid Golden C++ repos (0% FP)
      + 30 targeted single-point adversarial mutants (0% FN, exact Rule-ID kill).

Algorithm G CCT Axes (coordinates for numerical oracle & env/admission matrices):
  Axis A: rows           in {1, 2, 3, 4}
  Axis B: v_splits       in {2, 4}
  Axis C: output_sigmoid in {True, False}
  Axis D: input_regime   in {normal, zero_row, high_dr_heads, extreme_z, tiny_eps_floor, mixed_zero_active}
  Axis E: logical_n_out  in {1024 (aligned), 1056 (tail-masked)}
  Axis F: snap_bits      in {0x0, 0x5}
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

FILE_KEYS = (
    "gdn_hpp",
    "gdn_hip",
    "seams_qwen4",
    "u4_hpp",
    "u4_hip",
    "moe_seams",
)

LIVE_PATHS: Dict[str, pathlib.Path] = {
    "gdn_hpp": REPO_ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp",
    "gdn_hip": REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip",
    "seams_qwen4": REPO_ROOT / "features/leapquant-v3/src/seams_qwen4.cpp",
    "u4_hpp": REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hpp",
    "u4_hip": REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip",
    "moe_seams": REPO_ROOT / "features/grouped-moe/src/seams.cpp",
}


# =============================================================================
# 1. C++ / HIP Static Parsing & Preprocessor Utilities (Zero External Deps)
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ line & block comments while preserving strings and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def strip_comments_and_strings(src: str) -> str:
    """Strip comments and blank out string/char literal bodies (keeping quotes)."""
    clean = strip_comments(src)
    out: List[str] = []
    i = 0
    n = len(clean)
    while i < n:
        c = clean[i]
        if c == '"' or c == "'":
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = clean[i]
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == q:
                    out.append(q)
                    i += 1
                    break
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_cond(expr: str, macros: Dict[str, int]) -> Optional[bool]:
    """Evaluate simple preprocessor expressions involving known macros (e.g. __MUSA_BUILD__)."""
    s = expr.strip()
    if not s:
        return None
    # Replace defined(X) and defined X
    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        if name in macros:
            return "1" if macros[name] else "0"
        return f"__UNK_{name}__"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)\b", repl_def, s)
    # Replace bare known macro identifiers
    def repl_id(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        if tok in macros:
            return str(macros[tok])
        if tok.startswith("__UNK_"):
            return tok
        return f"__UNK_{tok}__"

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    if "__UNK_" in s:
        # Handle partial short-circuit for known clauses connected by && or ||
        if "&&" in s and "||" not in s:
            parts = [_eval_pp_cond(p, macros) for p in expr.split("&&")]
            if any(p is False for p in parts):
                return False
            return None
        if "||" in s and "&&" not in s:
            parts = [_eval_pp_cond(p, macros) for p in expr.split("||")]
            if any(p is True for p in parts):
                return True
            return None
        return None
    py_expr = s.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def eval_preprocessor(src: str, macros: Dict[str, int]) -> str:
    """Prune inactive preprocessor branches for known macros; keep unknown branches."""
    lines = src.splitlines(keepends=True)
    # Stack entries: (parent_active, cur_active, any_taken, known_branch)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    out: List[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", stripped)
            if m:
                kw = m.group(1)
                arg = m.group(2).strip()
                parent_act = stack[-1][1] if stack else True
                if kw == "if":
                    val = _eval_pp_cond(arg, macros)
                    if val is None:
                        stack.append((parent_act, parent_act, False, False))
                    else:
                        stack.append((parent_act, parent_act and val, val, True))
                elif kw == "ifdef":
                    name = arg.split()[0] if arg else ""
                    if name in macros:
                        val = bool(macros[name])
                        stack.append((parent_act, parent_act and val, val, True))
                    else:
                        stack.append((parent_act, parent_act, False, False))
                elif kw == "ifndef":
                    name = arg.split()[0] if arg else ""
                    if name in macros:
                        val = not bool(macros[name])
                        stack.append((parent_act, parent_act and val, val, True))
                    else:
                        stack.append((parent_act, parent_act, False, False))
                elif kw == "elif" and stack:
                    p_act, _, any_taken, known = stack.pop()
                    val = _eval_pp_cond(arg, macros)
                    if not known or val is None:
                        stack.append((p_act, p_act and not any_taken, any_taken, False))
                    else:
                        take = (not any_taken) and val
                        stack.append((p_act, p_act and take, any_taken or val, True))
                elif kw == "else" and stack:
                    p_act, _, any_taken, known = stack.pop()
                    if known:
                        stack.append((p_act, p_act and (not any_taken), True, True))
                    else:
                        stack.append((p_act, p_act, True, False))
                elif kw == "endif" and stack:
                    stack.pop()
                out.append("\n")
                continue
        active = stack[-1][1] if stack else True
        out.append(line if active else "\n")
    return "".join(out)


def find_matching(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    """Find matching closing delimiter starting at `pos` (where text[pos] == open_ch)."""
    depth = 0
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, func_name: str) -> Optional[Tuple[str, str, int, int]]:
    """Extract (header_prefix, body, start_idx, end_idx) of C++ function definition `func_name`.
    Skips forward declarations (ending in `;`) and call sites; accepts pointer returns (`*`)
    and qualifiers like `__launch_bounds__(...)` / `__attribute__((...))` ending in `)`.
    """
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        before = src[max(0, m.start() - 120) : m.start()]
        tail_before = before.rstrip()
        if tail_before.endswith((".", "->", "=", "(", ",", "?", ":", "!", "+", "-", "/", "|")):
            continue
        if re.search(r"\b(return|if|while|for|switch|else|case|sizeof|decltype|catch)\s*$", tail_before):
            continue
        # Return type or qualifier must precede func_name (`void`, `Meta*`, `T&`, `Vec<T>`, `__launch_bounds__(...)`)
        if not re.search(r"(\w|>|\*|&|\))\s*$", tail_before):
            continue
        open_p = m.end() - 1
        close_p = find_matching(src, open_p, "(", ")")
        if close_p < 0:
            continue
        # Only valid C++ post-param qualifiers may appear between `)` and `{`
        j = close_p + 1
        n = len(src)
        while j < n and src[j] not in "{;":
            j += 1
        if j >= n or src[j] != "{":
            continue
        qual = src[close_p + 1 : j].strip()
        if qual and not re.match(
            r"^(?:(?:const|noexcept|override|final)\b|noexcept\s*\([^)]*\)|__attribute__\s*\(\([^)]*\)\)|\s)+$",
            qual,
        ):
            continue
        close_b = find_matching(src, j, "{", "}")
        if close_b < 0:
            continue
        line_start = src.rfind("\n", 0, m.start())
        prefix_start = max(0, line_start - 400)
        prev_sep = max(src.rfind(";", prefix_start, m.start()), src.rfind("}", prefix_start, m.start()))
        if prev_sep >= 0:
            prefix_start = prev_sep + 1
        header = src[prefix_start : j].strip()
        body = src[j + 1 : close_b]
        return header, body, prefix_start, close_b + 1
    return None


def extract_function_decl_params(src: str, func_name: str) -> Optional[str]:
    """Extract parameter list string for a declaration or definition of `func_name`."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        before = src[max(0, m.start() - 80) : m.start()].rstrip()
        if before.endswith((".", "->", "=", "(", ",", "?", ":")):
            continue
        if re.search(r"\b(return|if|while|for|else|sizeof|decltype)\s*$", before):
            continue
        if not re.search(r"(\w|>|\*|&|\))\s*$", before):
            continue
        open_p = m.end() - 1
        close_p = find_matching(src, open_p, "(", ")")
        if close_p < 0:
            continue
        after = src[close_p + 1 : close_p + 120].lstrip()
        if re.match(r"^(?:noexcept\b|const\b|__attribute__\s*\(\([^)]*\)\)\s*)*[;{]", after):
            return src[open_p + 1 : close_p]
    return None


def eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Safely evaluate a C++ integer constant expression given `env`."""
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = re.sub(r"\bsizeof\s*\(\s*float4\s*\)", "16", s)
    s = re.sub(r"\bsizeof\s*\(\s*uint4\s*\)", "16", s)
    s = re.sub(r"\bsizeof\s*\(\s*(?:float|int|int32_t|uint32_t|unsigned\s+int|unsigned)\s*\)", "4", s)
    s = re.sub(r"\bsizeof\s*\(\s*(?:uint16_t|int16_t|half|__half)\s*\)", "2", s)
    s = re.sub(r"\bsizeof\s*\(\s*(?:uint8_t|int8_t|char)\s*\)", "1", s)
    s = re.sub(r"\bsizeof\s*\(\s*(?:uint64_t|int64_t|double)\s*\)", "8", s)
    s = re.sub(r"\b(?:int|unsigned|size_t|std::size_t)\s*\(([^()]+)\)", r"(\1)", s)
    s = s.replace("/", "//")

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok in env:
            return str(env[tok])
        return tok

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl, s)
    if re.search(r"\b[A-Za-z_]\w*\b", s):
        return None
    try:
        return int(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def extract_constexpr_env(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    """Collect `constexpr int/size_t NAME = EXPR;` definitions inside `body`."""
    env = dict(base_env)
    pat = re.compile(
        r"\b(?:static\s+)?constexpr\s+(?:unsigned\s+int|unsigned|int|int32_t|uint32_t|size_t|std::size_t)\s+"
        r"(\w+)\s*=\s*([^;]+);"
    )
    for _ in range(3):
        for m in pat.finditer(body):
            name, expr = m.group(1), m.group(2)
            # Support ternary `cond ? a : b`
            t = re.match(r"^\s*\(?([^?]+?)\)?\s*\?\s*([^:]+?)\s*:\s*(.+)$", expr)
            if t:
                cond_s, a_s, b_s = t.group(1), t.group(2), t.group(3)
                c_eval = _eval_cpp_bool(cond_s, env)
                if c_eval is not None:
                    v = eval_int_expr(a_s if c_eval else b_s, env)
                    if v is not None:
                        env[name] = v
                    continue
            v = eval_int_expr(expr, env)
            if v is not None:
                env[name] = v
    return env


def _eval_cpp_bool(expr: str, env: Dict[str, int]) -> Optional[bool]:
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not", "True", "False"):
            return tok
        if tok == "true":
            return "True"
        if tok == "false":
            return "False"
        if tok in env:
            return str(env[tok])
        return tok

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl, s)
    if re.search(r"\b(?!(?:and|or|not|True|False)\b)[A-Za-z_]\w*\b", s):
        return None
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def prune_if_constexpr(body: str, env: Dict[str, int]) -> str:
    """Prune untaken `if constexpr (...) { ... } else { ... }` branches given `env`."""
    out: List[str] = []
    i = 0
    n = len(body)
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        out.append(body[i : m.start()])
        open_p = m.end() - 1
        close_p = find_matching(body, open_p, "(", ")")
        if close_p < 0:
            out.append(body[m.start() :])
            break
        cond_str = body[open_p + 1 : close_p]
        cond_val = _eval_cpp_bool(cond_str, env)
        j = close_p + 1
        while j < n and body[j].isspace():
            j += 1
        if j >= n or body[j] != "{":
            # Single-statement if constexpr; leave intact if complex
            out.append(body[m.start() : j])
            i = j
            continue
        close_then = find_matching(body, j, "{", "}")
        if close_then < 0:
            out.append(body[m.start() :])
            break
        then_blk = body[j + 1 : close_then]
        k = close_then + 1
        while k < n and body[k].isspace():
            k += 1
        else_blk = ""
        end_pos = close_then + 1
        if body[k:].startswith("else"):
            k2 = k + 4
            while k2 < n and body[k2].isspace():
                k2 += 1
            if k2 < n and body[k2] == "{":
                close_else = find_matching(body, k2, "{", "}")
                if close_else > k2:
                    else_blk = body[k2 + 1 : close_else]
                    end_pos = close_else + 1
            elif body[k2:].startswith("if"):
                # Chained else if constexpr: find end of full chain via recursion
                sub = prune_if_constexpr(body[k2:], env)
                if cond_val is True:
                    out.append("{" + prune_if_constexpr(then_blk, env) + "}")
                    return "".join(out)
                elif cond_val is False:
                    out.append(sub)
                    return "".join(out)
                else:
                    out.append(body[m.start() :])
                    return "".join(out)
        if cond_val is True:
            out.append("{" + prune_if_constexpr(then_blk, env) + "}")
        elif cond_val is False:
            if else_blk:
                out.append("{" + prune_if_constexpr(else_blk, env) + "}")
        else:
            out.append(body[m.start() : end_pos])
        i = end_pos
    return "".join(out)


def fold_ternary_v_splits(body: str, vs: int) -> str:
    """Statically fold compile-time `(V_SPLITS == 2) ? <A> : <B>` (and `== 4` / `!= 2` / `!= 4`) ternaries."""
    cond_re = re.compile(
        r"\b(?:V_SPLITS\s*(==|!=)\s*([24])|([24])\s*(==|!=)\s*V_SPLITS)\b"
    )
    txt = body
    for _ in range(16):
        changed = False
        out: List[str] = []
        i = 0
        n = len(txt)
        while i < n:
            m = cond_re.search(txt, i)
            if not m:
                out.append(txt[i:])
                break
            if m.group(1) is not None:
                op, num = m.group(1), int(m.group(2))
            else:
                num, op = int(m.group(3)), m.group(4)

            start = m.start()
            end = m.end()
            # Consume balanced wrapping parens around the condition ONLY when both sides match
            while True:
                ls = start - 1
                while ls >= i and txt[ls].isspace():
                    ls -= 1
                rs = end
                while rs < n and txt[rs].isspace():
                    rs += 1
                if ls >= i and txt[ls] == "(" and rs < n and txt[rs] == ")":
                    start = ls
                    end = rs + 1
                else:
                    break

            q_pos = end
            while q_pos < n and txt[q_pos].isspace():
                q_pos += 1
            if q_pos >= n or txt[q_pos] != "?":
                out.append(txt[i : m.end()])
                i = m.end()
                continue

            # Scan true branch until matching top-level single `:` (ignoring `::`)
            p_d = b_d = c_d = q_d = 0
            colon_pos = -1
            k = q_pos + 1
            while k < n:
                ch = txt[k]
                if ch == "(":
                    p_d += 1
                elif ch == ")":
                    if p_d == 0:
                        break
                    p_d -= 1
                elif ch == "[":
                    b_d += 1
                elif ch == "]":
                    if b_d == 0:
                        break
                    b_d -= 1
                elif ch == "{":
                    c_d += 1
                elif ch == "}":
                    if c_d == 0:
                        break
                    c_d -= 1
                elif ch == "?" and p_d == 0 and b_d == 0 and c_d == 0:
                    q_d += 1
                elif ch == ":" and p_d == 0 and b_d == 0 and c_d == 0:
                    prev_colon = k > 0 and txt[k - 1] == ":"
                    next_colon = k + 1 < n and txt[k + 1] == ":"
                    if not prev_colon and not next_colon:
                        if q_d == 0:
                            colon_pos = k
                            break
                        q_d -= 1
                k += 1
            if colon_pos < 0:
                out.append(txt[i : q_pos + 1])
                i = q_pos + 1
                continue

            # Scan false branch until top-level terminator (`;`, `,`, `)`, `]`, `}`, or outer `:`)
            p_d = b_d = c_d = q_d = 0
            k = colon_pos + 1
            while k < n:
                ch = txt[k]
                if ch == "(":
                    p_d += 1
                elif ch == ")":
                    if p_d == 0:
                        break
                    p_d -= 1
                elif ch == "[":
                    b_d += 1
                elif ch == "]":
                    if b_d == 0:
                        break
                    b_d -= 1
                elif ch == "{":
                    c_d += 1
                elif ch == "}":
                    if c_d == 0:
                        break
                    c_d -= 1
                elif ch == "?" and p_d == 0 and b_d == 0 and c_d == 0:
                    q_d += 1
                elif ch == ":" and p_d == 0 and b_d == 0 and c_d == 0:
                    prev_colon = k > 0 and txt[k - 1] == ":"
                    next_colon = k + 1 < n and txt[k + 1] == ":"
                    if not prev_colon and not next_colon:
                        if q_d == 0:
                            break
                        q_d -= 1
                elif ch in (";", ",") and p_d == 0 and b_d == 0 and c_d == 0 and q_d == 0:
                    break
                k += 1
            false_end = k

            true_expr = txt[q_pos + 1 : colon_pos].strip()
            false_expr = txt[colon_pos + 1 : false_end].strip()
            cond_val = (vs == num) if op == "==" else (vs != num)
            chosen = true_expr if cond_val else false_expr
            out.append(txt[i:start])
            out.append(f"({chosen})")
            i = false_end
            changed = True
        txt = "".join(out)
        if not changed:
            break
    return txt


_SCALAR_TYPE_BYTES: Dict[str, Tuple[int, int]] = {
    "float": (4, 4),
    "int": (4, 4),
    "int32_t": (4, 4),
    "std::int32_t": (4, 4),
    "uint32_t": (4, 4),
    "std::uint32_t": (4, 4),
    "unsigned int": (4, 4),
    "unsigned": (4, 4),
    "uint16_t": (2, 2),
    "std::uint16_t": (2, 2),
    "int16_t": (2, 2),
    "std::int16_t": (2, 2),
    "half": (2, 2),
    "__half": (2, 2),
    "__half2": (4, 4),
    "half2": (4, 4),
    "uint8_t": (1, 1),
    "std::uint8_t": (1, 1),
    "int8_t": (1, 1),
    "std::int8_t": (1, 1),
    "char": (1, 1),
    "unsigned char": (1, 1),
    "signed char": (1, 1),
    "bool": (1, 1),
    "uint64_t": (8, 8),
    "std::uint64_t": (8, 8),
    "int64_t": (8, 8),
    "std::int64_t": (8, 8),
    "size_t": (8, 8),
    "std::size_t": (8, 8),
    "uintptr_t": (8, 8),
    "std::uintptr_t": (8, 8),
    "intptr_t": (8, 8),
    "std::intptr_t": (8, 8),
    "double": (8, 8),
    "float2": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "float4": (16, 16),
    "uint4": (16, 16),
    "int4": (16, 16),
}


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a if a > 1 else x


def _size_block(kind: str, content: str, env: Dict[str, int]) -> Tuple[int, int]:
    """Compute (size_bytes, align_bytes) for a struct or union body."""
    i = 0
    n = len(content)
    total = 0
    max_sz = 0
    max_al = 1
    while i < n:
        while i < n and (content[i].isspace() or content[i] == ";"):
            i += 1
        if i >= n:
            break
        explicit_al = 1
        m_al = re.match(r"alignas\s*\(([^)]*)\)\s*", content[i:])
        if m_al:
            al_v = eval_int_expr(m_al.group(1), env)
            if al_v is not None and al_v > 0:
                explicit_al = al_v
            i += m_al.end()
        m_sub = re.match(r"(struct|union)\s*(?:\w+\s*)?\{", content[i:])
        if m_sub:
            sub_kind = m_sub.group(1)
            lb = i + m_sub.end() - 1
            rb = find_matching(content, lb, "{", "}")
            if rb < 0:
                return 999999, 8
            sub_sz, sub_al = _size_block(sub_kind, content[lb + 1 : rb], env)
            semi = content.find(";", rb)
            tail = content[rb + 1 : semi] if semi > rb else ""
            # Optional array on nested struct/union
            mult = 1
            for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                dval = eval_int_expr(dm.group(1), env)
                if dval is None:
                    return 999999, max(sub_al, explicit_al)
                mult *= dval
            al = max(sub_al, explicit_al)
            sz = _align_up(sub_sz, al) * mult
            i = (semi + 1) if semi > rb else n
        else:
            semi = content.find(";", i)
            stmt = content[i:semi].strip() if semi >= 0 else content[i:].strip()
            i = (semi + 1) if semi >= 0 else n
            if not stmt:
                continue
            sz, al = _size_field_stmt(stmt, env)
            al = max(al, explicit_al)
        max_al = max(max_al, al)
        if kind == "union":
            max_sz = max(max_sz, sz)
        else:
            total = _align_up(total, al) + sz
    final_sz = _align_up(max_sz if kind == "union" else total, max_al)
    return final_sz, max_al


def _size_field_stmt(stmt: str, env: Dict[str, int]) -> Tuple[int, int]:
    """Compute (size_bytes, align_bytes) for a field or __shared__ declaration statement.
    Fail-closed: unknown scalar/aggregate types or unresolved array dimensions return `(999999, 8)`.
    Pointer declarators (`*`) take precedence as 64-bit `(8, 8)` over their pointee base type.
    """
    explicit_al = 1
    m_al = re.search(r"\balignas\s*\(([^)]*)\)", stmt)
    if m_al:
        al_v = eval_int_expr(m_al.group(1), env)
        if al_v is not None and al_v > 0:
            explicit_al = al_v
    s = re.sub(r"\balignas\s*\([^)]*\)", "", stmt).strip()
    s = re.sub(r"\b(?:volatile|__volatile__|const|static|__restrict__|restrict)\b", "", s).strip()

    # Match known scalar type prefix first; fall back to pointer-to-unknown/void type before failing closed.
    matched_type: Optional[str] = None
    rest = ""
    for tname in sorted(_SCALAR_TYPE_BYTES.keys(), key=len, reverse=True):
        m = re.match(rf"^{re.escape(tname)}(?![A-Za-z0-9_:])(.*)$", s)
        if m:
            matched_type = tname
            rest = m.group(1).strip()
            break

    base_sz = 0
    base_al = 1
    unknown_pointee = False
    if matched_type is not None:
        base_sz, base_al = _SCALAR_TYPE_BYTES[matched_type]
    else:
        # Allow pointer declarations to void or opaque types (e.g. `void* p;`, `const Foo* p;`),
        # while strictly failing closed on non-pointer unknown types (`UnknownT bloat[1];`).
        m_ptr_base = re.match(r"^(?:(?:struct|union|class)\s+)?[A-Za-z_:][\w:]*(?=\s*\*)(.*)$", s)
        if m_ptr_base is None:
            return 999999, max(8, explicit_al)
        rest = m_ptr_base.group(1).strip()
        unknown_pointee = True

    # Support comma-separated declarators e.g. `float a[32], b[32]` or `float *a, *b`
    total = 0
    max_al = explicit_al
    seen_decl = False
    for decl in rest.split(","):
        decl = decl.strip()
        if not decl:
            continue
        seen_decl = True
        decl_no_dims = re.sub(r"\[[^\]]*\]", "", decl)
        is_ptr = "*" in decl_no_dims
        if is_ptr:
            elem_sz, elem_al = 8, 8
        elif unknown_pointee:
            return 999999, max(8, explicit_al)
        else:
            elem_sz, elem_al = base_sz, base_al
        mult = 1
        for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", decl):
            dval = eval_int_expr(dm.group(1), env)
            if dval is None or dval < 0:
                return 999999, max(elem_al, explicit_al)
            mult *= dval
        max_al = max(max_al, elem_al)
        total = _align_up(total, elem_al) + elem_sz * mult
    if not seen_decl:
        return 999999, max(8, explicit_al)
    return _align_up(total, max_al), max_al


def estimate_static_smem_bytes(body: str, env: Dict[str, int]) -> Tuple[int, List[Tuple[str, int]]]:
    """Estimate total static `__shared__` bytes in a pruned kernel body (fail-closed, aligned)."""
    pruned = prune_if_constexpr(body, env)
    if "V_SPLITS" in env:
        pruned = fold_ternary_v_splits(pruned, env["V_SPLITS"])
    full_env = extract_constexpr_env(pruned, env)
    total = 0
    items: List[Tuple[str, int]] = []
    i = 0
    n = len(pruned)
    pat = re.compile(r"\b__shared__\b")
    while i < n:
        m = pat.search(pruned, i)
        if not m:
            break
        j = m.end()
        while j < n and pruned[j].isspace():
            j += 1
        explicit_al = 1
        m_al = re.match(r"alignas\s*\(([^)]*)\)\s*", pruned[j:])
        if m_al:
            al_v = eval_int_expr(m_al.group(1), full_env)
            if al_v is not None and al_v > 0:
                explicit_al = al_v
            j += m_al.end()
        m_agg = re.match(r"(struct|union)\s*(?:\w+\s*)?\{", pruned[j:])
        if m_agg:
            kind = m_agg.group(1)
            lb = j + m_agg.end() - 1
            rb = find_matching(pruned, lb, "{", "}")
            if rb < 0:
                return 999999, items
            sz, al = _size_block(kind, pruned[lb + 1 : rb], full_env)
            al = max(al, explicit_al)
            semi = pruned.find(";", rb)
            tail = pruned[rb + 1 : semi].strip() if semi > rb else ""
            mult = 1
            for dm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                dval = eval_int_expr(dm.group(1), full_env)
                if dval is None or dval < 0:
                    return 999999, items
                mult *= dval
            item_sz = _align_up(sz, al) * mult
            total = _align_up(total, al) + item_sz
            items.append((f"{kind} {tail}", item_sz))
            i = (semi + 1) if semi > rb else n
        else:
            semi = pruned.find(";", j)
            if semi < 0:
                break
            stmt = pruned[j:semi].strip()
            sz, al = _size_field_stmt(stmt, full_env)
            al = max(al, explicit_al)
            total = _align_up(total, al) + sz
            items.append((stmt, sz))
            i = semi + 1
    return total, items


def find_divergent_syncthreads(body: str) -> List[str]:
    """Detect `__syncthreads()` nested inside any `if (...)` whose condition references thread/lane."""
    errs: List[str] = []
    tid_cond_re = re.compile(
        r"\b(tid|threadIdx|lane|local_r|g|warp|w|k_sub|sub_v_tid|head|h0)\b"
    )
    i = 0
    n = len(body)
    if_pat = re.compile(r"\bif\s*(?!constexpr\b)\(")
    while i < n:
        m = if_pat.search(body, i)
        if not m:
            break
        open_p = m.end() - 1
        close_p = find_matching(body, open_p, "(", ")")
        if close_p < 0:
            break
        cond = body[open_p + 1 : close_p]
        if tid_cond_re.search(cond):
            j = close_p + 1
            while j < n and body[j].isspace():
                j += 1
            if j < n and body[j] == "{":
                rb = find_matching(body, j, "{", "}")
                if rb > j:
                    blk = body[j + 1 : rb]
                    if "__syncthreads" in blk:
                        errs.append(f"if ({cond.strip()}) contains __syncthreads()")
            else:
                semi = body.find(";", j)
                stmt = body[j:semi] if semi > j else ""
                if "__syncthreads" in stmt:
                    errs.append(f"if ({cond.strip()}) {stmt.strip()}")
        i = close_p + 1
    return errs


def collect_called_device_helpers(file_src: str, root_body: str, max_depth: int = 2) -> str:
    """Append bodies of same-file `__device__` helper functions called by `root_body`."""
    # Index all __device__ functions in file_src
    dev_bodies: Dict[str, str] = {}
    for m in re.finditer(r"\b__device__\b[^{;]*\b([A-Za-z_]\w*)\s*\(", file_src):
        fname = m.group(1)
        if fname in dev_bodies or fname in ("if", "for", "while", "switch", "sizeof"):
            continue
        fd = extract_function_def(file_src, fname)
        if fd is not None and "__device__" in fd[0]:
            dev_bodies[fname] = fd[1]

    visited: Set[str] = set()
    frontier = [root_body]
    combined = [root_body]
    for _ in range(max_depth):
        next_frontier: List[str] = []
        for chunk in frontier:
            for cm in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", chunk):
                fn = cm.group(1)
                if fn in dev_bodies and fn not in visited:
                    visited.add(fn)
                    combined.append(dev_bodies[fn])
                    next_frontier.append(dev_bodies[fn])
        frontier = next_frontier
        if not frontier:
            break
    return "\n".join(combined)


# =============================================================================
# 2. Semantic C++ Env Parser Simulator for HERD_MUSA_GDN_VSPLIT_WO
# =============================================================================

def eval_vsplit_wo_env_parser(seams_qwen4_src: str) -> Tuple[List[str], Dict[Optional[str], int]]:
    """Extract and semantically simulate the `HERD_MUSA_GDN_VSPLIT_WO` parser in `seams_qwen4.cpp`."""
    errs: List[str] = []
    clean = strip_comments(seams_qwen4_src)
    musa_src = eval_preprocessor(clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    idx = musa_src.find('"HERD_MUSA_GDN_VSPLIT_WO"')
    if idx < 0:
        return ["R3_ENV_MISSING: HERD_MUSA_GDN_VSPLIT_WO not found under __MUSA_BUILD__"], {}

    # Find enclosing function or lambda containing getenv("HERD_MUSA_GDN_VSPLIT_WO")
    # Walk backwards to opening `{` of the enclosing function/lambda
    depth = 0
    lb = -1
    for p in range(idx, -1, -1):
        ch = musa_src[p]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                lb = p
                break
            depth -= 1
    if lb < 0:
        return ["R3_ENV_PARSE_BLOCK: could not locate enclosing block for HERD_MUSA_GDN_VSPLIT_WO"], {}
    rb = find_matching(musa_src, lb, "{", "}")
    if rb < 0:
        return ["R3_ENV_PARSE_BLOCK: unmatched brace around HERD_MUSA_GDN_VSPLIT_WO"], {}
    blk = musa_src[lb + 1 : rb]

    # Identify variable holding getenv(...)
    mv = re.search(r"const\s+char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(\s*\"HERD_MUSA_GDN_VSPLIT_WO\"\s*\)", blk)
    if mv is None:
        return ["R3_ENV_GETENV_FORM: missing `const char* v = std::getenv(\"HERD_MUSA_GDN_VSPLIT_WO\")`"], {}
    var = mv.group(1)

    # Simulate execution over adversarial env inputs
    test_inputs: List[Optional[str]] = [
        None, "", "0", "1", "2", "4", "20", "42", "2abc", "4xyz", "3", "8", "-2", "bad"
    ]
    results: Dict[Optional[str], int] = {}

    def sim_one(val: Optional[str]) -> int:
        # Check null/empty guard & default return
        m_null = re.search(
            rf"if\s*\(\s*!\s*{re.escape(var)}\b(?:\s*\|\|\s*(?:!\s*{re.escape(var)}\s*\[\s*0\s*\]|{re.escape(var)}\s*\[\s*0\s*\]\s*==\s*(?:'\\0'|0)))?\s*\)\s*return\s*(-?\d+)\s*;",
            blk,
        )
        if val is None:
            if m_null:
                return int(m_null.group(1))
            # Check `if (v && ...)` pattern -> fallthrough return at end
            m_tail = list(re.finditer(r"\breturn\s+(-?\d+)\s*;", blk))
            return int(m_tail[-1].group(1)) if m_tail else -999

        if val == "":
            if m_null and ("||" in m_null.group(0)):
                return int(m_null.group(1))

        # Parse explicit `if (...) { ... } / return ...;` branches (supports Wave X41-E fail-closed abort for "2")
        ABORT_CODE = -2
        parsed_branches: List[Tuple[str, str]] = []
        pos_scan = 0
        while True:
            m_if = re.search(r"\bif\s*\(", blk[pos_scan:])
            if m_if is None:
                break
            lp = pos_scan + m_if.end() - 1
            rp = find_matching(blk, lp, "(", ")")
            if rp < 0:
                break
            cond = blk[lp + 1 : rp]
            bp = rp + 1
            while bp < len(blk) and blk[bp].isspace():
                bp += 1
            if bp < len(blk) and blk[bp] == "{":
                rb_if = find_matching(blk, bp, "{", "}")
                if rb_if < 0:
                    break
                body_txt = blk[bp + 1 : rb_if]
                pos_scan = rb_if + 1
            else:
                semi = blk.find(";", bp)
                if semi < 0:
                    break
                body_txt = blk[bp : semi + 1]
                pos_scan = semi + 1
            parsed_branches.append((cond, body_txt))

        def eval_branch_outcome(body_txt: str) -> Optional[int]:
            if re.search(r"\b(?:std::)?abort\s*\(\s*\)\s*;", body_txt) and "stderr" in body_txt:
                return ABORT_CODE
            m_ret = re.search(r"\breturn\s+(-?\d+)\s*;", body_txt)
            if m_ret:
                return int(m_ret.group(1))
            return None

        # Pattern 1: strcmp(v, "d") == 0 or string/string_view(v) == "d"
        has_strcmp = bool(
            re.search(rf"(?:std::)?strcmp\s*\(\s*{re.escape(var)}\s*,\s*\"[24]\"\s*\)\s*==\s*0", blk)
            or re.search(rf"std::string(?:_view)?\s*\(\s*{re.escape(var)}\s*\)\s*==\s*\"[24]\"", blk)
        )
        if has_strcmp:
            for cond, body_txt in parsed_branches:
                m_sc = re.search(
                    rf"(?:(?:std::)?strcmp\s*\(\s*{re.escape(var)}\s*,\s*\"([0-9]+)\"\s*\)\s*==\s*0|"
                    rf"std::string(?:_view)?\s*\(\s*{re.escape(var)}\s*\)\s*==\s*\"([0-9]+)\")",
                    cond,
                )
                if m_sc:
                    lit = m_sc.group(1) or m_sc.group(2)
                    if val == lit:
                        out = eval_branch_outcome(body_txt)
                        if out is not None:
                            return out
            m_tail = list(re.finditer(r"\breturn\s+(-?\d+)\s*;", blk))
            return int(m_tail[-1].group(1)) if m_tail else 0

        # Pattern 2: v[0] == 'd' (with or without v[1] == '\0' check)
        has_char_cmp = bool(re.search(rf"{re.escape(var)}\s*\[\s*0\s*\]\s*==\s*'[0-9]'", blk))
        if has_char_cmp:
            for cond, body_txt in parsed_branches:
                m_ch = re.search(rf"{re.escape(var)}\s*\[\s*0\s*\]\s*==\s*'([0-9])'", cond)
                if not m_ch:
                    continue
                digit = m_ch.group(1)
                checks_nul = bool(
                    re.search(
                        rf"{re.escape(var)}\s*\[\s*1\s*\]\s*==\s*(?:'\\0'|0)|!\s*{re.escape(var)}\s*\[\s*1\s*\]",
                        cond,
                    )
                )
                if len(val) >= 1 and val[0] == digit and (not checks_nul or len(val) == 1):
                    out = eval_branch_outcome(body_txt)
                    if out is not None:
                        return out
            m_tail = list(re.finditer(r"\breturn\s+(-?\d+)\s*;", blk))
            return int(m_tail[-1].group(1)) if m_tail else 0

        # Pattern 3: strtol / atoi
        if re.search(rf"(?:std::)?strtol\s*\(\s*{re.escape(var)}\b", blk):
            checks_end = bool(re.search(r"\*\s*\w+\s*==\s*(?:'\\0'|0)|!\s*\*\s*\w+", blk))
            m_num = re.match(r"^\s*([+-]?\d+)(.*)$", val)
            if m_num:
                num = int(m_num.group(1))
                rem = m_num.group(2)
                if (not checks_end or rem == "") and num in (2, 4):
                    return num
            m_tail = list(re.finditer(r"\breturn\s+(-?\d+)\s*;", blk))
            return int(m_tail[-1].group(1)) if m_tail else 0

        if re.search(rf"(?:std::)?atoi\s*\(\s*{re.escape(var)}\s*\)", blk):
            m_num = re.match(r"^\s*([+-]?\d+)", val)
            if m_num:
                num = int(m_num.group(1))
                if num in (2, 4):
                    return num
            m_tail = list(re.finditer(r"\breturn\s+(-?\d+)\s*;", blk))
            return int(m_tail[-1].group(1)) if m_tail else 0

        return -999

    for inp in test_inputs:
        results[inp] = sim_one(inp)

    if results[None] != 0:
        errs.append(f"R3_ENV_DEFAULT_OFF: unset HERD_MUSA_GDN_VSPLIT_WO must return 0, got {results[None]}")
    # Wave X41-E: "2" is disabled fail-closed (ABORT_CODE = -2) to prevent mp_21 512T 27-barrier hang.
    expected = {
        None: 0, "": 0, "0": 0, "1": 0, "2": -2, "4": 4,
        "20": 0, "42": 0, "2abc": 0, "4xyz": 0, "3": 0, "8": 0, "-2": 0, "bad": 0,
    }
    for k, exp in expected.items():
        if k is None:
            continue
        if results[k] != exp:
            errs.append(
                f"R3_ENV_STRICT_PARSE: HERD_MUSA_GDN_VSPLIT_WO={k!r} expected {exp}, got {results[k]}"
            )
    return errs, results


# =============================================================================
# 3. Comprehensive Static Semantic Auditors for R1, R2, R3
# =============================================================================

def audit_r1_gdn_splitv(gdn_hpp_src: str, gdn_hip_src: str) -> List[str]:
    """Audit R1 on `gdn_leap_gpu.hpp` and `gdn_leap.hip`."""
    errs: List[str] = []

    # --- Header checks ---
    hpp_clean = strip_comments(gdn_hpp_src)
    decl = extract_function_decl_params(hpp_clean, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN")
    if decl is None:
        errs.append("R1_HEADER_DECL: missing declaration of `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN` in gdn_leap_gpu.hpp")
    else:
        if not re.search(r"\bfloat\s*\*\s*\w*ss\w*\b", decl):
            errs.append("R1_HEADER_DECL: `state_only_splitv_scaled_rN` declaration missing `float* ss_out` param")
        if not re.search(r"\bint\s+\w*v_splits\w*\b", decl):
            errs.append("R1_HEADER_DECL: `state_only_splitv_scaled_rN` declaration missing `int v_splits` param")

    for keep_fn in (
        "leap_q4_gdn_raw_fp16_conv_epilogue_allowed",
        "leap_q4_gdn_raw_fp16_state_only_r1",
        "leap_q4_gdn_raw_fp16_state_only_rN",
    ):
        if extract_function_decl_params(hpp_clean, keep_fn) is None:
            errs.append(f"R1_EXISTING_PRESERVED: existing declaration `{keep_fn}` missing from gdn_leap_gpu.hpp")

    # --- HIP source checks under MUSA and non-MUSA ---
    hip_clean = strip_comments(gdn_hip_src)
    hip_musa = eval_preprocessor(hip_clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    hip_cuda = eval_preprocessor(hip_clean, {"__MUSA_BUILD__": 0, "__MUSACC__": 0})

    # Kernel must NOT leak into non-MUSA build
    for cand_k in (
        "leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel",
        "leap_q4_gdn_fp16_splitv_scaled_musa_kernel",
    ):
        if extract_function_def(hip_cuda, cand_k) is not None:
            errs.append(f"R1_MUSA_GUARD: `{cand_k}` leaked outside `#if defined(__MUSA_BUILD__)`")

    # Existing kernels & legacy split_v_mode preserved
    for keep_fn in (
        "leap_q4_gdn_raw_fp16_head32_512_musa_kernel",
        "leap_q4_gdn_raw_fp16_state_only_r1",
        "leap_q4_gdn_raw_fp16_state_only_rN",
    ):
        if extract_function_def(hip_musa, keep_fn) is None:
            errs.append(f"R1_EXISTING_PRESERVED: `{keep_fn}` missing from gdn_leap.hip")

    # Legacy `musa_gdn_split_v_mode()` must stay default 0
    legacy_sv = extract_function_def(hip_musa, "musa_gdn_split_v_mode")
    if legacy_sv is not None:
        lbody = legacy_sv[1]
        # Must not default to non-zero when env unset (`!v || !v[0]` must return 0)
        m_def = re.search(r"if\s*\(\s*!\s*v\b[^)]*\)\s*return\s*(-?\d+)\s*;", lbody)
        if m_def is None or int(m_def.group(1)) != 0:
            errs.append("R1_LEGACY_SPLITV_OFF: legacy `musa_gdn_split_v_mode()` must default to 0 when unset")

    # --- Audit Split-V kernel itself (accepts private kernel name with or without `raw_`) ---
    kname = ""
    kdef = None
    for cand_k in (
        "leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel",
        "leap_q4_gdn_fp16_splitv_scaled_musa_kernel",
    ):
        kdef = extract_function_def(hip_musa, cand_k)
        if kdef is not None:
            kname = cand_k
            break
    if kdef is None:
        errs.append("R1_KERNEL_MISSING: Split-V kernel `leap_q4_gdn_[raw_]fp16_splitv_scaled_musa_kernel` missing under __MUSA_BUILD__")
        return errs

    kheader, kbody, _, _ = kdef
    kbody_nostr = strip_comments_and_strings(kbody)
    expanded = collect_called_device_helpers(strip_comments_and_strings(hip_musa), kbody_nostr)

    # Check template params & semantically evaluate __launch_bounds__(arg1, arg2) -> (512, 2) and (256, 4)
    # Wave CDM-14 added a 4th trailing `int FIXED_ROWS = 0` param for the rows==2 specialization.
    if not re.search(
        r"template\s*<\s*int\s+V_SPLITS\s*,\s*int\s+BLOCK_T"
        r"(?:\s*,\s*bool\s+\w+\s*=\s*(?:true|false))?"
        r"(?:\s*,\s*int\s+\w+\s*=\s*0)?\s*>",
        kheader,
    ):
        errs.append("R1_TEMPLATE_SIG: kernel must be templated on `<int V_SPLITS, int BLOCK_T[, bool APPLY_GATE = true[, int FIXED_ROWS = 0]]>`")
    m_lb = re.search(r"__launch_bounds__\s*\(\s*([^,()]+)\s*,\s*([^)]+)\)", kheader)
    if m_lb is None:
        errs.append("R1_LAUNCH_BOUNDS: kernel must specify `__launch_bounds__(BLOCK_T, minBlocks)` (512->2, 256->4)")
    else:
        lb_a, lb_b = m_lb.group(1).strip(), m_lb.group(2).strip()
        for vs, bt, exp_min in ((2, 512, 2), (4, 256, 4)):
            env_lb = {"V_SPLITS": vs, "BLOCK_T": bt, "kHeadDim": 128}
            va = eval_int_expr(lb_a, env_lb)
            # Support ternary in second argument e.g. `BLOCK_T == 256 ? 4 : 2`
            mt = re.match(r"^\s*\(?([^?]+?)\)?\s*\?\s*([^:]+?)\s*:\s*(.+)$", lb_b)
            if mt:
                cv = _eval_cpp_bool(mt.group(1), env_lb)
                vb = eval_int_expr(mt.group(2) if cv else mt.group(3), env_lb) if cv is not None else None
            else:
                vb = eval_int_expr(lb_b, env_lb)
            if va != bt or vb != exp_min:
                errs.append(
                    f"R1_LAUNCH_BOUNDS: for <{vs},{bt}> expected __launch_bounds__({bt}, {exp_min}), got ({va}, {vb})"
                )

    # Zero atomics, zero SLC barrier, zero threadfence, zero __shfl_down_sync
    if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", expanded):
        errs.append("R1_ZERO_ATOMIC: forbidden global/shared `atomic*` found in Split-V kernel")
    if re.search(r"\b__musa_barrier_slc\b", expanded):
        errs.append("R1_ZERO_SLC_BARRIER: forbidden `__musa_barrier_slc()` found in Split-V kernel")
    if re.search(r"\b__threadfence(?:_system|_block)?\s*\(", expanded):
        errs.append("R1_ZERO_THREADFENCE: forbidden `__threadfence*` found in Split-V kernel")
    if re.search(r"\b__shfl_down(?:_sync)?\s*\(", expanded):
        errs.append("R1_NO_SHFL_DOWN: forbidden `__shfl_down[_sync]` (allocates 512 B hidden SMEM on mp_21); use `__shfl_xor[_sync]` or 0-shfl SMEM")
    uses_shfl_xor = bool(re.search(r"\b__shfl_xor(?:_sync)?\s*\(", expanded))
    uses_zero_shfl_smem = ("s_red" in expanded) and not bool(re.search(r"\b__shfl\w*\s*\(", expanded))
    if not (uses_shfl_xor or uses_zero_shfl_smem):
        errs.append("R1_XOR_REDUCE_MISSING: expected `__shfl_xor[_sync]` warp reduction or Wave X3 0-shfl `s_red` SMEM reduction")

    # Effective mp_21 ELF SMEM check (including +512 B implicit shuffle SMEM when __shfl* is used;
    # Wave X3 0-shfl `s_red[128]` adds +512 B explicit SMEM while dropping 512 B hidden shuffle SMEM -> neutral ELF SMEM <= 2,312 / 2,072 B).
    has_any_shfl = bool(re.search(r"\b__shfl\w*\s*\(", kbody_nostr))
    implicit_shfl_smem = 512 if has_any_shfl else 0
    for vs, bt, limit in ((2, 512, 2312), (4, 256, 2072)):
        smem_b, _ = estimate_static_smem_bytes(
            kbody_nostr, {"V_SPLITS": vs, "BLOCK_T": bt, "kHeadDim": 128}
        )
        if smem_b == 0:
            errs.append(f"R1_SMEM_BUDGET: failed to parse static SMEM for <{vs}, {bt}> (got 0 B)")
        elif smem_b + implicit_shfl_smem > limit:
            errs.append(
                f"R1_SMEM_BUDGET: <{vs}, {bt}> effective SMEM = {smem_b}+{implicit_shfl_smem} B > {limit} B budget"
            )

    # 8 threads/row 1-pass state layout: 2x uint4 ONLY (no s2/s3, no uint4 arr[4], no dynamic stack array)
    if not (
        re.search(r"\btid\s*>>\s*3\b|\btid\s*/\s*8\b|\bthreadIdx\.x\s*>>\s*3\b|\bthreadIdx\.x\s*/\s*8\b", kbody_nostr)
        and re.search(r"\btid\s*&\s*7\b|\btid\s*%\s*8\b|\bthreadIdx\.x\s*&\s*7\b|\bthreadIdx\.x\s*%\s*8\b", kbody_nostr)
    ):
        errs.append("R1_STATE_1PASS_2UINT4: missing 8-thread/row mapping (`tid >> 3` / `tid & 7` or `/ 8` / `% 8`)")

    # Reject 4x uint4 state storage (s2, s3, or uint4 s[4] or sp[16 + ...])
    if (
        re.search(r"\buint4\s+\w+\s*\[\s*[3-9]\d*\s*\]", kbody_nostr)
        or re.search(r"\buint4\s+s2\b|\buint4\s+s3\b", kbody_nostr)
        or re.search(r"\[\s*(?:16|24)\s*\+\s*\w+\s*\]", kbody_nostr)
    ):
        errs.append("R1_STATE_1PASS_2UINT4: detected 4x uint4 state (`s2`/`s3`/`uint4[4]`/`sp[16+g]`); Split-V must hold strictly 2x uint4 per thread")

    # Must hold 2x uint4 at offsets g and 8 + g (or 8 | g)
    if not re.search(r"\[\s*(?:8\s*\+\s*\w+|\w+\s*\+\s*8|8\s*\|\s*\w+|\w+\s*\|\s*8)\s*\]", kbody_nostr):
        errs.append("R1_STATE_1PASS_2UINT4: missing second uint4 state access at `+ 8` (`sp[8 + g]`)")

    # Reject local float arrays that could spill to LMEM (allow tiny <= 8 compile-time unrolled only if needed, reject >= 16)
    for m_arr in re.finditer(r"(?<!__shared__\s)\b(?:float|uint4|uint32_t|int)\s+(\w+)\s*\[\s*(\d+)\s*\]", kbody_nostr):
        ls = kbody_nostr.rfind("\n", 0, m_arr.start()) + 1
        if "__shared__" in kbody_nostr[ls : m_arr.start()]:
            continue
        if int(m_arr.group(2)) >= 16:
            errs.append(f"R1_ZERO_LMEM: large local stack array `{m_arr.group(1)}[{m_arr.group(2)}]` risks LMEM spill on mp_21")

    # Must reuse raw_fp16_dot8_decay and raw_fp16_update8_dotq
    if "raw_fp16_dot8_decay" not in kbody_nostr or "raw_fp16_update8_dotq" not in kbody_nostr:
        errs.append("R1_DOT8_PRIMITIVES: kernel must reuse `raw_fp16_dot8_decay` and `raw_fp16_update8_dotq`")

    # 8-thread intra-row reduction: 3-step XOR (offsets 4, 2, 1) OR Wave X3 0-shfl `s_red` 8-lane reduction
    has_xor_8t = bool(
        re.search(r"__shfl_xor(?:_sync)?\s*\([^;]*,\s*4\b", kbody_nostr)
        and re.search(r"__shfl_xor(?:_sync)?\s*\([^;]*,\s*2\b", kbody_nostr)
        and re.search(r"__shfl_xor(?:_sync)?\s*\([^;]*,\s*1\b", kbody_nostr)
    )
    has_smem_8t = bool(
        "s_red" in kbody_nostr
        and re.search(r"\bg\s*>=\s*4\b", kbody_nostr)
        and re.search(r"\bg\s*<\s*4\b", kbody_nostr)
        and re.search(r"s_red\s*\[\s*\w+\s*\+\s*0\s*\].*s_red\s*\[\s*\w+\s*\+\s*3\s*\]", kbody_nostr)
    )
    if not (has_xor_8t or has_smem_8t):
        errs.append("R1_XOR_8T_REDUCE: missing 3-step 8-thread XOR reduction (offsets 4, 2, 1) or 0-shfl `s_red` 8-lane reduction")

    # Convergent __syncthreads check
    div_syncs = find_divergent_syncthreads(kbody_nostr)
    if div_syncs:
        errs.append("R1_CONVERGENT_SYNC: divergent `__syncthreads()` detected: " + "; ".join(div_syncs))
    if kbody_nostr.count("__syncthreads()") < 2:
        errs.append("R1_CONVERGENT_SYNC: expected >= 2 convergent `__syncthreads()` (post s_k/s_q load & post s_v write)")

    def _strip_casts_and_parens(expr: str) -> str:
        """Iteratively unwrap outer parens and pure scalar/pointer casts (`int(...)`, `static_cast<...>(...)`, etc.)."""
        s = expr.strip()
        cast_call_re = re.compile(
            r"^(?:(?:static|reinterpret|const)_cast\s*<[^>]+>|"
            r"(?:unsigned\s+int|unsigned|int|int32_t|uint32_t|int64_t|uint64_t|"
            r"size_t|std::size_t|uintptr_t|std::uintptr_t|std::uint64_t|std::int64_t|"
            r"std::uint32_t|std::int32_t))\s*\("
        )
        c_cast_re = re.compile(
            r"^\(\s*(?:const\s+)?(?:float|void|int|unsigned(?:\s+int)?|uint64_t|size_t|std::size_t)\s*\*?\s*\)\s*(.+)$"
        )
        for _ in range(12):
            changed = False
            if s.startswith("(") and find_matching(s, 0, "(", ")") == len(s) - 1:
                s = s[1:-1].strip()
                changed = True
                continue
            mc = cast_call_re.match(s)
            if mc:
                op = mc.end() - 1
                cp = find_matching(s, op, "(", ")")
                if cp == len(s) - 1:
                    s = s[op + 1 : cp].strip()
                    changed = True
                    continue
            mcc = c_cast_re.match(s)
            if mcc:
                s = mcc.group(1).strip()
                changed = True
                continue
            if not changed:
                break
        return s

    def _is_reassigned_after(txt: str, var_name: str, after_pos: int) -> bool:
        """Return True if `var_name` (non-member) is written again after `after_pos`."""
        return bool(
            re.search(
                rf"(?<![\w.>]){re.escape(var_name)}\s*(?:=(?!=)|\+=|-=|\*=|/=|&=|\|=|\^=|<<=|>>=|\+\+|--)"
                rf"|(?:(?:\+\+|--)\s*{re.escape(var_name)}\b)",
                txt[after_pos:],
            )
        )

    def _enclosing_if_conds_for_pos(txt: str, pos: int) -> List[str]:
        """Return condition strings of all `if (...)` blocks (braced or single-stmt) enclosing `pos`."""
        conds: List[str] = []
        if pos < 0:
            return conds
        for im in re.finditer(r"\bif\s*(?!constexpr\b)\(", txt):
            if im.start() > pos:
                break
            op = im.end() - 1
            cp = find_matching(txt, op, "(", ")")
            if cp < 0:
                continue
            j = cp + 1
            while j < len(txt) and txt[j].isspace():
                j += 1
            if j < len(txt) and txt[j] == "{":
                rb = find_matching(txt, j, "{", "}")
                if j < pos < rb:
                    conds.append(txt[op + 1 : cp])
            else:
                semi = txt.find(";", j)
                if semi > j and j <= pos < semi:
                    conds.append(txt[op + 1 : cp])
        return conds

    def _find_ss_writes(txt: str, ptr_aliases: Set[str]) -> List[Tuple[int, str]]:
        """Find all array writes `<ptr>[<idx>] = ...` targeting any trusted `ss_out` alias."""
        if not ptr_aliases:
            return []
        ptr_pat = "(?:" + "|".join(re.escape(a) for a in sorted(ptr_aliases, key=len, reverse=True)) + ")"
        writes: List[Tuple[int, str]] = []
        for wm in re.finditer(rf"(?<![\w.>])({ptr_pat})\s*\[", txt):
            lb = wm.end() - 1
            rb = find_matching(txt, lb, "[", "]")
            if rb < 0:
                continue
            k = rb + 1
            while k < len(txt) and txt[k].isspace():
                k += 1
            if k < len(txt) and txt[k] == "=" and (k + 1 >= len(txt) or txt[k + 1] != "="):
                writes.append((wm.start(), txt[lb + 1 : rb].strip()))
        return writes

    # Closed-loop kernel-wide dataflow for `blockIdx.y` -> `sub_v` / `s_args.sub_v` / `sa.sub_v`
    # and `ss_out` -> `s_args.ss_out` / `sa.ss_out`.
    ref_bindings: Dict[str, str] = {}
    for m_ref in re.finditer(
        r"\bconst\s+(?:(?:__volatile__|volatile)\s+)?(?:auto|\w+)\s*&\s*(\w+)\s*=\s*(\w+)\s*;",
        kbody_nostr,
    ):
        ref_bindings[m_ref.group(1)] = m_ref.group(2)

    kernel_subv_sources: Set[str] = {"blockIdx.y"}
    scalar_decl_re = re.compile(
        r"\b(const\s+)?(?:unsigned\s+int|unsigned|int|int32_t|uint32_t|size_t|std::size_t|auto)\s+(\w+)\s*=\s*([^;]+);"
    )
    for _ in range(3):
        # 1) Direct local scalar copies of trusted sub_v sources (must be const or never reassigned)
        for m_sd in scalar_decl_re.finditer(kbody_nostr):
            is_const = bool(m_sd.group(1))
            vname = m_sd.group(2)
            rhs = _strip_casts_and_parens(m_sd.group(3))
            if rhs in kernel_subv_sources and (is_const or not _is_reassigned_after(kbody_nostr, vname, m_sd.end())):
                kernel_subv_sources.add(vname)
        # 2) Struct field writes `<struct>.sub_v = <rhs>;`: trusted iff EVERY write comes from kernel_subv_sources
        field_writes: Dict[str, List[str]] = {}
        for m_fw in re.finditer(r"\b(\w+)\.sub_v\s*=\s*([^;]+);", kbody_nostr):
            field_writes.setdefault(m_fw.group(1), []).append(_strip_casts_and_parens(m_fw.group(2)))
        for s_var, rhss in field_writes.items():
            if rhss and all(r in kernel_subv_sources for r in rhss):
                kernel_subv_sources.add(f"{s_var}.sub_v")
                for ref_alias, target in ref_bindings.items():
                    if target == s_var:
                        kernel_subv_sources.add(f"{ref_alias}.sub_v")

    trusted_ss_sources: Set[str] = set()
    if not _is_reassigned_after(kbody_nostr, "ss_out", 0):
        trusted_ss_sources.add("ss_out")
    ss_field_writes: Dict[str, List[str]] = {}
    for m_sfw in re.finditer(r"\b(\w+)\.ss_out\s*=\s*([^;]+);", kbody_nostr):
        ss_field_writes.setdefault(m_sfw.group(1), []).append(_strip_casts_and_parens(m_sfw.group(2)))
    for s_var, rhss in ss_field_writes.items():
        if rhss and all(r in trusted_ss_sources for r in rhss):
            trusted_ss_sources.add(f"{s_var}.ss_out")
            for ref_alias, target in ref_bindings.items():
                if target == s_var:
                    trusted_ss_sources.add(f"{ref_alias}.ss_out")

    # Check V2 and V4 pruned ss_out indexing, reduction guards, and commutative pre-scale independently
    for vs, bt in ((2, 512), (4, 256)):
        pruned = fold_ternary_v_splits(
            prune_if_constexpr(kbody_nostr, {"V_SPLITS": vs, "BLOCK_T": bt, "kHeadDim": 128}),
            vs,
        )
        # Extract epilogue slice starting after raw_fp16_update8_dotq (separates q/k L2 norm from output epilogue)
        upd_idx = pruned.rfind("raw_fp16_update8_dotq")
        epilogue = pruned[upd_idx:] if upd_idx >= 0 else pruned

        # 32-row partial sum-of-squares reduction: 5-step warp XOR (offset 16) OR Wave X3 0-shfl `s_red` 32-lane tree
        has_warp_xor16 = bool(
            re.search(r"__shfl_xor(?:_sync)?\s*\([^;]*,\s*16\b", epilogue)
            or (
                re.search(r"\bfor\s*\([^;]*=\s*16\s*;[^;]*>\s*0\s*;[^)]*>>=\s*1\s*\)", epilogue)
                and re.search(r"__shfl_xor(?:_sync)?\s*\(", epilogue)
            )
        )
        has_smem_tree32 = bool(
            "s_red" in epilogue
            and re.search(r"\[\s*\w+\s*\+\s*16\s*\]", epilogue)
            and re.search(r"\[\s*\w+\s*\+\s*8\s*\]", epilogue)
            and re.search(r"\[\s*\w+\s*\+\s*24\s*\]", epilogue)
        )
        if not (has_warp_xor16 or has_smem_tree32):
            errs.append(f"R1_SS_REDUCE: <{vs},{bt}> missing 32-lane warp XOR (offset 16) or 0-shfl `s_red` tree reduction")

        # Collect epilogue-local sub_v aliases (const or never reassigned; shadowing overrides drop stale trust)
        subv_aliases: Set[str] = set(kernel_subv_sources)
        for m_sv in scalar_decl_re.finditer(epilogue):
            is_const = bool(m_sv.group(1))
            alias = m_sv.group(2)
            rhs = _strip_casts_and_parens(m_sv.group(3))
            if rhs in subv_aliases and (is_const or not _is_reassigned_after(epilogue, alias, m_sv.end())):
                subv_aliases.add(alias)
            elif alias in subv_aliases:
                subv_aliases.discard(alias)
        # Drop any non-qualified alias mutated anywhere in epilogue
        for alias in list(subv_aliases):
            if "." not in alias and _is_reassigned_after(epilogue, alias, 0):
                # Allow the single initial declaration `= ...` when it was vetted above; check after declaration
                dm = re.search(
                    rf"\b(?:const\s+)?(?:unsigned\s+int|unsigned|int|int32_t|uint32_t|size_t|std::size_t|auto)\s+{re.escape(alias)}\s*=[^;]+;",
                    epilogue,
                )
                if dm is None or _is_reassigned_after(epilogue, alias, dm.end()):
                    subv_aliases.discard(alias)
        subv_pat = "(?:" + "|".join(re.escape(a) for a in sorted(subv_aliases, key=len, reverse=True)) + ")"

        # Collect trusted ss_out pointer aliases across full pruned body (handles pointer hoisted before `if (tid < ...)`)
        ss_ptr_aliases: Set[str] = set(trusted_ss_sources)
        ptr_decl_re = re.compile(
            r"\b(const\s+)?(?:float\s*\*\s*(?:const\s+)?|auto\s*\*?\s*(?:const\s+)?)(\w+)\s*=\s*([^;]+);"
        )
        for scope_txt in (pruned, epilogue):
            for m_sp in ptr_decl_re.finditer(scope_txt):
                alias = m_sp.group(2)
                rhs = _strip_casts_and_parens(m_sp.group(3))
                if rhs in ss_ptr_aliases and not _is_reassigned_after(scope_txt, alias, m_sp.end()):
                    ss_ptr_aliases.add(alias)

        ss_writes = _find_ss_writes(epilogue, ss_ptr_aliases)
        if not ss_writes:
            errs.append(f"R1_SS_INDEX: <{vs},{bt}> missing array write to `ss_out`")

        # Collect epilogue local scalar expression bindings (e.g. `seg`, `warp`) for index expansion
        ep_var_rhs: Dict[str, str] = {}
        for m_ev in scalar_decl_re.finditer(epilogue):
            is_const = bool(m_ev.group(1))
            vname = m_ev.group(2)
            if vname in subv_aliases:
                continue
            if is_const or not _is_reassigned_after(epilogue, vname, m_ev.end()):
                ep_var_rhs[vname] = m_ev.group(3).strip()
            else:
                ep_var_rhs.pop(vname, None)

        def _expand_index_expr(idx_expr: str) -> str:
            cur = idx_expr
            for _ in range(2):
                for vn, vrhs in ep_var_rhs.items():
                    cur = re.sub(rf"(?<![\w.]){re.escape(vn)}\b", f"({vrhs})", cur)
            return cur

        def _has_subv2(expr: str) -> bool:
            return bool(
                re.search(
                    rf"(?<![\w.])(?:{subv_pat}\s*\*\s*2\b|2\s*\*\s*{subv_pat}(?![\w.])|{subv_pat}\s*<<\s*1\b)",
                    expr,
                )
            )

        def _has_warp(expr: str) -> bool:
            return bool(
                re.search(
                    r"\btid\s*>>\s*5\b|\btid\s*/\s*32\b|\bthreadIdx\.x\s*>>\s*5\b|\bthreadIdx\.x\s*/\s*32\b",
                    expr,
                )
            )

        # Anchor reduction guard check to actual `ss_ptr[...] =` write position(s), not first mention of `ss_out`
        if vs == 2:
            v2_idx_ok = bool(ss_writes) and all(
                _has_subv2(_expand_index_expr(idx_e)) and _has_warp(_expand_index_expr(idx_e))
                for _, idx_e in ss_writes
            )
            if ss_writes and not v2_idx_ok:
                errs.append(
                    "R1_SS_INDEX: V2 (`<2, 512>`) `ss_out[...]` write index must actually consume `sub_v * 2` and warp index (`tid >> 5`)"
                )
            v2_guard_ok = bool(ss_writes) and all(
                any(
                    re.search(r"\btid\s*<\s*64\b|\btid\s*<\s*kRowsPerCta\b", c)
                    for c in _enclosing_if_conds_for_pos(epilogue, wpos)
                )
                for wpos, _ in ss_writes
            )
            if not v2_guard_ok:
                errs.append(
                    "R1_V2_REDUCE_GUARD: V2 (`<2, 512>`) `ss_out` write must be guarded by `tid < 64` (or `tid < kRowsPerCta`)"
                )
        else:
            v4_guard_ok = bool(ss_writes) and all(
                any(
                    re.search(r"\btid\s*<\s*32\b|\btid\s*<\s*kRowsPerCta\b", c)
                    for c in _enclosing_if_conds_for_pos(epilogue, wpos)
                )
                for wpos, _ in ss_writes
            )
            if not v4_guard_ok:
                errs.append(
                    "R1_V4_REDUCE_GUARD: V4 (`<4, 256>`) `ss_out` write must be guarded by `tid < 32` (or `tid < kRowsPerCta`)"
                )
            v4_idx_ok = bool(ss_writes) and all(
                re.search(rf"(?<![\w.]){subv_pat}(?![\w.])", _expand_index_expr(idx_e))
                and not _has_subv2(_expand_index_expr(idx_e))
                and not _has_warp(_expand_index_expr(idx_e))
                for _, idx_e in ss_writes
            )
            if ss_writes and not v4_idx_ok:
                errs.append("R1_SS_INDEX: V4 (`<4, 256>`) `ss_out[...]` write must index directly by `sub_v` (no `* 2` / `tid >> 5`)")

        # Commutative pre-scale MUST be present in BOTH V2 and V4 branches, and epilogue MUST NOT call rsqrtf!
        if "dev_output_gate" not in epilogue:
            errs.append(f"R1_COMMUTATIVE_PRESCALE: <{vs},{bt}> epilogue missing `dev_output_gate(z_val, output_sigmoid)`")
        if "o_norm" not in epilogue:
            errs.append(f"R1_COMMUTATIVE_PRESCALE: <{vs},{bt}> epilogue missing `o_norm` multiplication")
        if re.search(r"\brsqrtf?\s*\(", epilogue):
            errs.append(f"R1_COMMUTATIVE_PRESCALE: <{vs},{bt}> epilogue must NOT compute `rsqrtf` (belongs in wo via commutativity)")

    # Snapshot + final state writeback
    if "snap_state" not in kbody_nostr:
        errs.append("R1_SNAP_STATE: Split-V kernel must support `snap_state` writeback")

    # --- Audit launcher `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN` ---
    ldef = extract_function_def(hip_musa, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN")
    if ldef is None:
        errs.append("R1_LAUNCHER_MISSING: `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN` missing under __MUSA_BUILD__")
    else:
        lbody = strip_comments_and_strings(ldef[1])
        has_v2_launch = bool(
            re.search(
                rf"\b{re.escape(kname)}\s*<\s*2\s*,\s*512(?:\s*,\s*(?:true|false))?(?:\s*,\s*\d+)?\s*>\s*<<<\s*dim3\s*\(\s*[^,]+,\s*2u?\s*\)\s*,\s*512u?\b",
                lbody,
            )
        )
        has_v4_launch = bool(
            re.search(
                rf"\b{re.escape(kname)}\s*<\s*4\s*,\s*256(?:\s*,\s*(?:true|false))?(?:\s*,\s*\d+)?\s*>\s*<<<\s*dim3\s*\(\s*[^,]+,\s*4u?\s*\)\s*,\s*256u?\b",
                lbody,
            )
        )
        if not has_v2_launch:
            errs.append(f"R1_LAUNCHER_GRID: launcher must instantiate `{kname}<2, 512><<<dim3(v_heads, 2), 512, ...>>>`")
        if not has_v4_launch:
            errs.append(f"R1_LAUNCHER_GRID: launcher must instantiate `{kname}<4, 256><<<dim3(v_heads, 4), 256, ...>>>`")
        if not re.search(r"\bv_splits\s*==\s*4\b", lbody) or not re.search(r"\bv_splits\s*==\s*2\b", lbody):
            errs.append("R1_LAUNCHER_GUARD: launcher must explicitly dispatch on `v_splits == 2` and `v_splits == 4`")

    # Non-MUSA build stub check so local CUDA build never gets undefined reference
    if extract_function_def(hip_cuda, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN") is None:
        # Allowed if caller in seams_qwen4.cpp is strictly inside #if defined(__MUSA_BUILD__); still warn only if missing stub AND non-MUSA calls it
        pass

    return errs


def audit_r2_wo_gdn_scale(u4_hpp_src: str, u4_hip_src: str) -> List[str]:
    """Audit R2 on `imma_u4_experts.hpp` and `imma_u4_experts.hip`."""
    errs: List[str] = []

    hpp_clean = strip_comments(u4_hpp_src)
    hpp_musa = eval_preprocessor(hpp_clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    decl = extract_function_decl_params(hpp_musa, "imma_u4_dense_decode_gdn_scale")
    if decl is None:
        errs.append("R2_HEADER_DECL: missing declaration of `imma_u4_dense_decode_gdn_scale` in imma_u4_experts.hpp")
    else:
        for req_tok in ("ss", "eps", "rows", "stream"):
            if not re.search(rf"\b{req_tok}\b", decl):
                errs.append(f"R2_HEADER_DECL: `imma_u4_dense_decode_gdn_scale` declaration missing param `{req_tok}`")

    hip_clean = strip_comments(u4_hip_src)
    hip_musa = eval_preprocessor(hip_clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    # The file-level guard is composite:
    #   #if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    # A kernel is only a real leak if it also survives with MUSA *and* HIP both
    # disabled, so the HIP macros must be known-false in this view; leaving
    # them unknown keeps the composite branch and over-reports (the bug this
    # fixes). Scoped to R2 only: _eval_pp_cond's unknown-macro semantics stay
    # unchanged for every other file.
    hip_non_musa_or_hip = eval_preprocessor(
        hip_clean,
        {"__MUSA_BUILD__": 0, "__MUSACC__": 0, "STRATA_USE_HIP": 0, "__HIP_PLATFORM_AMD__": 0},
    )
    hip_musa_nostr = strip_comments_and_strings(hip_musa)

    # Preserve existing inline_f32_4096_r{1,2,4} kernels
    for r in (1, 2, 4):
        if extract_function_def(hip_musa, f"imma_u4_c64_fw512_sk2_inline_f32_4096_r{r}_kernel") is None:
            errs.append(f"R2_EXISTING_PRESERVED: existing `inline_f32_4096_r{r}_kernel` missing")

    # Audit the 3 pure-addition gdn_scale kernels
    for r in (1, 2, 4):
        kname = f"imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r{r}_kernel"
        if extract_function_def(hip_non_musa_or_hip, kname) is not None:
            errs.append(f"R2_MUSA_GUARD: `{kname}` leaked outside `#if defined(__MUSA_BUILD__)`")
        kdef = extract_function_def(hip_musa, kname)
        if kdef is None:
            errs.append(f"R2_KERNEL_MISSING: `{kname}` missing under __MUSA_BUILD__")
            continue
        kheader, kbody, _, _ = kdef
        kbody_nostr = strip_comments_and_strings(kbody)
        expanded = collect_called_device_helpers(hip_musa_nostr, kbody_nostr)

        if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", kheader):
            errs.append(f"R2_LAUNCH_BOUNDS: `{kname}` must use `__launch_bounds__(512, 2)`")

        smem_b, _ = estimate_static_smem_bytes(kbody_nostr, {"kHeadDim": 128})
        if smem_b == 0:
            errs.append(f"R2_SMEM_LIMIT: `{kname}` failed static SMEM parse (0 B)")
        elif smem_b > 2048:
            errs.append(f"R2_SMEM_LIMIT: `{kname}` static SMEM = {smem_b} B > 2,048 B budget")

        # Forbidden operations
        if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", expanded):
            errs.append(f"R2_ZERO_ATOMIC: `{kname}` contains forbidden `atomic*`")
        if re.search(r"\b__musa_barrier_slc\b", expanded):
            errs.append(f"R2_ZERO_SLC_BARRIER: `{kname}` contains forbidden `__musa_barrier_slc`")
        if re.search(r"\b__shfl_down(?:_sync)?\s*\(", expanded):
            errs.append(f"R2_NO_SHFL_DOWN: `{kname}` contains forbidden `__shfl_down[_sync]`")
        if re.search(r"\b(?:__expf|expf|dev_output_gate)\s*\(", expanded):
            errs.append(f"R2_NO_REDUNDANT_EXPF: `{kname}` must NOT compute `expf`/`__expf`/`dev_output_gate` (1x in GDN!)")

        # Head mapping: h0 = tid >> 5 (or tid / 32), second half = 16 + h0 (or h0 + 16), never tid >> 4
        if re.search(r"\b(?:tid|threadIdx\.x)\s*>>\s*4\b|\b(?:tid|threadIdx\.x)\s*/\s*16\b", kbody_nostr):
            errs.append(f"R2_HEAD_MAPPING: `{kname}` uses wrong head stride `tid >> 4` (/16); must be `tid >> 5` (32 threads = 128 floats = 1 head)")
        m_h0 = re.search(
            r"\b(?:const\s+)?int\s+(\w+)\s*=\s*(?:int\s*\()?\s*(?:tid|threadIdx\.x)\s*\)?\s*(?:>>\s*5|/\s*32)\b",
            kbody_nostr,
        )
        h0_inline = bool(re.search(r"(?:tid|threadIdx\.x)\s*(?:>>\s*5|/\s*32)", kbody_nostr))
        if m_h0 is None and not h0_inline:
            errs.append(f"R2_HEAD_MAPPING: `{kname}` missing warp-uniform `h0 = tid >> 5` (or `/ 32`) head index")
        h0_name = m_h0.group(1) if m_h0 else None
        if h0_name:
            has_plus16 = bool(
                re.search(
                    rf"\b(?:16\s*\+\s*{re.escape(h0_name)}|{re.escape(h0_name)}\s*\+\s*16|16\s*\|\s*{re.escape(h0_name)}|{re.escape(h0_name)}\s*\|\s*16)\b",
                    kbody_nostr,
                )
            )
        else:
            has_plus16 = bool(
                re.search(r"(?:16\s*\+\s*\(\s*(?:tid|threadIdx\.x)\s*>>\s*5\s*\)|\(\s*(?:tid|threadIdx\.x)\s*>>\s*5\s*\)\s*\+\s*16)", kbody_nostr)
            )
        if not has_plus16:
            errs.append(f"R2_HEAD_MAPPING: `{kname}` missing second-half head index `16 + h0` for `v1 = x4[512 + tid]`")

        # Multi-row ss row stride: 32 float4s per row (or 128 floats per row)
        if r >= 2:
            if not re.search(r"\*\s*32u?\b|\*\s*128u?\b|<<\s*5\b", kbody_nostr):
                errs.append(f"R2_SS_ROW_STRIDE: `{kname}` missing per-row `ss` stride (32 float4s / 128 floats per row)")

        # RMS formula: pairwise sum of 4 components, / 128.0f (or * (1.0f/128.0f) or * 0.0078125f), + eps, rsqrtf
        has_4comp = all(comp in expanded for comp in (".x", ".y", ".z", ".w"))
        has_div128 = bool(
            re.search(r"/\s*128(?:\.0f?)?\b|\*\s*\(\s*1\.0f?\s*/\s*128(?:\.0f?)?\s*\)|\*\s*0\.0078125f?\b", expanded)
        )
        has_eps = bool(re.search(r"\+\s*eps\b|\beps\s*\+", expanded))
        has_rsqrt = bool(re.search(r"\brsqrtf\s*\(", expanded))
        if not (has_4comp and has_div128 and has_eps and has_rsqrt):
            errs.append(
                f"R2_RMS_FORMULA: `{kname}` incomplete inv_rms formula "
                f"(4comp={has_4comp}, div128={has_div128}, +eps={has_eps}, rsqrtf={has_rsqrt})"
            )

        # Must scale v0 and v1 BEFORE computing row_amax (check ordering in kbody_nostr)
        rsqrt_pos = kbody_nostr.find("rsqrtf")
        if rsqrt_pos < 0:
            # May be inside helper call; look for helper invocation before u4_block_max_512_shfl
            amax_pos = kbody_nostr.find("u4_block_max_512_shfl")
            if amax_pos < 0:
                errs.append(f"R2_SCALE_ORDER: `{kname}` missing `u4_block_max_512_shfl`")
        else:
            amax_pos = kbody_nostr.find("u4_block_max_512_shfl")
            if amax_pos >= 0 and rsqrt_pos > amax_pos:
                errs.append(f"R2_SCALE_ORDER: `{kname}` computes `rsqrtf` AFTER `u4_block_max_512_shfl` (must scale v0/v1 BEFORE amax!)")

        # Convergent syncthreads
        div_s = find_divergent_syncthreads(kbody_nostr)
        if div_s:
            errs.append(f"R2_CONVERGENT_SYNC: `{kname}` divergent `__syncthreads()`: " + "; ".join(div_s))

    # --- Audit dispatcher `imma_u4_dense_decode_gdn_scale` ---
    ddef = extract_function_def(hip_musa, "imma_u4_dense_decode_gdn_scale")
    if ddef is None:
        errs.append("R2_DISPATCH_MISSING: `imma_u4_dense_decode_gdn_scale` missing under __MUSA_BUILD__")
        return errs
    dbody = strip_comments_and_strings(ddef[1])

    # Required admission guards (supports both separate `& 15u` and combined bitwise-OR `(ptrA | ptrB) & 15u`)
    def _has_align16(body_txt: str, ptr_pat: str) -> bool:
        if re.search(rf"{ptr_pat}\s*\)\s*(?:&\s*(?:15u?|0x[fF]u?)|%\s*16u?)", body_txt):
            return True
        # Combined bitwise OR expression: `(uintptr_t(a) | uintptr_t(b)) & 15u`
        for cm in re.finditer(r"[^\n;]*&\s*(?:15u?|0x[fF]u?)", body_txt):
            expr = cm.group(0)
            if re.search(ptr_pat, expr) and ("uintptr_t" in expr or "reinterpret_cast" in expr):
                return True
        return False

    guard_checks = [
        ("is_u3", r"\bw\.is_u3\b"),
        ("rows_1_4", r"\brows\s*<\s*1\b|\brows\s*>=\s*1\b"),
        ("rows_max_4", r"\brows\s*>\s*4\b|\brows\s*<=\s*4\b"),
        ("n_in_4096", r"\bw\.n_in\s*(?:!=|==)\s*4096\b"),
        ("n_pad_1024", r"\bn_pad\s*(?:<|>=)\s*1024\b"),
    ]
    for gname, pat in guard_checks:
        if not re.search(pat, dbody):
            errs.append(f"R2_DISPATCH_GUARDS: `imma_u4_dense_decode_gdn_scale` missing guard `{gname}`")
    if not _has_align16(dbody, r"\bx_scaled\b"):
        errs.append("R2_DISPATCH_GUARDS: `imma_u4_dense_decode_gdn_scale` missing guard `x_align16`")
    if not _has_align16(dbody, r"\bss\b"):
        errs.append("R2_DISPATCH_GUARDS: `imma_u4_dense_decode_gdn_scale` missing guard `ss_align16`")

    # Grid launches: r1 -> n_pad/32, r2 -> n_pad/32 (64x512T SK4!), r4 -> n_pad/64 (32x512T SK2)
    if not re.search(
        r"imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel\s*<<<\s*n_pad\s*/\s*32\s*,\s*512\b",
        dbody,
    ):
        errs.append("R2_DISPATCH_GRID: r1 must launch `<<<n_pad / 32, 512, ...>>>` (64x512T SK4)")
    if not re.search(
        r"imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel\s*<<<\s*n_pad\s*/\s*32\s*,\s*512\b",
        dbody,
    ):
        errs.append("R2_DISPATCH_GRID: r2 must launch `<<<n_pad / 32, 512, ...>>>` (64x512T SK4, preserving M10-P)")
    if not re.search(
        r"imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel\s*<<<\s*n_pad\s*/\s*64\s*,\s*512\b",
        dbody,
    ):
        errs.append("R2_DISPATCH_GRID: r4 must launch `<<<n_pad / 64, 512, ...>>>` (32x512T SK2)")

    return errs


def audit_r3_abi_and_seams(
    gdn_hpp_src: str,
    gdn_hip_src: str,
    seams_qwen4_src: str,
    moe_seams_src: str,
) -> List[str]:
    """Audit R3 L2 acyclic C ABI, grouped-moe exports, and seams_qwen4.cpp integration."""
    errs: List[str] = []

    # 1. L2 Acyclic rule: leapquant-v3 must NEVER #include grouped-moe headers
    for fname, src in (
        ("gdn_leap_gpu.hpp", gdn_hpp_src),
        ("gdn_leap.hip", gdn_hip_src),
        ("seams_qwen4.cpp", seams_qwen4_src),
    ):
        clean = strip_comments(src)
        for inc in re.finditer(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', clean, re.M):
            hdr = inc.group(1)
            if any(bad in hdr for bad in ("grouped-moe", "grouped_moe", "imma_u4", "imma_repack")):
                errs.append(f"R3_L2_ACYCLIC: forbidden include `{hdr}` inside `{fname}`")

    # 2. grouped-moe/src/seams.cpp C ABI exports & shared admission
    ms_clean = strip_comments(moe_seams_src)
    ms_musa = eval_preprocessor(ms_clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    for sym in ("herd_imma_has_u4_gdn_scale_wo", "herd_imma_u4_dense_gdn_scale_decode"):
        fdef = extract_function_def(ms_musa, sym)
        if fdef is None:
            errs.append(f"R3_EXPORT_MISSING: `{sym}` missing in grouped-moe/src/seams.cpp")
            continue
        fhdr, fbody, _, _ = fdef
        if 'extern "C"' not in fhdr:
            errs.append(f"R3_EXPORT_VIS: `{sym}` must be `extern \"C\"`")
        if 'visibility("default")' not in fhdr:
            errs.append(f"R3_EXPORT_VIS: `{sym}` must carry `__attribute__((visibility(\"default\")))`")

        # Collect body + any helper called inside (e.g. resolve_u4_gdn_scale_wo)
        comb = fbody
        for cm in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", fbody):
            hname = cm.group(1)
            if hname in ("if", "return", "static_cast", "reinterpret_cast"):
                continue
            hdef = extract_function_def(ms_musa, hname)
            if hdef is not None:
                comb += "\n" + hdef[1]
        comb_nostr = strip_comments_and_strings(comb)
        for req_name, pat in (
            ("tp2_guard", r"\btp2_lookup_dense\s*\("),
            ("u4_lookup", r"\bimma_lookup_u4_dense\s*\("),
            ("not_u3", r"->is_u3\b"),
            ("smooth_off_0", r"->smooth_off\b"),
            ("n_in_4096", r"\bn_in\s*(?:!=|==)\s*4096\b|->n_in\s*(?:!=|==)\s*4096\b"),
            ("n_out_1024", r"\bn_out\s*(?:<|>=)\s*1024\b"),
            ("rows_1_4", r"\brows\s*(?:<|>=)\s*1\b"),
            ("rows_max_4", r"\brows\s*(?:>|<=)\s*4\b"),
        ):
            if not re.search(pat, comb_nostr):
                errs.append(f"R3_SEAMS_RESOLVE_GUARDS: `{sym}` missing admission check `{req_name}`")
        if sym == "herd_imma_u4_dense_gdn_scale_decode":
            if "imma_u4_dense_decode_gdn_scale" not in comb_nostr:
                errs.append("R3_EXPORT_CALL: `herd_imma_u4_dense_gdn_scale_decode` must call `imma_u4_dense_decode_gdn_scale`")

    # 3. seams_qwen4.cpp weak declarations + dlsym
    sq_clean = strip_comments(seams_qwen4_src)
    sq_musa = eval_preprocessor(sq_clean, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    sq_cuda = eval_preprocessor(sq_clean, {"__MUSA_BUILD__": 0, "__MUSACC__": 0})

    for sym in ("herd_imma_has_u4_gdn_scale_wo", "herd_imma_u4_dense_gdn_scale_decode"):
        # Weak decl under __MUSA_BUILD__
        m_w = re.search(
            rf'extern\s+"C"[^;]*\b{sym}\b[^;]*;',
            sq_musa,
            re.S,
        )
        if m_w is None or "__attribute__((weak))" not in m_w.group(0):
            errs.append(f"R3_WEAK_DECL: `{sym}` must have `extern \"C\" __attribute__((weak))` decl under __MUSA_BUILD__")
        if re.search(rf'\b{sym}\b', sq_cuda):
            errs.append(f"R3_MUSA_GUARD: `{sym}` referenced outside `#if defined(__MUSA_BUILD__)` in seams_qwen4.cpp")
        if f'"{sym}"' not in sq_musa or "dlsym" not in sq_musa:
            errs.append(f"R3_DLSYM_FALLBACK: `{sym}` must support `dlsym(RTLD_DEFAULT, \"{sym}\")` fallback")

    # 4. Env parser semantic audit
    env_errs, _ = eval_vsplit_wo_env_parser(seams_qwen4_src)
    errs.extend(env_errs)

    # 5. seams_qwen4.cpp gdn() integration checks
    gdn_def = extract_function_def(sq_musa, "gdn")
    if gdn_def is None:
        errs.append("R3_GDN_FN_MISSING: `gdn` function missing in seams_qwen4.cpp")
        return errs
    gbody = gdn_def[1]
    gbody_nostr = strip_comments_and_strings(gbody)

    # Must call leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN
    if "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN" not in gbody_nostr:
        errs.append("R3_WIRE_SPLITV_CALL: `gdn()` does not invoke `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN`")

    # Zero heap/device allocation in gdn()
    if re.search(r"\b(?:cudaMalloc|musaMalloc|hipMalloc|malloc|calloc|new\s+float)\b", gbody_nostr):
        errs.append("R3_ZERO_ALLOC: forbidden dynamic allocation (`cudaMalloc`/`malloc`) in `gdn()`; must reuse `e->q8_`")

    # Narrow into the `if (fused_ok)` block to inspect Split-V gate & fallback preservation
    m_fo = re.search(r"\bif\s*\(\s*fused_ok\s*\)\s*\{", gbody_nostr)
    if m_fo is None:
        errs.append("R3_FUSED_OK_MISSING: `if (fused_ok)` block missing in `gdn()`")
        return errs
    fo_lb = m_fo.end() - 1
    fo_rb = find_matching(gbody_nostr, fo_lb, "{", "}")
    fo_blk = gbody_nostr[fo_lb + 1 : fo_rb] if fo_rb > fo_lb else ""

    # Scratch & geometry gates inside fused_ok or its helper
    fo_expanded = fo_blk
    for cm in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", fo_blk):
        fn = cm.group(1)
        if fn in ("if", "return", "reinterpret_cast", "static_cast", "int"):
            continue
        fd = extract_function_def(sq_musa, fn)
        if fd is not None:
            fo_expanded += "\n" + strip_comments_and_strings(fd[1])

    def _has_align16_expr(body_txt: str, ptr_pat: str) -> bool:
        if re.search(rf"{ptr_pat}\s*\)\s*(?:&\s*(?:15u?|0x[fF]u?)|%\s*16u?)", body_txt):
            return True
        for cm in re.finditer(r"[^\n;]*&\s*(?:15u?|0x[fF]u?)", body_txt):
            expr = cm.group(0)
            if re.search(ptr_pat, expr) and ("uintptr_t" in expr or "reinterpret_cast" in expr):
                return True
        return False

    for gname, pat in (
        ("raw_wo_q8_null", r"\braw_wo_q8\s*==\s*nullptr\b|!\s*raw_wo_q8\b"),
        ("v_heads_32", r"->v_heads_\s*==\s*32\b"),
        ("q8_nonnull", r"->q8_\s*!=\s*nullptr\b|\be->q8_\b"),
        ("q8_as_ss_buf", r"reinterpret_cast\s*<\s*float\s*\*\s*>\s*\(\s*e->q8_\s*\)|static_cast\s*<\s*float\s*\*\s*>\s*\(\s*e->q8_\s*\)"),
    ):
        if not re.search(pat, fo_expanded):
            errs.append(f"R3_Q8_SCRATCH_GUARD: missing guard `{gname}` before reusing `e->q8_` as `ss_buf`")
    if not _has_align16_expr(fo_expanded, r"->q8_"):
        errs.append("R3_Q8_SCRATCH_GUARD: missing guard `q8_align16` before reusing `e->q8_` as `ss_buf`")
    if not _has_align16_expr(fo_expanded, r"->gated_"):
        errs.append("R3_Q8_SCRATCH_GUARD: missing guard `gated_align16` before reusing `e->q8_` as `ss_buf`")

    # Post-state failure MUST be fail-closed (abort) and then `return;` so it NEVER falls through to e->lin(b.wo)
    splitv_idx = fo_blk.find("leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN")
    if splitv_idx >= 0:
        # Locate enclosing if-block around splitv call
        d = 0
        s_lb = -1
        for p in range(splitv_idx, -1, -1):
            if fo_blk[p] == "}":
                d += 1
            elif fo_blk[p] == "{":
                if d == 0:
                    s_lb = p
                    break
                d -= 1
        s_rb = find_matching(fo_blk, s_lb, "{", "}") if s_lb >= 0 else -1
        splitv_blk = fo_blk[s_lb + 1 : s_rb] if s_rb > s_lb else ""
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", splitv_blk):
            errs.append(
                "R3_POST_STATE_FAIL_CLOSED: after `state_only_splitv_scaled_rN` mutates `b.s`, "
                "`u4_gdn_scale_decode` failure must fail-closed via `std::abort()` (never silent fallback!)"
            )
        if not re.search(r"\breturn\s*;", splitv_blk):
            errs.append("R3_POST_STATE_FAIL_CLOSED: Split-V branch must `return;` before legacy `state_only_r1`/`rN` fallback")

    # Fallback preservation (m1_o07 & m4b_o07 compatibility)
    for req_fb in (
        "leap_q4_gdn_raw_fp16_state_only_r1",
        "leap_q4_gdn_raw_fp16_state_only_rN",
        "e->lin(b.wo",
    ):
        if req_fb not in fo_blk:
            errs.append(f"R3_FALLBACK_PRESERVED: legacy fallback `{req_fb}` missing from `if (fused_ok)` block")

    return errs


def audit_all_files(sources: Dict[str, str]) -> List[str]:
    errs: List[str] = []
    errs.extend(audit_r1_gdn_splitv(sources["gdn_hpp"], sources["gdn_hip"]))
    errs.extend(audit_r2_wo_gdn_scale(sources["u4_hpp"], sources["u4_hip"]))
    errs.extend(
        audit_r3_abi_and_seams(
            sources["gdn_hpp"],
            sources["gdn_hip"],
            sources["seams_qwen4"],
            sources["moe_seams"],
        )
    )
    return errs


# =============================================================================
# 4. IEEE-754 FP32 / FP16 Bit-Exact Numerical Oracle & CCT Simulator (R4)
# =============================================================================

_F32_STRUCT = struct.Struct("<f")
_U32_STRUCT = struct.Struct("<I")
_F16_STRUCT = struct.Struct("<e")
_U16_STRUCT = struct.Struct("<H")


def f32(x: float) -> float:
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(x))[0]


def f32_bits(x: float) -> int:
    return _U32_STRUCT.unpack(_F32_STRUCT.pack(x))[0]


def f16_bits(x: float) -> int:
    """Round float to IEEE-754 binary16 bit pattern (clamped to finite range on overflow like __float2half)."""
    x32 = _F32_STRUCT.unpack(_F32_STRUCT.pack(x))[0]
    if math.isnan(x32):
        return 0x7E00
    if x32 > 65504.0:
        return 0x7BFF
    if x32 < -65504.0:
        return 0xFBFF
    return _U16_STRUCT.unpack(_F16_STRUCT.pack(x32))[0]


def f16_to_f32(bits: int) -> float:
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(_F16_STRUCT.unpack(_U16_STRUCT.pack(bits))[0]))[0]


def f32_add(a: float, b: float) -> float:
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(a + b))[0]


def f32_mul(a: float, b: float) -> float:
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(a * b))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(a * b + c))[0]


def f32_rsqrt(x: float) -> float:
    x32 = f32(x)
    if x32 == 0.0:
        return float("inf")
    if x32 < 0.0:
        return float("nan")
    return f32(1.0 / math.sqrt(x32))


def f32_dev_output_gate(z: float, output_sigmoid: bool) -> float:
    z32 = f32(z)
    # Prevent Python OverflowError for extreme negative z while matching IEEE expf(+inf) -> sig=0
    if z32 < -88.0:
        sig = 0.0
    elif z32 > 88.0:
        sig = 1.0
    else:
        sig = f32(1.0 / f32(1.0 + f32(math.exp(-z32))))
    return sig if output_sigmoid else f32_mul(z32, sig)


def ulp_diff_f32(a: float, b: float) -> int:
    if math.isnan(a) or math.isnan(b):
        return 1 << 30
    if math.isinf(a) or math.isinf(b):
        return 0 if a == b else (1 << 30)
    if a == 0.0 and b == 0.0:
        return 0
    ia = f32_bits(a)
    ib = f32_bits(b)
    # Map IEEE-754 sign-magnitude to monotonic ordered integer
    oa = (ia ^ 0x80000000) if (ia & 0x80000000) == 0 else (0xFFFFFFFF - ia)
    ob = (ib ^ 0x80000000) if (ib & 0x80000000) == 0 else (0xFFFFFFFF - ib)
    return abs(oa - ob)


def u4_quantize_u8(val: float, inv: float) -> int:
    # Matches u4_pack4_u8: q = clamp(rint(val * inv), -127, 127) + 128
    scaled = f32_mul(val, inv)
    if math.isnan(scaled):
        return 128
    # Python round() is round-to-nearest-even, matching CUDA/MUSA rintf()
    q = int(round(scaled))
    if q < -127:
        q = -127
    elif q > 127:
        q = 127
    return q + 128


def _l2_normalize_k128(vec: List[float]) -> List[float]:
    ss = 0.0
    for v in vec:
        ss = f32_add(ss, f32_mul(v, v))
    inv = f32_rsqrt(f32_add(ss, 1e-6))
    return [f32_mul(v, inv) for v in vec]


@dataclass
class GdnSimInputs:
    rows: int
    v_heads: int
    k_heads: int
    s_dim: int
    eps: float
    output_sigmoid: bool
    snap_bits: int
    q: List[List[List[float]]]       # [rows][k_heads][128]
    k: List[List[List[float]]]       # [rows][k_heads][128]
    v: List[List[List[float]]]       # [rows][v_heads][128]
    z: List[List[List[float]]]       # [rows][v_heads][128]
    alpha: List[List[float]]         # [rows][v_heads]
    beta: List[List[float]]          # [rows][v_heads]
    o_norm: List[float]              # [128]
    state0: List[List[List[int]]]    # [v_heads][128][128] uint16 FP16 bits


def _make_gdn_inputs(
    seed: int,
    rows: int,
    output_sigmoid: bool,
    regime: str,
    snap_bits: int,
    v_heads: int = 32,
    k_heads: int = 4,
    s_dim: int = 128,
    eps: float = 1e-6,
) -> GdnSimInputs:
    rng = random.Random(seed)
    q = [[[f32(rng.uniform(-0.8, 0.8)) for _ in range(s_dim)] for _ in range(k_heads)] for _ in range(rows)]
    k = [[[f32(rng.uniform(-0.8, 0.8)) for _ in range(s_dim)] for _ in range(k_heads)] for _ in range(rows)]
    v = [[[f32(rng.uniform(-1.0, 1.0)) for _ in range(s_dim)] for _ in range(v_heads)] for _ in range(rows)]
    z = [[[f32(rng.uniform(-2.0, 2.0)) for _ in range(s_dim)] for _ in range(v_heads)] for _ in range(rows)]
    alpha = [[f32(rng.uniform(0.5, 0.98)) for _ in range(v_heads)] for _ in range(rows)]
    beta = [[f32(rng.uniform(0.05, 0.5)) for _ in range(v_heads)] for _ in range(rows)]
    o_norm = [f32(rng.uniform(0.4, 2.5)) for _ in range(s_dim)]
    state0 = [[[f16_bits(rng.uniform(-0.25, 0.25)) for _ in range(s_dim)] for _ in range(s_dim)] for _ in range(v_heads)]

    if regime == "zero_row":
        for t in range(rows):
            for h in range(v_heads):
                v[t][h] = [0.0] * s_dim
                alpha[t][h] = 0.0
                beta[t][h] = 0.0
        for h in range(v_heads):
            for r in range(s_dim):
                state0[h][r] = [0] * s_dim
    elif regime == "high_dr_heads":
        # Deliberately give every head h a wildly different scale (10^-3 .. 10^2) so
        # any head-index bug (tid >> 4, missing +16, seg drop) explodes massively!
        for t in range(rows):
            for h in range(v_heads):
                scale = 2.0 ** (((h * 7 + t * 3) % 13) - 6)
                v[t][h] = [f32(rng.uniform(-1.0, 1.0) * scale) for _ in range(s_dim)]
                # Also make the 4x32-row chunks inside each head unequal in energy
                for seg in range(4):
                    seg_scale = 0.25 * (seg + 1)
                    for i in range(seg * 32, (seg + 1) * 32):
                        v[t][h][i] = f32(v[t][h][i] * seg_scale)
    elif regime == "extreme_z":
        for t in range(rows):
            for h in range(v_heads):
                for i in range(s_dim):
                    if i % 4 == 0:
                        z[t][h][i] = f32(-60.0)
                    elif i % 4 == 1:
                        z[t][h][i] = f32(60.0)
                    elif i % 4 == 2:
                        z[t][h][i] = f32(-1e-4)
                    else:
                        z[t][h][i] = f32(rng.uniform(-8.0, 8.0))
    elif regime == "tiny_eps_floor":
        for h in range(v_heads):
            for r in range(s_dim):
                state0[h][r] = [0] * s_dim
        for t in range(rows):
            for h in range(v_heads):
                v[t][h] = [0.0] * s_dim
                v[t][h][(h * 3 + t) % s_dim] = f32(1e-5)
    elif regime == "mixed_zero_active":
        for t in range(rows):
            if t % 2 == 0:
                for h in range(v_heads):
                    v[t][h] = [0.0] * s_dim
                    alpha[t][h] = 0.0
                    beta[t][h] = 0.0
        for h in range(v_heads):
            for r in range(s_dim):
                state0[h][r] = [0] * s_dim

    return GdnSimInputs(rows, v_heads, k_heads, s_dim, eps, output_sigmoid, snap_bits, q, k, v, z, alpha, beta, o_norm, state0)


def _gdn_row_update_4t(
    row_fp16: List[int], k_norm: List[float], q_norm: List[float], dc: float, bt: float, v_val: float
) -> Tuple[List[int], float]:
    """Exact baseline 4-thread/row (4x uint4 = 32 fp16/thread) GDN row step matching head32_512."""
    kv_t = [0.0] * 4
    for g in range(4):
        acc = 0.0
        for base in (g * 8, (4 + g) * 8, (8 + g) * 8, (12 + g) * 8):
            for j in range(8):
                w = f16_to_f32(row_fp16[base + j])
                acc = f32_fma(f32_mul(w, dc), k_norm[base + j], acc)
        kv_t[g] = acc
    p2 = [f32_add(kv_t[g], kv_t[g ^ 2]) for g in range(4)]
    kv_sum = f32_add(p2[0], p2[1])
    delta = f32_mul(bt, f32_add(v_val, -kv_sum))

    new_row = [0] * 128
    o_t = [0.0] * 4
    for g in range(4):
        o_acc = 0.0
        for base in (g * 8, (4 + g) * 8, (8 + g) * 8, (12 + g) * 8):
            for j in range(8):
                w = f16_to_f32(row_fp16[base + j])
                nw = f32_fma(delta, k_norm[base + j], f32_mul(w, dc))
                hb = f16_bits(nw)
                new_row[base + j] = hb
                o_acc = f32_fma(f16_to_f32(hb), q_norm[base + j], o_acc)
        o_t[g] = o_acc
    q2 = [f32_add(o_t[g], o_t[g ^ 2]) for g in range(4)]
    o_val = f32_add(q2[0], q2[1])
    return new_row, o_val


def _gdn_row_update_8t(
    row_fp16: List[int], k_norm: List[float], q_norm: List[float], dc: float, bt: float, v_val: float
) -> Tuple[List[int], float]:
    """Exact 8-thread/row (2x uint4 = 16 fp16/thread) GDN row step matching Split-V V2 & V4."""
    kv_t = [0.0] * 8
    for g in range(8):
        acc = 0.0
        for base in (g * 8, (8 + g) * 8):
            for j in range(8):
                w = f16_to_f32(row_fp16[base + j])
                acc = f32_fma(f32_mul(w, dc), k_norm[base + j], acc)
        kv_t[g] = acc
    p4 = [f32_add(kv_t[g], kv_t[g ^ 4]) for g in range(8)]
    p2 = [f32_add(p4[g], p4[g ^ 2]) for g in range(8)]
    kv_sum = f32_add(p2[0], p2[1])
    delta = f32_mul(bt, f32_add(v_val, -kv_sum))

    new_row = [0] * 128
    o_t = [0.0] * 8
    for g in range(8):
        o_acc = 0.0
        for base in (g * 8, (8 + g) * 8):
            for j in range(8):
                w = f16_to_f32(row_fp16[base + j])
                nw = f32_fma(delta, k_norm[base + j], f32_mul(w, dc))
                hb = f16_bits(nw)
                new_row[base + j] = hb
                o_acc = f32_fma(f16_to_f32(hb), q_norm[base + j], o_acc)
        o_t[g] = o_acc
    q4 = [f32_add(o_t[g], o_t[g ^ 4]) for g in range(8)]
    q2 = [f32_add(q4[g], q4[g ^ 2]) for g in range(8)]
    o_val = f32_add(q2[0], q2[1])
    return new_row, o_val


def _warp_xor_sum32(vals: Sequence[float]) -> float:
    """Exact 32-lane __shfl_xor_sync(16, 8, 4, 2, 1) reduction."""
    assert len(vals) == 32
    cur = [f32(v) for v in vals]
    for off in (16, 8, 4, 2, 1):
        cur = [f32_add(cur[i], cur[i ^ off]) for i in range(32)]
    return cur[0]


def _make_o_vec_32heads(
    seed: int, rows: int, regime: str, v_heads: int = 32, s_dim: int = 128
) -> Tuple[List[List[List[float]]], List[List[List[float]]], List[float]]:
    """Fast exact 4096-dim (32 heads x 128) post-state `o_vec`, `z`, `o_norm` generator for full-width CCT."""
    rng = random.Random(seed)
    o_vec = [[[f32(rng.uniform(-1.2, 1.2)) for _ in range(s_dim)] for _ in range(v_heads)] for _ in range(rows)]
    z = [[[f32(rng.uniform(-2.5, 2.5)) for _ in range(s_dim)] for _ in range(v_heads)] for _ in range(rows)]
    o_norm = [f32(rng.uniform(0.4, 2.5)) for _ in range(s_dim)]

    if regime == "zero_row":
        o_vec = [[[0.0] * s_dim for _ in range(v_heads)] for _ in range(rows)]
    elif regime == "high_dr_heads":
        for t in range(rows):
            for h in range(v_heads):
                scale = 2.0 ** (((h * 7 + t * 3) % 13) - 6)
                for seg in range(4):
                    seg_scale = 0.25 * (seg + 1) * scale
                    for i in range(seg * 32, (seg + 1) * 32):
                        o_vec[t][h][i] = f32(rng.uniform(-1.0, 1.0) * seg_scale)
    elif regime == "extreme_z":
        for t in range(rows):
            for h in range(v_heads):
                for i in range(s_dim):
                    if i % 4 == 0:
                        z[t][h][i] = f32(-60.0)
                    elif i % 4 == 1:
                        z[t][h][i] = f32(60.0)
                    elif i % 4 == 2:
                        z[t][h][i] = f32(-1e-4)
                    else:
                        z[t][h][i] = f32(rng.uniform(-8.0, 8.0))
    elif regime == "tiny_eps_floor":
        for t in range(rows):
            for h in range(v_heads):
                o_vec[t][h] = [0.0] * s_dim
                o_vec[t][h][(h * 3 + t) % s_dim] = f32(1e-5)
    elif regime == "mixed_zero_active":
        for t in range(rows):
            if t % 2 == 0:
                o_vec[t] = [[0.0] * s_dim for _ in range(v_heads)]
    return o_vec, z, o_norm


def simulate_epilogue_baseline(
    o_vec: List[List[List[float]]],
    z: List[List[List[float]]],
    o_norm: List[float],
    eps: float,
    output_sigmoid: bool,
) -> Tuple[List[List[float]], List[List[List[float]]]]:
    """Baseline head32_512 epilogue: 4x32-row XOR ss + `(((o * inv_rms) * o_norm) * gate(z))`."""
    rows = len(o_vec)
    v_heads = len(o_vec[0])
    s_dim = len(o_vec[0][0])
    gated = [[0.0] * (v_heads * s_dim) for _ in range(rows)]
    ss_ref = [[[0.0] * 4 for _ in range(v_heads)] for _ in range(rows)]
    for t in range(rows):
        for h in range(v_heads):
            ov = o_vec[t][h]
            for seg in range(4):
                ss_ref[t][h][seg] = _warp_xor_sum32([f32_mul(ov[seg * 32 + i], ov[seg * 32 + i]) for i in range(32)])
            s01 = f32_add(ss_ref[t][h][0], ss_ref[t][h][1])
            s23 = f32_add(ss_ref[t][h][2], ss_ref[t][h][3])
            inv_rms = f32_rsqrt(f32_add(f32_mul(f32_add(s01, s23), f32(1.0 / 128.0)), eps))
            base = h * s_dim
            for r in range(s_dim):
                gated[t][base + r] = f32_mul(
                    f32_mul(f32_mul(ov[r], inv_rms), o_norm[r]),
                    f32_dev_output_gate(z[t][h][r], output_sigmoid),
                )
    return gated, ss_ref


def simulate_epilogue_splitv(
    o_vec: List[List[List[float]]],
    z: List[List[List[float]]],
    o_norm: List[float],
    output_sigmoid: bool,
    v_splits: int,
    *,
    bug_seg_missing_subv: bool = False,
) -> Tuple[List[List[float]], List[List[List[float]]]]:
    """Split-V V2/V4 epilogue: emits partial `ss_out` and commutative pre-scaled `(o * o_norm) * gate(z)`."""
    assert v_splits in (2, 4)
    rows = len(o_vec)
    v_heads = len(o_vec[0])
    s_dim = len(o_vec[0][0])
    rows_per_cta = s_dim // v_splits
    out_scaled = [[0.0] * (v_heads * s_dim) for _ in range(rows)]
    ss_out = [[[0.0] * 4 for _ in range(v_heads)] for _ in range(rows)]
    for t in range(rows):
        for h in range(v_heads):
            ov = o_vec[t][h]
            for sub_v in range(v_splits):
                r_base = sub_v * rows_per_cta
                s_v = ov[r_base : r_base + rows_per_cta]
                if v_splits == 2:
                    for w in range(2):
                        sq = [f32_mul(s_v[w * 32 + i], s_v[w * 32 + i]) for i in range(32)]
                        seg = w if bug_seg_missing_subv else (sub_v * 2 + w)
                        ss_out[t][h][seg] = _warp_xor_sum32(sq)
                else:
                    sq = [f32_mul(s_v[i], s_v[i]) for i in range(32)]
                    ss_out[t][h][sub_v] = _warp_xor_sum32(sq)
                base = h * s_dim + r_base
                for lr in range(rows_per_cta):
                    r = r_base + lr
                    out_scaled[t][base + lr] = f32_mul(
                        f32_mul(s_v[lr], o_norm[r]),
                        f32_dev_output_gate(z[t][h][r], output_sigmoid),
                    )
    return out_scaled, ss_out


def simulate_gdn_state_recurrence(
    inp: GdnSimInputs, mode: str
) -> Tuple[List[List[List[float]]], List[List[List[int]]], Dict[int, List[List[List[int]]]]]:
    """Full 128x128 FP16 state recurrence simulator for `4t` (baseline), `8t_v2`, and `8t_v4`."""
    state = [[row[:] for row in h] for h in inp.state0]
    snaps: Dict[int, List[List[List[int]]]] = {}
    o_all = [[[0.0] * inp.s_dim for _ in range(inp.v_heads)] for _ in range(inp.rows)]
    hk_ratio = inp.v_heads // inp.k_heads
    inv_sqrt_d = f32_rsqrt(float(inp.s_dim))
    v_splits = 1 if mode == "4t" else (2 if mode == "8t_v2" else 4)
    rows_per_cta = inp.s_dim // v_splits
    row_fn = _gdn_row_update_4t if mode == "4t" else _gdn_row_update_8t

    for t in range(inp.rows):
        k_norms = [_l2_normalize_k128(inp.k[t][kh]) for kh in range(inp.k_heads)]
        q_norms = [[f32_mul(v, inv_sqrt_d) for v in _l2_normalize_k128(inp.q[t][kh])] for kh in range(inp.k_heads)]
        for h in range(inp.v_heads):
            kh = h % inp.k_heads
            for sub_v in range(v_splits):
                r_base = sub_v * rows_per_cta
                for lr in range(rows_per_cta):
                    r = r_base + lr
                    state[h][r], o_all[t][h][r] = row_fn(
                        state[h][r], k_norms[kh], q_norms[kh], inp.alpha[t][h], inp.beta[t][h], inp.v[t][h][r]
                    )
        if inp.snap_bits & (1 << t):
            snaps[t] = [[row[:] for row in h] for h in state]
    return o_all, state, snaps


def simulate_wo_u4_decode(
    x_rows: List[List[float]],
    w_codes: List[List[int]],      # [n_out_pad][4096] uint4 in 0..15
    w_scales: List[float],         # [n_out_pad]
    logical_n_out: int,
    out_scale: float,
    *,
    ss_rows: Optional[List[List[List[float]]]] = None,
    eps: float = 1e-6,
    bug_h0_shr4: bool = False,
    bug_v1_missing_plus16: bool = False,
    bug_missing_div128: bool = False,
    bug_missing_eps: bool = False,
    bug_amax_before_scale: bool = False,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Simulate `inline_f32_4096` (when ss_rows is None) or `inline_gdn_scale_4096` (when ss_rows given).
    Models the exact thread-to-head mapping (`v0 = x4[tid]`, `v1 = x4[512+tid]`, `h0 = tid >> 5`).
    Returns (y[rows][logical_n_out], eff_x[rows][4096]).
    """
    rows = len(x_rows)
    eff_x: List[List[float]] = []
    y_out: List[List[float]] = []

    def calc_inv(seg4: Sequence[float]) -> float:
        s01 = f32_add(seg4[0], seg4[1])
        s23 = f32_add(seg4[2], seg4[3])
        ssum = f32_add(s01, s23)
        mean = ssum if bug_missing_div128 else f32_mul(ssum, f32(1.0 / 128.0))
        denom = mean if bug_missing_eps else f32_add(mean, eps)
        return f32_rsqrt(denom)

    for r in range(rows):
        xr = x_rows[r]
        eff = [0.0] * 4096
        if ss_rows is None:
            eff = xr[:]
            amax = max(abs(v) for v in eff)
        else:
            raw_amax = max(abs(v) for v in xr) if bug_amax_before_scale else 0.0
            for tid in range(512):
                h0 = (tid >> 4) % 32 if bug_h0_shr4 else (tid >> 5)
                h1 = h0 if bug_v1_missing_plus16 else ((16 + h0) % 32)
                inv0 = calc_inv(ss_rows[r][h0])
                inv1 = calc_inv(ss_rows[r][h1])
                b0 = tid * 4
                b1 = (512 + tid) * 4
                for j in range(4):
                    eff[b0 + j] = f32_mul(xr[b0 + j], inv0)
                    eff[b1 + j] = f32_mul(xr[b1 + j], inv1)
            amax = raw_amax if bug_amax_before_scale else max(abs(v) for v in eff)
        eff_x.append(eff)

        if amax > 0.0 and not math.isnan(amax):
            xsc = f32_mul(amax, f32(1.0 / 127.0))
            inv = f32(127.0 / amax)
            qx = [u4_quantize_u8(v, inv) for v in eff]
            xsum = sum(qx)
        else:
            xsc = float("nan") if math.isnan(amax) else 0.0
            qx = [128] * 4096
            xsum = 4096 * 128

        row_y: List[float] = []
        for out_i in range(logical_n_out):
            wc = w_codes[out_i]
            wsum = sum(wc)
            acc = sum(wc[k] * qx[k] for k in range(4096))
            signed_dot = acc - (wsum << 7) - (xsum << 3) + (4096 << 10)
            row_y.append(f32_mul(f32(float(signed_dot)), f32_mul(f32_mul(w_scales[out_i], xsc), out_scale)))
        y_out.append(row_y)
    return y_out, eff_x


# =============================================================================
# 5. Algorithm G Constrained Combinatorial Testing (CCT) Table (R4)
# =============================================================================

@dataclass(frozen=True)
class CctCase:
    name: str
    req_subset: Tuple[str, ...]
    rows: int
    v_splits: int
    output_sigmoid: bool
    regime: str
    logical_n_out: int
    snap_bits: int
    seed: int


# Compact error-prone-first CCT covering all critical pairwise & boundary interactions
CCT_MATRIX: Tuple[CctCase, ...] = (
    # Error-prone extremes & boundary shapes first
    CctCase("r1_v2_sig_zero_row", ("R1", "R2", "R4"), 1, 2, True, "zero_row", 1024, 0x1, 101),
    CctCase("r1_v4_sig_zero_row", ("R1", "R2", "R4"), 1, 4, True, "zero_row", 1024, 0x1, 102),
    CctCase("r2_v2_sig_high_dr_heads", ("R1", "R2", "R4"), 2, 2, True, "high_dr_heads", 1024, 0x3, 201),
    CctCase("r2_v4_sig_high_dr_heads", ("R1", "R2", "R4"), 2, 4, True, "high_dr_heads", 1024, 0x3, 202),
    CctCase("r3_v2_silu_tail_unaligned", ("R1", "R2", "R4"), 3, 2, False, "mixed_zero_active", 1056, 0x5, 301),
    CctCase("r3_v4_sig_tail_unaligned", ("R1", "R2", "R4"), 3, 4, True, "extreme_z", 1056, 0x5, 302),
    CctCase("r4_v2_sig_extreme_z", ("R1", "R2", "R4"), 4, 2, True, "extreme_z", 1024, 0x5, 401),
    CctCase("r4_v4_silu_high_dr", ("R1", "R2", "R4"), 4, 4, False, "high_dr_heads", 1056, 0xF, 402),
    CctCase("r1_v2_silu_tiny_eps", ("R1", "R2", "R4"), 1, 2, False, "tiny_eps_floor", 1056, 0x0, 501),
    CctCase("r2_v4_silu_tiny_eps", ("R1", "R2", "R4"), 2, 4, False, "tiny_eps_floor", 1024, 0x2, 502),
    CctCase("r1_v4_sig_normal", ("R1", "R2", "R4"), 1, 4, True, "normal", 1024, 0x1, 601),
    CctCase("r2_v2_sig_normal", ("R1", "R2", "R4"), 2, 2, True, "normal", 1024, 0x0, 602),
    CctCase("r4_v2_sig_mixed_zero_active", ("R1", "R2", "R4"), 4, 2, True, "mixed_zero_active", 1024, 0xA, 701),
    CctCase("r4_v4_sig_normal", ("R1", "R2", "R4"), 4, 4, True, "normal", 1024, 0x5, 702),
)


# =============================================================================
# 6. Meta-QA Heterogeneous Valid Golden Fixtures & 30 Adversarial Mutants (R5)
# =============================================================================

def make_golden_a() -> Dict[str, str]:
    """Golden A: idiomatic project style (bit-shifts, explicit `v[1] == '\\0'`, device helper)."""
    gdn_hpp = r"""
#pragma once
#include <cstddef>
namespace herd::leapquant {
bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept;
void leap_q4_gdn_raw_fp16_state_only_rN(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid);
void leap_q4_gdn_raw_fp16_state_only_r1(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid);
void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, float* ss_out,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid, int v_splits);
}
"""
    gdn_hip = r"""
#include <leapquant/gdn_leap_gpu.hpp>
#include <cstdlib>
namespace herd::leapquant {
#if defined(__MUSA_BUILD__)
static inline int musa_gdn_split_v_mode() noexcept {
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V");
        if (!v || !v[0]) return 0;
        return (v[0] == '2' && v[1] == '\0') ? 2 : 0;
    }();
    return mode;
}

template <bool USE_SEQS, bool INLINE_L2_QK, bool WRITE_Q8>
__global__ void __launch_bounds__(512, 2)
leap_q4_gdn_raw_fp16_head32_512_musa_kernel() {}

template <int V_SPLITS, int BLOCK_T>
__global__ void __launch_bounds__(BLOCK_T, 1024 / BLOCK_T)
leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv_gate, const float* __restrict__ qkv_tmp,
    const float* __restrict__ alpha_tmp, const float* __restrict__ beta_tmp,
    uint4* __restrict__ state_u4, const float* __restrict__ o_norm,
    float* __restrict__ out, float* __restrict__ ss_out,
    int v_heads, int k_heads, int rows,
    uint4* __restrict__ snap_state_u4, std::size_t stride_u4, unsigned snaps, bool output_sigmoid) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256));
    constexpr int kRowsPerCta = 128 / V_SPLITS;
    const int h = int(blockIdx.x);
    const int sub_v = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;
    const int r = sub_v * kRowsPerCta + local_r;
    const int lane = tid & 31;

    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_z[kRowsPerCta];
    __shared__ float s_warp[8];

    uint4* sp = state_u4 + (size_t(h) * 128u + size_t(r)) * 16u;
    uint4 s0 = sp[g];
    uint4 s1 = sp[8 + g];

    for (int t = 0; t < rows; ++t) {
        if (tid < 128) {
            s_k[tid] = qkv_tmp[tid];
            s_q[tid] = qkv_tmp[128 + tid];
        }
        if (tid < kRowsPerCta) {
            s_v[tid] = qkv_tmp[256 + sub_v * kRowsPerCta + tid];
            s_z[tid] = qkv_gate[sub_v * kRowsPerCta + tid];
        }
        __syncthreads();
        const float dc = alpha_tmp[t * v_heads + h];
        const float bt = beta_tmp[t * v_heads + h];
        float kv = raw_fp16_dot8_decay(s0, dc, s_k + g * 8) +
                   raw_fp16_dot8_decay(s1, dc, s_k + (8 + g) * 8);
        kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 4);
        kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 2);
        kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 1);
        const float delta = bt * (s_v[local_r] - kv);
        float o_acc = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + g * 8, s_q + g * 8, o_acc);
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + (8 + g) * 8, s_q + (8 + g) * 8, o_acc);
        o_acc += __shfl_xor_sync(0xFFFFFFFFu, o_acc, 4);
        o_acc += __shfl_xor_sync(0xFFFFFFFFu, o_acc, 2);
        o_acc += __shfl_xor_sync(0xFFFFFFFFu, o_acc, 1);
        if (snap_state_u4 && (snaps & (1u << t))) {
            uint4* snp = snap_state_u4 + size_t(t) * stride_u4 + (size_t(h) * 128u + size_t(r)) * 16u;
            snp[g] = s0;
            snp[8 + g] = s1;
        }
        __syncthreads();
        if (g == 0) s_v[local_r] = o_acc;
        __syncthreads();
        if constexpr (V_SPLITS == 2) {
            if (tid < 64) {
                const float o_val = s_v[tid];
                float sq = o_val * o_val;
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
                const int seg = sub_v * 2 + (tid >> 5);
                if (lane == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(seg)] = sq;
                const int rr = sub_v * 64 + tid;
                out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =
                    o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);
            }
        } else {
            if (tid < 32) {
                const float o_val = s_v[tid];
                float sq = o_val * o_val;
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
                if (tid == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(sub_v)] = sq;
                const int rr = sub_v * 32 + tid;
                out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =
                    o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);
            }
        }
        if (t + 1 < rows) __syncthreads();
    }
    sp[g] = s0;
    sp[8 + g] = s1;
    (void)s_warp;
}

void leap_q4_gdn_raw_fp16_state_only_rN(
    const float*, const float*, const float*, const float*,
    float*, const float*, float*, void*, int, int, int, int, float, void*,
    float*, std::size_t, unsigned, bool) {}

void leap_q4_gdn_raw_fp16_state_only_r1(
    const float*, const float*, const float*, const float*,
    float*, const float*, float*, void*, int, int, int, float, void*,
    float*, std::size_t, unsigned, bool) {}

void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, float* ss_out,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid, int v_splits) {
    (void)eps;
    if (rows <= 0 || s_dim != 128 || (v_splits != 2 && v_splits != 4)) std::abort();
    if (v_splits == 4) {
        leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel<4, 256><<<dim3(v_heads, 4), 256, 0, stream>>>(
            qkv_gate, qkv_tmp, alpha_tmp, beta_tmp,
            reinterpret_cast<uint4*>(state_fp16), o_norm, out, ss_out,
            v_heads, k_heads, rows, reinterpret_cast<uint4*>(snap_state), stride >> 3, snaps, output_sigmoid);
    } else if (v_splits == 2) {
        leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel<2, 512><<<dim3(v_heads, 2), 512, 0, stream>>>(
            qkv_gate, qkv_tmp, alpha_tmp, beta_tmp,
            reinterpret_cast<uint4*>(state_fp16), o_norm, out, ss_out,
            v_heads, k_heads, rows, reinterpret_cast<uint4*>(snap_state), stride >> 3, snaps, output_sigmoid);
    }
}
#endif
}
"""
    u4_hpp = r"""
#pragma once
#include <cstddef>
namespace herd::grouped_moe {
struct ImmaU4DenseMeta {
    const void* base; int n_in; int n_out; size_t scales_off; size_t wsums_off;
    int n_out_padded; bool is_u3; size_t smooth_off;
};
#if defined(__MUSA_BUILD__)
bool imma_u4_dense_decode_gdn_scale(const ImmaU4DenseMeta& w, const float* x_scaled, const float* ss,
                                    float* y, int rows, float eps, void* stream, float out_scale = 1.0f);
#endif
}
"""
    u4_hip = r"""
#include "imma_u4_experts.hpp"
#include <cstdint>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512, 2) imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel() {}
__global__ void __launch_bounds__(512, 2) imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel() {}
__global__ void __launch_bounds__(512, 2) imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel() {}

__device__ __forceinline__ float u4_gdn_inv_rms(float4 s, float eps) {
    const float sum = (s.x + s.y) + (s.z + s.w);
    return rsqrtf(sum * (1.0f / 128.0f) + eps);
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel(
    const uint4* __restrict__ w_u4, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const float* __restrict__ x_scaled, const float* __restrict__ ss, float* __restrict__ y,
    int logical_n_out, float eps, float out_scale) {
    const int tid = int(threadIdx.x);
    const int h0 = tid >> 5;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[96];
    } sm;
    const float4* x4 = reinterpret_cast<const float4*>(x_scaled);
    const float4* ss4 = reinterpret_cast<const float4*>(ss);
    const float inv0 = u4_gdn_inv_rms(ss4[h0], eps);
    const float inv1 = u4_gdn_inv_rms(ss4[16 + h0], eps);
    float4 v0 = x4[tid];
    float4 v1 = x4[512 + tid];
    v0 = make_float4(v0.x * inv0, v0.y * inv0, v0.z * inv0, v0.w * inv0);
    v1 = make_float4(v1.x * inv1, v1.y * inv1, v1.z * inv1, v1.w * inv1);
    const float row_amax = u4_block_max_512_shfl(fmaxf(fabsf(v0.x), fabsf(v1.x)), sm.s_wmax);
    __syncthreads();
    (void)row_amax; (void)w_u4; (void)w_scales; (void)w_sums; (void)y; (void)logical_n_out; (void)out_scale;
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel(
    const uint4* __restrict__ w_u4, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const float* __restrict__ x_scaled, const float* __restrict__ ss, float* __restrict__ y,
    int logical_n_out, int rows, float eps, float out_scale) {
    const int tid = int(threadIdx.x);
    const int h0 = tid >> 5;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[192];
    } sm;
    auto quant_row = [&](int r_src) {
        const float4* x4 = reinterpret_cast<const float4*>(x_scaled + size_t(r_src) * 4096u);
        const float4* ss4 = reinterpret_cast<const float4*>(ss) + size_t(r_src) * 32u;
        const float inv0 = u4_gdn_inv_rms(ss4[h0], eps);
        const float inv1 = u4_gdn_inv_rms(ss4[16 + h0], eps);
        float4 v0 = x4[tid];
        float4 v1 = x4[512 + tid];
        v0 = make_float4(v0.x * inv0, v0.y * inv0, v0.z * inv0, v0.w * inv0);
        v1 = make_float4(v1.x * inv1, v1.y * inv1, v1.z * inv1, v1.w * inv1);
        const float row_amax = u4_block_max_512_shfl(fmaxf(fabsf(v0.x), fabsf(v1.x)), sm.s_wmax);
        __syncthreads();
        (void)row_amax;
    };
    quant_row(0);
    quant_row(1 < rows ? 1 : 0);
    (void)w_u4; (void)w_scales; (void)w_sums; (void)y; (void)logical_n_out; (void)out_scale;
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel(
    const uint4* __restrict__ w_u4, const float* __restrict__ w_scales, const uint32_t* __restrict__ w_sums,
    const float* __restrict__ x_scaled, const float* __restrict__ ss, float* __restrict__ y,
    int logical_n_out, int rows, float eps, float out_scale) {
    const int tid = int(threadIdx.x);
    const int h0 = tid >> 5;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        unsigned int sp[128];
    } sm;
    auto quant_row = [&](int r_src) {
        const float4* x4 = reinterpret_cast<const float4*>(x_scaled + size_t(r_src) * 4096u);
        const float4* ss4 = reinterpret_cast<const float4*>(ss) + size_t(r_src) * 32u;
        const float inv0 = u4_gdn_inv_rms(ss4[h0], eps);
        const float inv1 = u4_gdn_inv_rms(ss4[16 + h0], eps);
        float4 v0 = x4[tid];
        float4 v1 = x4[512 + tid];
        v0 = make_float4(v0.x * inv0, v0.y * inv0, v0.z * inv0, v0.w * inv0);
        v1 = make_float4(v1.x * inv1, v1.y * inv1, v1.z * inv1, v1.w * inv1);
        const float row_amax = u4_block_max_512_shfl(fmaxf(fabsf(v0.x), fabsf(v1.x)), sm.s_wmax);
        __syncthreads();
        (void)row_amax;
    };
    quant_row(0);
    (void)rows; (void)w_u4; (void)w_scales; (void)w_sums; (void)y; (void)logical_n_out; (void)out_scale;
}

bool imma_u4_dense_decode_gdn_scale(const ImmaU4DenseMeta& w, const float* x_scaled, const float* ss,
                                    float* y, int rows, float eps, void* stream, float out_scale) {
    if (!w.base || w.is_u3 || !x_scaled || !ss || !y) return false;
    if (rows < 1 || rows > 4 || w.n_in != 4096) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (n_pad < 1024 || (n_pad & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_scaled) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(ss) & 15u) != 0u) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    if (rows == 1) {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel<<<n_pad / 32, 512, 0, stream>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, eps, out_scale);
    } else if (rows == 2) {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel<<<n_pad / 32, 512, 0, stream>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, rows, eps, out_scale);
    } else {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel<<<n_pad / 64, 512, 0, stream>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, rows, eps, out_scale);
    }
    return true;
}
#endif
}
"""
    moe_seams = r"""
#if defined(__MUSA_BUILD__)
static const gm::ImmaU4DenseMeta* resolve_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    if (!wo_p || rows < 1 || rows > 4 || n_in != 4096 || n_out < 1024) return nullptr;
    if (gm::tp2_lookup_dense(wo_p)) return nullptr;
    const gm::ImmaU4DenseMeta* meta = gm::imma_lookup_u4_dense(wo_p);
    if (!meta || meta->is_u3 || meta->smooth_off != 0) return nullptr;
    if (meta->n_in != 4096 || meta->n_out != n_out) return nullptr;
    return meta;
}
#endif

extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
#if defined(__MUSA_BUILD__)
    return resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows) != nullptr;
#else
    (void)wo_p; (void)n_in; (void)n_out; (void)rows;
    return false;
#endif
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_u4_dense_gdn_scale_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_scaled, const float* ss, float* y,
    int rows, float eps, void* stream) noexcept {
#if defined(__MUSA_BUILD__)
    const gm::ImmaU4DenseMeta* meta = resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows);
    if (!meta) return false;
    return gm::imma_u4_dense_decode_gdn_scale(*meta, x_scaled, ss, y, rows, eps, stream, out_scale);
#else
    (void)wo_p; (void)out_scale; (void)n_in; (void)n_out; (void)x_scaled; (void)ss; (void)y; (void)rows; (void)eps; (void)stream;
    return false;
#endif
}
"""
    seams_qwen4 = r"""
#include <leapquant/gdn_leap_gpu.hpp>
#include <cstdint>
#include <cstdlib>
#if defined(__MUSA_BUILD__)
#include <dlfcn.h>
extern "C" __attribute__((weak)) bool herd_imma_has_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_u4_dense_gdn_scale_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_scaled, const float* ss, float* y,
    int rows, float eps, void* stream) noexcept;

static int musa_gdn_vsplit_wo_mode() noexcept {
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_VSPLIT_WO");
        if (!v || !v[0]) return 0;
        if (v[0] == '2' && v[1] == '\0') {
            std::fprintf(stderr,
                         "[herd-musa] FATAL: HERD_MUSA_GDN_VSPLIT_WO=2 is disabled fail-closed "
                         "(mp_21 512T 27-barrier hardware hang); use unset/0 or 4\n");
            std::abort();
        }
        if (v[0] == '4' && v[1] == '\0') return 4;
        return 0;
    }();
    return mode;
}
#endif

void gdn(Qwen4* e, const Qwen4::Block& b, int n) {
#if defined(__MUSA_BUILD__)
    bool fused_ok = true;
    if (fused_ok) {
        void* const raw_wo_q8 = nullptr;
        const int vsplit_mode = musa_gdn_vsplit_wo_mode();
        if (vsplit_mode != 0 && raw_wo_q8 == nullptr && e->v_heads_ == 32 &&
            e->q8_ != nullptr &&
            (reinterpret_cast<std::uintptr_t>(e->q8_) & 15u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(e->gated_) & 15u) == 0u) {
            using HasFn = bool (*)(const void*, int, int, int) noexcept;
            using DecFn = bool (*)(const void*, float, int, int, const float*, const float*, float*, int, float, void*) noexcept;
            static const HasFn has_fn = []() noexcept -> HasFn {
                if (&herd_imma_has_u4_gdn_scale_wo != nullptr) return &herd_imma_has_u4_gdn_scale_wo;
                return reinterpret_cast<HasFn>(dlsym(RTLD_DEFAULT, "herd_imma_has_u4_gdn_scale_wo"));
            }();
            static const DecFn dec_fn = []() noexcept -> DecFn {
                if (&herd_imma_u4_dense_gdn_scale_decode != nullptr) return &herd_imma_u4_dense_gdn_scale_decode;
                return reinterpret_cast<DecFn>(dlsym(RTLD_DEFAULT, "herd_imma_u4_dense_gdn_scale_decode"));
            }();
            if (has_fn && dec_fn && has_fn(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n)) {
                float* ss_buf = reinterpret_cast<float*>(e->q8_);
                herd::leapquant::leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
                    e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                    b.s, strata::poly::fp(b.o_norm), e->gated_, ss_buf,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                    nullptr, e->rec_n_, e->snap_bits_, true, vsplit_mode);
                if (!dec_fn(b.wo.p, b.wo.scale, int(b.wo.n_in), int(b.wo.n_out),
                            e->gated_, ss_buf, e->ao_, n, e->rms_eps_, e->st_)) {
                    std::abort();
                }
                return;
            }
        }
        if (n == 1) {
            herd::leapquant::leap_q4_gdn_raw_fp16_state_only_r1(
                e->qkv_gate_, e->qkv_, e->alpha_, e->beta_, b.s, nullptr, e->gated_, raw_wo_q8,
                e->s_dim_, e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, nullptr, 0, 0, true);
        } else {
            herd::leapquant::leap_q4_gdn_raw_fp16_state_only_rN(
                e->qkv_gate_, e->qkv_, e->alpha_, e->beta_, b.s, nullptr, e->gated_, raw_wo_q8,
                e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_, nullptr, 0, 0, true);
        }
        e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
        return;
    }
#endif
}
"""
    return {
        "gdn_hpp": gdn_hpp,
        "gdn_hip": gdn_hip,
        "u4_hpp": u4_hpp,
        "u4_hip": u4_hip,
        "moe_seams": moe_seams,
        "seams_qwen4": seams_qwen4,
    }


def make_golden_b() -> Dict[str, str]:
    """Golden B: heterogeneous valid C++ style (div/mod, strcmp, inline rsqrtf, different names) to test 0% FP."""
    g = make_golden_a()
    # Rewrite GDN kernel with `/ 8`, `% 8`, `tid / 32`, `2 * sub_v`, `BLOCK_T == 512 ? 2 : 4`, `kRowsPerCta` guard,
    # and alternate private kernel name `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` + `unsigned` dim3 args
    g["gdn_hip"] = (
        g["gdn_hip"]
        .replace("leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel", "leap_q4_gdn_fp16_splitv_scaled_musa_kernel")
        .replace("dim3(v_heads, 4)", "dim3(unsigned(v_heads), 4u)")
        .replace("dim3(v_heads, 2)", "dim3(unsigned(v_heads), 2u)")
        .replace("__launch_bounds__(BLOCK_T, 1024 / BLOCK_T)", "__launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)")
        .replace(
            "sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);\n"
            "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);\n"
            "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);\n"
            "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);\n"
            "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);",
            "#pragma unroll\n                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);",
        )
        .replace("tid >> 3", "tid / 8")
        .replace("tid & 7", "tid % 8")
        .replace("sub_v * 2 + (tid >> 5)", "(2 * sub_v) + (tid / 32)")
        .replace("if (tid < 64)", "if (tid < kRowsPerCta)")
        .replace("if (tid < 32)", "if (tid < kRowsPerCta)")
        .replace("sp[8 + g]", "sp[g + 8]")
        .replace("snp[8 + g]", "snp[g + 8]")
    )
    # Rewrite wo kernel with inline `/ 128.0f + eps`, `head0 = tid / 32`, `head0 + 16`, and combined bitwise-OR align16
    g["u4_hip"] = (
        g["u4_hip"]
        .replace("sum * (1.0f / 128.0f) + eps", "sum / 128.0f + eps")
        .replace("const int h0 = tid >> 5;", "const int head0 = int(threadIdx.x) / 32;")
        .replace("ss4[h0]", "ss4[head0]")
        .replace("ss4[16 + h0]", "ss4[head0 + 16]")
        .replace("size_t(r_src) * 32u", "(size_t(r_src) << 5)")
        .replace(
            "if ((reinterpret_cast<uintptr_t>(x_scaled) & 15u) != 0u) return false;\n"
            "    if ((reinterpret_cast<uintptr_t>(ss) & 15u) != 0u) return false;",
            "if (((reinterpret_cast<uintptr_t>(x_scaled) | reinterpret_cast<uintptr_t>(ss)) & 15u) != 0u) return false;",
        )
    )
    # Rewrite seams_qwen4 env parser using std::strcmp & combined bitwise-OR align16
    g["seams_qwen4"] = (
        g["seams_qwen4"]
        .replace(
            "if (v[0] == '2' && v[1] == '\\0') {\n"
            "            std::fprintf(stderr,\n"
            '                         "[herd-musa] FATAL: HERD_MUSA_GDN_VSPLIT_WO=2 is disabled fail-closed "\n'
            '                         "(mp_21 512T 27-barrier hardware hang); use unset/0 or 4\\n");\n'
            "            std::abort();\n"
            "        }\n"
            "        if (v[0] == '4' && v[1] == '\\0') return 4;",
            'if (std::strcmp(v, "2") == 0) {\n'
            '            std::fprintf(stderr, "HERD_MUSA_GDN_VSPLIT_WO=2 disabled fail-closed\\n");\n'
            "            std::abort();\n"
            "        }\n"
            '        if (std::strcmp(v, "4") == 0) return 4;',
        )
        .replace("reinterpret_cast<float*>(e->q8_)", "static_cast<float*>(e->q8_)")
        .replace(
            "(reinterpret_cast<std::uintptr_t>(e->q8_) & 15u) == 0u &&\n"
            "            (reinterpret_cast<std::uintptr_t>(e->gated_) & 15u) == 0u",
            "((reinterpret_cast<std::uintptr_t>(e->q8_) | reinterpret_cast<std::uintptr_t>(e->gated_)) & 15u) == 0u",
        )
        .replace("if (&herd_imma_has_u4_gdn_scale_wo != nullptr)", "if (herd_imma_has_u4_gdn_scale_wo != nullptr)")
        .replace("if (&herd_imma_u4_dense_gdn_scale_decode != nullptr)", "if (herd_imma_u4_dense_gdn_scale_decode != nullptr)")
    )
    return g


@dataclass(frozen=True)
class MutantSpec:
    name: str
    file_key: str
    old: str
    new: str
    expected_rule: str


MUTANTS: Tuple[MutantSpec, ...] = (
    # --- R1 Mutants (12) ---
    MutantSpec(
        "M01_R1_ATOMIC_ADD", "gdn_hip",
        "if (lane == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(seg)] = sq;",
        "if (lane == 0) atomicAdd(&ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(seg)], sq);",
        "R1_ZERO_ATOMIC",
    ),
    MutantSpec(
        "M02_R1_SLC_BARRIER", "gdn_hip",
        "if (t + 1 < rows) __syncthreads();",
        "__musa_barrier_slc(); if (t + 1 < rows) __syncthreads();",
        "R1_ZERO_SLC_BARRIER",
    ),
    MutantSpec(
        "M03_R1_SHFL_DOWN", "gdn_hip",
        "kv += __shfl_xor_sync(0xFFFFFFFFu, kv, 4);",
        "kv += __shfl_down_sync(0xFFFFFFFFu, kv, 4);",
        "R1_NO_SHFL_DOWN",
    ),
    MutantSpec(
        "M04_R1_STATE_4UINT4", "gdn_hip",
        "uint4 s1 = sp[8 + g];",
        "uint4 s1 = sp[8 + g]; uint4 s2 = sp[16 + g]; uint4 s3 = sp[24 + g]; (void)s2; (void)s3;",
        "R1_STATE_1PASS_2UINT4",
    ),
    MutantSpec(
        "M05_R1_SMEM_BLOAT_V2", "gdn_hip",
        "__shared__ float s_warp[8];",
        "__shared__ float s_warp[8]; __shared__ float s_bloat[128]; (void)s_bloat;",
        "R1_SMEM_BUDGET",
    ),
    MutantSpec(
        "M06_R1_SMEM_BLOAT_V4", "gdn_hip",
        "__shared__ float s_warp[8];",
        "__shared__ float s_warp[8]; if constexpr (V_SPLITS == 4) { __shared__ float s_extra[64]; (void)s_extra; }",
        "R1_SMEM_BUDGET",
    ),
    MutantSpec(
        "M07_R1_V2_SEG_DROP_SUBV", "gdn_hip",
        "const int seg = sub_v * 2 + (tid >> 5);",
        "const int seg = (tid >> 5);",
        "R1_SS_INDEX",
    ),
    MutantSpec(
        "M08_R1_V4_MISSING_TID32_GUARD", "gdn_hip",
        "if (tid < 32) {",
        "if (true) {",
        "R1_V4_REDUCE_GUARD",
    ),
    MutantSpec(
        "M09_R1_DIVERGENT_SYNC", "gdn_hip",
        "if (g == 0) s_v[local_r] = o_acc;\n        __syncthreads();",
        "if (g == 0) { s_v[local_r] = o_acc; __syncthreads(); }",
        "R1_CONVERGENT_SYNC",
    ),
    MutantSpec(
        "M10_R1_MISSING_PRESCALE_GATE", "gdn_hip",
        "o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);",
        "o_val * o_norm[rr]; (void)s_z; (void)output_sigmoid;",
        "R1_COMMUTATIVE_PRESCALE",
    ),
    MutantSpec(
        "M11_R1_WRONG_GRID_V2", "gdn_hip",
        "leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel<2, 512><<<dim3(v_heads, 2), 512, 0, stream>>>",
        "leap_q4_gdn_raw_fp16_splitv_scaled_musa_kernel<2, 512><<<dim3(v_heads, 1), 512, 0, stream>>>",
        "R1_LAUNCHER_GRID",
    ),
    MutantSpec(
        "M12_R1_OLD_SPLITV_DEFAULT_ON", "gdn_hip",
        "if (!v || !v[0]) return 0;",
        "if (!v || !v[0]) return 2;",
        "R1_LEGACY_SPLITV_OFF",
    ),
    MutantSpec(
        "M31_R1_E01_TERNARY_V4_CONST_ZERO", "gdn_hip",
        "        if constexpr (V_SPLITS == 2) {\n"
        "            if (tid < 64) {\n"
        "                const float o_val = s_v[tid];\n"
        "                float sq = o_val * o_val;\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);\n"
        "                const int seg = sub_v * 2 + (tid >> 5);\n"
        "                if (lane == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(seg)] = sq;\n"
        "                const int rr = sub_v * 64 + tid;\n"
        "                out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =\n"
        "                    o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);\n"
        "            }\n"
        "        } else {\n"
        "            if (tid < 32) {\n"
        "                const float o_val = s_v[tid];\n"
        "                float sq = o_val * o_val;\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);\n"
        "                if (tid == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(sub_v)] = sq;\n"
        "                const int rr = sub_v * 32 + tid;\n"
        "                out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =\n"
        "                    o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);\n"
        "            }\n"
        "        }",
        "        if (tid < kRowsPerCta) {\n"
        "            const float o_val = s_v[tid];\n"
        "            float sq = o_val * o_val;\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);\n"
        "            const int seg = (V_SPLITS == 2) ? (sub_v * 2 + (tid >> 5)) : 0;\n"
        "            if (lane == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(seg)] = sq;\n"
        "            const int rr = sub_v * kRowsPerCta + tid;\n"
        "            out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =\n"
        "                o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);\n"
        "        }",
        "R1_SS_INDEX",
    ),
    MutantSpec(
        "M32_R1_E02_TERNARY_V2_V4_SWAPPED", "gdn_hip",
        "        if constexpr (V_SPLITS == 2) {\n"
        "            if (tid < 64) {\n"
        "                const float o_val = s_v[tid];\n"
        "                float sq = o_val * o_val;\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);\n"
        "                const int seg = sub_v * 2 + (tid >> 5);\n"
        "                if (lane == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(seg)] = sq;\n"
        "                const int rr = sub_v * 64 + tid;\n"
        "                out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =\n"
        "                    o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);\n"
        "            }\n"
        "        } else {\n"
        "            if (tid < 32) {\n"
        "                const float o_val = s_v[tid];\n"
        "                float sq = o_val * o_val;\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);\n"
        "                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);\n"
        "                if (tid == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(sub_v)] = sq;\n"
        "                const int rr = sub_v * 32 + tid;\n"
        "                out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =\n"
        "                    o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);\n"
        "            }\n"
        "        }",
        "        if (tid < kRowsPerCta) {\n"
        "            const float o_val = s_v[tid];\n"
        "            float sq = o_val * o_val;\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);\n"
        "            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);\n"
        "            const int seg = (V_SPLITS == 2) ? sub_v : (sub_v * 2 + (tid >> 5));\n"
        "            if (lane == 0) ss_out[(size_t(t) * size_t(v_heads) + size_t(h)) * 4u + size_t(seg)] = sq;\n"
        "            const int rr = sub_v * kRowsPerCta + tid;\n"
        "            out[(size_t(t) * size_t(v_heads) + size_t(h)) * 128u + size_t(rr)] =\n"
        "                o_val * o_norm[rr] * dev_output_gate(s_z[tid], output_sigmoid);\n"
        "        }",
        "R1_SS_INDEX",
    ),
    MutantSpec(
        "M33_R1_E04_SARGS_SUBV_ZEROED", "gdn_hip",
        "    const int sub_v = int(blockIdx.y);",
        "    __shared__ struct { int sub_v; } s_args;\n"
        "    if (tid == 0) { s_args.sub_v = 0; }\n"
        "    __syncthreads();\n"
        "    const __volatile__ auto& sa = s_args;\n"
        "    const int sub_v = sa.sub_v;",
        "R1_SS_INDEX",
    ),
    MutantSpec(
        "M34_R1_E06_UNKNOWN_SMEM_FAIL_CLOSED", "gdn_hip",
        "__shared__ float s_warp[8];",
        "__shared__ float s_warp[8]; __shared__ UnknownT bloat[1]; (void)bloat;",
        "R1_SMEM_BUDGET",
    ),
    # --- R2 Mutants (9) ---
    MutantSpec(
        "M13_R2_SMEM_OVER_2048", "u4_hip",
        "unsigned int sp[96];\n    } sm;",
        "unsigned int sp[96];\n    } sm; __shared__ float extra[32]; (void)extra;",
        "R2_SMEM_LIMIT",
    ),
    MutantSpec(
        "M14_R2_REDUNDANT_EXPF", "u4_hip",
        "v0 = make_float4(v0.x * inv0, v0.y * inv0, v0.z * inv0, v0.w * inv0);",
        "v0 = make_float4(v0.x * inv0 * __expf(0.0f), v0.y * inv0, v0.z * inv0, v0.w * inv0);",
        "R2_NO_REDUNDANT_EXPF",
    ),
    MutantSpec(
        "M15_R2_WRONG_H0_SHR4", "u4_hip",
        "const int h0 = tid >> 5;",
        "const int h0 = tid >> 4;",
        "R2_HEAD_MAPPING",
    ),
    MutantSpec(
        "M16_R2_MISSING_H1_PLUS16", "u4_hip",
        "const float inv1 = u4_gdn_inv_rms(ss4[16 + h0], eps);",
        "const float inv1 = u4_gdn_inv_rms(ss4[h0], eps);",
        "R2_HEAD_MAPPING",
    ),
    MutantSpec(
        "M17_R2_MISSING_DIV128", "u4_hip",
        "return rsqrtf(sum * (1.0f / 128.0f) + eps);",
        "return rsqrtf(sum + eps);",
        "R2_RMS_FORMULA",
    ),
    MutantSpec(
        "M18_R2_MISSING_EPS", "u4_hip",
        "return rsqrtf(sum * (1.0f / 128.0f) + eps);",
        "return rsqrtf(sum * (1.0f / 128.0f)); (void)eps;",
        "R2_RMS_FORMULA",
    ),
    MutantSpec(
        "M19_R2_R2_REGRESS_SK2", "u4_hip",
        "imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel<<<n_pad / 32, 512, 0, stream>>>",
        "imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel<<<n_pad / 64, 512, 0, stream>>>",
        "R2_DISPATCH_GRID",
    ),
    MutantSpec(
        "M20_R2_MISSING_SS_ALIGN16", "u4_hip",
        "if ((reinterpret_cast<uintptr_t>(ss) & 15u) != 0u) return false;",
        "// alignment check skipped",
        "R2_DISPATCH_GUARDS",
    ),
    MutantSpec(
        "M21_R2_MISSING_IS_U3_GUARD", "u4_hip",
        "if (!w.base || w.is_u3 || !x_scaled || !ss || !y) return false;",
        "if (!w.base || !x_scaled || !ss || !y) return false;",
        "R2_DISPATCH_GUARDS",
    ),
    # --- R3 Mutants (9) ---
    MutantSpec(
        "M22_R3_L2_FORBIDDEN_INCLUDE", "seams_qwen4",
        "#include <leapquant/gdn_leap_gpu.hpp>",
        '#include <leapquant/gdn_leap_gpu.hpp>\n#include "imma_u4_experts.hpp"',
        "R3_L2_ACYCLIC",
    ),
    MutantSpec(
        "M23_R3_ENV_DEFAULT_ON", "seams_qwen4",
        "if (!v || !v[0]) return 0;",
        "if (!v || !v[0]) return 2;",
        "R3_ENV_DEFAULT_OFF",
    ),
    MutantSpec(
        "M24_R3_ENV_PREFIX_BUG", "seams_qwen4",
        "if (v[0] == '2' && v[1] == '\\0') {",
        "if (v[0] == '2') {",
        "R3_ENV_STRICT_PARSE",
    ),
    MutantSpec(
        "M25_R3_MISSING_SMOOTH_GUARD", "moe_seams",
        "if (!meta || meta->is_u3 || meta->smooth_off != 0) return nullptr;",
        "if (!meta || meta->is_u3) return nullptr;",
        "R3_SEAMS_RESOLVE_GUARDS",
    ),
    MutantSpec(
        "M26_R3_MISSING_TP2_GUARD", "moe_seams",
        "if (gm::tp2_lookup_dense(wo_p)) return nullptr;",
        "// tp2 check dropped",
        "R3_SEAMS_RESOLVE_GUARDS",
    ),
    MutantSpec(
        "M27_R3_MISSING_Q8_OR_RAWQ8_GUARD", "seams_qwen4",
        "if (vsplit_mode != 0 && raw_wo_q8 == nullptr && e->v_heads_ == 32 &&",
        "if (vsplit_mode != 0 && e->v_heads_ == 32 &&",
        "R3_Q8_SCRATCH_GUARD",
    ),
    MutantSpec(
        "M28_R3_SILENT_FALLBACK_AFTER_STATE", "seams_qwen4",
        "if (!dec_fn(b.wo.p, b.wo.scale, int(b.wo.n_in), int(b.wo.n_out),\n                            e->gated_, ss_buf, e->ao_, n, e->rms_eps_, e->st_)) {\n                    std::abort();\n                }\n                return;",
        "if (dec_fn(b.wo.p, b.wo.scale, int(b.wo.n_in), int(b.wo.n_out),\n                           e->gated_, ss_buf, e->ao_, n, e->rms_eps_, e->st_)) {\n                    return;\n                }",
        "R3_POST_STATE_FAIL_CLOSED",
    ),
    MutantSpec(
        "M29_R3_HEAP_ALLOC_FOR_SS", "seams_qwen4",
        "float* ss_buf = reinterpret_cast<float*>(e->q8_);",
        "float* ss_buf = nullptr; cudaMalloc(&ss_buf, 2048);",
        "R3_ZERO_ALLOC",
    ),
    MutantSpec(
        "M30_R3_FALLBACK_DELETED", "seams_qwen4",
        "herd::leapquant::leap_q4_gdn_raw_fp16_state_only_r1(\n                e->qkv_gate_, e->qkv_, e->alpha_, e->beta_, b.s, nullptr, e->gated_, raw_wo_q8,\n                e->s_dim_, e->v_heads_, e->k_heads_, e->rms_eps_, e->st_, nullptr, 0, 0, true);",
        "// deleted legacy r1 fallback",
        "R3_FALLBACK_PRESERVED",
    ),
)


# =============================================================================
# 7. Unittest Suites: R4 Numerical CCT, R4 Counterexamples, R5 Meta-QA, Live Repo
# =============================================================================

class TestR4CommutativeNumericalOracleCCT(unittest.TestCase):
    """R4: Table-driven Algorithm G CCT verifying bit-exactness of Split-V + commutative wo scaling."""

    @classmethod
    def setUpClass(cls) -> None:
        # Fixed representative U4 wo matrix (1088 padded rows x 4096 cols, covers 1024 and 1056)
        rng = random.Random(20261211)
        cls.w_codes = [[rng.randint(0, 15) for _ in range(4096)] for _ in range(1088)]
        cls.w_scales = [f32(rng.uniform(0.002, 0.02)) for _ in range(1088)]

    def test_r4_cct_matrix_bit_equivalence(self) -> None:
        """All 14 CCT rows (full 4096-dim): ss_out 0-ULP, V2==V4 0-ULP, eff_x <= 3 ULP (IEEE-754 4-factor tight bound)."""
        eps = 1e-6
        for case in CCT_MATRIX:
            with self.subTest(case=case.name):
                o_vec, z, o_norm = _make_o_vec_32heads(case.seed, case.rows, case.regime)
                gated_ref, ss_ref = simulate_epilogue_baseline(o_vec, z, o_norm, eps, case.output_sigmoid)
                out_v, ss_v = simulate_epilogue_splitv(o_vec, z, o_norm, case.output_sigmoid, case.v_splits)
                other_vs = 4 if case.v_splits == 2 else 2
                out_other, ss_other = simulate_epilogue_splitv(o_vec, z, o_norm, case.output_sigmoid, other_vs)

                # 1. 4x32-row partial sum-of-squares ss_out must be 0-ULP bit-identical
                for t in range(case.rows):
                    for h in range(32):
                        for seg in range(4):
                            self.assertEqual(
                                f32_bits(ss_v[t][h][seg]),
                                f32_bits(ss_ref[t][h][seg]),
                                f"[{case.name}] ss_out bit mismatch at t={t}, h={h}, seg={seg}",
                            )
                            self.assertEqual(
                                f32_bits(ss_v[t][h][seg]),
                                f32_bits(ss_other[t][h][seg]),
                                f"[{case.name}] V2 vs V4 ss_out bit mismatch",
                            )

                # 2. Pre-scaled out must be 0-ULP bit-identical between V2 and V4
                for t in range(case.rows):
                    self.assertEqual(
                        [f32_bits(x) for x in out_v[t]],
                        [f32_bits(x) for x in out_other[t]],
                        f"[{case.name}] V2 vs V4 pre-scaled out mismatch at row {t}",
                    )

                # 3. Run baseline wo vs fused gdn_scale wo on tail 64 logical outputs
                n_check = 64
                tail_start = case.logical_n_out - n_check
                w_sub = self.w_codes[tail_start : case.logical_n_out]
                ws_sub = self.w_scales[tail_start : case.logical_n_out]
                y_ref, _ = simulate_wo_u4_decode(gated_ref, w_sub, ws_sub, n_check, 1.0)
                y_new, eff_new = simulate_wo_u4_decode(
                    out_v, w_sub, ws_sub, n_check, 1.0, ss_rows=ss_v, eps=eps
                )
                y_other, _ = simulate_wo_u4_decode(
                    out_other, w_sub, ws_sub, n_check, 1.0, ss_rows=ss_other, eps=eps
                )

                # 3a. V2 vs V4 wo output must be 0-ULP bit-identical
                for t in range(case.rows):
                    self.assertEqual(
                        [f32_bits(v) for v in y_new[t]],
                        [f32_bits(v) for v in y_other[t]],
                        f"[{case.name}] V2 vs V4 wo output mismatch at row {t}",
                    )

                # 3b. Effective post-RMS activation must obey IEEE-754 4-factor product reassociation tight bound <= 3 ULP
                #     (((o * inv_rms) * o_norm) * gate) vs (((o * o_norm) * gate) * inv_rms): each has <= 1.5 ULP rounding,
                #     so worst-case opposite rounding across a power-of-2 boundary is strictly <= 3 ULP (< 3e-7 rel).
                max_ulp = 0
                for t in range(case.rows):
                    for j in range(4096):
                        self.assertFalse(math.isnan(eff_new[t][j]) or math.isinf(eff_new[t][j]))
                        d = ulp_diff_f32(eff_new[t][j], gated_ref[t][j])
                        if d > max_ulp:
                            max_ulp = d
                self.assertLessEqual(
                    max_ulp, 3, f"[{case.name}] commutative eff_x exceeded 3 ULP tight bound: max_ulp={max_ulp}"
                )

                # 3c. End-to-end wo output: exact zero on zero rows, tight relative bound otherwise
                for t in range(case.rows):
                    ref_norm = max((abs(v) for v in y_ref[t]), default=0.0)
                    max_abs = max((abs(y_new[t][j] - y_ref[t][j]) for j in range(n_check)), default=0.0)
                    if ref_norm == 0.0:
                        self.assertEqual(max_abs, 0.0, f"[{case.name}] zero row produced non-zero wo output")
                    else:
                        self.assertLess(
                            max_abs / ref_norm, 5e-4,
                            f"[{case.name}] row {t} wo rel_err too large: {max_abs / ref_norm:.3e}",
                        )

    def test_r4_state_recurrence_4t_vs_8t_v2_v4(self) -> None:
        """Full 128x128 FP16 state recurrence: V2 == V4 0-ULP (state + snap + o), 8t vs 4t bounded by FP32 assoc."""
        # Exercise rows in {1, 2, 3, 4} and non-trivial snap_bits on representative 4 heads (128x128 each)
        for rows, snap_bits, seed in ((1, 0x1, 801), (2, 0x3, 802), (3, 0x5, 803), (4, 0xA, 804)):
            with self.subTest(rows=rows, snap_bits=hex(snap_bits)):
                inp = _make_gdn_inputs(
                    seed=seed, rows=rows, output_sigmoid=True, regime="normal", snap_bits=snap_bits,
                    v_heads=4, k_heads=2, s_dim=128,
                )
                o_4t, st_4t, snaps_4t = simulate_gdn_state_recurrence(inp, "4t")
                o_v2, st_v2, snaps_v2 = simulate_gdn_state_recurrence(inp, "8t_v2")
                o_v4, st_v4, snaps_v4 = simulate_gdn_state_recurrence(inp, "8t_v4")

                # V2 vs V4 MUST be 0-ULP bit-identical on state, snapshots, and o_vec
                self.assertEqual(st_v2, st_v4, "V2 vs V4 final state_fp16 mismatch")
                self.assertEqual(snaps_v2, snaps_v4, "V2 vs V4 snap_state mismatch")
                for t in range(rows):
                    for h in range(4):
                        self.assertEqual(
                            [f32_bits(v) for v in o_v2[t][h]],
                            [f32_bits(v) for v in o_v4[t][h]],
                            f"V2 vs V4 o_vec bit mismatch at t={t}, h={h}",
                        )

                # 8t (pairwise (c0+c8)+(c4+c12)) vs 4t (serial ((c0+c4)+c8)+c12) must agree within FP32 assoc bound
                for t in range(rows):
                    for h in range(4):
                        o_norm_max = max(abs(v) for v in o_4t[t][h])
                        o_diff = max(abs(o_v2[t][h][i] - o_4t[t][h][i]) for i in range(128))
                        self.assertLess(o_diff / max(o_norm_max, 1e-6), 1e-4, "8t vs 4t o_vec drift too large")
                for h in range(4):
                    for r in range(128):
                        for c in range(128):
                            diff = abs(f16_to_f32(st_v2[h][r][c]) - f16_to_f32(st_4t[h][r][c]))
                            self.assertLess(diff, 2e-3, "8t vs 4t FP16 state drift too large")
                self.assertEqual(set(snaps_v2.keys()), set(snaps_4t.keys()))

    def test_r4_quantitative_counterexample_witnesses(self) -> None:
        """6 distinct fault-injection counterexamples proving lazy bugs cause catastrophic errors."""
        eps = 1e-6
        o_vec, z, o_norm = _make_o_vec_32heads(909, 2, "high_dr_heads")
        gated_ref, _ = simulate_epilogue_baseline(o_vec, z, o_norm, eps, True)
        out_v2, ss_v2 = simulate_epilogue_splitv(o_vec, z, o_norm, True, 2)
        w_sub = self.w_codes[:32]
        ws_sub = self.w_scales[:32]
        y_ref, _ = simulate_wo_u4_decode(gated_ref, w_sub, ws_sub, 32, 1.0)
        ref_scale = max(abs(v) for row in y_ref for v in row)
        self.assertGreater(ref_scale, 0.0)

        def rel_err(y_bad: List[List[float]]) -> float:
            return max(abs(y_bad[r][j] - y_ref[r][j]) for r in range(2) for j in range(32)) / ref_scale

        # Witness 1: V2 seg missing `+ sub_v * 2` -> ss[:,:,2..3] zeroed & 0..1 clobbered (>10% eff_x error, >5% wo error = >100x normal tol)
        out_bug1, ss_bug1 = simulate_epilogue_splitv(o_vec, z, o_norm, True, 2, bug_seg_missing_subv=True)
        y_bug1, eff_bug1 = simulate_wo_u4_decode(out_bug1, w_sub, ws_sub, 32, 1.0, ss_rows=ss_bug1, eps=eps)
        eff_scale = max(abs(v) for row in gated_ref for v in row)
        eff_rel1 = max(abs(eff_bug1[r][j] - gated_ref[r][j]) for r in range(2) for j in range(4096)) / eff_scale
        self.assertGreater(eff_rel1, 0.10, "Witness 1 (seg missing sub_v*2) must explode post-RMS activation error")
        self.assertGreater(rel_err(y_bug1), 0.05, "Witness 1 (seg missing sub_v*2) must explode wo output error (>100x tol)")

        # Witness 2: wo uses h0 = tid >> 4 instead of tid >> 5
        y_bug2, _ = simulate_wo_u4_decode(out_v2, w_sub, ws_sub, 32, 1.0, ss_rows=ss_v2, eps=eps, bug_h0_shr4=True)
        self.assertGreater(rel_err(y_bug2), 0.15, "Witness 2 (h0 = tid >> 4) must explode error")

        # Witness 3: wo forgets `+ 16` for v1 head index
        y_bug3, _ = simulate_wo_u4_decode(
            out_v2, w_sub, ws_sub, 32, 1.0, ss_rows=ss_v2, eps=eps, bug_v1_missing_plus16=True
        )
        self.assertGreater(rel_err(y_bug3), 0.15, "Witness 3 (v1 missing +16) must explode error")

        # Witness 4: wo forgets `/ 128.0f` inside inv_rms (~11.31x shrinkage -> ~91% error)
        y_bug4, _ = simulate_wo_u4_decode(
            out_v2, w_sub, ws_sub, 32, 1.0, ss_rows=ss_v2, eps=eps, bug_missing_div128=True
        )
        self.assertGreater(rel_err(y_bug4), 0.85, "Witness 4 (missing / 128.0f) must cause ~91% error")

        # Witness 5: wo forgets `+ eps` on zero row -> 0 * inf = NaN!
        o_zero, z_zero, on_zero = _make_o_vec_32heads(910, 1, "zero_row")
        out_z, ss_z = simulate_epilogue_splitv(o_zero, z_zero, on_zero, True, 4)
        _, eff_z_bad = simulate_wo_u4_decode(
            out_z, w_sub, ws_sub, 32, 1.0, ss_rows=ss_z, eps=eps, bug_missing_eps=True
        )
        self.assertTrue(
            any(math.isnan(v) for v in eff_z_bad[0]),
            "Witness 5 (missing + eps on zero row) must produce NaN",
        )

        # Witness 6: wo computes row_amax BEFORE applying inv_rms on high-DR heads
        y_bug6, _ = simulate_wo_u4_decode(
            out_v2, w_sub, ws_sub, 32, 1.0, ss_rows=ss_v2, eps=eps, bug_amax_before_scale=True
        )
        self.assertGreater(rel_err(y_bug6), 0.20, "Witness 6 (amax before inv_rms scale) must explode error")


class TestR5MetaQAClosedLoop(unittest.TestCase):
    """R5: Closed-loop Meta-QA proving 0% FP on 2 heterogeneous Goldens and 0% FN on 30 mutants."""

    def test_r5_golden_a_zero_false_positives(self) -> None:
        errs = audit_all_files(make_golden_a())
        self.assertEqual(errs, [], "Golden A triggered false positives:\n  - " + "\n  - ".join(errs))

    def test_r5_golden_b_heterogeneous_zero_false_positives(self) -> None:
        errs = audit_all_files(make_golden_b())
        self.assertEqual(errs, [], "Golden B (heterogeneous valid style) triggered false positives:\n  - " + "\n  - ".join(errs))

    def test_r5_all_30_adversarial_mutants_killed_by_exact_rule_id(self) -> None:
        self.assertGreaterEqual(len(MUTANTS), 30)
        base = make_golden_a()
        for m in MUTANTS:
            with self.subTest(mutant=m.name, expected=m.expected_rule):
                mutated = dict(base)
                self.assertIn(m.old, mutated[m.file_key], f"Mutant anchor missing in Golden A for {m.name}")
                mutated[m.file_key] = mutated[m.file_key].replace(m.old, m.new, 1)
                errs = audit_all_files(mutated)
                self.assertTrue(
                    any(e.startswith(m.expected_rule) for e in errs),
                    f"Mutant {m.name} ESCAPED rule `{m.expected_rule}`! Actual errors: {errs}",
                )


class TestLiveRepoWaveM10Q3Contracts(unittest.TestCase):
    """Live repository contract audit across the 6 Wave M10-Q3 target files (R1, R2, R3)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sources = {k: p.read_text(encoding="utf-8") for k, p in LIVE_PATHS.items()}

    def test_live_r1_gdn_splitv_kernel_and_launcher(self) -> None:
        errs = audit_r1_gdn_splitv(self.sources["gdn_hpp"], self.sources["gdn_hip"])
        self.assertEqual(errs, [], "Live R1 violations:\n  - " + "\n  - ".join(errs))

    def test_live_r2_wo_gdn_scale_kernels_and_dispatch(self) -> None:
        errs = audit_r2_wo_gdn_scale(self.sources["u4_hpp"], self.sources["u4_hip"])
        self.assertEqual(errs, [], "Live R2 violations:\n  - " + "\n  - ".join(errs))

    def test_live_r3_l2_acyclic_abi_and_seams_wiring(self) -> None:
        errs = audit_r3_abi_and_seams(
            self.sources["gdn_hpp"],
            self.sources["gdn_hip"],
            self.sources["seams_qwen4"],
            self.sources["moe_seams"],
        )
        self.assertEqual(errs, [], "Live R3 violations:\n  - " + "\n  - ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
