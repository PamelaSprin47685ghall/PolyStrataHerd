#!/usr/bin/env python3
"""Adversarial QA RED & CCT Verification Suite for Wave X3-B:
GDN Split-V (`leap_q4_gdn_fp16_splitv_scaled_musa_kernel`) 0-shfl + Native SFU + <=64 VGPR.

Target source: `features/leapquant-v3/src/gdn_leap.hip`
  - Primary kernel: `leap_q4_gdn_fp16_splitv_scaled_musa_kernel`
  - Supporting SFU helper: `dev_sigmoid` / `dev_output_gate`

Ordered Requirement Contract (precedence preserved, N = 5):
  R1 [ZERO_SHFL_BALLOT_ATOMIC_AND_CDM14_COMPAT]:
      Under MUSA view (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`),
      `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` MUST contain:
        - ZERO `__shfl*` (eliminating all 11+ `__shfl_xor_sync` / `__shfl_sync` calls),
        - ZERO `__ballot*` / `__all_sync` / `__any_sync` / `__activemask`,
        - ZERO `atomic*` / `__musa_barrier_slc` / `__threadfence*`.
      Preserves CDM-14 compatibility invariants:
        - `static_assert` for `(V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256)`
        - `static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2, ...)`
        - `__launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)`
        - `__shared__` `s_args` parking + `const __volatile__` (or `const volatile`) LICM barrier
        - `#pragma unroll 1` row loop, `leap_snap_of`, and final `sp[g] = s0; sp[8 + g] = s1;` writeback.

  R2 [NATIVE_SFU_AND_NON_MUSA_ISOLATION]:
      Under `__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`:
        - Non-`EXACT_SQRT` paths MUST have ZERO raw `rsqrtf(`/ `sqrtf(` / `expf(` / `__expf(` / `logf(` / `powf(`,
          and MUST route via `herd::musa_math::rsqrtf_fast` + `dev_output_gate` (whose `dev_sigmoid` uses
          `herd::musa_math::sigmoidf_fast`).
        - If an `if constexpr (EXACT_SQRT)` branch is present, it MUST preserve exact `sqrtf(`.
      Under non-MUSA view (`__MUSA_BUILD__=0, __MUSACC__=0, __MUSA_ARCH__=0`):
        - Both full-file non-MUSA view and the kernel's own internal `#else` branch MUST have ZERO
          `herd::musa_math` or `__musa_*` leakage.

  R3 [SMEM_2688_CLIFF_VGPR64_GUARD_0LMEM_CONVERGENT_BARRIERS]:
      - Static `__shared__` total strictly `<= 2,688 B` for BOTH `(V_SPLITS=4, BLOCK_T=256)` (128 CTA,
        100% MP saturation) AND `(V_SPLITS=2, BLOCK_T=512)` (64 CTA), so after reclaiming the 512 B
        implicit shuffle pool, ELF SMEM stays `<= 2,710 B <= 3,072 B` mp_21 4-Cluster cliff.
      - Preserves `asm volatile("" ::: "memory")` scheduling fences between the 2 `raw_fp16_dot8_decay`
        calls AND between the 2 `raw_fp16_update8_dotq` calls (preventing >64 VGPR spill/cliff).
      - Guards `<= 64 VGPR` liveness: forbids hoisting `s_v[local_r]` before `dot8_decay`, forbids
        `reduce32_sum_aligned_f4` (8x float4 = 32 VGPR burst) / >=4 concurrent `float4` locals /
        wide `#pragma unroll` on 32-lane SMEM loops, and forbids 4x `uint4` (`s2`/`s3`) bloat.
      - ZERO non-`__shared__` runtime-indexed local stack arrays (0 B LMEM).
      - ALL `__syncthreads()` strictly convergent (never inside thread-dependent `tid`/`g`/`local_r`/
        `lane`/`warp`/`row`/`threadIdx` branches), plus explicit WAR/RAW barrier discipline across
        `pred -> o` shared-slot reuse, `o -> ss_out` RAW, cross-row `t -> t+1` WAR, and ungated `ss_out`.

  R4 [HOST_CPP20_256T_512T_GUARDED_SMEM_ORACLE_AND_LIVE_SIM]:
      (a) Standalone C++20 256-thread (`V_SPLITS=4`) & 512-thread (`V_SPLITS=2`) `ucontext` CTA simulator
          with `GuardedArray`/`GuardedCell` (epoch-checked RAW/WAR/WAW + SMEM OOB + divergent barrier trap),
          executing an 18-row Constrained Combinatorial table across Algorithm G coordinates:
            Axis A: `(v_splits, block_t)` in `{(4, 256), (2, 512)}`
            Axis B: `inline_l2_qk`        in `{false, true}`
            Axis C: `exact_sqrt`          in `{false, true}` (constrained: false when !inline_l2_qk)
            Axis D: `(fixed_rows, rows)`  in `{(0, 1), (2, 2), (0, 3), (0, 4)}`
            Axis E: `(apply_gate, sig)`   in `{(false, false), (true, false), (true, true)}`
            Axis F: `snaps`               in `{0x0, 0x1, 0x2, 0x3, 0x5, 0xF}`
            Axis G: `dist`                in `{CancelExtreme, SubnormalMix, Large6e4, AllZero, NegHeavy, NonUniform}`
          Verifies 0-ULP bit-exact parity for `state`, `out`, `ss_out`, and `snap_state` against:
            (i) reference 8-thread `__shfl_xor_sync` Split-V recurrence,
            (ii) reference 4-thread `head32_512` recurrence (proving 0-ULP cross-kernel state equivalence!),
            (iii) cross-split `V2 == V4` 0-ULP identity, and
            (iv) `APPLY_GATE=true` vs `APPLY_GATE=false` ungated `ss_out` 0-ULP identity.
          Includes 7 fault-injection self-proofs (missing pred->o WAR, missing cross-row WAR, wrong pred
          associativity, asymmetric g>=4 broadcast, divergent ss_out barrier, V4 SMEM OOB, gated ss_out).
      (b) Live-repo extraction: compiles the actual `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` from
          `gdn_leap.hip` under `g++ -std=c++20 -O2 -Wall -Wextra -Werror` with ZERO `__shfl*`/`__ballot*`/
          `atomic*` declarations, and executes it across 256T & 512T host fibers under 3 adversarial
          schedules (forward, reverse, interleaved-warp) for 8 instantiations + V2==V4 parity.

  R5 [META_QA_DUAL_STYLE_CLEAN_AND_22_SCALPEL_MUTANTS]:
      Two heterogeneous valid clean fixtures (Style A: union SMEM + scalar b0..b3 reducer; Style B:
      separate `s_red[3][kRowsPerCta]` + `herd::musa_reduce::reduce32_sum_tree` + MUSA-only outer guard)
      yield 0 false positives statically AND compile/pass the live-extraction 256T/512T runner.
      22 single-point scalpel mutants are each killed by their exact expected Rule ID.

Power-Set CCT Priority Subsets (from 2^5 over {R1, R2, R3, R4, R5}):
  - {} / degenerate      : AllZero & rows=1, snaps=0, !inline_l2_qk, !apply_gate
  - {R1}                 : 0-shfl/0-ballot/0-atomic + CDM-14 static_assert & s_args invariants
  - {R2}                 : MUSA native SFU + non-MUSA isolation (both file & kernel internal `#else`)
  - {R3}                 : <=2,688 B V2/V4 SMEM cliff + asm fences + 0 LMEM + barrier convergence
  - {R1, R3}             : Eliminating shfl forces SMEM buffers & WAR/RAW barriers without breaching 2,688 B or 64 VGPR
  - {R1, R2, R3}         : Live repo full static contract audit + cross-interaction mutants
  - {R1, R3, R4}         : Multi-row (FIXED_ROWS=2 / rows=3,4) 0-shfl SMEM reuse + cross-row WAR + V2==V4 + head32_512 0-ULP
  - {R2, R4}             : EXACT_SQRT vs rsqrtf_fast & SiLU vs Sigmoid gate + ungated ss_out invariance
  - {R1, R2, R3, R4, R5} : Dual-style clean goldens through BOTH static auditor AND 256T/512T live runner + 20 mutants + 7 fault injections

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/leapquant-v3/tests/musa_wave_x3_gdn_splitv_0shfl_test.py
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
COMPAT_INC = ROOT / "features" / "musa-compat" / "include"

KERNEL_NAME = "leap_q4_gdn_fp16_splitv_scaled_musa_kernel"
SMEM_LIMIT_BYTES = 2688


# =============================================================================
# 1. C++ Lexical, Preprocessor & AST-light Slicing Helpers
# =============================================================================


def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and line counts."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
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
                if c == q:
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j < 0:
                break
            out.append("\n")
            i = j + 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j < 0:
                break
            out.append("\n" * src[i : j + 2].count("\n"))
            i = j + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_cond(expr: str, macros: Dict[str, int]) -> Optional[bool]:
    s = expr.strip()
    if not s:
        return None

    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        if name in macros:
            return "1" if macros[name] else "0"
        return f"__UNK_{name}__"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)\b", repl_def, s)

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
        if "&&" in s and "||" not in s:
            parts = [_eval_pp_cond(p, macros) for p in expr.split("&&")]
            return False if any(p is False for p in parts) else None
        if "||" in s and "&&" not in s:
            parts = [_eval_pp_cond(p, macros) for p in expr.split("||")]
            return True if any(p is True for p in parts) else None
        return None
    py_expr = re.sub(r"!(?!=)", " not ", s.replace("&&", " and ").replace("||", " or "))
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return None


def eval_preprocessor(src: str, macros: Dict[str, int]) -> str:
    """Evaluate `#if/#ifdef/#ifndef/#elif/#else/#endif` for `macros`; keep unknown branches."""
    stack: List[Tuple[bool, bool, bool, bool]] = []
    out: List[str] = []
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", st)
            if m:
                kw, arg = m.group(1), m.group(2).strip()
                p_act = stack[-1][1] if stack else True
                if kw == "if":
                    val = _eval_pp_cond(arg, macros)
                    if val is None:
                        stack.append((p_act, p_act, False, False))
                    else:
                        stack.append((p_act, p_act and val, val, True))
                elif kw == "ifdef":
                    name = arg.split()[0] if arg else ""
                    if name in macros:
                        val = bool(macros[name])
                        stack.append((p_act, p_act and val, val, True))
                    else:
                        stack.append((p_act, p_act, False, False))
                elif kw == "ifndef":
                    name = arg.split()[0] if arg else ""
                    if name in macros:
                        val = not bool(macros[name])
                        stack.append((p_act, p_act and val, val, True))
                    else:
                        stack.append((p_act, p_act, False, False))
                elif kw == "elif" and stack:
                    pa, _, taken, known = stack.pop()
                    val = _eval_pp_cond(arg, macros)
                    if not known or val is None:
                        stack.append((pa, pa and not taken, taken, False))
                    else:
                        take = (not taken) and val
                        stack.append((pa, pa and take, taken or val, True))
                elif kw == "else" and stack:
                    pa, _, taken, known = stack.pop()
                    if known:
                        stack.append((pa, pa and not taken, True, True))
                    else:
                        stack.append((pa, pa, True, False))
                elif kw == "endif" and stack:
                    stack.pop()
                out.append("\n")
                continue
        active = stack[-1][1] if stack else True
        out.append(line if active else "\n")
    return "".join(out)


def find_matching_delim(src: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    in_str = False
    in_chr = False
    esc = False
    for i in range(open_pos, len(src)):
        ch = src[i]
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if in_chr:
            if ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "'":
            in_chr = True
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_with_prefix(src: str, func_name: str) -> str:
    """Extract full C++ function/template definition including template<...> & attributes."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        before = src[max(0, m.start() - 200) : m.start()].rstrip()
        if before.endswith((".", "->", "=", "(", ",", "?", ":", "!", "+", "-", "/", "|", "<")):
            continue
        if re.search(r"\b(?:return|if|while|for|switch|else|case|sizeof|decltype|catch)\s*$", before):
            continue
        if not re.search(r"(?:\w|>|\*|&|\))\s*$", before):
            continue
        open_p = m.end() - 1
        close_p = find_matching_delim(src, open_p, "(", ")")
        if close_p < 0:
            continue
        k = close_p + 1
        while k < len(src) and src[k] not in "{;":
            k += 1
        if k >= len(src) or src[k] != "{":
            continue
        close_b = find_matching_delim(src, k, "{", "}")
        if close_b < 0:
            continue
        scan_lo = max(0, m.start() - 600)
        prefix_chunk = src[scan_lo : m.start()]
        decl_start = scan_lo
        for sep_idx in range(len(prefix_chunk) - 1, -1, -1):
            if prefix_chunk[sep_idx] in ";{}":
                decl_start = scan_lo + sep_idx + 1
                break
        # Strip leading preprocessor lines if they aren't part of the function signature
        chunk = src[decl_start : close_b + 1]
        lines = chunk.splitlines(keepends=True)
        while lines and (not lines[0].strip() or lines[0].lstrip().startswith("#")):
            lines.pop(0)
        return "".join(lines)
    return ""


def extract_brace_body(fn_src: str) -> str:
    idx = fn_src.find("{")
    if idx < 0:
        return ""
    end = find_matching_delim(fn_src, idx, "{", "}")
    return fn_src[idx + 1 : end] if end > idx else ""


def extract_header_prefix(fn_src: str) -> str:
    idx = fn_src.find("{")
    return fn_src[:idx] if idx >= 0 else fn_src


def split_top_level_csv(text: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in text:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


# =============================================================================
# 2. Static SMEM Estimator (V_SPLITS x BLOCK_T Aware, Struct + Union + Align)
# =============================================================================

_LP64_TYPE_SIZE_ALIGN: Dict[str, Tuple[int, int]] = {
    "bool": (1, 1),
    "char": (1, 1),
    "signed char": (1, 1),
    "unsigned char": (1, 1),
    "int8_t": (1, 1),
    "uint8_t": (1, 1),
    "std::int8_t": (1, 1),
    "std::uint8_t": (1, 1),
    "short": (2, 2),
    "unsigned short": (2, 2),
    "int16_t": (2, 2),
    "uint16_t": (2, 2),
    "std::int16_t": (2, 2),
    "std::uint16_t": (2, 2),
    "__half": (2, 2),
    "half": (2, 2),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "std::int32_t": (4, 4),
    "std::uint32_t": (4, 4),
    "float": (4, 4),
    "__half2": (4, 4),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "std::int64_t": (8, 8),
    "std::uint64_t": (8, 8),
    "size_t": (8, 8),
    "std::size_t": (8, 8),
    "uintptr_t": (8, 8),
    "std::uintptr_t": (8, 8),
    "double": (8, 8),
    "float2": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "float4": (16, 16),
    "uint4": (16, 16),
    "int4": (16, 16),
}


def _eval_dim_expr(expr: str, env: Dict[str, int]) -> int:
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    for k, v in env.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    s = s.replace("/", "//")
    if not re.fullmatch(r"[0-9+\-*()\s/]+", s):
        raise ValueError(f"cannot statically evaluate SMEM dimension: {expr!r}")
    return int(eval(s, {"__builtins__": {}}, {}))  # noqa: S307


def _extract_constexpr_ints(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    pat = re.compile(
        r"\b(?:static\s+)?constexpr\s+(?:unsigned\s+int|unsigned|int|int32_t|uint32_t|size_t|std::size_t)\s+"
        r"([A-Za-z_]\w*)\s*=\s*([^;]+);"
    )
    for _ in range(3):
        for m in pat.finditer(body):
            name, expr = m.group(1), m.group(2).strip()
            t = re.match(r"^\(?([^?]+?)\)?\s*\?\s*([^:]+?)\s*:\s*(.+)$", expr)
            if t:
                c_s = t.group(1).strip()
                for k, v in env.items():
                    c_s = re.sub(rf"\b{re.escape(k)}\b", str(v), c_s)
                c_s = c_s.replace("&&", " and ").replace("||", " or ")
                try:
                    cond_v = bool(eval(c_s, {"__builtins__": {}}, {}))  # noqa: S307
                    env[name] = _eval_dim_expr(t.group(2) if cond_v else t.group(3), env)
                except Exception:
                    pass
                continue
            try:
                env[name] = _eval_dim_expr(expr, env)
            except Exception:
                pass
    return env


def _type_size_align(type_str: str) -> Tuple[int, int]:
    t = re.sub(r"\b(?:const|volatile|__volatile__|__restrict__|restrict)\b", "", type_str)
    t = re.sub(r"\balignas\s*\([^)]*\)", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if "*" in t:
        return (8, 8)
    if t in _LP64_TYPE_SIZE_ALIGN:
        return _LP64_TYPE_SIZE_ALIGN[t]
    raise ValueError(f"unsupported __shared__ element type: {type_str!r}")


def _aggregate_size_align(kind: str, agg_body: str, env: Dict[str, int]) -> Tuple[int, int]:
    offset = 0
    max_sz = 0
    max_align = 1
    pos = 0
    n = len(agg_body)
    while pos < n:
        while pos < n and agg_body[pos] in " \t\r\n;":
            pos += 1
        if pos >= n:
            break
        m_sub = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\b[^{;]*\{", agg_body[pos:])
        if m_sub:
            sub_kind = m_sub.group(1)
            open_b = pos + m_sub.end() - 1
            close_b = find_matching_delim(agg_body, open_b, "{", "}")
            if close_b < 0:
                raise ValueError("unterminated nested struct/union")
            semi = agg_body.find(";", close_b)
            tail = agg_body[close_b + 1 : semi] if semi > close_b else ""
            sub_sz, sub_al = _aggregate_size_align(sub_kind, agg_body[open_b + 1 : close_b], env)
            cnt = 1
            for bm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                cnt *= _eval_dim_expr(bm.group(1), env)
            total_sub = sub_sz * cnt
            max_align = max(max_align, sub_al)
            if kind == "union":
                max_sz = max(max_sz, total_sub)
            else:
                offset = ((offset + sub_al - 1) // sub_al) * sub_al + total_sub
            pos = (semi + 1) if semi >= 0 else n
            continue
        semi = agg_body.find(";", pos)
        if semi < 0:
            break
        stmt = agg_body[pos:semi].strip()
        pos = semi + 1
        if not stmt:
            continue
        stmt_clean = re.sub(r"\balignas\s*\([^)]*\)", "", stmt).strip()
        m_head = re.match(
            r"^((?:(?:const|volatile|__volatile__|unsigned|signed|long|short)\s+)*"
            r"(?:std::)?[A-Za-z_]\w*(?:\s*\*)*)\s+(.+)$",
            stmt_clean,
            flags=re.S,
        )
        if not m_head:
            raise ValueError(f"cannot parse aggregate field: {stmt!r}")
        base_type = m_head.group(1).strip()
        for decl in split_top_level_csv(m_head.group(2)):
            d = decl.strip()
            if not d:
                continue
            ptr_in_decl = "*" in d.split("[")[0]
            sz, al = (8, 8) if ptr_in_decl else _type_size_align(base_type)
            cnt = 1
            for bm in re.finditer(r"\[\s*([^\]]+)\s*\]", d):
                cnt *= _eval_dim_expr(bm.group(1), env)
            field_sz = sz * cnt
            max_align = max(max_align, al)
            if kind == "union":
                max_sz = max(max_sz, field_sz)
            else:
                offset = ((offset + al - 1) // al) * al + field_sz
    raw = max_sz if kind == "union" else offset
    aligned = ((raw + max_align - 1) // max_align) * max_align if raw > 0 else 0
    return aligned, max_align


def estimate_splitv_smem_bytes(kernel_body: str, v_splits: int, block_t: int) -> Tuple[int, List[str]]:
    """Compute exact static `__shared__` byte footprint for `(V_SPLITS, BLOCK_T)`."""
    base_env = {
        "kHeadDim": 128,
        "V_SPLITS": v_splits,
        "BLOCK_T": block_t,
        "kRowsPerCta": 128 // v_splits,
    }
    env = _extract_constexpr_ints(kernel_body, base_env)

    # Collect named struct/union types declared inside kernel body
    named_aggs: Dict[str, int] = {}
    for ms in re.finditer(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{", kernel_body):
        b_open = ms.end() - 1
        b_close = find_matching_delim(kernel_body, b_open, "{", "}")
        if b_close > b_open:
            sz, _ = _aggregate_size_align(ms.group(1), kernel_body[b_open + 1 : b_close], env)
            named_aggs[ms.group(2)] = sz

    total = 0
    details: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", kernel_body[pos:])
        if not m:
            break
        cur = pos + m.end()
        rest = kernel_body[cur:]
        m_agg = re.match(r"\s*(?:alignas\s*\([^)]*\)\s*)?(struct|union)\b[^{;]*\{", rest)
        if m_agg:
            kind = m_agg.group(1)
            b_open = cur + m_agg.end() - 1
            b_close = find_matching_delim(kernel_body, b_open, "{", "}")
            if b_close < 0:
                raise ValueError("unterminated __shared__ struct/union")
            semi = kernel_body.find(";", b_close)
            tail = kernel_body[b_close + 1 : semi].strip() if semi > b_close else ""
            sz, _ = _aggregate_size_align(kind, kernel_body[b_open + 1 : b_close], env)
            cnt = 1
            for bm in re.finditer(r"\[\s*([^\]]+)\s*\]", tail):
                cnt *= _eval_dim_expr(bm.group(1), env)
            b = sz * cnt
            total += b
            details.append(f"{kind} {tail or 'anon'}={b}B")
            pos = (semi + 1) if semi > b_close else (b_close + 1)
            continue

        semi = kernel_body.find(";", cur)
        if semi < 0:
            break
        decl = re.sub(r"\balignas\s*\([^)]*\)", "", kernel_body[cur:semi]).strip()
        pos = semi + 1
        if not decl:
            continue

        m_named = re.match(r"^(?:(?:struct|union)\s+)?([A-Za-z_]\w*)\s+([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)$", decl)
        if m_named and m_named.group(1) in named_aggs:
            cnt = 1
            for bm in re.finditer(r"\[\s*([^\]]+)\s*\]", m_named.group(3)):
                cnt *= _eval_dim_expr(bm.group(1), env)
            b = named_aggs[m_named.group(1)] * cnt
            total += b
            details.append(f"{m_named.group(2)}={b}B")
            continue

        m_head = re.match(
            r"^((?:(?:const|volatile|__volatile__|unsigned|signed|long|short)\s+)*"
            r"(?:std::)?[A-Za-z_]\w*(?:\s*\*)*)\s+(.+)$",
            decl,
            flags=re.S,
        )
        if not m_head:
            raise ValueError(f"cannot parse __shared__ decl: {decl!r}")
        base_type = m_head.group(1).strip()
        for item in split_top_level_csv(m_head.group(2)):
            it = item.strip()
            if not it:
                continue
            ptr_in_decl = "*" in it.split("[")[0]
            sz, _ = (8, 8) if ptr_in_decl else _type_size_align(base_type)
            cnt = 1
            for bm in re.finditer(r"\[\s*([^\]]+)\s*\]", it):
                cnt *= _eval_dim_expr(bm.group(1), env)
            b = sz * cnt
            total += b
            vname = it.split("[")[0].lstrip("*& ").strip()
            details.append(f"{vname}={b}B")
    return total, details


# =============================================================================
# 3. Control-Flow / Barrier Convergence, Shared Slot Reuse & Local Array Scanner
# =============================================================================

THREAD_VAR_RE = re.compile(r"\b(?:tid|lane|g|row|local_r|warp|threadIdx)\b")


def scan_syncthreads_convergence(fn_body: str) -> List[Tuple[int, bool, str]]:
    """Return `(offset, is_divergent, reason)` for every `__syncthreads()` in `fn_body`.

    `if constexpr (...)` is compile-time uniform (convergent).
    `if (t + 1 < n_rows)` is CTA-uniform (convergent).
    Any `if` / `else if` / `else` whose condition touches `tid`/`g`/`local_r`/`lane`/`warp`/`row`/`threadIdx`
    marks enclosed `__syncthreads()` as divergent!
    """
    results: List[Tuple[int, bool, str]] = []
    block_stack: List[Tuple[bool, str]] = []
    pending_cond: Optional[Tuple[bool, str]] = None
    last_if_divergent: List[Tuple[int, bool, str]] = []

    i = 0
    n = len(fn_body)
    while i < n:
        ch = fn_body[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "#":
            nl = fn_body.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if ch in ('"', "'"):
            q = ch
            j = i + 1
            while j < n:
                if fn_body[j] == "\\":
                    j += 2
                elif fn_body[j] == q:
                    j += 1
                    break
                else:
                    j += 1
            i = j
            continue
        if ch == "{":
            if pending_cond is not None:
                block_stack.append(pending_cond)
                pending_cond = None
            else:
                block_stack.append((False, "block"))
            i += 1
            continue
        if ch == "}":
            if block_stack:
                popped = block_stack.pop()
                if popped[1].startswith("if"):
                    last_if_divergent = [x for x in last_if_divergent if x[0] < len(block_stack)]
                    last_if_divergent.append((len(block_stack), popped[0], popped[1]))
            pending_cond = None
            i += 1
            continue
        if ch == ";":
            if pending_cond is not None and pending_cond[1].startswith("if"):
                last_if_divergent = [x for x in last_if_divergent if x[0] < len(block_stack)]
                last_if_divergent.append((len(block_stack), pending_cond[0], pending_cond[1]))
            pending_cond = None
            i += 1
            continue

        m_else_if = re.match(r"else\s+if\b", fn_body[i:])
        if m_else_if:
            prev_div = any(d == len(block_stack) and dv for d, dv, _ in last_if_divergent)
            j = i + m_else_if.end()
            while j < n and fn_body[j].isspace():
                j += 1
            is_ce = False
            if fn_body[j:].startswith("constexpr"):
                is_ce = True
                j += len("constexpr")
                while j < n and fn_body[j].isspace():
                    j += 1
            if j < n and fn_body[j] == "(":
                cend = find_matching_delim(fn_body, j, "(", ")")
                cond_txt = fn_body[j + 1 : cend] if cend > j else ""
                is_div = False if is_ce else (prev_div or bool(THREAD_VAR_RE.search(cond_txt)))
                pending_cond = (is_div, f"if({cond_txt.strip()[:48]})")
                i = (cend + 1) if cend >= 0 else (j + 1)
                continue

        m_else = re.match(r"else\b", fn_body[i:])
        if m_else:
            prev_entry = [x for x in last_if_divergent if x[0] == len(block_stack)]
            is_div = prev_entry[-1][1] if prev_entry else False
            lbl = f"else_of_{prev_entry[-1][2]}" if prev_entry else "else"
            pending_cond = (is_div, lbl)
            i += m_else.end()
            continue

        m_if = re.match(r"if\b", fn_body[i:])
        if m_if:
            j = i + m_if.end()
            while j < n and fn_body[j].isspace():
                j += 1
            is_ce = False
            if fn_body[j:].startswith("constexpr"):
                is_ce = True
                j += len("constexpr")
                while j < n and fn_body[j].isspace():
                    j += 1
            if j < n and fn_body[j] == "(":
                cend = find_matching_delim(fn_body, j, "(", ")")
                cond_txt = fn_body[j + 1 : cend] if cend > j else ""
                is_div = False if is_ce else bool(THREAD_VAR_RE.search(cond_txt))
                pending_cond = (is_div, f"if({cond_txt.strip()[:48]})")
                i = (cend + 1) if cend >= 0 else (j + 1)
                continue

        m_sync = re.match(r"__syncthreads\s*\(\s*\)", fn_body[i:])
        if m_sync:
            div_reasons = [lbl for dv, lbl in block_stack if dv]
            if pending_cond is not None and pending_cond[0]:
                div_reasons.append(pending_cond[1])
            results.append((i, bool(div_reasons), " -> ".join(div_reasons)))
            i += m_sync.end()
            continue

        m_tok = re.match(r"[A-Za-z_]\w*|\d+", fn_body[i:])
        if m_tok:
            i += m_tok.end()
        else:
            i += 1
    return results


def strip_shared_and_type_blocks(fn_body: str) -> str:
    """Remove `__shared__ ...;` declarations (including struct/union bodies) for local-array scan."""
    out: List[str] = []
    pos = 0
    n = len(fn_body)
    while pos < n:
        m = re.search(r"\b__shared__\b", fn_body[pos:])
        if not m:
            out.append(fn_body[pos:])
            break
        out.append(fn_body[pos : pos + m.start()])
        cur = pos + m.end()
        m_agg = re.match(r"\s*(?:alignas\s*\([^)]*\)\s*)?(?:struct|union)\b[^{;]*\{", fn_body[cur:])
        if m_agg:
            b_open = cur + m_agg.end() - 1
            b_close = find_matching_delim(fn_body, b_open, "{", "}")
            semi = fn_body.find(";", b_close) if b_close >= 0 else -1
            pos = (semi + 1) if semi >= 0 else n
            continue
        semi = fn_body.find(";", cur)
        pos = (semi + 1) if semi >= 0 else n
    return "".join(out)


def find_runtime_indexed_local_arrays(fn_body: str) -> List[str]:
    """Detect non-`__shared__`, non-`constexpr`, non-`static` local arrays indexed by runtime expressions."""
    cleaned = strip_shared_and_type_blocks(fn_body)
    # Also remove named struct/union type definitions
    pos = 0
    no_types: List[str] = []
    while pos < len(cleaned):
        m = re.search(r"\b(?:struct|union)\s+[A-Za-z_]\w*\s*\{", cleaned[pos:])
        if not m:
            no_types.append(cleaned[pos:])
            break
        no_types.append(cleaned[pos : pos + m.start()])
        b_open = pos + m.end() - 1
        b_close = find_matching_delim(cleaned, b_open, "{", "}")
        semi = cleaned.find(";", b_close) if b_close >= 0 else -1
        pos = (semi + 1) if semi >= 0 else len(cleaned)
    scan_txt = "".join(no_types)

    decl_re = re.compile(
        r"(?m)^\s*(?!static\b)(?!constexpr\b)(?:const\s+)?"
        r"(?:(?:unsigned|signed|long|short)\s+)*"
        r"(?:std::)?(?:float|double|int|unsigned|uint\d+_t|int\d+_t|size_t|uint4|float4|float2|uint2|__half|__half2|bool|char)"
        r"\s+([A-Za-z_]\w*(?:\s*\[[^\]]+\])+(?:\s*,\s*[A-Za-z_]\w*(?:\s*\[[^\]]+\])+)*)\s*(?:=\s*\{[^}]*\})?\s*;"
    )
    hits: List[str] = []
    for dm in decl_re.finditer(scan_txt):
        for item in split_top_level_csv(dm.group(1)):
            arr_name = item.split("[")[0].strip()
            if not arr_name:
                continue
            # Check all index uses of `arr_name[...]` after its declaration
            after_decl = scan_txt[dm.end() :]
            for im in re.finditer(rf"\b{re.escape(arr_name)}\s*\[([^\]]+)\]", after_decl):
                idx_expr = im.group(1).strip()
                if not re.fullmatch(r"\d+[uUlL]*", idx_expr):
                    hits.append(f"{arr_name}[{idx_expr}]")
                    break
    return hits


def extract_shared_roots(fn_body: str) -> Set[str]:
    """Return all `__shared__` array/union-field root tokens (e.g. `s_out`, `s_red`, `sm.s_red`)."""
    roots: Set[str] = set()
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", fn_body[pos:])
        if not m:
            break
        cur = pos + m.end()
        m_agg = re.match(r"\s*(?:alignas\s*\([^)]*\)\s*)?(struct|union)\b[^{;]*\{", fn_body[cur:])
        if m_agg:
            kind = m_agg.group(1)
            b_open = cur + m_agg.end() - 1
            b_close = find_matching_delim(fn_body, b_open, "{", "}")
            semi = fn_body.find(";", b_close) if b_close >= 0 else -1
            var_name = fn_body[b_close + 1 : semi].strip().split("[")[0].strip() if semi > b_close else ""
            if kind == "union" and var_name:
                roots.add(var_name)
                for fm in re.finditer(r"\b([A-Za-z_]\w*)\s*\[", fn_body[b_open + 1 : b_close]):
                    roots.add(f"{var_name}.{fm.group(1)}")
            pos = (semi + 1) if semi > b_close else (b_close + 1)
            continue
        semi = fn_body.find(";", cur)
        if semi < 0:
            break
        for nm in re.findall(r"\b([A-Za-z_]\w*)\s*\[", fn_body[cur:semi]):
            roots.add(nm)
        pos = semi + 1
    return roots


def shared_slot_writes(region: str, shared_roots: Set[str]) -> Tuple[Set[str], Dict[str, int]]:
    """Return (set of written shared roots, map root -> first char offset in `region`).
    Union fields `sm.foo` canonicalize to their union container `sm` so cross-member WAR is tracked!
    """
    written: Set[str] = set()
    first_pos: Dict[str, int] = {}
    for root in shared_roots:
        m = re.search(rf"\b{re.escape(root)}(?:\s*\[[^\]]+\])+\s*(?:[+\-*/]?=(?!=))", region)
        if m:
            canon = root.split(".")[0] if "." in root else root
            written.add(canon)
            if canon not in first_pos or m.start() < first_pos[canon]:
                first_pos[canon] = m.start()
    return written, first_pos


def extract_explicit_non_musa_else_blocks(fn_body: str) -> str:
    """Extract only explicit non-MUSA fallback branches inside `fn_body`
    (e.g. `#if defined(__MUSA_BUILD__) ... #else <HERE> #endif` or `#if !defined(__MUSA_BUILD__) <HERE> #endif`).
    Avoids false positives when a MUSA-only kernel lives entirely inside an outer `#if defined(__MUSA_BUILD__)`.
    """
    musa_on = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
    musa_off = {"__MUSA_BUILD__": 0, "__MUSACC__": 0, "__MUSA_ARCH__": 0}
    out: List[str] = []
    # Stack entries: (is_musa_guard, active_when_musa_off, active_when_musa_on)
    stack: List[Tuple[bool, bool, bool]] = []
    for line in fn_body.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", st)
            if m:
                kw, arg = m.group(1), m.group(2).strip()
                if kw == "if":
                    v_on = _eval_pp_cond(arg, musa_on)
                    v_off = _eval_pp_cond(arg, musa_off)
                    is_mg = (v_on is not None and v_off is not None and v_on != v_off)
                    stack.append((is_mg, bool(v_off) if is_mg else False, bool(v_on) if is_mg else False))
                elif kw == "ifdef":
                    nm = arg.split()[0] if arg else ""
                    is_mg = nm in musa_on
                    stack.append((is_mg, False, is_mg))
                elif kw == "ifndef":
                    nm = arg.split()[0] if arg else ""
                    is_mg = nm in musa_on
                    stack.append((is_mg, is_mg, False))
                elif kw == "elif" and stack:
                    prev_mg, _, _ = stack.pop()
                    v_on = _eval_pp_cond(arg, musa_on)
                    v_off = _eval_pp_cond(arg, musa_off)
                    is_mg = prev_mg or (v_on is not None and v_off is not None and v_on != v_off)
                    stack.append((is_mg, bool(v_off) if is_mg else False, bool(v_on) if is_mg else False))
                elif kw == "else" and stack:
                    prev_mg, prev_off, prev_on = stack.pop()
                    stack.append((prev_mg, (not prev_off) if prev_mg else False, (not prev_on) if prev_mg else False))
                elif kw == "endif" and stack:
                    stack.pop()
                continue
        if any(mg and act_off and not act_on for mg, act_off, act_on in stack):
            out.append(line)
    return "".join(out)


def strip_exact_sqrt_blocks(fn_body: str) -> Tuple[str, List[str]]:
    """Return (body_without_exact_sqrt_if_blocks, list_of_exact_sqrt_branch_bodies)."""
    exact_bodies: List[str] = []
    out: List[str] = []
    pos = 0
    pat = re.compile(r"\bif\s+constexpr\s*\(\s*EXACT_SQRT\s*\)\s*\{")
    while True:
        m = pat.search(fn_body, pos)
        if not m:
            out.append(fn_body[pos:])
            break
        out.append(fn_body[pos : m.start()])
        b_open = m.end() - 1
        b_close = find_matching_delim(fn_body, b_open, "{", "}")
        if b_close < 0:
            out.append(fn_body[m.start() :])
            break
        exact_bodies.append(fn_body[b_open + 1 : b_close])
        out.append("/*EXACT_SQRT_BRANCH*/")
        pos = b_close + 1
    return "".join(out), exact_bodies


# =============================================================================
# 4. Core Static Contract Auditor (R1 + R2 + R3)
# =============================================================================

RAW_MATH_RE = re.compile(r"(?<![A-Za-z0-9_:])\b(?:rsqrtf|sqrtf|expf|__expf|logf|powf)\s*\(")
ASM_MEM_FENCE_RE = re.compile(r'\basm\s+(?:__volatile__|volatile)\s*\(\s*""\s*:::\s*"memory"\s*\)')


def audit_splitv_0shfl(gdn_src: str) -> List[Tuple[str, str]]:
    """Audit R1 + R2 + R3 on `gdn_leap.hip` (or a clean/mutated fixture)."""
    errs: List[Tuple[str, str]] = []
    no_comments = strip_comments(gdn_src)

    musa_macros = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
    non_musa_macros = {"__MUSA_BUILD__": 0, "__MUSACC__": 0, "__MUSA_ARCH__": 0}

    musa_src = eval_preprocessor(no_comments, musa_macros)
    non_musa_src = eval_preprocessor(no_comments, non_musa_macros)

    kfn_musa = extract_function_with_prefix(musa_src, KERNEL_NAME)
    if not kfn_musa:
        errs.append(("R1_KERNEL_MISSING", f"`{KERNEL_NAME}` not found under MUSA view"))
        return errs

    kheader = extract_header_prefix(kfn_musa)
    kbody = extract_brace_body(kfn_musa)

    # Also extract raw (un-preprocessed) kernel definition so we can check its internal `#else` non-MUSA branch!
    kfn_raw = extract_function_with_prefix(no_comments, KERNEL_NAME)

    # -------------------------------------------------------------------------
    # R1: 0-shfl / 0-ballot / 0-atomic + CDM-14 compatibility invariants
    # -------------------------------------------------------------------------
    shfl_hits = re.findall(r"\b__shfl\w*\b", kbody)
    if shfl_hits:
        errs.append((
            "R1_SHFL_REMAINS",
            f"`{KERNEL_NAME}` still contains {len(shfl_hits)} __shfl* call(s) under MUSA: {sorted(set(shfl_hits))}",
        ))

    bad_sync_hits = re.findall(
        r"\b(?:__ballot\w*|__all_sync|__any_sync|__activemask|__musa_barrier_slc|__threadfence\w*|"
        r"atomic(?:Add|Sub|Or|And|Xor|Max|Min|CAS|Exch))\b",
        kbody,
    )
    if bad_sync_hits:
        errs.append((
            "R1_BALLOT_OR_ATOMIC_REMAINS",
            f"`{KERNEL_NAME}` contains forbidden ballot/atomic/fence op(s): {sorted(set(bad_sync_hits))}",
        ))

    # Preserve CDM-14 compatibility invariants
    has_vs_bt_assert = bool(
        re.search(
            r"static_assert\s*\([^;]*V_SPLITS\s*==\s*2[^;]*BLOCK_T\s*==\s*512[^;]*V_SPLITS\s*==\s*4[^;]*BLOCK_T\s*==\s*256",
            kbody,
            re.S,
        )
    )
    has_fixed_rows_assert = bool(
        re.search(r"static_assert\s*\([^;]*FIXED_ROWS\s*==\s*0\s*\|\|\s*FIXED_ROWS\s*==\s*2\b", kbody, re.S)
        or re.search(r"static_assert\s*\([^;]*FIXED_ROWS\s*==\s*2\s*\|\|\s*FIXED_ROWS\s*==\s*0\b", kbody, re.S)
    )
    has_launch_bounds = bool(
        re.search(r"__launch_bounds__\s*\(\s*BLOCK_T\s*,\s*BLOCK_T\s*==\s*256\s*\?\s*4\s*:\s*2\s*\)", kheader)
    )
    has_s_args = bool(
        re.search(r"\b__shared__\s+struct(?:\s+\w+)?\s*\{.*?\}\s*s_args\s*;", kbody, re.S)
        or re.search(r"\b__shared__\s+(?:struct\s+)?\w+\s+s_args\s*;", kbody)
    )
    has_volatile_ref = bool(
        re.search(r"\bconst\s+(?:__volatile__|volatile)\s+[\w:<>\s]+&\s*\w+\s*=\s*s_args\s*;", kbody)
    )
    m_loop = re.search(r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;", kbody)
    has_unroll1_row_loop = bool(
        m_loop and re.search(r"#\s*pragma\s+unroll\s+1\b", kbody[max(0, m_loop.start() - 120) : m_loop.start()])
    )
    has_snap_and_wb = (
        "leap_snap_of" in kbody
        and bool(re.search(r"sp\s*\[\s*g\s*\]\s*=\s*s0\s*;", kbody))
        and bool(re.search(r"sp\s*\[\s*8\s*\+\s*g\s*\]\s*=\s*s1\s*;", kbody))
    )
    if not (
        has_vs_bt_assert
        and has_fixed_rows_assert
        and has_launch_bounds
        and has_s_args
        and has_volatile_ref
        and has_unroll1_row_loop
        and has_snap_and_wb
    ):
        missing = []
        if not has_vs_bt_assert:
            missing.append("V_SPLITS/BLOCK_T static_assert")
        if not has_fixed_rows_assert:
            missing.append("FIXED_ROWS==0||2 static_assert")
        if not has_launch_bounds:
            missing.append("__launch_bounds__(BLOCK_T, BLOCK_T==256?4:2)")
        if not has_s_args:
            missing.append("__shared__ s_args")
        if not has_volatile_ref:
            missing.append("const __volatile__ s_args ref")
        if not has_unroll1_row_loop:
            missing.append("#pragma unroll 1 row loop")
        if not has_snap_and_wb:
            missing.append("leap_snap_of / sp[g]=s0; sp[8+g]=s1")
        errs.append(("R1_CDM14_STATIC_ASSERT_OR_BOUNDS", f"broken CDM-14 invariants: {', '.join(missing)}"))

    # -------------------------------------------------------------------------
    # R2: Native SFU under __MUSA_ARCH__=210 + Non-MUSA zero leakage
    # -------------------------------------------------------------------------
    non_exact_body, exact_branches = strip_exact_sqrt_blocks(kbody)
    raw_math_hits = RAW_MATH_RE.findall(non_exact_body)
    if raw_math_hits:
        errs.append((
            "R2_RAW_MATH_IN_MUSA_VIEW",
            f"non-EXACT_SQRT MUSA path contains raw software math call(s): {sorted(set(h.strip() for h in raw_math_hits))}",
        ))
    if "herd::musa_math::rsqrtf_fast" not in non_exact_body or "dev_output_gate" not in kbody:
        errs.append((
            "R2_SFU_FAST_MATH_MISSING",
            "MUSA path must use `herd::musa_math::rsqrtf_fast` and `dev_output_gate`",
        ))
    for eb in exact_branches:
        if "sqrtf(" not in eb or "rsqrtf_fast" in eb:
            errs.append(("R2_EXACT_SQRT_BROKEN", "EXACT_SQRT branch must preserve exact `sqrtf(` without rsqrtf_fast"))

    dev_sig_fn = extract_function_with_prefix(musa_src, "dev_sigmoid")
    if dev_sig_fn:
        sig_body = extract_brace_body(dev_sig_fn)
        if "herd::musa_math::sigmoidf_fast" not in sig_body or RAW_MATH_RE.search(sig_body):
            errs.append((
                "R2_DEV_SIGMOID_NOT_SFU",
                "dev_sigmoid under MUSA must route through `herd::musa_math::sigmoidf_fast` with 0 raw expf()",
            ))

    # Non-MUSA leakage check: full file AND any explicit internal non-MUSA `#else`/`#if !defined(__MUSA_*)` branch
    if re.search(r"\bherd::musa_math\b|\b__musa_\w+", non_musa_src):
        errs.append(("R2_NON_MUSA_LEAK", "full-file non-MUSA view leaks `herd::musa_math` or `__musa_*`"))
    if kfn_raw:
        kbody_else = extract_explicit_non_musa_else_blocks(extract_brace_body(kfn_raw))
        if re.search(r"\bherd::musa_math\b|\b__musa_\w+", kbody_else):
            errs.append(("R2_NON_MUSA_LEAK", f"`{KERNEL_NAME}` internal non-MUSA `#else` branch leaks `herd::musa_math` or `__musa_*`"))

    # -------------------------------------------------------------------------
    # R3: SMEM <= 2,688 B (V2 & V4), <=64 VGPR fences/liveness, 0 LMEM, barriers
    # -------------------------------------------------------------------------
    for vs, bt in ((4, 256), (2, 512)):
        try:
            smem_b, det = estimate_splitv_smem_bytes(kbody, vs, bt)
        except ValueError as exc:
            errs.append(("R3_SMEM_PARSE_ERROR", f"failed to parse static SMEM for <{vs},{bt}>: {exc}"))
            smem_b, det = 0, []
        if smem_b <= 0 or smem_b > SMEM_LIMIT_BYTES:
            errs.append((
                "R3_SMEM_EXCEEDS_2688",
                f"<{vs}, {bt}> static SMEM = {smem_b} B exceeds {SMEM_LIMIT_BYTES} B limit ({det})",
            ))

    dot8_matches = list(re.finditer(r"\braw_fp16_dot8_decay\s*\(", kbody))
    upd8_matches = list(re.finditer(r"\braw_fp16_update8_dotq\s*\(", kbody))
    if len(dot8_matches) != 2 or len(upd8_matches) != 2:
        errs.append((
            "R3_DOT8_OR_UPD8_ASM_FENCE_MISSING",
            f"expected exactly 2 dot8_decay and 2 update8_dotq calls (8T/row, 2x uint4), got {len(dot8_matches)} / {len(upd8_matches)}",
        ))
    else:
        between_dot8 = kbody[dot8_matches[0].end() : dot8_matches[1].start()]
        between_upd8 = kbody[upd8_matches[0].end() : upd8_matches[1].start()]
        if not ASM_MEM_FENCE_RE.search(between_dot8):
            errs.append((
                "R3_DOT8_OR_UPD8_ASM_FENCE_MISSING",
                'missing `asm volatile("" ::: "memory")` scheduling fence between the two `raw_fp16_dot8_decay` calls',
            ))
        if not ASM_MEM_FENCE_RE.search(between_upd8):
            errs.append((
                "R3_DOT8_OR_UPD8_ASM_FENCE_MISSING",
                'missing `asm volatile("" ::: "memory")` scheduling fence between the two `raw_fp16_update8_dotq` calls',
            ))

    # VGPR 64-cliff structural liveness guards
    if re.search(r"\breduce32_sum_aligned_f4\b", kbody):
        errs.append((
            "R3_VGPR64_LIVENESS_RISK",
            "`reduce32_sum_aligned_f4` materializes 8 live float4 (32 VGPR burst) and threatens the 64-VGPR cliff",
        ))
    if re.search(r"\buint4\b[^;]*\bs2\b|\bsp\s*\[\s*12\s*\+", kbody):
        errs.append(("R3_VGPR64_LIVENESS_RISK", "4x uint4 state registers (`s2`/`s3`) break 8-thread/row <=64 VGPR budget"))
    if m_loop and dot8_matches:
        pre_dot8 = kbody[m_loop.end() : dot8_matches[0].start()]
        if re.search(r"\bs_v\s*\[\s*local_r\s*\]", pre_dot8):
            errs.append(("R3_VGPR64_LIVENESS_RISK", "hoisting `s_v[local_r]` before `raw_fp16_dot8_decay` inflates VGPR live range"))
    # Forbid wide `#pragma unroll` on SMEM reduction loops (any loop inside row loop other than scalar unroll 1)
    if m_loop:
        row_loop_open = kbody.find("{", m_loop.end())
        row_loop_close = find_matching_delim(kbody, row_loop_open, "{", "}") if row_loop_open >= 0 else -1
        row_loop_inner = kbody[row_loop_open + 1 : row_loop_close] if row_loop_close > row_loop_open else kbody[m_loop.end() :]
        for um in re.finditer(r"#\s*pragma\s+unroll(?:\s+(\d+))?\s*\n\s*for\s*\(([^)]*)\)", row_loop_inner):
            uf = um.group(1)
            for_hdr = um.group(2)
            # Only flag >=4-iteration reduction loops (avoid false positives on tiny 2-iter unrolls)
            is_wide_iter = bool(re.search(r"<\s*(?:[4-9]|[1-9]\d+|kHeadDim|kRowsPerCta)\b|off\s*=\s*16\b", for_hdr))
            if is_wide_iter and (uf is None or int(uf) > 1):
                errs.append((
                    "R3_VGPR64_LIVENESS_RISK",
                    f"inner SMEM reduction loop `for ({for_hdr.strip()})` uses wide `#pragma unroll{(' ' + uf) if uf else ''}` (64-VGPR cliff risk)",
                ))
        f4_decls = re.findall(r"\bfloat4\s+[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*", row_loop_inner)
        if sum(len(v.split(",")) for v in f4_decls) >= 4:
            errs.append(("R3_VGPR64_LIVENESS_RISK", ">=4 concurrent float4 locals inside row loop (64-VGPR cliff risk)"))

    # 0 B LMEM: zero non-__shared__ runtime-indexed local arrays
    local_arrs = find_runtime_indexed_local_arrays(kbody)
    if local_arrs:
        errs.append((
            "R3_LOCAL_RUNTIME_ARRAY_LMEM",
            f"non-__shared__ runtime-indexed local array(s) risk LMEM spill on mp_21: {local_arrs}",
        ))

    # Convergent barrier discipline + WAR/RAW barrier placement
    sync_events = scan_syncthreads_convergence(kbody)
    for off, is_div, reason in sync_events:
        if is_div:
            line_no = kbody[:off].count("\n") + 1
            errs.append((
                "R3_DIVERGENT_SYNCTHREADS",
                f"divergent `__syncthreads()` at kernel line {line_no} inside `{reason}`",
            ))

    conv_syncs = [off for off, is_div, _ in sync_events if not is_div]
    delta_m = re.search(r"\bdelta\s*=", kbody)
    ss_out_m = re.search(r"\bsa\.ss_out\b|\bss_out\s*\[|\bss_p\s*\[", kbody[upd8_matches[-1].end() :]) if upd8_matches else None

    if len(dot8_matches) == 2 and len(upd8_matches) == 2 and delta_m is not None and ss_out_m is not None:
        dot8_end = dot8_matches[-1].end()
        delta_pos = delta_m.start()
        upd8_end = upd8_matches[-1].end()
        ss_abs = upd8_end + ss_out_m.start()

        pred_region = kbody[dot8_end:delta_pos]
        o_region = kbody[upd8_end:ss_abs]

        # Pred 8-lane reduction requires convergent barrier(s) once shfl is gone
        if not shfl_hits and not any(dot8_end < o < delta_pos for o in conv_syncs):
            errs.append(("R3_PRED_REDUCE_BARRIER_MISSING", "0-shfl pred 8-lane reduction lacks convergent __syncthreads()"))

        # WAR barrier if `o` reduction reuses any SMEM array/union written during `pred` reduction
        shared_roots = extract_shared_roots(kbody)
        pred_written, _ = shared_slot_writes(pred_region, shared_roots)
        o_written, o_first_pos = shared_slot_writes(o_region, shared_roots)
        reused = pred_written & o_written
        if reused and not shfl_hits:
            first_o_wr = min(o_first_pos[r] for r in reused)
            first_o_wr_abs = upd8_end + first_o_wr
            if not any(delta_pos < o < first_o_wr_abs for o in conv_syncs):
                errs.append((
                    "R3_PRED_O_WAR_BARRIER",
                    f"missing convergent WAR `__syncthreads()` between pred read and o write reusing {sorted(reused)}",
                ))

        # RAW barrier between `o` reduction and `ss_out` write
        if not any(upd8_end < o < ss_abs for o in conv_syncs):
            errs.append(("R3_O_TO_SSOUT_RAW_BARRIER", "missing convergent `__syncthreads()` between o reduction and ss_out"))

        # Cross-row WAR barrier at end of row loop (required for rows >= 2 when 0-shfl writes s_q/s_k/s_v at t+1 start)
        if m_loop and not shfl_hits:
            loop_open = kbody.find("{", m_loop.end())
            loop_close = find_matching_delim(kbody, loop_open, "{", "}") if loop_open >= 0 else -1
            if loop_close > ss_abs:
                if not any(ss_abs < o < loop_close for o in conv_syncs):
                    errs.append((
                        "R3_CROSS_ROW_WAR_BARRIER",
                        "missing convergent cross-row WAR `__syncthreads()` after `ss_out` reduction before next `t` iteration",
                    ))

        # Ungated ss_out ordering: dev_output_gate / o_norm must NOT contaminate `ss_out`
        epilogue_region = kbody[upd8_end:]
        idx_ss = epilogue_region.find("ss_out")
        idx_gate = epilogue_region.find("dev_output_gate")
        idx_onorm = epilogue_region.find("o_norm")
        seg_ok = bool(
            re.search(r"V_SPLITS\s*==\s*2\s*\)?\s*\?[^;]*\*\s*2\s*\+", epilogue_region)
            or re.search(r"if\s+constexpr\s*\(\s*V_SPLITS\s*==\s*2\s*\)", epilogue_region)
        )
        if idx_ss < 0 or idx_gate < 0 or not seg_ok or (0 <= idx_gate < idx_ss) or (0 <= idx_onorm < idx_ss):
            errs.append((
                "R3_UNGATED_SS_OUT_BROKEN",
                "ss_out must be computed from UNGATED o_val with V2/V4 segment mapping BEFORE o_norm/dev_output_gate",
            ))

    return errs


# =============================================================================
# 5. R4 Part A: Standalone C++20 256T/512T Guarded-SMEM + 0-ULP Oracle
# =============================================================================

STANDALONE_ORACLE_CPP = r'''
#include <ucontext.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kHeadDim = 128;
constexpr float kInvSqrt128 = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f)

inline uint32_t f2u(float x) { return std::bit_cast<uint32_t>(x); }
inline float host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float dev_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float dev_output_gate(float x, bool sig) { return sig ? dev_sigmoid(x) : x * dev_sigmoid(x); }

// Exact IEEE-754 binary32 <-> binary16 (round-to-nearest-even)
inline uint16_t f32_to_f16(float f) {
    uint32_t x = f2u(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 255u) return uint16_t(sign | (mant ? (0x7e00u | (mant >> 13)) : 0x7c00u));
    int ne = int(exp) - 127 + 15;
    if (ne >= 31) return uint16_t(sign | 0x7c00u);
    if (ne <= 0) {
        if (ne < -10) return uint16_t(sign);
        mant |= 0x800000u;
        int sh = 14 - ne;
        uint32_t hm = mant >> sh;
        uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t hw = 1u << (sh - 1);
        if (rem > hw || (rem == hw && (hm & 1u))) hm++;
        return uint16_t(sign | hm);
    }
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) { hm = 0; if (++ne >= 31) return uint16_t(sign | 0x7c00u); }
    }
    return uint16_t(sign | (uint32_t(ne) << 10) | hm);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int e = -14;
        while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
        mant &= 0x3ffu;
        return std::bit_cast<float>(sign | (uint32_t(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float fold128(const float* sq, int lane) {
    return ((sq[lane] + sq[lane + 16]) + (sq[lane + 32] + sq[lane + 48])) +
           ((sq[lane + 64] + sq[lane + 80]) + (sq[lane + 96] + sq[lane + 112]));
}

enum class FaultMode {
    None,
    DropPredOWar,
    DropCrossRowWar,
    WrongPredAssoc,
    AsymPredHalf,
    DivergentSsOutBarrier,
    V4SmemOob,
    GatedSsOut,
};

enum class Dist { CancelExtreme, SubnormalMix, Large6e4, AllZero, NegHeavy, NonUniform };

struct RowInput {
    std::array<float, kHeadDim> q{};
    std::array<float, kHeadDim> k{};
    std::array<float, kHeadDim> v{};
    std::array<float, kHeadDim> z{};
    float dec = 0.85f;
    float shr = 0.45f;
};

struct Scenario {
    const char* name;
    int v_splits;
    int block_t;
    bool inline_l2_qk;
    bool exact_sqrt;
    int fixed_rows;
    int rows;
    bool apply_gate;
    bool output_sigmoid;
    unsigned snaps;
    float eps;
    std::array<float, kHeadDim> o_norm{};
    std::array<uint16_t, kHeadDim * kHeadDim> init_s_h{};
    std::vector<RowInput> row_in;
};

struct RunOutput {
    std::array<uint16_t, kHeadDim * kHeadDim> final_s_h{};
    std::vector<std::array<float, kHeadDim>> out;
    std::vector<std::array<float, 4>> ss_out;
    std::array<std::array<uint16_t, kHeadDim * kHeadDim>, 4> snap_s_h{};
};

inline float dot8_f16(const uint16_t* row_s, int k_off, float dc, const float* k_vec) {
    float p = 0.0f;
    for (int j = 0; j < 8; ++j) {
        float f = f16_to_f32(row_s[k_off + j]) * dc;
        p = (j == 0) ? (f * k_vec[k_off + j]) : std::fma(f, k_vec[k_off + j], p);
    }
    return p;
}

inline float upd8_f16(uint16_t* row_s, int k_off, float dc, float delta,
                      const float* k_vec, const float* q_vec, float o_acc) {
    for (int j = 0; j < 8; ++j) {
        float f = f16_to_f32(row_s[k_off + j]) * dc;
        float nv = std::fma(delta, k_vec[k_off + j], f);
        o_acc = std::fma(nv, q_vec[k_off + j], o_acc);
        row_s[k_off + j] = f32_to_f16(nv);
    }
    return o_acc;
}

inline float shfl_tree_sum(const float* vals, int n, const std::vector<int>& offs) {
    std::vector<float> cur(vals, vals + n);
    for (int off : offs) {
        std::vector<float> nxt(n);
        for (int i = 0; i < n; ++i) nxt[i] = cur[i] + cur[i ^ off];
        cur.swap(nxt);
    }
    return cur[0];
}

// Reference 8-thread Split-V __shfl_xor_sync + __shfl_sync oracle (also verified == 4-thread head32_512!)
RunOutput run_reference_splitv_shfl(const Scenario& sc, bool use_4t_head32_order = false) {
    RunOutput res{};
    const int n_rows = (sc.fixed_rows > 0) ? sc.fixed_rows : sc.rows;
    res.final_s_h = sc.init_s_h;
    res.out.assign(n_rows, {});
    res.ss_out.assign(n_rows, {-999.0f, -999.0f, -999.0f, -999.0f});
    for (auto& sl : res.snap_s_h) sl.fill(0xdead);

    for (int t = 0; t < n_rows; ++t) {
        const auto& ri = sc.row_in[t];
        float sq[kHeadDim], sk[kHeadDim];
        if (sc.inline_l2_qk) {
            float q2[kHeadDim], k2[kHeadDim];
            for (int i = 0; i < kHeadDim; ++i) {
                q2[i] = ri.q[i] * ri.q[i];
                k2[i] = ri.k[i] * ri.k[i];
            }
            if (sc.exact_sqrt) {
                float fq[16], fk[16];
                for (int i = 0; i < 16; ++i) {
                    fq[i] = fold128(q2, i);
                    fk[i] = fold128(k2, i);
                }
                float dq = std::sqrt(shfl_tree_sum(fq, 16, {1, 2, 4, 8}) + sc.eps);
                float dk = std::sqrt(shfl_tree_sum(fk, 16, {1, 2, 4, 8}) + sc.eps);
                for (int i = 0; i < kHeadDim; ++i) {
                    sq[i] = (ri.q[i] / dq) * kInvSqrt128;
                    sk[i] = ri.k[i] / dk;
                }
            } else {
                float wq[4], wk[4];
                for (int w = 0; w < 4; ++w) {
                    wq[w] = shfl_tree_sum(q2 + w * 32, 32, {16, 8, 4, 2, 1});
                    wk[w] = shfl_tree_sum(k2 + w * 32, 32, {16, 8, 4, 2, 1});
                }
                float ssq = (wq[0] + wq[1]) + (wq[2] + wq[3]);
                float ssk = (wk[0] + wk[1]) + (wk[2] + wk[3]);
                for (int i = 0; i < kHeadDim; ++i) {
                    sq[i] = ri.q[i] * host_rsqrtf(ssq + sc.eps) * kInvSqrt128;
                    sk[i] = ri.k[i] * host_rsqrtf(ssk + sc.eps);
                }
            }
        } else {
            for (int i = 0; i < kHeadDim; ++i) { sq[i] = ri.q[i]; sk[i] = ri.k[i]; }
        }

        float o_vec[kHeadDim]{};
        for (int row = 0; row < kHeadDim; ++row) {
            uint16_t* rs = &res.final_s_h[row * kHeadDim];
            float pred = 0.0f;
            if (use_4t_head32_order) {
                float p4[4]{};
                for (int g = 0; g < 4; ++g) {
                    float acc = dot8_f16(rs, g * 8, ri.dec, sk);
                    acc += dot8_f16(rs, (4 + g) * 8, ri.dec, sk);
                    acc += dot8_f16(rs, (8 + g) * 8, ri.dec, sk);
                    acc += dot8_f16(rs, (12 + g) * 8, ri.dec, sk);
                    p4[g] = acc;
                }
                pred = (p4[0] + p4[1]) + (p4[2] + p4[3]);
                float delta = (ri.v[row] - pred) * ri.shr;
                float o4[4]{};
                for (int g = 0; g < 4; ++g) {
                    float oa = 0.0f;
                    oa = upd8_f16(rs, g * 8, ri.dec, delta, sk, sq, oa);
                    oa = upd8_f16(rs, (4 + g) * 8, ri.dec, delta, sk, sq, oa);
                    oa = upd8_f16(rs, (8 + g) * 8, ri.dec, delta, sk, sq, oa);
                    oa = upd8_f16(rs, (12 + g) * 8, ri.dec, delta, sk, sq, oa);
                    o4[g] = oa;
                }
                o_vec[row] = (o4[0] + o4[1]) + (o4[2] + o4[3]);
            } else {
                float p0[8], p1[8];
                for (int g = 0; g < 8; ++g) {
                    p0[g] = dot8_f16(rs, g * 8, ri.dec, sk);
                    p1[g] = dot8_f16(rs, (8 + g) * 8, ri.dec, sk);
                }
                float pg[4];
                for (int g = 0; g < 4; ++g) pg[g] = ((p0[g] + p0[g + 4]) + p1[g]) + p1[g + 4];
                pred = (pg[0] + pg[1]) + (pg[2] + pg[3]);
                float delta = (ri.v[row] - pred) * ri.shr;
                float o0[8]{}, o1[8]{};
                for (int g = 0; g < 8; ++g) {
                    o0[g] = upd8_f16(rs, g * 8, ri.dec, delta, sk, sq, 0.0f);
                    o1[g] = upd8_f16(rs, (8 + g) * 8, ri.dec, delta, sk, sq, 0.0f);
                }
                float og[4];
                for (int g = 0; g < 4; ++g) og[g] = ((o0[g] + o0[g + 4]) + o1[g]) + o1[g + 4];
                o_vec[row] = (og[0] + og[1]) + (og[2] + og[3]);
            }
        }

        float o_sq[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) o_sq[i] = o_vec[i] * o_vec[i];
        for (int seg = 0; seg < 4; ++seg) {
            res.ss_out[t][seg] = shfl_tree_sum(o_sq + seg * 32, 32, {16, 8, 4, 2, 1});
        }
        for (int i = 0; i < kHeadDim; ++i) {
            res.out[t][i] = sc.apply_gate
                ? (o_vec[i] * sc.o_norm[i] * dev_output_gate(ri.z[i], sc.output_sigmoid))
                : o_vec[i];
        }
        if (t < 32 && ((sc.snaps >> t) & 1u)) {
            int slot = __builtin_popcount(sc.snaps & ((1u << t) - 1u));
            res.snap_s_h[slot] = res.final_s_h;
        }
    }
    return res;
}

// Guarded 256T/512T CTA Simulator with epoch-checked RAW/WAR/WAW + SMEM OOB + Divergent Barrier
enum class Wait { Ready, Barrier, Done };

struct Fiber {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    Wait wait = Wait::Ready;
};

struct GuardedCell {
    float val = 0.0f;
    int written_epoch = -1;
    int writer = -1;
    mutable int read_epoch = -1;
    mutable int reader = -1;

    float load(int epoch, int tid, int max_t) const {
        if (written_epoch < 0) throw std::runtime_error("RAW hazard: uninitialized SMEM read");
        if (written_epoch == epoch && writer != tid) {
            throw std::runtime_error("RAW hazard: same-epoch cross-thread read");
        }
        if (read_epoch != epoch) {
            read_epoch = epoch;
            reader = tid;
        } else if (reader != tid) {
            reader = max_t;
        }
        return val;
    }

    void store(float v, int epoch, int tid) {
        if (read_epoch == epoch && reader != tid) {
            throw std::runtime_error("WAR hazard: overwrite before readers retired via barrier");
        }
        if (written_epoch == epoch && writer != tid) {
            throw std::runtime_error("WAW hazard: concurrent same-epoch writes");
        }
        written_epoch = epoch;
        writer = tid;
        val = v;
    }
};

struct GuardedArray {
    std::string label;
    std::vector<GuardedCell> cells;
    explicit GuardedArray(std::string lbl, size_t n) : label(std::move(lbl)), cells(n) {}
    GuardedCell& at(int idx) {
        if (idx < 0 || size_t(idx) >= cells.size()) {
            throw std::runtime_error("SMEM OOB access on " + label + "[" + std::to_string(idx) +
                                     "] (size=" + std::to_string(cells.size()) + ")");
        }
        return cells[size_t(idx)];
    }
    const GuardedCell& at(int idx) const {
        if (idx < 0 || size_t(idx) >= cells.size()) {
            throw std::runtime_error("SMEM OOB read on " + label + "[" + std::to_string(idx) +
                                     "] (size=" + std::to_string(cells.size()) + ")");
        }
        return cells[size_t(idx)];
    }
};

struct SimCta {
    const Scenario& sc;
    FaultMode fault;
    int sub_v;
    int rows_per_cta;
    int block_t;
    std::unique_ptr<Fiber[]> fibers;
    ucontext_t host{};
    std::exception_ptr err{};
    int tid = 0;
    int epoch = 0;

    GuardedArray s_q;
    GuardedArray s_k;
    GuardedArray s_v;
    GuardedArray s_out; // Models union { s_out[kRowsPerCta]; s_red[kRowsPerCta*4]; }
    GuardedArray s_red;
    GuardedArray s_warp;

    RunOutput* out_ptr;

    SimCta(const Scenario& s, FaultMode f, int sv, RunOutput* op)
        : sc(s), fault(f), sub_v(sv),
          rows_per_cta(kHeadDim / s.v_splits), block_t(s.block_t),
          fibers(new Fiber[s.block_t]),
          s_q("s_q", kHeadDim),
          s_k("s_k", kHeadDim),
          s_v("s_v", size_t(kHeadDim / s.v_splits)),
          s_out("s_out", size_t(kHeadDim / s.v_splits)),
          s_red("s_red", size_t((kHeadDim / s.v_splits) * 4)),
          s_warp("s_warp", 8),
          out_ptr(op) {}
};

static SimCta* g_cta = nullptr;

inline float rd(const GuardedArray& a, int i) { return a.at(i).load(g_cta->epoch, g_cta->tid, g_cta->block_t); }
inline void wr(GuardedArray& a, int i, float v) { a.at(i).store(v, g_cta->epoch, g_cta->tid); }

void sim_sync() {
    Fiber& f = g_cta->fibers[g_cta->tid];
    f.wait = Wait::Barrier;
    if (swapcontext(&f.ctx, &g_cta->host) != 0) throw std::runtime_error("swapcontext failed");
}

inline float reduce32_xor_order(const GuardedArray& arr, int base) {
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (int j = 0; j < 4; ++j) {
        float u_lo = (rd(arr, base + j) + rd(arr, base + j + 16)) +
                     (rd(arr, base + j + 8) + rd(arr, base + j + 24));
        float u_hi = (rd(arr, base + j + 4) + rd(arr, base + j + 20)) +
                     (rd(arr, base + j + 12) + rd(arr, base + j + 28));
        float bj = u_lo + u_hi;
        if (j == 0) b0 = bj;
        else if (j == 1) b1 = bj;
        else if (j == 2) b2 = bj;
        else b3 = bj;
    }
    return (b0 + b2) + (b1 + b3);
}

inline float reduce16_exact_order(const GuardedArray& arr, int base) {
    float s0 = ((rd(arr, base + 0) + rd(arr, base + 1)) + (rd(arr, base + 2) + rd(arr, base + 3))) +
               ((rd(arr, base + 4) + rd(arr, base + 5)) + (rd(arr, base + 6) + rd(arr, base + 7)));
    float s1 = ((rd(arr, base + 8) + rd(arr, base + 9)) + (rd(arr, base + 10) + rd(arr, base + 11))) +
               ((rd(arr, base + 12) + rd(arr, base + 13)) + (rd(arr, base + 14) + rd(arr, base + 15)));
    return s0 + s1;
}

void fiber_main() {
    try {
        SimCta& c = *g_cta;
        const Scenario& sc = c.sc;
        const int tid = c.tid;
        const int local_r = tid >> 3;
        const int g = tid & 7;
        const int r_cta = c.rows_per_cta;
        const int v0 = c.sub_v * r_cta;
        const int row = v0 + local_r;
        const int n_rows = (sc.fixed_rows > 0) ? sc.fixed_rows : sc.rows;

        // Load thread-private 2x8 FP16 state into registers
        uint16_t s0[8], s1[8];
        for (int j = 0; j < 8; ++j) {
            s0[j] = c.out_ptr->final_s_h[row * kHeadDim + g * 8 + j];
            s1[j] = c.out_ptr->final_s_h[row * kHeadDim + (8 + g) * 8 + j];
        }

        for (int t = 0; t < n_rows; ++t) {
            const auto& ri = sc.row_in[t];
            float qk_val = 0.0f;
            if (tid < kHeadDim) qk_val = ri.q[tid];
            else if (tid < 2 * kHeadDim) qk_val = ri.k[tid - kHeadDim];

            if (c.block_t == 512) {
                if (tid >= 2 * kHeadDim && tid < 2 * kHeadDim + r_cta) {
                    int lv = tid - 2 * kHeadDim;
                    wr(c.s_v, lv, ri.v[v0 + lv]);
                }
            } else {
                if (tid < r_cta) wr(c.s_v, tid, ri.v[v0 + tid]);
            }

            if (c.fault == FaultMode::V4SmemOob && c.sc.v_splits == 4 && tid < 64) {
                // Classic copy-paste bug from head32_512/V2: writing 64 slots into s_out[kRowsPerCta=32]!
                wr(c.s_out, tid, 0.0f);
            }

            if (sc.inline_l2_qk) {
                if (tid < kHeadDim) wr(c.s_q, tid, qk_val * qk_val);
                else if (tid < 2 * kHeadDim) wr(c.s_k, tid - kHeadDim, qk_val * qk_val);
                sim_sync();

                if (sc.exact_sqrt) {
                    if (tid < 16) {
                        float sq_tmp = ((rd(c.s_q, tid) + rd(c.s_q, tid + 16)) +
                                        (rd(c.s_q, tid + 32) + rd(c.s_q, tid + 48))) +
                                       ((rd(c.s_q, tid + 64) + rd(c.s_q, tid + 80)) +
                                        (rd(c.s_q, tid + 96) + rd(c.s_q, tid + 112)));
                        wr(c.s_red, tid, sq_tmp);
                    } else if (tid >= 128 && tid < 144) {
                        int l = tid - 128;
                        float sk_tmp = ((rd(c.s_k, l) + rd(c.s_k, l + 16)) +
                                        (rd(c.s_k, l + 32) + rd(c.s_k, l + 48))) +
                                       ((rd(c.s_k, l + 64) + rd(c.s_k, l + 80)) +
                                        (rd(c.s_k, l + 96) + rd(c.s_k, l + 112)));
                        wr(c.s_red, 16 + l, sk_tmp);
                    }
                    sim_sync();
                    if (tid == 0) wr(c.s_warp, 0, std::sqrt(reduce16_exact_order(c.s_red, 0) + sc.eps));
                    else if (tid == 128) wr(c.s_warp, 4, std::sqrt(reduce16_exact_order(c.s_red, 16) + sc.eps));
                    sim_sync();
                    if (tid < kHeadDim) wr(c.s_q, tid, (qk_val / rd(c.s_warp, 0)) * kInvSqrt128);
                    else if (tid < 2 * kHeadDim) wr(c.s_k, tid - kHeadDim, qk_val / rd(c.s_warp, 4));
                } else {
                    if (tid < 4) wr(c.s_warp, tid, reduce32_xor_order(c.s_q, tid * 32));
                    else if (tid < 8) wr(c.s_warp, tid, reduce32_xor_order(c.s_k, (tid - 4) * 32));
                    sim_sync();
                    if (tid < kHeadDim) {
                        float ss = (rd(c.s_warp, 0) + rd(c.s_warp, 1)) + (rd(c.s_warp, 2) + rd(c.s_warp, 3));
                        wr(c.s_q, tid, qk_val * host_rsqrtf(ss + sc.eps) * kInvSqrt128);
                    } else if (tid < 2 * kHeadDim) {
                        float ss = (rd(c.s_warp, 4) + rd(c.s_warp, 5)) + (rd(c.s_warp, 6) + rd(c.s_warp, 7));
                        wr(c.s_k, tid - kHeadDim, qk_val * host_rsqrtf(ss + sc.eps));
                    }
                }
            } else {
                if (tid < kHeadDim) wr(c.s_q, tid, qk_val);
                else if (tid < 2 * kHeadDim) wr(c.s_k, tid - kHeadDim, qk_val);
            }
            sim_sync();

            // 8-lane 0-shfl pred reduction (0-ULP match with ((p0+p0_hi)+p1)+p1_hi & (t0+t1)+(t2+t3))
            auto dot8_reg = [&](const uint16_t* reg_s, int k_off) {
                float p = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float f = f16_to_f32(reg_s[j]) * ri.dec;
                    p = (j == 0) ? (f * rd(c.s_k, k_off + j)) : std::fma(f, rd(c.s_k, k_off + j), p);
                }
                return p;
            };
            float p0 = dot8_reg(s0, g * 8);
            float p1 = dot8_reg(s1, (8 + g) * 8);
            float pred = 0.0f;
            if (c.fault == FaultMode::WrongPredAssoc) {
                // Fault: lazy (p0 + p1) followed by left-to-right sum breaks 0-ULP associativity
                float sum_pair = p0 + p1;
                if (g < 4) wr(c.s_red, local_r * 4 + g, sum_pair);
                sim_sync();
                if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), rd(c.s_red, local_r * 4 + (g - 4)) + sum_pair);
                sim_sync();
                pred = ((rd(c.s_red, local_r * 4 + 0) + rd(c.s_red, local_r * 4 + 1)) +
                        rd(c.s_red, local_r * 4 + 2)) + rd(c.s_red, local_r * 4 + 3);
            } else if (c.fault == FaultMode::AsymPredHalf) {
                // Fault: g>=4 computes ((p0_hi+p0)+p1_hi)+p1 independently instead of broadcasting g<4 side!
                if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), p0);
                sim_sync();
                float pt = 0.0f;
                if (g < 4) pt = (p0 + rd(c.s_red, local_r * 4 + g)) + p1;
                sim_sync();
                if (g < 4) wr(c.s_red, local_r * 4 + g, p0);
                sim_sync();
                if (g >= 4) pt = (p0 + rd(c.s_red, local_r * 4 + (g - 4))) + p1;
                sim_sync();
                if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), p1);
                sim_sync();
                if (g < 4) wr(c.s_red, local_r * 4 + g, pt + rd(c.s_red, local_r * 4 + g));
                sim_sync();
                float pred_lo = (rd(c.s_red, local_r * 4 + 0) + rd(c.s_red, local_r * 4 + 1)) +
                                (rd(c.s_red, local_r * 4 + 2) + rd(c.s_red, local_r * 4 + 3));
                sim_sync();
                if (g < 4) wr(c.s_red, local_r * 4 + g, p1);
                sim_sync();
                if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), pt + rd(c.s_red, local_r * 4 + (g - 4)));
                sim_sync();
                float pred_hi = (rd(c.s_red, local_r * 4 + 0) + rd(c.s_red, local_r * 4 + 1)) +
                                (rd(c.s_red, local_r * 4 + 2) + rd(c.s_red, local_r * 4 + 3));
                pred = (g < 4) ? pred_lo : pred_hi;
            } else {
                if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), p0);
                sim_sync();
                float pt = 0.0f;
                if (g < 4) pt = (p0 + rd(c.s_red, local_r * 4 + g)) + p1;
                sim_sync();
                if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), p1);
                sim_sync();
                if (g < 4) wr(c.s_red, local_r * 4 + g, pt + rd(c.s_red, local_r * 4 + g));
                sim_sync();
                pred = (rd(c.s_red, local_r * 4 + 0) + rd(c.s_red, local_r * 4 + 1)) +
                       (rd(c.s_red, local_r * 4 + 2) + rd(c.s_red, local_r * 4 + 3));
            }

            const float delta = (rd(c.s_v, local_r) - pred) * ri.shr;
            auto upd8_reg = [&](uint16_t* reg_s, int k_off) {
                float oa = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float f = f16_to_f32(reg_s[j]) * ri.dec;
                    float nv = std::fma(delta, rd(c.s_k, k_off + j), f);
                    oa = std::fma(nv, rd(c.s_q, k_off + j), oa);
                    reg_s[j] = f32_to_f16(nv);
                }
                return oa;
            };
            float o0 = upd8_reg(s0, g * 8);
            float o1 = upd8_reg(s1, (8 + g) * 8);

            // Critical WAR barrier before reusing s_red from pred reduction!
            if (c.fault != FaultMode::DropPredOWar) sim_sync();

            if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), o0);
            sim_sync();
            float ot = 0.0f;
            if (g < 4) ot = (o0 + rd(c.s_red, local_r * 4 + g)) + o1;
            sim_sync();
            if (g >= 4) wr(c.s_red, local_r * 4 + (g - 4), o1);
            sim_sync();
            if (g < 4) wr(c.s_red, local_r * 4 + g, ot + rd(c.s_red, local_r * 4 + g));
            sim_sync();
            if (g == 0) {
                float o = (rd(c.s_red, local_r * 4 + 0) + rd(c.s_red, local_r * 4 + 1)) +
                          (rd(c.s_red, local_r * 4 + 2) + rd(c.s_red, local_r * 4 + 3));
                wr(c.s_out, local_r, o);
            }
            sim_sync();

            // Ungated ss_out reduction reusing dead s_v[0..r_cta-1]
            float o_val = 0.0f;
            if (tid < r_cta) {
                o_val = rd(c.s_out, tid);
                float sq_in = (c.fault == FaultMode::GatedSsOut && sc.apply_gate)
                    ? (o_val * sc.o_norm[v0 + tid] * dev_output_gate(ri.z[v0 + tid], sc.output_sigmoid))
                    : o_val;
                wr(c.s_v, tid, sq_in * sq_in);
                if (c.fault == FaultMode::DivergentSsOutBarrier) sim_sync();
            }
            sim_sync();
            const int n_segs = (sc.v_splits == 2) ? 2 : 1;
            if (tid < n_segs) {
                int seg = (sc.v_splits == 2) ? (c.sub_v * 2 + tid) : c.sub_v;
                c.out_ptr->ss_out[t][seg] = reduce32_xor_order(c.s_v, tid * 32);
            }
            if (tid < r_cta) {
                c.out_ptr->out[t][v0 + tid] = sc.apply_gate
                    ? (o_val * sc.o_norm[v0 + tid] * dev_output_gate(ri.z[v0 + tid], sc.output_sigmoid))
                    : o_val;
            }
            if (t < 32 && ((sc.snaps >> t) & 1u)) {
                int slot = __builtin_popcount(sc.snaps & ((1u << t) - 1u));
                for (int j = 0; j < 8; ++j) {
                    c.out_ptr->snap_s_h[slot][row * kHeadDim + g * 8 + j] = s0[j];
                    c.out_ptr->snap_s_h[slot][row * kHeadDim + (8 + g) * 8 + j] = s1[j];
                }
            }

            // Critical cross-row WAR barrier before next t overwrites s_v/s_q/s_k!
            if (t + 1 < n_rows && c.fault != FaultMode::DropCrossRowWar) sim_sync();
        }

        for (int j = 0; j < 8; ++j) {
            c.out_ptr->final_s_h[row * kHeadDim + g * 8 + j] = s0[j];
            c.out_ptr->final_s_h[row * kHeadDim + (8 + g) * 8 + j] = s1[j];
        }
    } catch (...) {
        g_cta->err = std::current_exception();
    }
    g_cta->fibers[g_cta->tid].wait = Wait::Done;
}

__attribute__((noinline)) void init_sim_fiber(Fiber& f, ucontext_t* host) {
    if (getcontext(&f.ctx) != 0) throw std::runtime_error("getcontext failed");
    f.ctx.uc_stack.ss_sp = f.stack;
    f.ctx.uc_stack.ss_size = sizeof(f.stack);
    f.ctx.uc_stack.ss_flags = 0;
    f.ctx.uc_link = host;
    makecontext(&f.ctx, fiber_main, 0);
}

RunOutput run_guarded_splitv_sim(const Scenario& sc, FaultMode fault) {
    const int n_rows = (sc.fixed_rows > 0) ? sc.fixed_rows : sc.rows;
    RunOutput out{};
    out.final_s_h = sc.init_s_h;
    out.out.assign(n_rows, {});
    out.ss_out.assign(n_rows, {-999.0f, -999.0f, -999.0f, -999.0f});
    for (auto& sl : out.snap_s_h) sl.fill(0xdead);

    for (int sv = 0; sv < sc.v_splits; ++sv) {
        SimCta cta(sc, fault, sv, &out);
        struct Guard { SimCta** slot; ~Guard() { *slot = nullptr; } } guard{&g_cta};
        g_cta = &cta;
        for (int t = 0; t < sc.block_t; ++t) init_sim_fiber(cta.fibers[t], &cta.host);

        for (int step = 0; step < 512; ++step) {
            for (int idx = 0; idx < sc.block_t; ++idx) {
                // Alternate forward / reverse / warp-interleaved order every epoch to expose WAR/RAW races!
                int t = idx;
                if ((step % 3) == 1) t = sc.block_t - 1 - idx;
                else if ((step % 3) == 2) t = (idx % (sc.block_t / 32)) * 32 + (idx / (sc.block_t / 32));
                if (cta.fibers[t].wait != Wait::Ready) continue;
                cta.tid = t;
                if (swapcontext(&cta.host, &cta.fibers[t].ctx) != 0) throw std::runtime_error("swapcontext failed");
                if (cta.err) std::rethrow_exception(cta.err);
            }
            bool all_done = true, all_bar = true;
            for (int t = 0; t < sc.block_t; ++t) {
                if (cta.fibers[t].wait != Wait::Done) all_done = false;
                if (cta.fibers[t].wait != Wait::Barrier) all_bar = false;
            }
            if (all_done) break;
            if (all_bar) {
                ++cta.epoch;
                for (int t = 0; t < sc.block_t; ++t) cta.fibers[t].wait = Wait::Ready;
                continue;
            }
            throw std::runtime_error("divergent CTA barrier deadlock");
        }
    }
    return out;
}

Scenario make_scenario(const char* name, int vs, int bt, bool inline_l2, bool exact_sqrt,
                       int fixed_rows, int rows, bool apply_gate, bool output_sigmoid,
                       unsigned snaps, Dist dist) {
    Scenario sc{};
    sc.name = name;
    sc.v_splits = vs;
    sc.block_t = bt;
    sc.inline_l2_qk = inline_l2;
    sc.exact_sqrt = exact_sqrt;
    sc.fixed_rows = fixed_rows;
    sc.rows = rows;
    sc.apply_gate = apply_gate;
    sc.output_sigmoid = output_sigmoid;
    sc.snaps = snaps;
    sc.eps = 1e-6f;
    for (int i = 0; i < kHeadDim; ++i) {
        sc.o_norm[i] = (dist == Dist::NegHeavy) ? (-0.7f - 0.01f * float(i % 19))
                                                : (0.55f + 0.01f * float((i * 13) % 37));
    }
    for (int r = 0; r < kHeadDim; ++r) {
        for (int c = 0; c < kHeadDim; ++c) {
            float v = 0.0f;
            if (dist == Dist::CancelExtreme) {
                // Dual-hinge IEEE-754 cancellation matrix (all exact FP16 normals, zero overflow):
                //   - Even g (b&1==0): p0[g]=+2048, p0[g+4]=-2048, p1[g]=+2^-9, p1[g+4]=+2^-12
                //     -> kills lazy (p0+p1) associativity (F3_WrongPredAssoc)!
                //   - Odd  g (b&1==1): p0[g]=+2048, p0[g+4]=+2048 (s=+4096), p1[g]=+2^-13*(1+jitter), p1[g+4]=-4096
                //     -> (s+p1[g])+p1[g+4] rounds away p1[g] while (s+p1[g+4])+p1[g] preserves it -> kills F4_AsymPredHalf!
                int b = c >> 3;
                if ((b & 1) == 0) {
                    if (b < 4)       v = 2048.0f;
                    else if (b < 8)  v = -2048.0f;
                    else if (b < 12) v = 0.001953125f + 0.0001220703125f * float((r + c) & 7);
                    else             v = 0.000244140625f;
                } else {
                    if (b < 4)       v = 2048.0f;
                    else if (b < 8)  v = 2048.0f;
                    else if (b < 12) v = 0.0001220703125f * float(1 + ((r + c) & 7));
                    else             v = -4096.0f;
                }
            } else if (dist == Dist::SubnormalMix) {
                v = ((r + c) % 5 == 0) ? 1e-4f : (((r + c) % 7 == 0) ? -2e-4f : 0.125f * std::sin(float(r * 7 + c)));
            } else if (dist == Dist::Large6e4) {
                v = ((r + c) % 11 == 0) ? 180.0f : 0.45f * std::cos(float(r * 3 + c));
            } else if (dist == Dist::AllZero) {
                v = 0.0f;
            } else if (dist == Dist::NegHeavy) {
                v = -std::fabs(std::sin(float(r * 17 + c * 5 + 1))) * 1.4f;
            } else {
                v = std::sin(float(r * 29 + c * 11 + 3)) * ((c & 7) == 0 ? 3.5f : 0.07f);
            }
            sc.init_s_h[r * kHeadDim + c] = f32_to_f16(v);
        }
    }
    const int n_rows = (fixed_rows > 0) ? fixed_rows : rows;
    sc.row_in.resize(n_rows);
    for (int t = 0; t < n_rows; ++t) {
        auto& ri = sc.row_in[t];
        ri.dec = 0.86f - 0.05f * float(t);
        ri.shr = 0.44f + 0.07f * float(t);
        for (int i = 0; i < kHeadDim; ++i) {
            if (dist == Dist::CancelExtreme) {
                ri.q[i] = ((i & 3) == 0) ? 32.0f : (((i & 3) == 1) ? -32.0f : 0.001953125f * float((i & 7) + 1));
                ri.k[i] = 1.0f + 0.0078125f * float((i & 7) + t);
                ri.v[i] = ((i & 1) ? 1.0f : -1.0f) * (8.0f + 0.0005f * float(i + t));
                ri.z[i] = float((i % 9) - 4) * 0.75f;
            } else if (dist == Dist::SubnormalMix) {
                ri.q[i] = (i % 3 == 0) ? 1e-20f : 1e-5f * float((i % 11) - 5);
                ri.k[i] = (i % 4 == 0) ? 1e-21f : 1e-4f * std::cos(float(i + t * 7));
                ri.v[i] = 1e-6f * float((i % 5) - 2);
                ri.z[i] = 0.1f * float(i - 64);
            } else if (dist == Dist::Large6e4) {
                ri.q[i] = (i == 0 || i == 127) ? 768.0f : 0.8f * std::sin(float(i + t));
                ri.k[i] = (i == 31 || i == 64) ? -384.0f : 0.5f * std::cos(float(i * 3 + t));
                ri.v[i] = 20.0f * std::sin(float(i * 5 + t));
                ri.z[i] = 12.0f * ((i & 1) ? 1.0f : -1.0f);
            } else if (dist == Dist::AllZero) {
                ri.q[i] = ri.k[i] = ri.v[i] = ri.z[i] = 0.0f;
            } else if (dist == Dist::NegHeavy) {
                ri.q[i] = -0.3f - 0.01f * float((i * 7 + t) % 23);
                ri.k[i] = -0.2f - 0.02f * float((i * 5 + t) % 19);
                ri.v[i] = -1.5f - 0.05f * float(i % 13);
                ri.z[i] = -3.0f - 0.02f * float(i);
            } else {
                ri.q[i] = std::sin(float(i * 19 + t * 13 + 1)) * (i < 32 ? 6.0f : 0.04f);
                ri.k[i] = std::cos(float(i * 23 + t * 7 + 2)) * (i >= 96 ? 10.0f : 0.05f);
                ri.v[i] = std::sin(float(i * 31 + t * 5));
                ri.z[i] = std::cos(float(i * 11 + t * 3)) * 2.2f;
            }
        }
    }
    return sc;
}

void assert_bit_exact(const std::string& label, const RunOutput& ref, const RunOutput& got) {
    if (ref.final_s_h != got.final_s_h) {
        throw std::runtime_error(label + ": final FP16 state 0-ULP mismatch");
    }
    if (ref.snap_s_h != got.snap_s_h) {
        throw std::runtime_error(label + ": snap_state 0-ULP/sentinel mismatch");
    }
    if (ref.out.size() != got.out.size() || ref.ss_out.size() != got.ss_out.size()) {
        throw std::runtime_error(label + ": output row count mismatch");
    }
    for (size_t t = 0; t < ref.out.size(); ++t) {
        for (int s = 0; s < 4; ++s) {
            if (f2u(ref.ss_out[t][s]) != f2u(got.ss_out[t][s])) {
                throw std::runtime_error(label + ": ss_out 0-ULP mismatch at t=" + std::to_string(t) +
                                         " seg=" + std::to_string(s));
            }
        }
        for (int i = 0; i < kHeadDim; ++i) {
            if (f2u(ref.out[t][i]) != f2u(got.out[t][i])) {
                throw std::runtime_error(label + ": out 0-ULP mismatch at t=" + std::to_string(t) +
                                         " i=" + std::to_string(i));
            }
        }
    }
}

}  // namespace

int main() {
    // 18-row Constrained Combinatorial Testing (CCT) table over Algorithm G coordinates
    struct RowSpec {
        const char* name;
        int vs, bt;
        bool inline_l2, exact_sqrt;
        int fixed_rows, rows;
        bool apply_gate, output_sigmoid;
        unsigned snaps;
        Dist dist;
    };
    const RowSpec table[] = {
        // Core hot paths: V4 (128 CTA) & V2 (64 CTA) FIXED_ROWS=2 with extreme cancellation
        {"C01_v4_r2_fixed2_silu_cancel",     4, 256, true,  false, 2, 2, true,  false, 0x1u, Dist::CancelExtreme},
        {"C02_v2_r2_fixed2_silu_cancel",     2, 512, true,  false, 2, 2, true,  false, 0x1u, Dist::CancelExtreme},
        {"C03_v4_r2_fixed2_sig_snaps3",      4, 256, true,  false, 2, 2, true,  true,  0x3u, Dist::NonUniform},
        {"C04_v2_r2_fixed2_sig_snaps2",      2, 512, true,  false, 2, 2, true,  true,  0x2u, Dist::NegHeavy},
        {"C05_v4_r2_fixed2_ungated_snaps0",  4, 256, true,  false, 2, 2, false, false, 0x0u, Dist::CancelExtreme},
        {"C06_v2_r2_fixed2_ungated_snaps3",  2, 512, true,  false, 2, 2, false, false, 0x3u, Dist::Large6e4},
        // EXACT_SQRT x V4/V2 x rows={1,2,4}
        {"C07_v4_exact_r2_fixed2_cancel",    4, 256, true,  true,  2, 2, true,  false, 0x3u, Dist::CancelExtreme},
        {"C08_v2_exact_r1_subnormal",        2, 512, true,  true,  0, 1, true,  true,  0x1u, Dist::SubnormalMix},
        {"C09_v4_exact_r4_snapsF_nonunif",   4, 256, true,  true,  0, 4, true,  false, 0xFu, Dist::NonUniform},
        {"C10_v2_exact_r3_snaps5_large",     2, 512, true,  true,  0, 3, false, false, 0x5u, Dist::Large6e4},
        // INLINE_L2_QK=false x V4/V2 x FIXED_ROWS={0,2}
        {"C11_v4_noinline_r1_allzero_s0",    4, 256, false, false, 0, 1, false, false, 0x0u, Dist::AllZero},
        {"C12_v2_noinline_r2_fixed2_s2",     2, 512, false, false, 2, 2, true,  false, 0x2u, Dist::CancelExtreme},
        {"C13_v4_noinline_r3_sig_s5",        4, 256, false, false, 0, 3, true,  true,  0x5u, Dist::SubnormalMix},
        {"C14_v2_noinline_r4_ungated_s3",    2, 512, false, false, 0, 4, false, false, 0x3u, Dist::NegHeavy},
        // Boundary rows={1,3,4} with inline_l2=true
        {"C15_v4_r1_allzero_gated_s0",       4, 256, true,  false, 0, 1, true,  true,  0x0u, Dist::AllZero},
        {"C16_v2_r4_silu_snapsF_subnorm",    2, 512, true,  false, 0, 4, true,  false, 0xFu, Dist::SubnormalMix},
        {"C17_v4_r3_large6e4_snaps2",        4, 256, true,  false, 0, 3, true,  true,  0x2u, Dist::Large6e4},
        {"C18_v2_r1_negheavy_snaps1",        2, 512, true,  false, 0, 1, true,  false, 0x1u, Dist::NegHeavy},
    };

    for (const auto& r : table) {
        Scenario sc = make_scenario(r.name, r.vs, r.bt, r.inline_l2, r.exact_sqrt,
                                    r.fixed_rows, r.rows, r.apply_gate, r.output_sigmoid,
                                    r.snaps, r.dist);
        RunOutput ref8 = run_reference_splitv_shfl(sc, false);
        RunOutput ref4 = run_reference_splitv_shfl(sc, true);
        // Proof 1: 8-thread Split-V matches 4-thread head32_512 0-ULP bit-for-bit on ALL 128x128 FP16 state & snaps!
        // (Note: `o` uses 4x8-step FMA + tree vs head32_512's 1x32-step FMA, so state/snap are 0-ULP identical!)
        if (ref4.final_s_h != ref8.final_s_h || ref4.snap_s_h != ref8.snap_s_h) {
            throw std::runtime_error(std::string(r.name) + "[ref8_vs_head32_4t]: FP16 state/snap 0-ULP mismatch");
        }
        // Proof 2: Guarded 256T/512T 0-shfl SMEM simulator matches 8T reference 0-ULP bit-for-bit on ALL fields!
        RunOutput got = run_guarded_splitv_sim(sc, FaultMode::None);
        assert_bit_exact(std::string(r.name) + "[0shfl_sim]", ref8, got);
    }

    // Proof 3: Cross-split V2 == V4 0-ULP bit identity + Ungated ss_out invariance (APPLY_GATE=true vs false)
    {
        Scenario v4_g = make_scenario("X_v4_gate",   4, 256, true, false, 2, 2, true,  false, 0x3u, Dist::CancelExtreme);
        Scenario v2_g = make_scenario("X_v2_gate",   2, 512, true, false, 2, 2, true,  false, 0x3u, Dist::CancelExtreme);
        Scenario v4_u = make_scenario("X_v4_ungate", 4, 256, true, false, 2, 2, false, false, 0x3u, Dist::CancelExtreme);
        RunOutput o_v4_g = run_guarded_splitv_sim(v4_g, FaultMode::None);
        RunOutput o_v2_g = run_guarded_splitv_sim(v2_g, FaultMode::None);
        RunOutput o_v4_u = run_guarded_splitv_sim(v4_u, FaultMode::None);
        assert_bit_exact("CROSS_SPLIT_V4_EQ_V2", o_v4_g, o_v2_g);
        for (int t = 0; t < 2; ++t) {
            for (int s = 0; s < 4; ++s) {
                if (f2u(o_v4_g.ss_out[t][s]) != f2u(o_v4_u.ss_out[t][s])) {
                    throw std::runtime_error("UNGATED_SS_OUT_INVARIANCE_BROKEN");
                }
            }
        }
    }

    // Proof 4: 7 Adversarial Fault-Injection Self-Proofs (MUST all be 100% caught!)
    auto expect_caught = [](const char* lbl, const Scenario& sc, FaultMode fm, bool check_exact) {
        bool caught = false;
        try {
            RunOutput ref = run_reference_splitv_shfl(sc, false);
            RunOutput got = run_guarded_splitv_sim(sc, fm);
            if (check_exact) assert_bit_exact(lbl, ref, got);
        } catch (const std::exception&) {
            caught = true;
        }
        if (!caught) {
            std::fprintf(stderr, "FAULT NOT CAUGHT: %s\n", lbl);
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= expect_caught("F1_DropPredOWar",
                        make_scenario("F1", 4, 256, true, false, 2, 2, true, false, 0x1u, Dist::NonUniform),
                        FaultMode::DropPredOWar, false);
    ok &= expect_caught("F2_DropCrossRowWar",
                        make_scenario("F2", 2, 512, true, false, 2, 2, true, false, 0x1u, Dist::NonUniform),
                        FaultMode::DropCrossRowWar, false);
    ok &= expect_caught("F3_WrongPredAssoc",
                        make_scenario("F3", 4, 256, true, false, 0, 1, true, false, 0x0u, Dist::CancelExtreme),
                        FaultMode::WrongPredAssoc, true);
    ok &= expect_caught("F4_AsymPredHalf",
                        make_scenario("F4", 4, 256, true, false, 0, 1, true, false, 0x0u, Dist::CancelExtreme),
                        FaultMode::AsymPredHalf, true);
    ok &= expect_caught("F5_DivergentSsOutBarrier",
                        make_scenario("F5", 4, 256, true, false, 0, 1, true, false, 0x0u, Dist::NonUniform),
                        FaultMode::DivergentSsOutBarrier, false);
    ok &= expect_caught("F6_V4SmemOob",
                        make_scenario("F6", 4, 256, true, false, 0, 1, true, false, 0x0u, Dist::NonUniform),
                        FaultMode::V4SmemOob, false);
    ok &= expect_caught("F7_GatedSsOut",
                        make_scenario("F7", 4, 256, true, false, 0, 1, true, false, 0x0u, Dist::NonUniform),
                        FaultMode::GatedSsOut, true);
    if (!ok) return 1;

    std::puts("X3_GDN_SPLITV_GUARDED_ORACLE_PASS");
    return 0;
}
'''


# =============================================================================
# 6. R4 Part B: Live-Repo Extracted Kernel 256T/512T Harness (ZERO __shfl*!)
# =============================================================================

LIVE_KERNEL_HARNESS_CPP = r'''
#define __MUSA_BUILD__ 1
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define __launch_bounds__(...)

#include <ucontext.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Dim3 { int x = 0; int y = 0; int z = 0; };
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};
static Dim3 blockDim{256, 1, 1};

struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct __half { uint16_t raw; };
struct __half2 { uint32_t raw; };

inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline uint32_t f2u(float x) { return std::bit_cast<uint32_t>(x); }
inline uint16_t f32_to_f16(float f) {
    uint32_t x = f2u(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 255u) return uint16_t(sign | (mant ? (0x7e00u | (mant >> 13)) : 0x7c00u));
    int ne = int(exp) - 127 + 15;
    if (ne >= 31) return uint16_t(sign | 0x7c00u);
    if (ne <= 0) {
        if (ne < -10) return uint16_t(sign);
        mant |= 0x800000u;
        int sh = 14 - ne;
        uint32_t hm = mant >> sh;
        uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t hw = 1u << (sh - 1);
        if (rem > hw || (rem == hw && (hm & 1u))) hm++;
        return uint16_t(sign | hm);
    }
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) { hm = 0; if (++ne >= 31) return uint16_t(sign | 0x7c00u); }
    }
    return uint16_t(sign | (uint32_t(ne) << 10) | hm);
}
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int e = -14;
        while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
        mant &= 0x3ffu;
        return std::bit_cast<float>(sign | (uint32_t(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}
inline float2 __half22float2(__half2 h) {
    return float2{f16_to_f32(uint16_t(h.raw & 0xffffu)), f16_to_f32(uint16_t(h.raw >> 16))};
}
inline __half2 __floats2half2_rn(float a, float b) {
    return __half2{uint32_t(f32_to_f16(a)) | (uint32_t(f32_to_f16(b)) << 16)};
}
inline float host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf host_rsqrtf

// Cooperative 256T/512T host fiber runtime (INTENTIONALLY ZERO __shfl* / __ballot* / atomic* declarations!)
constexpr int kHeadDim = 128;
constexpr std::size_t kRawFp16HeadFloats = kHeadDim * kHeadDim / 2;

enum class FWait { Ready, Barrier, Done };
struct LiveFiber {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    FWait wait = FWait::Ready;
};
struct LiveRunner {
    int n_threads;
    std::unique_ptr<LiveFiber[]> fibers;
    ucontext_t host{};
    std::exception_ptr err;
    int tid = 0;
    explicit LiveRunner(int nt) : n_threads(nt), fibers(new LiveFiber[nt]) {}
};
static LiveRunner* g_live = nullptr;

inline void __syncthreads() {
    LiveFiber& f = g_live->fibers[g_live->tid];
    f.wait = FWait::Barrier;
    if (swapcontext(&f.ctx, &g_live->host) != 0) throw std::runtime_error("swapcontext failed");
}

#include "herd_musa_fast_math.cuh"
#if __has_include("herd_musa_no_shfl.cuh")
#include "herd_musa_no_shfl.cuh"
#endif

inline float dev_sigmoid(float x) { return herd::musa_math::sigmoidf_fast(x); }
inline float dev_output_gate(float x, bool sigmoid_gate) { return sigmoid_gate ? dev_sigmoid(x) : x * dev_sigmoid(x); }
inline float* leap_snap_of(float* snap, std::size_t stride, unsigned snaps, int row) {
    if (!snap || row >= 32 || ((snaps >> row) & 1u) == 0u) return nullptr;
    unsigned before = snaps & ((1u << row) - 1u);
    return snap + std::size_t(__builtin_popcount(before)) * stride;
}

inline float raw_fp16_dot8_decay(uint4 w, float dc, const float* k8) {
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float p = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float2 v = __half22float2(__half2{words[i]});
        float f0 = v.x * dc;
        float f1 = v.y * dc;
        p = (i == 0) ? (f0 * k8[0]) : std::fma(f0, k8[2 * i], p);
        p = std::fma(f1, k8[2 * i + 1], p);
    }
    return p;
}

inline uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta,
                                   const float* k8, const float* q8, float& o_acc) {
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    uint32_t out_w[4];
    for (int i = 0; i < 4; ++i) {
        float2 v = __half22float2(__half2{words[i]});
        float n0 = std::fma(delta, k8[2 * i], v.x * dc);
        float n1 = std::fma(delta, k8[2 * i + 1], v.y * dc);
        o_acc = std::fma(n0, q8[2 * i], o_acc);
        o_acc = std::fma(n1, q8[2 * i + 1], o_acc);
        out_w[i] = __floats2half2_rn(n0, n1).raw;
    }
    return uint4{out_w[0], out_w[1], out_w[2], out_w[3]};
}

inline float musa_fold_sum128_lane(const float* squares, int lane) {
    return ((squares[lane] + squares[lane + 16]) + (squares[lane + 32] + squares[lane + 48])) +
           ((squares[lane + 64] + squares[lane + 80]) + (squares[lane + 96] + squares[lane + 112]));
}

@LIVE_KERNEL@

struct CaseCfg {
    const char* name;
    int v_splits;
    int block_t;
    bool apply_gate;
    int fixed_rows;
    int rows;
    bool output_sigmoid;
    unsigned snaps;
};

struct CaseData {
    int k_heads = 2;
    int v_heads = 2;
    int h = 1;
    float eps = 1e-6f;
    std::vector<float> qkv;
    std::vector<float> dec;
    std::vector<float> shr;
    std::vector<float> state_init; // v_heads * kRawFp16HeadFloats
    std::vector<float> z;
    std::vector<float> o_norm;
};

struct LiveOut {
    std::vector<float> state;
    std::vector<float> out;
    std::vector<float> ss_out;
    std::vector<float> snap;
};

CaseData make_case_data(const CaseCfg& cfg, int seed) {
    CaseData d;
    const int row_n = (2 * d.k_heads + d.v_heads) * kHeadDim;
    const int d_inner = d.v_heads * kHeadDim;
    d.qkv.resize(size_t(cfg.rows) * row_n);
    d.dec.resize(size_t(cfg.rows) * d.v_heads);
    d.shr.resize(size_t(cfg.rows) * d.v_heads);
    d.z.resize(size_t(cfg.rows) * d_inner);
    d.o_norm.resize(kHeadDim);
    d.state_init.assign(size_t(d.v_heads) * kRawFp16HeadFloats, 0.0f);

    for (int i = 0; i < kHeadDim; ++i) d.o_norm[i] = 0.6f + 0.01f * float((i * 7 + seed) % 29);
    auto* u4 = reinterpret_cast<uint4*>(d.state_init.data() + size_t(d.h) * kRawFp16HeadFloats);
    for (int r = 0; r < kHeadDim; ++r) {
        for (int blk = 0; blk < 16; ++blk) {
            float v[8];
            for (int j = 0; j < 8; ++j) {
                if ((blk & 1) == 0) {
                    if (blk < 4)       v[j] = 2048.0f;
                    else if (blk < 8)  v[j] = -2048.0f;
                    else if (blk < 12) v[j] = 0.001953125f + 0.0001220703125f * float((r + j + seed) & 7);
                    else               v[j] = 0.000244140625f;
                } else {
                    if (blk < 4)       v[j] = 2048.0f;
                    else if (blk < 8)  v[j] = 2048.0f;
                    else if (blk < 12) v[j] = 0.0001220703125f * float(1 + ((r + j + seed) & 7));
                    else               v[j] = -4096.0f;
                }
            }
            u4[r * 16 + blk] = uint4{
                __floats2half2_rn(v[0], v[1]).raw, __floats2half2_rn(v[2], v[3]).raw,
                __floats2half2_rn(v[4], v[5]).raw, __floats2half2_rn(v[6], v[7]).raw,
            };
        }
    }
    for (int t = 0; t < cfg.rows; ++t) {
        for (int vh = 0; vh < d.v_heads; ++vh) {
            d.dec[t * d.v_heads + vh] = 0.87f - 0.04f * float(t);
            d.shr[t * d.v_heads + vh] = 0.43f + 0.06f * float(t);
        }
        for (int i = 0; i < row_n; ++i) {
            d.qkv[t * row_n + i] = ((i & 3) == 0) ? 16.0f : (((i & 3) == 1) ? -16.0f : 0.03f * std::cos(float(i * 11 + t * 17 + seed)));
        }
        for (int i = 0; i < d_inner; ++i) {
            d.z[t * d_inner + i] = std::sin(float(i * 5 + t * 9 + seed)) * 2.0f;
        }
    }
    return d;
}

LiveOut run_ref(const CaseCfg& cfg, const CaseData& d) {
    LiveOut r;
    const int d_inner = d.v_heads * kHeadDim;
    const int row_n = (2 * d.k_heads + d.v_heads) * kHeadDim;
    const size_t snap_stride = size_t(d.v_heads) * kRawFp16HeadFloats;
    r.state = d.state_init;
    r.out.assign(size_t(cfg.rows) * d_inner, -777.0f);
    r.ss_out.assign(size_t(cfg.rows) * size_t(d.v_heads) * 4u, -888.0f);
    r.snap.assign(4u * snap_stride, -999.0f);

    auto shfl_sum = [](const float* a, int n) {
        std::vector<float> cur(a, a + n);
        for (int off = 16; off > 0; off >>= 1) {
            std::vector<float> nxt(n);
            for (int i = 0; i < n; ++i) nxt[i] = cur[i] + cur[i ^ off];
            cur.swap(nxt);
        }
        return cur[0];
    };

    const int hk = d.h % d.k_heads;
    const int n_rows = (cfg.fixed_rows > 0) ? cfg.fixed_rows : cfg.rows;
    auto* sp_all = reinterpret_cast<uint4*>(r.state.data() + size_t(d.h) * kRawFp16HeadFloats);
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    for (int t = 0; t < n_rows; ++t) {
        const float* qkv_t = d.qkv.data() + t * row_n;
        float q_raw[kHeadDim], k_raw[kHeadDim], sv[kHeadDim], q2[kHeadDim], k2[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) {
            q_raw[i] = qkv_t[hk * kHeadDim + i];
            k_raw[i] = qkv_t[(hk + d.k_heads) * kHeadDim + i];
            sv[i] = qkv_t[(2 * d.k_heads + d.h) * kHeadDim + i];
            q2[i] = q_raw[i] * q_raw[i];
            k2[i] = k_raw[i] * k_raw[i];
        }
        float wq[4], wk[4];
        for (int w = 0; w < 4; ++w) {
            wq[w] = shfl_sum(q2 + w * 32, 32);
            wk[w] = shfl_sum(k2 + w * 32, 32);
        }
        float ssq = (wq[0] + wq[1]) + (wq[2] + wq[3]);
        float ssk = (wk[0] + wk[1]) + (wk[2] + wk[3]);
        float sq[kHeadDim], sk[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) {
            sq[i] = q_raw[i] * herd::musa_math::rsqrtf_fast(ssq + d.eps) * kInvSqrt128;
            sk[i] = k_raw[i] * herd::musa_math::rsqrtf_fast(ssk + d.eps);
        }

        const float dc = d.dec[t * d.v_heads + d.h];
        const float sh = d.shr[t * d.v_heads + d.h];
        float o_vec[kHeadDim];
        for (int row = 0; row < kHeadDim; ++row) {
            uint4* sp = sp_all + size_t(row) * 16u;
            float p0[8], p1[8];
            for (int g = 0; g < 8; ++g) {
                p0[g] = raw_fp16_dot8_decay(sp[g], dc, sk + g * 8);
                p1[g] = raw_fp16_dot8_decay(sp[8 + g], dc, sk + (8 + g) * 8);
            }
            float pg[4];
            for (int g = 0; g < 4; ++g) pg[g] = ((p0[g] + p0[g + 4]) + p1[g]) + p1[g + 4];
            float pred = (pg[0] + pg[1]) + (pg[2] + pg[3]);
            float delta = (sv[row] - pred) * sh;
            float o0[8]{}, o1[8]{};
            for (int g = 0; g < 8; ++g) {
                sp[g] = raw_fp16_update8_dotq(sp[g], dc, delta, sk + g * 8, sq + g * 8, o0[g]);
                sp[8 + g] = raw_fp16_update8_dotq(sp[8 + g], dc, delta, sk + (8 + g) * 8, sq + (8 + g) * 8, o1[g]);
            }
            float og[4];
            for (int g = 0; g < 4; ++g) og[g] = ((o0[g] + o0[g + 4]) + o1[g]) + o1[g + 4];
            o_vec[row] = (og[0] + og[1]) + (og[2] + og[3]);
        }

        float o2[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) o2[i] = o_vec[i] * o_vec[i];
        for (int seg = 0; seg < 4; ++seg) {
            r.ss_out[(size_t(t) * d.v_heads + d.h) * 4u + seg] = shfl_sum(o2 + seg * 32, 32);
        }
        for (int i = 0; i < kHeadDim; ++i) {
            size_t out_idx = size_t(t) * d_inner + size_t(d.h) * kHeadDim + i;
            r.out[out_idx] = cfg.apply_gate
                ? (o_vec[i] * d.o_norm[i] * dev_output_gate(d.z[out_idx], cfg.output_sigmoid))
                : o_vec[i];
        }
        if (float* dst_snap = leap_snap_of(r.snap.data() + size_t(d.h) * kRawFp16HeadFloats, snap_stride, cfg.snaps, t)) {
            std::memcpy(dst_snap, r.state.data() + size_t(d.h) * kRawFp16HeadFloats,
                        kRawFp16HeadFloats * sizeof(float));
        }
    }
    return r;
}

struct LaunchEnv {
    const CaseCfg* cfg = nullptr;
    const CaseData* d = nullptr;
    LiveOut* out = nullptr;
};
static LaunchEnv g_env{};

template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE, int FIXED_ROWS>
void fiber_entry() {
    try {
        const auto& d = *g_env.d;
        const auto& cfg = *g_env.cfg;
        auto& out = *g_env.out;
        const size_t d_inner = size_t(d.v_heads) * kHeadDim;
        const size_t snap_stride = size_t(d.v_heads) * kRawFp16HeadFloats;
        leap_q4_gdn_fp16_splitv_scaled_musa_kernel<V_SPLITS, BLOCK_T, APPLY_GATE, FIXED_ROWS>(
            d.qkv.data(), d.dec.data(), d.shr.data(), out.state.data(),
            out.out.data(), out.ss_out.data(),
            APPLY_GATE ? d.z.data() : nullptr, APPLY_GATE ? d_inner : 0u,
            APPLY_GATE ? d.o_norm.data() : nullptr,
            d.k_heads, d.v_heads, cfg.rows, d.eps, cfg.output_sigmoid,
            cfg.snaps ? out.snap.data() : nullptr, snap_stride, cfg.snaps);
    } catch (...) {
        g_live->err = std::current_exception();
    }
    g_live->fibers[g_live->tid].wait = FWait::Done;
}

__attribute__((noinline)) void init_live_fiber(LiveFiber& f, ucontext_t* host, void (*entry)()) {
    if (getcontext(&f.ctx) != 0) throw std::runtime_error("getcontext failed");
    f.ctx.uc_stack.ss_sp = f.stack;
    f.ctx.uc_stack.ss_size = sizeof(f.stack);
    f.ctx.uc_stack.ss_flags = 0;
    f.ctx.uc_link = host;
    makecontext(&f.ctx, entry, 0);
}

template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE, int FIXED_ROWS>
LiveOut run_live_sched(const CaseCfg& cfg, const CaseData& d, int sched_mode) {
    LiveOut out;
    const int d_inner = d.v_heads * kHeadDim;
    const size_t snap_stride = size_t(d.v_heads) * kRawFp16HeadFloats;
    out.state = d.state_init;
    out.out.assign(size_t(cfg.rows) * d_inner, -777.0f);
    out.ss_out.assign(size_t(cfg.rows) * size_t(d.v_heads) * 4u, -888.0f);
    out.snap.assign(4u * snap_stride, -999.0f);

    for (int sv = 0; sv < V_SPLITS; ++sv) {
        LiveRunner runner(BLOCK_T);
        struct Guard {
            LiveRunner** s;
            LaunchEnv* e;
            ~Guard() { *s = nullptr; *e = LaunchEnv{}; }
        } guard{&g_live, &g_env};
        g_live = &runner;
        g_env = LaunchEnv{&cfg, &d, &out};
        blockIdx = Dim3{d.h, sv, 0};
        blockDim = Dim3{BLOCK_T, 1, 1};
        for (int t = 0; t < BLOCK_T; ++t) {
            init_live_fiber(runner.fibers[t], &runner.host,
                            fiber_entry<V_SPLITS, BLOCK_T, APPLY_GATE, FIXED_ROWS>);
        }

        const int n_warps = BLOCK_T / 32;
        for (int step = 0; step < 512; ++step) {
            for (int idx = 0; idx < BLOCK_T; ++idx) {
                int t = idx;
                if (sched_mode == 1) t = BLOCK_T - 1 - idx;
                else if (sched_mode == 2) t = (idx % n_warps) * 32 + (idx / n_warps);
                if (runner.fibers[t].wait != FWait::Ready) continue;
                runner.tid = t;
                threadIdx.x = t;
                if (swapcontext(&runner.host, &runner.fibers[t].ctx) != 0) throw std::runtime_error("swapcontext failed");
                if (runner.err) std::rethrow_exception(runner.err);
            }
            bool all_done = true, all_bar = true;
            for (int t = 0; t < BLOCK_T; ++t) {
                if (runner.fibers[t].wait != FWait::Done) all_done = false;
                if (runner.fibers[t].wait != FWait::Barrier) all_bar = false;
            }
            if (all_done) break;
            if (all_bar) {
                for (int t = 0; t < BLOCK_T; ++t) runner.fibers[t].wait = FWait::Ready;
                continue;
            }
            throw std::runtime_error(std::string(cfg.name) + ": divergent CTA barrier");
        }
    }
    return out;
}

void compare_live(const std::string& label, const LiveOut& ref, const LiveOut& got) {
    if (std::memcmp(ref.state.data(), got.state.data(), ref.state.size() * sizeof(float)) != 0) {
        throw std::runtime_error(label + ": state 0-ULP mismatch");
    }
    if (std::memcmp(ref.snap.data(), got.snap.data(), ref.snap.size() * sizeof(float)) != 0) {
        throw std::runtime_error(label + ": snap 0-ULP mismatch");
    }
    for (size_t i = 0; i < ref.ss_out.size(); ++i) {
        if (f2u(ref.ss_out[i]) != f2u(got.ss_out[i])) {
            throw std::runtime_error(label + ": ss_out 0-ULP mismatch at " + std::to_string(i));
        }
    }
    for (size_t i = 0; i < ref.out.size(); ++i) {
        if (f2u(ref.out[i]) != f2u(got.out[i])) {
            throw std::runtime_error(label + ": out 0-ULP mismatch at " + std::to_string(i));
        }
    }
}

template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE, int FIXED_ROWS>
LiveOut verify_cfg(const CaseCfg& cfg, int seed) {
    CaseData d = make_case_data(cfg, seed);
    LiveOut ref = run_ref(cfg, d);
    LiveOut first{};
    for (int sched = 0; sched < 3; ++sched) {
        LiveOut got = run_live_sched<V_SPLITS, BLOCK_T, APPLY_GATE, FIXED_ROWS>(cfg, d, sched);
        compare_live(std::string(cfg.name) + " sched=" + std::to_string(sched), ref, got);
        if (sched == 0) first = std::move(got);
    }
    return first;
}

int main() {
    auto v4_r2 = verify_cfg<4, 256, true,  2>({"L1_v4_r2_silu",     4, 256, true,  2, 2, false, 0x1u}, 11);
    auto v2_r2 = verify_cfg<2, 512, true,  2>({"L2_v2_r2_silu",     2, 512, true,  2, 2, false, 0x1u}, 11);
    compare_live("LIVE_CROSS_SPLIT_V4_EQ_V2", v4_r2, v2_r2);

    auto v4_u = verify_cfg<4, 256, false, 2>({"L3_v4_r2_ungated",  4, 256, false, 2, 2, false, 0x1u}, 11);
    for (size_t i = 0; i < v4_r2.ss_out.size(); ++i) {
        if (f2u(v4_r2.ss_out[i]) != f2u(v4_u.ss_out[i])) {
            throw std::runtime_error("LIVE_UNGATED_SS_OUT_BROKEN");
        }
    }

    verify_cfg<4, 256, true,  2>({"L4_v4_r2_sigmoid",  4, 256, true,  2, 2, true,  0x3u}, 23);
    verify_cfg<4, 256, true,  0>({"L5_v4_r3_silu",     4, 256, true,  0, 3, false, 0x5u}, 37);
    verify_cfg<2, 512, true,  2>({"L6_v2_r2_sigmoid",  2, 512, true,  2, 2, true,  0x2u}, 53);
    verify_cfg<2, 512, false, 0>({"L7_v2_r1_ungated",  2, 512, false, 0, 1, false, 0x0u}, 71);
    verify_cfg<2, 512, true,  0>({"L8_v2_r4_silu",     2, 512, true,  0, 4, false, 0x3u}, 89);
    std::puts("X3_GDN_SPLITV_LIVE_256T_512T_PASS");
    return 0;
}
'''


# =============================================================================
# 7. R5: Dual-Style Clean Reference Fixtures + 20 Single-Point Scalpel Mutants
# =============================================================================

# Style A: Union `sm { s_out, s_red[kRowsPerCta*4] }` (V2=2,480 B, V4=1,840 B)
# + scalar b0..b3 0-LMEM 32-lane tree reducer (zero extra headers, zero local arrays).
CLEAN_FIXTURE_STYLE_A = r'''
__device__ __forceinline__ float dev_sigmoid(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float dev_output_gate(float x, bool sigmoid_gate) {
    return sigmoid_gate ? dev_sigmoid(x) : x * dev_sigmoid(x);
}

#if defined(__MUSA_BUILD__)
template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256),
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires (2, 512) or (4, 256)");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2,
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires FIXED_ROWS in {0, 2}");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ union {
        float s_out[kRowsPerCta];
        float s_red[kRowsPerCta * 4];
    } sm;
    __shared__ float s_warp[8];
    __shared__ struct {
        uint64_t qkv;
        uint64_t decay;
        uint64_t share;
        uint64_t state_h;
        uint64_t out;
        uint64_t ss_out;
        uint64_t z_base;
        uint64_t o_norm;
        uint64_t snap_state_h;
        std::size_t z_row_stride;
        std::size_t snap_stride;
        std::size_t d_inner;
        std::size_t row_n;
        float eps;
        int k_heads;
        int v_heads;
        int rows;
        int hk;
        int h;
        int sub_v;
        int v0;
        unsigned snaps;
        uint8_t output_sigmoid;
    } s_args;

    if (tid == 0) {
        const int h_i = int(blockIdx.x);
        const int sub_v_i = int(blockIdx.y);
        const std::size_t d_inner_v = std::size_t(v_heads) * kHeadDim;
        const std::size_t row_n_v = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
        float* const state_h_p = state_fp16 + std::size_t(h_i) * kRawFp16HeadFloats;
        float* const snap_h_p = snap_state ? (snap_state + std::size_t(h_i) * kRawFp16HeadFloats) : nullptr;
        s_args.qkv = reinterpret_cast<uint64_t>(qkv);
        s_args.decay = reinterpret_cast<uint64_t>(decay);
        s_args.share = reinterpret_cast<uint64_t>(share);
        s_args.state_h = reinterpret_cast<uint64_t>(state_h_p);
        s_args.out = reinterpret_cast<uint64_t>(out);
        s_args.ss_out = reinterpret_cast<uint64_t>(ss_out);
        s_args.z_base = reinterpret_cast<uint64_t>(z_base);
        s_args.o_norm = reinterpret_cast<uint64_t>(o_norm);
        s_args.snap_state_h = reinterpret_cast<uint64_t>(snap_h_p);
        s_args.z_row_stride = z_row_stride;
        s_args.snap_stride = snap_stride;
        s_args.d_inner = d_inner_v;
        s_args.row_n = row_n_v;
        s_args.eps = eps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.rows = rows;
        s_args.hk = h_i % k_heads;
        s_args.h = h_i;
        s_args.sub_v = sub_v_i;
        s_args.v0 = sub_v_i * kRowsPerCta;
        s_args.snaps = snaps;
        s_args.output_sigmoid = output_sigmoid ? 1u : 0u;
    }
    __syncthreads();
    const __volatile__ auto& sa = s_args;

    uint4 s0, s1;
    {
        const int row = sa.v0 + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        s0 = sp[g];
        s1 = sp[8 + g];
    }

    const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;
#pragma unroll 1
    for (int t = 0; t < n_rows; ++t) {
        {
            const int hk_l = sa.hk;
            const int kh_l = sa.k_heads;
            const int h_l = sa.h;
            const int v0_l = sa.v0;
            const float* qkv_t = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.qkv)) + std::size_t(t) * sa.row_n;
            float qk_val = 0.0f;
            if (tid < kHeadDim) {
                qk_val = qkv_t[hk_l * kHeadDim + tid];
                s_q[tid] = qk_val * qk_val;
            } else if (tid < 2 * kHeadDim) {
                qk_val = qkv_t[(hk_l + kh_l) * kHeadDim + (tid - kHeadDim)];
                s_k[tid - kHeadDim] = qk_val * qk_val;
            }
            if constexpr (BLOCK_T == 512) {
                if (tid >= 2 * kHeadDim && tid < 2 * kHeadDim + kRowsPerCta) {
                    const int lv = tid - 2 * kHeadDim;
                    s_v[lv] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + lv];
                }
            } else {
                if (tid < kRowsPerCta) {
                    s_v[tid] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + tid];
                }
            }
            __syncthreads();
            if (tid < 8) {
                const float* p = (tid < 4) ? (s_q + tid * 32) : (s_k + (tid - 4) * 32);
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float u_lo = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                    const float u_hi = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                    const float bj = u_lo + u_hi;
                    if (j == 0)      b0 = bj;
                    else if (j == 1) b1 = bj;
                    else if (j == 2) b2 = bj;
                    else             b3 = bj;
                }
                s_warp[tid] = (b0 + b2) + (b1 + b3);
            }
            __syncthreads();

            const float eps_l = sa.eps;
            if (tid < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
#if defined(__MUSA_BUILD__)
                s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps_l) * 0.08838834764831845f;
#else
                s_q[tid] = qk_val * rsqrtf(ss + eps_l) * (1.0f / sqrtf(float(kHeadDim)));
#endif
            } else if (tid < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
#if defined(__MUSA_BUILD__)
                s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps_l);
#else
                s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps_l);
#endif
            }
        }
        __syncthreads();

        const std::size_t th_idx = std::size_t(t) * std::size_t(sa.v_heads) + std::size_t(sa.h);
        const float dc = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.decay))[th_idx];
        const float sh = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.share))[th_idx];

        const int k_off0 = g * 8;
        const int k_off1 = (8 + g) * 8;
        const float p0 = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        const float p1 = raw_fp16_dot8_decay(s1, dc, s_k + k_off1);
        if (g >= 4) sm.s_red[local_r * 4 + (g - 4)] = p0;
        __syncthreads();
        float pt = 0.0f;
        if (g < 4) pt = (p0 + sm.s_red[local_r * 4 + g]) + p1;
        __syncthreads();
        if (g >= 4) sm.s_red[local_r * 4 + (g - 4)] = p1;
        __syncthreads();
        if (g < 4) sm.s_red[local_r * 4 + g] = pt + sm.s_red[local_r * 4 + g];
        __syncthreads();
        const float* pr = sm.s_red + local_r * 4;
        const float pred = (pr[0] + pr[1]) + (pr[2] + pr[3]);

        const float delta = (s_v[local_r] - pred) * sh;
        float o0 = 0.0f;
        float o1 = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o0);
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off1, s_q + k_off1, o1);

        // Convergent WAR barrier before reusing sm.s_red
        __syncthreads();
        if (g >= 4) sm.s_red[local_r * 4 + (g - 4)] = o0;
        __syncthreads();
        float ot = 0.0f;
        if (g < 4) ot = (o0 + sm.s_red[local_r * 4 + g]) + o1;
        __syncthreads();
        if (g >= 4) sm.s_red[local_r * 4 + (g - 4)] = o1;
        __syncthreads();
        if (g < 4) sm.s_red[local_r * 4 + g] = ot + sm.s_red[local_r * 4 + g];
        __syncthreads();
        float o_row = 0.0f;
        if (g == 0) {
            const float* orp = sm.s_red + local_r * 4;
            o_row = (orp[0] + orp[1]) + (orp[2] + orp[3]);
        }
        __syncthreads();
        if (g == 0) sm.s_out[local_r] = o_row;
        __syncthreads();

        float o_val = 0.0f;
        if (tid < kRowsPerCta) {
            o_val = sm.s_out[tid];
            s_v[tid] = o_val * o_val;
        }
        __syncthreads();
        if (tid < ((V_SPLITS == 2) ? 2 : 1)) {
            const float* p = s_v + tid * 32;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const float u_lo = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                const float u_hi = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                const float bj = u_lo + u_hi;
                if (j == 0)      b0 = bj;
                else if (j == 1) b1 = bj;
                else if (j == 2) b2 = bj;
                else             b3 = bj;
            }
            const float o_sq = (b0 + b2) + (b1 + b3);
            const int h_o = sa.h;
            const int vh_o = sa.v_heads;
            const int sub_v_o = sa.sub_v;
            const int seg = (V_SPLITS == 2) ? (sub_v_o * 2 + tid) : sub_v_o;
            auto* ss_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out));
            ss_p[(std::size_t(t) * std::size_t(vh_o) + std::size_t(h_o)) * 4u + std::size_t(seg)] = o_sq;
        }
        if (tid < kRowsPerCta) {
            const int h_o = sa.h;
            const int v0_o = sa.v0;
            const std::size_t out_idx = std::size_t(t) * sa.d_inner + std::size_t(h_o) * kHeadDim + std::size_t(v0_o + tid);
            auto* out_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.out));
            if constexpr (APPLY_GATE) {
                const auto* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                out_p[out_idx] = o_val * on_p[v0_o + tid] *
                    dev_output_gate(zb_p[std::size_t(t) * sa.z_row_stride + std::size_t(h_o) * kHeadDim + v0_o + tid],
                                    sa.output_sigmoid != 0u);
            } else {
                out_p[out_idx] = o_val;
            }
        }

        auto* snap_h_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.snap_state_h));
        if (float* dst_snap = leap_snap_of(snap_h_p, sa.snap_stride, sa.snaps, t)) {
            const int row = sa.v0 + local_r;
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[8 + g] = s1;
        }
        if (t + 1 < n_rows) __syncthreads();
    }

    {
        const int row = sa.v0 + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        sp[g] = s0;
        sp[8 + g] = s1;
    }
}
#endif
'''

# Style B: Disjoint `s_out[kRowsPerCta]` + `s_red[3][kRowsPerCta]` (V2=2,480 B, V4=1,840 B)
# + `herd::musa_reduce::reduce32_sum_tree` + named `SplitVArgs` struct + `if constexpr (V_SPLITS == 2)`.
CLEAN_FIXTURE_STYLE_B = r'''
__device__ __forceinline__ float dev_sigmoid(float x) {
#if defined(__MUSA_BUILD__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float dev_output_gate(float x, bool sigmoid_gate) {
    return sigmoid_gate ? dev_sigmoid(x) : x * dev_sigmoid(x);
}

#if defined(__MUSA_BUILD__)
template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256),
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires (2, 512) or (4, 256)");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2,
                  "leap_q4_gdn_fp16_splitv_scaled_musa_kernel requires FIXED_ROWS in {0, 2}");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;

    struct SplitVArgs {
        uint64_t qkv, decay, share, state_h, out, ss_out, z_base, o_norm, snap_state_h;
        std::size_t z_row_stride, snap_stride, d_inner, row_n;
        float eps;
        int k_heads, v_heads, rows, hk, h, sub_v, v0;
        unsigned snaps;
        uint8_t output_sigmoid;
    };

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_out[kRowsPerCta];
    __shared__ float s_red[3][kRowsPerCta];
    __shared__ float s_warp[8];
    __shared__ SplitVArgs s_args;

    if (tid == 0) {
        const int h_i = int(blockIdx.x);
        const int sub_v_i = int(blockIdx.y);
        s_args.qkv = reinterpret_cast<uint64_t>(qkv);
        s_args.decay = reinterpret_cast<uint64_t>(decay);
        s_args.share = reinterpret_cast<uint64_t>(share);
        s_args.state_h = reinterpret_cast<uint64_t>(state_fp16 + std::size_t(h_i) * kRawFp16HeadFloats);
        s_args.out = reinterpret_cast<uint64_t>(out);
        s_args.ss_out = reinterpret_cast<uint64_t>(ss_out);
        s_args.z_base = reinterpret_cast<uint64_t>(z_base);
        s_args.o_norm = reinterpret_cast<uint64_t>(o_norm);
        s_args.snap_state_h = reinterpret_cast<uint64_t>(snap_state ? (snap_state + std::size_t(h_i) * kRawFp16HeadFloats) : nullptr);
        s_args.z_row_stride = z_row_stride;
        s_args.snap_stride = snap_stride;
        s_args.d_inner = std::size_t(v_heads) * kHeadDim;
        s_args.row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
        s_args.eps = eps;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.rows = rows;
        s_args.hk = h_i % k_heads;
        s_args.h = h_i;
        s_args.sub_v = sub_v_i;
        s_args.v0 = sub_v_i * kRowsPerCta;
        s_args.snaps = snaps;
        s_args.output_sigmoid = output_sigmoid ? 1u : 0u;
    }
    __syncthreads();
    const volatile SplitVArgs& sa = s_args;

    uint4 s0, s1;
    {
        const int row = sa.v0 + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        s0 = sp[g];
        s1 = sp[8 + g];
    }

    const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;
#pragma unroll 1
    for (int t = 0; t < n_rows; ++t) {
        {
            const int hk_l = sa.hk;
            const int kh_l = sa.k_heads;
            const int h_l = sa.h;
            const int v0_l = sa.v0;
            const float* qkv_t = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.qkv)) + std::size_t(t) * sa.row_n;
            float qk_val = 0.0f;
            if (tid < kHeadDim) {
                qk_val = qkv_t[hk_l * kHeadDim + tid];
                s_q[tid] = qk_val * qk_val;
            } else if (tid < 2 * kHeadDim) {
                qk_val = qkv_t[(hk_l + kh_l) * kHeadDim + (tid - kHeadDim)];
                s_k[tid - kHeadDim] = qk_val * qk_val;
            }
            if constexpr (BLOCK_T == 512) {
                if (tid >= 2 * kHeadDim && tid < 2 * kHeadDim + kRowsPerCta) {
                    const int lv = tid - 2 * kHeadDim;
                    s_v[lv] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + lv];
                }
            } else {
                if (tid < kRowsPerCta) {
                    s_v[tid] = qkv_t[(2 * kh_l + h_l) * kHeadDim + v0_l + tid];
                }
            }
            __syncthreads();
            if (tid < 8) {
                const float* p = (tid < 4) ? (s_q + tid * 32) : (s_k + (tid - 4) * 32);
                s_warp[tid] = herd::musa_reduce::reduce32_sum_tree(p);
            }
            __syncthreads();

            const float eps_l = sa.eps;
            if (tid < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps_l) * 0.08838834764831845f;
            } else if (tid < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps_l);
            }
        }
        __syncthreads();

        const std::size_t th_idx = std::size_t(t) * std::size_t(sa.v_heads) + std::size_t(sa.h);
        const float dc = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.decay))[th_idx];
        const float sh = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.share))[th_idx];

        const int k_off0 = g * 8;
        const int k_off1 = (8 + g) * 8;
        const float p0 = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        const float p1 = raw_fp16_dot8_decay(s1, dc, s_k + k_off1);
        if (g == 4)      s_out[local_r] = p0;
        else if (g >= 5) s_red[g - 5][local_r] = p0;
        __syncthreads();
        float pt = 0.0f;
        if (g == 0)      pt = (p0 + s_out[local_r]) + p1;
        else if (g < 4)  pt = (p0 + s_red[g - 1][local_r]) + p1;
        __syncthreads();
        if (g == 4)      s_out[local_r] = p1;
        else if (g >= 5) s_red[g - 5][local_r] = p1;
        __syncthreads();
        if (g == 0)      s_out[local_r] = pt + s_out[local_r];
        else if (g < 4)  s_red[g - 1][local_r] = pt + s_red[g - 1][local_r];
        __syncthreads();
        const float pred = (s_out[local_r] + s_red[0][local_r]) + (s_red[1][local_r] + s_red[2][local_r]);

        const float delta = (s_v[local_r] - pred) * sh;
        float o0 = 0.0f;
        float o1 = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o0);
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off1, s_q + k_off1, o1);

        __syncthreads();
        if (g == 4)      s_out[local_r] = o0;
        else if (g >= 5) s_red[g - 5][local_r] = o0;
        __syncthreads();
        float ot = 0.0f;
        if (g == 0)      ot = (o0 + s_out[local_r]) + o1;
        else if (g < 4)  ot = (o0 + s_red[g - 1][local_r]) + o1;
        __syncthreads();
        if (g == 4)      s_out[local_r] = o1;
        else if (g >= 5) s_red[g - 5][local_r] = o1;
        __syncthreads();
        if (g == 0)      s_out[local_r] = ot + s_out[local_r];
        else if (g < 4)  s_red[g - 1][local_r] = ot + s_red[g - 1][local_r];
        __syncthreads();
        float o_sum = 0.0f;
        if (g == 0) {
            o_sum = (s_out[local_r] + s_red[0][local_r]) + (s_red[1][local_r] + s_red[2][local_r]);
        }
        __syncthreads();
        if (g == 0) s_out[local_r] = o_sum;
        __syncthreads();

        float o_val = 0.0f;
        if (tid < kRowsPerCta) {
            o_val = s_out[tid];
            s_v[tid] = o_val * o_val;
        }
        __syncthreads();
        if constexpr (V_SPLITS == 2) {
            if (tid < 2) {
                const float o_sq = herd::musa_reduce::reduce32_sum_tree(s_v + tid * 32);
                auto* ss_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out));
                const int seg = sa.sub_v * 2 + tid;
                ss_p[(std::size_t(t) * std::size_t(sa.v_heads) + std::size_t(sa.h)) * 4u + std::size_t(seg)] = o_sq;
            }
        } else {
            if (tid == 0) {
                const float o_sq = herd::musa_reduce::reduce32_sum_tree(s_v);
                auto* ss_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out));
                ss_p[(std::size_t(t) * std::size_t(sa.v_heads) + std::size_t(sa.h)) * 4u + std::size_t(sa.sub_v)] = o_sq;
            }
        }
        if (tid < kRowsPerCta) {
            const int h_o = sa.h;
            const int v0_o = sa.v0;
            const std::size_t out_idx = std::size_t(t) * sa.d_inner + std::size_t(h_o) * kHeadDim + std::size_t(v0_o + tid);
            auto* out_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.out));
            if constexpr (APPLY_GATE) {
                const auto* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                out_p[out_idx] = o_val * on_p[v0_o + tid] *
                    dev_output_gate(zb_p[std::size_t(t) * sa.z_row_stride + std::size_t(h_o) * kHeadDim + v0_o + tid],
                                    sa.output_sigmoid != 0u);
            } else {
                out_p[out_idx] = o_val;
            }
        }
        auto* snap_h_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.snap_state_h));
        if (float* dst_snap = leap_snap_of(snap_h_p, sa.snap_stride, sa.snaps, t)) {
            const int row = sa.v0 + local_r;
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[8 + g] = s1;
        }
        if (t + 1 < n_rows) __syncthreads();
    }

    {
        const int row = sa.v0 + local_r;
        uint4* sp = reinterpret_cast<uint4*>(static_cast<std::size_t>(sa.state_h)) + std::size_t(row) * 16u;
        sp[g] = s0;
        sp[8 + g] = s1;
    }
}
#endif
'''

# 20 Single-Point Adversarial Scalpel Mutants (each MUST be killed by its exact Rule ID!)
SCALPEL_MUTANTS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "M01_reintroduce_l2_shfl_xor",
        "s_warp[tid] = (b0 + b2) + (b1 + b3);",
        "s_warp[tid] = (b0 + b2) + __shfl_xor_sync(0xffffffffu, b1 + b3, 1);",
        "R1_SHFL_REMAINS",
    ),
    (
        "M02_reintroduce_pred_shfl_sync",
        "const float pred = (pr[0] + pr[1]) + (pr[2] + pr[3]);",
        "float pred = (pr[0] + pr[1]) + (pr[2] + pr[3]); pred = __shfl_sync(0xffffffffu, pred, (tid & ~7) | (g & 3));",
        "R1_SHFL_REMAINS",
    ),
    (
        "M03_reintroduce_ssout_shfl_down",
        "const float o_sq = (b0 + b2) + (b1 + b3);",
        "float o_sq = (b0 + b2) + (b1 + b3); o_sq += __shfl_down_sync(0xffffffffu, o_sq, 1);",
        "R1_SHFL_REMAINS",
    ),
    (
        "M04_reintroduce_ballot_sync",
        "const float delta = (s_v[local_r] - pred) * sh;",
        "const unsigned bm = __ballot_sync(0xffffffffu, pred == pred); (void)bm;\n        const float delta = (s_v[local_r] - pred) * sh;",
        "R1_BALLOT_OR_ATOMIC_REMAINS",
    ),
    (
        "M05_reintroduce_atomic_add",
        "if (g == 0) sm.s_out[local_r] = o_row;",
        "if (g == 0) atomicAdd(&sm.s_out[local_r], o_row);",
        "R1_BALLOT_OR_ATOMIC_REMAINS",
    ),
    (
        "M06_break_cdm14_fixed_rows_assert",
        "static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2,",
        "static_assert(FIXED_ROWS >= 0 && FIXED_ROWS <= 4,",
        "R1_CDM14_STATIC_ASSERT_OR_BOUNDS",
    ),
    (
        "M07_drop_volatile_s_args_barrier",
        "const __volatile__ auto& sa = s_args;",
        "const auto& sa = s_args;",
        "R1_CDM14_STATIC_ASSERT_OR_BOUNDS",
    ),
    (
        "M08_raw_rsqrtf_in_musa_view",
        "s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps_l) * 0.08838834764831845f;",
        "s_q[tid] = qk_val * rsqrtf(ss + eps_l) * 0.08838834764831845f;",
        "R2_RAW_MATH_IN_MUSA_VIEW",
    ),
    (
        "M09_raw_expf_in_musa_view",
        "const float eps_l = sa.eps;",
        "const float eps_l = sa.eps + 0.0f * expf(0.0f);",
        "R2_RAW_MATH_IN_MUSA_VIEW",
    ),
    (
        "M10_dev_sigmoid_drops_sfu",
        "return herd::musa_math::sigmoidf_fast(x);",
        "return 1.0f / (1.0f + expf(-x));",
        "R2_DEV_SIGMOID_NOT_SFU",
    ),
    (
        "M11_non_musa_branch_leaks_musa_math",
        "s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps_l);",
        "s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps_l);",
        "R2_NON_MUSA_LEAK",
    ),
    (
        "M12_smem_exceeds_2688_v2",
        "__shared__ float s_warp[8];",
        "__shared__ float s_warp[8];\n    __shared__ float s_overflow[64];",
        "R3_SMEM_EXCEEDS_2688",
    ),
    (
        "M13_drop_dot8_asm_fence",
        'const float p0 = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);\n        asm volatile("" ::: "memory");\n        const float p1 = raw_fp16_dot8_decay(s1, dc, s_k + k_off1);',
        "const float p0 = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);\n        const float p1 = raw_fp16_dot8_decay(s1, dc, s_k + k_off1);",
        "R3_DOT8_OR_UPD8_ASM_FENCE_MISSING",
    ),
    (
        "M14_drop_upd8_asm_fence",
        's0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o0);\n        asm volatile("" ::: "memory");\n        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off1, s_q + k_off1, o1);',
        "s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o0);\n        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off1, s_q + k_off1, o1);",
        "R3_DOT8_OR_UPD8_ASM_FENCE_MISSING",
    ),
    (
        "M15_local_runtime_array_lmem",
        "float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;",
        "float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;\n                float u_arr[4]; u_arr[tid & 3] = 0.0f; (void)u_arr;",
        "R3_LOCAL_RUNTIME_ARRAY_LMEM",
    ),
    (
        "M16_divergent_sync_in_tid_lt_krows",
        "if (tid < kRowsPerCta) {\n            o_val = sm.s_out[tid];",
        "if (tid < kRowsPerCta) {\n            __syncthreads();\n            o_val = sm.s_out[tid];",
        "R3_DIVERGENT_SYNCTHREADS",
    ),
    (
        "M17_divergent_sync_in_g_branch",
        "if (g < 4) pt = (p0 + sm.s_red[local_r * 4 + g]) + p1;",
        "if (g < 4) { pt = (p0 + sm.s_red[local_r * 4 + g]) + p1; __syncthreads(); }",
        "R3_DIVERGENT_SYNCTHREADS",
    ),
    (
        "M18_drop_pred_o_war_barrier",
        "// Convergent WAR barrier before reusing sm.s_red\n        __syncthreads();\n        if (g >= 4) sm.s_red[local_r * 4 + (g - 4)] = o0;",
        "// Missing WAR barrier!\n        if (g >= 4) sm.s_red[local_r * 4 + (g - 4)] = o0;",
        "R3_PRED_O_WAR_BARRIER",
    ),
    (
        "M19_drop_cross_row_war_barrier",
        "if (t + 1 < n_rows) __syncthreads();",
        "// Dropped cross-row WAR barrier",
        "R3_CROSS_ROW_WAR_BARRIER",
    ),
    (
        "M20_wide_unroll_vgpr64_burst",
        "#pragma unroll 1\n                for (int j = 0; j < 4; ++j) {",
        "#pragma unroll\n                for (int j = 0; j < 4; ++j) {",
        "R3_VGPR64_LIVENESS_RISK",
    ),
    (
        "M21_reduce32_aligned_f4_vgpr_burst",
        "s_warp[tid] = (b0 + b2) + (b1 + b3);",
        "s_warp[tid] = herd::musa_reduce::reduce32_sum_aligned_f4(p);",
        "R3_VGPR64_LIVENESS_RISK",
    ),
    (
        "M22_gated_ss_out_contamination",
        "s_v[tid] = o_val * o_val;",
        "const float gv = o_val * dev_output_gate(0.5f, false); s_v[tid] = gv * gv;",
        "R3_UNGATED_SS_OUT_BROKEN",
    ),
)


# =============================================================================
# 8. Unit Test Suite
# =============================================================================


class WaveX3GdnSplitVZeroShflTest(unittest.TestCase):
    def _compile_and_run_extracted_kernel(self, src: str, label: str) -> None:
        no_comments = strip_comments(src)
        musa_src = eval_preprocessor(no_comments, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210})
        kfn = extract_function_with_prefix(musa_src, KERNEL_NAME)
        self.assertTrue(kfn, f"failed to extract `{KERNEL_NAME}` from {label}")

        # Replace MTGPU-only register-constraint inline asm (if any), keeping standard `"memory"` clobber intact
        kfn_host = re.sub(r'\basm\s+(?:__volatile__|volatile)\s*\([^;]*\+[Rr][^;]*\)\s*;', "((void)0);", kfn)
        cpp = LIVE_KERNEL_HARNESS_CPP.replace("@LIVE_KERNEL@", kfn_host)

        with tempfile.TemporaryDirectory(prefix="x3_gdn_splitv_live_") as td:
            src_p = Path(td) / "live_splitv_sim.cpp"
            bin_p = Path(td) / "live_splitv_sim"
            src_p.write_text(cpp, encoding="utf-8")
            comp = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unknown-pragmas",
                    f"-I{COMPAT_INC}",
                    str(src_p),
                    "-o",
                    str(bin_p),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"[R4_LIVE_COMPILE_OR_SHFL_FAIL] {label} `{KERNEL_NAME}` failed 0-shfl host C++20 compile:\n"
                f"{comp.stderr[:1600]}",
            )
            run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(
                run.returncode,
                0,
                f"[R4_LIVE_256T_512T_EXEC_FAIL] {label} failed 256T/512T execution:\n"
                f"stdout={run.stdout}\nstderr={run.stderr}",
            )
            self.assertIn("X3_GDN_SPLITV_LIVE_256T_512T_PASS", run.stdout)

    def test_r5_dual_style_clean_fixtures_zero_fp_and_22_mutants_killed(self) -> None:
        # Both heterogeneous valid fixtures MUST yield 0 static errors
        for label, fixture in (("STYLE_A_UNION_SCALAR", CLEAN_FIXTURE_STYLE_A), ("STYLE_B_SEPARATE_HEADER", CLEAN_FIXTURE_STYLE_B)):
            with self.subTest(clean_fixture=label):
                errs = audit_splitv_0shfl(fixture)
                self.assertEqual(errs, [], f"{label} triggered false positives: {errs}")
                # Also prove BOTH fixtures compile & pass 0-ULP on real 256T/512T host fiber runner!
                self._compile_and_run_extracted_kernel(fixture, label)

        # All 20 single-point scalpel mutants MUST be killed by their exact expected Rule ID
        for mname, old, new, expected_rule in SCALPEL_MUTANTS:
            with self.subTest(mutant=mname):
                self.assertIn(old, CLEAN_FIXTURE_STYLE_A, f"mutant `{mname}` anchor missing in STYLE_A")
                mutated = CLEAN_FIXTURE_STYLE_A.replace(old, new, 1)
                errs = audit_splitv_0shfl(mutated)
                hit_rules = [rid for rid, _ in errs]
                self.assertIn(
                    expected_rule,
                    hit_rules,
                    f"mutant `{mname}` escaped rule `{expected_rule}`; got {errs}",
                )

    def test_r4a_standalone_256t_512t_guarded_smem_oracle_cct_and_7_faults(self) -> None:
        with tempfile.TemporaryDirectory(prefix="x3_gdn_splitv_oracle_") as td:
            src_p = Path(td) / "oracle.cpp"
            bin_p = Path(td) / "oracle"
            src_p.write_text(STANDALONE_ORACLE_CPP, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"standalone oracle compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(
                run.returncode,
                0,
                f"standalone 256T/512T guarded-SMEM oracle failed:\nstdout={run.stdout}\nstderr={run.stderr}",
            )
            self.assertIn("X3_GDN_SPLITV_GUARDED_ORACLE_PASS", run.stdout)

    def test_r1_r2_r3_live_repo_splitv_0shfl_sfu_vgpr64_contract_audit(self) -> None:
        gdn_src = GDN_HIP.read_text(encoding="utf-8")
        errs = audit_splitv_0shfl(gdn_src)
        self.assertEqual(
            errs,
            [],
            "Wave X3-B GDN Split-V 0-shfl/SFU/VGPR64 contract violations in live gdn_leap.hip:\n"
            + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs),
        )

    def test_r4b_live_repo_kernel_compiles_without_shfl_and_matches_256t_512t_oracle(self) -> None:
        self._compile_and_run_extracted_kernel(GDN_HIP.read_text(encoding="utf-8"), "live gdn_leap.hip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
