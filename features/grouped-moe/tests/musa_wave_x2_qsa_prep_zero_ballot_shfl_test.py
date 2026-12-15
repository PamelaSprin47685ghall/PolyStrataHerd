#!/usr/bin/env python3
"""Adversarial QA verification for Wave X2 (`imma_qsa_mixed_prep_rN_kernel` + `qsa_saw4_encode_convergent`):
Zero-Ballot, Zero-Shuffle, Zero-Atomic, Zero-SMEM-Growth contract on MTT S80 (mp_21).

Ordered requirement list (N = 5):
  R1 (0-Ballot, 0-Atomic, 0-DataRace, Preserve !isfinite Guards):
      Under MUSA (`__MUSA_BUILD__=1`, `__MUSA_ARCH__=210`, `__MUSACC__=1`),
      `imma_qsa_mixed_prep_rN_kernel`, `qsa_saw4_encode_convergent`, and all local /
      `herd_musa_no_shfl.cuh` helpers they invoke MUST contain ZERO `__ballot*`,
      `__all_sync`, `__any_sync`, and ZERO `atomic*`.
      Simultaneously, non-finite guards (`!isfinite(raw)`, `!isfinite(y)`, `!isfinite(hy)`
      including 64-step hot flush, and `0x7c00u` poison scale) MUST remain intact, and
      data-race same-address multi-lane writes (`if (...bad...) arr[sub] = 1`) are forbidden.
  R2 (0-Shuffle Closure + Complete 7-Stage SMEM WHT128):
      Zero `__shfl*` (and zero `imma_block_*_shfl`) anywhere in the transitive closure of
      `imma_qsa_mixed_prep_rN_kernel` and `qsa_saw4_encode_convergent` under MUSA so `llc`
      drops the 512 B implicit shuffle SMEM pool. Both ROLE 0 and ROLE 1 V-Half WHT128 MUST
      cover all 7 butterfly stages (`st in {1,2,4,8,16,32,64}`) in SMEM without shuffles.
  R3 (Explicit SMEM Budget <= 2,200 B + Convergence + Zero-LMEM RoPE Signature + Launch Bounds):
      `QsaPrepSmem` parsed static size <= 2,200 B (`sm` union <= 2,048 B, `QsaSawSmem` <= 2,048 B),
      and total kernel explicit `__shared__` <= 2,200 B (forbidding hidden extra `__shared__`
      arrays outside `QsaPrepSmem`). Every `__syncthreads()` in ROLE 1 V-Half, IDX, and
      `qsa_saw4_encode_convergent` MUST stay outside thread-divergent guards (`tid < 128`,
      `active`, `lane < ...`, `lane == ...`, etc.) and never follow a thread-divergent return.
      `qsa_rope_sincos` MUST retain `__device__ __forceinline__ float2` by-value signature and
      Wave X1 `pow_pos_int_fast` under `__MUSA_ARCH__`. Kernel retains `__launch_bounds__(256, 4)`.
  R4 (Host C++20 256-Thread Deterministic Barrier + Race-Checking Oracle):
      Table-driven Constrained Combinatorial Testing across Algorithm G axes verifies:
      - 0-ballot, 0-race 128-lane `any_bad_128_smem` (finite, ±qNaN, ±Inf at boundary lanes
        `{0,1,2,3,4,31,32,63,64,95,96,126,127}`, sub0/sub1 isolation, `half_only` tid>=128 NaN
        masking, 64-step hot flush poison scale/zero codes).
      - 0-shfl `reduce4_u32`, `block256_max`, `block256_sum_u32`, `norm_rope` SMEM-reuse
        restore flow, 7-stage `wht128_smem_inplace`, and full `qsa_saw4_encode_convergent`:
        strict 0-ULP bit-exact match vs reference `__shfl_xor` trees and 0 SMEM write races.
  R5 (Dual-Style Clean Fixtures + 16 Single-Fault Scalpel Mutants):
      Style A (`herd::musa_reduce::*` helpers) and Style B (inline SMEM reductions/butterflies)
      both produce ZERO false positives; all 16 targeted scalpel mutants are killed by exact
      rule IDs.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
NO_SHFL_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_no_shfl.cuh"

SMEM_TOTAL_LIMIT_B = 2200
SMEM_UNION_LIMIT_B = 2048

TYPE_SIZES: dict[str, tuple[int, int]] = {
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "char": (1, 1),
    "unsigned char": (1, 1),
    "bool": (1, 1),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "short": (2, 2),
    "unsigned short": (2, 2),
    "__half": (2, 2),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "float": (4, 4),
    "uint64_t": (8, 8),
    "int64_t": (8, 8),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "double": (8, 8),
    "size_t": (8, 8),
    "uintptr_t": (8, 8),
    "float2": (8, 8),
    "uint2": (8, 8),
    "float4": (16, 16),
    "uint4": (16, 16),
    "int4": (16, 16),
}

KNOWN_CONSTS: dict[str, int] = {
    "kSawGroupDim": 128,
    "kIdxDim": 128,
    "kQsaPrepKqCtas": 18,
    "kQsaPrepRestCtas": 68,
}


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def eval_pp_expr(expr: str, macros: dict[str, int]) -> bool | None:
    expr = expr.strip()
    expr = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)", lambda m: "1" if m.group(1) in macros else "0", expr)
    expr = re.sub(r"\bdefined\s+(\w+)\b", lambda m: "1" if m.group(1) in macros else "0", expr)

    def repl_ident(m: re.Match[str]) -> str:
        name = m.group(0)
        if name in ("and", "or", "not"):
            return name
        if name in macros:
            return str(macros[name])
        return "0"

    expr = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, expr)
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr)
    if re.search(r"[^0-9\s()+\-*/%<>=!andort]", expr):
        return None
    try:
        return bool(eval(expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, macros: dict[str, int]) -> str:
    out: list[str] = []
    # stack entries: (parent_active, branch_active, any_branch_taken)
    stack: list[tuple[bool, bool, bool]] = []

    def cur_active() -> bool:
        return all(b for _, b, _ in stack)

    for line in src.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#ifdef "):
            parent = cur_active()
            name = s.split()[1]
            cond = name in macros
            stack.append((parent, parent and cond, cond))
            out.append("\n")
            continue
        if s.startswith("#ifndef "):
            parent = cur_active()
            name = s.split()[1]
            cond = name not in macros
            stack.append((parent, parent and cond, cond))
            out.append("\n")
            continue
        if s.startswith("#if "):
            parent = cur_active()
            cond = eval_pp_expr(s[4:], macros)
            eff = True if cond is None else cond
            stack.append((parent, parent and eff, eff))
            out.append("\n")
            continue
        if s.startswith("#elif "):
            if stack:
                parent, _, taken = stack[-1]
                cond = eval_pp_expr(s[6:], macros)
                eff = (not taken) and (True if cond is None else cond)
                stack[-1] = (parent, parent and eff, taken or eff)
            out.append("\n")
            continue
        if s.startswith("#else"):
            if stack:
                parent, _, taken = stack[-1]
                stack[-1] = (parent, parent and (not taken), True)
            out.append("\n")
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            out.append("\n")
            continue
        out.append(line if cur_active() else "\n")
    return "".join(out)


def extract_braced_from(src: str, start_idx: int) -> str:
    brace = src.find("{", start_idx)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start_idx : i + 1]
    return ""


def extract_function_def(src: str, name: str) -> str:
    pat = re.compile(
        rf"(?:^|\n)[^\n;{{}}]*\b{re.escape(name)}\s*(?:<[^;{{}}]*>)?\s*\([^;{{}}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{{",
        re.S,
    )
    for m in pat.finditer(src):
        # Back up to include preceding template/attribute lines on the declaration.
        line_start = src.rfind("\n", 0, m.start() + 1)
        prev_start = line_start
        for _ in range(4):
            cand = src.rfind("\n", 0, max(0, prev_start))
            chunk = src[cand + 1 : prev_start].strip() if cand >= 0 else src[:prev_start].strip()
            if chunk.startswith(("template", "__global__", "__device__", "__host__", "__forceinline__", "__launch_bounds__")):
                prev_start = cand if cand >= 0 else 0
            else:
                break
        return extract_braced_from(src, prev_start)
    return ""


def extract_struct_def(src: str, name: str) -> str:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", src)
    if not m:
        return ""
    return extract_braced_from(src, m.start())


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def parse_int_dim(expr: str, consts: dict[str, int]) -> int:
    s = expr.strip()
    for k, v in consts.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    if not re.fullmatch(r"[0-9\s+\-*/()]+", s):
        raise ValueError(f"Non-constant array dimension: {expr!r}")
    return int(eval(s, {"__builtins__": {}}, {}))


def sizeof_struct_or_union(body: str, is_union: bool, env: dict[str, tuple[int, int]], consts: dict[str, int]) -> tuple[int, int]:
    """Compute exact (size, align) of a C++ struct/union body supporting nested struct/union fields."""
    i = 0
    n = len(body)
    cur_size = 0
    max_align = 1

    def add_field(f_size: int, f_align: int) -> None:
        nonlocal cur_size, max_align
        max_align = max(max_align, f_align)
        if is_union:
            cur_size = max(cur_size, f_size)
        else:
            cur_size = align_up(cur_size, f_align) + f_size

    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_alignas = re.match(r"alignas\s*\(\s*([^)]+)\s*\)\s*", body[i:])
        forced_align = 1
        if m_alignas:
            forced_align = parse_int_dim(m_alignas.group(1), consts)
            i += m_alignas.end()
        if body[i:].startswith(("static_assert", "constexpr", "static ")):
            semi = body.find(";", i)
            i = (semi + 1) if semi >= 0 else n
            continue
        m_nested = re.match(r"(struct|union)\s*(?:[A-Za-z_]\w*)?\s*\{", body[i:])
        if m_nested:
            kind = m_nested.group(1)
            brace_open = i + m_nested.end() - 1
            depth = 0
            j = brace_open
            while j < n:
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = body[brace_open + 1 : j]
            f_sz, f_al = sizeof_struct_or_union(inner, kind == "union", env, consts)
            f_al = max(f_al, forced_align)
            semi = body.find(";", j + 1)
            tail = body[j + 1 : semi] if semi >= 0 else ""
            # Handle optional array dims on nested field name, e.g. `} foo[2];`
            count = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                count *= parse_int_dim(dm.group(1), consts)
            add_field(f_sz * count, f_al)
            i = (semi + 1) if semi >= 0 else n
            continue

        semi = body.find(";", i)
        stmt = body[i:semi].strip() if semi >= 0 else body[i:].strip()
        i = (semi + 1) if semi >= 0 else n
        if not stmt:
            continue
        # Match `<type> <decl1>, <decl2>`
        # Try longest known type prefix first
        matched_type = None
        for tname in sorted(env.keys(), key=len, reverse=True):
            m_t = re.match(rf"^(?:const\s+)?{re.escape(tname)}\b\s*(.*)$", stmt)
            if m_t:
                matched_type = (tname, m_t.group(1).strip())
                break
        if matched_type is None:
            raise ValueError(f"Unrecognized SMEM field declaration: {stmt!r}")
        tname, decls = matched_type
        base_sz, base_al = env[tname]
        base_al = max(base_al, forced_align)
        for decl in decls.split(","):
            decl = decl.strip()
            if not decl:
                continue
            count = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl):
                count *= parse_int_dim(dm.group(1), consts)
            add_field(base_sz * count, base_al)

    return align_up(cur_size, max_align), max_align


def compute_qsa_smem_bytes(src: str, kernel_body: str) -> tuple[dict[str, int], list[str]]:
    """Parse `QsaSawEncCompact`, `QsaSawSmem`, `QsaPrepSmem`, plus any extra `__shared__` in kernel."""
    errs: list[str] = []
    env = dict(TYPE_SIZES)
    consts = dict(KNOWN_CONSTS)
    for cm in re.finditer(r"constexpr\s+(?:int|unsigned|size_t)\s+(\w+)\s*=\s*([0-9]+)\s*;", src):
        consts[cm.group(1)] = int(cm.group(2))

    sizes: dict[str, int] = {}
    for sname in ("QsaSawEncCompact", "QsaSawSmem", "QsaPrepSmem"):
        sdef = extract_struct_def(src, sname)
        if not sdef:
            errs.append(f"missing struct {sname}")
            continue
        inner = sdef[sdef.find("{") + 1 : sdef.rfind("}")]
        try:
            sz, al = sizeof_struct_or_union(inner, False, env, consts)
            env[sname] = (sz, al)
            sizes[sname] = sz
        except ValueError as e:
            errs.append(f"failed parsing {sname}: {e}")

    # Also measure `sm` union specifically inside `QsaPrepSmem`
    prep_def = extract_struct_def(src, "QsaPrepSmem")
    if prep_def:
        m_sm = re.search(r"union\s*\{", prep_def)
        if m_sm:
            sm_block = extract_braced_from(prep_def, m_sm.start())
            if sm_block:
                sm_inner = sm_block[sm_block.find("{") + 1 : sm_block.rfind("}")]
                try:
                    sm_sz, _ = sizeof_struct_or_union(sm_inner, True, env, consts)
                    sizes["QsaPrepSmem::sm"] = sm_sz
                except ValueError as e:
                    errs.append(f"failed parsing QsaPrepSmem::sm: {e}")

    # Account for EVERY `__shared__` declaration inside `imma_qsa_mixed_prep_rN_kernel`
    total_kernel_smem = 0
    for m in re.finditer(r"(?:alignas\s*\([^)]+\)\s*)?__shared__\s+([^;]+);", kernel_body):
        decl = m.group(1).strip()
        if decl.startswith(("struct", "union")):
            # Re-extract full braced shared declaration from kernel_body
            blk = extract_braced_from(kernel_body, m.start())
            if blk:
                inner = blk[blk.find("{") + 1 : blk.rfind("}")]
                try:
                    sz, _ = sizeof_struct_or_union(inner, decl.startswith("union"), env, consts)
                    total_kernel_smem += sz
                except ValueError as e:
                    errs.append(f"failed parsing inline __shared__: {e}")
            continue
        try:
            sz, _ = sizeof_struct_or_union(decl + ";", False, env, consts)
            total_kernel_smem += sz
        except ValueError as e:
            errs.append(f"failed parsing kernel __shared__ `{decl}`: {e}")
    sizes["kernel_total_smem"] = total_kernel_smem
    return sizes, errs


def find_divergent_syncthreads(code: str) -> list[str]:
    """Track lexical brace stack and catch any `__syncthreads()` inside thread-divergent guards
    or after a thread-divergent early return within the same scope."""
    violations: list[str] = []
    divergent_cond_pat = re.compile(
        r"\b(?:tid|lane|sub|k4|r64|warp|active|is_bad|bad_flag|bad|hbad)\b"
    )
    # Uniform guards allowed around __syncthreads(): ROLE, R, USE_HOT, NBLK, blk, is_gate, target_pos, ri, i, pass, c, half_only
    tokens = list(
        re.finditer(
            r"__syncthreads\s*\(\s*\)|"
            r"\bif\s*(?:constexpr\s*)?\(|"
            r"\belse\s+if\s*\(|"
            r"\belse\b|"
            r"\breturn\b[^;]*;|"
            r"[{}]",
            code,
        )
    )
    # Stack entries: (is_divergent_branch, label, had_divergent_return_in_sibling)
    scope_stack: list[tuple[bool, str]] = []
    pending_branch: tuple[bool, str] | None = None
    divergent_return_depth: int | None = None

    def extract_paren_cond(text: str, open_paren_pos: int) -> tuple[str, int]:
        depth = 0
        for idx in range(open_paren_pos, len(text)):
            if text[idx] == "(":
                depth += 1
            elif text[idx] == ")":
                depth -= 1
                if depth == 0:
                    return text[open_paren_pos + 1 : idx], idx + 1
        return "", open_paren_pos + 1

    last_branch_was_div: list[bool] = [False]

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        t = tok.group(0)
        if t.startswith("if") or t.startswith("else if"):
            open_p = tok.end() - 1
            cond, after_p = extract_paren_cond(code, open_p)
            is_constexpr = "constexpr" in t
            is_div = (not is_constexpr) and bool(divergent_cond_pat.search(cond))
            # Check single-statement `if (cond) __syncthreads();` or `if (cond) return;`
            rest = code[after_p:].lstrip()
            if rest.startswith("{"):
                pending_branch = (is_div, f"if ({cond.strip()})")
                last_branch_was_div[-1] = is_div
            else:
                semi = rest.find(";")
                stmt = rest[:semi] if semi >= 0 else rest
                if is_div and "__syncthreads" in stmt:
                    violations.append(f"single-stmt divergent __syncthreads inside `if ({cond.strip()})`")
                if is_div and re.search(r"\breturn\b", stmt):
                    if divergent_return_depth is None:
                        divergent_return_depth = len(scope_stack)
                last_branch_was_div[-1] = is_div
        elif t == "else":
            rest = code[tok.end() :].lstrip()
            is_div = last_branch_was_div[-1]
            if rest.startswith("{"):
                pending_branch = (is_div, "else-of-divergent-if" if is_div else "else")
            else:
                semi = rest.find(";")
                stmt = rest[:semi] if semi >= 0 else rest
                if is_div and "__syncthreads" in stmt:
                    violations.append("single-stmt divergent __syncthreads inside `else` of divergent if")
        elif t == "{":
            if pending_branch is not None:
                scope_stack.append(pending_branch)
                pending_branch = None
            else:
                scope_stack.append((False, "block"))
            last_branch_was_div.append(False)
        elif t == "}":
            if scope_stack:
                if divergent_return_depth is not None and len(scope_stack) <= divergent_return_depth:
                    divergent_return_depth = None
                scope_stack.pop()
            if len(last_branch_was_div) > 1:
                last_branch_was_div.pop()
        elif t.startswith("return"):
            if any(is_d for is_d, _ in scope_stack):
                if divergent_return_depth is None:
                    # The enclosing non-divergent scope now has some threads returned
                    non_div_depth = len(scope_stack)
                    while non_div_depth > 0 and scope_stack[non_div_depth - 1][0]:
                        non_div_depth -= 1
                    divergent_return_depth = non_div_depth
        elif t.startswith("__syncthreads"):
            div_ancestors = [lbl for is_d, lbl in scope_stack if is_d]
            if div_ancestors:
                violations.append(f"__syncthreads() nested inside divergent guard(s): {div_ancestors}")
            elif divergent_return_depth is not None and len(scope_stack) >= divergent_return_depth:
                violations.append("__syncthreads() executed after a thread-divergent early return")
        idx += 1
    return violations


def collect_called_helpers(
    entry_bodies: list[str],
    repack_src: str,
    no_shfl_hdr_src: str | None,
) -> dict[str, str]:
    """Transitively collect definitions of local helpers and `herd::musa_reduce::*` helpers called."""
    found: dict[str, str] = {}
    queue = list(entry_bodies)
    seen_names: set[str] = set()
    builtins_ignore = {
        "if", "for", "while", "switch", "return", "sizeof", "alignof", "static_assert",
        "size_t", "int", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
        "float", "double", "static_cast", "reinterpret_cast", "const_cast", "make_float2",
        "__syncthreads", "__dp4a", "__half2float", "__ushort_as_half", "__half_as_ushort",
        "__float2half_rn", "__float2int_rn", "fabsf", "fmaxf", "fminf", "sqrtf", "rsqrtf",
        "isfinite", "sincosf", "powf", "min", "max", "asm",
    }

    while queue:
        body = queue.pop()
        for m in re.finditer(r"(?:herd::musa_reduce::)?([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(", body):
            name = m.group(1)
            if name in builtins_ignore or name in seen_names:
                continue
            seen_names.add(name)
            hdef = ""
            if no_shfl_hdr_src:
                hdef = extract_function_def(no_shfl_hdr_src, name)
            if not hdef:
                hdef = extract_function_def(repack_src, name)
            if hdef:
                found[name] = hdef
                queue.append(hdef)
    return found


def has_datarace_same_addr_bad_write(code: str) -> bool:
    """Detect forbidden multi-lane data-race writes such as `if (is_bad) rw.sw_bad[sub] = 1u;`
    or `if (!isfinite(x)) sw_bad[0] = 1;` where multiple lanes write the same SMEM slot without
    per-thread indexing or single-lane guard."""
    # Look for conditional write of constant 1 to a shared bad flag indexed only by sub/0/constant
    pat = re.compile(
        r"if\s*\([^)]*(?:is_bad|!isfinite|bad)[^)]*\)\s*(?:\{\s*)?"
        r"(?:[\w.->]*bad[\w.]*)\s*(?:\[\s*(?:sub|0|1)\s*\])?\s*=\s*(?:1u?|true)\s*;"
    )
    return bool(pat.search(code))


def audit_wave_x2_qsa_prep(
    repack_src: str,
    no_shfl_hdr_src: str | None = None,
) -> list[tuple[str, str]]:
    """Audit `imma_qsa_mixed_prep_rN_kernel` + `qsa_saw4_encode_convergent` + `qsa_rope_sincos`."""
    errs: list[tuple[str, str]] = []
    musa_macros = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210, "__MUSACC__": 1}

    src_m = strip_comments(preprocess_view(repack_src, musa_macros))
    hdr_m = strip_comments(preprocess_view(no_shfl_hdr_src, musa_macros)) if no_shfl_hdr_src else None

    kern = extract_function_def(src_m, "imma_qsa_mixed_prep_rN_kernel")
    enc = extract_function_def(src_m, "qsa_saw4_encode_convergent")
    rope = extract_function_def(src_m, "qsa_rope_sincos")

    if not kern:
        errs.append(("R0_KERNEL_MISSING", "imma_qsa_mixed_prep_rN_kernel not found in MUSA view"))
        return errs
    if not enc:
        errs.append(("R0_ENC_MISSING", "qsa_saw4_encode_convergent not found in MUSA view"))
        return errs

    helpers = collect_called_helpers([kern, enc], src_m, hdr_m)
    closure: dict[str, str] = {
        "imma_qsa_mixed_prep_rN_kernel": kern,
        "qsa_saw4_encode_convergent": enc,
        **helpers,
    }

    # --- R1: ZERO __ballot / __all_sync / __any_sync, ZERO atomics, ZERO data-race writes, KEEP !isfinite ---
    ballot_pat = re.compile(r"\b(?:__ballot_sync|__ballot|__all_sync|__any_sync)\b")
    atomic_pat = re.compile(r"\batomic(?:Add|Or|And|Xor|CAS|Exch|Max|Min|Inc|Dec)\b")
    for fname, body in closure.items():
        if ballot_pat.search(body):
            errs.append(("R1_BALLOT_FORBIDDEN", f"{fname} still uses __ballot/__all_sync/__any_sync under MUSA"))
        if atomic_pat.search(body):
            errs.append(("R1_ATOMIC_FORBIDDEN", f"{fname} uses forbidden global/shared atomic under MUSA"))
        if has_datarace_same_addr_bad_write(body):
            errs.append(("R1_DATARACE_BAD_WRITE", f"{fname} uses data-race multi-lane write to shared bad flag"))

    # Extract ROLE 0 K/Q epilogue block (note: an earlier `if constexpr (ROLE == 0)` selects mat/b64_0!)
    role0_sec = ""
    for m_role0 in re.finditer(r"\bif\s+constexpr\s*\(\s*ROLE\s*==\s*0\s*\)\s*\{", kern):
        cand = extract_braced_from(kern, m_role0.start())
        if "is_k" in cand or "k_codes" in cand or "qsa_saw4_encode_convergent" in cand:
            role0_sec = cand
            break
    m_vhalf = re.search(r"\bif\s*\(\s*blk\s*>=\s*64\s*&&\s*blk\s*<\s*68\s*\)\s*\{", kern)
    vhalf_sec = extract_braced_from(kern, m_vhalf.start()) if m_vhalf else ""
    m_idx = re.search(r"\bif\s*\(\s*blk\s*==\s*kQsaPrepRestCtas\s*\)\s*\{", kern)
    idx_sec = extract_braced_from(kern, m_idx.start()) if m_idx else ""

    for sec_name, sec in (("ROLE0_K", role0_sec), ("ROLE1_VHALF", vhalf_sec)):
        if not sec:
            errs.append(("R1_ISFINITE_GUARD_MISSING", f"cannot locate {sec_name} section"))
            continue
        if not re.search(r"!\s*isfinite\s*\(\s*raw\s*\)", sec) or not re.search(r"!\s*isfinite\s*\(\s*y\s*\)", sec):
            errs.append(("R1_ISFINITE_GUARD_MISSING", f"{sec_name} missing !isfinite(raw) or !isfinite(y) guard"))
        if not re.search(r"!\s*isfinite\s*\(\s*hy\s*\)", sec):
            errs.append(("R1_HOT_FLUSH_ISFINITE_MISSING", f"{sec_name} missing !isfinite(hy) guard in 64-step hot flush"))
        if "0x7c00" not in sec.lower():
            errs.append(("R1_ISFINITE_GUARD_MISSING", f"{sec_name} missing 0x7c00u poison scale on bad_flag"))
    if "0x7c00" not in enc.lower() or not re.search(r"bad_flag\s*!=\s*0", enc):
        errs.append(("R1_ISFINITE_GUARD_MISSING", "qsa_saw4_encode_convergent missing bad_flag != 0 / 0x7c00u guard"))

    # --- R2: ZERO __shfl* in entire transitive closure + complete 7-stage SMEM WHT128 ---
    shfl_pat = re.compile(r"\b__shfl\w*\b|\bimma_block_(?:max|sum_[uf])_\d+_shfl\b")
    for fname, body in closure.items():
        m = shfl_pat.search(body)
        if m:
            errs.append(("R2_SHFL_FORBIDDEN", f"{fname} still uses `{m.group(0)}` under MUSA"))

    # Verify both ROLE 0 and ROLE 1 V-Half perform full 7-stage SMEM WHT128 (stages 1,2,4,8,16,32,64)
    def has_complete_wht128_smem(sec: str) -> bool:
        full_loop_pat = re.compile(
            r"for\s*\([^;]*=\s*1\s*;[^;]*(?:<=\s*64|<\s*128)\s*;[^)]*(?:<<=\s*1|\*=\s*2)"
        )
        lo_loop_pat = re.compile(
            r"for\s*\([^;]*=\s*1\s*;[^;]*(?:<=\s*16|<\s*32)\s*;[^)]*(?:<<=\s*1|\*=\s*2)"
        )
        smem_xor_pat = re.compile(r"\[\s*(?:lane|tid)\s*\^\s*(?:st|h|step|off)\s*\]")

        # Either calls a verified 7-stage SMEM WHT helper (e.g., wht128_smem_inplace)
        for hname, hbody in helpers.items():
            if "wht" in hname.lower() and re.search(rf"\b{re.escape(hname)}\s*\(", sec):
                has_loop = bool(full_loop_pat.search(hbody) and smem_xor_pat.search(hbody))
                has_unrolled = all(re.search(rf"\^\s*{st}\b", hbody) for st in (1, 2, 4, 8, 16, 32, 64))
                if (has_loop or has_unrolled) and ("__syncthreads" in hbody) and not shfl_pat.search(hbody):
                    return True
        # Or inline SMEM loop/unrolled stages covering 1..64 without shuffles
        has_full_loop = bool(full_loop_pat.search(sec) and smem_xor_pat.search(sec))
        has_lo_loop_plus_hi = bool(
            lo_loop_pat.search(sec)
            and smem_xor_pat.search(sec)
            and re.search(r"\^\s*32\b", sec)
            and re.search(r"\^\s*64\b", sec)
        )
        has_all_7_explicit = all(re.search(rf"\^\s*{st}\b", sec) for st in (1, 2, 4, 8, 16, 32, 64))
        return has_full_loop or has_lo_loop_plus_hi or has_all_7_explicit

    for sec_name, sec in (("ROLE0_WHT", role0_sec), ("ROLE1_VHALF_WHT", vhalf_sec)):
        if sec and not has_complete_wht128_smem(sec):
            errs.append(("R2_WHT128_INCOMPLETE", f"{sec_name} missing complete 7-stage (1..64) SMEM WHT128 butterfly"))

    # --- R3: Explicit SMEM budget <= 2,200 B, convergence, RoPE signature, launch bounds ---
    smem_sizes, smem_parse_errs = compute_qsa_smem_bytes(src_m, kern)
    if smem_parse_errs:
        errs.append(("R3_SMEM_PARSE_ERROR", "; ".join(smem_parse_errs)))
    else:
        if smem_sizes.get("QsaPrepSmem::sm", 0) > SMEM_UNION_LIMIT_B:
            errs.append((
                "R3_SMEM_BUDGET_EXCEEDED",
                f"QsaPrepSmem::sm union = {smem_sizes['QsaPrepSmem::sm']} B > {SMEM_UNION_LIMIT_B} B",
            ))
        if smem_sizes.get("QsaSawSmem", 0) > SMEM_UNION_LIMIT_B:
            errs.append((
                "R3_SMEM_BUDGET_EXCEEDED",
                f"QsaSawSmem = {smem_sizes['QsaSawSmem']} B > {SMEM_UNION_LIMIT_B} B",
            ))
        if smem_sizes.get("QsaPrepSmem", 0) > SMEM_TOTAL_LIMIT_B:
            errs.append((
                "R3_SMEM_BUDGET_EXCEEDED",
                f"QsaPrepSmem = {smem_sizes['QsaPrepSmem']} B > {SMEM_TOTAL_LIMIT_B} B",
            ))
        if smem_sizes.get("kernel_total_smem", 0) > SMEM_TOTAL_LIMIT_B:
            errs.append((
                "R3_SMEM_BUDGET_EXCEEDED",
                f"total kernel explicit __shared__ = {smem_sizes['kernel_total_smem']} B > {SMEM_TOTAL_LIMIT_B} B",
            ))

    # Convergence: NO __syncthreads() inside divergent branches in V-Half, IDX, encode, or helpers
    for sec_name, sec in (
        ("ROLE1_VHALF", vhalf_sec),
        ("ROLE1_IDX", idx_sec),
        ("qsa_saw4_encode_convergent", enc),
    ):
        if sec:
            for v in find_divergent_syncthreads(sec):
                errs.append(("R3_DIVERGENT_SYNCTHREADS", f"{sec_name}: {v}"))
    for hname, hbody in helpers.items():
        for v in find_divergent_syncthreads(hbody):
            errs.append(("R3_DIVERGENT_SYNCTHREADS", f"helper {hname}: {v}"))

    # RoPE helper zero-LMEM by-value signature & Wave X1 fast math preservation
    if not rope:
        errs.append(("R3_ROPE_SIGNATURE_OR_SFU_BROKEN", "qsa_rope_sincos missing"))
    else:
        sig_head = rope[: rope.find("{")]
        if (
            "__forceinline__" not in sig_head
            or not re.search(r"\bfloat2\s+qsa_rope_sincos\s*\(", sig_head)
            or "__noinline__" in sig_head
            or "&" in sig_head
        ):
            errs.append(("R3_ROPE_SIGNATURE_OR_SFU_BROKEN", "qsa_rope_sincos broke __forceinline__ float2 by-value signature"))
        if "pow_pos_int_fast" not in rope or re.search(r"\bpowf\s*\(", rope):
            errs.append(("R3_ROPE_SIGNATURE_OR_SFU_BROKEN", "qsa_rope_sincos missing pow_pos_int_fast or reintroduced powf under MUSA"))

    # Launch bounds (256, 4)
    kern_head = kern[: kern.find("{")]
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kern_head):
        errs.append(("R3_LAUNCH_BOUNDS_MISSING", "imma_qsa_mixed_prep_rN_kernel missing __launch_bounds__(256, 4)"))

    return errs


# =============================================================================
# Dual-Style Clean Reference Fixtures (for R5 zero-false-positive & mutant tests)
# =============================================================================

CLEAN_NO_SHFL_HDR = r"""
#pragma once
namespace herd::musa_reduce {

__device__ __forceinline__ int any_bad_128_smem(
    bool is_bad, uint8_t* bad256, uint32_t* sw_bad8, int sub, int lane, int tid) {
    bad256[tid] = is_bad ? 1u : 0u;
    __syncthreads();
    if (lane < 4) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(bad256 + sub * 128) + lane * 8;
        uint32_t m = 0u;
        for (int k = 0; k < 8; ++k) m |= w[k];
        sw_bad8[sub * 4 + lane] = m;
    }
    __syncthreads();
    const uint32_t any_m = sw_bad8[sub * 4 + 0] | sw_bad8[sub * 4 + 1]
                         | sw_bad8[sub * 4 + 2] | sw_bad8[sub * 4 + 3];
    __syncthreads();
    return any_m != 0u ? 1 : 0;
}

__device__ __forceinline__ float block256_max_smem(float val, float* sm256, int tid) {
    sm256[tid] = val;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sm256[tid] = fmaxf(sm256[tid], sm256[tid + off]);
        __syncthreads();
    }
    return sm256[0];
}

template <typename T>
__device__ __forceinline__ T block256_sum_smem(T val, T* sm256, int tid) {
    sm256[tid] = val;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sm256[tid] += sm256[tid + off];
        __syncthreads();
    }
    return sm256[0];
}

__device__ __forceinline__ uint32_t reduce4_sum_u32_smem(uint32_t val, uint32_t* sm256, int tid) {
    sm256[tid] = val;
    __syncthreads();
    const int base = tid & ~3;
    const uint32_t out = (sm256[base] + sm256[base + 1]) + (sm256[base + 2] + sm256[base + 3]);
    __syncthreads();
    return out;
}

__device__ __forceinline__ float wht128_smem_inplace(float x, float* sv128, int lane, bool active) {
    for (int st = 1; st <= 64; st <<= 1) {
        if (active) sv128[lane] = x;
        __syncthreads();
        if (active) {
            const float peer = sv128[lane ^ st];
            x = (lane & st) ? (peer - x) : (x + peer);
        }
        __syncthreads();
    }
    return x;
}

} // namespace herd::musa_reduce
"""

CLEAN_FIXTURE_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"

__device__ __forceinline__ float2 qsa_rope_sincos(long long turn_pos, float theta_scale, int j) {
#if defined(__MUSA_ARCH__)
    const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
    const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
    float s, c;
    sincosf(theta, &s, &c);
    return make_float2(s, c);
}

struct QsaSawEncCompact {
    float r[2][4][4];
    uint16_t cand_bits[2][4];
    uint16_t s_scale_bits[2];
    uint8_t s_q[2][128];
};

struct QsaSawSmem {
    float sv[2][128];
    QsaSawEncCompact enc;
    uint8_t bad_lanes[2][128];
};

struct QsaPrepSmem {
    union {
        uint32_t sx[512];
        float f256[2][256];
        QsaSawSmem saw;
    } sm;
    union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        float sw_r[8];
        uint32_t sw_bad[8];
    } rw;
    float s_xsc[2];
    uint32_t s_xsu[2];
    long long s_pos[2];
    long long s_trn[2];
};

__device__ __forceinline__ void qsa_saw4_encode_convergent(
    bool half_only, float y, int bad_flag,
    uint8_t* codes_base, uint16_t* scales_base,
    int kvh, int fixed_vh, long long target_pos,
    int tid, QsaSawEncCompact& saw, float sv[2][128]) {
    const bool active = half_only ? (tid < 128) : true;
    const int sub = half_only ? 0 : (tid >> 7);
    const int lane = tid & 127;
    if (active && bad_flag != 0) y = 0.0f;
    sv[sub][lane] = active ? fabsf(y) : 0.0f;
    __syncthreads();
    if (active && lane < 4) {
        float m = 0.0f;
        for (int k = 0; k < 32; ++k) m = fmaxf(m, sv[sub][lane * 32 + k]);
        saw.r[sub][0][lane] = m;
    }
    __syncthreads();
    sv[sub][lane] = active ? (y * y) : 0.0f;
    __syncthreads();
    if (active && lane < 4) {
        float s = 0.0f;
        for (int k = 0; k < 32; ++k) s += sv[sub][lane * 32 + k];
        saw.r[sub][1][lane] = s;
    }
    __syncthreads();
    if (active) {
        if (bad_flag != 0) {
            if (lane == 0) *scales_base = 0x7c00u;
        }
    }
}

template <int R, bool USE_HOT, int ROLE, int NBLK>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    __shared__ QsaPrepSmem s;
    auto& sm = s.sm;
    auto& rw = s.rw;
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;
    const int blk = int(blockIdx.x);

    for (int ri = 0; ri < R; ++ri) {
        float am = 1.0f;
        const float row_amax = herd::musa_reduce::block256_max_smem(am, reinterpret_cast<float*>(sm.sx + 256), tid);
        uint32_t lsum = uint32_t(row_amax > 0.0f);
        const uint32_t su = herd::musa_reduce::block256_sum_smem<uint32_t>(lsum, sm.sx + 256, tid);
        sm.sx[ri * 256 + tid] = su;
        __syncthreads();
    }

    uint32_t a0_0 = 0u;
    int b64_0 = 0;
    if constexpr (ROLE == 0) {
        b64_0 = blk * 4;
    } else {
        b64_0 = blk;
    }
    a0_0 = herd::musa_reduce::reduce4_sum_u32_smem(a0_0 + uint32_t(b64_0), sm.sx, tid);

    if constexpr (ROLE == 0) {
        const bool is_k = (blk < 2);
        auto norm_rope = [&](int ri) {
            float xval = sm.f256[ri][tid];
            const float ss = herd::musa_reduce::block256_sum_smem<float>(xval * xval, sm.f256[ri], tid);
            sm.f256[ri][tid] = xval;
            __syncthreads();
            const float2 sc = qsa_rope_sincos(0, d.theta_scale, tid & 63);
            return xval * sc.y + ss;
        };
        const float raw = norm_rope(0);
        int bad = 0;
        if (is_k) bad |= herd::musa_reduce::any_bad_128_smem(!isfinite(raw), &sm.saw.bad_lanes[0][0], rw.sw_bad, sub, lane, tid);
        float x = (!is_k || isfinite(raw)) ? raw : 0.0f;
        x = herd::musa_reduce::wht128_smem_inplace(x, sm.saw.sv[sub], lane, true);
        const float y = x;
        if (blk < 2) {
            bad |= herd::musa_reduce::any_bad_128_smem(!isfinite(y), &sm.saw.bad_lanes[0][0], rw.sw_bad, sub, lane, tid);
            const uint16_t hbits = (bad != 0) ? uint16_t(0x7c00u) : uint16_t(0u);
            for (int i = 0; i < 64; ++i) {
                const float hy = float(hbits);
                int hbad = herd::musa_reduce::any_bad_128_smem(!isfinite(hy), &sm.saw.bad_lanes[0][0], rw.sw_bad, sub, lane, tid);
                qsa_saw4_encode_convergent(false, hy, hbad, d.k_codes, d.k_scales, 0, 0, i, tid, sm.saw.enc, sm.saw.sv);
                __syncthreads();
            }
        }
        return;
    }

    if constexpr (ROLE == 1) {
        if (blk >= 64 && blk < 68) {
            const float raw = (tid < 128) ? sm.f256[0][tid] : 0.0f;
            __syncthreads();
            int bad = herd::musa_reduce::any_bad_128_smem((tid < 128) && !isfinite(raw), &sm.saw.bad_lanes[0][0], rw.sw_bad, 0, lane, tid);
            float x = (tid < 128 && isfinite(raw)) ? raw : 0.0f;
            x = herd::musa_reduce::wht128_smem_inplace(x, sm.saw.sv[0], lane, tid < 128);
            const float y = (tid < 128) ? x : 0.0f;
            bad |= herd::musa_reduce::any_bad_128_smem((tid < 128) && !isfinite(y), &sm.saw.bad_lanes[0][0], rw.sw_bad, 0, lane, tid);
            uint16_t hbits = 0u;
            if (tid < 128) hbits = (bad != 0) ? uint16_t(0x7c00u) : uint16_t(0u);
            __syncthreads();
            for (int i = 0; i < 64; ++i) {
                float hy = 0.0f;
                if (tid < 128) hy = float(hbits);
                int hbad = herd::musa_reduce::any_bad_128_smem((tid < 128) && !isfinite(hy), &sm.saw.bad_lanes[0][0], rw.sw_bad, 0, lane, tid);
                qsa_saw4_encode_convergent(true, hy, hbad, d.v_codes, d.v_scales, 0, 0, i, tid, sm.saw.enc, sm.saw.sv);
                __syncthreads();
            }
            return;
        }
    }

    if constexpr (ROLE == 1) {
        if (blk == kQsaPrepRestCtas) {
            float m = (tid < 128) ? sm.f256[0][tid] : 0.0f;
            __syncthreads();
            sm.saw.sv[0][lane] = (tid < 128) ? (m * m) : 0.0f;
            __syncthreads();
            if (tid < 4) {
                float ssum = 0.0f;
                for (int k = 0; k < 32; ++k) ssum += sm.saw.sv[0][tid * 32 + k];
                rw.sw_r[tid] = ssum;
            }
            __syncthreads();
        }
    }
}
#endif
"""

CLEAN_FIXTURE_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"

__device__ __forceinline__ float2 qsa_rope_sincos(long long turn_pos, float theta_scale, int j) {
#if defined(__MUSA_ARCH__)
    const float theta = float(turn_pos) * herd::musa_math::pow_pos_int_fast(theta_scale, j);
#else
    const float theta = float(turn_pos) * powf(theta_scale, float(j));
#endif
    float s, c;
    sincosf(theta, &s, &c);
    return make_float2(s, c);
}

struct QsaSawEncCompact {
    float r[2][4][4];
    uint16_t cand_bits[2][4];
    uint16_t s_scale_bits[2];
    uint8_t s_q[2][128];
};

struct QsaSawSmem {
    float sv[2][128];
    QsaSawEncCompact enc;
    uint8_t bad_lanes[2][128];
};

struct QsaPrepSmem {
    union {
        uint32_t sx[512];
        float f256[2][256];
        QsaSawSmem saw;
    } sm;
    union {
        float s_wmax[8];
        uint32_t s_wsum[8];
        float sw_r[8];
        uint32_t sw_bad[8];
    } rw;
    float s_xsc[2];
    uint32_t s_xsu[2];
    long long s_pos[2];
    long long s_trn[2];
};

__device__ __forceinline__ void qsa_saw4_encode_convergent(
    bool half_only, float y, int bad_flag,
    uint8_t* codes_base, uint16_t* scales_base,
    int kvh, int fixed_vh, long long target_pos,
    int tid, QsaSawEncCompact& saw, float sv[2][128]) {
    const bool active = half_only ? (tid < 128) : true;
    const int sub = half_only ? 0 : (tid >> 7);
    const int lane = tid & 127;
    if (active && bad_flag != 0) y = 0.0f;
    if (active) sv[sub][lane] = fabsf(y);
    __syncthreads();
    if (active && bad_flag != 0 && lane == 0) *scales_base = 0x7c00u;
}

template <int R, bool USE_HOT, int ROLE, int NBLK>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    __shared__ QsaPrepSmem s;
    auto& sm = s.sm;
    auto& rw = s.rw;
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    const int lane = tid & 127;
    const int blk = int(blockIdx.x);

    auto bad_128 = [&](bool is_bad, int sub_id, int lane_id, int& bad_flag) {
        sm.saw.bad_lanes[sub_id][lane_id] = is_bad ? 1u : 0u;
        __syncthreads();
        if (lane_id < 4) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(sm.saw.bad_lanes[sub_id]) + lane_id * 8;
            uint32_t m = 0u;
            for (int k = 0; k < 8; ++k) m |= w[k];
            rw.sw_bad[sub_id * 4 + lane_id] = m;
        }
        __syncthreads();
        if ((rw.sw_bad[sub_id * 4 + 0] | rw.sw_bad[sub_id * 4 + 1] |
             rw.sw_bad[sub_id * 4 + 2] | rw.sw_bad[sub_id * 4 + 3]) != 0u) bad_flag = 1;
        __syncthreads();
    };

    if constexpr (ROLE == 0) {
        const bool is_k = (blk < 2);
        const float2 sc = qsa_rope_sincos(0, d.theta_scale, tid & 63);
        const float raw = sc.x;
        int bad = 0;
        if (is_k) bad_128(!isfinite(raw), sub, lane, bad);
        float x = (!is_k || isfinite(raw)) ? raw : 0.0f;
        for (int st = 1; st <= 64; st <<= 1) {
            sm.saw.sv[sub][lane] = x;
            __syncthreads();
            const float peer = sm.saw.sv[sub][lane ^ st];
            x = (lane & st) ? (peer - x) : (x + peer);
            __syncthreads();
        }
        const float y = x;
        if (blk < 2) {
            bad_128(!isfinite(y), sub, lane, bad);
            const uint16_t hbits = (bad != 0) ? uint16_t(0x7c00u) : uint16_t(0u);
            for (int i = 0; i < 64; ++i) {
                const float hy = float(hbits);
                int hbad = 0;
                bad_128(!isfinite(hy), sub, lane, hbad);
                qsa_saw4_encode_convergent(false, hy, hbad, d.k_codes, d.k_scales, 0, 0, i, tid, sm.saw.enc, sm.saw.sv);
                __syncthreads();
            }
        }
        return;
    }

    if constexpr (ROLE == 1) {
        if (blk >= 64 && blk < 68) {
            const float raw = (tid < 128) ? sm.f256[0][tid] : 0.0f;
            __syncthreads();
            int bad = 0;
            bad_128((tid < 128) && !isfinite(raw), 0, lane, bad);
            float x = (tid < 128 && isfinite(raw)) ? raw : 0.0f;
            for (int st = 1; st <= 64; st <<= 1) {
                if (tid < 128) sm.saw.sv[0][tid] = x;
                __syncthreads();
                if (tid < 128) {
                    const float peer = sm.saw.sv[0][tid ^ st];
                    x = (tid & st) ? (peer - x) : (x + peer);
                }
                __syncthreads();
            }
            const float y = (tid < 128) ? x : 0.0f;
            bad_128((tid < 128) && !isfinite(y), 0, lane, bad);
            uint16_t hbits = 0u;
            if (tid < 128) hbits = (bad != 0) ? uint16_t(0x7c00u) : uint16_t(0u);
            __syncthreads();
            for (int i = 0; i < 64; ++i) {
                float hy = 0.0f;
                if (tid < 128) hy = float(hbits);
                int hbad = 0;
                bad_128((tid < 128) && !isfinite(hy), 0, lane, hbad);
                qsa_saw4_encode_convergent(true, hy, hbad, d.v_codes, d.v_scales, 0, 0, i, tid, sm.saw.enc, sm.saw.sv);
                __syncthreads();
            }
            return;
        }
    }

    if constexpr (ROLE == 1) {
        if (blk == kQsaPrepRestCtas) {
            __syncthreads();
        }
    }
}
#endif
"""


# =============================================================================
# Host C++20 256-Thread Deterministic Barrier + SMEM Write-Race Oracle (R4)
# =============================================================================

ORACLE_CPP = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// Strict SMEM byte-level write-race tracker across 256 deterministic fibers.
struct RaceGuard {
    std::vector<int> writers;
    explicit RaceGuard(size_t bytes) : writers(bytes, -1) {}
    void reset() { std::fill(writers.begin(), writers.end(), -1); }
    void write_bytes(int tid, size_t off, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            int& w = writers[off + i];
            if (w != -1 && w != tid) {
                std::fprintf(stderr, "SMEM WRITE DATA RACE at byte %zu: tid %d vs tid %d\n", off + i, w, tid);
                std::abort();
            }
            w = tid;
        }
    }
};

constexpr int8_t kSign1[128] = {
 -1,1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,
 -1,1,1,-1,1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,
 -1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,1,-1,
 -1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,-1,1,1
};
constexpr int8_t kSign2[128] = {
  1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,-1,-1,1,-1,1,1,1,
  1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,-1,-1,-1,1,-1
};

inline uint32_t fbits(float x) { return std::bit_cast<uint32_t>(x); }

// Minimal exact IEEE-754 binary16 round-to-nearest-even converter for host oracle.
uint16_t float_to_f16_rn(float f) {
    uint32_t x = fbits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) return uint16_t(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    if (exp > 15) return uint16_t(sign | 0x7c00u);
    if (exp < -24) return uint16_t(sign);
    if (exp < -14) {
        mant |= 0x800000u;
        int shift = -14 - exp + 13;
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return uint16_t(sign | q);
    }
    uint32_t h_exp = uint32_t(exp + 15) << 10;
    uint32_t rem = mant & 0x1FFFu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x400u) { q = 0; h_exp += 0x400u; }
    }
    return uint16_t(sign | h_exp | q);
}

float f16_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        float v = std::ldexp(float(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

int qsa_quantize_s4(float y, float step) {
    if (!(step > 0.0f) || !std::isfinite(y)) return 0;
    float qf = std::nearbyint(y / step);
    int q = int(qf);
    return std::max(-7, std::min(7, q));
}

// Reference 32-lane __shfl_xor tree + 8-warp reduction matching original imma_repack.hip
float ref_block256_max_shfl(const std::array<float, 256>& in) {
    std::array<float, 8> sw{};
    for (int w = 0; w < 8; ++w) {
        std::array<float, 32> v{};
        for (int l = 0; l < 32; ++l) v[l] = in[w * 32 + l];
        for (int off : {16, 8, 4, 2, 1}) {
            std::array<float, 32> nxt{};
            for (int l = 0; l < 32; ++l) nxt[l] = std::fmax(v[l], v[l ^ off]);
            v = nxt;
        }
        sw[w] = v[0];
    }
    return std::fmax(std::fmax(std::fmax(sw[0], sw[1]), std::fmax(sw[2], sw[3])),
                     std::fmax(std::fmax(sw[4], sw[5]), std::fmax(sw[6], sw[7])));
}

template <typename T>
T ref_block256_sum_shfl(const std::array<T, 256>& in) {
    std::array<T, 8> sw{};
    for (int w = 0; w < 8; ++w) {
        std::array<T, 32> v{};
        for (int l = 0; l < 32; ++l) v[l] = in[w * 32 + l];
        for (int off : {16, 8, 4, 2, 1}) {
            std::array<T, 32> nxt{};
            for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
            v = nxt;
        }
        sw[w] = v[0];
    }
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

// 0-shfl SMEM 32-lane tree + 8-warp merge (matches exact pairing order of ref_shfl -> 0-ULP!)
template <typename T, typename Op>
T smem_block256_reduce(const std::array<T, 256>& in, Op op, RaceGuard& rg) {
    alignas(16) std::array<T, 256> sm{};
    rg.reset();
    for (int tid = 0; tid < 256; ++tid) {
        rg.write_bytes(tid, size_t(tid) * sizeof(T), sizeof(T));
        sm[tid] = in[tid];
    }
    // Warp-local 32->1 tree matching off=16,8,4,2,1 pairing exactly
    for (int off : {16, 8, 4, 2, 1}) {
        rg.reset();
        for (int tid = 0; tid < 256; ++tid) {
            if ((tid & 31) < off) {
                rg.write_bytes(tid, size_t(tid) * sizeof(T), sizeof(T));
                sm[tid] = op(sm[tid], sm[tid + off]);
            }
        }
    }
    std::array<T, 8> sw{};
    for (int w = 0; w < 8; ++w) sw[w] = sm[w * 32];
    return op(op(op(sw[0], sw[1]), op(sw[2], sw[3])), op(op(sw[4], sw[5]), op(sw[6], sw[7])));
}

// 0-ballot, 0-race 128-lane any_bad_128_smem
std::array<int, 256> sim_any_bad_128_smem(
    const std::array<bool, 256>& is_bad_in, bool half_only, RaceGuard& rg) {
    alignas(16) uint8_t bad_lanes[2][128]{};
    uint32_t sw_bad[8]{};
    // Phase 1: per-thread 1-byte write
    rg.reset();
    for (int tid = 0; tid < 256; ++tid) {
        const int sub = tid >> 7;
        const int lane = tid & 127;
        const bool b = half_only ? ((tid < 128) && is_bad_in[tid]) : is_bad_in[tid];
        rg.write_bytes(tid, size_t(tid), 1);
        bad_lanes[sub][lane] = b ? 1u : 0u;
    }
    // Phase 2: lane < 4 reads 8 x uint32_t (32 bytes) and ORs into sw_bad[sub*4 + lane]
    rg.reset();
    for (int tid = 0; tid < 256; ++tid) {
        const int sub = half_only ? 0 : (tid >> 7);
        const int lane = tid & 127;
        const bool active = half_only ? (tid < 128) : true;
        if (active && lane < 4) {
            uint32_t w[8];
            std::memcpy(w, &bad_lanes[sub][lane * 32], 32);
            uint32_t m = 0u;
            for (int k = 0; k < 8; ++k) m |= w[k];
            rg.write_bytes(tid, 256u + size_t(sub * 4 + lane) * 4u, 4u);
            sw_bad[sub * 4 + lane] = m;
        }
    }
    // Phase 3: read-only broadcast
    std::array<int, 256> out{};
    for (int tid = 0; tid < 256; ++tid) {
        const int sub = half_only ? 0 : (tid >> 7);
        const uint32_t any_m = sw_bad[sub * 4 + 0] | sw_bad[sub * 4 + 1]
                             | sw_bad[sub * 4 + 2] | sw_bad[sub * 4 + 3];
        out[tid] = (any_m != 0u) ? 1 : 0;
    }
    return out;
}

void test_table1_any_bad_128() {
    struct Row {
        const char* name;
        bool half_only;
        int inject_tid; // -1 = none, -2 = all tid>=128
        float bad_val;
        int expect_sub0;
        int expect_sub1;
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float nnan = -std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    std::vector<Row> rows = {
        {"dual_all_finite", false, -1, 0.0f, 0, 0},
        {"half_all_finite", true,  -1, 0.0f, 0, 0},
        {"half_upper128_all_nan_masked", true, -2, qnan, 0, 0},
        {"half_upper128_all_inf_masked", true, -2, pinf, 0, 0},
    };
    const int boundary_lanes[] = {0, 1, 2, 3, 4, 31, 32, 63, 64, 95, 96, 126, 127};
    const float bad_vals[] = {qnan, nnan, pinf, ninf};
    for (int idx = 0; idx < 13; ++idx) {
        int ln = boundary_lanes[idx];
        float bv = bad_vals[idx % 4];
        rows.push_back({"dual_sub0_boundary", false, ln,       bv, 1, 0});
        rows.push_back({"dual_sub1_boundary", false, 128 + ln, bv, 0, 1});
        rows.push_back({"half_sub0_boundary", true,  ln,       bv, 1, 1}); // half_only broadcasts sub0 to all
    }

    RaceGuard rg(512);
    for (const auto& r : rows) {
        std::array<float, 256> vals{};
        for (int t = 0; t < 256; ++t) vals[t] = (t % 3 == 0) ? -0.0f : (t % 3 == 1 ? 1e-40f : 3.4e38f);
        if (r.inject_tid == -2) {
            for (int t = 128; t < 256; ++t) vals[t] = r.bad_val;
        } else if (r.inject_tid >= 0) {
            vals[r.inject_tid] = r.bad_val;
        }
        std::array<bool, 256> is_bad{};
        for (int t = 0; t < 256; ++t) is_bad[t] = !std::isfinite(vals[t]);
        auto res = sim_any_bad_128_smem(is_bad, r.half_only, rg);
        for (int t = 0; t < 128; ++t) {
            if (res[t] != r.expect_sub0) {
                std::fprintf(stderr, "FAIL Table1 %s (tid=%d, inject=%d): got %d exp %d\n",
                             r.name, t, r.inject_tid, res[t], r.expect_sub0);
                std::abort();
            }
        }
        for (int t = 128; t < 256; ++t) {
            if (res[t] != r.expect_sub1) {
                std::fprintf(stderr, "FAIL Table1 %s (tid=%d, inject=%d): got %d exp %d\n",
                             r.name, t, r.inject_tid, res[t], r.expect_sub1);
                std::abort();
            }
        }
    }
}

void test_table2_reduce4_and_block256() {
    RaceGuard rg(2048);
    // 1) reduce4_u32 across 64 groups including wrap-around near UINT32_MAX
    std::array<uint32_t, 256> u4_in{};
    for (int i = 0; i < 256; ++i) {
        if (i < 4) u4_in[i] = 0u;
        else if (i < 8) u4_in[i] = 0xFFFFFFFCu + uint32_t(i - 4);
        else u4_in[i] = uint32_t((i * 2654435761u) ^ (i << 7));
    }
    std::array<uint32_t, 256> ref4{};
    for (int g = 0; g < 64; ++g) {
        uint32_t a = u4_in[g * 4 + 0], b = u4_in[g * 4 + 1], c = u4_in[g * 4 + 2], d = u4_in[g * 4 + 3];
        // __shfl_xor(1) then __shfl_xor(2): (a+b)+(c+d)
        uint32_t s = (a + b) + (c + d);
        for (int k = 0; k < 4; ++k) ref4[g * 4 + k] = s;
    }
    std::array<uint32_t, 256> sm_u{};
    rg.reset();
    for (int tid = 0; tid < 256; ++tid) {
        rg.write_bytes(tid, size_t(tid) * 4u, 4u);
        sm_u[tid] = u4_in[tid];
    }
    for (int tid = 0; tid < 256; ++tid) {
        int base = tid & ~3;
        uint32_t got = (sm_u[base] + sm_u[base + 1]) + (sm_u[base + 2] + sm_u[base + 3]);
        if (got != ref4[tid]) {
            std::fprintf(stderr, "FAIL reduce4_u32 tid=%d got=%u ref=%u\n", tid, got, ref4[tid]);
            std::abort();
        }
    }

    // 2) block256_max / block256_sum_u32 / block256_sum_f32 + norm_rope SMEM-reuse restore
    for (int pat = 0; pat < 5; ++pat) {
        std::array<float, 256> fin{};
        std::array<uint32_t, 256> uin{};
        for (int i = 0; i < 256; ++i) {
            if (pat == 0) fin[i] = 0.0f;
            else if (pat == 1) fin[i] = (i == 193) ? 17.25f : 0.0f;
            else if (pat == 2) fin[i] = ((i & 1) ? 1.0f : -1.0f) * std::ldexp(float(i + 1), -20);
            else if (pat == 3) fin[i] = std::sin(float(i) * 0.37f) * 12.5f;
            else fin[i] = std::ldexp(1.0f, -140) * float((i % 7) + 1); // subnormal stress
            uin[i] = uint32_t(128u * 8u + (i * 19u + pat * 7u));
        }
        float ref_mx = ref_block256_max_shfl(fin);
        float got_mx = smem_block256_reduce(fin, [](float a, float b) { return std::fmax(a, b); }, rg);
        if (fbits(ref_mx) != fbits(got_mx)) {
            std::fprintf(stderr, "FAIL block256_max pat=%d got=0x%08x ref=0x%08x\n", pat, fbits(got_mx), fbits(ref_mx));
            std::abort();
        }
        uint32_t ref_su = ref_block256_sum_shfl(uin);
        uint32_t got_su = smem_block256_reduce(uin, [](uint32_t a, uint32_t b) { return a + b; }, rg);
        if (ref_su != got_su) {
            std::fprintf(stderr, "FAIL block256_sum_u32 pat=%d got=%u ref=%u\n", pat, got_su, ref_su);
            std::abort();
        }
        std::array<float, 256> sq{};
        for (int i = 0; i < 256; ++i) sq[i] = fin[i] * fin[i];
        float ref_ss = ref_block256_sum_shfl(sq);
        float got_ss = smem_block256_reduce(sq, [](float a, float b) { return a + b; }, rg);
        if (fbits(ref_ss) != fbits(got_ss)) {
            std::fprintf(stderr, "FAIL norm_rope ss pat=%d got=0x%08x ref=0x%08x\n", pat, fbits(got_ss), fbits(ref_ss));
            std::abort();
        }
    }
}

void test_table3_wht128_smem_inplace() {
    RaceGuard rg(1024);
    auto run_case = [&](const std::array<float, 256>& raw) {
        // Reference: 5-step xor + 2-step smem (exact original order)
        std::array<float, 256> ref{};
        for (int sub = 0; sub < 2; ++sub) {
            std::array<float, 128> x{};
            for (int l = 0; l < 128; ++l) x[l] = raw[sub * 128 + l] * float(kSign1[l]);
            for (int st : {1, 2, 4, 8, 16, 32, 64}) {
                std::array<float, 128> nxt{};
                for (int l = 0; l < 128; ++l) {
                    float peer = x[l ^ st];
                    nxt[l] = (l & st) ? (peer - x[l]) : (x[l] + peer);
                }
                x = nxt;
            }
            for (int l = 0; l < 128; ++l) ref[sub * 128 + l] = x[l] * (0.08838834764831845f * float(kSign2[l]));
        }

        // 0-shfl SMEM 7-stage in-place simulation with per-barrier race check
        std::array<std::array<float, 128>, 2> sv{};
        std::array<float, 256> x{};
        for (int tid = 0; tid < 256; ++tid) x[tid] = raw[tid] * float(kSign1[tid & 127]);
        for (int st = 1; st <= 64; st <<= 1) {
            rg.reset();
            for (int tid = 0; tid < 256; ++tid) {
                int sub = tid >> 7, lane = tid & 127;
                rg.write_bytes(tid, size_t(tid) * 4u, 4u);
                sv[sub][lane] = x[tid];
            }
            for (int tid = 0; tid < 256; ++tid) {
                int sub = tid >> 7, lane = tid & 127;
                float peer = sv[sub][lane ^ st];
                x[tid] = (lane & st) ? (peer - x[tid]) : (x[tid] + peer);
            }
        }
        for (int tid = 0; tid < 256; ++tid) {
            float got = x[tid] * (0.08838834764831845f * float(kSign2[tid & 127]));
            if (fbits(got) != fbits(ref[tid])) {
                std::fprintf(stderr, "FAIL WHT128 tid=%d got=0x%08x ref=0x%08x\n", tid, fbits(got), fbits(ref[tid]));
                std::abort();
            }
        }
        // Also cross-check against direct naive H128 matrix product (within FP32 rounding)
        for (int sub = 0; sub < 2; ++sub) {
            for (int r = 0; r < 128; ++r) {
                double acc = 0.0;
                for (int c = 0; c < 128; ++c) {
                    int parity = __builtin_popcount(unsigned(r & c)) & 1;
                    double sgn = parity ? -1.0 : 1.0;
                    acc += sgn * double(raw[sub * 128 + c]) * double(kSign1[c]);
                }
                double direct = acc * (0.08838834764831845 * double(kSign2[r]));
                if (std::abs(double(ref[sub * 128 + r]) - direct) > 1e-4 * (1.0 + std::abs(direct))) {
                    std::fprintf(stderr, "FAIL WHT128 direct H128 mismatch sub=%d r=%d\n", sub, r);
                    std::abort();
                }
            }
        }
    };

    // Impulses on boundary lanes + alternating + pseudo-random + distinct sub0/sub1
    for (int imp : {0, 1, 15, 16, 31, 32, 63, 64, 127}) {
        std::array<float, 256> raw{};
        raw[imp] = 3.5f;
        raw[128 + (127 - imp)] = -2.25f;
        run_case(raw);
    }
    std::array<float, 256> rnd{};
    for (int i = 0; i < 256; ++i) rnd[i] = std::cos(float(i) * 0.73f) * (i < 128 ? 4.0f : -0.125f);
    run_case(rnd);
}

void test_table4_saw4_encode_convergent_0ulp() {
    struct Case {
        bool half_only;
        int bad_flag;
        int pat; // 0=normal, 1=all_zero, 2=huge, 3=subnormal
    };
    const Case cases[] = {
        {false, 0, 0}, {true, 0, 0}, {false, 1, 0}, {true, 1, 0},
        {false, 0, 1}, {true, 0, 2}, {false, 0, 3},
    };
    RaceGuard rg(1024);
    for (const auto& cs : cases) {
        std::array<float, 256> y{};
        for (int t = 0; t < 256; ++t) {
            if (cs.pat == 0) y[t] = std::sin(float(t) * 0.41f + 0.2f) * (t < 128 ? 2.5f : 0.7f);
            else if (cs.pat == 1) y[t] = 0.0f;
            else if (cs.pat == 2) y[t] = (t == 17) ? 1.0e6f : ((t & 1) ? -0.5f : 0.5f);
            else y[t] = std::ldexp(float((t % 5) + 1), -25);
        }
        auto run_impl = [&](bool use_smem_tree) {
            std::array<uint16_t, 2> out_scale{0xFFFFu, 0xFFFFu};
            std::array<std::array<uint8_t, 64>, 2> out_codes{};
            int nsub = cs.half_only ? 1 : 2;
            for (int sub = 0; sub < nsub; ++sub) {
                std::array<float, 128> ys{};
                for (int l = 0; l < 128; ++l) ys[l] = (cs.bad_flag != 0) ? 0.0f : y[sub * 128 + l];
                float r_pk[4]{}, r_sq[4]{};
                if (!use_smem_tree) {
                    for (int w = 0; w < 4; ++w) {
                        std::array<float, 32> pk{}, sq{};
                        for (int l = 0; l < 32; ++l) { pk[l] = std::fabs(ys[w * 32 + l]); sq[l] = ys[w * 32 + l] * ys[w * 32 + l]; }
                        for (int off : {16, 8, 4, 2, 1}) {
                            std::array<float, 32> npk{}, nsq{};
                            for (int l = 0; l < 32; ++l) {
                                npk[l] = std::fmax(pk[l], pk[l ^ off]);
                                nsq[l] = sq[l] + sq[l ^ off];
                            }
                            pk = npk; sq = nsq;
                        }
                        r_pk[w] = pk[0]; r_sq[w] = sq[0];
                    }
                } else {
                    std::array<float, 128> sv{};
                    rg.reset();
                    for (int l = 0; l < 128; ++l) { rg.write_bytes(l, size_t(l) * 4u, 4u); sv[l] = std::fabs(ys[l]); }
                    for (int off : {16, 8, 4, 2, 1}) {
                        rg.reset();
                        for (int l = 0; l < 128; ++l) if ((l & 31) < off) {
                            rg.write_bytes(l, size_t(l) * 4u, 4u);
                            sv[l] = std::fmax(sv[l], sv[l + off]);
                        }
                    }
                    for (int w = 0; w < 4; ++w) r_pk[w] = sv[w * 32];
                    rg.reset();
                    for (int l = 0; l < 128; ++l) { rg.write_bytes(l, size_t(l) * 4u, 4u); sv[l] = ys[l] * ys[l]; }
                    for (int off : {16, 8, 4, 2, 1}) {
                        rg.reset();
                        for (int l = 0; l < 128; ++l) if ((l & 31) < off) {
                            rg.write_bytes(l, size_t(l) * 4u, 4u);
                            sv[l] = sv[l] + sv[l + off];
                        }
                    }
                    for (int w = 0; w < 4; ++w) r_sq[w] = sv[w * 32];
                }
                float peak = std::fmax(std::fmax(r_pk[0], r_pk[1]), std::fmax(r_pk[2], r_pk[3]));
                float rms = std::sqrt(((r_sq[0] + r_sq[1]) + (r_sq[2] + r_sq[3])) * (1.0f / 128.0f));
                uint16_t cand_bits[4];
                for (int c = 0; c < 4; ++c) {
                    if (peak != 0.0f) {
                        float cand = (c == 0) ? (peak * (1.0f / 7.0f))
                                   : (c == 1) ? (peak * (0.85f / 7.0f))
                                   : (c == 2) ? (peak * (0.72f / 7.0f))
                                              : (0.3356f * rms);
                        uint16_t bits = float_to_f16_rn(std::fmin(cand, 65504.0f));
                        if (!std::isfinite(cand) || bits >= 0x7c00u) bits = 0x7bffu;
                        else if (bits == 0u) bits = 0x0001u;
                        cand_bits[c] = bits;
                    } else {
                        cand_bits[c] = 0x3c00u;
                    }
                }
                float r_err[4][4]{};
                for (int c = 0; c < 4; ++c) {
                    float stored = f16_to_float(cand_bits[c]);
                    std::array<float, 128> ev{};
                    for (int l = 0; l < 128; ++l) {
                        int qi = qsa_quantize_s4(ys[l], stored);
                        float diff = ys[l] - float(qi) * stored;
                        ev[l] = diff * diff;
                    }
                    for (int off : {16, 8, 4, 2, 1}) {
                        for (int l = 0; l < 128; ++l) if ((l & 31) < off) ev[l] += ev[l + off];
                    }
                    for (int w = 0; w < 4; ++w) r_err[c][w] = ev[w * 32];
                }
                uint16_t best_bits = 0x3c00u;
                if (peak != 0.0f) {
                    best_bits = cand_bits[0];
                    float best_err = (r_err[0][0] + r_err[0][1]) + (r_err[0][2] + r_err[0][3]);
                    for (int c = 1; c < 4; ++c) {
                        float tot = (r_err[c][0] + r_err[c][1]) + (r_err[c][2] + r_err[c][3]);
                        if (tot < best_err) { best_err = tot; best_bits = cand_bits[c]; }
                    }
                }
                if (cs.bad_flag != 0) {
                    out_scale[sub] = 0x7c00u;
                    out_codes[sub].fill(0u);
                } else {
                    out_scale[sub] = best_bits;
                    float stored = f16_to_float(best_bits);
                    uint8_t sq[128];
                    for (int l = 0; l < 128; ++l) sq[l] = uint8_t(unsigned(qsa_quantize_s4(ys[l], stored)) & 0xFu);
                    for (int l = 0; l < 64; ++l) out_codes[sub][l] = uint8_t(sq[l * 2] | (sq[l * 2 + 1] << 4));
                }
            }
            return std::make_pair(out_scale, out_codes);
        };
        auto [sc_ref, cd_ref] = run_impl(false);
        auto [sc_got, cd_got] = run_impl(true);
        if (sc_ref != sc_got || cd_ref != cd_got) {
            std::fprintf(stderr, "FAIL Table4 saw4_encode half=%d bad=%d pat=%d\n", cs.half_only, cs.bad_flag, cs.pat);
            std::abort();
        }
        if (cs.bad_flag != 0) {
            if (sc_got[0] != 0x7c00u) { std::fprintf(stderr, "FAIL bad scale not 0x7c00\n"); std::abort(); }
            for (uint8_t b : cd_got[0]) if (b != 0u) { std::fprintf(stderr, "FAIL bad codes not zero\n"); std::abort(); }
        }
    }
}

} // namespace

int main() {
    test_table1_any_bad_128();
    test_table2_reduce4_and_block256();
    test_table3_wht128_smem_inplace();
    test_table4_saw4_encode_convergent_0ulp();
    std::puts("X2_QSA_PREP_0BALLOT_0SHFL_ORACLE_PASS");
    return 0;
}
"""


# =============================================================================
# Unit Test Suite
# =============================================================================

class TestWaveX2QsaPrepZeroBallotShfl(unittest.TestCase):
    def test_r5_dual_style_clean_fixtures_zero_false_positives(self) -> None:
        errs_a = audit_wave_x2_qsa_prep(CLEAN_FIXTURE_STYLE_A, CLEAN_NO_SHFL_HDR)
        self.assertEqual(errs_a, [], f"Style A clean fixture had false positives: {errs_a}")
        errs_b = audit_wave_x2_qsa_prep(CLEAN_FIXTURE_STYLE_B, None)
        self.assertEqual(errs_b, [], f"Style B clean fixture had false positives: {errs_b}")

    def test_r5_16_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        # Table-driven single-fault scalpel mutants: (mutant_id, target, old, new, expected_rule)
        # target: "A"=Style A kernel, "B"=Style B kernel, "H"=Style A header helper
        mutants: list[tuple[str, str, str, str, str]] = [
            (
                "M01_reintroduce_ballot_role0",
                "A",
                "if (is_k) bad |= herd::musa_reduce::any_bad_128_smem(!isfinite(raw), &sm.saw.bad_lanes[0][0], rw.sw_bad, sub, lane, tid);",
                "if (is_k) bad |= (__ballot_sync(0xffffffffu, !isfinite(raw)) != 0u);",
                "R1_BALLOT_FORBIDDEN",
            ),
            (
                "M02_reintroduce_ballot_vhalf",
                "B",
                "bad_128((tid < 128) && !isfinite(y), 0, lane, bad);",
                "if (__all_sync(0xffffffffu, (tid >= 128) || isfinite(y)) == 0) bad = 1;",
                "R1_BALLOT_FORBIDDEN",
            ),
            (
                "M03_use_atomic_or_for_bad",
                "B",
                "sm.saw.bad_lanes[sub_id][lane_id] = is_bad ? 1u : 0u;",
                "if (is_bad) atomicOr(&rw.sw_bad[sub_id], 1u);",
                "R1_ATOMIC_FORBIDDEN",
            ),
            (
                "M04_drop_isfinite_guard_vhalf",
                "A",
                "int bad = herd::musa_reduce::any_bad_128_smem((tid < 128) && !isfinite(raw), &sm.saw.bad_lanes[0][0], rw.sw_bad, 0, lane, tid);",
                "int bad = 0;",
                "R1_ISFINITE_GUARD_MISSING",
            ),
            (
                "M05_drop_hot_flush_isfinite_guard",
                "A",
                "int hbad = herd::musa_reduce::any_bad_128_smem(!isfinite(hy), &sm.saw.bad_lanes[0][0], rw.sw_bad, sub, lane, tid);",
                "int hbad = 0;",
                "R1_HOT_FLUSH_ISFINITE_MISSING",
            ),
            (
                "M06_datarace_same_addr_bad_write",
                "B",
                "sm.saw.bad_lanes[sub_id][lane_id] = is_bad ? 1u : 0u;",
                "if (is_bad) rw.sw_bad[sub] = 1u;",
                "R1_DATARACE_BAD_WRITE",
            ),
            (
                "M07_reintroduce_shfl_block_quant",
                "A",
                "const float row_amax = herd::musa_reduce::block256_max_smem(am, reinterpret_cast<float*>(sm.sx + 256), tid);",
                "const float row_amax = imma_block_max_256_shfl(am, rw.s_wmax);",
                "R2_SHFL_FORBIDDEN",
            ),
            (
                "M08_reintroduce_shfl4_xor",
                "A",
                "a0_0 = herd::musa_reduce::reduce4_sum_u32_smem(a0_0 + uint32_t(b64_0), sm.sx, tid);",
                "a0_0 += __shfl_xor_sync(0xffffffffu, a0_0, 1); a0_0 += __shfl_xor_sync(0xffffffffu, a0_0, 2);",
                "R2_SHFL_FORBIDDEN",
            ),
            (
                "M09_reintroduce_shfl_in_saw4_encode",
                "A",
                "sv[sub][lane] = active ? fabsf(y) : 0.0f;",
                "sv[sub][lane] = __shfl_xor_sync(0xffffffffu, fabsf(y), 16);",
                "R2_SHFL_FORBIDDEN",
            ),
            (
                "M10_wht_missing_stages_1_to_16",
                "B",
                "for (int st = 1; st <= 64; st <<= 1) {\n            sm.saw.sv[sub][lane] = x;",
                "for (int st = 32; st <= 64; st <<= 1) {\n            sm.saw.sv[sub][lane] = x;",
                "R2_WHT128_INCOMPLETE",
            ),
            (
                "M11_bloat_qsa_prep_smem_over_2200",
                "A",
                "    float s_xsc[2];",
                "    float s_extra_red[256];\n    float s_xsc[2];",
                "R3_SMEM_BUDGET_EXCEEDED",
            ),
            (
                "M12_hidden_extra_shared_array_in_kernel",
                "A",
                "    __shared__ QsaPrepSmem s;",
                "    __shared__ QsaPrepSmem s;\n    __shared__ float sneaky_red[128];",
                "R3_SMEM_BUDGET_EXCEEDED",
            ),
            (
                "M13_divergent_syncthreads_in_tid128",
                "B",
                "if (tid < 128) hbits = (bad != 0) ? uint16_t(0x7c00u) : uint16_t(0u);",
                "if (tid < 128) { hbits = (bad != 0) ? uint16_t(0x7c00u) : uint16_t(0u); __syncthreads(); }",
                "R3_DIVERGENT_SYNCTHREADS",
            ),
            (
                "M14_break_rope_sincos_signature_or_sfu",
                "A",
                "__device__ __forceinline__ float2 qsa_rope_sincos(long long turn_pos, float theta_scale, int j) {",
                "__device__ __noinline__ float2 qsa_rope_sincos(long long turn_pos, float theta_scale, int j) {",
                "R3_ROPE_SIGNATURE_OR_SFU_BROKEN",
            ),
            (
                "M15_drop_launch_bounds_256_4",
                "A",
                "__global__ void __launch_bounds__(256, 4)",
                "__global__ void __launch_bounds__(256, 2)",
                "R3_LAUNCH_BOUNDS_MISSING",
            ),
            (
                "M16_hide_shfl_inside_header_helper",
                "H",
                "const float peer = sv128[lane ^ st];",
                "const float peer = __shfl_xor_sync(0xffffffffu, x, st);",
                "R2_SHFL_FORBIDDEN",
            ),
        ]

        for mid, target, old, new, exp_rule in mutants:
            with self.subTest(mutant=mid):
                if target == "H":
                    self.assertIn(old, CLEAN_NO_SHFL_HDR, f"{mid}: anchor missing in CLEAN_NO_SHFL_HDR")
                    errs = audit_wave_x2_qsa_prep(CLEAN_FIXTURE_STYLE_A, CLEAN_NO_SHFL_HDR.replace(old, new, 1))
                else:
                    base = CLEAN_FIXTURE_STYLE_A if target == "A" else CLEAN_FIXTURE_STYLE_B
                    hdr = CLEAN_NO_SHFL_HDR if target == "A" else None
                    self.assertIn(old, base, f"{mid}: anchor missing in clean fixture {target}")
                    errs = audit_wave_x2_qsa_prep(base.replace(old, new, 1), hdr)
                rules = [r for r, _ in errs]
                self.assertIn(exp_rule, rules, f"{mid} was NOT killed by {exp_rule}; got {errs}")

    def test_r4_host_cpp20_256thread_deterministic_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cpp_path = Path(td) / "oracle.cpp"
            bin_path = Path(td) / "oracle"
            cpp_path.write_text(ORACLE_CPP, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"Oracle compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Oracle runtime failed:\n{run.stderr}\n{run.stdout}")
            self.assertIn("X2_QSA_PREP_0BALLOT_0SHFL_ORACLE_PASS", run.stdout)

    def test_r1_r2_r3_live_repo_imma_qsa_mixed_prep_contract(self) -> None:
        repack_src = REPACK_HIP.read_text(encoding="utf-8")
        hdr_src = NO_SHFL_HDR.read_text(encoding="utf-8") if NO_SHFL_HDR.is_file() else None
        errs = audit_wave_x2_qsa_prep(repack_src, hdr_src)
        self.assertEqual(
            errs,
            [],
            "Live repo imma_qsa_mixed_prep_rN_kernel failed Wave X2 0-ballot/0-shfl contract:\n"
            + "\n".join(f"  [{r}] {m}" for r, m in errs),
        )


if __name__ == "__main__":
    unittest.main()
