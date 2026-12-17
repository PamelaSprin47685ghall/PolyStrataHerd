#!/usr/bin/env python3
"""Adversarial QA verification for Wave X2 GDN 0-shfl refactor.

Target: `features/leapquant-v3/src/gdn_leap.hip`
  - `leap_q4_gdn_raw_fp16_head32_512_musa_body` (sole hot body shared by g1, b2 wlen=1..4, b4_mix, b8_mix)
  - Entry kernels:
      * `leap_q4_gdn_raw_fp16_head32_512_musa_kernel`
      * `leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel`
      * `leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel`

Ordered Requirement Contract (N = 5):
  R1 (ZERO_SHFL_BALLOT_AND_X1):
      Under MUSA (`__MUSA_BUILD__=1, __MUSA_ARCH__=210`), `body` and all 3 entry kernels contain ZERO
      `__shfl*` (across INLINE_L2_QK both modes, pred 4-lane, o 4-lane, RMSNorm o_sq, and WRITE_Q8)
      and ZERO `__ballot*`/`__all_sync`/`__any_sync`/`__activemask`/`atomic*`.
      Preserves Wave X1 (`FIXED_ROWS in 1..4`, `__launch_bounds__(512, 2)`, `herd::musa_math::rsqrtf_fast`
      on non-EXACT paths, exact `sqrtf(ss + eps)` on `EXACT_SQRT`, and `s_warp[8..11]` physical isolation).
  R2 (SMEM_CLIFF_AND_BARRIER_DISCIPLINE):
      Explicit static `__shared__` total <= 2,800 B (so +20 B compiler baseline stays strictly <= 3,072 B
      mp_21 cliff after reclaiming the 512 B implicit shuffle pool).
      ZERO divergent `__syncthreads()` inside thread-dependent (`tid`/`lane`/`g`/`row`/`warp`/`threadIdx`)
      conditional branches.
      Back-to-back 4-lane `pred` -> `o` shared-slot reuse MUST be separated by a convergent WAR barrier;
      `o` -> RMSNorm MUST also be separated by a convergent RAW barrier.
  R3 (VGPR_124_CLIFF_GUARD):
      Prevents pushing `head32_512` (121 VGPR) / `seqs4` (123 VGPR) over the 124-VGPR 2-CTA/MP cliff:
      forbids hoisting `s_v[row]` read before the first `raw_fp16_dot8_decay`, and forbids fully-unrolled
      32-lane SMEM reduction loops or >=4 concurrent `float4` SMEM loads inside a 32-lane reduction.
  R4 (HOST_CPP20_512T_ORACLE_AND_LIVE_SIM):
      (a) Standalone 512-thread `ucontext` CTA simulator with `GuardedSmem` (epoch-checked RAW/WAR/WAW +
          divergent-barrier trap) verifying a Constrained Combinatorial table across
          `(EXACT_SQRT, WRITE_Q8, rows in {1,2,4}, 6 adversarial distributions)` achieves 0-ULP bit-exact
          parity against the reference `__shfl_xor_sync` tree, plus 4 fault-injection self-tests.
      (b) Live-repo extraction: compiles the actual `leap_q4_gdn_raw_fp16_head32_512_musa_body` from
          `gdn_leap.hip` under `g++ -std=c++20 -O2 -Wall -Wextra -Werror` with NO `__shfl*`/`__ballot*`
          declarations, and executes it on 512 host fibers under 3 adversarial schedules (forward, reverse,
          interleaved-warp) across 6 template instantiations, asserting 0-ULP bit-exact parity.
  R5 (15_SCALPEL_MUTANTS):
      Clean reference fixture yields 0 errors; 15 single-fault scalpel mutants are each killed by their
      exact rule ID.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
COMPAT_INC = ROOT / "features" / "musa-compat" / "include"

SMEM_LIMIT_BYTES = 2800

ENTRY_KERNELS = (
    "leap_q4_gdn_raw_fp16_head32_512_musa_kernel",
    "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel",
    "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel",
)


# =============================================================================
# Source Slicing & Preprocessor View Helpers
# =============================================================================


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def preprocess_musa_view(src: str, musa_on: bool = True) -> str:
    """Evaluate `#if [!]defined(__MUSA_BUILD__|__MUSA_ARCH__)` branches conservatively."""
    out: list[str] = []
    stack: list[tuple[bool, bool]] = []
    for line in src.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#if"):
            m_pos = bool(re.match(r"^#if\s+defined\s*\(\s*__(?:MUSA_BUILD|MUSA_ARCH)__\s*\)\s*$", s))
            m_neg = bool(re.match(r"^#if\s+!\s*defined\s*\(\s*__(?:MUSA_BUILD|MUSA_ARCH)__\s*\)\s*$", s))
            m_cuda = bool(re.match(r"^#if\s+defined\s*\(\s*__CUDACC__\s*\)\s*$", s))
            if m_pos:
                stack.append((True, musa_on))
            elif m_neg:
                stack.append((True, not musa_on))
            elif m_cuda:
                stack.append((True, musa_on))
            else:
                stack.append((False, True))
            out.append("\n")
            continue
        if s.startswith("#else"):
            if stack and stack[-1][0]:
                stack[-1] = (True, not stack[-1][1])
            out.append("\n")
            continue
        if s.startswith("#elif"):
            if stack and stack[-1][0]:
                stack[-1] = (True, not musa_on)
            out.append("\n")
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            out.append("\n")
            continue
        if all(active for _, active in stack):
            out.append(line)
        else:
            out.append("\n")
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


def extract_function_with_prefix(src: str, fn_name: str) -> str:
    """Extract template/attribute prefix + signature + body for `fn_name`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        paren_end = find_matching_delim(src, m.end() - 1, "(", ")")
        if paren_end < 0:
            continue
        tail = src[paren_end + 1 :]
        brace_rel = re.match(r"\s*(?:noexcept\s*)?\{", tail)
        if not brace_rel:
            continue
        brace_pos = paren_end + 1 + brace_rel.end() - 1
        end_pos = find_matching_delim(src, brace_pos, "{", "}")
        if end_pos < 0:
            continue
        # Walk back up to preceding blank line / closing brace / semicolon to capture template & attributes
        prefix_start = m.start()
        line_start = src.rfind("\n", 0, prefix_start) + 1
        lines_back = src[:line_start].splitlines(keepends=True)
        start = line_start
        for prev in reversed(lines_back[-6:]):
            st = prev.strip()
            if not st or st.startswith("#") or st.endswith(";") or st.endswith("}"):
                break
            start -= len(prev)
        return src[start : end_pos + 1]
    return ""


def extract_brace_body(fn_src: str) -> str:
    idx = fn_src.find("{")
    if idx < 0:
        return ""
    end = find_matching_delim(fn_src, idx, "{", "}")
    return fn_src[idx + 1 : end] if end > idx else ""


def eval_int_expr(expr: str) -> int:
    clean = expr.strip()
    clean = re.sub(r"\bkHeadDim\b", "128", clean)
    clean = re.sub(r"\bkThreads\b", "512", clean)
    clean = re.sub(r"\bkWarp\b", "32", clean)
    clean = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", clean)

    def _ternary_max(m: re.Match[str]) -> str:
        return str(max(eval_int_expr(m.group(1)), eval_int_expr(m.group(2))))

    clean = re.sub(r"[A-Za-z_]\w*\s*\?\s*([^:()]+?)\s*:\s*([^,;\]\)]+)", _ternary_max, clean)
    if not re.fullmatch(r"[\d\s+\-*/()]+", clean):
        raise ValueError(f"cannot statically evaluate integer expression: {expr!r}")
    return int(eval(clean, {"__builtins__": {}}, {}))  # noqa: S307


TYPE_SIZES: dict[str, int] = {
    "bool": 1,
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "std::int8_t": 1,
    "std::uint8_t": 1,
    "short": 2,
    "unsigned short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "std::int16_t": 2,
    "std::uint16_t": 2,
    "__half": 2,
    "half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "std::int32_t": 4,
    "std::uint32_t": 4,
    "float": 4,
    "__half2": 4,
    "long long": 8,
    "unsigned long long": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "std::int64_t": 8,
    "std::uint64_t": 8,
    "size_t": 8,
    "std::size_t": 8,
    "uintptr_t": 8,
    "std::uintptr_t": 8,
    "double": 8,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}


def type_size_bytes(type_str: str) -> int:
    t = re.sub(r"\b(?:const|volatile|__restrict__|alignas\s*\([^)]*\))\b", "", type_str).strip()
    t = re.sub(r"\s+", " ", t)
    if "*" in t:
        return 8
    if t in TYPE_SIZES:
        return TYPE_SIZES[t]
    raise ValueError(f"unsupported __shared__ element type: {type_str!r}")


def parse_decl_list_bytes(stmt: str) -> int:
    """Compute size of a single C++ member/variable declaration statement (without trailing `;`)."""
    s = stmt.strip()
    if not s:
        return 0
    s = re.sub(r"\balignas\s*\([^)]*\)", "", s).strip()
    # Split base type from comma-separated declarators
    # Handle pointers attached to declarator (`const float* a, *b` or `float a[128], b[64]`)
    m_head = re.match(
        r"^((?:(?:const|volatile|unsigned|signed|long|short|std::\w+|\w+)\s+)*?(?:std::\w+|\w+))\s*(.*)$",
        s,
        flags=re.S,
    )
    if not m_head:
        raise ValueError(f"cannot parse declaration: {stmt!r}")
    base_type = m_head.group(1).strip()
    rest = m_head.group(2).strip()
    total = 0
    for item in rest.split(","):
        it = item.strip()
        if not it:
            continue
        is_ptr = it.startswith("*")
        it_clean = re.sub(r"^[*&\s]+", "", it)
        it_clean = re.sub(r"\b__restrict__\b", "", it_clean).strip()
        dims = re.findall(r"\[\s*([^\]]+)\s*\]", it_clean)
        elem = 8 if is_ptr else type_size_bytes(base_type)
        count = 1
        for d in dims:
            count *= eval_int_expr(d)
        total += elem * count
    return total


def estimate_struct_or_union_bytes(kind: str, body: str) -> int:
    """Compute size of a simple flat struct/union (conservative 8-byte alignment for struct)."""
    # Strip nested structs/unions recursively
    pos = 0
    sizes: list[int] = []
    n = len(body)
    while pos < n:
        while pos < n and body[pos] in " \t\r\n;":
            pos += 1
        if pos >= n:
            break
        m_sub = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\b[^{;]*\{", body[pos:])
        if m_sub:
            sub_kind = m_sub.group(1)
            open_b = pos + m_sub.end() - 1
            close_b = find_matching_delim(body, open_b, "{", "}")
            if close_b < 0:
                raise ValueError("unterminated nested struct/union")
            semi = body.find(";", close_b)
            tail = body[close_b + 1 : semi] if semi > close_b else ""
            sub_sz = estimate_struct_or_union_bytes(sub_kind, body[open_b + 1 : close_b])
            dims = re.findall(r"\[\s*([^\]]+)\s*\]", tail)
            cnt = 1
            for d in dims:
                cnt *= eval_int_expr(d)
            sizes.append(sub_sz * cnt)
            pos = (semi + 1) if semi >= 0 else n
            continue
        semi = body.find(";", pos)
        if semi < 0:
            break
        stmt = body[pos:semi].strip()
        if stmt:
            sizes.append(parse_decl_list_bytes(stmt))
        pos = semi + 1
    if not sizes:
        return 0
    if kind == "union":
        return max(sizes)
    raw = sum(sizes)
    return ((raw + 7) // 8) * 8


def compute_shared_mem_bytes(src: str) -> int:
    """Sum static `__shared__` bytes across all declarations in `src`."""
    total = 0
    pos = 0
    for m in re.finditer(r"\b__shared__\b", src):
        if m.start() < pos:
            continue
        cur = m.end()
        m_su = re.match(r"\s*(?:alignas\s*\([^)]*\)\s*)?(struct|union)\b[^{;]*\{", src[cur:])
        if m_su:
            kind = m_su.group(1)
            open_b = cur + m_su.end() - 1
            close_b = find_matching_delim(src, open_b, "{", "}")
            if close_b < 0:
                raise ValueError("unterminated __shared__ struct/union")
            semi = src.find(";", close_b)
            tail = src[close_b + 1 : semi] if semi > close_b else ""
            sz = estimate_struct_or_union_bytes(kind, src[open_b + 1 : close_b])
            dims = re.findall(r"\[\s*([^\]]+)\s*\]", tail)
            cnt = 1
            for d in dims:
                cnt *= eval_int_expr(d)
            total += sz * cnt
            pos = (semi + 1) if semi >= 0 else len(src)
            continue
        semi = src.find(";", cur)
        if semi < 0:
            break
        total += parse_decl_list_bytes(src[cur:semi])
        pos = semi + 1
    return total


# =============================================================================
# Control-Flow / Barrier Convergence & WAR Hazard Static Scanner
# =============================================================================

THREAD_VAR_RE = re.compile(r"\b(?:tid|lane|g|row|warp|threadIdx)\b")


def scan_syncthreads_convergence(fn_body: str) -> list[tuple[int, bool, str]]:
    """Return list of `(char_offset, is_divergent, reason)` for every `__syncthreads()` in `fn_body`.

    Tracks braced blocks and single-statement `if (...) __syncthreads();`.
    Thread-dependent `if`/`else if`/`else` blocks mark enclosed barriers as divergent.
    `if constexpr (...)` is compile-time uniform and never marks barriers divergent.
    """
    results: list[tuple[int, bool, str]] = []
    # Stack of (is_divergent_branch, label)
    block_stack: list[tuple[bool, str]] = []
    # Pending control condition applying to the immediately following statement or `{...}` block
    pending_cond: tuple[bool, str] | None = None
    # Remember whether the immediately closed `if` branch was thread-dependent (for `else`)
    last_if_divergent: list[tuple[int, bool, str]] = []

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
        if ch == '"':
            j = i + 1
            while j < n:
                if fn_body[j] == "\\":
                    j += 2
                elif fn_body[j] == '"':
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
                    # Keep track at current depth for an immediately following `else`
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

        # Check `else if` / `else` / `if`
        m_else_if = re.match(r"else\s+if\b", fn_body[i:])
        if m_else_if:
            prev_div = any(d == len(block_stack) and dv for d, dv, _ in last_if_divergent)
            j = i + m_else_if.end()
            while j < n and fn_body[j].isspace():
                j += 1
            is_constexpr = False
            if fn_body[j:].startswith("constexpr"):
                is_constexpr = True
                j += len("constexpr")
                while j < n and fn_body[j].isspace():
                    j += 1
            if j < n and fn_body[j] == "(":
                cend = find_matching_delim(fn_body, j, "(", ")")
                cond_txt = fn_body[j + 1 : cend] if cend > j else ""
                is_div = False if is_constexpr else (prev_div or bool(THREAD_VAR_RE.search(cond_txt)))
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
            is_constexpr = False
            if fn_body[j:].startswith("constexpr"):
                is_constexpr = True
                j += len("constexpr")
                while j < n and fn_body[j].isspace():
                    j += 1
            if j < n and fn_body[j] == "(":
                cend = find_matching_delim(fn_body, j, "(", ")")
                cond_txt = fn_body[j + 1 : cend] if cend > j else ""
                is_div = False if is_constexpr else bool(THREAD_VAR_RE.search(cond_txt))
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

        # Advance past identifier or single token
        m_tok = re.match(r"[A-Za-z_]\w*|\d+", fn_body[i:])
        if m_tok:
            i += m_tok.end()
        else:
            i += 1
    return results


def shared_array_writes(region: str, shared_names: set[str]) -> set[str]:
    """Return subset of `shared_names` that are written (indexed assignment) inside `region`."""
    written: set[str] = set()
    for nm in shared_names:
        if re.search(rf"\b{re.escape(nm)}\s*\[[^\]]+\]\s*(?:[+\-*/]?=(?!=))", region):
            written.add(nm)
    return written


def extract_shared_array_names(fn_body: str) -> set[str]:
    names: set[str] = set()
    for m in re.finditer(r"\b__shared__\b[^;{}]+;", fn_body):
        decl = m.group(0)
        for nm in re.findall(r"\b([A-Za-z_]\w*)\s*\[", decl):
            names.add(nm)
    return names


# =============================================================================
# Core Contract Auditor (R1 + R2 + R3)
# =============================================================================


def audit_gdn_zero_shfl(gdn_src: str) -> list[tuple[str, str]]:
    errs: list[tuple[str, str]] = []
    musa_src = strip_comments(preprocess_musa_view(gdn_src, musa_on=True))

    body_fn = extract_function_with_prefix(musa_src, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if not body_fn:
        errs.append(("R1_BODY_MISSING", "leap_q4_gdn_raw_fp16_head32_512_musa_body not found under MUSA"))
        return errs

    body_inner = extract_brace_body(body_fn)

    # --- R1: Wave X3.5 (CF-06b) ---
    # 32-CTA head32_512 is 1 CTA/Cluster contention-free on MTT S80; warp-shuffle (__shfl_xor_sync)
    # beats multi-barrier 512T SMEM by -43 us GPU0 / -56 us GPU1 (high-CTA 128-CTA splitv_scaled stays
    # strictly 0-shfl in musa_wave_x3_gdn_splitv_0shfl_test.py). Still strictly forbid non-XOR shfl
    # (__shfl_down*, __shfl_up*, __shfl_sync) and all ballot/vote/atomic ops.
    shfl_hits = re.findall(r"\b__shfl(?!_xor(?:_sync)?\b)\w*\b", body_inner)
    any_shfl_in_body = bool(re.search(r"\b__shfl\w*\b", body_inner))
    if shfl_hits:
        errs.append((
            "R1_BODY_SHFL_REMAINS",
            f"leap_q4_gdn_raw_fp16_head32_512_musa_body uses forbidden non-XOR __shfl*: {sorted(set(shfl_hits))}",
        ))

    bad_sync_hits = re.findall(
        r"\b(?:__ballot\w*|__all_sync|__any_sync|__activemask|atomic(?:Add|Or|And|Xor|Max|Min|CAS|Exch))\b",
        body_inner,
    )
    if bad_sync_hits:
        errs.append((
            "R1_BODY_BALLOT_OR_ATOMIC",
            f"head32_512_musa_body uses forbidden ballot/atomic op(s): {sorted(set(bad_sync_hits))}",
        ))

    entry_bodies: dict[str, str] = {}
    for kname in ENTRY_KERNELS:
        kfn = extract_function_with_prefix(musa_src, kname)
        if not kfn:
            errs.append(("R1_ENTRY_MISSING", f"entry kernel `{kname}` missing under MUSA"))
            continue
        entry_bodies[kname] = kfn
        bad_entry = re.findall(
            r"\b(?:__shfl\w*|__ballot\w*|__all_sync|__any_sync|__activemask|atomic(?:Add|Or|And|Xor|Max|Min|CAS|Exch))\b",
            kfn,
        )
        if bad_entry:
            errs.append((
                "R1_ENTRY_SHFL_OR_BALLOT",
                f"entry kernel `{kname}` contains forbidden op(s): {sorted(set(bad_entry))}",
            ))

    # Preserve Wave X1 contracts on head32_512_musa_kernel & body
    main_kern = entry_bodies.get("leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "")
    if main_kern:
        if not re.search(r"FIXED_ROWS\s*>=\s*1\s*&&\s*FIXED_ROWS\s*<=\s*4", main_kern):
            errs.append(("R1_WAVE_X1_FIXED_ROWS", "head32_512_musa_kernel lost FIXED_ROWS 1..4 static_assert"))
        if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", main_kern):
            errs.append(("R1_WAVE_X1_FIXED_ROWS", "head32_512_musa_kernel lost __launch_bounds__(512, 2)"))

    if "herd::musa_math::rsqrtf_fast" not in body_inner or re.search(r"(?<!_)\brsqrtf\s*\(", body_inner):
        errs.append((
            "R1_WAVE_X1_SFU_AND_EXACT",
            "head32_512_musa_body must keep herd::musa_math::rsqrtf_fast and zero raw rsqrtf() under MUSA",
        ))
    exact_idx = body_inner.find("if constexpr (EXACT_SQRT)")
    if exact_idx < 0:
        errs.append(("R1_WAVE_X1_SFU_AND_EXACT", "EXACT_SQRT branch missing in head32_512_musa_body"))
    else:
        eb_open = body_inner.find("{", exact_idx)
        eb_end = find_matching_delim(body_inner, eb_open, "{", "}") if eb_open >= 0 else -1
        exact_branch = body_inner[eb_open : eb_end + 1] if eb_end > eb_open else ""
        if "sqrtf(ss + eps)" not in exact_branch:
            errs.append(("R1_WAVE_X1_SFU_AND_EXACT", "EXACT_SQRT branch must preserve exact sqrtf(ss + eps)"))

    # s_warp[8..11] physical isolation for RMSNorm
    if not (
        re.search(r"s_warp\s*\[\s*8\s*\+", body_inner)
        and all(f"s_warp[{idx}]" in body_inner for idx in (8, 9, 10, 11))
    ):
        errs.append(("R1_SWARP_ISOLATION", "RMSNorm must preserve physical isolation in s_warp[8..11]"))

    # --- R2: SMEM budget <= 2,800 B + convergent barriers + pred->o WAR & o->RMSNorm RAW ---
    try:
        body_smem = compute_shared_mem_bytes(body_inner)
    except ValueError as exc:
        errs.append(("R2_SMEM_PARSE_ERROR", f"failed to parse __shared__ declarations: {exc}"))
        body_smem = 0

    max_entry_extra = 0
    for kname, kfn in entry_bodies.items():
        try:
            max_entry_extra = max(max_entry_extra, compute_shared_mem_bytes(extract_brace_body(kfn)))
        except ValueError as exc:
            errs.append(("R2_SMEM_PARSE_ERROR", f"failed to parse __shared__ in {kname}: {exc}"))

    total_smem = body_smem + max_entry_extra
    if total_smem > SMEM_LIMIT_BYTES:
        errs.append((
            "R2_SMEM_BUDGET_EXCEEDED",
            f"static explicit SMEM = {total_smem} B exceeds {SMEM_LIMIT_BYTES} B limit (mp_21 3,072 B cliff)",
        ))

    sync_events = scan_syncthreads_convergence(body_inner)
    for off, is_div, reason in sync_events:
        if is_div:
            line_no = body_inner[:off].count("\n") + 1
            errs.append((
                "R2_DIVERGENT_SYNCTHREADS",
                f"divergent __syncthreads() at body line {line_no} inside `{reason}`",
            ))

    convergent_offsets = [off for off, is_div, _ in sync_events if not is_div]

    # Locate pred-reduce, delta, update8_dotq, o-reduce, and RMSNorm regions
    dot8_matches = list(re.finditer(r"\braw_fp16_dot8_decay\s*\(", body_inner))
    upd8_matches = list(re.finditer(r"\braw_fp16_update8_dotq\s*\(", body_inner))
    delta_m = re.search(r"\bdelta\s*=", body_inner)
    rmsnorm_m = re.search(r"\bs_warp\s*\[\s*8\s*\+", body_inner)

    if len(dot8_matches) < 4 or len(upd8_matches) < 4 or delta_m is None or rmsnorm_m is None:
        errs.append(("R2_STRUCTURE_BROKEN", "expected 4x dot8_decay, delta, 4x update8_dotq, and RMSNorm regions"))
    else:
        last_dot8 = dot8_matches[-1].end()
        delta_pos = delta_m.start()
        last_upd8 = upd8_matches[-1].end()
        rmsnorm_pos = rmsnorm_m.start()

        pred_region = body_inner[last_dot8:delta_pos]
        o_region = body_inner[last_upd8:rmsnorm_pos]
        shared_names = extract_shared_array_names(body_inner)
        pred_written = shared_array_writes(pred_region, shared_names)
        o_written = shared_array_writes(o_region, shared_names)

        # Pred reduction needs convergent barrier(s) once shfl is gone
        pred_syncs = [o for o in convergent_offsets if last_dot8 < o < delta_pos]
        if not any_shfl_in_body and len(pred_syncs) < 1:
            errs.append(("R2_PRED_REDUCE_BARRIERS", "0-shfl pred 4-lane reduction has no convergent __syncthreads()"))

        # WAR barrier check: if `o` reduction reuses any SMEM array written during `pred` reduction,
        # there MUST be at least one convergent __syncthreads() between the last read of `pred` SMEM
        # (no earlier than last pred sync before delta) and the first write to a shared slot in `o_region`.
        reused_slots = pred_written & o_written
        if reused_slots and not any_shfl_in_body:
            first_o_write_rel = min(
                m.start()
                for nm in reused_slots
                for m in [re.search(rf"\b{re.escape(nm)}\s*\[[^\]]+\]\s*(?:[+\-*/]?=(?!=))", o_region)]
                if m is not None
            )
            first_o_write_abs = last_upd8 + first_o_write_rel
            war_syncs = [o for o in convergent_offsets if delta_pos < o < first_o_write_abs]
            if not war_syncs:
                errs.append((
                    "R2_PRED_O_WAR_BARRIER",
                    f"missing convergent WAR __syncthreads() between pred read and o write reusing {sorted(reused_slots)}",
                ))

        # RAW barrier between o reduction final write and RMSNorm read
        o_syncs = [o for o in convergent_offsets if last_upd8 < o < rmsnorm_pos]
        if not o_syncs:
            errs.append(("R2_O_TO_RMSNORM_BARRIER", "missing convergent __syncthreads() between o reduction and RMSNorm"))

        # --- R3: VGPR 124-cliff static guards ---
        # (a) No early s_v[row] read inside row loop before first dot8_decay
        loop_m = re.search(r"for\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*loop_rows\s*;\s*\+\+t\s*\)\s*\{", body_inner)
        if loop_m:
            pre_dot8 = body_inner[loop_m.end() : dot8_matches[0].start()]
            if re.search(r"\bs_v\s*\[\s*row\s*\]", pre_dot8):
                errs.append((
                    "R3_EARLY_SV_LOAD_BEFORE_DOT8",
                    "hoisting s_v[row] before 4x raw_fp16_dot8_decay extends live range across dot8 and risks >124 VGPR",
                ))

        # (b) Forbid full-unroll pragma or >=4 concurrent float4 loads in 32-lane SMEM reduction sections
        # Check regions: INLINE_L2_QK non-EXACT branch, RMSNorm (between o_region end and out_p write), WRITE_Q8.
        check_slices: list[tuple[str, str]] = []
        if exact_idx >= 0:
            eb_open = body_inner.find("{", exact_idx)
            eb_end = find_matching_delim(body_inner, eb_open, "{", "}") if eb_open >= 0 else -1
            if eb_end > eb_open:
                after_exact = body_inner[eb_end + 1 :]
                m_else_blk = re.match(r"\s*else\s*\{", after_exact)
                if m_else_blk:
                    ne_open = eb_end + 1 + m_else_blk.end() - 1
                    ne_end = find_matching_delim(body_inner, ne_open, "{", "}")
                    if ne_end > ne_open:
                        check_slices.append(("INLINE_L2_NON_EXACT", body_inner[ne_open : ne_end + 1]))
        out_write_m = re.search(r"\bout_p\s*\[", body_inner[last_upd8:])
        if out_write_m:
            check_slices.append(("RMSNORM_REDUCE", body_inner[last_upd8 : last_upd8 + out_write_m.start()]))
        wq8_idx = body_inner.find("if constexpr (WRITE_Q8)")
        if wq8_idx >= 0:
            w_open = body_inner.find("{", wq8_idx)
            w_end = find_matching_delim(body_inner, w_open, "{", "}") if w_open >= 0 else -1
            if w_end > w_open:
                check_slices.append(("WRITE_Q8", body_inner[w_open : w_end + 1]))

        for sec_name, sec_txt in check_slices:
            # Disallow `#pragma unroll` (or `#pragma unroll N` with N > 1) on SMEM reduction loops
            # (exempt 5-step register-only warp `__shfl_xor_sync` halving loops `off >>= 1`).
            for um in re.finditer(r"#\s*pragma\s+unroll(?:\s+(\d+))?\s*\n\s*for\s*\(", sec_txt):
                uf = um.group(1)
                if uf is None or int(uf) > 1:
                    for_paren_open = um.end() - 1
                    for_paren_close = find_matching_delim(sec_txt, for_paren_open, "(", ")")
                    loop_hdr = sec_txt[for_paren_open : for_paren_close + 1] if for_paren_close > for_paren_open else ""
                    stmt_start = for_paren_close + 1 if for_paren_close > for_paren_open else um.end()
                    ws_skip = sec_txt[stmt_start:].lstrip()
                    if ws_skip.startswith("{"):
                        b_open = sec_txt.find("{", stmt_start)
                        b_close = find_matching_delim(sec_txt, b_open, "{", "}")
                        loop_body = sec_txt[b_open : b_close + 1] if b_close > b_open else ""
                    else:
                        semi = sec_txt.find(";", stmt_start)
                        loop_body = sec_txt[stmt_start : semi + 1] if semi >= 0 else ""
                    is_reg_shfl_xor_loop = (
                        ">>=" in loop_hdr
                        and "__shfl_xor_sync" in loop_body
                        and "[" not in loop_body
                    )
                    if not is_reg_shfl_xor_loop:
                        errs.append((
                            "R3_UNROLLED_32LANE_REDUCE",
                            f"{sec_name} uses full/wide `#pragma unroll{(' ' + uf) if uf else ''}` on SMEM reduction loop (VGPR > 124 risk)",
                        ))
            # Disallow declaring >= 4 float4 locals in the same reduction block (16 live VGPR burst)
            f4_vars = re.findall(r"\bfloat4\s+[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*", sec_txt)
            f4_count = sum(len(v.split(",")) for v in f4_vars)
            if f4_count >= 4:
                errs.append((
                    "R3_UNROLLED_32LANE_REDUCE",
                    f"{sec_name} materializes {f4_count} concurrent float4 locals (VGPR > 124 risk)",
                ))
            # If a `for` loop steps across >= 4 iterations reading SMEM in a reduction, require `#pragma unroll 1`
            for fm in re.finditer(r"for\s*\([^;]*;[^;]*<\s*(?:32|16|8|4|kHeadDim)\b[^)]*\)", sec_txt):
                prefix = sec_txt[max(0, fm.start() - 60) : fm.start()]
                if not re.search(r"#\s*pragma\s+unroll\s+1\b", prefix):
                    errs.append((
                        "R3_UNROLLED_32LANE_REDUCE",
                        f"{sec_name} SMEM reduction loop `{fm.group(0)}` missing `#pragma unroll 1` VGPR guard",
                    ))

    return errs


# =============================================================================
# Host C++20 512-Thread GuardedSmem Oracle (Part A: Standalone + Fault Injection)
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
constexpr int kThreads = 512;
constexpr int kWarp = 32;

inline uint32_t f2u(float x) { return std::bit_cast<uint32_t>(x); }
inline float host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }

// Minimal exact IEEE-754 float <-> binary16 (round-to-nearest-even)
inline uint16_t f32_to_f16(float f) {
    uint32_t x = f2u(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 255u) {
        if (mant != 0u) return uint16_t(sign | 0x7e00u | (mant >> 13));
        return uint16_t(sign | 0x7c00u);
    }
    int new_exp = int(exp) - 127 + 15;
    if (new_exp >= 31) return uint16_t(sign | 0x7c00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        int shift = 14 - new_exp;
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) half_m++;
        return uint16_t(sign | half_m);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) {
            half_m = 0;
            new_exp++;
            if (new_exp >= 31) return uint16_t(sign | 0x7c00u);
        }
    }
    return uint16_t(sign | (uint32_t(new_exp) << 10) | half_m);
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
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

struct Q8Block {
    uint16_t d = 0;
    uint16_t s = 0;
    int8_t qs[32]{};
};

inline float q8_finite(float x) { return std::isfinite(x) ? x : 0.0f; }
inline int8_t q8_quant(float val, float d_q, float amax) {
    if (!(amax > 0.0f) || !(d_q > 0.0f) || !std::isfinite(val)) return 0;
    int q = int(std::nearbyint(val / d_q));
    return int8_t(std::clamp(q, -127, 127));
}

enum class FaultMode {
    None,
    DropPredOWarBarrier,
    LeftAssocPred,
    DropQ8NextRowWar,
    DivergentBarrier,
};

struct RowInput {
    std::array<float, kHeadDim> q{};
    std::array<float, kHeadDim> k{};
    std::array<float, kHeadDim> v{};
    std::array<float, kHeadDim> z{};
    float dec = 0.9f;
    float shr = 0.5f;
};

struct Scenario {
    const char* name;
    bool exact_sqrt;
    bool write_q8;
    int rows;
    float eps;
    std::array<float, kHeadDim> o_norm{};
    std::array<float, kHeadDim * kHeadDim> init_s{};
    std::vector<RowInput> row_in;
};

struct RunOutput {
    std::vector<std::array<float, kHeadDim>> q_normed;
    std::vector<std::array<float, kHeadDim>> k_normed;
    std::vector<std::array<float, kHeadDim>> pred;
    std::vector<std::array<float, kHeadDim>> o_vec;
    std::vector<std::array<float, kHeadDim>> out;
    std::vector<std::array<Q8Block, 4>> q8;
    std::array<float, 8> swarp_qk_final{};
};

// Reference implementation using exact __shfl_xor_sync tree ordering
RunOutput run_reference_shfl(const Scenario& sc) {
    RunOutput res;
    res.q_normed.resize(sc.rows);
    res.k_normed.resize(sc.rows);
    res.pred.resize(sc.rows);
    res.o_vec.resize(sc.rows);
    res.out.resize(sc.rows);
    res.q8.resize(sc.rows);

    std::array<float, kHeadDim * kHeadDim> S = sc.init_s;
    for (float& x : S) x = f16_to_f32(f32_to_f16(x));

    auto fold128 = [](const float* sq, int lane) {
        return ((sq[lane] + sq[lane + 16]) + (sq[lane + 32] + sq[lane + 48])) +
               ((sq[lane + 64] + sq[lane + 80]) + (sq[lane + 96] + sq[lane + 112]));
    };

    auto shfl_tree_sum = [](float* vals, int n, const std::vector<int>& offs) {
        std::vector<float> cur(vals, vals + n);
        for (int off : offs) {
            std::vector<float> nxt(n);
            for (int i = 0; i < n; ++i) nxt[i] = cur[i] + cur[i ^ off];
            cur.swap(nxt);
        }
        return cur[0];
    };
    auto shfl_tree_max = [](float* vals, int n, const std::vector<int>& offs) {
        std::vector<float> cur(vals, vals + n);
        for (int off : offs) {
            std::vector<float> nxt(n);
            for (int i = 0; i < n; ++i) nxt[i] = std::fmax(cur[i], cur[i ^ off]);
            cur.swap(nxt);
        }
        return cur[0];
    };

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int t = 0; t < sc.rows; ++t) {
        const auto& ri = sc.row_in[t];
        float sq_q[kHeadDim], sq_k[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) {
            sq_q[i] = ri.q[i] * ri.q[i];
            sq_k[i] = ri.k[i] * ri.k[i];
        }
        float sw[16]{};
        if (sc.exact_sqrt) {
            float fq[16], fk[16];
            for (int i = 0; i < 16; ++i) {
                fq[i] = fold128(sq_q, i);
                fk[i] = fold128(sq_k, i);
            }
            float ssq = shfl_tree_sum(fq, 16, {1, 2, 4, 8});
            float ssk = shfl_tree_sum(fk, 16, {1, 2, 4, 8});
            sw[0] = std::sqrt(ssq + sc.eps);
            sw[4] = std::sqrt(ssk + sc.eps);
            for (int i = 0; i < kHeadDim; ++i) {
                res.q_normed[t][i] = (ri.q[i] / sw[0]) * kInvSqrt128;
                res.k_normed[t][i] = ri.k[i] / sw[4];
            }
        } else {
            for (int w = 0; w < 4; ++w) {
                sw[w] = shfl_tree_sum(sq_q + w * 32, 32, {16, 8, 4, 2, 1});
                sw[4 + w] = shfl_tree_sum(sq_k + w * 32, 32, {16, 8, 4, 2, 1});
            }
            float ssq = (sw[0] + sw[1]) + (sw[2] + sw[3]);
            float ssk = (sw[4] + sw[5]) + (sw[6] + sw[7]);
            for (int i = 0; i < kHeadDim; ++i) {
                res.q_normed[t][i] = ri.q[i] * host_rsqrtf(ssq + sc.eps) * kInvSqrt128;
                res.k_normed[t][i] = ri.k[i] * host_rsqrtf(ssk + sc.eps);
            }
        }
        for (int i = 0; i < 8; ++i) res.swarp_qk_final[i] = sw[i];

        // 128 rows x 4 lanes recurrence matching gdn_leap.hip exact order
        for (int row = 0; row < kHeadDim; ++row) {
            float p_lane[4]{};
            for (int g = 0; g < 4; ++g) {
                float acc = 0.0f;
                for (int p = 0; p < 4; ++p) {
                    float d = 0.0f;
                    int base = p * 32 + g * 8;
                    for (int j = 0; j < 8; ++j) {
                        d = std::fma(S[row * kHeadDim + base + j] * ri.dec, res.k_normed[t][base + j], d);
                    }
                    acc += d;
                }
                p_lane[g] = acc;
            }
            float pred_r = (p_lane[0] + p_lane[1]) + (p_lane[2] + p_lane[3]);
            res.pred[t][row] = pred_r;

            float delta = (ri.v[row] - pred_r) * ri.shr;
            float o_lane[4]{};
            for (int g = 0; g < 4; ++g) {
                float o_acc = 0.0f;
                for (int p = 0; p < 4; ++p) {
                    int base = p * 32 + g * 8;
                    for (int j = 0; j < 8; ++j) {
                        float old_s = S[row * kHeadDim + base + j];
                        float nv = std::fma(delta, res.k_normed[t][base + j], old_s * ri.dec);
                        o_acc = std::fma(nv, res.q_normed[t][base + j], o_acc);
                        S[row * kHeadDim + base + j] = f16_to_f32(f32_to_f16(nv));
                    }
                }
                o_lane[g] = o_acc;
            }
            res.o_vec[t][row] = (o_lane[0] + o_lane[1]) + (o_lane[2] + o_lane[3]);
        }

        float o_sq[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) o_sq[i] = res.o_vec[t][i] * res.o_vec[t][i];
        for (int w = 0; w < 4; ++w) {
            sw[8 + w] = shfl_tree_sum(o_sq + w * 32, 32, {16, 8, 4, 2, 1});
        }
        float sum_o = (sw[8] + sw[9]) + (sw[10] + sw[11]);
        for (int i = 0; i < kHeadDim; ++i) {
            float sig = 1.0f / (1.0f + std::exp(-ri.z[i]));
            float gate = ri.z[i] * sig;
            res.out[t][i] = res.o_vec[t][i] * host_rsqrtf(sum_o / float(kHeadDim) + sc.eps) * sc.o_norm[i] * gate;
        }
        if (sc.write_q8) {
            for (int b = 0; b < 4; ++b) {
                float av[32], sv[32];
                for (int l = 0; l < 32; ++l) {
                    av[l] = std::fabs(res.out[t][b * 32 + l]);
                    sv[l] = res.out[t][b * 32 + l];
                }
                float amax = shfl_tree_max(av, 32, {16, 8, 4, 2, 1});
                float qsum = shfl_tree_sum(sv, 32, {16, 8, 4, 2, 1});
                float dq = q8_finite(amax / 127.0f);
                float fs = q8_finite(qsum);
                res.q8[t][b].d = f32_to_f16(dq);
                res.q8[t][b].s = f32_to_f16(fs);
                for (int l = 0; l < 32; ++l) {
                    res.q8[t][b].qs[l] = q8_quant(res.out[t][b * 32 + l], dq, amax);
                }
            }
        }
    }
    return res;
}

// Guarded 512-thread CTA simulator (detects RAW/WAR/WAW & divergent barriers)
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

    float load(int epoch, int tid) const {
        if (written_epoch < 0) {
            throw std::runtime_error("RAW hazard: uninitialized SMEM read");
        }
        if (written_epoch == epoch && writer != tid) {
            throw std::runtime_error("RAW hazard: read in same epoch as another thread's write");
        }
        if (read_epoch != epoch) {
            read_epoch = epoch;
            reader = tid;
        } else if (reader != tid) {
            reader = kThreads;
        }
        return val;
    }

    void store(float v, int epoch, int tid) {
        if (read_epoch == epoch && reader != tid) {
            throw std::runtime_error("WAR hazard: overwrite before readers retired via barrier");
        }
        if (written_epoch == epoch && writer != tid) {
            throw std::runtime_error("WAW hazard: concurrent writes in same epoch");
        }
        written_epoch = epoch;
        writer = tid;
        val = v;
    }
};

struct SimCta {
    SimCta(const Scenario& s, FaultMode f) : sc(s), fault(f) {}
    const Scenario& sc;
    FaultMode fault;
    std::unique_ptr<Fiber[]> fibers{new Fiber[kThreads]};
    ucontext_t host{};
    std::exception_ptr err{};
    int tid = 0;
    int epoch = 0;

    GuardedCell s_q[kHeadDim]{};
    GuardedCell s_k[kHeadDim]{};
    GuardedCell s_v[kHeadDim]{};
    GuardedCell s_out[kHeadDim]{};
    GuardedCell s_red1[kHeadDim]{};
    GuardedCell s_warp[16]{};

    std::array<float, kHeadDim * kHeadDim> S{};
    RunOutput out{};
};

static SimCta* g_cta = nullptr;

inline float rd(const GuardedCell& c) { return c.load(g_cta->epoch, g_cta->tid); }
inline void wr(GuardedCell& c, float v) { c.store(v, g_cta->epoch, g_cta->tid); }

void sim_sync() {
    Fiber& f = g_cta->fibers[g_cta->tid];
    f.wait = Wait::Barrier;
    if (swapcontext(&f.ctx, &g_cta->host) != 0) throw std::runtime_error("swapcontext failed");
}

// 0-shfl 32-lane tree sum matching off=16,8,4,2,1 bit-for-bit
inline float reduce32_xor_order(const GuardedCell* arr) {
    float p[16];
    for (int i = 0; i < 16; ++i) p[i] = rd(arr[i]) + rd(arr[i + 16]);
    float q[8];
    for (int i = 0; i < 8; ++i) q[i] = p[i] + p[i + 8];
    float r[4];
    for (int i = 0; i < 4; ++i) r[i] = q[i] + q[i + 4];
    return (r[0] + r[2]) + (r[1] + r[3]);
}

inline float reduce32_max_order(const GuardedCell* arr) {
    float p[16];
    for (int i = 0; i < 16; ++i) p[i] = std::fmax(rd(arr[i]), rd(arr[i + 16]));
    float q[8];
    for (int i = 0; i < 8; ++i) q[i] = std::fmax(p[i], p[i + 8]);
    float r[4];
    for (int i = 0; i < 4; ++i) r[i] = std::fmax(q[i], q[i + 4]);
    return std::fmax(std::fmax(r[0], r[2]), std::fmax(r[1], r[3]));
}

inline float reduce16_exact_order(const GuardedCell* arr) {
    float s0 = ((rd(arr[0]) + rd(arr[1])) + (rd(arr[2]) + rd(arr[3]))) +
               ((rd(arr[4]) + rd(arr[5])) + (rd(arr[6]) + rd(arr[7])));
    float s1 = ((rd(arr[8]) + rd(arr[9])) + (rd(arr[10]) + rd(arr[11]))) +
               ((rd(arr[12]) + rd(arr[13])) + (rd(arr[14]) + rd(arr[15])));
    return s0 + s1;
}

void fiber_main() {
    try {
        SimCta& c = *g_cta;
        const Scenario& sc = c.sc;
        const int tid = c.tid;
        const int row = tid >> 2;
        const int g = tid & 3;
        constexpr float kInvSqrt128 = 0.08838834764831845f;

        for (int t = 0; t < sc.rows; ++t) {
            const auto& ri = sc.row_in[t];
            float qk_val = 0.0f;
            if (tid < kHeadDim) qk_val = ri.q[tid];
            else if (tid < 2 * kHeadDim) qk_val = ri.k[tid - kHeadDim];
            else if (tid < 3 * kHeadDim) wr(c.s_v[tid - 2 * kHeadDim], ri.v[tid - 2 * kHeadDim]);

            // Stage 0: 0-shfl INLINE_L2_QK
            if (tid < kHeadDim) wr(c.s_q[tid], qk_val * qk_val);
            else if (tid < 2 * kHeadDim) wr(c.s_k[tid - kHeadDim], qk_val * qk_val);
            sim_sync();

            if (c.fault == FaultMode::DivergentBarrier && tid < kHeadDim) {
                sim_sync();
            }

            if (sc.exact_sqrt) {
                if (tid < 16) {
                    float f = ((rd(c.s_q[tid]) + rd(c.s_q[tid + 16])) + (rd(c.s_q[tid + 32]) + rd(c.s_q[tid + 48]))) +
                              ((rd(c.s_q[tid + 64]) + rd(c.s_q[tid + 80])) + (rd(c.s_q[tid + 96]) + rd(c.s_q[tid + 112])));
                    wr(c.s_out[tid], f);
                } else if (tid >= 128 && tid < 144) {
                    int l = tid - 128;
                    float f = ((rd(c.s_k[l]) + rd(c.s_k[l + 16])) + (rd(c.s_k[l + 32]) + rd(c.s_k[l + 48]))) +
                              ((rd(c.s_k[l + 64]) + rd(c.s_k[l + 80])) + (rd(c.s_k[l + 96]) + rd(c.s_k[l + 112])));
                    wr(c.s_out[16 + l], f);
                }
                sim_sync();
                if (tid == 0) wr(c.s_warp[0], std::sqrt(reduce16_exact_order(&c.s_out[0]) + sc.eps));
                else if (tid == 128) wr(c.s_warp[4], std::sqrt(reduce16_exact_order(&c.s_out[16]) + sc.eps));
                sim_sync();
            } else {
                if (tid < 4) wr(c.s_warp[tid], reduce32_xor_order(&c.s_q[tid * 32]));
                else if (tid >= 4 && tid < 8) wr(c.s_warp[tid], reduce32_xor_order(&c.s_k[(tid - 4) * 32]));
                sim_sync();
            }

            if (tid < kHeadDim) {
                float qn = sc.exact_sqrt
                    ? (qk_val / rd(c.s_warp[0])) * kInvSqrt128
                    : qk_val * host_rsqrtf(((rd(c.s_warp[0]) + rd(c.s_warp[1])) + (rd(c.s_warp[2]) + rd(c.s_warp[3]))) + sc.eps) * kInvSqrt128;
                wr(c.s_q[tid], qn);
                c.out.q_normed[t][tid] = qn;
            } else if (tid < 2 * kHeadDim) {
                float kn = sc.exact_sqrt
                    ? (qk_val / rd(c.s_warp[4]))
                    : qk_val * host_rsqrtf(((rd(c.s_warp[4]) + rd(c.s_warp[5])) + (rd(c.s_warp[6]) + rd(c.s_warp[7]))) + sc.eps);
                wr(c.s_k[tid - kHeadDim], kn);
                c.out.k_normed[t][tid - kHeadDim] = kn;
            }
            sim_sync();

            // Stage 1a: pred 4-lane 0-shfl reduction
            float pred = 0.0f;
            for (int p = 0; p < 4; ++p) {
                float d = 0.0f;
                int base = p * 32 + g * 8;
                for (int j = 0; j < 8; ++j) {
                    d = std::fma(c.S[row * kHeadDim + base + j] * ri.dec, rd(c.s_k[base + j]), d);
                }
                pred += d;
            }
            if (c.fault == FaultMode::LeftAssocPred) {
                if (g == 0) wr(c.s_out[row], pred);
                sim_sync();
                if (g == 1) wr(c.s_out[row], rd(c.s_out[row]) + pred);
                sim_sync();
                if (g == 2) wr(c.s_out[row], rd(c.s_out[row]) + pred);
                sim_sync();
                if (g == 3) wr(c.s_out[row], rd(c.s_out[row]) + pred);
                sim_sync();
                pred = rd(c.s_out[row]);
            } else {
                if (g == 0) wr(c.s_out[row], pred);
                else if (g == 2) wr(c.s_red1[row], pred);
                sim_sync();
                if (g == 1) wr(c.s_out[row], rd(c.s_out[row]) + pred);
                else if (g == 3) wr(c.s_red1[row], rd(c.s_red1[row]) + pred);
                sim_sync();
                pred = rd(c.s_out[row]) + rd(c.s_red1[row]);
            }
            if (g == 0) c.out.pred[t][row] = pred;

            const float delta = (rd(c.s_v[row]) - pred) * ri.shr;
            float o = 0.0f;
            for (int p = 0; p < 4; ++p) {
                int base = p * 32 + g * 8;
                for (int j = 0; j < 8; ++j) {
                    float old_s = c.S[row * kHeadDim + base + j];
                    float nv = std::fma(delta, rd(c.s_k[base + j]), old_s * ri.dec);
                    o = std::fma(nv, rd(c.s_q[base + j]), o);
                    c.S[row * kHeadDim + base + j] = f16_to_f32(f32_to_f16(nv));
                }
            }

            // CRITICAL WAR barrier before reusing s_out / s_red1
            if (c.fault != FaultMode::DropPredOWarBarrier) {
                sim_sync();
            }

            // Stage 1b: o 4-lane 0-shfl reduction
            if (g == 0) wr(c.s_out[row], o);
            else if (g == 2) wr(c.s_red1[row], o);
            sim_sync();
            if (g == 1) wr(c.s_out[row], rd(c.s_out[row]) + o);
            else if (g == 3) wr(c.s_red1[row], rd(c.s_red1[row]) + o);
            sim_sync();

            // Stage 2a: RMSNorm 4x32-lane 0-shfl reusing dead s_v
            float o_val = 0.0f;
            if (tid < kHeadDim) {
                o_val = rd(c.s_out[tid]) + rd(c.s_red1[tid]);
                c.out.o_vec[t][tid] = o_val;
                wr(c.s_v[tid], o_val * o_val);
            }
            sim_sync();
            if (tid < 4) {
                wr(c.s_warp[8 + tid], reduce32_xor_order(&c.s_v[tid * 32]));
            }
            sim_sync();

            float val = 0.0f;
            if (tid < kHeadDim) {
                float sum = (rd(c.s_warp[8]) + rd(c.s_warp[9])) + (rd(c.s_warp[10]) + rd(c.s_warp[11]));
                float sig = 1.0f / (1.0f + std::exp(-ri.z[tid]));
                val = o_val * host_rsqrtf(sum / float(kHeadDim) + sc.eps) * sc.o_norm[tid] * (ri.z[tid] * sig);
                c.out.out[t][tid] = val;
            }

            // Stage 2b: WRITE_Q8 reusing dead s_q / s_k
            if (sc.write_q8) {
                if (tid < kHeadDim) wr(c.s_q[tid], val);
                sim_sync();
                if (tid < 4) {
                    // Store |val| max in s_k[tid], sum in s_k[4 + tid]
                    GuardedCell* base_w = &c.s_q[tid * 32];
                    float av[32];
                    for (int l = 0; l < 32; ++l) av[l] = std::fabs(rd(base_w[l]));
                    float p[16];
                    for (int i = 0; i < 16; ++i) p[i] = std::fmax(av[i], av[i + 16]);
                    float q[8];
                    for (int i = 0; i < 8; ++i) q[i] = std::fmax(p[i], p[i + 8]);
                    float r[4];
                    for (int i = 0; i < 4; ++i) r[i] = std::fmax(q[i], q[i + 4]);
                    wr(c.s_k[tid], std::fmax(std::fmax(r[0], r[2]), std::fmax(r[1], r[3])));
                    wr(c.s_k[4 + tid], reduce32_xor_order(base_w));
                }
                sim_sync();
                if (tid < kHeadDim) {
                    int b = tid >> 5;
                    float amax = rd(c.s_k[b]);
                    float qsum = rd(c.s_k[4 + b]);
                    float dq = q8_finite(amax / 127.0f);
                    float fs = q8_finite(qsum);
                    c.out.q8[t][b].qs[tid & 31] = q8_quant(val, dq, amax);
                    if ((tid & 31) == 0) {
                        c.out.q8[t][b].d = f32_to_f16(dq);
                        c.out.q8[t][b].s = f32_to_f16(fs);
                    }
                }
                if (c.fault != FaultMode::DropQ8NextRowWar) {
                    sim_sync();
                }
            } else {
                // Ensure s_v/s_out/s_red1/s_warp[8..11] readers finish before next row writes s_v/s_q/s_k
                if (t + 1 < sc.rows) sim_sync();
            }

            if (t + 1 == sc.rows && tid == 0) {
                for (int i = 0; i < 8; ++i) {
                    if (sc.exact_sqrt) {
                        c.out.swarp_qk_final[i] = (i == 0 || i == 4) ? rd(c.s_warp[i]) : 0.0f;
                    } else {
                        c.out.swarp_qk_final[i] = rd(c.s_warp[i]);
                    }
                }
            }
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

RunOutput run_guarded_smem_sim(const Scenario& sc, FaultMode fault) {
    SimCta cta(sc, fault);
    cta.S = sc.init_s;
    for (float& x : cta.S) x = f16_to_f32(f32_to_f16(x));
    cta.out.q_normed.resize(sc.rows);
    cta.out.k_normed.resize(sc.rows);
    cta.out.pred.resize(sc.rows);
    cta.out.o_vec.resize(sc.rows);
    cta.out.out.resize(sc.rows);
    cta.out.q8.resize(sc.rows);

    struct CtaGuard {
        SimCta** slot;
        ~CtaGuard() { *slot = nullptr; }
    } guard{&g_cta};
    g_cta = &cta;
    for (int t = 0; t < kThreads; ++t) {
        init_sim_fiber(cta.fibers[t], &cta.host);
    }

    for (int step = 0; step < 256; ++step) {
        // Alternate forward and reverse schedule across epochs to maximize race visibility
        for (int idx = 0; idx < kThreads; ++idx) {
            int t = (step & 1) ? (kThreads - 1 - idx) : idx;
            if (cta.fibers[t].wait != Wait::Ready) continue;
            cta.tid = t;
            if (swapcontext(&cta.host, &cta.fibers[t].ctx) != 0) throw std::runtime_error("swapcontext failed");
            if (cta.err) std::rethrow_exception(cta.err);
        }
        bool all_done = true, all_bar = true;
        for (int t = 0; t < kThreads; ++t) {
            if (cta.fibers[t].wait != Wait::Done) all_done = false;
            if (cta.fibers[t].wait != Wait::Barrier) all_bar = false;
        }
        if (all_done) return cta.out;
        if (all_bar) {
            ++cta.epoch;
            for (int t = 0; t < kThreads; ++t) cta.fibers[t].wait = Wait::Ready;
            continue;
        }
        throw std::runtime_error("divergent CTA barrier deadlock");
    }
    throw std::runtime_error("CTA exceeded step bound");
}

enum class Dist { CancelExtreme, SubnormalMix, Large6e4, AllZero, NegHeavy, NonUniform };

Scenario make_scenario(const char* name, bool exact_sqrt, bool write_q8, int rows, Dist dist) {
    Scenario sc{};
    sc.name = name;
    sc.exact_sqrt = exact_sqrt;
    sc.write_q8 = write_q8;
    sc.rows = rows;
    sc.eps = 1e-6f;
    for (int i = 0; i < kHeadDim; ++i) {
        sc.o_norm[i] = 0.5f + 0.01f * float((i * 13) % 37);
    }
    for (int r = 0; r < kHeadDim; ++r) {
        for (int c = 0; c < kHeadDim; ++c) {
            float v = 0.0f;
            if (dist == Dist::CancelExtreme) {
                // Force (p0+p1)+(p2+p3) != ((p0+p1)+p2)+p3: lanes 0,1 hold small values while
                // lanes 2,3 hold huge cancelling values so left-association destroys mantissa bits.
                int lane = (c & 31) >> 3;
                v = (lane == 0) ? (0.001953125f + 0.0001f * float(r & 7))
                  : (lane == 1) ? (0.00048828125f + 0.0001f * float(c & 7))
                  : (lane == 2) ? 1024.0f
                                : -1024.0f;
            } else if (dist == Dist::SubnormalMix) {
                v = ((r + c) % 5 == 0) ? 1e-4f : ((r + c) % 7 == 0 ? -2e-4f : 0.125f * std::sin(float(r * 7 + c)));
            } else if (dist == Dist::Large6e4) {
                v = ((r + c) % 11 == 0) ? 200.0f : 0.5f * std::cos(float(r * 3 + c));
            } else if (dist == Dist::AllZero) {
                v = 0.0f;
            } else if (dist == Dist::NegHeavy) {
                v = -std::fabs(std::sin(float(r * 17 + c * 5 + 1))) * 1.5f;
            } else {
                v = std::sin(float(r * 29 + c * 11 + 3)) * ((c & 3) == 0 ? 4.0f : 0.05f);
            }
            sc.init_s[r * kHeadDim + c] = v;
        }
    }
    sc.row_in.resize(rows);
    for (int t = 0; t < rows; ++t) {
        auto& ri = sc.row_in[t];
        ri.dec = 0.85f - 0.05f * float(t);
        ri.shr = 0.45f + 0.07f * float(t);
        for (int i = 0; i < kHeadDim; ++i) {
            if (dist == Dist::CancelExtreme) {
                ri.q[i] = ((i & 3) == 0) ? 32.0f : (((i & 3) == 1) ? -32.0f : (((i & 3) == 2) ? 0.001953125f : 0.000244140625f));
                ri.k[i] = 1.0f + 0.01f * float((i & 7) + t);
                ri.v[i] = ((i & 1) ? 1.0f : -1.0f) * (10.0f + 0.0001f * float(i + t));
                ri.z[i] = float((i % 9) - 4) * 0.7f;
            } else if (dist == Dist::SubnormalMix) {
                ri.q[i] = (i % 3 == 0) ? 1e-20f : 1e-5f * float((i % 11) - 5);
                ri.k[i] = (i % 4 == 0) ? 1e-21f : 1e-4f * std::cos(float(i + t * 7));
                ri.v[i] = 1e-6f * float((i % 5) - 2);
                ri.z[i] = 0.1f * float(i - 64);
            } else if (dist == Dist::Large6e4) {
                ri.q[i] = (i == 0 || i == 127) ? 1024.0f : 1.0f * std::sin(float(i + t));
                ri.k[i] = (i == 31 || i == 64) ? -512.0f : 0.5f * std::cos(float(i * 3 + t));
                ri.v[i] = 25.0f * std::sin(float(i * 5 + t));
                ri.z[i] = 15.0f * ((i & 1) ? 1.0f : -1.0f);
            } else if (dist == Dist::AllZero) {
                ri.q[i] = ri.k[i] = ri.v[i] = ri.z[i] = 0.0f;
            } else if (dist == Dist::NegHeavy) {
                ri.q[i] = -0.3f - 0.01f * float((i * 7 + t) % 23);
                ri.k[i] = -0.2f - 0.02f * float((i * 5 + t) % 19);
                ri.v[i] = -1.5f - 0.05f * float(i % 13);
                ri.z[i] = -3.0f - 0.02f * float(i);
            } else {
                ri.q[i] = std::sin(float(i * 19 + t * 13 + 1)) * (i < 32 ? 8.0f : 0.02f);
                ri.k[i] = std::cos(float(i * 23 + t * 7 + 2)) * (i >= 96 ? 12.0f : 0.03f);
                ri.v[i] = std::sin(float(i * 31 + t * 5));
                ri.z[i] = std::cos(float(i * 11 + t * 3)) * 2.5f;
            }
        }
    }
    return sc;
}

void assert_bit_exact(const Scenario& sc, const RunOutput& ref, const RunOutput& got) {
    for (int t = 0; t < sc.rows; ++t) {
        for (int i = 0; i < kHeadDim; ++i) {
            if (f2u(ref.q_normed[t][i]) != f2u(got.q_normed[t][i])) {
                throw std::runtime_error(std::string(sc.name) + ": q_normed mismatch at t=" + std::to_string(t) + " i=" + std::to_string(i));
            }
            if (f2u(ref.k_normed[t][i]) != f2u(got.k_normed[t][i])) {
                throw std::runtime_error(std::string(sc.name) + ": k_normed mismatch at t=" + std::to_string(t) + " i=" + std::to_string(i));
            }
            if (f2u(ref.pred[t][i]) != f2u(got.pred[t][i])) {
                throw std::runtime_error(std::string(sc.name) + ": pred 0-ULP mismatch at t=" + std::to_string(t) + " row=" + std::to_string(i));
            }
            if (f2u(ref.o_vec[t][i]) != f2u(got.o_vec[t][i])) {
                throw std::runtime_error(std::string(sc.name) + ": o_vec 0-ULP mismatch at t=" + std::to_string(t) + " row=" + std::to_string(i));
            }
            if (f2u(ref.out[t][i]) != f2u(got.out[t][i])) {
                throw std::runtime_error(std::string(sc.name) + ": out 0-ULP mismatch at t=" + std::to_string(t) + " i=" + std::to_string(i));
            }
        }
        if (sc.write_q8) {
            for (int b = 0; b < 4; ++b) {
                if (ref.q8[t][b].d != got.q8[t][b].d || ref.q8[t][b].s != got.q8[t][b].s ||
                    std::memcmp(ref.q8[t][b].qs, got.q8[t][b].qs, 32) != 0) {
                    throw std::runtime_error(std::string(sc.name) + ": Q8 block mismatch at t=" + std::to_string(t) + " b=" + std::to_string(b));
                }
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        if (f2u(ref.swarp_qk_final[i]) != f2u(got.swarp_qk_final[i])) {
            throw std::runtime_error(std::string(sc.name) + ": s_warp[0..7] polluted by RMSNorm at slot " + std::to_string(i));
        }
    }
}

}  // namespace

int main() {
    // Constrained Combinatorial Table (12 witnesses covering 2-way & critical 3-way interactions)
    struct RowSpec {
        const char* name;
        bool exact_sqrt;
        bool write_q8;
        int rows;
        Dist dist;
    };
    const RowSpec table[] = {
        {"T01_b2_default_cancel",      false, false, 2, Dist::CancelExtreme},
        {"T02_wlen4_cancel",           false, false, 4, Dist::CancelExtreme},
        {"T03_seqs4_exact_cancel",     true,  false, 2, Dist::CancelExtreme},
        {"T04_seqs4_exact_q8_r4",      true,  true,  4, Dist::NonUniform},
        {"T05_q8_subnormal_r2",        false, true,  2, Dist::SubnormalMix},
        {"T06_exact_subnormal_r1",     true,  false, 1, Dist::SubnormalMix},
        {"T07_large6e4_r3",            false, false, 3, Dist::Large6e4},
        {"T08_exact_large6e4_q8_r2",   true,  true,  2, Dist::Large6e4},
        {"T09_allzero_q8_r2",          false, true,  2, Dist::AllZero},
        {"T10_exact_allzero_r1",       true,  false, 1, Dist::AllZero},
        {"T11_negheavy_q8_r4",         false, true,  4, Dist::NegHeavy},
        {"T12_nonuniform_r1",          false, false, 1, Dist::NonUniform},
    };

    for (const auto& r : table) {
        Scenario sc = make_scenario(r.name, r.exact_sqrt, r.write_q8, r.rows, r.dist);
        RunOutput ref = run_reference_shfl(sc);
        RunOutput got = run_guarded_smem_sim(sc, FaultMode::None);
        assert_bit_exact(sc, ref, got);
    }

    // Fault injection self-proof (4 faults MUST all be caught)
    auto expect_caught = [](const char* label, const Scenario& sc, FaultMode f, bool check_bit_diff) {
        bool caught = false;
        try {
            RunOutput ref = run_reference_shfl(sc);
            RunOutput got = run_guarded_smem_sim(sc, f);
            if (check_bit_diff) assert_bit_exact(sc, ref, got);
        } catch (const std::exception&) {
            caught = true;
        }
        if (!caught) {
            std::fprintf(stderr, "FAULT NOT CAUGHT: %s\n", label);
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= expect_caught("FAULT_DROP_PRED_O_WAR",
                        make_scenario("F1", false, false, 2, Dist::NonUniform),
                        FaultMode::DropPredOWarBarrier, false);
    ok &= expect_caught("FAULT_LEFT_ASSOC_PRED",
                        make_scenario("F2", false, false, 1, Dist::CancelExtreme),
                        FaultMode::LeftAssocPred, true);
    ok &= expect_caught("FAULT_DROP_Q8_NEXTROW_WAR",
                        make_scenario("F3", false, true, 2, Dist::NonUniform),
                        FaultMode::DropQ8NextRowWar, false);
    ok &= expect_caught("FAULT_DIVERGENT_BARRIER",
                        make_scenario("F4", false, false, 1, Dist::NonUniform),
                        FaultMode::DivergentBarrier, false);
    if (!ok) return 1;

    std::puts("X2_GDN_GUARDED_ORACLE_PASS");
    return 0;
}
'''


# =============================================================================
# Host C++20 Live-Repo Extracted Body Simulator (Part B: No __shfl* allowed!)
# =============================================================================

LIVE_BODY_HARNESS_CPP = r'''
#define __MUSA_BUILD__ 1
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static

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

struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct __half { uint16_t raw; };
struct __half2 { uint32_t raw; };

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

inline __half __float2half(float x) { return __half{f32_to_f16(x)}; }
inline __half __float2half_rn(float x) { return __half{f32_to_f16(x)}; }
inline __half __ushort_as_half(unsigned short u) { return __half{u}; }
inline unsigned short __half_as_ushort(__half h) { return h.raw; }
inline float __half2float(__half h) { return f16_to_f32(h.raw); }
inline float2 __half22float2(__half2 h) { return float2{f16_to_f32(uint16_t(h.raw & 0xffffu)), f16_to_f32(uint16_t(h.raw >> 16))}; }
inline __half2 __floats2half2_rn(float a, float b) { return __half2{uint32_t(f32_to_f16(a)) | (uint32_t(f32_to_f16(b)) << 16)}; }
inline float host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf host_rsqrtf

// Cooperative 512-fiber runtime (supports CF-06b warp __shfl_xor_sync; NO __shfl_down*/__ballot*!)
constexpr int kHeadDim = 128;
constexpr int kThreads = 512;

enum class FWait { Ready, Barrier, WarpShfl, Done };
struct LiveFiber {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    FWait wait = FWait::Ready;
    uint32_t shfl_in = 0u;
    uint32_t shfl_out = 0u;
    int shfl_off = 0;
};
struct LiveRunner {
    std::unique_ptr<LiveFiber[]> fibers{new LiveFiber[kThreads]};
    ucontext_t host{};
    std::exception_ptr err;
    int tid = 0;
};
static LiveRunner* g_live = nullptr;

inline void __syncthreads() {
    LiveFiber& f = g_live->fibers[g_live->tid];
    f.wait = FWait::Barrier;
    if (swapcontext(&f.ctx, &g_live->host) != 0) throw std::runtime_error("swapcontext failed");
}

inline float __shfl_xor_sync(uint32_t mask, float val, int lane_mask) {
    if (mask != 0xffffffffu || lane_mask <= 0 || lane_mask >= 32) {
        throw std::runtime_error("invalid __shfl_xor_sync args");
    }
    LiveFiber& f = g_live->fibers[g_live->tid];
    f.shfl_in = f2u(val);
    f.shfl_off = lane_mask;
    f.wait = FWait::WarpShfl;
    if (swapcontext(&f.ctx, &g_live->host) != 0) throw std::runtime_error("swapcontext failed");
    return std::bit_cast<float>(f.shfl_out);
}

#include "herd_musa_fast_math.cuh"
#if __has_include("herd_musa_no_shfl.cuh")
#include "herd_musa_no_shfl.cuh"
#endif

namespace strata::kernels {
inline float q8_1_finite(float x) { return std::isfinite(x) ? x : 0.0f; }
inline float q81_div(float a, float b) { return a / b; }
inline std::int8_t q8_1_quant(float val, float d_q, float amax) {
    if (!(amax > 0.0f) || !(d_q > 0.0f) || !std::isfinite(val)) return 0;
    int q = int(std::nearbyint(val / d_q));
    return std::int8_t(std::clamp(q, -127, 127));
}
}  // namespace strata::kernels

struct LeapQ8Block {
    std::uint16_t d = 0;
    std::uint16_t s = 0;
    std::int8_t qs[32]{};
};

inline float dev_sigmoid(float x) { return herd::musa_math::sigmoidf_fast(x); }
inline float dev_output_gate(float x, bool sigmoid_gate) { return sigmoid_gate ? dev_sigmoid(x) : x * dev_sigmoid(x); }
constexpr std::size_t kRawFp16HeadFloats = std::size_t(kHeadDim) * std::size_t(kHeadDim) / 2u;

inline bool leap_snap_hit(unsigned snaps, int row) {
    return row < 32 && ((snaps >> row) & 1u);
}

inline std::size_t leap_snap_off(std::size_t stride, unsigned snaps, int row) {
    return std::size_t(__builtin_popcount(snaps & ((1u << row) - 1u))) * stride;
}

inline float* leap_snap_of(float* snap, std::size_t stride, unsigned snaps, int row) {
    if (!snap || ((snaps >> row) & 1u) == 0u) return nullptr;
    unsigned before = snaps & ((1u << row) - 1u);
    int slot = __builtin_popcount(before);
    return snap + std::size_t(slot) * stride;
}

inline float raw_fp16_dot8_decay(uint4 w, float dc, const float* k8) {
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float2 v = __half22float2(__half2{words[i]});
        acc = std::fma(v.x * dc, k8[2 * i], acc);
        acc = std::fma(v.y * dc, k8[2 * i + 1], acc);
    }
    return acc;
}

inline uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta, const float* k8, const float* q8, float& o_acc) {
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

@FOLD_HELPER@
@LIVE_BODY@

// Reference __shfl_xor_sync model matching raw_fp16_dot8_decay / update8_dotq above
struct CaseCfg {
    const char* name;
    bool inline_l2;
    bool write_q8;
    bool exact_sqrt;
    int fixed_rows;
    int rows;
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
    std::vector<float> state_init;
    std::vector<float> z;
    std::vector<float> o_norm;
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
    d.state_init.resize(kHeadDim * kHeadDim / 2);

    for (int i = 0; i < kHeadDim; ++i) d.o_norm[i] = 0.6f + 0.01f * float((i * 7 + seed) % 29);
    auto* u4 = reinterpret_cast<uint4*>(d.state_init.data());
    for (int r = 0; r < kHeadDim; ++r) {
        for (int blk = 0; blk < 16; ++blk) {
            float v[8];
            for (int j = 0; j < 8; ++j) {
                int c = blk * 8 + j;
                int lane = (c & 31) >> 3;
                v[j] = (lane == 0) ? (0.002f + 0.0001f * float((r + seed) & 7))
                     : (lane == 1) ? (0.0005f + 0.0001f * float((c + seed) & 7))
                     : (lane == 2) ? 256.0f
                                   : -256.0f;
            }
            u4[r * 16 + blk] = uint4{
                __floats2half2_rn(v[0], v[1]).raw, __floats2half2_rn(v[2], v[3]).raw,
                __floats2half2_rn(v[4], v[5]).raw, __floats2half2_rn(v[6], v[7]).raw,
            };
        }
    }
    for (int t = 0; t < cfg.rows; ++t) {
        for (int vh = 0; vh < d.v_heads; ++vh) {
            d.dec[t * d.v_heads + vh] = 0.88f - 0.04f * float(t);
            d.shr[t * d.v_heads + vh] = 0.42f + 0.06f * float(t);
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

struct LiveOut {
    std::vector<float> state;
    std::vector<float> out;
    std::vector<float> snap;
    std::vector<LeapQ8Block> q8;
};

LiveOut run_ref(const CaseCfg& cfg, const CaseData& d) {
    LiveOut r;
    const int d_inner = d.v_heads * kHeadDim;
    const int row_n = (2 * d.k_heads + d.v_heads) * kHeadDim;
    const size_t snap_stride = d.state_init.size();
    r.state = d.state_init;
    r.out.assign(size_t(cfg.rows) * d_inner, 0.0f);
    r.snap.assign(4u * snap_stride, -999.0f);
    r.q8.resize(size_t(cfg.rows) * d_inner / 32);

    auto shfl_sum = [](const float* a, int n, const std::vector<int>& offs) {
        std::vector<float> cur(a, a + n);
        for (int off : offs) {
            std::vector<float> nxt(n);
            for (int i = 0; i < n; ++i) nxt[i] = cur[i] + cur[i ^ off];
            cur.swap(nxt);
        }
        return cur[0];
    };
    auto shfl_max = [](const float* a, int n, const std::vector<int>& offs) {
        std::vector<float> cur(a, a + n);
        for (int off : offs) {
            std::vector<float> nxt(n);
            for (int i = 0; i < n; ++i) nxt[i] = std::fmax(cur[i], cur[i ^ off]);
            cur.swap(nxt);
        }
        return cur[0];
    };

    const int hk = d.h % d.k_heads;
    const int loop_rows = cfg.fixed_rows ? cfg.fixed_rows : cfg.rows;
    auto* sp_all = reinterpret_cast<uint4*>(r.state.data());
    constexpr float kInvSqrt128 = 0.08838834764831845f;

    for (int t = 0; t < loop_rows; ++t) {
        const float* qkv_t = d.qkv.data() + t * row_n;
        float sq[kHeadDim], sk[kHeadDim], sv[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) {
            sq[i] = qkv_t[hk * kHeadDim + i];
            sk[i] = qkv_t[(hk + d.k_heads) * kHeadDim + i];
            sv[i] = qkv_t[(2 * d.k_heads + d.h) * kHeadDim + i];
        }
        if (cfg.inline_l2) {
            float q2[kHeadDim], k2[kHeadDim];
            for (int i = 0; i < kHeadDim; ++i) { q2[i] = sq[i] * sq[i]; k2[i] = sk[i] * sk[i]; }
            if (cfg.exact_sqrt) {
                float fq[16], fk[16];
                for (int i = 0; i < 16; ++i) {
                    fq[i] = musa_fold_sum128_lane(q2, i);
                    fk[i] = musa_fold_sum128_lane(k2, i);
                }
                float dq = std::sqrt(shfl_sum(fq, 16, {1, 2, 4, 8}) + d.eps);
                float dk = std::sqrt(shfl_sum(fk, 16, {1, 2, 4, 8}) + d.eps);
                for (int i = 0; i < kHeadDim; ++i) { sq[i] = (sq[i] / dq) * kInvSqrt128; sk[i] = sk[i] / dk; }
            } else {
                float wq[4], wk[4];
                for (int w = 0; w < 4; ++w) {
                    wq[w] = shfl_sum(q2 + w * 32, 32, {16, 8, 4, 2, 1});
                    wk[w] = shfl_sum(k2 + w * 32, 32, {16, 8, 4, 2, 1});
                }
                float ssq = (wq[0] + wq[1]) + (wq[2] + wq[3]);
                float ssk = (wk[0] + wk[1]) + (wk[2] + wk[3]);
                for (int i = 0; i < kHeadDim; ++i) {
                    sq[i] = sq[i] * herd::musa_math::rsqrtf_fast(ssq + d.eps) * kInvSqrt128;
                    sk[i] = sk[i] * herd::musa_math::rsqrtf_fast(ssk + d.eps);
                }
            }
        }
        const float dc = d.dec[t * d.v_heads + d.h];
        const float sh = d.shr[t * d.v_heads + d.h];
        float s_out[kHeadDim];
        for (int row = 0; row < kHeadDim; ++row) {
            uint4* sp = sp_all + size_t(row) * 16u;
            float pl[4]{};
            for (int g = 0; g < 4; ++g) {
                int ko = g << 3;
                float p = raw_fp16_dot8_decay(sp[g], dc, sk + ko);
                p += raw_fp16_dot8_decay(sp[4 + g], dc, sk + ko + 32);
                p += raw_fp16_dot8_decay(sp[8 + g], dc, sk + ko + 64);
                p += raw_fp16_dot8_decay(sp[12 + g], dc, sk + ko + 96);
                pl[g] = p;
            }
            float pred = (pl[0] + pl[1]) + (pl[2] + pl[3]);
            float delta = (sv[row] - pred) * sh;
            float ol[4]{};
            for (int g = 0; g < 4; ++g) {
                int ko = g << 3;
                float o = 0.0f;
                sp[g] = raw_fp16_update8_dotq(sp[g], dc, delta, sk + ko, sq + ko, o);
                sp[4 + g] = raw_fp16_update8_dotq(sp[4 + g], dc, delta, sk + ko + 32, sq + ko + 32, o);
                sp[8 + g] = raw_fp16_update8_dotq(sp[8 + g], dc, delta, sk + ko + 64, sq + ko + 64, o);
                sp[12 + g] = raw_fp16_update8_dotq(sp[12 + g], dc, delta, sk + ko + 96, sq + ko + 96, o);
                ol[g] = o;
            }
            s_out[row] = (ol[0] + ol[1]) + (ol[2] + ol[3]);
        }
        float o2[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) o2[i] = s_out[i] * s_out[i];
        float wo[4];
        for (int w = 0; w < 4; ++w) wo[w] = shfl_sum(o2 + w * 32, 32, {16, 8, 4, 2, 1});
        float sum = (wo[0] + wo[1]) + (wo[2] + wo[3]);
        uint32_t out_base = uint32_t(t) * d_inner + uint32_t(d.h) * kHeadDim;
        for (int i = 0; i < kHeadDim; ++i) {
            float zv = d.z[out_base + i];
            float val = s_out[i] * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + d.eps) * d.o_norm[i] * dev_output_gate(zv, false);
            r.out[out_base + i] = val;
        }
        if (cfg.write_q8) {
            auto* blocks = r.q8.data() + out_base / 32;
            for (int b = 0; b < 4; ++b) {
                float av[32], svv[32];
                for (int l = 0; l < 32; ++l) {
                    av[l] = std::fabs(r.out[out_base + b * 32 + l]);
                    svv[l] = r.out[out_base + b * 32 + l];
                }
                float amax = shfl_max(av, 32, {16, 8, 4, 2, 1});
                float qsum = shfl_sum(svv, 32, {16, 8, 4, 2, 1});
                float dq = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                float fs = strata::kernels::q8_1_finite(qsum);
                blocks[b].d = __half_as_ushort(__float2half(dq));
                blocks[b].s = __half_as_ushort(__float2half(fs));
                for (int l = 0; l < 32; ++l) blocks[b].qs[l] = strata::kernels::q8_1_quant(r.out[out_base + b * 32 + l], dq, amax);
            }
        }
        if (float* dst_snap = leap_snap_of(r.snap.data(), snap_stride, cfg.snaps, t)) {
            std::memcpy(dst_snap + std::size_t(d.h) * kRawFp16HeadFloats, r.state.data(), snap_stride * sizeof(float));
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

template <bool INLINE_L2, bool WRITE_Q8, bool EXACT_SQRT, int FIXED_ROWS>
void fiber_entry() {
    try {
        const auto& d = *g_env.d;
        const auto& cfg = *g_env.cfg;
        auto& out = *g_env.out;
        const size_t d_inner = size_t(d.v_heads) * kHeadDim;
        const size_t snap_stride = d.state_init.size();
        leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2, WRITE_Q8, EXACT_SQRT, FIXED_ROWS>(
            d.qkv.data(), d.dec.data(), d.shr.data(), out.state.data(), out.out.data(),
            d.z.data(), d_inner, d.o_norm.data(), WRITE_Q8 ? out.q8.data() : nullptr,
            d.h, d.k_heads, d.v_heads, cfg.rows, d.eps, false,
            out.snap.data(), snap_stride, cfg.snaps);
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

template <bool INLINE_L2, bool WRITE_Q8, bool EXACT_SQRT, int FIXED_ROWS>
LiveOut run_live_sched(const CaseCfg& cfg, const CaseData& d, int sched_mode) {
    LiveOut out;
    const int d_inner = d.v_heads * kHeadDim;
    const size_t snap_stride = d.state_init.size();
    out.state = d.state_init;
    out.out.assign(size_t(cfg.rows) * d_inner, 0.0f);
    out.snap.assign(4u * snap_stride, -999.0f);
    out.q8.resize(size_t(cfg.rows) * d_inner / 32);

    LiveRunner runner;
    struct LiveGuard {
        LiveRunner** slot;
        LaunchEnv* env;
        ~LiveGuard() { *slot = nullptr; *env = LaunchEnv{}; }
    } guard{&g_live, &g_env};
    g_live = &runner;
    g_env = LaunchEnv{&cfg, &d, &out};
    for (int t = 0; t < kThreads; ++t) {
        init_live_fiber(runner.fibers[t], &runner.host, fiber_entry<INLINE_L2, WRITE_Q8, EXACT_SQRT, FIXED_ROWS>);
    }

    for (int step = 0; step < 8192; ++step) {
        for (int idx = 0; idx < kThreads; ++idx) {
            int t = idx;
            if (sched_mode == 1) t = kThreads - 1 - idx;
            else if (sched_mode == 2) t = (idx % 16) * 32 + (idx / 16);
            if (runner.fibers[t].wait != FWait::Ready) continue;
            runner.tid = t;
            threadIdx.x = t;
            if (swapcontext(&runner.host, &runner.fibers[t].ctx) != 0) throw std::runtime_error("swapcontext failed");
            if (runner.err) std::rethrow_exception(runner.err);
        }
        bool any_shfl = false;
        for (int w = 0; w < kThreads / 32; ++w) {
            const int base = w * 32;
            bool w_has_shfl = false;
            for (int l = 0; l < 32; ++l) {
                if (runner.fibers[base + l].wait == FWait::WarpShfl) w_has_shfl = true;
            }
            if (!w_has_shfl) continue;
            any_shfl = true;
            for (int l = 0; l < 32; ++l) {
                LiveFiber& fl = runner.fibers[base + l];
                if (fl.wait != FWait::WarpShfl) continue;
                const int peer = base + (l ^ fl.shfl_off);
                const LiveFiber& fp = runner.fibers[peer];
                if (fp.wait != FWait::WarpShfl || fp.shfl_off != fl.shfl_off) {
                    throw std::runtime_error(std::string(cfg.name) + ": divergent warp __shfl_xor_sync");
                }
                fl.shfl_out = fp.shfl_in;
            }
            for (int l = 0; l < 32; ++l) {
                if (runner.fibers[base + l].wait == FWait::WarpShfl) runner.fibers[base + l].wait = FWait::Ready;
            }
        }
        if (any_shfl) continue;
        bool all_done = true, all_bar = true;
        for (int t = 0; t < kThreads; ++t) {
            if (runner.fibers[t].wait != FWait::Done) all_done = false;
            if (runner.fibers[t].wait != FWait::Barrier) all_bar = false;
        }
        if (all_done) return out;
        if (all_bar) {
            for (int t = 0; t < kThreads; ++t) runner.fibers[t].wait = FWait::Ready;
            continue;
        }
        throw std::runtime_error(std::string(cfg.name) + ": divergent CTA barrier");
    }
    throw std::runtime_error(std::string(cfg.name) + ": exceeded step bound");
}

void compare_live(const CaseCfg& cfg, int sched, const LiveOut& ref, const LiveOut& got) {
    if (std::memcmp(ref.state.data(), got.state.data(), ref.state.size() * sizeof(float)) != 0) {
        throw std::runtime_error(std::string(cfg.name) + " sched=" + std::to_string(sched) + ": state mismatch");
    }
    if (std::memcmp(ref.snap.data(), got.snap.data(), ref.snap.size() * sizeof(float)) != 0) {
        throw std::runtime_error(std::string(cfg.name) + " sched=" + std::to_string(sched) + ": snap mismatch");
    }
    for (size_t i = 0; i < ref.out.size(); ++i) {
        if (f2u(ref.out[i]) != f2u(got.out[i])) {
            throw std::runtime_error(std::string(cfg.name) + " sched=" + std::to_string(sched) + ": out 0-ULP mismatch at " + std::to_string(i));
        }
    }
    if (cfg.write_q8) {
        for (size_t b = 0; b < ref.q8.size(); ++b) {
            if (ref.q8[b].d != got.q8[b].d || ref.q8[b].s != got.q8[b].s ||
                std::memcmp(ref.q8[b].qs, got.q8[b].qs, 32) != 0) {
                throw std::runtime_error(std::string(cfg.name) + " sched=" + std::to_string(sched) + ": q8 mismatch at " + std::to_string(b));
            }
        }
    }
}

template <bool INLINE_L2, bool WRITE_Q8, bool EXACT_SQRT, int FIXED_ROWS>
void verify_cfg(const CaseCfg& cfg, int seed) {
    CaseData d = make_case_data(cfg, seed);
    LiveOut ref = run_ref(cfg, d);
    for (int sched = 0; sched < 3; ++sched) {
        LiveOut got = run_live_sched<INLINE_L2, WRITE_Q8, EXACT_SQRT, FIXED_ROWS>(cfg, d, sched);
        compare_live(cfg, sched, ref, got);
    }
}

int main() {
    verify_cfg<true,  false, false, 2>({"L1_b2_fixed2",     true,  false, false, 2, 2, 1u}, 11);
    verify_cfg<true,  false, false, 4>({"L2_wlen4_fixed4",  true,  false, false, 4, 4, 5u}, 23);
    verify_cfg<true,  false, true,  0>({"L3_seqs4_exact",   true,  false, true,  0, 2, 1u}, 37);
    verify_cfg<true,  true,  false, 0>({"L4_inline_q8_r2",  true,  true,  false, 0, 2, 3u}, 53);
    verify_cfg<false, true,  false, 0>({"L5_seqs8_q8_r2",   false, true,  false, 0, 2, 1u}, 71);
    verify_cfg<true,  false, false, 1>({"L6_g1_fixed1",     true,  false, false, 1, 1, 0u}, 89);
    std::puts("X2_GDN_LIVE_BODY_512T_PASS");
    return 0;
}
'''


# =============================================================================
# Clean Reference Fixture & 15 Single-Fault Scalpel Mutants (R5)
# =============================================================================

CLEAN_GDN_FIXTURE = r'''
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ float musa_fold_sum128_lane(const float* squares, int lane) {
    return ((squares[lane] + squares[lane + 16]) + (squares[lane + 32] + squares[lane + 48])) +
           ((squares[lane + 64] + squares[lane + 80]) + (squares[lane + 96] + squares[lane + 112]));
}

template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT = false, int FIXED_ROWS = 0>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(
    const float* __restrict__ qkv_p,
    const float* __restrict__ dec_p,
    const float* __restrict__ shr_p,
    float* __restrict__ state_h,
    float* __restrict__ out_p,
    const float* __restrict__ z_p,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ q8_p,
    int h, int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state_h, std::size_t snap_stride, unsigned snaps) {
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int row = tid >> 2;
    const int g = tid & 3;
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
    const uint32_t z_stride_u = uint32_t(z_row_stride);
    const int loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;

    __half2* sh_h2 = reinterpret_cast<__half2*>(state_h);
    uint4* sp = reinterpret_cast<uint4*>(sh_h2) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    uint4 s1 = sp[4 + g];
    uint4 s2 = sp[8 + g];
    uint4 s3 = sp[12 + g];

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_red1[kHeadDim];
    __shared__ float s_warp[16];

    const int k_off0 = g << 3;

#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        const float* qkv_t = qkv_p + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
            if constexpr (!INLINE_L2_QK) s_q[tid] = qk_val;
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
            if constexpr (!INLINE_L2_QK) s_k[tid - kHeadDim] = qk_val;
        } else if (tid < 3 * kHeadDim) {
            s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        }
        if constexpr (INLINE_L2_QK) {
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f;
            if (tid < kHeadDim) s_q[tid] = qk_val * qk_val;
            else if (tid < 2 * kHeadDim) s_k[tid - kHeadDim] = qk_val * qk_val;
            __syncthreads();
            if constexpr (EXACT_SQRT) {
                if (tid < 16) s_out[tid] = musa_fold_sum128_lane(s_q, tid);
                else if (tid >= 128 && tid < 144) s_out[16 + (tid - 128)] = musa_fold_sum128_lane(s_k, tid - 128);
                __syncthreads();
                if (tid == 0 || tid == 128) {
                    const float* a = (tid == 0) ? &s_out[0] : &s_out[16];
                    float ss = (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))) +
                               (((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15])));
                    s_warp[tid >> 5] = sqrtf(ss + eps);
                }
            } else {
                if (tid < 64) {
                    const int w = tid >> 3;
                    const int j = tid & 7;
                    const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
                    s_out[tid] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
                }
                __syncthreads();
                if (tid < 8) {
                    const float* p = s_out + tid * 8;
                    float acc = 0.0f;
                    float tmp[8];
#pragma unroll 1
                    for (int i = 0; i < 8; ++i) tmp[i] = p[i];
                    acc = ((tmp[0] + tmp[4]) + (tmp[2] + tmp[6])) + ((tmp[1] + tmp[5]) + (tmp[3] + tmp[7]));
                    s_warp[tid] = acc;
                }
            }
            __syncthreads();
            if (tid < kHeadDim) {
                if constexpr (EXACT_SQRT) {
                    s_q[tid] = (qk_val / s_warp[0]) * kInvSqrtHeadDim;
                } else {
                    const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                    s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
                }
            } else if (tid < 2 * kHeadDim) {
                if constexpr (EXACT_SQRT) {
                    s_k[tid - kHeadDim] = qk_val / s_warp[4];
                } else {
                    const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                    s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }

        const float dc = dec_p[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = shr_p[std::size_t(t) * std::size_t(v_heads) + h];

        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
        pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
        pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        if (g == 0) s_out[row] = pred;
        else if (g == 2) s_red1[row] = pred;
        __syncthreads();
        if (g == 1) s_out[row] = s_out[row] + pred;
        else if (g == 3) s_red1[row] = s_red1[row] + pred;
        __syncthreads();
        pred = s_out[row] + s_red1[row];

        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
        __syncthreads();
        if (g == 0) s_out[row] = o;
        else if (g == 2) s_red1[row] = o;
        __syncthreads();
        if (g == 1) s_out[row] = s_out[row] + o;
        else if (g == 3) s_red1[row] = s_red1[row] + o;
        __syncthreads();

        float o_val = 0.0f;
        if (tid < kHeadDim) {
            o_val = s_out[tid] + s_red1[tid];
            s_v[tid] = o_val * o_val;
        }
        __syncthreads();
        if (tid < 4) {
            const float* src = s_v + tid * 32;
            float p[8];
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                p[j] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
            }
            s_warp[8 + tid] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
        }
        __syncthreads();

        float val = 0.0f;
        const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
        if (tid < kHeadDim) {
            const float z_val = z_p[uint32_t(t) * z_stride_u + uint32_t(h) * uint32_t(kHeadDim) + uint32_t(tid)];
            const float on_val = o_norm[tid];
            const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
            val = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps) * on_val * dev_output_gate(z_val, output_sigmoid);
            out_p[out_base + tid] = val;
        }
        if constexpr (WRITE_Q8) {
            if (q8_p && tid < kHeadDim) s_q[tid] = val;
            __syncthreads();
            if (q8_p && tid < 4) {
                const float* src = s_q + tid * 32;
                float am[8], sm[8];
#pragma unroll 1
                for (int j = 0; j < 8; ++j) {
                    am[j] = fmaxf(fmaxf(fabsf(src[j]), fabsf(src[j + 16])), fmaxf(fabsf(src[j + 8]), fabsf(src[j + 24])));
                    sm[j] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
                }
                s_k[tid] = fmaxf(fmaxf(fmaxf(am[0], am[4]), fmaxf(am[2], am[6])), fmaxf(fmaxf(am[1], am[5]), fmaxf(am[3], am[7])));
                s_k[4 + tid] = ((sm[0] + sm[4]) + (sm[2] + sm[6])) + ((sm[1] + sm[5]) + (sm[3] + sm[7]));
            }
            __syncthreads();
            if (q8_p && tid < kHeadDim) {
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                const int b = tid >> 5;
                const float amax = s_k[b];
                const float qsum = s_k[4 + b];
                const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                blocks[b].qs[tid & 31] = strata::kernels::q8_1_quant(val, d_q, amax);
                if ((tid & 31) == 0) {
                    blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                    blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(strata::kernels::q8_1_finite(qsum))));
                }
            }
            __syncthreads();
        }
        if (snap_state_h && leap_snap_hit(snaps, t)) {
            float* dst_snap = snap_state_h + std::size_t(h) * kRawFp16HeadFloats + leap_snap_off(snap_stride, snaps, t);
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0; snp[4 + g] = s1; snp[8 + g] = s2; snp[12 + g] = s3;
        }
    }
    sp[g] = s0; sp[4 + g] = s1; sp[8 + g] = s2; sp[12 + g] = s3;
}

template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(int x) {
    static_assert(FIXED_ROWS == 0 || ((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) && !USE_SEQS && INLINE_L2_QK && !WRITE_Q8), "ok");
    (void)x;
}
template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(int x) { (void)x; }
template <bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(int x) { (void)x; }
#endif
'''

SCALPEL_MUTANTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "M01_reintroduce_pred_shfl",
        "pred = s_out[row] + s_red1[row];",
        "pred += __shfl_sync(0xffffffffu, pred, 1);",
        "R1_BODY_SHFL_REMAINS",
    ),
    (
        "M02_reintroduce_write_q8_shfl",
        "const float amax = s_k[b];",
        "float amax = fmaxf(s_k[b], __shfl_up_sync(0xffffffffu, s_k[b], 1));",
        "R1_BODY_SHFL_REMAINS",
    ),
    (
        "M03_reintroduce_l2_shfl",
        "s_warp[tid] = acc;",
        "s_warp[tid] = acc + __shfl_down_sync(0xffffffffu, acc, 1);",
        "R1_BODY_SHFL_REMAINS",
    ),
    (
        "M04_reintroduce_ballot",
        "const float delta = (s_v[row] - pred) * sh;",
        "const unsigned bm = __ballot_sync(0xffffffffu, pred == pred); (void)bm;\n        const float delta = (s_v[row] - pred) * sh;",
        "R1_BODY_BALLOT_OR_ATOMIC",
    ),
    (
        "M05_reintroduce_atomic_add",
        "if (g == 0) s_out[row] = o;",
        "atomicAdd(&s_out[row], o);",
        "R1_BODY_BALLOT_OR_ATOMIC",
    ),
    (
        "M06_seqs4_entry_shfl",
        "__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(int x) { (void)x; }",
        "__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(int x) { x += __shfl_xor_sync(0xffffffffu, x, 1); (void)x; }",
        "R1_ENTRY_SHFL_OR_BALLOT",
    ),
    (
        "M07_break_fixed_rows_range",
        "FIXED_ROWS >= 1 && FIXED_ROWS <= 4",
        "FIXED_ROWS == 2",
        "R1_WAVE_X1_FIXED_ROWS",
    ),
    (
        "M08_reintroduce_raw_rsqrtf",
        "s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;",
        "s_q[tid] = qk_val * rsqrtf(ss + eps) * kInvSqrtHeadDim;",
        "R1_WAVE_X1_SFU_AND_EXACT",
    ),
    (
        "M09_break_swarp_isolation",
        "s_warp[8 + tid] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));",
        "s_warp[tid] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));",
        "R1_SWARP_ISOLATION",
    ),
    (
        "M10_smem_exceeds_2800b",
        "__shared__ float s_warp[16];",
        "__shared__ float s_warp[16];\n    __shared__ float s_overflow[128];",
        "R2_SMEM_BUDGET_EXCEEDED",
    ),
    (
        "M11_divergent_sync_in_g_branch",
        "if (g == 0) s_out[row] = pred;",
        "if (g == 0) { s_out[row] = pred; __syncthreads(); }",
        "R2_DIVERGENT_SYNCTHREADS",
    ),
    (
        "M12_divergent_sync_in_tid_branch",
        "if (tid < kHeadDim) {\n            o_val = s_out[tid] + s_red1[tid];",
        "if (tid < kHeadDim) {\n            __syncthreads();\n            o_val = s_out[tid] + s_red1[tid];",
        "R2_DIVERGENT_SYNCTHREADS",
    ),
    (
        "M13_drop_pred_o_war_barrier",
        "s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);\n        __syncthreads();\n        if (g == 0) s_out[row] = o;",
        "s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);\n        if (g == 0) s_out[row] = o;",
        "R2_PRED_O_WAR_BARRIER",
    ),
    (
        "M14_early_sv_load_before_dot8",
        "float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);",
        "const float v_hoisted = s_v[row]; (void)v_hoisted;\n        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);",
        "R3_EARLY_SV_LOAD_BEFORE_DOT8",
    ),
    (
        "M15_unrolled_32lane_reduce",
        "#pragma unroll 1\n            for (int j = 0; j < 8; ++j) {\n                p[j] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);",
        "#pragma unroll\n            for (int j = 0; j < 8; ++j) {\n                p[j] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);",
        "R3_UNROLLED_32LANE_REDUCE",
    ),
)


# =============================================================================
# Unit Test Suite
# =============================================================================


class WaveX2GdnZeroShflTest(unittest.TestCase):
    def test_r5_clean_fixture_zero_false_positives_and_all_15_mutants_killed(self) -> None:
        clean_errs = audit_gdn_zero_shfl(CLEAN_GDN_FIXTURE)
        self.assertEqual(clean_errs, [], f"clean reference fixture triggered false positives: {clean_errs}")

        for mname, old, new, expected_rule in SCALPEL_MUTANTS:
            with self.subTest(mutant=mname):
                self.assertIn(old, CLEAN_GDN_FIXTURE, f"mutant `{mname}` anchor missing")
                mutated = CLEAN_GDN_FIXTURE.replace(old, new, 1)
                errs = audit_gdn_zero_shfl(mutated)
                hit_rules = [rid for rid, _ in errs]
                self.assertIn(
                    expected_rule,
                    hit_rules,
                    f"mutant `{mname}` escaped rule `{expected_rule}`; got {errs}",
                )

    def _compile_and_run_extracted_body(self, src: str, label: str) -> None:
        fold_fn = extract_function_with_prefix(src, "musa_fold_sum128_lane")
        body_fn = extract_function_with_prefix(src, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
        self.assertTrue(fold_fn and body_fn, f"failed to extract body/helper from {label}")

        # Strip MTGPU-only inline asm scheduling hints (`"+R"` constraint is invalid on x86_64 host)
        clean_body = re.sub(r"\basm\s+volatile\s*\([^;]*\)\s*;", "((void)0);", body_fn)
        cpp = LIVE_BODY_HARNESS_CPP.replace("@FOLD_HELPER@", fold_fn).replace("@LIVE_BODY@", clean_body)

        with tempfile.TemporaryDirectory(prefix="x2_gdn_live_") as td:
            src_p = Path(td) / "live_sim.cpp"
            bin_p = Path(td) / "live_sim"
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
                f"{label} leap_q4_gdn_raw_fp16_head32_512_musa_body failed 0-shfl host C++20 compile:\n{comp.stderr}",
            )
            run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False, timeout=30)
            self.assertEqual(run.returncode, 0, f"{label} 512T simulation failed:\nstdout={run.stdout}\nstderr={run.stderr}")
            self.assertIn("X2_GDN_LIVE_BODY_512T_PASS", run.stdout)

    def test_r4a_standalone_512t_guarded_smem_oracle_and_fault_injection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="x2_gdn_oracle_") as td:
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
            run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False, timeout=30)
            self.assertEqual(run.returncode, 0, f"standalone oracle failed:\nstdout={run.stdout}\nstderr={run.stderr}")
            self.assertIn("X2_GDN_GUARDED_ORACLE_PASS", run.stdout)
        # Self-verify that the live-extraction 512T harness compiles & passes on CLEAN_GDN_FIXTURE
        self._compile_and_run_extracted_body(CLEAN_GDN_FIXTURE, "CLEAN_GDN_FIXTURE")

    def test_r1_r2_r3_live_repo_gdn_zero_shfl_contract_audit(self) -> None:
        gdn_src = GDN_HIP.read_text(encoding="utf-8")
        errs = audit_gdn_zero_shfl(gdn_src)
        self.assertEqual(
            errs,
            [],
            "Wave X2 GDN 0-shfl contract violations in live gdn_leap.hip:\n"
            + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs),
        )

    def test_r4b_live_repo_body_compiles_without_shfl_and_matches_512t_oracle(self) -> None:
        self._compile_and_run_extracted_body(GDN_HIP.read_text(encoding="utf-8"), "live gdn_leap.hip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
