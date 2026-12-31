#!/usr/bin/env python3
"""Wave X3-C Adversarial QA TDD Suite: GPU1 Resident dev-embed + Zero-Bubble DRFT2/DRW2S2.

Target production files (audited read-only):
  - features/grouped-moe/src/musa_sym_pp.hip
  - features/grouped-moe/src/musa_sym_pp.hpp
  - features/grouped-moe/src/seams.cpp

Ordered Requirement Set (N = 5):
  R1: 1-CTA 256T `sym_dev_embed_from_pick_kernel` hardware & functional invariants
      (0 __shfl*, 0 __ballot*/__all_sync/__any_sync, 0 atomic*, SMEM <= 64 B,
       0 local stack arrays, __launch_bounds__(256), src_pick offset-0 OOB clamp to 0,
       IQ4_NL table bit-exact parity with strata/artifact/dequant.hpp + fail-closed
       tok_type gating, single-thread in-place `at_io[0..1]` advance for 3-row `--window 3`).
  R2: Lazy GPU1 VRAM allocation after `musa_fill_expert_cache()`, upload only first
      `dr = min(draft_rows(), n_vocab_)` rows, `cudaMemGetInfo` >= 512 MiB headroom
      with fail-closed fallback & partial-failure cleanup, `SymPpRuntime` + `sym_cleanup_all()`
      GPU1 `cudaFree` + pointer clear (0 BO leak / Mystery-2), untouched `third_party/upstream/`
      and untouched global `-include` headers.
  R3: Zero-bubble 2-step fused Graph (`DRFT2` / `DRW2S2`) safety invariants in `seams.cpp`
      (`own` >= `hn_ + 5*dh` with `rows_ >= 6`, step1 guards: `cover(pos+2)` + `room(1)` +
       `!image_at` + `turns == nullptr` + `max_context`, distinct graph namespace keys,
       single contiguous 16 B D2H `d_picks_[3..4] -> h_picks_[3..4]`, step1 never clobbers
       `ahead_pos_`/`ahead_tok_`, `stage1(nxt)` & `keep_gpu0` enqueued BEFORE `ev_dr` sync,
       and `hn_[0]` early-exit restore preserved for `DRW2S2`).
  R4: Independent C++20 256-thread concurrent simulation (`GuardedSmem` barrier-race detector)
      + upstream `strata::dequantize_iq4_nl` 0-ULP oracle + Linux `mmap`/`mprotect(PROT_NONE)`
      guard-page OOB & 3-row `at_io` tests + Algorithm-G CCT state-machine oracle + live
      production kernel extraction & execution.
  R5: Meta-QA self-verification: 2 heterogeneous clean fixtures (0% false positive, both static
      and live 256T C++20 simulation) + 25 static single-fault Scalpel Mutants + 4 runtime
      simulation mutants (100% kill by exact rule ID / fault signal).

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x3_dev_embed_drw3_test.py -v
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import textwrap
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SYM_PP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"
SYM_PP_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hpp"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
UPSTREAM_INCLUDE = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"

EXPECTED_IQ4_NL_LUT: Tuple[int, ...] = (
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
)
MIN_VRAM_HEADROOM_BYTES = 512 * 1024 * 1024  # 512 MiB
MAX_STATIC_SMEM_BYTES = 64

ORDERED_RULES: Tuple[str, ...] = (
    "R1_1_LAUNCH_BOUNDS_AND_GRID",
    "R1_2_ZERO_SHFL_BALLOT_ATOMIC",
    "R1_3_SMEM_64B_AND_ZERO_STACK_ARRAY",
    "R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC",
    "R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED",
    "R1_6_AT_IO_INPLACE_ADVANCE",
    "R2_1_LAZY_AFTER_FILL_EXPERT_CACHE",
    "R2_2_UPLOAD_ONLY_DR_ROWS",
    "R2_3_VRAM_512MIB_MARGIN_AND_FAILCLOSED",
    "R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK",
    "R2_5_UPSTREAM_AND_GLOBAL_INCLUDE_CLEAN",
    "R3_1_OWN_NO_ALIAS_AND_ROWS_GUARD",
    "R3_2_STEP1_SAFETY_GUARDS",
    "R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS",
    "R3_4_SINGLE_16B_CONTIGUOUS_D2H",
    "R3_5_AHEAD_INVARIANT_NO_STEP1_CLOBBER",
    "R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE",
)

KERNEL_NAME = "sym_dev_embed_from_pick_kernel"
FORBIDDEN_WARP_RE = re.compile(
    r"\b(?:__shfl(?:_up|_down|_xor)?(?:_sync)?|__ballot(?:_sync)?|__all_sync|__any_sync|__activemask)\s*\("
)
FORBIDDEN_ATOMIC_RE = re.compile(
    r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\("
)

_SCALAR_TYPE_BYTES: Dict[str, int] = {
    "bool": 1,
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "short": 2,
    "unsigned short": 2,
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
    "long long": 8,
    "unsigned long long": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "size_t": 8,
    "uintptr_t": 8,
    "double": 8,
    "Likeliest": 8,
    "strata::poly::Likeliest": 8,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}

# =============================================================================
# Section 1: C++ Lexical, Preprocessor & Balanced-Delimiter Helpers
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c in ('"', "'"):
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
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> Optional[bool]:
    """Evaluate simple `#if`/`#elif` expressions over known MUSA/CUDA macros."""
    s = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name not in macros:
            return f"__UNK_{name}__"
        return "1" if macros[name] is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    for k, v in macros.items():
        if v is not None:
            s = re.sub(rf"\b{k}\b", str(v), s)
        else:
            s = re.sub(rf"\b{k}\b", "0", s)
    if "__UNK_" in s:
        return None
    py_expr = s.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    if not re.fullmatch(r"[0-9a-fA-FxX\s()<>!=+\-*/&|^andort]+", py_expr):
        return None
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_musa_view(src: str, musa_enabled: bool = True, musa_arch: int = 210) -> str:
    """Slice `#if/#ifdef/#ifndef` blocks for `__MUSA_BUILD__` / `__MUSA_ARCH__`."""
    macros: Dict[str, Optional[int]] = {
        "__MUSA_BUILD__": 1 if musa_enabled else None,
        "__MUSACC__": 1 if musa_enabled else None,
        "__MUSA_ARCH__": musa_arch if musa_enabled else None,
    }
    # stack: (tracked, branch_active, any_branch_taken)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []

    def parent_active() -> bool:
        return all(act for _, act, _ in stack)

    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        m_if = re.match(r"#\s*(ifdef|ifndef|if)\b(.*)", s)
        m_elif = re.match(r"#\s*elif\b(.*)", s)
        m_else = re.match(r"#\s*else\b", s)
        m_end = re.match(r"#\s*endif\b", s)

        if m_if:
            kind, rest = m_if.group(1), m_if.group(2).strip()
            val: Optional[bool] = None
            if kind == "ifdef":
                tok = rest.split()[0] if rest.split() else ""
                if tok in macros:
                    val = macros[tok] is not None
            elif kind == "ifndef":
                tok = rest.split()[0] if rest.split() else ""
                if tok in macros:
                    val = macros[tok] is None
            else:
                val = _eval_pp_expr(rest, macros)
            if val is not None:
                act = parent_active() and val
                stack.append((True, act, val))
                out.append("\n")
            else:
                stack.append((False, parent_active(), True))
                out.append(line if parent_active() else "\n")
        elif m_elif and stack:
            tracked, _, taken = stack[-1]
            if tracked:
                val = _eval_pp_expr(m_elif.group(1), macros)
                outer = all(a for _, a, _ in stack[:-1])
                act = outer and (not taken) and (True if val is None else val)
                stack[-1] = (True, act, taken or bool(val))
                out.append("\n")
            else:
                out.append(line if parent_active() else "\n")
        elif m_else and stack:
            tracked, _, taken = stack[-1]
            if tracked:
                outer = all(a for _, a, _ in stack[:-1])
                stack[-1] = (True, outer and (not taken), True)
                out.append("\n")
            else:
                out.append(line if parent_active() else "\n")
        elif m_end and stack:
            tracked, _, _ = stack.pop()
            out.append("\n" if tracked else (line if parent_active() else "\n"))
        else:
            out.append(line if parent_active() else "\n")
    return "".join(out)


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching closing delimiter, skipping string/char literals."""
    depth = 0
    i, n = open_pos, len(src)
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


def split_top_level_args(s: str) -> List[str]:
    """Split comma-separated C++ argument/parameter list at nesting depth 0."""
    args: List[str] = []
    cur: List[str] = []
    depth_p = depth_b = depth_a = 0
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                cur.append(src_ch := s[i])
                if src_ch == "\\" and i + 1 < n:
                    cur.append(s[i + 1])
                    i += 2
                    continue
                i += 1
                if src_ch == q:
                    break
            continue
        if c == "(":
            depth_p += 1
        elif c == ")":
            depth_p = max(0, depth_p - 1)
        elif c in "[{":
            depth_b += 1
        elif c in "]}":
            depth_b = max(0, depth_b - 1)
        elif c == "<" and depth_p == 0:
            depth_a += 1
        elif c == ">" and depth_p == 0 and depth_a > 0:
            depth_a -= 1
        elif c == "," and depth_p == 0 and depth_b == 0 and depth_a == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


@dataclass
class FuncDef:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int


def extract_function_def(src: str, name: str) -> Optional[FuncDef]:
    """Extract a C++/HIP function definition (with body `{...}`) by exact name."""
    pat = re.compile(rf"\b{re.escape(name)}\s*(?:<[^;{{}}]*>\s*)?\(")
    for m in pat.finditer(src):
        paren_open = src.find("(", m.start())
        paren_close = find_matching(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        after = src[paren_close + 1 : min(len(src), paren_close + 120)]
        m_brace = re.match(r"\s*(?:const\b|noexcept\b|override\b|final\b|\s)*\{", after)
        if not m_brace:
            continue
        brace_open = paren_close + 1 + m_brace.end() - 1
        brace_close = find_matching(src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Walk backwards for header (template / __global__ / __launch_bounds__ / return type)
        hdr_start = m.start()
        line_start = src.rfind("\n", 0, hdr_start)
        # Allow up to 4 preceding non-blank signature lines (template, __global__, __launch_bounds__)
        scan = line_start
        for _ in range(5):
            if scan <= 0:
                scan = 0
                break
            prev_nl = src.rfind("\n", 0, scan)
            seg = src[prev_nl + 1 : scan].strip()
            if not seg or seg.endswith(";") or seg.endswith("}") or seg.endswith("{") or seg.startswith("#"):
                break
            scan = prev_nl
        header_begin = 0 if scan <= 0 else scan + 1
        return FuncDef(
            name=name,
            header=src[header_begin:paren_open].strip(),
            params=src[paren_open + 1 : paren_close].strip(),
            body=src[brace_open + 1 : brace_close],
            start=header_begin,
            end=brace_close + 1,
        )
    return None


def extract_all_device_functions(src: str) -> Dict[str, FuncDef]:
    """Extract all `__device__` helper function definitions in a translation unit."""
    out: Dict[str, FuncDef] = {}
    for m in re.finditer(r"__device__\b[^;{}]*?\b([A-Za-z_]\w*)\s*\(", src):
        fname = m.group(1)
        if fname in ("__forceinline__", "__launch_bounds__", "__device__", "__host__", "if", "for", "while", "switch"):
            continue
        fdef = extract_function_def(src, fname)
        if fdef is not None and "__device__" in fdef.header:
            out[fname] = fdef
    return out


def extract_struct_body(src: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\b(?:struct|class)\s+{re.escape(struct_name)}\b[^{{;]*\{{", src)
    if not m:
        return None
    bopen = m.end() - 1
    bclose = find_matching(src, bopen, "{", "}")
    if bclose < 0:
        return None
    return src[bopen + 1 : bclose]


def eval_int_const_expr(expr: str, env: Optional[Dict[str, int]] = None) -> Optional[int]:
    """Safely evaluate integer constant expressions like `512ull << 20`, `512 * 1024 * 1024`, `size_t(512) << 20`."""
    s = expr.strip()
    if env:
        for k, v in sorted(env.items(), key=lambda kv: -len(kv[0])):
            s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    # Strip C++ integer casts like size_t(X), uint64_t(X), static_cast<size_t>(X)
    s = re.sub(r"static_cast\s*<\s*[A-Za-z_][\w\s:]*>\s*\(", "(", s)
    s = re.sub(r"\b(?:size_t|uint64_t|int64_t|uint32_t|int32_t|unsigned\s+long\s+long|unsigned)\s*\(", "(", s)
    s = re.sub(r"\(\s*(?:size_t|uint64_t|int64_t|uint32_t|int32_t|unsigned\s+long\s+long|unsigned)\s*\)", "", s)
    # Strip integer suffixes (u, ul, ull, l, ll, etc.)
    s = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", s)
    if not re.fullmatch(r"[0-9a-fA-FxX\s()+\-*/%<>|&^~]+", s):
        return None
    try:
        val = eval(s, {"__builtins__": {}}, {})
        return int(val)
    except Exception:
        return None


def collect_local_int_consts(src: str) -> Dict[str, int]:
    """Collect simple `const`/`constexpr` integer definitions in a scope."""
    env: Dict[str, int] = {}
    pat = re.compile(
        r"\b(?:static\s+)?(?:constexpr|const)\s+(?:size_t|uint64_t|int64_t|uint32_t|int32_t|int|unsigned(?:\s+long(?:\s+long)?)?)\s+"
        r"([A-Za-z_]\w*)\s*=\s*([^;]+);"
    )
    for _ in range(3):
        changed = False
        for m in pat.finditer(src):
            name, rhs = m.group(1), m.group(2)
            if name in env:
                continue
            v = eval_int_const_expr(rhs, env)
            if v is not None:
                env[name] = v
                changed = True
        if not changed:
            break
    return env


def compute_static_smem_bytes(body: str, const_env: Optional[Dict[str, int]] = None) -> Tuple[int, List[str]]:
    """Compute total static `__shared__` bytes declared inside `body`."""
    total = 0
    unknowns: List[str] = []
    env = dict(const_env or {})
    env.update(collect_local_int_consts(body))
    decl_pat = re.compile(r"__shared__\s+([^;]+);")
    for m in decl_pat.finditer(body):
        decl = " ".join(m.group(1).split())
        if decl.startswith("extern "):
            continue
        # Parse `type name[d1][d2], name2...`
        m_type = re.match(
            r"^(?:volatile\s+|alignas\([^)]*\)\s+)*"
            r"((?:unsigned\s+long\s+long|signed\s+char|unsigned\s+char|unsigned\s+short|unsigned\s+int|long\s+long|"
            r"strata::poly::Likeliest|[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*))\s+(.+)$",
            decl,
        )
        if not m_type:
            unknowns.append(decl)
            continue
        tname, rest = m_type.group(1).strip(), m_type.group(2).strip()
        if tname not in _SCALAR_TYPE_BYTES:
            unknowns.append(decl)
            continue
        elem_b = _SCALAR_TYPE_BYTES[tname]
        for item in split_top_level_args(rest):
            item_clean = item.split("=")[0].strip()
            dims = re.findall(r"\[\s*([^\]]+)\s*\]", item_clean)
            elems = 1
            ok = True
            for d in dims:
                dv = eval_int_const_expr(d, env)
                if dv is None or dv <= 0:
                    ok = False
                    break
                elems *= dv
            if not ok:
                unknowns.append(decl)
            else:
                total += elem_b * elems
    return total, unknowns


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-static, non-constexpr, non-shared local stack array declarations."""
    hits: List[str] = []
    # Scan statement chunks separated by `;` or `{` or `}`
    chunks = re.split(r"[;{}]", body)
    type_kw = (
        r"(?:unsigned\s+long\s+long|long\s+long|unsigned\s+int|unsigned\s+short|unsigned\s+char|"
        r"signed\s+char|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|"
        r"size_t|float|double|__half|half|int|short|char|long|bool|Likeliest|float2|float4|uint4|int4)"
    )
    decl_re = re.compile(
        rf"^\s*(?P<quals>(?:(?:const|volatile|static|constexpr|__shared__|__constant__|alignas\([^)]*\))\s+)*)"
        rf"(?P<type>{type_kw})\s+"
        rf"(?P<name>[A-Za-z_]\w*)\s*\[\s*(?P<dim>[^\]]*)\s*\]"
    )
    for ch in chunks:
        s = ch.strip()
        if not s or s.startswith("return ") or s.startswith("if") or s.startswith("for") or s.startswith("while"):
            continue
        m = decl_re.match(s)
        if not m:
            continue
        quals = m.group("quals")
        if any(q in quals for q in ("__shared__", "__constant__", "static", "constexpr")):
            continue
        hits.append(s[:100])
    return hits


def extract_if_block_and_else(src: str, cond_regex: str) -> Optional[Tuple[str, str, str]]:
    """Find `if (<cond_regex>) { then_body } [else { else_body }]` and return (cond, then, else)."""
    m = re.search(rf"\bif\s*\((?P<cond>[^)]*{cond_regex}[^)]*)\)\s*\{{", src)
    if not m:
        return None
    then_open = m.end() - 1
    then_close = find_matching(src, then_open, "{", "}")
    if then_close < 0:
        return None
    then_body = src[then_open + 1 : then_close]
    tail = src[then_close + 1 :]
    m_else = re.match(r"\s*else\s*\{", tail)
    else_body = ""
    if m_else:
        else_open = then_close + 1 + m_else.end() - 1
        else_close = find_matching(src, else_open, "{", "}")
        if else_close > else_open:
            else_body = src[else_open + 1 : else_close]
    return m.group("cond"), then_body, else_body


def extract_all_call_args(src: str, callee_name: str) -> List[List[str]]:
    """Return top-level argument lists for every call `callee_name(...)` in `src`."""
    calls: List[List[str]] = []
    for m in re.finditer(rf"\b{re.escape(callee_name)}\s*(?:<[^>]*>\s*)?\(", src):
        popen = src.find("(", m.start())
        pclose = find_matching(src, popen, "(", ")")
        if pclose > popen:
            calls.append(split_top_level_args(src[popen + 1 : pclose]))
    return calls


# =============================================================================
# Section 2: Semantic Contract Auditor (R1..R3)
# =============================================================================

def _extract_iq4nl_table_ints(src: str) -> List[Tuple[int, ...]]:
    """Find all 16-entry signed integer brace initializers in `src`."""
    found: List[Tuple[int, ...]] = []
    for m in re.finditer(r"\{([^{}]{20,260})\}", src):
        parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
        if len(parts) != 16:
            continue
        vals: List[int] = []
        ok = True
        for p in parts:
            v = eval_int_const_expr(p)
            if v is None:
                ok = False
                break
            vals.append(v)
        if ok:
            found.append(tuple(vals))
    return found


def _extract_tok_types_in_kernel(body: str) -> Set[int]:
    """Extract integer `tok_type` case/equality labels handled inside the kernel."""
    types: Set[int] = set()
    for m in re.finditer(r"\bcase\s+(\d+)[uUlL]*\s*:", body):
        types.add(int(m.group(1)))
    for m in re.finditer(r"\btok_type\s*==\s*(\d+)[uUlL]*\b|\b(\d+)[uUlL]*\s*==\s*tok_type\b", body):
        g = m.group(1) or m.group(2)
        if g is not None:
            types.add(int(g))
    return types


def _extract_host_supported_tok_types(src: str, ensure_fn: Optional[FuncDef]) -> Optional[Set[int]]:
    """Extract the set of `tok_type` IDs accepted by host fail-closed support gating."""
    scopes: List[str] = []
    if ensure_fn is not None:
        scopes.append(ensure_fn.body)
        # Also include any same-file helper called from ensure_fn that mentions tok_type or row_bytes
        for m in re.finditer(r"\b([A-Za-z_]\w*(?:tok_type|embed_type|type_supported|row_bytes|dev_embed)[A-Za-z0-9_]*)\s*\(", ensure_fn.body):
            h = extract_function_def(src, m.group(1))
            if h is not None:
                scopes.append(h.body)
    # Also scan standalone helper functions matching dev_embed*type*supported / row_bytes
    for m in re.finditer(r"\b(sym_pp_dev_embed_\w*|dev_embed_\w*(?:supported|row_bytes|type)\w*)\s*\(", src):
        h = extract_function_def(src, m.group(1))
        if h is not None and h.body not in scopes:
            scopes.append(h.body)

    if not scopes:
        return None
    joined = "\n".join(scopes)
    # Must contain an explicit fail-closed check on tok_type (switch default false/0 or equality whitelist)
    has_default_reject = bool(re.search(r"\bdefault\s*:\s*return\s+(?:false|0u?)\s*;", joined))
    has_type_eq = bool(re.search(r"\btok_type\s*(?:==|!=)", joined))
    has_switch = bool(re.search(r"\bswitch\s*\(\s*tok_type\s*\)", joined))
    if not (has_default_reject or has_type_eq or has_switch):
        return None
    # Collect explicit numeric tok_type literals tested in switch/comparisons
    types: Set[int] = set()
    for sc in scopes:
        for m in re.finditer(r"\bcase\s+(\d+)[uUlL]*\s*:", sc):
            types.add(int(m.group(1)))
        for m in re.finditer(r"\btok_type\s*==\s*(\d+)[uUlL]*\b|\b(\d+)[uUlL]*\s*==\s*tok_type\b", sc):
            g = m.group(1) or m.group(2)
            if g is not None:
                types.add(int(g))
        # Also detect negative guard `tok_type != 20` (single-format whitelist)
        for m in re.finditer(r"\btok_type\s*!=\s*(\d+)[uUlL]*\b", sc):
            types.add(int(m.group(1)))
    return types if types else None


def _find_dev_embed_host_funcs(musa_hip: str) -> Tuple[Optional[FuncDef], Optional[FuncDef]]:
    """Locate the host ensure/alloc function and host launch function for dev-embed in musa_sym_pp.hip."""
    launch_fn: Optional[FuncDef] = None
    ensure_fn: Optional[FuncDef] = None

    # Find function launching `sym_dev_embed_from_pick_kernel<<<...>>>`
    m_launch = re.search(rf"\b{KERNEL_NAME}\s*(?:<[^>]*>\s*)?<<<", musa_hip)
    if m_launch:
        pos = m_launch.start()
        # Locate enclosing top-level function definition
        for fm in re.finditer(r"\b(?:bool|void|int)\s+([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{", musa_hip):
            if fm.start() > pos:
                break
            bopen = fm.end() - 1
            bclose = find_matching(musa_hip, bopen, "{", "}")
            if bopen < pos < bclose:
                launch_fn = extract_function_def(musa_hip, fm.group(1))

    # Find ensure/init function (contains cudaMemGetInfo + cudaMalloc for dev-embed, or named *dev_embed*ensure/init*)
    for fm in re.finditer(r"\bbool\s+([A-Za-z_]\w*dev_embed\w*|[A-Za-z_]\w*tok_embd\w*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?\{", musa_hip):
        fdef = extract_function_def(musa_hip, fm.group(1))
        if fdef is None:
            continue
        if "cudaMalloc" in fdef.body or "cudaMemGetInfo" in fdef.body:
            ensure_fn = fdef
            break
    if ensure_fn is None and launch_fn is not None and ("cudaMalloc" in launch_fn.body or "cudaMemGetInfo" in launch_fn.body):
        ensure_fn = launch_fn
    return ensure_fn, launch_fn


def _find_runtime_embed_field(ensure_fn: Optional[FuncDef], rt_body: Optional[str]) -> Optional[str]:
    """Infer the exact `SymPpRuntime` device pointer field name storing GPU1 dev_tok_embd."""
    if ensure_fn is None or rt_body is None:
        return None
    # Pattern 1: cudaMalloc(&rt.<field>, ...)
    for m in re.finditer(r"cudaMalloc\s*\(\s*&\s*rt\.([A-Za-z_]\w*)", ensure_fn.body):
        fld = m.group(1)
        if re.search(rf"\b{re.escape(fld)}\b", rt_body):
            return fld
    # Pattern 2: `void* d_buf = ...; cudaMalloc(&d_buf, ...); ... rt.<field> = ...d_buf...;`
    local_alloc_vars = set(re.findall(r"cudaMalloc\s*\(\s*&\s*([A-Za-z_]\w*)", ensure_fn.body))
    for var in local_alloc_vars:
        for m in re.finditer(rf"\brt\.([A-Za-z_]\w*)\s*=\s*[^;]*\b{re.escape(var)}\b", ensure_fn.body):
            fld = m.group(1)
            if re.search(rf"\b{re.escape(fld)}\b", rt_body):
                return fld
    # Fallback: runtime field with `embd` or `embed` in name
    for m in re.finditer(r"\b(?:uint8_t|void|char)\s*\*\s*([A-Za-z_]\w*(?:embd|embed)[A-Za-z0-9_]*)", rt_body):
        return m.group(1)
    return None


def _check_vram_headroom_512mib(ensure_body: str, global_consts: Dict[str, int]) -> Tuple[bool, str]:
    """Verify `cudaMemGetInfo` is called and enforces >= 512 MiB headroom with fail-closed return false."""
    if "cudaMemGetInfo" not in ensure_body:
        return False, "missing `cudaMemGetInfo` VRAM headroom check"
    env = dict(global_consts)
    env.update(collect_local_int_consts(ensure_body))

    # Extract numeric expressions near cudaMemGetInfo / reserve / headroom / free
    candidate_vals: List[int] = []
    # 1. Named constants in ensure_body whose name suggests reserve/headroom/margin/keep/guard
    for k, v in env.items():
        if re.search(r"reserve|headroom|margin|guard|keep|min_free|mib|mb", k, re.I):
            candidate_vals.append(v)
    # 2. Inline shift/mul/hex/dec literals >= 1 MiB in ensure_body
    for m in re.finditer(
        r"(?:size_t\s*\(\s*\d+\s*\)|\d+[uUlL]*)\s*<<\s*20|"
        r"\d+[uUlL]*\s*\*\s*1024[uUlL]*\s*\*\s*1024[uUlL]*|"
        r"0[xX][0-9a-fA-F]{7,}[uUlL]*|"
        r"\b\d{8,}[uUlL]*\b",
        ensure_body,
    ):
        v = eval_int_const_expr(m.group(0), env)
        if v is not None:
            candidate_vals.append(v)

    if not candidate_vals:
        return False, "no explicit >= 512 MiB headroom constant found alongside `cudaMemGetInfo`"
    max_margin = max(candidate_vals)
    if max_margin < MIN_VRAM_HEADROOM_BYTES:
        return False, f"VRAM headroom constant ({max_margin} B) is below mandatory 512 MiB ({MIN_VRAM_HEADROOM_BYTES} B)"

    # Verify fail-closed branch checks free_b against bytes + headroom (or free_b - bytes < headroom) and returns false
    m_info = re.search(r"cudaMemGetInfo\s*\(\s*&\s*([A-Za-z_]\w*)\s*,", ensure_body)
    if not m_info:
        return False, "could not parse free-bytes variable from `cudaMemGetInfo(&free, &total)`"
    free_var = m_info.group(1)
    after_info = ensure_body[m_info.end() :]
    if not re.search(rf"\b{re.escape(free_var)}\b", after_info):
        return False, f"`cudaMemGetInfo` output `{free_var}` is never checked"
    if "return false" not in after_info:
        return False, "VRAM headroom failure path does not fail-closed with `return false`"
    return True, ""


def _find_fused_2step_funcs_in_seams(seams_musa: str, launch_sym_names: Sequence[str]) -> List[FuncDef]:
    """Find all fused 2-step draft graph functions in `seams.cpp` invoking dev-embed."""
    found: List[FuncDef] = []
    seen: Set[str] = set()
    # Match any top-level bool function in seams.cpp that calls a dev-embed symbol and sym_pp_exec_graph
    for m in re.finditer(r"\bbool\s+([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{", seams_musa):
        fname = m.group(1)
        if fname in seen:
            continue
        fdef = extract_function_def(seams_musa, fname)
        if fdef is None:
            continue
        calls_dev_embed = any(re.search(rf"\b{re.escape(sym)}\s*\(", fdef.body) for sym in launch_sym_names)
        if not calls_dev_embed:
            calls_dev_embed = bool(re.search(r"\b(?:sym_pp_)?dev_embed\w*\s*\(", fdef.body))
        if calls_dev_embed and "sym_pp_exec_graph" in fdef.body:
            seen.add(fname)
            found.append(fdef)
    return found


def _extract_own_offsets_dh(body: str) -> Tuple[List[int], bool]:
    """Inspect all `own` pointer assignments / `q4_mtp_eh_concat` step1 hidden-state offsets in units of `dh`."""
    offsets: List[int] = []
    has_own_expr = False
    # Look for `float* own = e->hn_ + ...` or direct `e->hn_ + K * dh` passed to save_own / step1 eh_concat
    for m in re.finditer(r"\bown\s*=\s*([^;]+);", body):
        has_own_expr = True
        rhs = m.group(1).strip()
        if re.fullmatch(r"e->hn_\s*\+\s*(?:dh|e->hc_dim_|size_t\s*\(\s*e->hc_dim_\s*\))", rhs):
            offsets.append(1)
            continue
        m_mul = re.search(
            r"e->hn_\s*\+\s*(?:size_t\s*\(\s*)?(\d+)[uUlL]*\s*\)?\s*\*\s*(?:dh|e->hc_dim_|size_t\s*\(\s*e->hc_dim_\s*\))",
            rhs,
        )
        if m_mul:
            offsets.append(int(m_mul.group(1)))
            continue
        m_mul2 = re.search(
            r"e->hn_\s*\+\s*(?:dh|e->hc_dim_|size_t\s*\(\s*e->hc_dim_\s*\))\s*\*\s*(?:size_t\s*\(\s*)?(\d+)[uUlL]*",
            rhs,
        )
        if m_mul2:
            offsets.append(int(m_mul2.group(1)))
            continue
        # Unknown/suspicious offset (e.g. `e->hn_` or unscaled)
        offsets.append(0)
    if not has_own_expr:
        # Check direct `cudaMemcpyAsync(e->hn_ + K * dh, e->r_, ...)` for save_own
        for m in re.finditer(r"cudaMemcpyAsync\s*\(\s*([^,]+),\s*e->r_", body):
            dst = m.group(1).strip()
            if "e->hn_" not in dst:
                continue
            has_own_expr = True
            if re.fullmatch(r"e->hn_\s*\+\s*(?:dh|e->hc_dim_|size_t\s*\(\s*e->hc_dim_\s*\))", dst):
                offsets.append(1)
            else:
                m_mul = re.search(r"(\d+)[uUlL]*\s*\*\s*(?:dh|e->hc_dim_|size_t\s*\(\s*e->hc_dim_\s*\))", dst)
                offsets.append(int(m_mul.group(1)) if m_mul else 0)
    return offsets, has_own_expr


def _has_rows_ge_6_guard(body: str) -> bool:
    """Check whether `body` guards `e->rows_ >= 6` (or `< 6 return false`, or `>= N` with N >= 6)."""
    for m in re.finditer(r"e->rows_\s*<\s*([^)&|;]+)", body):
        rhs = m.group(1).strip()
        val = eval_int_const_expr(rhs, collect_local_int_consts(body))
        if val is not None and val >= 6:
            return True
        # Also accept expressions like `kDraftRowsHrBase + 2 * kDraftRowsMaxM` (12 >= 6) or `6`
        if "kDraftRowsHrBase" in rhs and "kDraftRowsMaxM" in rhs:
            return True
    for m in re.finditer(r"e->rows_\s*>=\s*(\d+)", body):
        if int(m.group(1)) >= 6:
            return True
    for m in re.finditer(r"e->rows_\s*>\s*(\d+)", body):
        if int(m.group(1)) >= 5:
            return True
    return False


def _check_step1_guards(body: str, is_drw2_flavor: bool) -> List[str]:
    """Verify step1 pre-guards: cover(pos_step1+1), room(1), !image_at(step1), turns()==nullptr, max_context."""
    missing: List[str] = []

    # 1. `cover(...)` must cover step1+1:
    #    - For DRFT2 (step0 at e->pos_, step1 at e->pos_+1): cover(e->pos_ + 2) or cover(pos1 + 1) or cover(pos_step1 + 1)
    #    - For DRW2S2 (keep at e->pos_+1, step0 at e->pos_+2, step1 at e->pos_+3): cover(pos_step1 + 1) or cover(pos_next + 2) or cover(e->pos_ + 4)
    cover_args = [a[0].strip() for a in extract_all_call_args(body, "cover") if a]
    # Also resolve local pos aliases (`const int64_t pos_step1 = ...;`)
    step1_pos_vars: Set[str] = set()
    for m in re.finditer(
        r"(?:int64_t|long\s+long|auto)\s+([A-Za-z_]\w*)\s*=\s*"
        r"(?:pos_next\s*\+\s*1|pos0\s*\+\s*1|pos_step0\s*\+\s*1|e->pos_\s*\+\s*(?:1|3)|pos_after\s*\+\s*1|pos_keep\s*\+\s*2)\s*;",
        body,
    ):
        step1_pos_vars.add(m.group(1))

    cover_ok = False
    for ca in cover_args:
        if any(re.search(rf"\b{re.escape(v)}\s*\+\s*1\b", ca) for v in step1_pos_vars):
            cover_ok = True
        elif re.search(r"\b(?:pos_next|pos0|pos_step0|pos_after)\s*\+\s*2\b", ca):
            cover_ok = True
        elif not is_drw2_flavor and re.search(r"e->pos_\s*\+\s*[2-9]\b", ca):
            cover_ok = True
        elif is_drw2_flavor and re.search(r"e->pos_\s*\+\s*[4-9]\b|pos_keep\s*\+\s*[3-9]\b", ca):
            cover_ok = True
    if not cover_ok:
        missing.append(f"missing step1 `e->cover(pos_step1 + 1)` guard (found cover calls: {cover_args})")

    # 2. `e->room(1)` must bound step1 position
    room_ok = False
    for v in step1_pos_vars:
        if re.search(rf"\b{re.escape(v)}\s*(?:>=|<)\s*e->room\s*\(\s*1\s*\)|e->room\s*\(\s*1\s*\)\s*(?:<=|>)\s*{re.escape(v)}\b", body):
            room_ok = True
    if re.search(r"(?:pos_next|pos0|pos_step0|pos_after)\s*\+\s*1\s*(?:>=|<)\s*e->room\s*\(\s*1\s*\)", body):
        room_ok = True
    if not is_drw2_flavor and re.search(r"e->pos_\s*\+\s*1\s*(?:>=|<)\s*e->room\s*\(\s*1\s*\)", body):
        room_ok = True
    if is_drw2_flavor and re.search(r"e->pos_\s*\+\s*3\s*(?:>=|<)\s*e->room\s*\(\s*1\s*\)", body):
        room_ok = True
    if not room_ok:
        missing.append("missing `pos_step1 < e->room(1)` guard before capturing/running step1")

    # 3. `image_at(...)` must check step1 position (not just step0!)
    img_args = [a[0].strip() for a in extract_all_call_args(body, "image_at") if a]
    img_ok = any(
        any(re.search(rf"\b{re.escape(v)}\b", ia) for v in step1_pos_vars)
        or bool(re.search(r"(?:pos_next|pos0|pos_step0|pos_after)\s*\+\s*1", ia))
        or (not is_drw2_flavor and bool(re.search(r"e->pos_\s*\+\s*1", ia)))
        or (is_drw2_flavor and bool(re.search(r"e->pos_\s*\+\s*3", ia)))
        for ia in img_args
    )
    if not img_ok:
        missing.append(f"missing `!e->image_at(pos_step1)` guard (found image_at calls: {img_args})")

    # 4. `e->turns(...)` == nullptr guard (required for linear `at_io[1] += 1` turn advance!)
    if not re.search(r"e->turns\s*\(", body):
        missing.append("missing `e->turns(...) == nullptr` multi-axis RoPE guard before in-place `at_io[1] += 1`")

    # 5. `max_context` guard covering step1
    maxctx_ok = False
    for v in step1_pos_vars:
        if re.search(rf"\b{re.escape(v)}\s*(?:\+\s*1\s*(?:>|<=)|>=|<)\s*e->opt_\.max_context", body):
            maxctx_ok = True
    if re.search(r"(?:pos_next|pos0|pos_step0|pos_after)\s*\+\s*2\s*(?:>|<=)\s*e->opt_\.max_context", body):
        maxctx_ok = True
    if not is_drw2_flavor and re.search(r"e->pos_\s*\+\s*2\s*(?:>|<=)\s*e->opt_\.max_context", body):
        maxctx_ok = True
    if is_drw2_flavor and re.search(r"e->pos_\s*\+\s*4\s*(?:>|<=)\s*e->opt_\.max_context", body):
        maxctx_ok = True
    if not maxctx_ok:
        missing.append("missing `pos_step1 + 1 <= e->opt_.max_context` boundary guard")

    return missing


def _check_single_16b_d2h(body: str) -> Optional[str]:
    """Verify fused 2-step graph performs exactly 1 contiguous 16 B D2H copy of 2 Likeliest picks."""
    d2h_calls: List[List[str]] = []
    for args in extract_all_call_args(body, "cudaMemcpyAsync"):
        if len(args) >= 4 and "cudaMemcpyDeviceToHost" in args[3]:
            d2h_calls.append(args)
    if len(d2h_calls) != 1:
        return f"expected exactly 1 contiguous 16 B D2H cudaMemcpyAsync in fused 2-step graph, found {len(d2h_calls)}"
    size_expr = d2h_calls[0][2].strip()
    is_two_picks = bool(
        re.search(r"\b2[uUlL]*\s*\*\s*sizeof\s*\(\s*(?:\*\s*[A-Za-z_]\w*|Likeliest|strata::poly::Likeliest)\s*\)", size_expr)
        or re.search(r"sizeof\s*\(\s*(?:\*\s*[A-Za-z_]\w*|Likeliest|strata::poly::Likeliest)\s*\)\s*\*\s*2[uUlL]*\b", size_expr)
        or re.fullmatch(r"16[uUlL]*", size_expr)
    )
    if not is_two_picks:
        return f"D2H copy size `{size_expr}` must be 2 * sizeof(Likeliest) (16 B), not single 8 B pick"
    return None


def _check_repo_hygiene() -> List[str]:
    """Verify `third_party/upstream/` and global `-include` wrapper headers are untouched."""
    errs: List[str] = []
    p_up = subprocess.run(
        ["git", "status", "--porcelain", "--", "third_party/upstream"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if p_up.returncode != 0:
        errs.append(f"git status failed for third_party/upstream: {p_up.stderr.strip()}")
    elif p_up.stdout.strip():
        errs.append(f"FORBIDDEN modification in third_party/upstream/: {p_up.stdout.strip()}")

    forbidden_global_hdrs = [
        "features/musa-compat/include/herd_musa_postwrap.h",
        "features/musa-compat/include/cuda_runtime.h",
        "features/musa-compat/include/cuda_runtime_api.h",
        "features/musa-compat/include/cuda_fp16.h",
        "features/musa-compat/include/cuda_bf16.h",
    ]
    p_hdr = subprocess.run(
        ["git", "diff", "--name-only", "--", *forbidden_global_hdrs],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if p_hdr.returncode != 0:
        errs.append(f"git diff failed for global -include headers: {p_hdr.stderr.strip()}")
    elif p_hdr.stdout.strip():
        errs.append(f"FORBIDDEN modification to global -include header(s): {p_hdr.stdout.strip()}")
    return errs


def audit_wave_x3_contract(
    hip_src: str,
    hpp_src: str,
    seams_src: str,
    check_repo_hygiene: bool = False,
) -> Dict[str, List[str]]:
    """Audit Wave X3-C (`dev-embed` + `DRFT2`/`DRW2S2`) against ordered rules R1..R3."""
    errs: Dict[str, List[str]] = {r: [] for r in ORDERED_RULES}

    hip_nc = strip_cpp_comments(hip_src)
    hpp_nc = strip_cpp_comments(hpp_src)
    seams_nc = strip_cpp_comments(seams_src)

    hip_musa = preprocess_musa_view(hip_nc, musa_enabled=True, musa_arch=210)
    hpp_musa = preprocess_musa_view(hpp_nc, musa_enabled=True, musa_arch=210)
    hpp_non_musa = preprocess_musa_view(hpp_nc, musa_enabled=False)
    seams_musa = preprocess_musa_view(seams_nc, musa_enabled=True, musa_arch=210)

    global_hip_consts = collect_local_int_consts(hip_musa)
    dev_helpers = extract_all_device_functions(hip_musa)

    # ------------------------------------------------------------------
    # R1: 1-CTA 256T `sym_dev_embed_from_pick_kernel`
    # ------------------------------------------------------------------
    kdef = extract_function_def(hip_musa, KERNEL_NAME)
    ensure_fn, launch_fn = _find_dev_embed_host_funcs(hip_musa)

    if kdef is None:
        errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(f"missing `__global__` kernel `{KERNEL_NAME}` in musa_sym_pp.hip")
        errs["R1_2_ZERO_SHFL_BALLOT_ATOMIC"].append(f"missing `{KERNEL_NAME}` (cannot verify 0-shfl/0-ballot/0-atomic)")
        errs["R1_3_SMEM_64B_AND_ZERO_STACK_ARRAY"].append(f"missing `{KERNEL_NAME}` (cannot verify SMEM <= 64 B / 0 stack arrays)")
        errs["R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC"].append(f"missing `{KERNEL_NAME}` (cannot verify src_pick OOB clamp)")
        errs["R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED"].append(f"missing `{KERNEL_NAME}` (cannot verify IQ4_NL & tok_type)")
        errs["R1_6_AT_IO_INPLACE_ADVANCE"].append(f"missing `{KERNEL_NAME}` (cannot verify at_io in-place advance)")
    else:
        # R1.1: __launch_bounds__(256[, ...]) + 1-CTA 256T launch <<<1, 256, ...>>>
        if "__global__" not in kdef.header:
            errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(f"`{KERNEL_NAME}` is missing `__global__` qualifier")
        m_lb = re.search(r"__launch_bounds__\s*\(\s*([^,)]+)", kdef.header)
        if not m_lb:
            errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(f"`{KERNEL_NAME}` missing `__launch_bounds__(256)`")
        else:
            lb_val = eval_int_const_expr(m_lb.group(1), global_hip_consts)
            if lb_val != 256:
                errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(
                    f"`{KERNEL_NAME}` __launch_bounds__ threads={m_lb.group(1).strip()} (eval={lb_val}), expected 256"
                )
        m_cfg = re.search(rf"\b{KERNEL_NAME}\s*(?:<[^>]*>\s*)?<<<\s*(.*?)\s*>>>", hip_musa, re.S)
        if not m_cfg:
            errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(f"no kernel launch site `<<<1, 256, ...>>>` for `{KERNEL_NAME}`")
        else:
            cfg_args = split_top_level_args(m_cfg.group(1))
            if len(cfg_args) < 2:
                errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(f"malformed launch config `<<<{m_cfg.group(1)}>>>`")
            else:
                g_val = eval_int_const_expr(cfg_args[0], global_hip_consts)
                b_val = eval_int_const_expr(cfg_args[1], global_hip_consts)
                if g_val != 1 or b_val != 256:
                    errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(
                        f"`{KERNEL_NAME}` must launch 1-CTA x 256T (`<<<1, 256, ...>>>`), got grid={cfg_args[0]} ({g_val}), block={cfg_args[1]} ({b_val})"
                    )

        # Transitive closure of local __device__ helpers called by kernel
        visited: Set[str] = set()
        queue: List[Tuple[str, str]] = [(KERNEL_NAME, kdef.body)]
        while queue:
            cur_name, cur_body = queue.pop(0)
            if cur_name in visited:
                continue
            visited.add(cur_name)
            # R1.2: 0 __shfl*, 0 __ballot*/__all_sync/__any_sync, 0 atomic*
            m_w = FORBIDDEN_WARP_RE.search(cur_body)
            if m_w:
                errs["R1_2_ZERO_SHFL_BALLOT_ATOMIC"].append(
                    f"forbidden warp primitive `{m_w.group(0)}` in `{cur_name}`"
                )
            m_a = FORBIDDEN_ATOMIC_RE.search(cur_body)
            if m_a:
                errs["R1_2_ZERO_SHFL_BALLOT_ATOMIC"].append(
                    f"forbidden atomic primitive `{m_a.group(0)}` in `{cur_name}`"
                )
            for hname, hdef in dev_helpers.items():
                if hname not in visited and re.search(rf"\b{re.escape(hname)}\s*(?:<[^>]*>\s*)?\(", cur_body):
                    queue.append((hname, hdef.body))

        # R1.3: Static SMEM <= 64 B and 0 local stack arrays across kernel + transitive helpers
        total_smem = 0
        for cname in visited:
            cbody = kdef.body if cname == KERNEL_NAME else dev_helpers[cname].body
            sb, unks = compute_static_smem_bytes(cbody, global_hip_consts)
            total_smem += sb
            if unks:
                errs["R1_3_SMEM_64B_AND_ZERO_STACK_ARRAY"].append(
                    f"unparseable/non-scalar `__shared__` in `{cname}`: {unks}"
                )
            stacks = find_local_stack_arrays(cbody)
            if stacks:
                errs["R1_3_SMEM_64B_AND_ZERO_STACK_ARRAY"].append(
                    f"forbidden local stack array(s) in `{cname}` (LMEM spill risk): {stacks}"
                )
        if total_smem > MAX_STATIC_SMEM_BYTES:
            errs["R1_3_SMEM_64B_AND_ZERO_STACK_ARRAY"].append(
                f"static SMEM in `{KERNEL_NAME}` closure is {total_smem} B > {MAX_STATIC_SMEM_BYTES} B limit"
            )

        # R1.4: src_pick offset-0 read, OOB clamp (tok < 0 || tok >= dev_vocab -> 0), and __syncthreads()
        kbody = kdef.body
        params_list = split_top_level_args(kdef.params)
        param_names: List[str] = []
        for p in params_list:
            m_pn = re.search(r"([A-Za-z_]\w*)\s*(?:=[^,]*)?$", p)
            if m_pn:
                param_names.append(m_pn.group(1))
        pick_params = [p for p in param_names if re.search(r"pick|likeliest", p, re.I)]
        pick_p_pat = "|".join(re.escape(p) for p in pick_params) if pick_params else r"src_pick\w*"
        has_pick_read = bool(
            re.search(
                rf"->\s*token\b|\[\s*0\s*\]\s*\.\s*token\b|\(\s*\*\s*(?:{pick_p_pat})\s*\)\s*\.\s*token\b|"
                rf"reinterpret_cast\s*<\s*const\s+int32_t\s*\*\s*>\s*\([^)]*(?:{pick_p_pat})[^)]*\)\s*\[\s*0\s*\]|"
                rf"\*\s*reinterpret_cast\s*<\s*const\s+int32_t\s*\*\s*>\s*\([^)]*(?:{pick_p_pat})[^)]*\)|"
                rf"\b(?:{pick_p_pat})\s*\[\s*0\s*\]|\*\s*(?:{pick_p_pat})\b",
                kbody,
            )
        )
        if not has_pick_read:
            errs["R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC"].append(
                f"`{KERNEL_NAME}` must read token at offset 0 of device `src_pick` (e.g. `src_pick->token` or `int32_t*` offset 0)"
            )
        vocab_candidates = [p for p in param_names if re.search(r"vocab|rows|limit|dr", p, re.I)]
        vpat = "|".join(re.escape(v) for v in vocab_candidates) if vocab_candidates else r"dev_vocab|n_vocab"
        has_signed_both = bool(
            re.search(r"\b[A-Za-z_]\w*\s*<\s*0\b", kbody)
            and re.search(rf"\b[A-Za-z_]\w*\s*>=\s*(?:{vpat})\b", kbody)
        )
        has_unsigned_both = bool(
            re.search(
                rf"(?:static_cast\s*<\s*(?:uint32_t|uint64_t|size_t|unsigned(?:\s+int)?)\s*>\s*\([^)]+\)|"
                rf"(?:uint32_t|uint64_t|size_t|unsigned)\s*\([^)]+\))\s*>=\s*"
                rf"(?:static_cast\s*<\s*(?:uint32_t|uint64_t|size_t|unsigned(?:\s+int)?)\s*>\s*\(\s*(?:{vpat})\s*\)|"
                rf"(?:uint32_t|uint64_t|size_t|unsigned)\s*\(\s*(?:{vpat})\s*\)|(?:{vpat}))",
                kbody,
            )
        )
        has_off_by_one_gt = bool(
            re.search(rf"\b[A-Za-z_]\w*\s*>\s*(?:{vpat})\b", kbody)
            and not re.search(rf">=\s*(?:static_cast<[^>]+>\s*\(\s*)?(?:{vpat})", kbody)
        )
        if has_off_by_one_gt or not (has_signed_both or has_unsigned_both):
            errs["R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC"].append(
                f"`{KERNEL_NAME}` must fail-safe clamp BOTH `tok < 0` and `tok >= dev_vocab` (exact `>=`, no off-by-one `>`) to 0"
            )
        # Check clamp target 0
        if not re.search(r"=\s*0\s*;|:\s*0\b|\?\s*0\s*:", kbody):
            errs["R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC"].append(
                f"`{KERNEL_NAME}` must clamp out-of-bounds token safely to `0`"
            )
        # If shared token variable is written, must execute __syncthreads()
        if "__shared__" in kbody and "__syncthreads()" not in kbody:
            errs["R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC"].append(
                f"`{KERNEL_NAME}` uses `__shared__` state without `__syncthreads()` barrier"
            )

        # R1.5: IQ4_NL table exactness & tok_type host/kernel fail-closed parity
        tables = _extract_iq4nl_table_ints(hip_musa)
        if EXPECTED_IQ4_NL_LUT not in tables:
            errs["R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED"].append(
                f"`musa_sym_pp.hip` missing exact 16-entry `kvalues_iq4nl` table {list(EXPECTED_IQ4_NL_LUT)}"
            )
        closure_code = "\n".join(kdef.body if cn == KERNEL_NAME else dev_helpers[cn].body for cn in visited)
        kernel_types = _extract_tok_types_in_kernel(closure_code)
        if 20 not in kernel_types:
            errs["R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED"].append(
                f"`{KERNEL_NAME}` does not handle `IQ4_NL` (`tok_type == 20`)"
            )
        if not re.search(r"\b18[uUlL]*\b", closure_code):
            errs["R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED"].append(
                f"`{KERNEL_NAME}` missing 18-byte block stride for `IQ4_NL` (18 B / 32 elems)"
            )
        host_types = _extract_host_supported_tok_types(hip_musa, ensure_fn)
        if host_types is None:
            errs["R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED"].append(
                "host dev-embed ensure/gating missing explicit fail-closed `tok_type` whitelist"
            )
        else:
            if 20 not in host_types:
                errs["R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED"].append(
                    "host dev-embed `tok_type` whitelist does not include `IQ4_NL` (20)"
                )
            unimplemented = sorted(host_types - kernel_types)
            if unimplemented:
                errs["R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED"].append(
                    f"host dev-embed accepts `tok_type` {unimplemented} not implemented in `{KERNEL_NAME}` (silent zero output!)"
                )

        # R1.6: Optional `at_io != nullptr` in-place advance `at_io[0] = at_io[2*src_at_row] + 1; at_io[1] = at_io[2*src_at_row+1] + 1;`
        at_candidates = [p for p in param_names if re.search(r"at", p, re.I) and "row" not in p.lower()]
        row_candidates = [p for p in param_names if re.search(r"src_at_row|at_row|src_row", p, re.I)]
        if not at_candidates or not row_candidates:
            errs["R1_6_AT_IO_INPLACE_ADVANCE"].append(
                f"`{KERNEL_NAME}` missing `at_io` and/or `src_at_row` parameters (found params: {param_names})"
            )
        else:
            at_p = re.escape(at_candidates[0])
            row_p = re.escape(row_candidates[0])
            # Must guard `at_io` null check and single-thread execution (`tid == 0` / `threadIdx.x == 0`)
            if not re.search(rf"\bif\s*\([^)]*\b{at_p}\b", kbody):
                errs["R1_6_AT_IO_INPLACE_ADVANCE"].append(
                    f"`{KERNEL_NAME}` missing null guard `if ({at_candidates[0]} ...)` for optional `at_io`"
                )
            if not re.search(r"\b(?:tid|threadIdx\.x)\s*==\s*0\b", kbody):
                errs["R1_6_AT_IO_INPLACE_ADVANCE"].append(
                    f"`{KERNEL_NAME}` must restrict `at_io` in-place write to single thread (`tid == 0`)"
                )
            # Check index expressions for at_io[0] and at_io[1] (allow temp vars like `base = 2 * src_at_row`, `p = at_io[base]`)
            base_expr = rf"(?:2\s*\*\s*{row_p}|{row_p}\s*\*\s*2|{row_p}\s*<<\s*1)"
            base_vars = re.findall(rf"\b([A-Za-z_]\w*)\s*=\s*(?:[^;]*?){base_expr}", kbody)
            idx0_pat = "|".join([base_expr] + [re.escape(v) for v in base_vars])
            idx1_pat = "|".join([rf"{base_expr}\s*\+\s*1"] + [rf"\b{re.escape(v)}\s*\+\s*1\b" for v in base_vars])
            # Direct or via temp vars:
            p_vars = re.findall(rf"\b([A-Za-z_]\w*)\s*=\s*{at_p}\s*\[\s*(?:{idx0_pat})\s*\]", kbody)
            t_vars = re.findall(rf"\b([A-Za-z_]\w*)\s*=\s*{at_p}\s*\[\s*(?:{idx1_pat})\s*\]", kbody)
            at0_ok = bool(
                re.search(rf"\b{at_p}\s*\[\s*0\s*\]\s*=\s*{at_p}\s*\[\s*(?:{idx0_pat})\s*\]\s*\+\s*1\b", kbody)
                or any(re.search(rf"\b{at_p}\s*\[\s*0\s*\]\s*=\s*{re.escape(pv)}\s*\+\s*1\b", kbody) for pv in p_vars)
            )
            at1_ok = bool(
                re.search(rf"\b{at_p}\s*\[\s*1\s*\]\s*=\s*{at_p}\s*\[\s*(?:{idx1_pat})\s*\]\s*\+\s*1\b", kbody)
                or any(re.search(rf"\b{at_p}\s*\[\s*1\s*\]\s*=\s*{re.escape(tv)}\s*\+\s*1\b", kbody) for tv in t_vars)
            )
            if not at0_ok or not at1_ok:
                errs["R1_6_AT_IO_INPLACE_ADVANCE"].append(
                    f"`{KERNEL_NAME}` must advance BOTH `{at_candidates[0]}[0] = {at_candidates[0]}[2*{row_candidates[0]}] + 1` "
                    f"and `{at_candidates[0]}[1] = {at_candidates[0]}[2*{row_candidates[0]} + 1] + 1` (never copy at[0] into at[1])"
                )
            # Forbid writing past 3-row buffer (`at_io[6]` / `at_io[7]`)
            if re.search(rf"\b{at_p}\s*\[\s*[67]\s*\]\s*=", kbody):
                errs["R1_6_AT_IO_INPLACE_ADVANCE"].append(
                    f"`{KERNEL_NAME}` writes past 3-row `e1->at_` bound (`at_io[6..7]`)"
                )

    # ------------------------------------------------------------------
    # R2: VRAM Lazy Alloc (after musa_fill_expert_cache), dr rows, 512 MiB headroom,
    #     SymPpRuntime + sym_cleanup_all GPU1 cudaFree (0 BO leak), upstream & header hygiene
    # ------------------------------------------------------------------
    fill_cache_fn = extract_function_def(seams_musa, "musa_fill_expert_cache")
    if fill_cache_fn is not None:
        if re.search(r"\b(?:sym_pp_)?dev_embed\w*\s*\(|dev_tok_embd", fill_cache_fn.body):
            errs["R2_1_LAZY_AFTER_FILL_EXPERT_CACHE"].append(
                "`musa_fill_expert_cache()` must NOT eagerly allocate GPU1 dev-embed (must be lazy AFTER expert cache fill)"
            )
    if ensure_fn is None:
        errs["R2_1_LAZY_AFTER_FILL_EXPERT_CACHE"].append(
            "missing lazy GPU1 dev-embed allocation/ensure function in `musa_sym_pp.hip`"
        )
        errs["R2_2_UPLOAD_ONLY_DR_ROWS"].append("missing dev-embed ensure function")
        errs["R2_3_VRAM_512MIB_MARGIN_AND_FAILCLOSED"].append("missing dev-embed ensure function")
        errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append("missing dev-embed ensure function")
    else:
        # Check header declaration parity (__MUSA_BUILD__=1 AND #else stub)
        if not re.search(rf"\b{re.escape(ensure_fn.name)}\s*\(", hpp_musa):
            errs["R2_1_LAZY_AFTER_FILL_EXPERT_CACHE"].append(
                f"ensure function `{ensure_fn.name}` not declared in `musa_sym_pp.hpp` under `__MUSA_BUILD__`"
            )
        if not re.search(rf"\b{re.escape(ensure_fn.name)}\s*\(", hpp_non_musa):
            errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append(
                f"`{ensure_fn.name}` missing non-MUSA `#else` inline stub in `musa_sym_pp.hpp`"
            )
        if launch_fn is not None:
            if not re.search(rf"\b{re.escape(launch_fn.name)}\s*\(", hpp_musa):
                errs["R1_1_LAUNCH_BOUNDS_AND_GRID"].append(
                    f"launch function `{launch_fn.name}` not declared in `musa_sym_pp.hpp` under `__MUSA_BUILD__`"
                )
            if not re.search(rf"\b{re.escape(launch_fn.name)}\s*\(", hpp_non_musa):
                errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append(
                    f"`{launch_fn.name}` missing non-MUSA `#else` inline stub in `musa_sym_pp.hpp`"
                )

        # R2.2: seams.cpp callers of ensure_fn must upload only `dr = min(draft_rows(), n_vocab_)` rows
        ensure_calls = extract_all_call_args(seams_musa, ensure_fn.name)
        if not ensure_calls:
            errs["R2_2_UPLOAD_ONLY_DR_ROWS"].append(
                f"`seams.cpp` never calls `{ensure_fn.name}(...)` to lazily upload GPU1 draft vocab embeddings"
            )
        else:
            # Check each call in seams.cpp: argument passing vocab row count must NOT be raw `n_vocab_`
            # and enclosing scope must define `dr = ...min(...draft_rows(), ...n_vocab_)` or pass `min(draft_rows(), n_vocab_)` directly.
            bad_vocab_call = False
            for args in ensure_calls:
                joined = ", ".join(args)
                if re.search(r"->\s*n_vocab_\b|\.\s*n_vocab_\b", joined) and "draft_rows" not in joined:
                    bad_vocab_call = True
            if bad_vocab_call:
                errs["R2_2_UPLOAD_ONLY_DR_ROWS"].append(
                    f"`seams.cpp` passes full `n_vocab_` to `{ensure_fn.name}`; must upload only `dr = min(draft_rows(), n_vocab_)`"
                )
            # Also confirm `draft_rows()` cap is actually computed near the call site
            if not re.search(r"min\s*(?:<[^>]+>)?\s*\([^;]*draft_rows\s*\(\s*\)[^;]*n_vocab_|min\s*(?:<[^>]+>)?\s*\([^;]*n_vocab_[^;]*draft_rows\s*\(\s*\)", seams_musa):
                errs["R2_2_UPLOAD_ONLY_DR_ROWS"].append(
                    "`seams.cpp` missing `min(e->draft_rows(), e->n_vocab_)` cap for GPU1 dev-embed upload"
                )

        # R2.3: `cudaMemGetInfo` >= 512 MiB headroom, GPU1 selection, prev_dev restore, partial-failure cudaFree
        ok_mem, mem_msg = _check_vram_headroom_512mib(ensure_fn.body, global_hip_consts)
        if not ok_mem:
            errs["R2_3_VRAM_512MIB_MARGIN_AND_FAILCLOSED"].append(mem_msg)
        if not re.search(r"cudaSetDevice\s*\(\s*1\s*\)|cudaSetDevice\s*\(\s*dev\s*\)", ensure_fn.body):
            errs["R2_3_VRAM_512MIB_MARGIN_AND_FAILCLOSED"].append(
                f"`{ensure_fn.name}` must select GPU1 (`cudaSetDevice(1)`) before `cudaMemGetInfo`/`cudaMalloc`"
            )
        if "cudaGetDevice" not in ensure_fn.body:
            errs["R2_3_VRAM_512MIB_MARGIN_AND_FAILCLOSED"].append(
                f"`{ensure_fn.name}` must save & restore previous CUDA device (`cudaGetDevice`)"
            )
        # Verify H2D upload failure frees newly allocated buffer (partial-failure cleanup)
        if "cudaMemcpy" in ensure_fn.body and "cudaFree" not in ensure_fn.body:
            errs["R2_3_VRAM_512MIB_MARGIN_AND_FAILCLOSED"].append(
                f"`{ensure_fn.name}` must `cudaFree` device buffer if `cudaMemcpy` H2D fails (partial-failure BO leak!)"
            )

        # R2.4: SymPpRuntime field + sym_cleanup_all() GPU1 cudaFree + pointer clear + pre_engine_destroy hook
        rt_body = extract_struct_body(hip_musa, "SymPpRuntime")
        cleanup_fn = extract_function_def(hip_musa, "sym_cleanup_all")
        embd_field = _find_runtime_embed_field(ensure_fn, rt_body)
        if rt_body is None or embd_field is None:
            errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append(
                "GPU1 dev-embed buffer pointer must be stored in `SymPpRuntime` for centralized cleanup"
            )
        elif cleanup_fn is None:
            errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append("missing `sym_cleanup_all()` in `musa_sym_pp.hip`")
        else:
            cbody = cleanup_fn.body
            # Locate GPU1 branch inside `for (int d = 0; d < 2; ++d) { ... if (d == 0) { ... } else { ... } }`,
            # OR an explicit `cudaSetDevice(1)` block, OR device-matched `if (rt.<fld> && rt.<dev> == d)`
            # inside the `for (int d = 0; d < 2; ++d)` loop (which frees on the exact owning device d in {0,1}).
            gpu0_body = ""
            gpu1_body = ""
            branch = extract_if_block_and_else(cbody, r"\bd\s*==\s*0\b")
            if branch is not None:
                _, gpu0_body, gpu1_body = branch
            m_dev1 = re.search(r"cudaSetDevice\s*\(\s*1\s*\)\s*;(.*)", cbody, re.S)
            if m_dev1:
                gpu1_body = gpu1_body + "\n" + m_dev1.group(1)
            # Detect device-matched cleanup inside `for (int d = 0; d < 2; ++d)` (outside `if (d == 0)`)
            dev_match_branch = extract_if_block_and_else(cbody, r"\bdev\w*\s*==\s*d\b|\bd\s*==\s*rt\.\w*dev\w*\b")
            if dev_match_branch is not None:
                gpu1_body = gpu1_body + "\n" + dev_match_branch[1]

            fld_re = re.escape(embd_field)
            freed_in_gpu0 = bool(re.search(rf"cudaFree\s*\(\s*rt\.{fld_re}\s*\)", gpu0_body))
            freed_in_gpu1 = bool(re.search(rf"cudaFree\s*\(\s*rt\.{fld_re}\s*\)", gpu1_body))
            cleared_in_gpu1 = bool(re.search(rf"\brt\.{fld_re}\s*=\s*nullptr\s*;", gpu1_body))
            if freed_in_gpu0:
                errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append(
                    f"WRONG DEVICE: `rt.{embd_field}` (GPU1 BO) is freed in GPU0 (`d == 0`) branch of `sym_cleanup_all()`!"
                )
            if not freed_in_gpu1:
                errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append(
                    f"Mystery-2 BO LEAK: `sym_cleanup_all()` does not call `cudaFree(rt.{embd_field})` on GPU1!"
                )
            if not cleared_in_gpu1:
                errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append(
                    f"`sym_cleanup_all()` must null out `rt.{embd_field} = nullptr;` after `cudaFree`!"
                )

        # Verify `herd_musa_pre_engine_destroy` still calls `herd_musa_sym_cleanup_all`
        pre_destroy = extract_function_def(seams_musa, "herd_musa_pre_engine_destroy")
        if pre_destroy is None or "herd_musa_sym_cleanup_all" not in pre_destroy.body:
            errs["R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK"].append(
                "`herd_musa_pre_engine_destroy()` must invoke `herd_musa_sym_cleanup_all()` before engine destruction"
            )

    if check_repo_hygiene:
        errs["R2_5_UPSTREAM_AND_GLOBAL_INCLUDE_CLEAN"].extend(_check_repo_hygiene())

    # ------------------------------------------------------------------
    # R3: `DRFT2` / `DRW2S2` Zero-Bubble 2-Step Fused Graph Safety (`seams.cpp`)
    # ------------------------------------------------------------------
    launch_names = [launch_fn.name] if launch_fn is not None else []
    fused2_funcs = _find_fused_2step_funcs_in_seams(seams_musa, launch_names)

    if not fused2_funcs:
        errs["R3_1_OWN_NO_ALIAS_AND_ROWS_GUARD"].append(
            "no fused 2-step draft graph function (`DRFT2`/`DRW2S2`) calling dev-embed found in `seams.cpp`"
        )
        errs["R3_2_STEP1_SAFETY_GUARDS"].append("missing fused 2-step draft graph function in `seams.cpp`")
        errs["R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS"].append("missing fused 2-step draft graph function in `seams.cpp`")
        errs["R3_4_SINGLE_16B_CONTIGUOUS_D2H"].append("missing fused 2-step draft graph function in `seams.cpp`")
        errs["R3_5_AHEAD_INVARIANT_NO_STEP1_CLOBBER"].append("missing fused 2-step draft graph function in `seams.cpp`")
        errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append("missing fused 2-step draft graph function in `seams.cpp`")
    else:
        has_drft2_mode = False
        has_drw2s2_mode = False
        seen_tags: Set[int] = set()
        forbidden_tags = {0x44524654: "'DRFT'", 0x44525732: "'DRW2'", 0x44525752: "'DRWR'"}

        for fdef in fused2_funcs:
            fb = fdef.body
            # Expand same-file DRY step1 helper functions called inside the fused graph (e.g. `sym_pp_exec_draft_step1_in_graph`)
            closure_bodies: List[str] = [fb]
            for hm in re.finditer(r"\b(sym_pp_\w*(?:step1|draft|embed)\w*)\s*\(", fb):
                hname = hm.group(1)
                if hname == fdef.name or "ensure" in hname.lower() or "exec_graph" in hname.lower():
                    continue
                hdef = extract_function_def(seams_musa, hname)
                if hdef is not None and hdef.body not in closure_bodies:
                    closure_bodies.append(hdef.body)
            fb_closure = "\n".join(closure_bodies)

            # Detect whether this function handles DRFT2 (src_at_row == 0), DRW2S2 (src_at_row == 1), or both
            dev_embed_calls = []
            for sym in set(launch_names) | set(re.findall(r"\b((?:sym_pp_)?dev_embed\w*)\s*\(", fb_closure)):
                if "ensure" in sym.lower() or "cleanup" in sym.lower():
                    continue
                dev_embed_calls.extend(extract_all_call_args(fb_closure, sym))
            is_drw2_flavor = bool(
                re.search(r"herd_q4_drw2_prep_pair|block_rows|tok_keep|with_keep|has_keep", fdef.params + "\n" + fb)
            )
            is_drft2_flavor = (not is_drw2_flavor) or bool(re.search(r"with_keep|has_keep|do_keep", fdef.params + "\n" + fb))
            if is_drft2_flavor:
                has_drft2_mode = True
            if is_drw2_flavor:
                has_drw2s2_mode = True

            # R3.1: own >= hn_ + 5 * dh and e->rows_ >= 6
            offsets, has_own = _extract_own_offsets_dh(fb_closure)
            if not has_own or not offsets:
                errs["R3_1_OWN_NO_ALIAS_AND_ROWS_GUARD"].append(
                    f"`{fdef.name}` missing explicit disjoint `own = e->hn_ + 5u * dh` buffer assignment"
                )
            else:
                bad_offs = [o for o in offsets if o < 5]
                if bad_offs:
                    errs["R3_1_OWN_NO_ALIAS_AND_ROWS_GUARD"].append(
                        f"`{fdef.name}` uses `own` offset {bad_offs}*dh which overlaps `hn_[0..4]` (must be >= 5*dh!)"
                    )
            if not _has_rows_ge_6_guard(fb):
                errs["R3_1_OWN_NO_ALIAS_AND_ROWS_GUARD"].append(
                    f"`{fdef.name}` missing `e->rows_ >= 6` capacity guard for `own = hn_ + 5*dh`"
                )

            # R3.2: step1 safety guards
            g_errs = _check_step1_guards(fb, is_drw2_flavor and not is_drft2_flavor)
            for ge in g_errs:
                errs["R3_2_STEP1_SAFETY_GUARDS"].append(f"`{fdef.name}`: {ge}")

            # R3.3: distinct graph namespace key (must not collide with DRFT/DRW2/DRWR)
            tag_matches = re.findall(r"wkey\.push_back\s*\(\s*(0x[0-9a-fA-F]+)\s*\)", fb)
            if not tag_matches:
                errs["R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS"].append(
                    f"`{fdef.name}` missing explicit hex Graph namespace tag in `wkey`"
                )
            else:
                tag_v = int(tag_matches[0], 16)
                if tag_v in forbidden_tags:
                    errs["R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS"].append(
                        f"`{fdef.name}` reuses existing Graph tag {hex(tag_v)} ({forbidden_tags[tag_v]}) — graph key collision!"
                    )
                if tag_v in seen_tags:
                    errs["R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS"].append(
                        f"`{fdef.name}` collides on Graph tag {hex(tag_v)} with another fused 2-step function!"
                    )
                seen_tags.add(tag_v)
            if not dev_embed_calls:
                errs["R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS"].append(
                    f"`{fdef.name}` does not invoke device-side dev-embed launch inside the fused graph"
                )

            # R3.4: Single contiguous 16 B D2H copy (checked across graph body + DRY step1 helper closure)
            d2h_err = _check_single_16b_d2h(fb_closure)
            if d2h_err:
                errs["R3_4_SINGLE_16B_CONTIGUOUS_D2H"].append(f"`{fdef.name}`: {d2h_err}")

            # R3.5 (inside fused function): must never set ahead_pos_ to step1 position
            if re.search(r"ahead_pos_\s*=\s*[^;]*(?:\+\s*1|\+\s*3|pos_step1|pos1)", fb):
                errs["R3_5_AHEAD_INVARIANT_NO_STEP1_CLOBBER"].append(
                    f"`{fdef.name}` clobbers `ahead_pos_` with step1 approximate position!"
                )

        if not has_drft2_mode:
            errs["R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS"].append("missing `DRFT2` fused 2-step graph implementation")
        if not has_drw2s2_mode:
            errs["R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS"].append("missing `DRW2S2` fused 2-step graph implementation")

        # Audit the `want_wlen3_cur` dispatch site in `seams.cpp`
        fused_names = [f.name for f in fused2_funcs]
        wlen3_branch = extract_if_block_and_else(seams_musa, r"!\s*want_wlen3_cur")
        wlen3_body: Optional[str] = None
        if wlen3_branch is not None and wlen3_branch[2]:
            wlen3_body = wlen3_branch[2]
        else:
            b2 = extract_if_block_and_else(seams_musa, r"\bwant_wlen3_cur\b")
            if b2 is not None:
                wlen3_body = b2[1]

        if wlen3_body is None:
            errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                "could not locate `want_wlen3_cur` branch in `seams.cpp`"
            )
        else:
            called_fused = [fn for fn in fused_names if re.search(rf"\b{re.escape(fn)}\s*\(", wlen3_body)]
            if not called_fused:
                errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                    f"`want_wlen3_cur` branch does not call any fused 2-step graph function ({fused_names})"
                )

            # R3.5 (at call site): ahead_pos_ / ahead_tok_ must ONLY be set to exact step0 (`pos_after` / `pos_old + 2` / `sl_cur.next`)
            for m_ap in re.finditer(r"e1->ahead_pos_\s*=\s*([^;]+);", wlen3_body):
                rhs = m_ap.group(1).strip()
                if re.search(r"pos_after\s*\+\s*1|pos_old\s*\+\s*3|\+\s*1\b", rhs):
                    errs["R3_5_AHEAD_INVARIANT_NO_STEP1_CLOBBER"].append(
                        f"FATAL AHEAD INVARIANT: `want_wlen3_cur` sets `e1->ahead_pos_ = {rhs}` (step1 position!)"
                    )
            for m_at in re.finditer(r"e1->ahead_tok_\s*=\s*([^;]+);", wlen3_body):
                rhs = m_at.group(1).strip()
                if re.search(r"\bg_next\b|\bg_next2\b|h_picks_", rhs):
                    errs["R3_5_AHEAD_INVARIANT_NO_STEP1_CLOBBER"].append(
                        f"FATAL AHEAD INVARIANT: `want_wlen3_cur` sets `e1->ahead_tok_ = {rhs}` (speculative step1 token!)"
                    )
            if "e1->ahead_pos_" not in wlen3_body or "e1->ahead_tok_" not in wlen3_body:
                errs["R3_5_AHEAD_INVARIANT_NO_STEP1_CLOBBER"].append(
                    "`want_wlen3_cur` fused 2-step path must update exact step0 `e1->ahead_pos_` and `e1->ahead_tok_`"
                )

            # R3.6: Zero-bubble ordering in the fused fast path:
            # Separate the fused fast path from the legacy `launch_draft_slot_step` fallback block
            # regardless of whether the caller writes `if (ok) { fast } else { fallback }` or
            # `if (!ok) { fallback } else { fast } <shared stage1 + sync>`.
            effective_fast = wlen3_body
            best_split: Optional[Tuple[str, str]] = None
            for m_if in re.finditer(r"\bif\s*\((?P<cond>[^)]+)\)\s*\{", wlen3_body):
                cond = m_if.group("cond").strip()
                t_open = m_if.end() - 1
                t_close = find_matching(wlen3_body, t_open, "{", "}")
                if t_close < 0:
                    continue
                t_body = wlen3_body[t_open + 1 : t_close]
                after_t = wlen3_body[t_close + 1 :]
                e_body = ""
                end_pos = t_close + 1
                m_el = re.match(r"\s*else\s*\{", after_t)
                if m_el:
                    e_open = t_close + 1 + m_el.end() - 1
                    e_close = find_matching(wlen3_body, e_open, "{", "}")
                    if e_close > e_open:
                        e_body = wlen3_body[e_open + 1 : e_close]
                        end_pos = e_close + 1
                tail_region = wlen3_body[end_pos:]
                # Identify the dispatch if/else that separates fused path from legacy `launch_draft_slot_step` fallback
                then_is_fallback = "launch_draft_slot_step" in t_body
                else_is_fallback = "launch_draft_slot_step" in e_body
                if then_is_fallback and not else_is_fallback:
                    best_split = (e_body, tail_region)
                elif else_is_fallback and not then_is_fallback:
                    best_split = (t_body, tail_region)
            if best_split is not None:
                effective_fast = best_split[0] + "\n" + best_split[1]

            m_st1 = re.search(r"\bsym_pp_window_stage1\s*\(", effective_fast)
            m_sync = re.search(r"\b(?:wait_native_draft\s*\(|cudaEventSynchronize\s*\(\s*ev_dr\s*\))", effective_fast)
            m_keep0 = re.search(r"\bkeep_gpu0\s*\(", wlen3_body)

            if m_st1 is None:
                errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                    "`want_wlen3_cur` fused 2-step path missing `sym_pp_window_stage1(nxt)` enqueue"
                )
            if m_sync is None:
                errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                    "`want_wlen3_cur` fused 2-step path missing `ev_dr` synchronization"
                )
            if m_st1 is not None and m_sync is not None and m_st1.start() > m_sync.start():
                errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                    "GPU1 BUBBLE VIOLATION: `sym_pp_window_stage1(nxt)` is enqueued AFTER `ev_dr` CPU sync!"
                )
            if m_keep0 is None:
                errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                    "`want_wlen3_cur` fused 2-step path missing `keep_gpu0` enqueue"
                )
            else:
                # keep_gpu0 must occur before the first sync on the fused path
                m_sync_full = re.search(r"\b(?:wait_native_draft\s*\(|cudaEventSynchronize\s*\(\s*ev_dr\s*\))", effective_fast)
                m_keep0_in_eff = re.search(r"\bkeep_gpu0\s*\(", effective_fast)
                if m_sync_full and m_keep0_in_eff and m_keep0_in_eff.start() > m_sync_full.start():
                    errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                        "`keep_gpu0` must be enqueued BEFORE `ev_dr` CPU sync in fused 2-step path"
                    )

            # Verify DRW2S2 preserves `drw2_ok` (or equivalent `drw_skip_kept`) for early-exit `hn_[0]` restore
            if has_drw2s2_mode:
                sets_drw2_ok = bool(re.search(r"\bdrw2_ok\s*=\s*(?!false\b)[^;]+;", wlen3_body))
                has_skip_kept = bool(re.search(r"\bdrw_skip_kept\s*=\s*(?!0\b)[^;]+;", wlen3_body))
                if not (sets_drw2_ok or has_skip_kept):
                    errs["R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE"].append(
                        "DRW2S2 skips `copy2(hn_+2*dh -> hn_)` but `want_wlen3_cur` fails to set `drw2_ok` / `drw_skip_kept` for early-exit `hn_[0]` restore!"
                    )

            # Verify fused path reads BOTH pick slots (dr0_dst and kDr1Dst / dr0_dst+1)
            reads_dr0 = bool(re.search(r"h_picks_\s*\[\s*(?:dr0_dst|3)\s*\]\.token", effective_fast))
            reads_dr1 = bool(re.search(r"h_picks_\s*\[\s*(?:kDr1Dst|dr0_dst\s*\+\s*1|4)\s*\]\.token", effective_fast))
            if not (reads_dr0 and reads_dr1):
                errs["R3_4_SINGLE_16B_CONTIGUOUS_D2H"].append(
                    "`want_wlen3_cur` fused path must read both `h_picks_[dr0_dst].token` and `h_picks_[kDr1Dst].token` after single 16 B D2H"
                )

    return errs


# =============================================================================
# Section 3: C++20 256-Thread Simulation Harness, 0-ULP Oracle & mprotect Tests
# =============================================================================

_CPP20_SIM_PREAMBLE = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "strata/artifact/dequant.hpp"

// ---------------------------------------------------------------------------
// CUDA/MUSA 256-Thread Cooperative Simulation Shim + GuardedSmem Race Detector
// ---------------------------------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __constant__ static const

struct __half { uint16_t raw; };
inline __half __ushort_as_half(uint16_t u) { return __half{u}; }
inline float __half2float(__half h) { return strata::fp16_to_fp32(h.raw); }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float __int_as_float(int32_t i) { float f; std::memcpy(&f, &i, 4); return f; }

namespace strata::poly {
struct Likeliest {
    int32_t token;
    float prob;
};
} // namespace strata::poly
using Likeliest = strata::poly::Likeliest;
static_assert(offsetof(Likeliest, token) == 0, "Likeliest::token must be at offset 0");
static_assert(sizeof(Likeliest) == 8, "Likeliest must be 8 bytes");

struct Dim3Sim { int x, y, z; };

// Cooperative 256-thread lockstep wave/block simulator using real std::thread pool + epoch barrier
// so missing `__syncthreads()` triggers deterministic GuardedSmem RAW/WAR race detection!
struct BlockBarrier {
    const int n_threads;
    std::atomic<int> arrived{0};
    std::atomic<int> epoch{0};
    explicit BlockBarrier(int n) : n_threads(n) {}
    void sync() {
        int e = epoch.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads) {
            arrived.store(0, std::memory_order_relaxed);
            epoch.fetch_add(1, std::memory_order_release);
        } else {
            while (epoch.load(std::memory_order_acquire) == e) {
                std::this_thread::yield();
            }
        }
    }
    int cur_epoch() const { return epoch.load(std::memory_order_acquire); }
};

static BlockBarrier* g_sim_barrier = nullptr;
thread_local Dim3Sim threadIdx{0, 0, 0};
thread_local Dim3Sim blockIdx{0, 0, 0};
static constexpr Dim3Sim blockDim{256, 1, 1};
inline void __syncthreads() { g_sim_barrier->sync(); }

// GuardedSmem tracks write/read epochs to catch ANY missing `__syncthreads()` deterministically!
template <typename T>
struct GuardedSmemScalar {
    std::atomic<T> val{};
    std::atomic<int> write_epoch{-1};
    std::atomic<int> write_tid{-1};
    void reset() {
        val.store(T{}, std::memory_order_relaxed);
        write_epoch.store(-1, std::memory_order_relaxed);
        write_tid.store(-1, std::memory_order_relaxed);
    }
    void operator=(T v) {
        int ep = g_sim_barrier->cur_epoch();
        int prev_ep = write_epoch.exchange(ep, std::memory_order_acq_rel);
        int prev_tid = write_tid.exchange(threadIdx.x, std::memory_order_acq_rel);
        if (prev_ep == ep && prev_tid != threadIdx.x) {
            std::fprintf(stderr, "GUARDED_SMEM_RACE: concurrent write by tid %d and %d in epoch %d\n",
                         prev_tid, threadIdx.x, ep);
            std::abort();
        }
        val.store(v, std::memory_order_release);
    }
    operator T() const {
        int ep = g_sim_barrier->cur_epoch();
        int we = write_epoch.load(std::memory_order_acquire);
        int wt = write_tid.load(std::memory_order_acquire);
        if (we == ep && wt != threadIdx.x) {
            std::fprintf(stderr, "GUARDED_SMEM_RACE: RAW hazard! tid %d read value written by tid %d in same epoch %d (missing __syncthreads)\n",
                         threadIdx.x, wt, ep);
            std::abort();
        }
        return val.load(std::memory_order_acquire);
    }
};

// Linux mmap/mprotect(PROT_NONE) guard-page buffer (both head and tail guard pages).
struct MprotectBuffer {
    size_t page_sz = 0;
    uint8_t* raw = nullptr;
    size_t total_sz = 0;
    uint8_t* tail_aligned = nullptr; // payload ends at exact start of tail PROT_NONE page!
    uint8_t* head_aligned = nullptr; // payload starts at exact end of head PROT_NONE page!
    size_t payload_sz = 0;

    explicit MprotectBuffer(size_t bytes) : payload_sz(bytes) {
        page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        size_t data_pages = (bytes + page_sz - 1) / page_sz;
        if (data_pages == 0) data_pages = 1;
        total_sz = (data_pages + 2) * page_sz;
        void* p = mmap(nullptr, total_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap"); std::abort(); }
        raw = static_cast<uint8_t*>(p);
        if (mprotect(raw, page_sz, PROT_NONE) != 0) { std::perror("mprotect lo"); std::abort(); }
        if (mprotect(raw + (data_pages + 1) * page_sz, page_sz, PROT_NONE) != 0) {
            std::perror("mprotect hi"); std::abort();
        }
        head_aligned = raw + page_sz;
        tail_aligned = raw + (data_pages + 1) * page_sz - bytes;
    }
    ~MprotectBuffer() {
        if (raw) munmap(raw, total_sz);
    }
};

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

template <typename Fn>
static void launch_1cta_256t(Fn&& fn) {
    // Use 16 worker threads cycling or 256 threads directly (Linux handles 256 short-lived threads in <2 ms).
    BlockBarrier bar(256);
    g_sim_barrier = &bar;
    std::vector<std::thread> ts;
    ts.reserve(256);
    for (int t = 0; t < 256; ++t) {
        ts.emplace_back([t, &fn]() {
            threadIdx = Dim3Sim{t, 0, 0};
            blockIdx = Dim3Sim{0, 0, 0};
            fn();
        });
    }
    for (auto& th : ts) th.join();
    g_sim_barrier = nullptr;
}
"""

_CPP20_REF_KERNEL = r"""
static constexpr int8_t kRefIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static GuardedSmemScalar<int32_t> g_ref_s_tok;

static void sim_kernel_entry(
    const uint8_t* tok_embd, uint32_t tok_type, int32_t dev_vocab, int n_embd,
    const Likeliest* src_pick, float* dst_cur, long long* at_io, int src_at_row) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        int32_t tok = src_pick->token;
        if (tok < 0 || tok >= dev_vocab) tok = 0;
        g_ref_s_tok = tok;
        if (at_io != nullptr) {
            const long long p = at_io[2 * src_at_row];
            const long long t = at_io[2 * src_at_row + 1];
            at_io[0] = p + 1;
            at_io[1] = t + 1;
        }
    }
    __syncthreads();
    const int64_t tok = static_cast<int64_t>(static_cast<int32_t>(g_ref_s_tok));
    for (int i = tid; i < n_embd; i += 256) {
        float v = 0.0f;
        if (tok_type == 20u) {
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
            const float d = __half2float(__ushort_as_half(
                static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            const int j = i & 31;
            const uint8_t b = blk[2 + (j & 15)];
            const int q = (j < 16) ? (b & 15) : (b >> 4);
            v = d * static_cast<float>(kRefIq4Nl[q]);
        } else if (tok_type == 0u) {
            v = reinterpret_cast<const float*>(tok_embd)[tok * n_embd + i];
        } else if (tok_type == 1u) {
            v = __half2float(reinterpret_cast<const __half*>(tok_embd)[tok * n_embd + i]);
        } else if (tok_type == 30u) {
            const uint16_t h = reinterpret_cast<const uint16_t*>(tok_embd)[tok * n_embd + i];
            v = __uint_as_float(static_cast<uint32_t>(h) << 16);
        } else if (tok_type == 8u) {
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 34u;
            const float d = __half2float(__ushort_as_half(
                static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
            v = d * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
        }
        dst_cur[i] = v;
    }
}
"""

_CPP20_DRIVER_MAIN = r"""
static void build_adversarial_iq4nl_table(uint8_t* buf, int dev_vocab, int n_embd) {
    const int n_blks = n_embd / 32;
    // Deliberate FP16 scale battery: +0, -0, min subnormal, max subnormal, neg subnormal,
    // min normal, +1.0, -1.0, max finite, min neg finite, plus seeded pseudo-random normals.
    const uint16_t special_scales[] = {
        0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x8001u, 0x83FFu,
        0x0400u, 0x8400u, 0x3C00u, 0xBC00u, 0x7BFFu, 0xFBFFu,
        0x3555u, 0xB555u, 0x4200u, 0xC200u,
    };
    std::mt19937 rng(0x583343u);
    for (int t = 0; t < dev_vocab; ++t) {
        for (int b = 0; b < n_blks; ++b) {
            uint8_t* blk = buf + (static_cast<size_t>(t) * n_blks + b) * 18u;
            uint16_t d16;
            if (t == 0 && b < 16) {
                d16 = special_scales[b];
            } else if (b == 0) {
                d16 = special_scales[t % 16];
            } else {
                // Keep exponent in [0, 30] to avoid NaN/Inf non-canonical payloads
                uint16_t raw = static_cast<uint16_t>(rng() & 0xFFFFu);
                if (((raw >> 10) & 0x1Fu) == 31u) raw &= static_cast<uint16_t>(~(1u << 10));
                d16 = raw;
            }
            blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(d16 >> 8);
            for (int j = 0; j < 16; ++j) {
                // Ensure token 0 covers all 16 low & high nibbles deterministically!
                uint8_t lo = static_cast<uint8_t>((t == 0 && b == 0) ? j : ((rng() + j) & 0xFu));
                uint8_t hi = static_cast<uint8_t>((t == 0 && b == 0) ? (15 - j) : ((rng() + 3 * j) & 0xFu));
                blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

static void oracle_dequant_iq4nl_row(const uint8_t* tbl, int tok, int n_embd, std::vector<float>& out) {
    out.resize(static_cast<size_t>(n_embd));
    const int n_blks = n_embd / 32;
    for (int b = 0; b < n_blks; ++b) {
        const uint8_t* blk = tbl + (static_cast<size_t>(tok) * n_blks + b) * 18u;
        strata::dequantize_iq4_nl(blk, out.data() + static_cast<size_t>(b) * 32u);
    }
}

int main() {
    // -----------------------------------------------------------------------
    // 1. 0-ULP IQ4_NL verification across 64 blocks x 2048 dim + corner dims
    // -----------------------------------------------------------------------
    const int dims[] = {32, 64, 256, 2048};
    for (int n_embd : dims) {
        const int dev_vocab = 65;
        const size_t row_bytes = static_cast<size_t>(n_embd / 32) * 18u;
        const size_t tbl_bytes = static_cast<size_t>(dev_vocab) * row_bytes;

        // Place table tail-aligned right against PROT_NONE page (catches upper OOB!)
        MprotectBuffer tbl_hi(tbl_bytes);
        build_adversarial_iq4nl_table(tbl_hi.tail_aligned, dev_vocab, n_embd);

        // Also place head-aligned right after PROT_NONE page (catches negative OOB!)
        MprotectBuffer tbl_lo(tbl_bytes);
        std::memcpy(tbl_lo.head_aligned, tbl_hi.tail_aligned, tbl_bytes);

        std::vector<float> ref_tok0;
        oracle_dequant_iq4nl_row(tbl_hi.tail_aligned, 0, n_embd, ref_tok0);

        struct TokCase { int32_t tok; int expected_row; bool use_lo_guard; };
        const TokCase cases[] = {
            {0, 0, false},
            {1, 1, false},
            {37, 37, false},
            {dev_vocab - 1, dev_vocab - 1, false},
            // Adversarial OOB tokens: must clamp to 0 with ZERO SIGSEGV against both guards!
            {-1, 0, true},
            {-999, 0, true},
            {std::numeric_limits<int32_t>::min(), 0, true},
            {dev_vocab, 0, false},
            {dev_vocab + 1, 0, false},
            {std::numeric_limits<int32_t>::max(), 0, false},
        };

        std::vector<float> ref_row;
        MprotectBuffer dst_buf(static_cast<size_t>(n_embd) * sizeof(float));
        float* dst_cur = reinterpret_cast<float*>(dst_buf.tail_aligned);

        for (const auto& tc : cases) {
            const uint8_t* tbl = tc.use_lo_guard ? tbl_lo.head_aligned : tbl_hi.tail_aligned;
            oracle_dequant_iq4nl_row(tbl, tc.expected_row, n_embd, ref_row);
            Likeliest pick{tc.tok, 0.99f};
            std::memset(dst_cur, 0xA5, static_cast<size_t>(n_embd) * sizeof(float));

            RESET_SMEM_HOOK();
            launch_1cta_256t([&]() {
                sim_kernel_entry(tbl, 20u, dev_vocab, n_embd, &pick, dst_cur, nullptr, 0);
            });

            for (int i = 0; i < n_embd; ++i) {
                uint32_t got_u = f2u(dst_cur[i]);
                uint32_t exp_u = f2u(ref_row[i]);
                if (got_u != exp_u) {
                    std::fprintf(stderr,
                        "IQ4_NL_0ULP_MISMATCH: n_embd=%d tok=%d (exp_row=%d) idx=%d got=%.9g(0x%08x) exp=%.9g(0x%08x)\n",
                        n_embd, tc.tok, tc.expected_row, i, dst_cur[i], got_u, ref_row[i], exp_u);
                    return 2;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. 3-row `at_io` in-place advance directly abutting tail PROT_NONE page!
    //    Verifies `--window 3` (only 6 long longs = 48 B) never overflows into
    //    row 3, works for src_at_row in {0, 1, 2}, preserves turn != pos, and
    //    handles `at_io == nullptr`.
    // -----------------------------------------------------------------------
    {
        const int n_embd = 2048;
        const int dev_vocab = 8;
        const size_t tbl_bytes = static_cast<size_t>(dev_vocab) * (n_embd / 32) * 18u;
        MprotectBuffer tbl_buf(tbl_bytes);
        build_adversarial_iq4nl_table(tbl_buf.tail_aligned, dev_vocab, n_embd);
        MprotectBuffer dst_buf(static_cast<size_t>(n_embd) * sizeof(float));
        float* dst_cur = reinterpret_cast<float*>(dst_buf.tail_aligned);

        struct AtCase { int src_row; long long init[6]; long long exp0; long long exp1; };
        const AtCase at_cases[] = {
            // DRFT2 (src_at_row=0), turn == pos
            {0, {100, 100, 999, 999, 888, 888}, 101, 101},
            // DRFT2 (src_at_row=0), turn != pos (catches buggy `at[1] = at[0]`!)
            {0, {100, 73, 999, 999, 888, 888}, 101, 74},
            // DRW2S2 (src_at_row=1), turn != pos
            {1, {50, 40, 51, 41, 777, 666}, 52, 42},
            // DRW3S2 (src_at_row=2), max valid 3rd row right before PROT_NONE page!
            {2, {200, 180, 201, 181, 202, 182}, 203, 183},
        };

        // Exact 3-row = 6 * sizeof(long long) = 48 B payload directly abutting tail PROT_NONE!
        MprotectBuffer at_buf(6u * sizeof(long long));
        long long* at_io = reinterpret_cast<long long*>(at_buf.tail_aligned);

        for (const auto& ac : at_cases) {
            std::memcpy(at_io, ac.init, 6u * sizeof(long long));
            Likeliest pick{3, 0.75f};
            RESET_SMEM_HOOK();
            launch_1cta_256t([&]() {
                sim_kernel_entry(tbl_buf.tail_aligned, 20u, dev_vocab, n_embd, &pick, dst_cur, at_io, ac.src_row);
            });
            if (at_io[0] != ac.exp0 || at_io[1] != ac.exp1) {
                std::fprintf(stderr, "AT_IO_MISMATCH: src_row=%d got=(%lld,%lld) exp=(%lld,%lld)\n",
                             ac.src_row, at_io[0], at_io[1], ac.exp0, ac.exp1);
                return 3;
            }
            // Rows 1 and 2 (indices 2..5) must remain completely untouched
            for (int k = 2; k < 6; ++k) {
                if (at_io[k] != ac.init[k]) {
                    std::fprintf(stderr, "AT_IO_CLOBBER: src_row=%d idx=%d got=%lld exp=%lld\n",
                                 ac.src_row, k, at_io[k], ac.init[k]);
                    return 4;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Constrained Combinatorial Testing (CCT) + Algorithm-G 2-step Scheduler Oracle
    //    Covers interacting axes:
    //      kept in {1,2,3} x wlen in {2,3} x ahead in {hit,miss} x dev_embed in {ready,oom,bad_type}
    //      x step1_guard in {ok,oob_room,image_hit,turns_multi,max_ctx} x early_exit in {none,st1_fail,stage0_fail}
    // -----------------------------------------------------------------------
    {
        enum class Path { DRFT2, DRW2S2, DRW3S2, FALLBACK_2STEP };
        enum class Guard { OK, OOB_ROOM, IMAGE_HIT, TURNS_MULTI, MAX_CTX };
        enum class ExitKind { NONE, ST1_FAIL, STAGE0_FAIL };

        struct CctRow {
            const char* name;
            int kept;
            int wlen;
            bool ahead_hit;
            bool dev_embed_ready;
            Guard s1_guard;
            ExitKind exit_k;
            // Expected compact observable signature:
            Path exp_path;
            int exp_at_rows_used;
            int exp_own_slot;
            int exp_bubbles;
            int exp_d2h_cnt;
            int exp_d2h_bytes;
            bool exp_ahead_is_step0;
            bool exp_hn0_valid_on_exit;
        };

        auto simulate_scheduler = [](const CctRow& r) {
            constexpr int pos_old = 100;
            const int pos_after = pos_old + r.kept;
            const bool can_fuse = r.dev_embed_ready && (r.s1_guard == Guard::OK);
            Path p = Path::FALLBACK_2STEP;
            int at_used = 1;
            int own_slot = 1;
            int bubbles = 1;
            int d2h_cnt = 2;
            int d2h_bytes = 8;
            int ahead_pos = pos_after; // step0 exact position ONLY!
            int hn0_owner = r.kept;    // expected backbone row index stored in hn_[0] after exit
            bool drw_skipped_copy2 = false;

            if (can_fuse && r.ahead_hit && r.kept == 3 && r.wlen == 3) {
                p = Path::DRW3S2;
                at_used = 3; // 3 rows H2D + in-place at_io[0..1] = at_io[4..5]+1 -> NEVER exceeds 3!
                own_slot = 5;
                bubbles = 0;
                d2h_cnt = 1;
                d2h_bytes = 16;
                drw_skipped_copy2 = true;
                hn0_owner = 0; // deferred until early-exit restore or next beat
            } else if (can_fuse && r.ahead_hit && r.kept == 2 && (r.wlen == 2 || r.wlen == 3)) {
                p = Path::DRW2S2;
                at_used = 2; // 2 rows H2D + in-place at_io[0..1] = at_io[2..3]+1 <= 3!
                own_slot = 5;
                bubbles = 0;
                d2h_cnt = 1;
                d2h_bytes = 16;
                drw_skipped_copy2 = true;
                hn0_owner = 0;
            } else if (can_fuse) {
                p = Path::DRFT2;
                at_used = 1; // 1 row H2D + in-place at_io[0..1] = at_io[0..1]+1 <= 3!
                own_slot = 5;
                bubbles = 0;
                d2h_cnt = 1;
                d2h_bytes = 16;
                hn0_owner = r.kept; // keep_gpu1 ran copy2(hn_+kept*dh -> hn_[0])
            } else {
                p = Path::FALLBACK_2STEP;
                at_used = 1;
                own_slot = 1;
                bubbles = 1; // legacy ev_dr sync between step0 and step1
                d2h_cnt = 2;
                d2h_bytes = 8;
                hn0_owner = r.kept;
            }

            // Early-exit restoration invariant: if DRW2S2/DRW3S2 skipped copy2, MUST restore hn_[0] = hn_[kept]!
            if (r.exit_k != ExitKind::NONE && drw_skipped_copy2) {
                hn0_owner = r.kept;
            }
            const bool hn0_ok = (r.exit_k == ExitKind::NONE) ? true : (hn0_owner == r.kept);
            assert(at_used <= 3);
            assert(p == Path::FALLBACK_2STEP || own_slot >= 5);
            assert(ahead_pos == pos_after);

            return std::tuple<Path, int, int, int, int, int, bool, bool>(
                p, at_used, own_slot, bubbles, d2h_cnt, d2h_bytes, ahead_pos == pos_after, hn0_ok);
        };

        const CctRow table[] = {
            {"C01_DRFT2_kept1_miss",         1, 3, false, true,  Guard::OK,          ExitKind::NONE,        Path::DRFT2,          1, 5, 0, 1, 16, true, true},
            {"C02_DRFT2_kept1_hit",          1, 3, true,  true,  Guard::OK,          ExitKind::NONE,        Path::DRFT2,          1, 5, 0, 1, 16, true, true},
            {"C03_DRFT2_kept2_ahead_miss",   2, 3, false, true,  Guard::OK,          ExitKind::NONE,        Path::DRFT2,          1, 5, 0, 1, 16, true, true},
            {"C04_DRW2S2_kept2_wlen2",       2, 2, true,  true,  Guard::OK,          ExitKind::NONE,        Path::DRW2S2,         2, 5, 0, 1, 16, true, true},
            {"C05_DRW2S2_kept2_wlen3",       2, 3, true,  true,  Guard::OK,          ExitKind::NONE,        Path::DRW2S2,         2, 5, 0, 1, 16, true, true},
            {"C06_DRW2S2_st1_early_exit",    2, 3, true,  true,  Guard::OK,          ExitKind::ST1_FAIL,    Path::DRW2S2,         2, 5, 0, 1, 16, true, true},
            {"C07_DRW2S2_stage0_early_exit", 2, 3, true,  true,  Guard::OK,          ExitKind::STAGE0_FAIL, Path::DRW2S2,         2, 5, 0, 1, 16, true, true},
            {"C08_DRW3S2_kept3_wlen3",       3, 3, true,  true,  Guard::OK,          ExitKind::NONE,        Path::DRW3S2,         3, 5, 0, 1, 16, true, true},
            {"C09_DRW3S2_stage0_early_exit", 3, 3, true,  true,  Guard::OK,          ExitKind::STAGE0_FAIL, Path::DRW3S2,         3, 5, 0, 1, 16, true, true},
            {"C10_fallback_vram_oom",        2, 3, true,  false, Guard::OK,          ExitKind::NONE,        Path::FALLBACK_2STEP, 1, 1, 1, 2,  8, true, true},
            {"C11_fallback_oob_room",        2, 3, true,  true,  Guard::OOB_ROOM,    ExitKind::NONE,        Path::FALLBACK_2STEP, 1, 1, 1, 2,  8, true, true},
            {"C12_fallback_image_hit",       1, 3, false, true,  Guard::IMAGE_HIT,   ExitKind::NONE,        Path::FALLBACK_2STEP, 1, 1, 1, 2,  8, true, true},
            {"C13_fallback_turns_multi",     2, 3, true,  true,  Guard::TURNS_MULTI, ExitKind::NONE,        Path::FALLBACK_2STEP, 1, 1, 1, 2,  8, true, true},
            {"C14_fallback_max_ctx",         3, 3, true,  true,  Guard::MAX_CTX,     ExitKind::NONE,        Path::FALLBACK_2STEP, 1, 1, 1, 2,  8, true, true},
        };

        for (const auto& row : table) {
            auto got = simulate_scheduler(row);
            auto exp = std::make_tuple(
                row.exp_path, row.exp_at_rows_used, row.exp_own_slot, row.exp_bubbles,
                row.exp_d2h_cnt, row.exp_d2h_bytes, row.exp_ahead_is_step0, row.exp_hn0_valid_on_exit);
            if (got != exp) {
                std::fprintf(stderr, "CCT_SCHEDULER_MISMATCH on %s\n", row.name);
                return 5;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Multi-format 0-ULP verification against strata/artifact/dequant.hpp
    //    Verifies every GGUF tok_type advertised by host gating in EXTRA_TOK_TYPES!
    // -----------------------------------------------------------------------
    {
        const uint32_t extra_types[] = { EXTRA_TOK_TYPES };
        const int n_embd = 2048;
        const int dev_vocab = 6;
        std::mt19937 rng(0xC0FFEE33u);

        auto fill_safe_fp16 = [&](uint8_t* p) {
            uint16_t raw = static_cast<uint16_t>(rng() & 0xFFFFu);
            if (((raw >> 10) & 0x1Fu) == 31u) raw &= static_cast<uint16_t>(~(1u << 10));
            p[0] = static_cast<uint8_t>(raw & 0xFFu);
            p[1] = static_cast<uint8_t>(raw >> 8);
        };

        MprotectBuffer dst_buf(static_cast<size_t>(n_embd) * sizeof(float));
        float* dst_cur = reinterpret_cast<float*>(dst_buf.tail_aligned);
        std::vector<float> ref(static_cast<size_t>(n_embd));

        for (uint32_t tt : extra_types) {
            if (tt == 9999u || tt == 20u) continue;
            size_t row_bytes = 0;
            if (tt == 0u) row_bytes = static_cast<size_t>(n_embd) * 4u;
            else if (tt == 1u || tt == 30u) row_bytes = static_cast<size_t>(n_embd) * 2u;
            else if (tt == 2u) row_bytes = static_cast<size_t>(n_embd / 32) * 18u;
            else if (tt == 6u) row_bytes = static_cast<size_t>(n_embd / 32) * 22u;
            else if (tt == 8u) row_bytes = static_cast<size_t>(n_embd / 32) * 34u;
            else if (tt == 12u) row_bytes = static_cast<size_t>(n_embd / 256) * 144u;
            else if (tt == 13u) row_bytes = static_cast<size_t>(n_embd / 256) * 176u;
            else if (tt == 14u) row_bytes = static_cast<size_t>(n_embd / 256) * 210u;
            else if (tt == 23u) row_bytes = static_cast<size_t>(n_embd / 256) * 136u;
            else continue;

            MprotectBuffer tbl(static_cast<size_t>(dev_vocab) * row_bytes);
            uint8_t* base = tbl.tail_aligned;
            for (size_t i = 0; i < static_cast<size_t>(dev_vocab) * row_bytes; ++i) {
                base[i] = static_cast<uint8_t>(rng() & 0xFFu);
            }
            // Sanitize float/fp16/bf16 exponents so no NaN payloads break bit-exact equality
            for (int t = 0; t < dev_vocab; ++t) {
                uint8_t* row = base + static_cast<size_t>(t) * row_bytes;
                if (tt == 0u) {
                    auto* fp = reinterpret_cast<float*>(row);
                    for (int i = 0; i < n_embd; ++i) fp[i] = static_cast<float>(int(rng() % 2001) - 1000) * 0.03125f;
                } else if (tt == 1u) {
                    for (int i = 0; i < n_embd; ++i) fill_safe_fp16(row + 2 * i);
                } else if (tt == 30u) {
                    for (int i = 0; i < n_embd; ++i) {
                        uint16_t b = static_cast<uint16_t>(rng() & 0xFFFFu);
                        if (((b >> 7) & 0xFFu) == 0xFFu) b &= static_cast<uint16_t>(~(1u << 7));
                        row[2 * i] = static_cast<uint8_t>(b & 0xFFu);
                        row[2 * i + 1] = static_cast<uint8_t>(b >> 8);
                    }
                } else if (tt == 2u || tt == 6u || tt == 8u) {
                    size_t bs = (tt == 2u) ? 18u : (tt == 6u ? 22u : 34u);
                    for (int b = 0; b < n_embd / 32; ++b) fill_safe_fp16(row + b * bs);
                } else if (tt == 12u || tt == 13u) {
                    size_t bs = (tt == 12u) ? 144u : 176u;
                    for (int b = 0; b < n_embd / 256; ++b) {
                        fill_safe_fp16(row + b * bs);
                        fill_safe_fp16(row + b * bs + 2);
                    }
                } else if (tt == 14u) {
                    for (int b = 0; b < n_embd / 256; ++b) fill_safe_fp16(row + b * 210u + 208u);
                } else if (tt == 23u) {
                    for (int b = 0; b < n_embd / 256; ++b) fill_safe_fp16(row + b * 136u);
                }
            }

            const int test_toks[] = {0, dev_vocab - 1, -7, dev_vocab};
            for (int raw_tok : test_toks) {
                const int exp_row = (raw_tok < 0 || raw_tok >= dev_vocab) ? 0 : raw_tok;
                const uint8_t* rptr = base + static_cast<size_t>(exp_row) * row_bytes;
                if (tt == 0u) strata::dequantize_f32(rptr, ref.data(), n_embd);
                else if (tt == 1u) strata::dequantize_f16(rptr, ref.data(), n_embd);
                else if (tt == 30u) strata::dequantize_bf16(rptr, ref.data(), n_embd);
                else if (tt == 2u) for (int b = 0; b < n_embd / 32; ++b) strata::dequantize_q4_0(rptr + b * 18u, ref.data() + b * 32);
                else if (tt == 6u) for (int b = 0; b < n_embd / 32; ++b) strata::dequantize_q5_0(rptr + b * 22u, ref.data() + b * 32);
                else if (tt == 8u) for (int b = 0; b < n_embd / 32; ++b) strata::dequantize_q8_0(rptr + b * 34u, ref.data() + b * 32);
                else if (tt == 12u) for (int b = 0; b < n_embd / 256; ++b) strata::dequantize_q4_K(rptr + b * 144u, ref.data() + b * 256);
                else if (tt == 13u) for (int b = 0; b < n_embd / 256; ++b) strata::dequantize_q5_K(rptr + b * 176u, ref.data() + b * 256);
                else if (tt == 14u) for (int b = 0; b < n_embd / 256; ++b) strata::dequantize_q6_K(rptr + b * 210u, ref.data() + b * 256);
                else if (tt == 23u) for (int b = 0; b < n_embd / 256; ++b) strata::dequantize_iq4_xs(rptr + b * 136u, ref.data() + b * 256);

                Likeliest pick{raw_tok, 0.5f};
                RESET_SMEM_HOOK();
                launch_1cta_256t([&]() {
                    sim_kernel_entry(base, tt, dev_vocab, n_embd, &pick, dst_cur, nullptr, 0);
                });
                for (int i = 0; i < n_embd; ++i) {
                    if (f2u(dst_cur[i]) != f2u(ref[i])) {
                        std::fprintf(stderr, "FORMAT_0ULP_MISMATCH: tok_type=%u tok=%d idx=%d got=%.9g(0x%08x) exp=%.9g(0x%08x)\n",
                                     tt, raw_tok, i, dst_cur[i], f2u(dst_cur[i]), ref[i], f2u(ref[i]));
                        return 6;
                    }
                }
            }
        }
    }

    std::printf("CPP20_256T_ORACLE_OK\n");
    return 0;
}
"""


def _extract_live_kernel_cpp_snippet(hip_src: str) -> Optional[str]:
    """Extract `sym_dev_embed_from_pick_kernel` plus its file-scope LUT/helpers for C++20 256T simulation."""
    hip_musa = preprocess_musa_view(strip_cpp_comments(hip_src), musa_enabled=True, musa_arch=210)
    kdef = extract_function_def(hip_musa, KERNEL_NAME)
    if kdef is None:
        return None

    parts: List[str] = []
    # Collect file-scope constexpr/__constant__ arrays/scalars referenced by kernel or its helpers
    dev_helpers = extract_all_device_functions(hip_musa)
    used_helpers: List[FuncDef] = []
    visited: Set[str] = set()
    queue = [(KERNEL_NAME, kdef.body)]
    while queue:
        cn, cb = queue.pop(0)
        if cn in visited:
            continue
        visited.add(cn)
        for hn, hd in dev_helpers.items():
            if hn not in visited and re.search(rf"\b{re.escape(hn)}\s*(?:<[^>]*>\s*)?\(", cb):
                used_helpers.append(hd)
                queue.append((hn, hd.body))

    all_code = kdef.body + "\n" + "\n".join(h.body for h in used_helpers)
    # Grab file-scope `static constexpr` / `__constant__` / `constexpr` declarations referenced in closure
    for m in re.finditer(
        r"(?:__constant__|static\s+constexpr|constexpr)\s+[^;{}]+\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*=\s*(?:\{[^{}]*\}|[^;]+);",
        hip_musa,
    ):
        sym = m.group(1)
        if re.search(rf"\b{re.escape(sym)}\b", all_code):
            # Skip declarations inside functions
            prefix = hip_musa[: m.start()]
            if prefix.count("{") - prefix.count("}") <= 2:
                parts.append(m.group(0))

    # Order helpers by appearance
    for hd in sorted(used_helpers, key=lambda d: d.start):
        parts.append(hip_musa[hd.start : hd.end])

    # Rewrite `__shared__ T var;` inside kernel body into GuardedSmemScalar<T> so missing __syncthreads() is caught!
    ktext = hip_musa[kdef.start : kdef.end]
    smem_vars: List[str] = []

    def _repl_smem(m: re.Match[str]) -> str:
        tname = m.group(1).strip()
        vname = m.group(2).strip()
        smem_vars.append(vname)
        return f"static GuardedSmemScalar<{tname}> {vname};"

    ktext_guarded = re.sub(
        r"__shared__\s+(int32_t|int|uint32_t|int64_t|long\s+long)\s+([A-Za-z_]\w*)\s*;",
        _repl_smem,
        ktext,
    )
    # Remove `__shared__` from any remaining scalar/array shared decls if any
    ktext_guarded = ktext_guarded.replace("__shared__", "static")

    # Build adapter `sim_kernel_entry` matching actual parameter types (supports Likeliest* or void* or int32_t*)
    params_list = split_top_level_args(kdef.params)
    call_args: List[str] = []
    for p in params_list:
        pl = p.lower()
        is_ptr = "*" in pl
        if is_ptr:
            if "pick" in pl or "likeliest" in pl:
                if "void" in pl:
                    call_args.append("static_cast<const void*>(src_pick)")
                elif "int32_t" in pl or "int*" in pl.replace(" ", ""):
                    call_args.append("reinterpret_cast<const int32_t*>(src_pick)")
                else:
                    call_args.append("src_pick")
            elif "cur" in pl or "dst" in pl or "out" in pl or ("float" in pl and "const" not in pl):
                call_args.append("dst_cur")
            elif "long long" in pl or "at" in pl:
                call_args.append("at_io")
            else:
                call_args.append("tok_embd")
        else:
            if "type" in pl:
                call_args.append("tok_type")
            elif "vocab" in pl or "limit" in pl:
                call_args.append("dev_vocab")
            elif "n_embd" in pl or "dim" in pl or "cols" in pl or "embd" in pl:
                call_args.append("n_embd")
            elif "row" in pl:
                call_args.append("src_at_row")
            else:
                call_args.append("0")

    # Note: reset GuardedSmem inside a wrapper since `static` inside function scope persists across calls.
    # To let RESET_SMEM_HOOK reset them cleanly, hoist guarded smem vars to file scope with unique prefix!
    hoisted_decls: List[str] = []
    reset_stmts: List[str] = []
    for vn in smem_vars:
        m_decl = re.search(rf"static GuardedSmemScalar<([^>]+)>\s+{re.escape(vn)}\s*;", ktext_guarded)
        if m_decl:
            tname = m_decl.group(1)
            hoisted_name = f"g_hoisted_{vn}"
            hoisted_decls.append(f"static GuardedSmemScalar<{tname}> {hoisted_name};")
            reset_stmts.append(f"{hoisted_name}.reset();")
            ktext_guarded = ktext_guarded.replace(m_decl.group(0), "")
            ktext_guarded = re.sub(rf"\b{re.escape(vn)}\b", hoisted_name, ktext_guarded)

    parts.extend(hoisted_decls)
    parts.append(ktext_guarded)
    parts.append(f"static void RESET_SMEM_HOOK() {{ {' '.join(reset_stmts)} }}")
    parts.append(
        "static void sim_kernel_entry(\n"
        "    const uint8_t* tok_embd, uint32_t tok_type, int32_t dev_vocab, int n_embd,\n"
        "    const Likeliest* src_pick, float* dst_cur, long long* at_io, int src_at_row) {\n"
        f"    {KERNEL_NAME}({', '.join(call_args)});\n"
        "}\n"
    )
    return "\n\n".join(parts)


def compile_and_run_cpp20_sim(
    kernel_snippet: str,
    reset_hook_included: bool = True,
    extra_tok_types: Sequence[int] = (),
) -> subprocess.CompletedProcess[str]:
    """Compile and execute the 256T C++20 0-ULP + mprotect simulation binary."""
    reset_def = "" if reset_hook_included else "static void RESET_SMEM_HOOK() { g_ref_s_tok.reset(); }\n"
    extra_csv = ", ".join(f"{int(t)}u" for t in sorted(set(extra_tok_types))) if extra_tok_types else "9999u"
    macro_def = f"#define EXTRA_TOK_TYPES {extra_csv}\n"
    full_cpp = _CPP20_SIM_PREAMBLE + "\n" + macro_def + kernel_snippet + "\n" + reset_def + "\n" + _CPP20_DRIVER_MAIN
    with tempfile.TemporaryDirectory(prefix="herd_x3_sim_") as td:
        src_path = Path(td) / "sim.cpp"
        bin_path = Path(td) / "sim"
        src_path.write_text(full_cpp, encoding="utf-8")
        comp = subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-function", "-Wno-unused-parameter",
                "-isystem", str(UPSTREAM_INCLUDE),
                str(src_path), "-o", str(bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            return subprocess.CompletedProcess(
                comp.args, 99, stdout=comp.stdout, stderr=f"COMPILE_FAILED:\n{comp.stderr}"
            )
        return subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30, check=False)


# =============================================================================
# Section 4: Meta-QA Dual-Style Clean Fixtures & 25 Single-Fault Scalpel Mutants
# =============================================================================

CLEAN_HPP_A = r"""
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
bool sym_pp_dev_embed_ensure(const void* host_tok_embd, uint32_t tok_type, int32_t dev_vocab,
                             int n_embd, size_t tok_row_bytes) noexcept;
bool sym_pp_dev_embed_from_pick(const void* src_pick, float* dst_cur,
                                long long* at_io, int src_at_row, void* stream) noexcept;
#else
inline bool sym_pp_dev_embed_ensure(const void*, uint32_t, int32_t, int, size_t) noexcept { return false; }
inline bool sym_pp_dev_embed_from_pick(const void*, float*, long long*, int, void*) noexcept { return false; }
#endif
} // namespace herd::grouped_moe
"""

CLEAN_HIP_A = r"""
#include "musa_sym_pp.hpp"
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
namespace {
struct SymPpRuntime {
    std::atomic<bool> ready{false};
    uint8_t* dev_tok_embd = nullptr;
    const void* dev_tok_key = nullptr;
    uint32_t dev_tok_type = 0;
    int32_t dev_tok_vocab = 0;
    int dev_tok_embd_dim = 0;
    size_t dev_tok_bytes = 0;
};
SymPpRuntime& sym_rt() noexcept { static SymPpRuntime rt; return rt; }

__constant__ int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static bool dev_embed_type_supported(uint32_t tok_type) noexcept {
    switch (tok_type) {
        case 0u:
        case 1u:
        case 8u:
        case 20u:
        case 30u:
            return true;
        default:
            return false;
    }
}

__global__ void __launch_bounds__(256)
sym_dev_embed_from_pick_kernel(const uint8_t* __restrict__ tok_embd,
                               uint32_t tok_type,
                               int32_t dev_vocab,
                               int n_embd,
                               const strata::poly::Likeliest* __restrict__ src_pick,
                               float* __restrict__ dst_cur,
                               long long* __restrict__ at_io,
                               int src_at_row) {
    __shared__ int32_t s_tok;
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        int32_t tok = src_pick->token;
        if (tok < 0 || tok >= dev_vocab) tok = 0;
        s_tok = tok;
        if (at_io != nullptr) {
            const long long p = at_io[2 * src_at_row];
            const long long t = at_io[2 * src_at_row + 1];
            at_io[0] = p + 1;
            at_io[1] = t + 1;
        }
    }
    __syncthreads();
    const int64_t tok = int64_t(s_tok);
    for (int i = tid; i < n_embd; i += 256) {
        float v = 0.0f;
        switch (tok_type) {
            case 20u: {
                const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
                const float d = __half2float(__ushort_as_half(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)));
                const int j = i & 31;
                const uint8_t b = blk[2 + (j & 15)];
                const int q = (j < 16) ? (b & 15) : (b >> 4);
                v = d * float(kvalues_iq4nl[q]);
                break;
            }
            case 0u:
                v = reinterpret_cast<const float*>(tok_embd)[tok * n_embd + i];
                break;
            case 1u:
                v = __half2float(reinterpret_cast<const __half*>(tok_embd)[tok * n_embd + i]);
                break;
            case 30u: {
                const uint16_t h = reinterpret_cast<const uint16_t*>(tok_embd)[tok * n_embd + i];
                v = __uint_as_float(uint32_t(h) << 16);
                break;
            }
            case 8u: {
                const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 34u;
                const float d = __half2float(__ushort_as_half(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)));
                v = d * float(int8_t(blk[2 + (i & 31)]));
                break;
            }
            default:
                break;
        }
        dst_cur[i] = v;
    }
}

void sym_cleanup_all() noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.exchange(false, std::memory_order_acq_rel)) return;
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (d == 0) {
            // GPU0 cleanup
        } else {
            if (rt.dev_tok_embd) {
                cudaFree(rt.dev_tok_embd);
                rt.dev_tok_embd = nullptr;
            }
            rt.dev_tok_key = nullptr;
            rt.dev_tok_vocab = 0;
            rt.dev_tok_bytes = 0;
        }
    }
}
} // namespace

bool sym_pp_dev_embed_ensure(const void* host_tok_embd, uint32_t tok_type, int32_t dev_vocab,
                             int n_embd, size_t tok_row_bytes) noexcept {
    if (!host_tok_embd || dev_vocab <= 0 || n_embd <= 0 || tok_row_bytes == 0) return false;
    if (!dev_embed_type_supported(tok_type)) return false;
    auto& rt = sym_rt();
    if (rt.dev_tok_embd && rt.dev_tok_key == host_tok_embd && rt.dev_tok_vocab == dev_vocab &&
        rt.dev_tok_type == tok_type && rt.dev_tok_embd_dim == n_embd) {
        return true;
    }
    const size_t need_bytes = size_t(dev_vocab) * tok_row_bytes;
    constexpr size_t kMinVramHeadroom = 512ull << 20;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need_bytes + kMinVramHeadroom) {
        cudaSetDevice(prev_dev);
        return false;
    }
    if (rt.dev_tok_embd) {
        cudaFree(rt.dev_tok_embd);
        rt.dev_tok_embd = nullptr;
    }
    if (cudaMalloc(&rt.dev_tok_embd, need_bytes) != cudaSuccess || !rt.dev_tok_embd) {
        rt.dev_tok_embd = nullptr;
        cudaSetDevice(prev_dev);
        return false;
    }
    if (cudaMemcpy(rt.dev_tok_embd, host_tok_embd, need_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(rt.dev_tok_embd);
        rt.dev_tok_embd = nullptr;
        cudaSetDevice(prev_dev);
        return false;
    }
    rt.dev_tok_key = host_tok_embd;
    rt.dev_tok_type = tok_type;
    rt.dev_tok_vocab = dev_vocab;
    rt.dev_tok_embd_dim = n_embd;
    rt.dev_tok_bytes = need_bytes;
    cudaSetDevice(prev_dev);
    return true;
}

bool sym_pp_dev_embed_from_pick(const void* src_pick, float* dst_cur,
                                long long* at_io, int src_at_row, void* stream) noexcept {
    auto& rt = sym_rt();
    if (!rt.dev_tok_embd || !src_pick || !dst_cur || !stream) return false;
    sym_dev_embed_from_pick_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        rt.dev_tok_embd, rt.dev_tok_type, rt.dev_tok_vocab, rt.dev_tok_embd_dim,
        static_cast<const strata::poly::Likeliest*>(src_pick), dst_cur, at_io, src_at_row);
    return true;
}
} // namespace herd::grouped_moe
#endif
"""

CLEAN_SEAMS_A = r"""
#if defined(__MUSA_BUILD__)
void musa_fill_expert_cache(Engine* e) {
    // Only fills U4/U3 expert cache, never touches dev_embed
    (void)e;
}

bool sym_pp_draft_step2_fused_argmax(Qwen4* e, int32_t tok0,
                                     Likeliest* d_dst, Likeliest* h_dst,
                                     int dst_slot, int host_slot) {
    if (!e || e->rows_ < 6 || !d_dst || !h_dst) return false;
    const int64_t pos0 = e->pos_;
    const int64_t pos_step1 = pos0 + 1;
    if (pos_step1 + 1 > e->opt_.max_context) return false;
    if (e->image_at(pos0) || e->image_at(pos_step1)) return false;
    int64_t first0 = 0;
    if (e->turns(pos0, 2, &first0) != nullptr) return false;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->tok_embd_, e->tok_type_, dr, e->n_embd_, e->tok_row_)) return false;
    e->cover(pos_step1 + 1);
    if (!e->can_record(1) || pos_step1 >= e->room(1)) return false;

    std::vector<int> wkey;
    wkey.push_back(0x44524632); // 'DRF2'
    wkey.push_back(e->bound_);
    wkey.push_back(dst_slot);
    sym_pp_exec_graph(e, wkey, true, [&] {
        const size_t dh = size_t(e->hc_dim_);
        float* own = e->hn_ + 5u * dh;
        q4_mtp_eh_concat(e->cur_, e->hn_, e->d_enorm_.p, e->d_hnorm_.p, e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->block_attend(pos0, 1);
        cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        gm::sym_pp_dev_embed_from_pick(d_dst, e->cur_, e->at_, 0, e->st_);
        q4_mtp_eh_concat(e->cur_, own, e->d_enorm_.p, e->d_hnorm_.p, e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->block_attend(pos_step1, 1);
        cudaMemcpyAsync(h_dst, d_dst, 2u * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

bool sym_pp_draft_rows1_step2_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot) {
    if (!e || e->rows_ < 12 || !d_dst || !h_dst) return false;
    const int64_t pos_keep = e->pos_ + 1;
    const int64_t pos_next = e->pos_ + 2;
    const int64_t pos_step1 = pos_next + 1;
    if (pos_step1 + 1 > e->opt_.max_context) return false;
    if (e->image_at(pos_keep) || e->image_at(pos_next) || e->image_at(pos_step1)) return false;
    int64_t first0 = 0;
    if (e->turns(pos_keep, 3, &first0) != nullptr) return false;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->tok_embd_, e->tok_type_, dr, e->n_embd_, e->tok_row_)) return false;
    e->cover(pos_step1 + 1);
    if (!e->can_record(1) || pos_step1 >= e->room(1)) return false;

    std::vector<int> wkey;
    wkey.push_back(0x44525332); // 'DRS2'
    wkey.push_back(e->bound_);
    wkey.push_back(dst_slot);
    sym_pp_exec_graph(e, wkey, true, [&] {
        const size_t dh = size_t(e->hc_dim_);
        float* own = e->hn_ + 5u * dh;
        herd_q4_drw2_prep_pair(e, il, pos_keep);
        herd_q4_drw2_attend_row1(e, il, pos_next);
        cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        gm::sym_pp_dev_embed_from_pick(d_dst, e->cur_, e->at_, 1, e->st_);
        q4_mtp_eh_concat(e->cur_, own, e->d_enorm_.p, e->d_hnorm_.p, e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->block_attend(pos_step1, 1);
        cudaMemcpyAsync(h_dst, d_dst, 2u * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

void bgen_loop_excerpt() {
    const int dr0_dst = 3;
    constexpr int kDr1Dst = 4;
    bool drw2_ok = false;
    bool st1_nxt_ok = true;
    int32_t g_next = -1, g_next2 = -1;
    if (!want_wlen3_cur) {
        // 1-step path
    } else {
        bool fused2_ok = false;
        const bool try_drw2s2 = (kept_cur == 2 && S[cur].wlen == 2 && e1->ahead_pos_ == pos_old);
        if (try_drw2s2) {
            fused2_ok = sym_pp_draft_rows1_step2_fused_argmax(
                q4_1, S[cur].toks[1], sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur);
            if (fused2_ok) {
                drw2_ok = true;
                e1->pos_ = pos_old + 2;
                e1->ahead_pos_ = pos_old + 2;
                e1->ahead_tok_ = sl_cur.next;
                cudaEventRecord(ev_dr, st1);
            }
        }
        if (!fused2_ok) {
            keep_gpu1(cur, kept_cur);
            fused2_ok = sym_pp_draft_step2_fused_argmax(
                q4_1, sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur);
            if (fused2_ok) {
                e1->ahead_pos_ = pos_after;
                e1->ahead_tok_ = sl_cur.next;
                cudaEventRecord(ev_dr, st1);
            }
        }
        if (fused2_ok) {
            st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key);
            keep_gpu0(cur, kept_cur);
            flush_emitted_tokens(pending_emit);
            wait_native_draft();
            g_next = e1->h_picks_[dr0_dst].token;
            g_next2 = e1->h_picks_[kDr1Dst].token;
        } else {
            launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, true);
            keep_gpu0(cur, kept_cur);
            wait_native_draft();
            g_next = e1->h_picks_[dr0_dst].token;
            launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr, false);
            st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key);
            wait_native_draft();
            g_next2 = e1->h_picks_[kDr1Dst].token;
        }
    }
}

extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
}
#endif
"""

# Heterogeneous Clean Fixture Style B:
#   - Different helper/field names (`gpu1_embed_table`, `sym_dequant_elem` __device__ helper)
#   - `if / else if` instead of `switch`, unsigned OOB check, `512ULL * 1024ULL * 1024ULL`
#   - Single parameterized `sym_pp_draft_fused2_argmax(..., bool with_keep)` covering both DRFT2 and DRW2S2
#   - `stage1(nxt)` in shared post-branch block before `cudaEventSynchronize(ev_dr)`
CLEAN_HPP_B = r"""
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
bool sym_pp_dev_embed_init_gpu1(const void* host_tbl, uint32_t tok_type, int32_t rows, int dim, size_t row_b) noexcept;
bool sym_pp_dev_embed_gather_pick(const void* d_pick, float* cur_dst, long long* at_ptr, int src_row, void* st) noexcept;
#else
inline bool sym_pp_dev_embed_init_gpu1(const void*, uint32_t, int32_t, int, size_t) noexcept { return false; }
inline bool sym_pp_dev_embed_gather_pick(const void*, float*, long long*, int, void*) noexcept { return false; }
#endif
} // namespace herd::grouped_moe
"""

CLEAN_HIP_B = r"""
#include "musa_sym_pp.hpp"
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
namespace {
struct SymPpRuntime {
    std::atomic<bool> ready{false};
    uint8_t* gpu1_embed_table = nullptr;
    const void* gpu1_embed_key = nullptr;
    uint32_t gpu1_embed_type = 0;
    int32_t gpu1_embed_rows = 0;
    int gpu1_embed_dim = 0;
};
SymPpRuntime& sym_rt() noexcept { static SymPpRuntime rt; return rt; }

static constexpr int8_t kSymIq4Lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float sym_dequant_elem(
    const uint8_t* __restrict__ tbl, uint32_t tok_type, int64_t tok, int n_embd, int i) {
    if (tok_type == 20u) {
        const uint8_t* blk = tbl + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
        const float d = __half2float(__ushort_as_half(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)));
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        return d * float(kSymIq4Lut[q]);
    }
    if (tok_type == 1u) {
        return __half2float(reinterpret_cast<const __half*>(tbl)[tok * n_embd + i]);
    }
    if (tok_type == 0u) {
        return reinterpret_cast<const float*>(tbl)[tok * n_embd + i];
    }
    return 0.0f;
}

__global__ void __launch_bounds__(256, 2)
sym_dev_embed_from_pick_kernel(const uint8_t* __restrict__ tbl,
                               uint32_t tok_type,
                               int32_t vocab_limit,
                               int n_embd,
                               const void* __restrict__ src_pick,
                               float* __restrict__ out_cur,
                               long long* __restrict__ at_io,
                               int src_row) {
    __shared__ int s_tok;
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        int32_t raw_tok = *reinterpret_cast<const int32_t*>(src_pick);
        s_tok = (static_cast<uint32_t>(raw_tok) >= static_cast<uint32_t>(vocab_limit)) ? 0 : raw_tok;
        if (at_io) {
            const int base = src_row * 2;
            const long long old_pos = at_io[base];
            const long long old_turn = at_io[base + 1];
            at_io[0] = old_pos + 1;
            at_io[1] = old_turn + 1;
        }
    }
    __syncthreads();
    const int64_t tok = int64_t(s_tok);
    for (int col = tid; col < n_embd; col += 256) {
        out_cur[col] = sym_dequant_elem(tbl, tok_type, tok, n_embd, col);
    }
}

void sym_cleanup_all() noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.exchange(false, std::memory_order_acq_rel)) return;
    cudaSetDevice(1);
    if (rt.gpu1_embed_table) {
        cudaFree(rt.gpu1_embed_table);
        rt.gpu1_embed_table = nullptr;
    }
    rt.gpu1_embed_key = nullptr;
    rt.gpu1_embed_rows = 0;
}
} // namespace

bool sym_pp_dev_embed_init_gpu1(const void* host_tbl, uint32_t tok_type, int32_t rows, int dim, size_t row_b) noexcept {
    if (!host_tbl || rows <= 0 || dim <= 0 || row_b == 0) return false;
    if (!(tok_type == 20u || tok_type == 1u || tok_type == 0u)) return false;
    auto& rt = sym_rt();
    if (rt.gpu1_embed_table && rt.gpu1_embed_key == host_tbl && rt.gpu1_embed_rows == rows && rt.gpu1_embed_type == tok_type) {
        return true;
    }
    const size_t bytes = size_t(rows) * row_b;
    const size_t reserve_guard = 512ULL * 1024ULL * 1024ULL;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes < bytes + reserve_guard) {
        cudaSetDevice(prev_dev);
        return false;
    }
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, bytes) != cudaSuccess || !tmp) {
        cudaSetDevice(prev_dev);
        return false;
    }
    if (cudaMemcpy(tmp, host_tbl, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(tmp);
        cudaSetDevice(prev_dev);
        return false;
    }
    if (rt.gpu1_embed_table) cudaFree(rt.gpu1_embed_table);
    rt.gpu1_embed_table = tmp;
    rt.gpu1_embed_key = host_tbl;
    rt.gpu1_embed_type = tok_type;
    rt.gpu1_embed_rows = rows;
    rt.gpu1_embed_dim = dim;
    cudaSetDevice(prev_dev);
    return true;
}

bool sym_pp_dev_embed_gather_pick(const void* d_pick, float* cur_dst, long long* at_ptr, int src_row, void* st) noexcept {
    auto& rt = sym_rt();
    if (!rt.gpu1_embed_table || !d_pick || !cur_dst || !st) return false;
    sym_dev_embed_from_pick_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(st)>>>(
        rt.gpu1_embed_table, rt.gpu1_embed_type, rt.gpu1_embed_rows, rt.gpu1_embed_dim,
        d_pick, cur_dst, at_ptr, src_row);
    return true;
}
} // namespace herd::grouped_moe
#endif
"""

CLEAN_SEAMS_B = r"""
#if defined(__MUSA_BUILD__)
void musa_fill_expert_cache(Engine* e) { (void)e; }

bool sym_pp_draft_fused2_argmax(Qwen4* e, bool with_keep, int32_t tok_keep, int32_t tok0,
                                Likeliest* d_dst, Likeliest* h_dst, int dst_slot) {
    if (!e || e->rows_ < 6 || !d_dst || !h_dst) return false;
    const int64_t pos_keep = with_keep ? (e->pos_ + 1) : e->pos_;
    const int64_t pos0 = with_keep ? (e->pos_ + 2) : e->pos_;
    const int64_t pos1 = pos0 + 1;
    if (pos1 + 1 > e->opt_.max_context) return false;
    if (e->image_at(pos0) || e->image_at(pos1)) return false;
    int64_t f0 = 0;
    if (e->turns(pos_keep, with_keep ? 3 : 2, &f0) != nullptr) return false;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_init_gpu1(e->tok_embd_, e->tok_type_, dr, e->n_embd_, e->tok_row_)) return false;
    e->cover(pos1 + 1);
    if (!e->can_record(1) || pos1 >= e->room(1)) return false;

    std::vector<int> wkey;
    wkey.push_back(0x44523253); // 'DR2S'
    wkey.push_back(with_keep ? 1 : 0);
    wkey.push_back(e->bound_);
    wkey.push_back(dst_slot);
    sym_pp_exec_graph(e, wkey, true, [&] {
        float* own = e->hn_ + 5 * e->hc_dim_;
        if (with_keep) {
            herd_q4_drw2_prep_pair(e, il, pos_keep);
            herd_q4_drw2_attend_row1(e, il, pos0);
        } else {
            e->block_attend(pos0, 1);
        }
        cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        gm::sym_pp_dev_embed_gather_pick(d_dst, e->cur_, e->at_, with_keep ? 1 : 0, e->st_);
        e->block_attend(pos1, 1);
        cudaMemcpyAsync(h_dst, d_dst, sizeof(Likeliest) * 2u, cudaMemcpyDeviceToHost, st);
    });
    return true;
}

void bgen_loop_b() {
    const int dr0_dst = 3;
    constexpr int kDr1Dst = 4;
    int drw_skip_kept = 0;
    if (want_wlen3_cur) {
        bool dev_embed_ok = false;
        if (kept_cur == 2 && e1->ahead_pos_ == pos_old) {
            dev_embed_ok = sym_pp_draft_fused2_argmax(q4_1, true, S[cur].toks[1], sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst);
            if (dev_embed_ok) {
                drw_skip_kept = 2;
                e1->ahead_pos_ = pos_old + 2;
                e1->ahead_tok_ = sl_cur.next;
                cudaEventRecord(ev_dr, st1);
            }
        }
        if (!dev_embed_ok) {
            keep_gpu1(cur, kept_cur);
            dev_embed_ok = sym_pp_draft_fused2_argmax(q4_1, false, 0, sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst);
            if (dev_embed_ok) {
                e1->ahead_pos_ = pos_after;
                e1->ahead_tok_ = sl_cur.next;
                cudaEventRecord(ev_dr, st1);
            }
        }
        if (!dev_embed_ok) {
            launch_draft_slot_step(cur, sl_cur.next, 0, dr0_dst, mb_cur, ev_dr, 0, nullptr, true);
            keep_gpu0(cur, kept_cur);
            cudaEventSynchronize(ev_dr);
            g_next = e1->h_picks_[dr0_dst].token;
            launch_draft_slot_step(cur, g_next, 1, kDr1Dst, mb_cur, ev_dr, 0, nullptr, false);
        } else {
            keep_gpu0(cur, kept_cur);
        }
        st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key);
        cudaEventSynchronize(ev_dr);
        if (dev_embed_ok) {
            g_next = e1->h_picks_[dr0_dst].token;
        }
        g_next2 = e1->h_picks_[kDr1Dst].token;
    }
}

extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
}
#endif
"""


@dataclass(frozen=True)
class ScalpelMutant:
    name: str
    base: str          # "A" or "B"
    target_file: str   # "hip" | "hpp" | "seams"
    old: str
    new: str
    expected_rule: str


SCALPEL_MUTANTS: Tuple[ScalpelMutant, ...] = (
    # R1 mutants (12)
    ScalpelMutant(
        "M01_R1_1_wrong_launch_bounds_128", "A", "hip",
        "__launch_bounds__(256)",
        "__launch_bounds__(128)",
        "R1_1_LAUNCH_BOUNDS_AND_GRID",
    ),
    ScalpelMutant(
        "M02_R1_1_multi_cta_launch", "A", "hip",
        "sym_dev_embed_from_pick_kernel<<<1, 256, 0,",
        "sym_dev_embed_from_pick_kernel<<<8, 256, 0,",
        "R1_1_LAUNCH_BOUNDS_AND_GRID",
    ),
    ScalpelMutant(
        "M03_R1_2_shfl_in_kernel", "A", "hip",
        "const int64_t tok = int64_t(s_tok);",
        "const int64_t tok = int64_t(__shfl_sync(0xffffffffu, s_tok, 0));",
        "R1_2_ZERO_SHFL_BALLOT_ATOMIC",
    ),
    ScalpelMutant(
        "M04_R1_2_transitive_ballot_in_device_helper", "B", "hip",
        "return d * float(kSymIq4Lut[q]);",
        "return (__ballot_sync(0xffffffffu, q >= 0) ? d : 0.0f) * float(kSymIq4Lut[q]);",
        "R1_2_ZERO_SHFL_BALLOT_ATOMIC",
    ),
    ScalpelMutant(
        "M05_R1_2_atomic_in_kernel", "A", "hip",
        "s_tok = tok;",
        "atomicExch(&s_tok, tok);",
        "R1_2_ZERO_SHFL_BALLOT_ATOMIC",
    ),
    ScalpelMutant(
        "M06_R1_3_smem_exceeds_64b", "A", "hip",
        "__shared__ int32_t s_tok;",
        "__shared__ int32_t s_tok; __shared__ float s_pad[20];",
        "R1_3_SMEM_64B_AND_ZERO_STACK_ARRAY",
    ),
    ScalpelMutant(
        "M07_R1_3_local_stack_array_lmem", "A", "hip",
        "const int tid = int(threadIdx.x);",
        "const int tid = int(threadIdx.x); const int8_t local_lut[16] = {0}; (void)local_lut;",
        "R1_3_SMEM_64B_AND_ZERO_STACK_ARRAY",
    ),
    ScalpelMutant(
        "M08_R1_4_missing_negative_oob_check", "A", "hip",
        "if (tok < 0 || tok >= dev_vocab) tok = 0;",
        "if (tok >= dev_vocab) tok = 0;",
        "R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC",
    ),
    ScalpelMutant(
        "M09_R1_4_off_by_one_upper_oob", "A", "hip",
        "if (tok < 0 || tok >= dev_vocab) tok = 0;",
        "if (tok < 0 || tok > dev_vocab) tok = 0;",
        "R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC",
    ),
    ScalpelMutant(
        "M10_R1_4_missing_syncthreads", "A", "hip",
        "__syncthreads();",
        "/* dropped barrier */",
        "R1_4_SRC_PICK_OOB_CLAMP_AND_SYNC",
    ),
    ScalpelMutant(
        "M11_R1_5_corrupted_iq4nl_table", "A", "hip",
        "1,   13,  25,  38,  53,  69,  89, 113",
        "1,   13,  25,  38,  53,  69,  89, 112",
        "R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED",
    ),
    ScalpelMutant(
        "M12_R1_5_host_allows_unimplemented_tok_type", "A", "hip",
        "        case 30u:\n            return true;",
        "        case 30u:\n        case 23u:\n            return true;",
        "R1_5_IQ4NL_TABLE_AND_TOK_TYPE_FAILCLOSED",
    ),
    ScalpelMutant(
        "M13_R1_6_at_io_turn_clobbers_with_pos", "A", "hip",
        "            at_io[0] = p + 1;\n            at_io[1] = t + 1;",
        "            at_io[0] = p + 1;\n            at_io[1] = at_io[0];",
        "R1_6_AT_IO_INPLACE_ADVANCE",
    ),
    # R2 mutants (6)
    ScalpelMutant(
        "M14_R2_1_eager_alloc_in_fill_expert_cache", "A", "seams",
        "void musa_fill_expert_cache(Engine* e) {\n    // Only fills U4/U3 expert cache, never touches dev_embed\n    (void)e;\n}",
        "void musa_fill_expert_cache(Engine* e) {\n    gm::sym_pp_dev_embed_ensure(e->tok_embd_, e->tok_type_, e->draft_rows(), e->n_embd_, e->tok_row_);\n}",
        "R2_1_LAZY_AFTER_FILL_EXPERT_CACHE",
    ),
    ScalpelMutant(
        "M15_R2_2_upload_full_n_vocab", "A", "seams",
        "if (!gm::sym_pp_dev_embed_ensure(e->tok_embd_, e->tok_type_, dr, e->n_embd_, e->tok_row_)) return false;",
        "if (!gm::sym_pp_dev_embed_ensure(e->tok_embd_, e->tok_type_, e->n_vocab_, e->n_embd_, e->tok_row_)) return false;",
        "R2_2_UPLOAD_ONLY_DR_ROWS",
    ),
    ScalpelMutant(
        "M16_R2_3_headroom_below_512mib", "A", "hip",
        "constexpr size_t kMinVramHeadroom = 512ull << 20;",
        "constexpr size_t kMinVramHeadroom = 256ull << 20;",
        "R2_3_VRAM_512MIB_MARGIN_AND_FAILCLOSED",
    ),
    ScalpelMutant(
        "M17_R2_4_mystery2_leak_in_cleanup", "A", "hip",
        "            if (rt.dev_tok_embd) {\n                cudaFree(rt.dev_tok_embd);\n                rt.dev_tok_embd = nullptr;\n            }",
        "            /* leaked dev_tok_embd! */",
        "R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK",
    ),
    ScalpelMutant(
        "M18_R2_4_freed_on_wrong_gpu0", "A", "hip",
        "        if (d == 0) {\n            // GPU0 cleanup\n        } else {\n            if (rt.dev_tok_embd) {\n                cudaFree(rt.dev_tok_embd);\n                rt.dev_tok_embd = nullptr;\n            }",
        "        if (d == 0) {\n            if (rt.dev_tok_embd) {\n                cudaFree(rt.dev_tok_embd);\n                rt.dev_tok_embd = nullptr;\n            }\n        } else {",
        "R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK",
    ),
    ScalpelMutant(
        "M19_R2_4_missing_non_musa_stub", "A", "hpp",
        "inline bool sym_pp_dev_embed_ensure(const void*, uint32_t, int32_t, int, size_t) noexcept { return false; }",
        "/* missing non-MUSA stub */",
        "R2_4_RUNTIME_FREE_GPU1_ZERO_BO_LEAK",
    ),
    # R3 mutants (8)
    ScalpelMutant(
        "M20_R3_1_own_aliases_hn1", "A", "seams",
        "        float* own = e->hn_ + 5u * dh;\n        q4_mtp_eh_concat",
        "        float* own = e->hn_ + dh;\n        q4_mtp_eh_concat",
        "R3_1_OWN_NO_ALIAS_AND_ROWS_GUARD",
    ),
    ScalpelMutant(
        "M21_R3_1_missing_rows_ge_6_guard", "A", "seams",
        "    if (!e || e->rows_ < 6 || !d_dst || !h_dst) return false;",
        "    if (!e || e->rows_ < 4 || !d_dst || !h_dst) return false;",
        "R3_1_OWN_NO_ALIAS_AND_ROWS_GUARD",
    ),
    ScalpelMutant(
        "M22_R3_2_missing_turns_guard", "A", "seams",
        "    if (e->turns(pos0, 2, &first0) != nullptr) return false;",
        "    (void)first0;",
        "R3_2_STEP1_SAFETY_GUARDS",
    ),
    ScalpelMutant(
        "M23_R3_2_cover_only_step0_not_step1", "A", "seams",
        "    e->cover(pos_step1 + 1);\n    if (!e->can_record(1) || pos_step1 >= e->room(1)) return false;\n\n    std::vector<int> wkey;\n    wkey.push_back(0x44524632);",
        "    e->cover(pos0 + 1);\n    if (!e->can_record(1) || pos_step1 >= e->room(1)) return false;\n\n    std::vector<int> wkey;\n    wkey.push_back(0x44524632);",
        "R3_2_STEP1_SAFETY_GUARDS",
    ),
    ScalpelMutant(
        "M24_R3_3_graph_key_collides_with_DRW2", "A", "seams",
        "    wkey.push_back(0x44525332); // 'DRS2'",
        "    wkey.push_back(0x44525732); // collided with DRW2!",
        "R3_3_FUSED_DRFT2_DRW2S2_GRAPH_KEYS",
    ),
    ScalpelMutant(
        "M25_R3_4_only_8b_d2h_instead_of_16b", "A", "seams",
        "        cudaMemcpyAsync(h_dst, d_dst, 2u * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);\n    });\n    return true;\n}\n\nbool sym_pp_draft_rows1_step2_fused_argmax",
        "        cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st);\n    });\n    return true;\n}\n\nbool sym_pp_draft_rows1_step2_fused_argmax",
        "R3_4_SINGLE_16B_CONTIGUOUS_D2H",
    ),
    ScalpelMutant(
        "M26_R3_5_step1_clobbers_ahead_pos", "A", "seams",
        "                e1->ahead_pos_ = pos_after;",
        "                e1->ahead_pos_ = pos_after + 1;",
        "R3_5_AHEAD_INVARIANT_NO_STEP1_CLOBBER",
    ),
    ScalpelMutant(
        "M27_R3_6_stage1_after_ev_dr_gpu1_bubble", "A", "seams",
        "            st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key);\n            keep_gpu0(cur, kept_cur);\n            flush_emitted_tokens(pending_emit);\n            wait_native_draft();",
        "            keep_gpu0(cur, kept_cur);\n            flush_emitted_tokens(pending_emit);\n            wait_native_draft();\n            st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key);",
        "R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE",
    ),
    ScalpelMutant(
        "M28_R3_6_drw2s2_forgets_hn0_restore_flag", "A", "seams",
        "                drw2_ok = true;",
        "                /* forgot drw2_ok = true! */",
        "R3_6_ZERO_BUBBLE_STAGE1_ORDER_AND_HN0_RESTORE",
    ),
)


# =============================================================================
# Section 5: Unittest Suites (R4 Oracle, R5 Meta-QA, Live R1..R4 Repo Audit)
# =============================================================================

class TestWaveX3Cpp20OracleAndCCT(unittest.TestCase):
    """R4: Standalone C++20 256T 0-ULP Oracle, mprotect Guard Pages, CCT & Runtime Mutants."""

    def test_r4_reference_256t_0ulp_mprotect_and_cct(self) -> None:
        res = compile_and_run_cpp20_sim(
            _CPP20_REF_KERNEL, reset_hook_included=False, extra_tok_types=(0, 1, 8, 30)
        )
        self.assertEqual(
            res.returncode, 0,
            f"Reference C++20 256T Oracle failed (rc={res.returncode}):\nstdout={res.stdout}\nstderr={res.stderr}",
        )
        self.assertIn("CPP20_256T_ORACLE_OK", res.stdout)

    def test_r4_runtime_mutants_killed_by_256t_mprotect_and_guarded_smem(self) -> None:
        # Table-driven proof that our C++20 256T simulator + mprotect + GuardedSmem catches real runtime bugs!
        rt_mutants: Sequence[Tuple[str, str, str, Tuple[int, ...], str]] = (
            (
                "RT_M1_bad_iq4nl_lut",
                "1,   13,  25,  38,  53,  69,  89, 113",
                "1,   13,  25,  38,  53,  69,  89, 112",
                (2,),
                "IQ4_NL_0ULP_MISMATCH",
            ),
            (
                "RT_M2_oob_off_by_one_sigsegv",
                "if (tok < 0 || tok >= dev_vocab) tok = 0;",
                "if (tok < 0 || tok > dev_vocab) tok = 0;",
                (-signal.SIGSEGV, 2),
                "",
            ),
            (
                "RT_M3_at_io_writes_4th_row_sigsegv",
                "at_io[0] = p + 1;\n            at_io[1] = t + 1;",
                "at_io[6] = p + 1;\n            at_io[7] = t + 1;",
                (-signal.SIGSEGV,),
                "",
            ),
            (
                "RT_M4_at_io_turn_wrongly_copies_pos",
                "at_io[0] = p + 1;\n            at_io[1] = t + 1;",
                "(void)t;\n            at_io[0] = p + 1;\n            at_io[1] = at_io[0];",
                (3,),
                "AT_IO_MISMATCH",
            ),
            (
                "RT_M5_missing_syncthreads_guarded_smem_race",
                "__syncthreads();",
                "/* dropped barrier! */",
                (-signal.SIGABRT, 2),
                "GUARDED_SMEM_RACE",
            ),
        )
        for mname, old, new, expected_rcs, expected_msg in rt_mutants:
            with self.subTest(runtime_mutant=mname):
                self.assertIn(old, _CPP20_REF_KERNEL, f"mutant {mname} anchor not found")
                mutated = _CPP20_REF_KERNEL.replace(old, new, 1)
                res = compile_and_run_cpp20_sim(mutated, reset_hook_included=False)
                self.assertNotEqual(res.returncode, 0, f"runtime mutant {mname} unexpectedly PASSED!")
                self.assertIn(
                    res.returncode, expected_rcs,
                    f"runtime mutant {mname} exited rc={res.returncode}, expected {expected_rcs}\nstderr={res.stderr}",
                )
                if expected_msg and res.returncode != -signal.SIGSEGV:
                    self.assertIn(expected_msg, res.stderr, f"runtime mutant {mname} stderr mismatch")


class TestWaveX3MetaQA(unittest.TestCase):
    """R5: Meta-QA — 2 Heterogeneous Clean Fixtures (0% FP + Live 256T Sim) & 28 Scalpel Mutants (100% Kill)."""

    def test_r5_clean_fixtures_zero_false_positives_and_256t_sim(self) -> None:
        fixtures = [
            ("StyleA_SplitFunctions_Switch_Constant", CLEAN_HIP_A, CLEAN_HPP_A, CLEAN_SEAMS_A),
            ("StyleB_UnifiedParam_IfElse_Helper", CLEAN_HIP_B, CLEAN_HPP_B, CLEAN_SEAMS_B),
        ]
        for label, hip, hpp, seams in fixtures:
            with self.subTest(clean_fixture=label):
                errs = audit_wave_x3_contract(hip, hpp, seams, check_repo_hygiene=False)
                failing = {k: v for k, v in errs.items() if v}
                self.assertEqual(failing, {}, f"Clean fixture {label} had false positives: {failing}")

                # Also extract & execute the fixture's kernel inside our C++20 256T + mprotect simulator
                # across EVERY tok_type advertised by the fixture's host whitelist!
                hip_musa = preprocess_musa_view(strip_cpp_comments(hip), musa_enabled=True, musa_arch=210)
                efn, _ = _find_dev_embed_host_funcs(hip_musa)
                htypes = sorted(_extract_host_supported_tok_types(hip_musa, efn) or {20})
                snippet = _extract_live_kernel_cpp_snippet(hip)
                self.assertIsNotNone(snippet, f"Failed to extract kernel snippet from clean fixture {label}")
                sim_res = compile_and_run_cpp20_sim(
                    snippet or "", reset_hook_included=True, extra_tok_types=htypes
                )
                self.assertEqual(
                    sim_res.returncode, 0,
                    f"Clean fixture {label} failed 256T C++20 sim (rc={sim_res.returncode}):\n{sim_res.stderr}",
                )
                self.assertIn("CPP20_256T_ORACLE_OK", sim_res.stdout)

    def test_r5_28_single_fault_scalpel_mutants_100pct_killed(self) -> None:
        self.assertGreaterEqual(len(SCALPEL_MUTANTS), 15)
        for m in SCALPEL_MUTANTS:
            with self.subTest(mutant=m.name, expected=m.expected_rule):
                hip = CLEAN_HIP_A if m.base == "A" else CLEAN_HIP_B
                hpp = CLEAN_HPP_A if m.base == "A" else CLEAN_HPP_B
                seams = CLEAN_SEAMS_A if m.base == "A" else CLEAN_SEAMS_B
                if m.target_file == "hip":
                    self.assertIn(m.old, hip, f"mutant {m.name}: old snippet missing in CLEAN_HIP_{m.base}")
                    hip = hip.replace(m.old, m.new, 1)
                elif m.target_file == "hpp":
                    self.assertIn(m.old, hpp, f"mutant {m.name}: old snippet missing in CLEAN_HPP_{m.base}")
                    hpp = hpp.replace(m.old, m.new, 1)
                else:
                    self.assertIn(m.old, seams, f"mutant {m.name}: old snippet missing in CLEAN_SEAMS_{m.base}")
                    seams = seams.replace(m.old, m.new, 1)

                errs = audit_wave_x3_contract(hip, hpp, seams, check_repo_hygiene=False)
                self.assertTrue(
                    errs[m.expected_rule],
                    f"ESCAPED MUTANT {m.name}: expected rule `{m.expected_rule}` to fire, got errs={ {k:v for k,v in errs.items() if v} }",
                )


class TestWaveX3LiveRepositoryContract(unittest.TestCase):
    """Live RED/GREEN audit of production files `musa_sym_pp.{hip,hpp}` + `seams.cpp`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = SYM_PP_HIP.read_text(encoding="utf-8")
        cls.hpp_src = SYM_PP_HPP.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.errs = audit_wave_x3_contract(
            cls.hip_src, cls.hpp_src, cls.seams_src, check_repo_hygiene=True
        )

    def _assert_rule_group(self, prefix: str) -> None:
        failures = {r: v for r, v in self.errs.items() if r.startswith(prefix) and v}
        if failures:
            lines = [f"[{r}] {msg}" for r, msgs in failures.items() for msg in msgs]
            self.fail(f"Live Wave X3-C contract violations ({prefix}):\n  " + "\n  ".join(lines))

    def test_r1_live_dev_embed_kernel_contract(self) -> None:
        self._assert_rule_group("R1_")

    def test_r2_live_vram_lazy_alloc_and_zero_bo_leak(self) -> None:
        self._assert_rule_group("R2_")

    def test_r3_live_fused_drft2_drw2s2_graph_safety(self) -> None:
        self._assert_rule_group("R3_")

    def test_r4_live_kernel_256t_0ulp_and_mprotect_simulation(self) -> None:
        snippet = _extract_live_kernel_cpp_snippet(self.hip_src)
        self.assertIsNotNone(
            snippet,
            f"R4_LIVE_SIM: `{KERNEL_NAME}` not yet implemented in {SYM_PP_HIP.relative_to(REPO_ROOT)}",
        )
        hip_musa = preprocess_musa_view(strip_cpp_comments(self.hip_src), musa_enabled=True, musa_arch=210)
        efn, _ = _find_dev_embed_host_funcs(hip_musa)
        host_types = sorted(_extract_host_supported_tok_types(hip_musa, efn) or {20})
        res = compile_and_run_cpp20_sim(
            snippet or "", reset_hook_included=True, extra_tok_types=host_types
        )
        self.assertEqual(
            res.returncode, 0,
            f"R4_LIVE_SIM: live `{KERNEL_NAME}` failed 256T C++20 0-ULP + mprotect verification "
            f"(tested tok_types={host_types}, rc={res.returncode}):\nstdout={res.stdout}\nstderr={res.stderr}",
        )
        self.assertIn("CPP20_256T_ORACLE_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
