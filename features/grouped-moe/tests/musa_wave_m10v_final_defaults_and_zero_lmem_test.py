"""Adversarial TDD & Constrained Combinatorial Tests for Wave M10-V.

Wave M10-V final closure contracts:
  V1 (imma_repack.hip):
    - Zero __noinline__ / __attribute__((noinline)) / [[noinline]] on any QSA RoPE
      helper or imma_qsa_mixed_prep_rN_kernel related declaration (prevents mp_21
      .private_memory_size = 24 LMEM spill regression).
    - Pure-math __device__ __forceinline__ float2 RoPE helper taking value-only
      parameters (zero '&' or '*' to prevent address-escape LMEM spill), containing
      powf + sincosf, 0 __syncthreads(), and 0 atomics.
    - imma_qsa_mixed_prep_rN_kernel calls the forceinline float2 helper, keeps a
      single for (int ri = 0; ri < R; ++ri) input-quantization loop, keeps a single
      merged Q/K kQsaSign1[lane] WHT, has 0 raw sincosf( in Q/K paths (excluding
      Role 3 IDX), and 0 atomics.
    - Independent IEEE-754 binary32 0-ULP numerical equivalence between float2
      by-value return and legacy float& out-param reference across Algorithm G
      coordinates (turn_pos x n_rot x with_norm x rope_theta x lane_region).

  V2 (imma_u4_experts.hip + imma_repack.hip):
    - DRY default 4096 for HERD_MUSA_U4_DIRECT_M4_MIN on BOTH U4
      (imma_musa_u4_direct_m4_min) and U8 (u8_m4_min), symbolically executed over
      18 adversarial env inputs with strict U4 == U8 isomorphism, [64, 131072]
      clamp, non-positive/invalid fallback to 4096, and rejection of atoi().
    - Combinatorial (use_m4, use_m2) routing equivalence across default (4096, 2048)
      and explicit overrides, enforcing 64/32-alignment and !use_m4 mutual exclusion.

  V3 (attention_overhaul.hip):
    - HERD_MUSA_QSA_SHARED_KV2 defaults to OFF (0) inside #if defined(__MUSA_BUILD__);
      14 adversarial env inputs must return 0 except exact "1" -> 1 and "2" -> 2.
    - ov_try_launch_saw4_window2_hot rejects b2_288/b2_1280/g1_doc1024 when mode=0,
      enforces CF-04 32-CTA floor when mode=1, preserves opt-in mode=2 for even
      tokens>=2 & splits>=2 & !qr_smem, launches dim3(kv_heads, skinny_splits, pairs),
      256, and preserves fallback in ov_launch_saw4_hot_tail_musa.

Standalone runnable:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_wave_m10v_final_defaults_and_zero_lmem_test.py
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
U4_EXPERTS_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
ATTN_OVERHAUL_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"


# =============================================================================
# Part 1: Comment-safe C++ Parsing & General Expression Symbolic Evaluator
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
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


def find_matching_delim(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter, skipping string/char literals."""
    if open_idx < 0 or open_idx >= len(s) or s[open_idx] != open_ch:
        raise ValueError(f"Expected {open_ch!r} at index {open_idx}")
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if s[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if s[i] == quote:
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
    raise ValueError(f"Unmatched {open_ch!r} starting at {open_idx}")


@dataclass(frozen=True)
class CppFunction:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int


def extract_function_by_name(src_nc: str, name: str) -> Optional[CppFunction]:
    """Extract a C++ function definition (not call/declaration) by exact identifier."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src_nc):
        # Reject member calls or method calls like obj.name( / ptr->name( / ::call
        prev_idx = m.start() - 1
        while prev_idx >= 0 and src_nc[prev_idx].isspace():
            prev_idx -= 1
        if prev_idx >= 0 and src_nc[prev_idx] in (".", ">", "=", "(", ",", "!", "&", "|", "?", ":"):
            # Could be `return name(` or `foo(name(`; also filter `::` unless qualified def
            if src_nc[prev_idx] != ":" or (prev_idx > 0 and src_nc[prev_idx - 1] != ":"):
                continue
        paren_open = src_nc.find("(", m.start())
        try:
            paren_close = find_matching_delim(src_nc, paren_open, "(", ")")
        except ValueError:
            continue
        # Scan qualifiers (const, noexcept, __attribute__, etc.) between ) and { or ;
        j = paren_close + 1
        n = len(src_nc)
        found_brace = -1
        while j < n:
            if src_nc[j] == "{":
                found_brace = j
                break
            if src_nc[j] == ";":
                break
            if src_nc[j] == "(":
                try:
                    j = find_matching_delim(src_nc, j, "(", ")") + 1
                    continue
                except ValueError:
                    break
            j += 1
        if found_brace < 0:
            continue
        # Header starts after the previous statement/block boundary (;, }, #line)
        hdr_start = m.start()
        k = m.start() - 1
        while k >= 0:
            c = src_nc[k]
            if c in (";", "}", "{"):
                hdr_start = k + 1
                break
            if c == "\n":
                # Check if previous line is a preprocessor directive
                line_start = src_nc.rfind("\n", 0, k) + 1
                if src_nc[line_start:k].lstrip().startswith("#"):
                    hdr_start = k + 1
                    break
            k -= 1
        else:
            hdr_start = 0
        header = src_nc[hdr_start:m.start()].strip()
        # Filter control statements or assignments masquerading before a block
        if re.search(r"\b(if|for|while|switch|return|else)\b", header):
            continue
        body_end = find_matching_delim(src_nc, found_brace, "{", "}")
        return CppFunction(
            name=name,
            header=header,
            params=src_nc[paren_open + 1:paren_close],
            body=src_nc[found_brace + 1:body_end],
            start=hdr_start,
            end=body_end + 1,
        )
    return None


def unwrap_cached_lambda_body(body: str) -> str:
    """If a function body caches via `static const int x = []() ... { ... }(); return x;`, unwrap it."""
    m = re.search(
        r"static\s+(?:const\s+)?int\s+\w+\s*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?(?:\s*noexcept)?(?:\s*->\s*int)?\s*\{",
        body,
    )
    if not m:
        return body
    brace_open = body.find("{", m.start())
    brace_close = find_matching_delim(body, brace_open, "{", "}")
    return body[brace_open + 1:brace_close]


def extract_u8_m4_or_m2_parser_body(repack_nc: str, env_name: str, local_var: str) -> Optional[str]:
    """Extract U8 env parser body from either a local lambda init or a helper function."""
    # Style A: `static const int u8_m4_min = [...] { ... }();`
    pat_lambda = re.compile(
        rf"\b{re.escape(local_var)}\s*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?(?:\s*noexcept)?(?:\s*->\s*int)?\s*\{{"
    )
    for m in pat_lambda.finditer(repack_nc):
        brace_open = repack_nc.find("{", m.start())
        brace_close = find_matching_delim(repack_nc, brace_open, "{", "}")
        candidate = repack_nc[brace_open + 1:brace_close]
        if f'"{env_name}"' in candidate:
            return candidate
    # Style B: extracted helper function referencing env_name
    for m in re.finditer(rf'"{re.escape(env_name)}"', repack_nc):
        # Walk backward to enclosing function opening brace
        pos = m.start()
        depth = 0
        func_brace = -1
        for i in range(pos, -1, -1):
            c = repack_nc[i]
            if c == "}":
                depth += 1
            elif c == "{":
                if depth == 0:
                    func_brace = i
                    break
                depth -= 1
        if func_brace >= 0:
            brace_close = find_matching_delim(repack_nc, func_brace, "{", "}")
            return unwrap_cached_lambda_body(repack_nc[func_brace + 1:brace_close])
    return None


def is_inside_musa_build_guard(src_nc: str, target_pos: int) -> bool:
    """Track preprocessor #if/#ifdef/#ifndef/#elif/#else/#endif stack to verify __MUSA_BUILD__."""
    stack: List[Tuple[str, bool]] = []
    pos = 0
    for line in src_nc.splitlines(keepends=True):
        if pos >= target_pos:
            break
        s = line.lstrip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_if:
                kind, expr = m_if.group(1), m_if.group(2)
                if kind == "ifdef":
                    is_musa = bool(re.search(r"\b__MUSA_BUILD__\b", expr))
                elif kind == "if":
                    is_musa = bool(
                        re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", expr)
                        and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                    )
                else:
                    is_musa = False
                stack.append((kind, is_musa))
            elif m_elif and stack:
                expr = m_elif.group(1)
                is_musa = bool(
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", expr)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
                stack[-1] = ("elif", is_musa)
            elif m_else and stack:
                kind, prev_musa = stack[-1]
                # #ifndef __MUSA_BUILD__ ... #else enters MUSA build; #ifdef ... #else leaves it
                stack[-1] = ("else", False if prev_musa else (kind == "ifndef_musa"))
            elif m_endif and stack:
                stack.pop()
        pos += len(line)
    return any(is_musa for _, is_musa in stack)


# --- Recursive-descent C boolean/arithmetic expression evaluator ---

_EXPR_TOK_RE = re.compile(
    r"""
    \s*(?:
        (?P<STR>"(?:\\.|[^"\\])*") |
        (?P<CHR>'(?:\\.|[^'\\])*') |
        (?P<HEX>0[xX][0-9a-fA-F]+[uUlL]*) |
        (?P<INT>[0-9]+[uUlL]*) |
        (?P<OP><<|>>|<=|>=|==|!=|&&|\|\||::|[+\-*/%&|^!<>()\[\],.]) |
        (?P<ID>[A-Za-z_][A-Za-z0-9_]*)
    )
    """,
    re.VERBOSE,
)


def _decode_c_char(lit: str) -> int:
    inner = lit[1:-1]
    if inner == r"\0" or inner == r"\x00":
        return 0
    if inner.startswith("\\") and len(inner) == 2:
        esc = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}
        return ord(esc.get(inner[1], inner[1]))
    return ord(inner[0])


def _decode_c_str(lit: str) -> str:
    return lit[1:-1].replace(r"\0", "\0").replace(r"\n", "\n").replace(r"\t", "\t")


class _CExprParser:
    """Safe recursive-descent evaluator for C++ guard/routing expressions."""

    def __init__(self, expr: str, env: Dict[str, object]) -> None:
        self.tokens: List[Tuple[str, str]] = []
        pos = 0
        n = len(expr)
        while pos < n:
            if expr[pos].isspace():
                pos += 1
                continue
            m = _EXPR_TOK_RE.match(expr, pos)
            if not m:
                raise ValueError(f"Unsupported token at {expr[pos:pos+24]!r} in {expr!r}")
            kind = m.lastgroup
            assert kind is not None
            self.tokens.append((kind, m.group(kind)))
            pos = m.end()
        self.pos = 0
        self.env = env

    def _peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _eat(self, expected: Optional[str] = None) -> Tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if expected is not None and tok[1] != expected:
            raise ValueError(f"Expected {expected!r}, got {tok[1]!r}")
        self.pos += 1
        return tok

    def parse(self) -> object:
        val = self._parse_or()
        if self._peek() is not None:
            raise ValueError(f"Trailing tokens: {self.tokens[self.pos:]}")
        return val

    def _parse_or(self) -> object:
        lhs = self._parse_and()
        while self._peek() == ("OP", "||"):
            self._eat("||")
            if bool(lhs):
                saved = self.env
                self.env = dict(saved)
                self.env["__short_circuit__"] = True
                try:
                    self._parse_and()
                finally:
                    self.env = saved
                lhs = True
            else:
                rhs = self._parse_and()
                lhs = bool(rhs)
        return lhs

    def _parse_and(self) -> object:
        lhs = self._parse_bitor()
        while self._peek() == ("OP", "&&"):
            self._eat("&&")
            # Short-circuit so `v && v[0] == '1'` never dereferences None
            if not bool(lhs):
                # Consume rhs syntactically without faulting on None indexing
                saved = self.env
                self.env = dict(saved)
                self.env["__short_circuit__"] = True
                try:
                    self._parse_bitor()
                finally:
                    self.env = saved
                lhs = False
            else:
                rhs = self._parse_bitor()
                lhs = bool(rhs)
        return lhs

    def _parse_bitor(self) -> object:
        lhs = self._parse_bitxor()
        while self._peek() == ("OP", "|"):
            self._eat("|")
            rhs = self._parse_bitxor()
            lhs = int(lhs) | int(rhs)
        return lhs

    def _parse_bitxor(self) -> object:
        lhs = self._parse_bitand()
        while self._peek() == ("OP", "^"):
            self._eat("^")
            rhs = self._parse_bitand()
            lhs = int(lhs) ^ int(rhs)
        return lhs

    def _parse_bitand(self) -> object:
        lhs = self._parse_eq()
        while self._peek() == ("OP", "&"):
            self._eat("&")
            rhs = self._parse_eq()
            lhs = int(lhs) & int(rhs)
        return lhs

    def _parse_eq(self) -> object:
        lhs = self._parse_rel()
        while self._peek() in (("OP", "=="), ("OP", "!=")):
            op = self._eat()[1]
            rhs = self._parse_rel()
            lhs = (lhs == rhs) if op == "==" else (lhs != rhs)
        return lhs

    def _parse_rel(self) -> object:
        lhs = self._parse_shift()
        while self._peek() in (("OP", "<"), ("OP", "<="), ("OP", ">"), ("OP", ">=")):
            op = self._eat()[1]
            rhs = self._parse_shift()
            if self.env.get("__short_circuit__"):
                lhs = False
                continue
            if op == "<":
                lhs = lhs < rhs
            elif op == "<=":
                lhs = lhs <= rhs
            elif op == ">":
                lhs = lhs > rhs
            else:
                lhs = lhs >= rhs
        return lhs

    def _parse_shift(self) -> object:
        lhs = self._parse_add()
        while self._peek() in (("OP", "<<"), ("OP", ">>")):
            op = self._eat()[1]
            rhs = self._parse_add()
            lhs = (int(lhs) << int(rhs)) if op == "<<" else (int(lhs) >> int(rhs))
        return lhs

    def _parse_add(self) -> object:
        lhs = self._parse_mul()
        while self._peek() in (("OP", "+"), ("OP", "-")):
            op = self._eat()[1]
            rhs = self._parse_mul()
            lhs = (int(lhs) + int(rhs)) if op == "+" else (int(lhs) - int(rhs))
        return lhs

    def _parse_mul(self) -> object:
        lhs = self._parse_unary()
        while self._peek() in (("OP", "*"), ("OP", "/"), ("OP", "%")):
            op = self._eat()[1]
            rhs = self._parse_unary()
            if op == "*":
                lhs = int(lhs) * int(rhs)
            elif op == "/":
                lhs = int(int(lhs) / int(rhs))
            else:
                lhs = int(lhs) % int(rhs)
        return lhs

    def _parse_unary(self) -> object:
        tok = self._peek()
        if tok == ("OP", "!"):
            self._eat("!")
            return not bool(self._parse_unary())
        if tok == ("OP", "-"):
            self._eat("-")
            return -int(self._parse_unary())
        if tok == ("OP", "+"):
            self._eat("+")
            return +int(self._parse_unary())
        if tok == ("OP", "*"):
            self._eat("*")
            target = self._parse_unary()
            if self.env.get("__short_circuit__"):
                return 0
            if isinstance(target, str):
                return ord(target[0]) if len(target) > 0 else 0
            return target
        return self._parse_postfix()

    def _parse_postfix(self) -> object:
        val = self._parse_primary()
        while True:
            tok = self._peek()
            if tok == ("OP", "["):
                self._eat("[")
                idx = int(self._parse_or())
                self._eat("]")
                if self.env.get("__short_circuit__"):
                    val = 0
                elif isinstance(val, str):
                    val = ord(val[idx]) if 0 <= idx < len(val) else 0
                else:
                    raise ValueError(f"Cannot index non-string {val!r}")
            elif tok == ("OP", "("):
                # Function call on resolved callable or helper name
                self._eat("(")
                args: List[object] = []
                if self._peek() != ("OP", ")"):
                    args.append(self._parse_or())
                    while self._peek() == ("OP", ","):
                        self._eat(",")
                        args.append(self._parse_or())
                self._eat(")")
                if self.env.get("__short_circuit__"):
                    val = 0
                elif callable(val):
                    val = val(*args)
                elif len(args) == 0:
                    # Zero-arg getter function already bound as scalar in env
                    pass
                else:
                    raise ValueError(f"Unsupported call {val!r}({args!r})")
            else:
                break
        return val

    def _parse_primary(self) -> object:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected EOF in primary")
        kind, text = tok
        if kind == "INT":
            self._eat()
            return int(text.rstrip("uUlL"), 10)
        if kind == "HEX":
            self._eat()
            return int(text.rstrip("uUlL"), 16)
        if kind == "CHR":
            self._eat()
            return _decode_c_char(text)
        if kind == "STR":
            self._eat()
            return _decode_c_str(text)
        if tok == ("OP", "("):
            self._eat("(")
            val = self._parse_or()
            self._eat(")")
            return val
        if kind == "ID":
            ident = self._eat()[1]
            # Handle qualified names like std::strcmp, std::string_view
            while self._peek() == ("OP", "::"):
                self._eat("::")
                ident = f"{ident}::{self._eat()[1]}"
            if ident in ("nullptr", "NULL"):
                return None
            if ident == "true":
                return True
            if ident == "false":
                return False
            if ident in ("int", "int64_t", "long", "size_t", "unsigned"):
                # Function-style cast: int(expr)
                return lambda x: int(x)
            if ident in ("strcmp", "std::strcmp"):
                def _c_strcmp(a: object, b: object) -> int:
                    sa = "" if a is None else str(a)
                    sb = "" if b is None else str(b)
                    return 0 if sa == sb else (-1 if sa < sb else 1)
                return _c_strcmp
            if ident in ("string_view", "std::string_view"):
                return lambda x: "" if x is None else str(x)
            if ident in self.env:
                return self.env[ident]
            # Bare suffix match for qualified helpers
            bare = ident.split("::")[-1]
            if bare in self.env:
                return self.env[bare]
            if self.env.get("__short_circuit__"):
                return 0
            raise KeyError(f"Unknown identifier {ident!r} in expression")
        raise ValueError(f"Unexpected token {tok!r}")


def eval_c_expr(expr: str, env: Dict[str, object]) -> object:
    return _CExprParser(expr, env).parse()


# =============================================================================
# Part 2: C std::strtol / atoi & KV2 Mode / Launch Gate Symbolic Executors
# =============================================================================

def _c_strtol(s: str, base: int) -> Tuple[int, bool, str]:
    """Exact C99/C++11 std::strtol(v, &end, base) semantics.

    Returns (parsed_value, end_eq_v, char_at_end).
    """
    n = len(s)
    i = 0
    while i < n and s[i] in " \t\n\r\f\v":
        i += 1
    sign = 1
    if i < n and s[i] in "+-":
        if s[i] == "-":
            sign = -1
        i += 1
    actual_base = base
    if actual_base == 0:
        if i + 1 < n and s[i] == "0" and s[i + 1] in ("x", "X"):
            actual_base = 16
            i += 2
        elif i < n and s[i] == "0":
            actual_base = 8
        else:
            actual_base = 10
    elif actual_base == 16 and i + 1 < n and s[i] == "0" and s[i + 1] in ("x", "X"):
        i += 2

    digits_start = i
    acc = 0
    while i < n:
        c = s[i]
        if "0" <= c <= "9":
            d = ord(c) - ord("0")
        elif "a" <= c <= "z":
            d = ord(c) - ord("a") + 10
        elif "A" <= c <= "Z":
            d = ord(c) - ord("A") + 10
        else:
            break
        if d >= actual_base:
            break
        acc = acc * actual_base + d
        i += 1

    if i == digits_start:
        # No valid digits converted: strtol sets end = v, returns 0
        return 0, True, (s[0] if s else "\0")
    end_ch = s[i] if i < n else "\0"
    return sign * acc, False, end_ch


def _c_atoi(s: str) -> int:
    val, _, _ = _c_strtol(s, 10)
    return val


def simulate_m4_min_parser(body: str, env_val: Optional[str]) -> int:
    """Symbolically execute a C++ getenv -> strtol/atoi -> guard -> clamp parser."""
    body = unwrap_cached_lambda_body(body)

    # 1. Identify env pointer variable name: `const char* <v> = std::getenv(...)`
    m_env = re.search(r"const\s+char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(", body)
    if not m_env:
        raise AssertionError("Parser body missing getenv() assignment")
    v_var = m_env.group(1)

    # 2. Identify unset/empty early return before strtol/atoi
    m_parse = re.search(
        r"(?:const\s+)?(?:long(?:\s+long)?|int64_t|int)\s+(\w+)\s*=\s*(?:std::)?(strtoll?|atoi)\s*\(([^)]*)\)\s*;",
        body,
    )
    if not m_parse:
        raise AssertionError("Parser body missing strtol/strtoll/atoi call")
    p_var = m_parse.group(1)
    parse_fn = m_parse.group(2)
    parse_args = [a.strip() for a in m_parse.group(3).split(",")]

    pre_parse = body[m_env.end():m_parse.start()]
    for m_if in re.finditer(r"\bif\s*\(", pre_parse):
        p_open = pre_parse.find("(", m_if.start())
        p_close = find_matching_delim(pre_parse, p_open, "(", ")")
        cond_expr = pre_parse[p_open + 1:p_close]
        rest = pre_parse[p_close + 1:].lstrip()
        m_ret = re.match(r"(?:\{\s*)?return\s+(-?\d+)\s*;", rest)
        if m_ret:
            cond_env: Dict[str, object] = {v_var: env_val}
            if bool(eval_c_expr(cond_expr, cond_env)):
                return int(m_ret.group(1))

    if env_val is None:
        raise AssertionError("Parser did not guard nullptr env_val before conversion")

    # 3. Execute strtol / strtoll / atoi faithfully
    end_var = "end"
    end_eq_v = False
    end_ch = "\0"
    if parse_fn == "atoi":
        parsed = _c_atoi(env_val)
    else:
        if len(parse_args) < 3:
            raise AssertionError(f"{parse_fn} requires 3 arguments, got {parse_args}")
        end_arg = parse_args[1].lstrip("&").strip()
        end_var = end_arg
        base = int(parse_args[2], 0)
        parsed, end_eq_v, end_ch = _c_strtol(env_val, base)

    # 4. Execute post-parse guards and clamps in source order
    post_parse = body[m_parse.end():]
    pos = 0
    n = len(post_parse)
    while pos < n:
        m_stmt = re.search(
            r"\bif\s*\(|\breturn\b|\b" + re.escape(p_var) + r"\s*=\s*(?:std::)?(?:clamp|max|min)(?:\s*<[^>]+>)?\s*\(",
            post_parse[pos:],
        )
        if not m_stmt:
            break
        stmt_start = pos + m_stmt.start()
        kw = m_stmt.group(0).lstrip()

        if kw.startswith("if"):
            p_open = post_parse.find("(", stmt_start)
            p_close = find_matching_delim(post_parse, p_open, "(", ")")
            cond_expr = post_parse[p_open + 1:p_close]
            after_cond = post_parse[p_close + 1:].lstrip()
            after_offset = (p_close + 1) + (len(post_parse[p_close + 1:]) - len(after_cond))

            # Build evaluation environment with exact pointer comparison semantics
            v_sentinel = object()
            end_sentinel = v_sentinel if end_eq_v else object()
            # Provide custom dereference via `*end` substitution -> ord(end_ch)
            rewritten = re.sub(rf"\*\s*{re.escape(end_var)}\b", str(ord(end_ch)), cond_expr)
            cond_env = {
                v_var: v_sentinel,
                end_var: end_sentinel,
                p_var: parsed,
                "errno": 0,
                "ERANGE": 34,
            }
            cond_val = bool(eval_c_expr(rewritten, cond_env))

            # Extract then-branch (single statement or { ... })
            if after_cond.startswith("{"):
                b_close = find_matching_delim(post_parse, after_offset, "{", "}")
                then_body = post_parse[after_offset + 1:b_close].strip()
                pos = b_close + 1
            else:
                semi = post_parse.find(";", after_offset)
                if semi < 0:
                    raise AssertionError(f"Unterminated if-statement: {after_cond[:60]!r}")
                then_body = post_parse[after_offset:semi + 1].strip()
                pos = semi + 1

            if cond_val:
                m_ret = re.match(r"return\s+(-?\d+)\s*;", then_body)
                if m_ret:
                    return int(m_ret.group(1))
                m_asgn = re.match(rf"{re.escape(p_var)}\s*=\s*(-?\d+)\s*;", then_body)
                if m_asgn:
                    parsed = int(m_asgn.group(1))
                    continue
                raise AssertionError(f"Unsupported if-body in parser: {then_body!r}")
            continue

        if kw.startswith("return"):
            semi = post_parse.find(";", stmt_start)
            ret_expr = post_parse[stmt_start + len("return"):semi].strip()
            # Handle `static_cast<int>(parsed)`, `int(parsed)`, ternary, or constant
            ret_expr = re.sub(r"static_cast\s*<\s*int\s*>\s*\(([^)]+)\)", r"(\1)", ret_expr)
            ret_expr = re.sub(r"\(\s*int\s*\)", "", ret_expr)
            if ret_expr == p_var or ret_expr == f"({p_var})":
                return int(parsed)
            return int(eval_c_expr(ret_expr, {p_var: parsed}))

        # Handle `parsed = std::clamp<long>(parsed, 64, 131072);` or std::max/std::min
        semi = post_parse.find(";", stmt_start)
        assign_stmt = post_parse[stmt_start:semi]
        m_cl = re.search(r"clamp(?:<[^>]+>)?\s*\(\s*\w+\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", assign_stmt)
        if m_cl:
            lo, hi = int(m_cl.group(1)), int(m_cl.group(2))
            parsed = max(lo, min(hi, parsed))
        else:
            m_mx = re.search(r"max(?:<[^>]+>)?\s*\(\s*\w+\s*,\s*(-?\d+)\s*\)", assign_stmt)
            m_mn = re.search(r"min(?:<[^>]+>)?\s*\(\s*\w+\s*,\s*(-?\d+)\s*\)", assign_stmt)
            if m_mx:
                parsed = max(parsed, int(m_mx.group(1)))
            elif m_mn:
                parsed = min(parsed, int(m_mn.group(1)))
        pos = semi + 1

    raise AssertionError("Parser fell off end without returning")


def simulate_kv2_mode_parser(body: str, env_val: Optional[str]) -> int:
    """Symbolically execute ov_musa_qsa_shared_kv2_mode() for any env_val."""
    body = unwrap_cached_lambda_body(body)
    m_env = re.search(
        r'const\s+char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(\s*"HERD_MUSA_QSA_SHARED_KV2"\s*\)\s*;',
        body,
    )
    if not m_env:
        raise AssertionError('ov_musa_qsa_shared_kv2_mode missing getenv("HERD_MUSA_QSA_SHARED_KV2")')
    v_var = m_env.group(1)
    rest = body[m_env.end():]

    pos = 0
    n = len(rest)
    while pos < n:
        m_stmt = re.search(r"\bif\s*\(|\breturn\b", rest[pos:])
        if not m_stmt:
            break
        stmt_start = pos + m_stmt.start()
        if m_stmt.group(0).startswith("if"):
            p_open = rest.find("(", stmt_start)
            p_close = find_matching_delim(rest, p_open, "(", ")")
            cond_expr = rest[p_open + 1:p_close]
            after = rest[p_close + 1:].lstrip()
            after_off = (p_close + 1) + (len(rest[p_close + 1:]) - len(after))
            if after.startswith("{"):
                b_close = find_matching_delim(rest, after_off, "{", "}")
                then_body = rest[after_off + 1:b_close].strip()
                pos = b_close + 1
            else:
                semi = rest.find(";", after_off)
                then_body = rest[after_off:semi + 1].strip()
                pos = semi + 1
            if bool(eval_c_expr(cond_expr, {v_var: env_val})):
                m_ret = re.match(r"return\s+(-?\d+)\s*;", then_body)
                if not m_ret:
                    raise AssertionError(f"Unsupported KV2 if-return: {then_body!r}")
                return int(m_ret.group(1))
        else:
            semi = rest.find(";", stmt_start)
            ret_expr = rest[stmt_start + len("return"):semi].strip()
            return int(eval_c_expr(ret_expr, {v_var: env_val}))
    raise AssertionError("ov_musa_qsa_shared_kv2_mode fell off end without returning")


def simulate_kv2_launch_gate(
    fn_body: str,
    mode: int,
    kv_heads: int,
    tokens: int,
    skinny_splits: int,
    qr_smem: bool,
) -> bool:
    """Symbolically execute ov_try_launch_saw4_window2_hot() admission guards."""
    env: Dict[str, object] = {
        "mode": mode,
        "ov_musa_qsa_shared_kv2_mode": lambda: mode,
        "kv_heads": kv_heads,
        "tokens": tokens,
        "skinny_splits": skinny_splits,
        "qr_smem": qr_smem,
    }
    # Walk statements before kernel launch (`<<<`)
    launch_idx = fn_body.find("<<<")
    if launch_idx < 0:
        raise AssertionError("ov_try_launch_saw4_window2_hot missing kernel launch <<<")
    # Keep whole braces: the first launch can be inside the DP4A vs FP32
    # selection. Only rejection guards determine admission.
    guard_region = fn_body

    pos = 0
    while pos < launch_idx:
        m = re.search(
            r"\bif\s*\(|\b(?:const\s+)?int\s+(\w+)\s*=\s*([^;]+);",
            guard_region[pos:launch_idx],
        )
        if not m:
            break
        start = pos + m.start()
        if m.group(0).startswith("if"):
            p_open = guard_region.find("(", start)
            p_close = find_matching_delim(guard_region, p_open, "(", ")")
            cond_expr = guard_region[p_open + 1:p_close]
            after = guard_region[p_close + 1:].lstrip()
            after_off = (p_close + 1) + (len(guard_region[p_close + 1:]) - len(after))
            if after.startswith("{"):
                b_close = find_matching_delim(guard_region, after_off, "{", "}")
                then_body = guard_region[after_off + 1:b_close].strip()
                pos = b_close + 1
            else:
                semi = guard_region.find(";", after_off)
                then_body = guard_region[after_off:semi + 1].strip()
                pos = semi + 1
            if re.search(r"\breturn\s+false\s*;", then_body):
                if bool(eval_c_expr(cond_expr, env)):
                    return False
        else:
            var_name = m.group(1)
            rhs = m.group(2).strip()
            env[var_name] = int(eval_c_expr(rhs, env))
            pos = start + len(m.group(0))
    return True


# =============================================================================
# Part 3: Authoritative Specification Tables (Constrained Combinatorial Testing)
# =============================================================================

# V2: 18 adversarial inputs covering all boundary, clamp, sign, junk & atoi traps.
M4_MIN_ENV_CASES: Tuple[Tuple[Optional[str], int, str], ...] = (
    (None,     4096,   "unset_default"),
    ("",       4096,   "empty_default"),
    ("4096",   4096,   "exact_default"),
    ("2048",   2048,   "explicit_lower_2048"),
    ("32768",  32768,  "explicit_higher_32768"),
    ("64",     64,     "exact_lo_clamp_boundary"),
    ("131072", 131072, "exact_hi_clamp_boundary"),
    ("1",      64,     "positive_min_clamps_to_64"),
    ("63",     64,     "below_lo_clamps_to_64"),
    ("131073", 131072, "above_hi_clamps_to_131072"),
    ("999999", 131072, "huge_clamps_to_131072"),
    ("0",      4096,   "zero_must_not_clamp_to_64"),
    ("-1",     4096,   "negative_must_fallback_4096"),
    ("abc",    4096,   "non_numeric_fallback_4096"),
    ("4096x",  4096,   "trailing_alpha_rejected"),
    ("2048 ",  4096,   "trailing_space_kills_atoi"),
    ("0x1000", 4096,   "hex_prefix_rejected_base10"),
    (" 4096",  4096,   "leading_space_strtol_4096"),
)

# V2: Combinatorial (m4_min, m2_min, n_pad) -> (expected_use_m4, expected_use_m2, witness)
M4_M2_ROUTING_CASES: Tuple[Tuple[int, int, int, bool, bool, str], ...] = (
    # Default configuration (m4_min=4096, m2_min=2048)
    (4096, 2048, 1024,  False, False, "def_n1024_below_both"),
    (4096, 2048, 2016,  False, False, "def_n2016_just_below_m2"),
    (4096, 2048, 2048,  False, True,  "def_n2048_hits_m2_not_m4"),
    (4096, 2048, 2064,  False, False, "def_n2064_16align_not_32align"),
    (4096, 2048, 4032,  False, True,  "def_n4032_64align_below_4096_m2"),
    (4096, 2048, 4064,  False, True,  "def_n4064_32align_below_4096_m2"),
    (4096, 2048, 4096,  True,  False, "def_n4096_hits_m4_mutex"),
    (4096, 2048, 4128,  False, True,  "def_n4128_32align_not_64align_falls_to_m2"),
    (4096, 2048, 8192,  True,  False, "def_n8192_hits_m4"),
    (4096, 2048, 12288, True,  False, "def_n12288_hits_m4"),
    # Explicit env override: m4_min=2048
    (2048, 2048, 2048,  True,  False, "ovr2048_n2048_promotes_to_m4"),
    (2048, 2048, 2080,  False, True,  "ovr2048_n2080_32align_stays_m2"),
    # Explicit env override: m4_min=32768 (disables m4 on typical hidden dims)
    (32768, 2048, 4096,  False, True,  "ovr32768_n4096_demotes_to_m2"),
    (32768, 2048, 32768, True,  False, "ovr32768_n32768_hits_m4"),
)

# V3: 14 adversarial env inputs for HERD_MUSA_QSA_SHARED_KV2
KV2_ENV_CASES: Tuple[Tuple[Optional[str], int, str], ...] = (
    (None,   0, "unset_off"),
    ("",     0, "empty_off"),
    ("0",    0, "explicit_zero"),
    ("3",    0, "out_of_range_3"),
    ("-1",   0, "negative_1"),
    ("01",   0, "leading_zero_01"),
    ("10",   0, "prefix_10_must_not_match_1"),
    ("20",   0, "prefix_20_must_not_match_2"),
    ("1x",   0, "trailing_junk_1x"),
    ("2x",   0, "trailing_junk_2x"),
    ("true", 0, "word_true_rejected"),
    (" 1",   0, "leading_space_rejected"),
    ("1",    1, "exact_optin_1_cf04_gated"),
    ("2",    2, "exact_optin_2_forced"),
)

# V3: Combinatorial (mode, kv_heads, tokens, skinny_splits, qr_smem) -> expected_launch
KV2_LAUNCH_CASES: Tuple[Tuple[int, int, int, int, bool, bool, str], ...] = (
    # mode=0 (default OFF): must reject every shape including b2_288/b2_1280/g1_doc1024
    (0, 2, 2,  5, False, False, "m0_b2_288_off"),
    (0, 2, 2, 16, False, False, "m0_b2_1280_off"),
    (0, 2, 2, 16, False, False, "m0_g1_doc1024_off"),
    (0, 2, 4,  8, False, False, "m0_b4_288_off"),
    # mode=1 (opt-in CF-04 >= 32 CTA): rejects b2_288 (10 CTA), allows >= 32 CTA
    (1, 2, 2,  5, False, False, "m1_b2_288_cta10_rejected"),
    (1, 2, 2, 15, False, False, "m1_cta30_just_below_32_rejected"),
    (1, 2, 2, 16, False, True,  "m1_b2_1280_cta32_allowed"),
    (1, 2, 4,  7, False, False, "m1_b4_cta28_rejected"),
    (1, 2, 4,  8, False, True,  "m1_b4_cta32_allowed"),
    # mode=2 (force opt-in): allows b2_288 when even tokens>=2, splits>=2, !qr_smem
    (2, 2, 2,  5, False, True,  "m2_b2_288_forced_allowed"),
    (2, 2, 2,  2, False, True,  "m2_min_even_splits2_allowed"),
    # Hard invariants: qr_smem, odd tokens, tokens<2, splits<2 rejected in ALL modes
    (1, 2, 2, 16, True,  False, "m1_qr_smem_rejected"),
    (2, 2, 2, 16, True,  False, "m2_qr_smem_rejected"),
    (1, 2, 1, 16, False, False, "m1_odd_tok1_rejected"),
    (2, 2, 1, 16, False, False, "m2_odd_tok1_rejected"),
    (1, 2, 3, 16, False, False, "m1_odd_tok3_rejected"),
    (2, 2, 3, 16, False, False, "m2_odd_tok3_rejected"),
    (2, 2, 0, 16, False, False, "m2_tok0_rejected"),
    (1, 2, 2,  1, False, False, "m1_splits1_rejected"),
    (2, 2, 2,  1, False, False, "m2_splits1_rejected"),
)


# =============================================================================
# Part 4: Unified Wave M10-V Auditor (V1 + V2 + V3)
# =============================================================================

_NOINLINE_RE = re.compile(
    r"__noinline__|__attribute__\s*\(\s*\(\s*[^)]*\bnoinline\b|\[\[\s*[^]]*\bnoinline\b"
)
_ATOMIC_RE = re.compile(r"\batomic[A-Za-z0-9_]*\s*\(")


def _strip_role3_idx_block(kernel_body: str) -> str:
    """Precisely remove Role 3 IDX block (`if (has_idx && blk == ...) { ... }`) only."""
    pat = re.compile(r"\bif\s*\(\s*has_idx\s*&&\s*blk\s*==\s*(?:6|idx_block)\s*\)")
    out = kernel_body
    while True:
        m = pat.search(out)
        if not m:
            break
        brace_open = out.find("{", m.end())
        if brace_open < 0:
            break
        brace_close = find_matching_delim(out, brace_open, "{", "}")
        out = out[:m.start()] + " /* ROLE3_IDX_REMOVED */ " + out[brace_close + 1:]
    return out


def audit_v1_zero_lmem_rope(repack_src: str) -> List[str]:
    """Audit V1 contract on imma_repack.hip (returns list of tagged violation strings)."""
    errs: List[str] = []
    nc = strip_cpp_comments(repack_src)

    kernel = extract_function_by_name(nc, "imma_qsa_mixed_prep_rN_kernel")
    if kernel is None:
        return ["V1_KERNEL_MISSING: imma_qsa_mixed_prep_rN_kernel not found"]

    # 1. Forbid __noinline__ on kernel itself or any qsa_rope* declaration/definition
    if _NOINLINE_RE.search(kernel.header):
        errs.append("V1_NO_NOINLINE: imma_qsa_mixed_prep_rN_kernel carries noinline attribute")

    # Collect all qsa_rope* identifiers AND all device helpers invoked inside the kernel
    candidate_names = set(re.findall(r"\b(qsa_rope\w*)\b", nc))
    called_in_kernel = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", kernel.body))
    rope_related_names = candidate_names | {
        n for n in called_in_kernel if "rope" in n.lower()
    }

    # Check forward declarations and definitions of all rope-related symbols for noinline
    for sym in sorted(rope_related_names):
        for m in re.finditer(rf"\b{re.escape(sym)}\s*\(", nc):
            # Look back to previous statement boundary for attributes
            k = m.start() - 1
            while k >= 0 and nc[k] not in (";", "{", "}"):
                k -= 1
            prefix = nc[k + 1:m.start()]
            # Ignore callsites inside function bodies (e.g., `const float2 sc = sym(`)
            if "=" in prefix or "return" in prefix:
                continue
            if _NOINLINE_RE.search(prefix):
                errs.append(f"V1_NO_NOINLINE: forbidden noinline on QSA RoPE symbol `{sym}`")
                break

    # Also check any non-qsa-named device helper in the file containing both powf and sincosf
    # that is called by imma_qsa_mixed_prep_rN_kernel
    valid_helpers: List[CppFunction] = []
    inspected_helpers: List[CppFunction] = []
    for sym in sorted(rope_related_names | called_in_kernel):
        if sym in ("imma_qsa_mixed_prep_rN_kernel", "sincosf", "powf", "sqrtf", "fabsf", "fmaxf"):
            continue
        fn = extract_function_by_name(nc, sym)
        if fn is None:
            continue
        is_rope_candidate = (
            "rope" in sym.lower()
            or ("powf(" in fn.body and "sincosf(" in fn.body)
        )
        if not is_rope_candidate:
            continue
        inspected_helpers.append(fn)
        if _NOINLINE_RE.search(fn.header):
            errs.append(f"V1_NO_NOINLINE: RoPE helper `{sym}` has forbidden noinline attribute")
            continue
        has_device = bool(re.search(r"\b__device__\b", fn.header))
        has_forceinline = bool(re.search(r"\b__forceinline__\b", fn.header))
        # Return type must be by-value float2 (no float2& or float2*)
        ret_ok = bool(re.search(r"\bfloat2\b\s*$", fn.header))
        no_addr_escape = ("&" not in fn.params) and ("*" not in fn.params)
        has_math = bool(re.search(r"\bpowf\s*\(", fn.body) and re.search(r"\bsincosf\s*\(", fn.body))
        no_sync = "__syncthreads" not in fn.body
        no_atom = _ATOMIC_RE.search(fn.body) is None
        called_by_qk = sym in called_in_kernel

        if not has_device or not has_forceinline:
            errs.append(
                f"V1_FORCEINLINE_FLOAT2_HELPER: `{sym}` must be `__device__ __forceinline__`"
            )
        if not ret_ok:
            errs.append(
                f"V1_FORCEINLINE_FLOAT2_HELPER: `{sym}` must return `float2` by value (header={fn.header!r})"
            )
        if not no_addr_escape:
            errs.append(
                f"V1_FORCEINLINE_FLOAT2_HELPER: `{sym}` params must not contain `&` or `*` (LMEM escape): ({fn.params})"
            )
        if not has_math:
            errs.append(
                f"V1_FORCEINLINE_FLOAT2_HELPER: `{sym}` must compute powf + sincosf"
            )
        if not no_sync:
            errs.append(
                f"V1_FORCEINLINE_FLOAT2_HELPER: `{sym}` must contain 0 __syncthreads()"
            )
        if not no_atom:
            errs.append(
                f"V1_FORCEINLINE_FLOAT2_HELPER: `{sym}` must contain 0 atomics"
            )
        if (
            has_device
            and has_forceinline
            and ret_ok
            and no_addr_escape
            and has_math
            and no_sync
            and no_atom
            and called_by_qk
        ):
            valid_helpers.append(fn)

    if not valid_helpers:
        if not inspected_helpers:
            errs.append(
                "V1_FORCEINLINE_FLOAT2_HELPER: no __device__ __forceinline__ float2 RoPE helper found"
            )
        else:
            errs.append(
                "V1_FORCEINLINE_FLOAT2_HELPER: no RoPE helper satisfies all forceinline/float2/no-escape/called invariants"
            )

    # 2. Kernel structural invariants
    # Single input-quantization loop: imma_block_max_256_{shfl|smem} & imma_block_sum_u_256_{shfl|smem}
    # each appear exactly once inside a `for (int ri = 0; ri < R; ++ri)` loop.
    quant_loops = 0
    for m_for in re.finditer(r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*R\s*;\s*\+\+ri\s*\)\s*\{", kernel.body):
        b_open = kernel.body.find("{", m_for.start())
        b_close = find_matching_delim(kernel.body, b_open, "{", "}")
        loop_body = kernel.body[b_open + 1:b_close]
        if re.search(r"\bimma_block_max_256_(?:shfl|smem)\s*\(", loop_body) and re.search(r"\bimma_block_sum_u_256_(?:shfl|smem)\s*\(", loop_body):
            quant_loops += 1
    max_cnt = len(re.findall(r"\bimma_block_max_256_(?:shfl|smem)\s*\(", kernel.body))
    sum_cnt = len(re.findall(r"\bimma_block_sum_u_256_(?:shfl|smem)\s*\(", kernel.body))
    if quant_loops != 1 or max_cnt != 1 or sum_cnt != 1:
        errs.append(
            f"V1_SINGLE_QUANT_LOOP: expected 1 fused quant for(ri<R) loop "
            f"(loops={quant_loops}, max_calls={max_cnt}, sum_calls={sum_cnt})"
        )

    # Single merged Q/K WHT (`kQsaSign1[lane]` appears exactly once)
    wht_cnt = len(re.findall(r"\bkQsaSign1\s*\[\s*lane\s*\]", kernel.body))
    if wht_cnt != 1:
        errs.append(
            f"V1_MERGED_QK_WHT: expected kQsaSign1[lane] exactly once in merged Q/K WHT, found {wht_cnt}"
        )

    # Zero atomics in kernel
    if _ATOMIC_RE.search(kernel.body):
        errs.append("V1_ZERO_ATOMICS: imma_qsa_mixed_prep_rN_kernel contains forbidden atomic")

    # Zero raw sincosf( in Q/K paths (excluding Role 3 IDX block)
    non_idx_body = _strip_role3_idx_block(kernel.body)
    raw_sincos = len(re.findall(r"\bsincosf\s*\(", non_idx_body))
    if raw_sincos != 0:
        errs.append(
            f"V1_RAW_SINCOSF_IN_QK: expected 0 raw sincosf( in Q/K paths (outside Role 3 IDX), found {raw_sincos}"
        )

    # Ensure at least one valid forceinline helper is actually invoked in Q/K path
    # AND verify sin/cos .x/.y return packing matches the rotation callsite!
    if valid_helpers:
        called_helpers = [
            h for h in valid_helpers
            if re.search(rf"\b{re.escape(h.name)}\s*\(", non_idx_body)
        ]
        if not called_helpers:
            errs.append(
                "V1_FORCEINLINE_FLOAT2_HELPER: valid RoPE helper is not called in Q/K path"
            )
        else:
            h = called_helpers[0]
            m_sc = re.search(
                r"\bsincosf\s*\([^,]+,\s*&\s*(\w+)\s*,\s*&\s*(\w+)\s*\)", h.body
            )
            m_ret = re.search(
                r"\breturn\s+(?:make_float2\s*\(|float2\s*\{)\s*(\w+)\s*,\s*(\w+)\s*(?:\)|\})\s*;",
                h.body,
            )
            if m_sc and m_ret:
                s_var, c_var = m_sc.group(1), m_sc.group(2)
                r_x, r_y = m_ret.group(1), m_ret.group(2)
                if (r_x, r_y) == (s_var, c_var):
                    sin_f, cos_f = "x", "y"
                elif (r_x, r_y) == (c_var, s_var):
                    sin_f, cos_f = "y", "x"
                else:
                    errs.append(
                        f"V1_ROPE_SC_XY_CONVENTION: helper `{h.name}` returns ({r_x}, {r_y}) not matching sincosf(&{s_var}, &{c_var})"
                    )
                    sin_f = cos_f = ""
                if sin_f:
                    m_call = re.search(
                        rf"\b(?:const\s+)?float2\s+(\w+)\s*=\s*{re.escape(h.name)}\s*\(",
                        non_idx_body,
                    )
                    if m_call:
                        sc_v = re.escape(m_call.group(1))
                        rot_re = re.compile(
                            rf"x0\s*\*\s*{sc_v}\.{cos_f}\s*-\s*x1\s*\*\s*{sc_v}\.{sin_f}"
                            rf".*?"
                            rf"x0\s*\*\s*{sc_v}\.{sin_f}\s*\+\s*x1\s*\*\s*{sc_v}\.{cos_f}",
                            re.DOTALL,
                        )
                        if not rot_re.search(non_idx_body[m_call.end():]):
                            errs.append(
                                f"V1_ROPE_SC_XY_CONVENTION: Q/K rotation does not match `{h.name}` return layout (sin=.{sin_f}, cos=.{cos_f})"
                            )

    return errs


def _extract_routing_exprs(fn_body: str, label: str) -> Tuple[Optional[str], Optional[str], List[str]]:
    errs: List[str] = []
    m4 = re.search(r"\bconst\s+bool\s+use_m4\s*=\s*([^;]+);", fn_body)
    m2 = re.search(r"\bconst\s+bool\s+use_m2\s*=\s*([^;]+);", fn_body)
    if not m4:
        errs.append(f"V2_ROUTING_{label}: missing `const bool use_m4 = ...;`")
    if not m2:
        errs.append(f"V2_ROUTING_{label}: missing `const bool use_m2 = ...;`")
    return (m4.group(1).strip() if m4 else None, m2.group(1).strip() if m2 else None, errs)


def audit_v2_dry_m4_min_4096(u4_src: str, repack_src: str) -> List[str]:
    """Audit V2 DRY default 4096 & (use_m4, use_m2) routing on U4 and U8."""
    errs: List[str] = []
    u4_nc = strip_cpp_comments(u4_src)
    u8_nc = strip_cpp_comments(repack_src)

    # 1. Extract U4 & U8 m4_min / m2_min parsers
    u4_m4_fn = extract_function_by_name(u4_nc, "imma_musa_u4_direct_m4_min")
    u4_m2_fn = extract_function_by_name(u4_nc, "imma_musa_u4_direct_m2_min")
    if u4_m4_fn is None:
        errs.append("V2_U4_M4_MIN_ENV: imma_musa_u4_direct_m4_min() not found")
    elif '"HERD_MUSA_U4_DIRECT_M4_MIN"' not in u4_m4_fn.body:
        errs.append("V2_U4_M4_MIN_ENV: imma_musa_u4_direct_m4_min() does not read HERD_MUSA_U4_DIRECT_M4_MIN")
    if u4_m2_fn is None:
        errs.append("V2_U4_M2_MIN_ENV: imma_musa_u4_direct_m2_min() not found")

    u8_m4_body = extract_u8_m4_or_m2_parser_body(u8_nc, "HERD_MUSA_U4_DIRECT_M4_MIN", "u8_m4_min")
    u8_m2_body = extract_u8_m4_or_m2_parser_body(u8_nc, "HERD_MUSA_DENSE_M2_MIN_N", "u8_m2_min")
    if u8_m4_body is None:
        errs.append("V2_U8_M4_MIN_ENV: U8 HERD_MUSA_U4_DIRECT_M4_MIN parser (u8_m4_min) not found")
    if u8_m2_body is None:
        errs.append("V2_U8_M2_MIN_ENV: U8 HERD_MUSA_DENSE_M2_MIN_N parser (u8_m2_min) not found")

    # 2. Symbolically execute all 18 adversarial inputs on both U4 and U8
    if u4_m4_fn is not None and u8_m4_body is not None:
        for env_val, expected, witness in M4_MIN_ENV_CASES:
            try:
                u4_got = simulate_m4_min_parser(u4_m4_fn.body, env_val)
            except Exception as exc:
                errs.append(f"V2_U4_M4_MIN_ENV[{witness}]: eval error ({exc})")
                u4_got = None
            try:
                u8_got = simulate_m4_min_parser(u8_m4_body, env_val)
            except Exception as exc:
                errs.append(f"V2_U8_M4_MIN_ENV[{witness}]: eval error ({exc})")
                u8_got = None
            if u4_got is not None and u4_got != expected:
                errs.append(
                    f"V2_U4_M4_MIN_ENV[{witness}]: env={env_val!r} got {u4_got}, expected {expected}"
                )
            if u8_got is not None and u8_got != expected:
                errs.append(
                    f"V2_U8_M4_MIN_ENV[{witness}]: env={env_val!r} got {u8_got}, expected {expected}"
                )
            if u4_got is not None and u8_got is not None and u4_got != u8_got:
                errs.append(
                    f"V2_DRY_U4_U8_MISMATCH[{witness}]: env={env_val!r} U4={u4_got} != U8={u8_got}"
                )

    # Verify m2_min remains 2048 default on both sides
    if u4_m2_fn is not None:
        u4_m2_def = simulate_m4_min_parser(u4_m2_fn.body, None)
        if u4_m2_def != 2048:
            errs.append(f"V2_U4_M2_MIN_ENV: unset default got {u4_m2_def}, expected 2048")
    if u8_m2_body is not None:
        u8_m2_def = simulate_m4_min_parser(u8_m2_body, None)
        if u8_m2_def != 2048:
            errs.append(f"V2_U8_M2_MIN_ENV: unset default got {u8_m2_def}, expected 2048")

    # 3. Combinatorial routing audit for (use_m4, use_m2) on U4 & U8
    u4_dispatch = extract_function_by_name(u4_nc, "imma_u4_dense_decode_prequant")
    u8_dispatch = extract_function_by_name(u8_nc, "imma_u8_decode_prequant")
    if u4_dispatch is None:
        errs.append("V2_ROUTING_U4: imma_u4_dense_decode_prequant() not found")
    if u8_dispatch is None:
        errs.append("V2_ROUTING_U8: imma_u8_decode_prequant() not found")

    if u4_dispatch is not None and u8_dispatch is not None:
        u4_e4, u4_e2, e_u4 = _extract_routing_exprs(u4_dispatch.body, "U4")
        u8_e4, u8_e2, e_u8 = _extract_routing_exprs(u8_dispatch.body, "U8")
        errs.extend(e_u4)
        errs.extend(e_u8)
        if u4_e4 and u4_e2 and u8_e4 and u8_e2:
            # Find any helper identifier name used inside U8 use_m4/use_m2 (supports Style A & B)
            u8_m4_syms = set(re.findall(r"\b(\w*m4_min\w*)\b", u8_e4))
            u8_m2_syms = set(re.findall(r"\b(\w*m2_min\w*)\b", u8_e2))
            for m4_min, m2_min, n_pad, exp_m4, exp_m2, witness in M4_M2_ROUTING_CASES:
                u4_env: Dict[str, object] = {
                    "n_pad": n_pad,
                    "imma_musa_u4_direct_m4_min": lambda v=m4_min: v,
                    "imma_musa_u4_direct_m2_min": lambda v=m2_min: v,
                }
                u4_m4 = bool(eval_c_expr(u4_e4, u4_env))
                u4_env["use_m4"] = u4_m4
                u4_m2 = bool(eval_c_expr(u4_e2, u4_env))

                u8_env: Dict[str, object] = {"n_pad": n_pad, "u8_m4_min": m4_min, "u8_m2_min": m2_min}
                for sym in u8_m4_syms:
                    u8_env[sym] = m4_min
                for sym in u8_m2_syms:
                    u8_env[sym] = m2_min
                u8_m4 = bool(eval_c_expr(u8_e4, u8_env))
                u8_env["use_m4"] = u8_m4
                u8_m2 = bool(eval_c_expr(u8_e2, u8_env))

                if (u4_m4, u4_m2) != (exp_m4, exp_m2):
                    errs.append(
                        f"V2_ROUTING_U4[{witness}]: (m4={m4_min}, m2={m2_min}, n_pad={n_pad}) "
                        f"got ({u4_m4}, {u4_m2}), expected ({exp_m4}, {exp_m2})"
                    )
                if (u8_m4, u8_m2) != (exp_m4, exp_m2):
                    errs.append(
                        f"V2_ROUTING_U8[{witness}]: (m4={m4_min}, m2={m2_min}, n_pad={n_pad}) "
                        f"got ({u8_m4}, {u8_m2}), expected ({exp_m4}, {exp_m2})"
                    )
                if (u4_m4, u4_m2) != (u8_m4, u8_m2):
                    errs.append(
                        f"V2_ROUTING_DRY_MISMATCH[{witness}]: U4=({u4_m4},{u4_m2}) != U8=({u8_m4},{u8_m2})"
                    )
                if u4_m4 and u4_m2:
                    errs.append(f"V2_ROUTING_U4[{witness}]: mutex violation use_m4 && use_m2")
                if u8_m4 and u8_m2:
                    errs.append(f"V2_ROUTING_U8[{witness}]: mutex violation use_m4 && use_m2")

    return errs


def audit_v3_kv2_default_off(attn_src: str) -> List[str]:
    """Audit V3 HERD_MUSA_QSA_SHARED_KV2 default OFF (0) and opt-in launch gate."""
    errs: List[str] = []
    nc = strip_cpp_comments(attn_src)

    mode_fn = extract_function_by_name(nc, "ov_musa_qsa_shared_kv2_mode")
    if mode_fn is None:
        return ["V3_KV2_ENV: ov_musa_qsa_shared_kv2_mode() not found"]

    if not is_inside_musa_build_guard(nc, mode_fn.start):
        errs.append("V3_KV2_MUSA_GUARD: ov_musa_qsa_shared_kv2_mode() must reside under #if defined(__MUSA_BUILD__)")

    # 1. Symbolically execute 14 adversarial env inputs
    for env_val, expected, witness in KV2_ENV_CASES:
        try:
            got = simulate_kv2_mode_parser(mode_fn.body, env_val)
        except Exception as exc:
            errs.append(f"V3_KV2_ENV[{witness}]: eval error ({exc})")
            continue
        if got != expected:
            errs.append(
                f"V3_KV2_ENV[{witness}]: env={env_val!r} got {got}, expected {expected}"
            )

    # 2. Extract and symbolically execute ov_try_launch_saw4_window2_hot()
    launch_fn = extract_function_by_name(nc, "ov_try_launch_saw4_window2_hot")
    if launch_fn is None:
        errs.append("V3_KV2_LAUNCH_GATE: ov_try_launch_saw4_window2_hot() not found")
        return errs

    for mode, kv_heads, tokens, splits, qr_smem, expected, witness in KV2_LAUNCH_CASES:
        try:
            got = simulate_kv2_launch_gate(
                launch_fn.body, mode, kv_heads, tokens, splits, qr_smem
            )
        except Exception as exc:
            errs.append(f"V3_KV2_LAUNCH_GATE[{witness}]: eval error ({exc})")
            continue
        if got != expected:
            errs.append(
                f"V3_KV2_LAUNCH_GATE[{witness}]: "
                f"(mode={mode}, kv_heads={kv_heads}, tokens={tokens}, splits={splits}, qr_smem={qr_smem}) "
                f"got {got}, expected {expected}"
            )

    # 3. Verify grid/block geometry: dim3(kv_heads, skinny_splits, pairs), 256
    geom_re = re.compile(
        r"ov_saw_skinny_window2_hot\s*(?:<[^>]+>)?\s*<<<\s*"
        r"dim3\s*\(\s*kv_heads\s*,\s*skinny_splits\s*,\s*pairs\s*\)\s*,\s*256\b"
    )
    launches = re.findall(r"\bov_saw_skinny_window2_hot\s*(?:<[^>]+>)?\s*<<<", launch_fn.body)
    if not launches or len(geom_re.findall(launch_fn.body)) != len(launches):
        errs.append(
            "V3_KV2_LAUNCH_GEOM: expected ov_saw_skinny_window2_hot<<<dim3(kv_heads, skinny_splits, pairs), 256, ...>>>"
        )

    # 4. Verify fallback callsite in ov_launch_saw4_hot_tail_musa
    caller_fn = extract_function_by_name(nc, "ov_launch_saw4_hot_tail_musa")
    if caller_fn is None:
        errs.append("V3_KV2_FALLBACK: ov_launch_saw4_hot_tail_musa() not found")
    elif not re.search(r"\bif\s*\(\s*!\s*ov_try_launch_saw4_window2_hot\s*\(", caller_fn.body):
        errs.append(
            "V3_KV2_FALLBACK: ov_launch_saw4_hot_tail_musa must guard fallback with `if (!ov_try_launch_saw4_window2_hot(...))`"
        )

    return errs


def audit_wave_m10v_all(repack_src: str, u4_src: str, attn_src: str) -> List[str]:
    return (
        audit_v1_zero_lmem_rope(repack_src)
        + audit_v2_dry_m4_min_4096(u4_src, repack_src)
        + audit_v3_kv2_default_off(attn_src)
    )


# =============================================================================
# Part 5: Independent IEEE-754 Binary32 0-ULP Numerical Simulation for V1
# =============================================================================

def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _ref_rope_sincos_outparam(turn_pos: int, theta_scale: float, j: int) -> Tuple[float, float]:
    """Legacy `void qsa_rope_sincos_noinline(..., float& out_s, float& out_c)` model."""
    theta = _f32(_f32(float(turn_pos)) * _f32(math.pow(_f32(theta_scale), _f32(float(j)))))
    out_s = _f32(math.sin(theta))
    out_c = _f32(math.cos(theta))
    return out_s, out_c


def _new_rope_sincos_float2(turn_pos: int, theta_scale: float, j: int) -> Tuple[float, float]:
    """Wave M10-V `__device__ __forceinline__ float2 qsa_rope_sincos(...)` model -> (sc.x=s, sc.y=c)."""
    theta = _f32(_f32(float(turn_pos)) * _f32(math.pow(_f32(theta_scale), _f32(float(j)))))
    s = _f32(math.sin(theta))
    c = _f32(math.cos(theta))
    return (s, c)  # make_float2(s, c): .x == s, .y == c


def _simulate_qsa_norm_rope_row(
    xr: Sequence[float],
    rn_w: Optional[Sequence[float]],
    turn_pos: int,
    theta_scale: float,
    n_rot: int,
    eps: float,
    mode: str,
) -> List[int]:
    """Simulate all 256 threads of imma_qsa_mixed_prep_rN_kernel RMSNorm + RoPE (IEEE-754 f32 bits)."""
    assert len(xr) == 256
    # Mirror warp-xor tree sum + 8-warp balanced pair sum in f32
    warp_sums: List[float] = []
    for w in range(8):
        vals = [_f32(_f32(xr[w * 32 + l]) * _f32(xr[w * 32 + l])) for l in range(32)]
        for off in (16, 8, 4, 2, 1):
            vals = [_f32(vals[i] + vals[i ^ off]) for i in range(32)]
        warp_sums.append(vals[0])
    ss = _f32(
        _f32(_f32(warp_sums[0] + warp_sums[1]) + _f32(warp_sums[2] + warp_sums[3]))
        + _f32(_f32(warp_sums[4] + warp_sums[5]) + _f32(warp_sums[6] + warp_sums[7]))
    )
    inv256 = _f32(1.0 / 256.0)
    scale = _f32(1.0 / _f32(math.sqrt(_f32(_f32(ss * inv256) + _f32(eps)))))
    half = n_rot >> 1

    out_bits: List[int] = []
    for tid in range(256):
        if tid >= n_rot:
            xval = _f32(xr[tid])
            v = _f32(_f32(xval * scale) * _f32(rn_w[tid])) if rn_w is not None else _f32(xval * scale)
        else:
            j = tid if tid < half else (tid - half)
            xj0 = _f32(xr[j])
            xj1 = _f32(xr[j + half])
            x0 = _f32(_f32(xj0 * scale) * _f32(rn_w[j])) if rn_w is not None else _f32(xj0 * scale)
            x1 = _f32(_f32(xj1 * scale) * _f32(rn_w[j + half])) if rn_w is not None else _f32(xj1 * scale)
            if mode == "ref_outparam":
                s, c = _ref_rope_sincos_outparam(turn_pos, theta_scale, j)
                v = (
                    _f32(_f32(x0 * c) - _f32(x1 * s))
                    if tid < half
                    else _f32(_f32(x0 * s) + _f32(x1 * c))
                )
            elif mode == "new_float2":
                sc_x, sc_y = _new_rope_sincos_float2(turn_pos, theta_scale, j)
                v = (
                    _f32(_f32(x0 * sc_y) - _f32(x1 * sc_x))
                    if tid < half
                    else _f32(_f32(x0 * sc_x) + _f32(x1 * sc_y))
                )
            elif mode == "bug_swapped_xy":
                # Deliberate counterexample: swapped make_float2(c, s) instead of (s, c)
                sc_y, sc_x = _new_rope_sincos_float2(turn_pos, theta_scale, j)
                v = (
                    _f32(_f32(x0 * sc_y) - _f32(x1 * sc_x))
                    if tid < half
                    else _f32(_f32(x0 * sc_x) + _f32(x1 * sc_y))
                )
            elif mode == "bug_sign_flip":
                # Deliberate counterexample: +x1*s on lower half
                sc_x, sc_y = _new_rope_sincos_float2(turn_pos, theta_scale, j)
                v = (
                    _f32(_f32(x0 * sc_y) + _f32(x1 * sc_x))
                    if tid < half
                    else _f32(_f32(x0 * sc_x) + _f32(x1 * sc_y))
                )
            else:
                raise ValueError(mode)
        out_bits.append(_f32_bits(v))
    return out_bits


# =============================================================================
# Part 6: Clean Synthetic Fixtures (Style A + Style B) & 18 Scalpel Mutants
# =============================================================================

CLEAN_REPACK_STYLE_A = r"""
__device__ __forceinline__ float2 qsa_rope_sincos(
    long long turn_pos, float theta_scale, int j) {
    const float theta = float(turn_pos) * powf(theta_scale, float(j));
    float s, c;
    sincosf(theta, &s, &c);
    return make_float2(s, c);
}

bool imma_u8_decode_prequant(int n_pad) {
    static const int u8_m4_min = []() -> int {
        const char* v = std::getenv("HERD_MUSA_U4_DIRECT_M4_MIN");
        if (!v || !*v) return 4096;
        char* end = nullptr;
        long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 4096;
        if (parsed < 64) parsed = 64;
        if (parsed > 131072) parsed = 131072;
        return int(parsed);
    }();
    static const int u8_m2_min = []() -> int {
        const char* v = std::getenv("HERD_MUSA_DENSE_M2_MIN_N");
        if (!v || !*v) return 2048;
        char* end = nullptr;
        long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 2048;
        if (parsed < 64) parsed = 64;
        if (parsed > 131072) parsed = 131072;
        return int(parsed);
    }();
    const bool use_m4 = (n_pad >= u8_m4_min) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= u8_m2_min) && ((n_pad & 31) == 0);
    return use_m4 || use_m2;
}

template <int R, bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 127;
    const bool has_idx = (d.cfg & 1u) != 0u;
    const int n_rot = int((d.cfg >> 16) & 0xFFFFu);
    const int q_base = has_idx ? 7 : 6;
#pragma unroll 1
    for (int ri = 0; ri < R; ++ri) {
        const float row_amax = imma_block_max_256_shfl(0.0f, rw.s_wmax);
        const uint32_t su = imma_block_sum_u_256_shfl(0u, rw.s_wsum);
        (void)row_amax; (void)su;
    }
    if (blk < 2 || blk >= q_base) {
        for (int ri = 0; ri < R; ++ri) {
            const int half = n_rot >> 1;
            if (tid < n_rot) {
                const int j = (tid < half) ? tid : (tid - half);
                const float2 sc = qsa_rope_sincos(s_trn[ri], d.theta_scale, j);
                float out_v = (tid < half) ? (x0 * sc.y - x1 * sc.x) : (x0 * sc.x + x1 * sc.y);
                (void)out_v;
            }
        }
        for (int ri = 0; ri < R; ++ri) {
            float x = raw * static_cast<float>(kQsaSign1[lane]);
            (void)x;
        }
        return;
    }
    if (has_idx && blk == 6) {
        float s, c;
        sincosf(theta, &s, &c);
        return;
    }
}
"""

CLEAN_U4_STYLE_A = r"""
static inline int imma_musa_u4_direct_m4_min() noexcept {
    static const int cached = []() -> int {
        const char* v = std::getenv("HERD_MUSA_U4_DIRECT_M4_MIN");
        if (!v || !*v) return 4096;
        char* end = nullptr;
        long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 4096;
        if (parsed < 64) parsed = 64;
        if (parsed > 131072) parsed = 131072;
        return int(parsed);
    }();
    return cached;
}

static inline int imma_musa_u4_direct_m2_min() noexcept {
    static const int cached = []() -> int {
        const char* v = std::getenv("HERD_MUSA_DENSE_M2_MIN_N");
        if (!v || !*v) return 2048;
        char* end = nullptr;
        long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return 2048;
        if (parsed < 64) parsed = 64;
        if (parsed > 131072) parsed = 131072;
        return int(parsed);
    }();
    return cached;
}

bool imma_u4_dense_decode_prequant(int n_pad) {
    const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= imma_musa_u4_direct_m2_min()) && ((n_pad & 31) == 0);
    return use_m4 || use_m2;
}
"""

CLEAN_ATTN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
static inline int ov_musa_qsa_shared_kv2_mode() noexcept {
    const char* v = std::getenv("HERD_MUSA_QSA_SHARED_KV2");
    if (!v || !*v) return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    return 0;
}

static bool ov_try_launch_saw4_window2_hot(
    int kv_heads, int tokens, int skinny_splits, bool qr_smem, cudaStream_t s) {
    const int mode = ov_musa_qsa_shared_kv2_mode();
    if (mode <= 0 || qr_smem || tokens < 2 || (tokens & 1) != 0 || skinny_splits < 2) return false;
    const int pairs = tokens >> 1;
    if (mode != 2 && (kv_heads * skinny_splits * pairs) < 32) return false;
    ov_saw_skinny_window2_hot<QsaFuseMode::kDirectSplit1>
        <<<dim3(kv_heads, skinny_splits, pairs), 256, 0, s>>>();
    return true;
}

void ov_launch_saw4_hot_tail_musa(int kv_heads, int tokens, int skinny_splits, bool qr_smem, cudaStream_t s) {
    if (!ov_try_launch_saw4_window2_hot(kv_heads, tokens, skinny_splits, qr_smem, s)) {
        ov_saw_skinny_window_hot<<<1, 256, 0, s>>>();
    }
}
#endif
"""

# Style B: alternative valid refactor proving zero brittle literal matching.
CLEAN_REPACK_STYLE_B = r"""
__device__ __forceinline__ float2 qsa_rope_pair(long long pos, float base_scale, int j) {
    float s = 0.0f, c = 1.0f;
    sincosf(float(pos) * powf(base_scale, float(j)), &s, &c);
    return float2{c, s};
}

static inline int imma_musa_u8_direct_m4_min() noexcept {
    const char* env = getenv("HERD_MUSA_U4_DIRECT_M4_MIN");
    if (env == nullptr || env[0] == '\0') return 4096;
    char* endptr = nullptr;
    long val = std::strtol(env, &endptr, 10);
    if (endptr == env || *endptr != '\0' || val <= 0) return 4096;
    val = std::clamp<long>(val, 64, 131072);
    return static_cast<int>(val);
}

static inline int imma_musa_u8_direct_m2_min() noexcept {
    const char* env = getenv("HERD_MUSA_DENSE_M2_MIN_N");
    if (!env || !env[0]) return 2048;
    char* endptr = nullptr;
    long val = std::strtol(env, &endptr, 10);
    if (endptr == env || *endptr != '\0' || val <= 0) return 2048;
    val = std::clamp<long>(val, 64, 131072);
    return static_cast<int>(val);
}

bool imma_u8_decode_prequant(int n_pad) {
    const bool use_m4 = (n_pad >= imma_musa_u8_direct_m4_min()) && ((n_pad % 64) == 0);
    const bool use_m2 = (!use_m4) && (n_pad >= imma_musa_u8_direct_m2_min()) && ((n_pad % 32) == 0);
    return use_m4 || use_m2;
}

template <int R, bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    for (int ri = 0; ri < R; ++ri) {
        imma_block_max_256_shfl(0.0f, rw.s_wmax);
        imma_block_sum_u_256_shfl(0u, rw.s_wsum);
    }
    if (has_idx && blk == idx_block) {
        float s, c;
        sincosf(theta, &s, &c);
        return;
    }
    const float2 sc = qsa_rope_pair(s_trn[0], d.theta_scale, j);
    float out_v = (tid < half) ? (x0 * sc.x - x1 * sc.y) : (x0 * sc.y + x1 * sc.x);
    float x = raw * kQsaSign1[lane];
    (void)out_v; (void)x;
}
"""

CLEAN_U4_STYLE_B = CLEAN_U4_STYLE_A.replace("((n_pad & 63) == 0)", "((n_pad % 64) == 0)").replace(
    "((n_pad & 31) == 0)", "((n_pad % 32) == 0)"
)

CLEAN_ATTN_STYLE_B = r"""
#ifdef __MUSA_BUILD__
static inline int ov_musa_qsa_shared_kv2_mode() noexcept {
    static const int cached = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SHARED_KV2");
        if (!v || !*v) return 0;
        if (std::strcmp(v, "1") == 0) return 1;
        if (std::strcmp(v, "2") == 0) return 2;
        return 0;
    }();
    return cached;
}

static bool ov_try_launch_saw4_window2_hot(
    int kv_heads, int tokens, int skinny_splits, bool qr_smem, cudaStream_t s) {
    const int mode = ov_musa_qsa_shared_kv2_mode();
    if (mode <= 0 || qr_smem) return false;
    if (tokens < 2 || (tokens % 2) != 0 || skinny_splits < 2) return false;
    const int pairs = tokens / 2;
    if (mode == 1 && (kv_heads * skinny_splits * pairs) < 32) return false;
    ov_saw_skinny_window2_hot<<<dim3(kv_heads, skinny_splits, pairs), 256, 0, s>>>();
    return true;
}

void ov_launch_saw4_hot_tail_musa(int kv_heads, int tokens, int skinny_splits, bool qr_smem, cudaStream_t s) {
    if (!ov_try_launch_saw4_window2_hot(kv_heads, tokens, skinny_splits, qr_smem, s)) {
        ov_saw_skinny_window_hot<<<1, 256, 0, s>>>();
    }
}
#endif
"""


def _replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise RuntimeError(f"Mutant anchor not found: {old!r}")
    return src.replace(old, new, 1)


MutantSpec = Tuple[
    str,
    Callable[[str, str, str], Tuple[str, str, str]],
    str,  # expected error tag substring
]

SCALPEL_MUTANTS: Tuple[MutantSpec, ...] = (
    (
        "M01_v1_sneak_noinline",
        lambda r, u, a: (
            _replace_once(r, "__device__ __forceinline__ float2 qsa_rope_sincos(",
                          "__device__ __noinline__ float2 qsa_rope_sincos("),
            u, a,
        ),
        "V1_NO_NOINLINE",
    ),
    (
        "M02_v1_sneak_attr_noinline",
        lambda r, u, a: (
            _replace_once(r, "__device__ __forceinline__ float2 qsa_rope_sincos(",
                          "__device__ __attribute__((noinline)) float2 qsa_rope_sincos("),
            u, a,
        ),
        "V1_NO_NOINLINE",
    ),
    (
        "M03_v1_float_ref_escape",
        lambda r, u, a: (
            _replace_once(
                r,
                "__device__ __forceinline__ float2 qsa_rope_sincos(\n"
                "    long long turn_pos, float theta_scale, int j) {\n"
                "    const float theta = float(turn_pos) * powf(theta_scale, float(j));\n"
                "    float s, c;\n"
                "    sincosf(theta, &s, &c);\n"
                "    return make_float2(s, c);\n"
                "}",
                "__device__ __forceinline__ void qsa_rope_sincos(\n"
                "    long long turn_pos, float theta_scale, int j, float& out_s, float& out_c) {\n"
                "    const float theta = float(turn_pos) * powf(theta_scale, float(j));\n"
                "    sincosf(theta, &out_s, &out_c);\n"
                "}",
            ),
            u, a,
        ),
        "V1_FORCEINLINE_FLOAT2_HELPER",
    ),
    (
        "M04_v1_float_ptr_escape",
        lambda r, u, a: (
            _replace_once(
                r,
                "long long turn_pos, float theta_scale, int j) {",
                "long long turn_pos, float theta_scale, int j, float* out_theta) {",
            ),
            u, a,
        ),
        "V1_FORCEINLINE_FLOAT2_HELPER",
    ),
    (
        "M05_v1_helper_syncthreads",
        lambda r, u, a: (
            _replace_once(r, "sincosf(theta, &s, &c);", "sincosf(theta, &s, &c); __syncthreads();"),
            u, a,
        ),
        "V1_FORCEINLINE_FLOAT2_HELPER",
    ),
    (
        "M06_v1_raw_sincosf_in_qk",
        lambda r, u, a: (
            _replace_once(
                r,
                "const float2 sc = qsa_rope_sincos(s_trn[ri], d.theta_scale, j);",
                "float s_, c_; sincosf(float(s_trn[ri]), &s_, &c_); const float2 sc = make_float2(s_, c_);",
            ),
            u, a,
        ),
        "V1_RAW_SINCOSF_IN_QK",
    ),
    (
        "M07_v2_u4_revert_2048",
        lambda r, u, a: (
            r,
            _replace_once(
                _replace_once(u, "if (!v || !*v) return 4096;", "if (!v || !*v) return 2048;"),
                "if (end == v || *end != '\\0' || parsed <= 0) return 4096;",
                "if (end == v || *end != '\\0' || parsed <= 0) return 2048;",
            ),
            a,
        ),
        "V2_U4_M4_MIN_ENV",
    ),
    (
        "M08_v2_u8_miss_2048",
        lambda r, u, a: (
            _replace_once(
                _replace_once(r, "if (!v || !*v) return 4096;", "if (!v || !*v) return 2048;"),
                "if (end == v || *end != '\\0' || parsed <= 0) return 4096;",
                "if (end == v || *end != '\\0' || parsed <= 0) return 2048;",
            ),
            u, a,
        ),
        "V2_DRY_U4_U8_MISMATCH",
    ),
    (
        "M09_v2_u4_drop_upper_clamp",
        lambda r, u, a: (
            r,
            _replace_once(u, "if (parsed > 131072) parsed = 131072;", ""),
            a,
        ),
        "V2_U4_M4_MIN_ENV",
    ),
    (
        "M10_v2_u8_zero_clamps_to_64",
        lambda r, u, a: (
            _replace_once(
                r,
                "if (end == v || *end != '\\0' || parsed <= 0) return 4096;",
                "if (end == v || *end != '\\0' || parsed < 0) return 4096;",
            ),
            u, a,
        ),
        "V2_U8_M4_MIN_ENV",
    ),
    (
        "M11_v2_u4_atoi_replaces_strtol",
        lambda r, u, a: (
            r,
            _replace_once(
                u,
                "char* end = nullptr;\n"
                "        long parsed = std::strtol(v, &end, 10);\n"
                "        if (end == v || *end != '\\0' || parsed <= 0) return 4096;",
                "long parsed = std::atoi(v);\n"
                "        if (parsed <= 0) return 4096;",
            ),
            a,
        ),
        "V2_U4_M4_MIN_ENV[trailing_space_kills_atoi]",
    ),
    (
        "M12_v2_u4_drop_align64_guard",
        lambda r, u, a: (
            r,
            _replace_once(
                u,
                "const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);",
                "const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min());",
            ),
            a,
        ),
        "V2_ROUTING_U4[def_n4128_32align_not_64align_falls_to_m2]",
    ),
    (
        "M13_v2_u8_drop_not_use_m4_mutex",
        lambda r, u, a: (
            _replace_once(
                r,
                "const bool use_m2 = !use_m4 && (n_pad >= u8_m2_min) && ((n_pad & 31) == 0);",
                "const bool use_m2 = (n_pad >= u8_m2_min) && ((n_pad & 31) == 0);",
            ),
            u, a,
        ),
        "V2_ROUTING_U8[def_n4096_hits_m4_mutex]",
    ),
    (
        "M14_v3_kv2_unset_returns_1",
        lambda r, u, a: (
            r, u,
            _replace_once(a, "if (!v || !*v) return 0;", "if (!v || !*v) return 1;"),
        ),
        "V3_KV2_ENV[unset_off]",
    ),
    (
        "M15_v3_kv2_invalid_returns_1",
        lambda r, u, a: (
            r, u,
            _replace_once(a, "    if (v[0] == '2' && v[1] == '\\0') return 2;\n    return 0;",
                          "    if (v[0] == '2' && v[1] == '\\0') return 2;\n    return 1;"),
        ),
        "V3_KV2_ENV[explicit_zero]",
    ),
    (
        "M16_v3_kv2_prefix_match_10_as_1",
        lambda r, u, a: (
            r, u,
            _replace_once(a, "if (v[0] == '1' && v[1] == '\\0') return 1;",
                          "if (v[0] == '1') return 1;"),
        ),
        "V3_KV2_ENV[prefix_10_must_not_match_1]",
    ),
    (
        "M17_v3_kv2_drop_cf04_32cta_gate",
        lambda r, u, a: (
            r, u,
            _replace_once(a, "if (mode != 2 && (kv_heads * skinny_splits * pairs) < 32) return false;", ""),
        ),
        "V3_KV2_LAUNCH_GATE[m1_b2_288_cta10_rejected]",
    ),
    (
        "M18_v3_kv2_allow_odd_tokens",
        lambda r, u, a: (
            r, u,
            _replace_once(a, "tokens < 2 || (tokens & 1) != 0 || skinny_splits < 2",
                          "tokens < 2 || skinny_splits < 2"),
        ),
        "V3_KV2_LAUNCH_GATE[m1_odd_tok3_rejected]",
    ),
    (
        "M19_v1_swap_sin_cos_xy",
        lambda r, u, a: (
            _replace_once(r, "return make_float2(s, c);", "return make_float2(c, s);"),
            u, a,
        ),
        "V1_ROPE_SC_XY_CONVENTION",
    ),
)


# =============================================================================
# Part 7: Unittest Suites (Synthetic + Mutants + 0-ULP Sim + Live Repo)
# =============================================================================

class TestWaveM10VScalpelMutantsAndStyles(unittest.TestCase):
    """Self-test the auditor on clean Style A/B fixtures and all 19 scalpel mutants."""

    def test_clean_style_a_zero_false_positives(self) -> None:
        errs = audit_wave_m10v_all(CLEAN_REPACK_STYLE_A, CLEAN_U4_STYLE_A, CLEAN_ATTN_STYLE_A)
        self.assertEqual(errs, [], f"Clean Style A false positives: {errs}")

    def test_clean_style_b_refactor_zero_false_positives(self) -> None:
        errs = audit_wave_m10v_all(CLEAN_REPACK_STYLE_B, CLEAN_U4_STYLE_B, CLEAN_ATTN_STYLE_B)
        self.assertEqual(errs, [], f"Clean Style B false positives: {errs}")

    def test_all_19_scalpel_mutants_killed(self) -> None:
        self.assertGreaterEqual(len(SCALPEL_MUTANTS), 19)
        for name, mutate, expected_tag in SCALPEL_MUTANTS:
            with self.subTest(mutant=name):
                r_m, u_m, a_m = mutate(CLEAN_REPACK_STYLE_A, CLEAN_U4_STYLE_A, CLEAN_ATTN_STYLE_A)
                errs = audit_wave_m10v_all(r_m, u_m, a_m)
                self.assertTrue(
                    any(expected_tag in e for e in errs),
                    f"Mutant {name} escaped expected tag {expected_tag!r}; got errs={errs}",
                )


class TestWaveM10VV1NumericalZeroUlp(unittest.TestCase):
    """Algorithm G combinatorial IEEE-754 float32 0-ULP equivalence for V1 RoPE helper."""

    def test_float2_value_return_0ulp_parity_matrix(self) -> None:
        # Deterministic diverse float32 input & norm weights covering sign, subnormal-safe range & edges
        xr = [_f32(math.sin(0.37 * i + 0.13) * 3.5 + (0.01 * (i - 128))) for i in range(256)]
        rn_w = [_f32(0.75 + 0.5 * math.cos(0.19 * i)) for i in range(256)]
        eps = _f32(1e-6)

        turn_positions = (0, 1, 63, 127, 1342)
        n_rots = (64, 128)
        with_norms = (True, False)
        rope_thetas = (_f32(1000000.0), _f32(10000000.0))

        checked_lanes = 0
        for turn_pos in turn_positions:
            for n_rot in n_rots:
                theta_scale = _f32(math.pow(rope_thetas[turn_pos % 2], _f32(-2.0 / float(n_rot))))
                for with_norm in with_norms:
                    w = rn_w if with_norm else None
                    ref_bits = _simulate_qsa_norm_rope_row(
                        xr, w, turn_pos, theta_scale, n_rot, eps, "ref_outparam"
                    )
                    new_bits = _simulate_qsa_norm_rope_row(
                        xr, w, turn_pos, theta_scale, n_rot, eps, "new_float2"
                    )
                    self.assertEqual(
                        new_bits,
                        ref_bits,
                        f"0-ULP mismatch at turn_pos={turn_pos}, n_rot={n_rot}, with_norm={with_norm}",
                    )
                    # Explicitly assert all 3 lane regions are exercised (tid < half, half <= tid < n_rot, tid >= n_rot)
                    half = n_rot >> 1
                    self.assertGreater(half, 0)
                    self.assertLess(n_rot, 256)
                    checked_lanes += 256

        self.assertEqual(checked_lanes, 5 * 2 * 2 * 256)

    def test_counterexample_witnesses_swapped_xy_and_sign_flip_caught(self) -> None:
        xr = [_f32(math.sin(0.37 * i + 0.13) * 3.5) for i in range(256)]
        rn_w = [_f32(1.0 + 0.1 * math.cos(0.19 * i)) for i in range(256)]
        theta_scale = _f32(math.pow(_f32(1000000.0), _f32(-2.0 / 64.0)))
        ref_bits = _simulate_qsa_norm_rope_row(xr, rn_w, 63, theta_scale, 64, _f32(1e-6), "ref_outparam")
        swap_bits = _simulate_qsa_norm_rope_row(xr, rn_w, 63, theta_scale, 64, _f32(1e-6), "bug_swapped_xy")
        sign_bits = _simulate_qsa_norm_rope_row(xr, rn_w, 63, theta_scale, 64, _f32(1e-6), "bug_sign_flip")
        # Non-rotated region [64..255] identical, rotated region [0..63] must differ
        self.assertEqual(ref_bits[64:], swap_bits[64:])
        self.assertNotEqual(ref_bits[:64], swap_bits[:64])
        self.assertNotEqual(ref_bits[:32], sign_bits[:32])


class TestWaveM10VLiveRepoContract(unittest.TestCase):
    """Adversarial live-repository verification of Wave M10-V (V1 + V2 + V3)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.u4_src = U4_EXPERTS_HIP.read_text(encoding="utf-8")
        cls.attn_src = ATTN_OVERHAUL_HIP.read_text(encoding="utf-8")

    def test_live_v1_zero_lmem_forceinline_float2_rope(self) -> None:
        errs = audit_v1_zero_lmem_rope(self.repack_src)
        self.assertEqual(errs, [], "Live V1 contract violations:\n  - " + "\n  - ".join(errs))

    def test_live_v2_dry_u4_u8_m4_min_default_4096_and_routing(self) -> None:
        errs = audit_v2_dry_m4_min_4096(self.u4_src, self.repack_src)
        self.assertEqual(errs, [], "Live V2 contract violations:\n  - " + "\n  - ".join(errs))

    def test_live_v3_qsa_shared_kv2_default_off_and_optin_gate(self) -> None:
        errs = audit_v3_kv2_default_off(self.attn_src)
        self.assertEqual(errs, [], "Live V3 contract violations:\n  - " + "\n  - ".join(errs))


if __name__ == "__main__":
    unittest.main()
